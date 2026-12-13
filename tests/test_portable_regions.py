# SPDX-License-Identifier: GPL-3.0-only
"""Exercise regional routing on CPU without a CUDA runtime or a checkpoint."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(root.parent), *sys.path]):
    boost = importlib.import_module(root.name + ".universal_boost")
    routing = importlib.import_module(root.name + ".routing")
    flux = importlib.import_module(root.name + ".flux_engine")
    joint = importlib.import_module(root.name + ".joint_engine")
    gather = importlib.import_module(root.name + ".joint_gather")


class PortableRegionTests(unittest.TestCase):
    def setUp(self):
        callbacks = SimpleNamespace(ON_PREPARE_STATE=1, ON_APPLY_HOOKS=2)
        wrappers = SimpleNamespace(SAMPLER_SAMPLE="sample", DIFFUSION_MODEL="diffusion")
        host = SimpleNamespace(CallbacksMP=callbacks, WrappersMP=wrappers)
        self.enterContext(patch.dict(sys.modules, {"comfy.patcher_extension": host}))
        for name in ("current_stream", "is_current_stream_capturing", "get_device_capability",
                     "is_available", "current_device", "_lazy_init"):
            probe = self.enterContext(patch.object(torch.cuda, name, side_effect=AssertionError(name)))
            self.addCleanup(probe.assert_not_called)
        self.noise = torch.zeros(1, 4, 8, 8, device="cpu")
        self.patcher = SimpleNamespace(get_all_callbacks=lambda event: [], get_free_memory=Mock(return_value=2**30))
        inner = SimpleNamespace(diffusion_model=torch.nn.Identity(), memory_required=lambda *a, **kw: 0)
        self.guider = SimpleNamespace(model_patcher=self.patcher, inner_model=inner, conds={"positive": [{}]})

    def sample(self, execute):
        wrapper = boost._Sample((), regions_only=True)
        return wrapper(execute, self.guider, [2., 1., 0.], {"model_options": {}}, None, self.noise)

    @torch.inference_mode()
    def test_cpu_route_reuses_bias_without_changing_gain_or_cfg(self):
        rng = torch.Generator().manual_seed(73)
        q = torch.randn(2, 4, 1, 4, generator=rng)
        k, v = torch.randn(2, 2, 7, 1, 4, generator=rng).unbind()
        groups = [torch.tensor([0, 2]), torch.tensor([1, 3])]

        def route(gain, attend=None):
            return routing.route_cross(q, k, v, groups, (2, 2, 3), (0, 1),
                                       weights=(.25, 1.), character_gain=gain, attend=attend).view(torch.uint8)

        def mutate(q, k, v, bias=None):
            out = routing.sdpa(q, k, v, bias)
            if bias is not None:
                bias.zero_()
            return out

        self.assertIsNone(routing._regional_cache(q))
        expected = {gain: route(gain) for gain in (1., 1.5)}

        def execute(*args):
            cache = routing._regional_cache(q)
            self.assertIsNotNone(cache)
            self.assertIsNone(boost.current())
            self.assertIsNone(routing._regional_cache(torch.empty_like(q, device="meta")))
            with boost.audit_universal_boost() as audit:
                self.assertTrue(torch.equal(route(1.), expected[1.]))
                self.assertTrue(torch.equal(route(1., mutate), expected[1.]))
                self.assertTrue(torch.equal(route(1.5), expected[1.5]))
                self.assertEqual(audit["mask_hits"], 2)
            self.assertEqual(len(cache.masks), 2)
            return cache

        cache = self.sample(execute)
        self.assertIsNone(routing._regional_cache(q))
        self.assertFalse(cache.masks)
        self.assertEqual(cache.reserved, 0)

    @torch.inference_mode()
    def test_joint_plans_are_bit_exact_without_cuda_gathers(self):
        def attend(q, k, v, heads, mask=None, **kwargs):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        backend = SimpleNamespace(attention_pytorch=attend)
        self.enterContext(patch.dict(sys.modules, {"comfy.ldm.modules.attention": backend}))
        for name in ("_triton", "_ptx"):
            launch = self.enterContext(patch.object(gather, name, side_effect=AssertionError(name)))
            self.addCleanup(launch.assert_not_called)
        masks = torch.tensor([[[1., 1., 0., 0.]], [[0., 1., 1., 0.]]])
        settings = dict(initial_common_prior=.25, common_after_step3_boost=0., initial_character_gain=1.5,
                        initial_spatial_separation=.5, boundary_hold_steps=1, boundary_decrement=.2)
        context = torch.zeros(1, 2, 8)
        conditions = [(context, {}), (torch.zeros(1, 3, 8), {})]
        qkv = torch.randn(3, 1, 11, 128, generator=torch.Generator().manual_seed(74), dtype=torch.bfloat16)
        sigmas = torch.tensor([2., 1., 0.])

        def external(q, k, v, heads, mask=None, **kwargs):
            value = attend(q, k, v, heads, mask, **kwargs)
            if mask is not None:
                mask.fill_(77.)
            return value

        def invoke(*args):
            return torch.stack([router.attention(selected, *qkv, 1, transformer_options={"block_index": block})
                                for block in (0, 1)])

        def run(*args):
            options = dict(cond_or_uncond=[0], sigmas=sigmas[:1])
            return router.forward(invoke, self.noise, sigmas[:1], context, options, (1, 4))

        for family in ("FLUX2", "FLUX3", "MOSS", "Krea2"):
            cls = flux.FluxRouting if family.startswith("FLUX") else joint.JointRouting
            router = cls(family, conditions, masks, settings, {}, boxes=True)
            with self.subTest(family=family):
                selected = attend
                expected = router.sample(run, self.guider, sigmas)
                with boost.audit_universal_boost() as audit:
                    actual = self.sample(lambda *args: router.sample(run, self.guider, sigmas))
                self.assertEqual(audit["joint_plan_hits"], 1)
                self.assertEqual(audit["background_kv_hits"], 2)
                self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

                selected = external
                with boost.audit_universal_boost() as audit:
                    for boosted in (False, True):
                        with self.subTest(external=True, boosted=boosted):
                            def execute(*args):
                                return router.sample(run, self.guider, sigmas)
                            actual = self.sample(execute) if boosted else execute()
                            self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
                self.assertFalse(audit.get("joint_plan_hits"))
                self.assertFalse(audit.get("background_kv_hits"))

    @torch.inference_mode()
    def test_interruption_and_low_memory_leave_no_cache(self):
        seen = []

        def interrupt(*args):
            cache = routing._regional_cache(self.noise)
            seen.append(cache)
            cache.mask("example", self.noise.clone)
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.sample(interrupt)
        self.assertIsNone(routing._regional_cache(self.noise))
        self.assertFalse(seen[0].masks)
        self.assertEqual(seen[0].reserved, 0)
        self.patcher.get_free_memory.side_effect = [0, RuntimeError("memory probe unavailable")]
        for _ in range(2):
            self.assertIsNone(self.sample(lambda *args: routing._regional_cache(self.noise)))

    def test_non_cuda_upstream_node_marks_only_the_clone(self):
        model = Mock(load_device=self.noise.device, model_options={})
        selected = model.clone.return_value
        selected.load_device = self.noise.device
        selected.model_options = {}
        node = boost.RSUniversalModelBoost()
        self.assertIs(node.patch(model)[0], selected)
        self.assertIs(node.patch(selected)[0], selected)
        self.assertEqual(model.model_options, {})
        self.assertTrue(boost.has_upstream_boost(selected))
        selected.add_wrapper_with_key.assert_not_called()
        selected.clone.assert_not_called()

    def test_rocm_selects_torch_regions_without_cuda_queries(self):
        with patch.object(torch.version, "hip", "test"), patch.object(
                torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")):
            self.assertTrue(boost.torch_regions_only(SimpleNamespace(load_device=torch.device("cuda"))))

    def test_cpu_model_only_installs_the_regional_sampler(self):
        model = Mock(load_device=self.noise.device)
        model.get_model_object.return_value = self.guider.inner_model.diffusion_model
        model.get_wrappers.return_value = []
        self.assertIs(boost.patch_universal_boost(model), model)
        self.assertIs(boost.patch_universal_boost(model, regional=True, clone=False), model)
        model.add_wrapper_with_key.assert_called_once()
        kind, _, wrapper = model.add_wrapper_with_key.call_args.args
        self.assertEqual(kind, "sample")
        self.assertTrue(wrapper.regions_only)


if __name__ == "__main__":
    unittest.main()
