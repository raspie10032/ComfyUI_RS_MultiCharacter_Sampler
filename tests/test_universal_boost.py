"""CPU checks for per-sample caches and temporary projection wrappers."""
import importlib
from contextlib import ExitStack, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
boost = importlib.import_module(root.name + ".universal_boost")


class UniversalBoostTests(unittest.TestCase):
    def setUp(self):
        self.runtime = boost.Runtime(65536, None)
        self.runtime.snapshot_weights = True
        self.x = torch.tensor([[[0., 1.], [2., 3.]]])
        self.layer = nn.Linear(2, 2, bias=False).eval()
        nn.init.eye_(self.layer.weight)

    @torch.inference_mode()
    def test_legacy_memory_api_and_custom_conditions_skip_caching(self):
        host = SimpleNamespace(CallbacksMP=SimpleNamespace(ON_PREPARE_STATE=0, ON_APPLY_HOOKS=1))
        text = importlib.import_module(root.name + ".anima_boost_text")
        patcher = SimpleNamespace(get_all_callbacks=lambda event: [])
        guider = SimpleNamespace(model_patcher=patcher, inner_model=SimpleNamespace(),
                                 conds={"positive": [{"model_conds": {"custom": object()}}]})
        noise = SimpleNamespace(is_cuda=True, device="cuda", shape=(1, 16, 8, 8))
        extra = {"model_options": {"transformer_options": {}}}
        args = guider, range(3), extra, None, noise
        with (patch.dict(sys.modules, {"comfy.patcher_extension": host}),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)):
            for wrapper in (boost._Sample([]), text.sample_text_kv):
                execute = Mock(return_value=self.x)
                self.assertIs(wrapper(execute, *args), self.x)
                execute.assert_called_once_with(*args)
            patcher.get_free_memory = Mock(return_value=2**30)
            execute = Mock(return_value=self.x)
            self.assertIs(boost._Sample([])(execute, *args), self.x)
            execute.assert_called_once_with(*args)
            patcher.get_free_memory.assert_not_called()

    def test_torch_only_skips_standalone_anima_and_keeps_model_metadata(self):
        anima = importlib.import_module(root.name + ".anima_boost")
        metadata = importlib.import_module(root.name + ".metadata")
        model = SimpleNamespace(load_device=torch.device("cuda"))
        with (patch.dict(boost.os.environ, RS_BOOST_TORCH_ONLY="1"),
              patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")),
              self.assertLogs(anima.log, "WARNING") as log):
            self.assertIs(anima.RSAnimaBoost().patch(model)[0], model)
        self.assertIn("RS_BOOST_TORCH_ONLY", log.output[0])
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a", "weight_dtype": "default"}},
                 "2": {"class_type": "RSUniversalModelBoost", "inputs": {"model": ["1", 0]}},
                 "3": {"inputs": {"model": ["2", 0]}}}
        result = metadata.graph_assets(graph, "3")
        self.assertEqual(result["unresolved"], [])
        self.assertEqual([v["node"] for v in result["loaders"]], ["UNETLoader", "RSUniversalModelBoost"])

    def test_cfg1_estimates_only_active_stock_positive_condition(self):
        class StockGuider:
            cfg = 1.0
            conds = {"positive": [{"id": 1}], "negative": [{"id": 2}]}

        class CustomGuider(StockGuider):
            pass

        owner = StockGuider()
        both = list(owner.conds.values())
        with patch.dict(sys.modules, {"comfy.samplers": SimpleNamespace(CFGGuider=StockGuider)}):
            self.assertEqual(list(boost._sample_groups(owner, {})), [owner.conds["positive"]])
            for options in ({"disable_cfg1_optimization": True}, {"sampler_cfg_function": lambda: None},
                            {"sampler_calc_cond_batch_function": lambda: None},
                            {"transformer_options": {"wrappers": {"predict_noise": {"ext": [object()]}}}},
                            {"transformer_options": {"wrappers": {"calc_cond_batch": {"ext": [object()]}}}}):
                self.assertEqual(list(boost._sample_groups(owner, options)), both)
            self.assertEqual(list(boost._sample_groups(CustomGuider(), {})), both)
            owner.cfg = 4.0
            self.assertEqual(list(boost._sample_groups(owner, {})), both)
            owner.cfg = 1.0
            owner.predict_noise = lambda: None
            self.assertEqual(list(boost._sample_groups(owner, {})), both)
            del owner.predict_noise
            owner.conds = {"positive": [{}, {}], "negative": [{}]}
            self.assertEqual(list(boost._sample_groups(owner, {})), list(owner.conds.values()))

    @torch.inference_mode()
    def test_anima_skips_text_cache_for_sibling_weight_hooks(self):
        text = importlib.import_module(root.name + ".anima_boost_text")
        options = {}
        extra = {"model_options": {"transformer_options": options}}
        patcher = SimpleNamespace(get_free_memory=lambda _: 2**30, get_all_callbacks=lambda _: [])
        net = nn.Sequential(nn.Identity(), self.layer)
        inner = SimpleNamespace(diffusion_model=net, memory_required=lambda _: 0)
        guider = SimpleNamespace(model_patcher=patcher, inner_model=inner, conds={"positive": [{}]})
        noise = SimpleNamespace(is_cuda=True, device="cuda", shape=(1, 16, 16, 16))
        host = SimpleNamespace(CallbacksMP=SimpleNamespace(ON_PREPARE_STATE=0, ON_APPLY_HOOKS=1))

        def run():
            def execute(*args):
                net(self.x)
                return options.get(text.TEXT_KV_KEY)
            return text.sample_text_kv(execute, guider, range(3), extra, None, noise)

        def mutate(*args):
            self.layer.weight.data.add_(1.)

        with patch.dict(sys.modules, {"comfy.patcher_extension": host}):
            self.assertIsInstance(run(), text.TextKV)
            version = self.layer.weight._version
            with net[0].register_forward_hook(mutate):
                self.assertIsNone(run())
            with net[0].register_forward_pre_hook(mutate):
                self.assertIsNone(run())
            self.assertEqual(version, self.layer.weight._version)
            self.assertIsInstance(run(), text.TextKV)
            self.assertNotIn(text.TEXT_KV_KEY, options)

    @torch.inference_mode()
    def test_incompatible_positional_options_are_forwarded(self):
        # ACE-Step passes speaker embeddings in the U-Net options position.
        embeddings = torch.ones(2, 512)
        owner = boost._live.set(self.runtime)
        self.addCleanup(boost._live.reset, owner)
        execute = Mock(return_value=self.x)
        args = self.x, 1, self.x, None, None, embeddings
        self.assertIs(boost._diffusion(execute, *args), self.x)
        execute.assert_called_once_with(*args)
        self.assertIsNone(self.runtime.text)

    @torch.inference_mode()
    def test_short_prompt_avoids_unversioned_projection_wrappers(self):
        cache = boost.Runtime(32768, None)
        with ExitStack() as stack:
            cache.snapshot_weights = True
            cache.deferred = stack, nn.Sequential(self.layer), ("0",)
            self.assertFalse(cache.enable_projections(self.x))
            self.assertNotIn("forward", vars(self.layer))
            self.assertIsNone(cache.text)
            self.assertTrue(cache.enable_projections(self.x.repeat(1, 512, 1)))
            self.assertIn("forward", vars(self.layer))
        self.assertNotIn("forward", vars(self.layer))

    @torch.inference_mode()
    def test_context_bytes_and_private_projection_copies(self):
        cache, x = self.runtime, self.x.repeat(1, 512, 1)
        # An identity delegate preserves the sign bit of zero and NaN payloads.
        forward = Mock(side_effect=torch.clone)

        def project(context):
            self.assertTrue(cache.select(context))
            result = cache.project(self.layer, forward, context)
            self.assertTrue(torch.equal(result.view(torch.uint8), context.view(torch.uint8)))
            result.fill_(99)

        project(x)
        project(x.clone())
        project(x)
        self.assertEqual(forward.call_count, 1)
        x[0, 0, 0] = -0.
        project(x)
        self.assertEqual(forward.call_count, 2)
        x.view(torch.int32)[0, 0, 0] = 0x7fc00001
        project(x)
        project(x.clone())
        self.assertEqual(forward.call_count, 3)
        x.view(torch.int32)[0, 0, 0] = 0x7fc00002
        project(x)
        self.assertEqual(forward.call_count, 4)
        self.assertEqual(cache.reserved, 2 * x.nbytes + self.layer.weight.nbytes)

    @torch.no_grad()
    def test_context_signature_change_invalidates_all_layers(self):
        cache, x = self.runtime, self.x.repeat(1, 512, 1)
        cache.select(x)
        for layer in (self.layer, nn.Linear(2, 2, bias=False).eval()):
            cache.project(layer, layer.forward, x)
        self.assertEqual(len(cache.projections), 2)
        cache.select(x.reshape(2, -1, 2))
        self.assertFalse(cache.projections)
        self.assertEqual(cache.reserved, x.nbytes)
        cache.select(x)
        cache.project(self.layer, self.layer.forward, x)
        with patch.object(boost, "_precision", return_value=("different",)):
            cache.select(x)
        self.assertFalse(cache.projections)
        self.assertEqual(cache.reserved, x.nbytes)

    @torch.inference_mode()
    def test_versioned_weight_data_write_does_not_hit(self):
        cache, x = self.runtime, self.x.repeat(1, 512, 1)
        layer = self.layer
        version = layer.weight._version
        forward = Mock(wraps=layer.forward)
        for expected in (1, 1, 2, 2):
            layer.weight.data.fill_(float(expected))
            self.assertEqual(layer.weight._version, version)
            self.assertTrue(cache.select(x))
            self.assertTrue(torch.equal(cache.project(layer, forward, x), layer(x)))
            self.assertEqual(forward.call_count, expected)

    @torch.inference_mode()
    def test_weight_edits_cannot_return_stale_projections(self):
        cache, x = self.runtime, self.x.repeat(1, 512, 1)
        cache.select(x)
        # The first layer has a version counter. The second was created in inference mode.
        for layer in (self.layer, nn.Linear(2, 2, bias=False).eval()):
            nn.init.eye_(layer.weight)
            for value in (1., 2., 3.):
                layer.weight.fill_(value)
                actual = cache.project(layer, layer.forward, x)
                self.assertTrue(torch.equal(actual, layer(x)))
                self.assertLessEqual(cache.reserved, cache.budget)
        cache.select(x + 1)
        self.assertEqual(cache.reserved, x.nbytes)

    def _inference_projection(self, tokens=1024):
        x = torch.arange(4 * tokens, dtype=torch.float16).reshape(2, tokens, 2)
        layer = nn.Linear(2, 2, bias=False, dtype=x.dtype).eval()
        self.assertTrue(layer.weight.is_inference())
        nn.init.eye_(layer.weight)
        cache = boost.Runtime(2 * x.nbytes + layer.weight.nbytes, None)
        cache.snapshot_weights = True
        return cache, x, layer, Mock(wraps=layer.forward)

    @torch.inference_mode()
    def test_snapshot_revalidates_in_place_weight_edits(self):
        cache, x, layer, forward = self._inference_projection()

        def step(calls):
            self.assertTrue(cache.select(x))
            actual = cache.project(layer, forward, x)
            self.assertTrue(torch.equal(actual.view(torch.uint8), layer(x).view(torch.uint8)))
            self.assertEqual(forward.call_count, calls)
            self.assertEqual(cache.reserved, cache.budget)

        step(1)
        step(1)
        layer.weight[0, 0] = 2.
        step(2)
        step(2)
        # Equal floating-point values can still have different bytes.
        layer.weight[0, 1] = -0.
        step(3)
        step(3)

    @torch.inference_mode()
    def test_prompt_reorder_releases_snapshot_and_projection(self):
        cache, x, layer, forward = self._inference_projection(tokens=1025)
        for calls in (1, 2):
            if calls == 2:
                x.copy_(x.flip(0))
            self.assertTrue(cache.select(x))
            self.assertEqual(cache.reserved, x.nbytes)
            self.assertFalse(cache.projections)
            self.assertTrue(torch.equal(cache.project(layer, forward, x), x))
            copy = x.clone()
            self.assertTrue(cache.select(copy))
            self.assertTrue(torch.equal(cache.project(layer, forward, copy), x))
            self.assertEqual(forward.call_count, calls)
            self.assertEqual(cache.reserved, cache.budget)

    @torch.inference_mode()
    def test_snapshot_requires_opt_in_long_context_and_enough_budget(self):
        for enabled, tokens, shortfall in ((False, 1024, 0), (True, 1023, 0), (True, 1024, 1)):
            with self.subTest(enabled=enabled, tokens=tokens, shortfall=shortfall):
                cache, x, layer, forward = self._inference_projection(tokens)
                cache.snapshot_weights = enabled
                cache.budget -= shortfall
                for _ in range(2):
                    self.assertTrue(cache.select(x))
                    self.assertTrue(torch.equal(cache.project(layer, forward, x), x))
                    self.assertFalse(cache.projections)
                    self.assertEqual(cache.reserved, x.nbytes)
                self.assertEqual(forward.call_count, 2)

    @torch.inference_mode()
    def test_budget_shared_by_masks_text_and_projections(self):
        x, layer = self.x, self.layer
        cache = boost.Runtime(2 * x.nbytes, None)
        mask = cache.mask("kept", x.clone)
        self.assertTrue(cache.select(x))
        self.assertEqual(cache.reserved, cache.budget)
        self.assertTrue(torch.equal(cache.project(layer, layer.forward, x), layer(x)))
        self.assertFalse(cache.projections)
        self.assertTrue(torch.equal(cache.mask("oversize", x.clone), x))
        self.assertNotIn("oversize", cache.masks)
        self.assertFalse(cache.select(torch.cat([x, x])))
        self.assertIsNone(cache.text)
        self.assertEqual(cache.reserved, mask.nbytes)
        self.assertIs(cache.mask("kept", self.fail), mask)

    def test_reference_replacement_releases_only_reference_masks(self):
        cache, x = self.runtime, self.x.repeat(1, 512, 1)
        one, two = x.clone(), x.clone()
        base = cache.mask("base", x.clone)
        first = cache.reference_mask(one, (1,), x.clone)
        self.assertIs(cache.reference_mask(one, (1,), self.fail), first)
        cache.reference_mask(one, (2,), x.clone)
        self.assertIsNot(cache.reference_mask(two, (1,), x.clone), first)
        self.assertIs(cache.mask("base", self.fail), base)
        self.assertEqual(cache.reserved, 2 * x.nbytes)

    @torch.inference_mode()
    def test_training_hooks_and_weight_patches_bypass_a_warm_cache(self):
        cache, layer, x = self.runtime, self.layer, self.x.repeat(1, 512, 1)
        cache.select(x)
        cache.project(layer, layer.forward, x)
        native = Mock(wraps=layer.forward)

        def check():
            native.reset_mock()
            cache.project(layer, native, x)
            native.assert_called_once_with(x)

        layer.train()
        check()
        layer.eval()
        with layer.register_forward_pre_hook(lambda *args: None):
            check()
        with layer.register_forward_hook(lambda *args: None):
            check()
        for attr in ("comfy_cast_weights", "comfy_force_forward", "weight_function",
                     "bias_function", "weight_lowvram_function", "forward_comfy_cast_weights"):
            with self.subTest(attr=attr), patch.object(layer, attr, True, create=True):
                check()

    def test_install_respects_existing_and_new_overrides(self):
        layer = self.layer
        model = nn.Sequential(layer)
        with layer.register_forward_hook(lambda *args: None):
            with boost._install(self.runtime, model, ["0"]):
                self.assertNotIn("forward", vars(layer))
        native = layer.forward
        layer.forward = native
        with boost._install(self.runtime, model, ["0"]):
            self.assertIsNot(layer.forward, native)
        self.assertIs(layer.forward, native)
        def replacement(x):
            return x + 1

        with boost._install(self.runtime, model, ["0"]):
            layer.forward = replacement
        with boost._install(self.runtime, model, ["0"]):
            self.assertIs(layer.forward, replacement)
        self.assertIs(layer.forward, replacement)

    @torch.inference_mode()
    def test_wrapper_only_uses_the_owner_and_active_context(self):
        cache, layer, x = self.runtime, self.layer, self.x.repeat(1, 512, 1)
        cache.select(x)
        forward = boost._projection_forward(cache, layer, layer.forward)
        token = boost._frame.set(x)
        self.addCleanup(boost._frame.reset, token)
        with boost.audit_universal_boost() as audit:
            forward(x)
            self.assertFalse(cache.projections)
            owner = boost._live.set(cache)
            self.addCleanup(boost._live.reset, owner)
            forward(x)
            cache.select(x)
            forward(x)
            self.assertTrue(torch.equal(forward(x + 1), layer(x + 1)))
            forward(x.clone())
            with torch.inference_mode(False):
                self.assertTrue(forward(x.clone()).requires_grad)
            self.assertEqual(audit["text_kv_stores"], 1)
            self.assertEqual(audit["text_kv_hits"], 1)

    @torch.inference_mode()
    def test_sample_restores_state_on_success_and_interruption(self):
        # Only admission checks see a simulated CUDA device. All tensors stay on CPU.
        callbacks = SimpleNamespace(ON_PREPARE_STATE=1, ON_APPLY_HOOKS=2)
        extension = SimpleNamespace(CallbacksMP=callbacks)
        patcher = SimpleNamespace(get_all_callbacks=lambda event: [], get_free_memory=lambda device: 2**30)
        inner = SimpleNamespace(diffusion_model=nn.Sequential(self.layer), memory_required=lambda shape: 0)
        guider = SimpleNamespace(model_patcher=patcher, inner_model=inner, conds={"positive": [{}]})
        noise = SimpleNamespace(is_cuda=True, shape=(1, 4, 8, 8), device="cuda")
        sample = boost._Sample(["0"])
        seen = []

        def execute(*args):
            cache = boost.current()
            seen.append(cache)
            self.assertEqual(cache.reserved, 0)
            self.assertTrue(cache.enable_projections(self.x.repeat(1, 512, 1)))
            self.assertIn("forward", vars(self.layer))
            cache.reference_mask(self.x, (1,), self.x.clone)
            cache.select(self.x)
            cache.project(self.layer, self.layer.forward, self.x)
            if len(seen) == 1:
                raise RuntimeError("interrupted")
            return self.x

        def run():
            return sample(execute, guider, [2., 1., 0.], {"model_options": {}}, None, noise)

        with (patch.dict(sys.modules, {"comfy.patcher_extension": extension}),
              patch.object(boost, "_pause", side_effect=nullcontext),
              patch.object(torch.cuda, "current_stream", return_value=None),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run()
            self.assertIsNone(boost.current())
            self.assertNotIn("forward", vars(self.layer))
            self.assertIs(run(), self.x)
        self.assertIsNot(seen[0], seen[1])
        self.assertIsNone(boost.current())
        self.assertNotIn("forward", vars(self.layer))
        for cache in seen:
            self.assertEqual(cache.reserved, 0)
            self.assertFalse(cache.masks)
            self.assertFalse(cache.projections)
            self.assertIsNone(cache.text)
            self.assertIsNone(cache.reference)


if __name__ == "__main__":
    unittest.main()
