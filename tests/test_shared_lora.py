"""Numerical regressions for the explicit experimental shared-layer backend."""
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

PKG = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@unittest.skipUnless(os.environ.get('RS_MC_TEST_COMFYUI'), 'Requires native ComfyUI')
class SharedLoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ['RS_MC_TEST_COMFYUI'])
        from comfy.cli_args import args
        args.cpu = True
        cls.s = importlib.import_module(PKG + '.shared_lora')
        cls.b = importlib.import_module(PKG + '.lora_bypass')
        from comfy.weight_adapter.lora import LoRAAdapter
        try:
            from comfy.weight_adapter.bypass import BypassForwardHook
            from comfy.model_base import Anima
        except ImportError:
            raise unittest.SkipTest('This core predates native shared LoRA support')
        if not callable(getattr(LoRAAdapter, 'h', None)):
            raise unittest.SkipTest('This core predates native LoRA delta support')
        cls.adapter_type = LoRAAdapter

    def setUp(self):
        torch.manual_seed(14)
        self.shared = self.s.SharedRegionalLora.__new__(self.s.SharedRegionalLora)
        self.shared.mask_cache = {}
        self.shared.audit = {'base_layer_calls': 0, 'adapter_calls': 0}
        self.up, self.down = torch.randn(8, 2) * .2, torch.randn(2, 8) * .2
        self.adapter = self.adapter_type(set(), (self.up, self.down, 2., None, None, None))
        self.adapter.multiplier = 1.
        self.adapter.is_conv = False
        self.mask = torch.tensor([[1., 1., 0., 0.], [1., 1., 0., 0.]])
        self.strengths = [1., 0.]

    def test_hidden_point_has_no_spatial_delta_but_keeps_caption(self):
        from comfy.model_base import Anima
        router = importlib.import_module(PKG + '.engine').AnimaRouting
        routing = router([], None, "character_first", {}, 1)
        model = SimpleNamespace(model=Anima.__new__(Anima), get_all_wrappers=lambda _: [routing.forward])
        plan = SimpleNamespace(layer_paths=['blocks.0.mlp.layer1'], supports_shared=True)
        loras = SimpleNamespace(hooks=[object(), None], bypasses={'a': (plan, None)},
                                audit=[dict(character=1, name='a', strength_model=.75)])
        regions = [SimpleNamespace(bbox=None), SimpleNamespace(bbox=(0, 0, 1, 1))]
        shared = self.s.SharedRegionalLora(loras, model, torch.ones(2, 2, 4), regions)
        (_, mask, strengths), = shared.entries
        self.assertFalse(mask.any())
        self.assertEqual(strengths, [.75, 0.])

    def test_fp8_storage_does_not_round_shared_lora_or_follow_default_device(self):
        layer = torch.nn.Linear(8, 8, bias=False)
        layer.weight = torch.nn.Parameter(layer.weight.to(torch.float8_e4m3fn), requires_grad=False)
        layer.forward = lambda x: F.linear(x, layer.weight.to(x))
        self.adapter.rs_mc_full_shape = (8, 8)
        runtime = SimpleNamespace(get_submodule=lambda path: layer)
        plan = SimpleNamespace(layer_paths=['blocks.0.mlp.layer1'], layers=[(layer, self.adapter, self.adapter.weights)])
        self.shared.entries = [(plan, self.mask, self.strengths)]
        with patch('comfy.model_management.get_torch_device', return_value=torch.device('meta')):
            with self.shared.installed(runtime, (2, 4), [2, 3, 3]):
                for dtype in (torch.float32, torch.bfloat16, torch.float32):
                    x = torch.randn(1, 8, 8).to(dtype)
                    delta = F.linear(F.linear(x, self.down.to(x)), self.up.to(x))
                    expected = F.linear(x, layer.weight.to(x)) + delta * self.mask.to(x).flatten()[None, :, None]
                    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

    def test_semantic_roles_reject_unknown_even_if_shape_matches(self):
        for name in ('self_attn.q_proj', 'self_attn.k_proj', 'cross_attn.q_proj', 'cross_attn.output_proj', 'mlp.layer1', 'mlp.layer2'):
            self.assertEqual(self.s.layer_role('blocks.2.' + name), 'image')
        for name in ('k_proj', 'v_proj'):
            self.assertEqual(self.s.layer_role('blocks.2.cross_attn.' + name), 'text')
        for name in ('llm_adapter.blocks.2.mlp.0', 't_embedder.1.linear_1', 'blocks.1.adaln_modulation_mlp.1'):
            with self.assertRaises(ValueError):
                self.s.layer_role(name)

    def test_image_delta_is_spatial_and_base_is_called_once(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 8, 8)
        calls = []
        def original(x):
            calls.append(1)
            return layer(x)
        got = self.shared.layer_forward(original, [(self.adapter, self.mask, self.strengths)], 'image', (2, 4), [2, 3, 3], x)
        delta = F.linear(F.linear(x, self.down), self.up)
        expected = layer(x) + delta * self.mask.flatten()[None, :, None]
        torch.testing.assert_close(got, expected)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got[:, [2, 3, 6, 7]], layer(x)[:, [2, 3, 6, 7]], rtol=0, atol=0)

    def test_five_dimensional_mlp_and_fractional_negative_strength(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 1, 2, 4, 8)
        mask = self.mask * -.7
        got = self.shared.layer_forward(layer, [(self.adapter, mask, [-.7, 0.])], 'image', (2, 4), [2, 3, 3], x)
        torch.testing.assert_close(got, layer(x) + F.linear(F.linear(x, self.down), self.up) * mask[None, None, :, :, None])

    def test_caption_length_equal_to_image_tokens_does_not_use_image_mask(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 8, 8)
        got = self.shared.layer_forward(layer, [(self.adapter, self.mask, [1., 0.])], 'text', (2, 4), [2, 3, 3], x)
        weights = x.new_tensor([.5, .5, 1., 1., 1., 0., 0., 0.])
        torch.testing.assert_close(got, layer(x) + F.linear(F.linear(x, self.down), self.up) * weights[None, :, None])

    def test_two_adapters_share_base_and_zero_preserves_output(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(1, 8, 8)
        inverse = 1 - self.mask
        got = self.shared.layer_forward(layer, [(self.adapter, self.mask, [1., 0.]), (self.adapter, inverse, [0., 1.])], 'image', (2, 4), [2, 3, 3], x)
        torch.testing.assert_close(got, layer(x) + F.linear(F.linear(x, self.down), self.up))
        self.assertEqual(self.shared.audit['base_layer_calls'], 1)
        zero = torch.zeros_like(self.mask)
        got = self.shared.layer_forward(layer, [(self.adapter, zero, [0., 0.])], 'image', (2, 4), [2, 3, 3], x)
        torch.testing.assert_close(got, layer(x), rtol=0, atol=0)

    def test_actual_runtime_delegate_and_failure_restore_exact_attributes(self):
        from comfy import ops
        module = ops.manual_cast.Linear(8, 8)
        with torch.no_grad():
            module.weight.normal_(std=.2)
            module.bias.normal_(std=.1)
        self.adapter.rs_mc_full_shape = (8, 8)
        runtime = torch.nn.Module()
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        block.mlp.layer1 = module
        runtime.blocks = torch.nn.ModuleList([block])
        plan = SimpleNamespace(layer_paths=['blocks.0.mlp.layer1'], layers=[(None, self.adapter, self.adapter.weights)])
        self.shared.entries = [(plan, self.mask, [1., 0.])]
        x = torch.randn(1, 8, 8)
        before = module(x)
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            with self.shared.installed(runtime, (2, 4), [2, 3, 3]):
                self.assertFalse(torch.equal(module(x), before))
                raise RuntimeError('cancelled')
        torch.testing.assert_close(module(x), before, rtol=0, atol=0)
        self.assertNotIn('forward', module.__dict__)
        self.assertNotIn('comfy_force_forward', module.__dict__)
        self.assertEqual(self.shared.audit['base_layer_calls'], 1)

    def test_cleanup_releases_factors_and_masks_on_failure(self):
        released = []
        self.shared.entries = [(SimpleNamespace(release=lambda: released.append(True)), self.mask, [1., 0.])]
        self.shared.mask_cache['test'] = torch.ones(2)
        def fail():
            raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            self.shared.sample(fail)
        self.assertEqual(released, [True])
        self.assertFalse(self.shared.mask_cache)

    def test_sdxl_roles_use_architecture_not_shapes(self):
        for prefix in ['input_blocks.4.1', 'middle_block.1', 'output_blocks.2.1']:
            for name in ['attn2.to_k', 'attn2.to_v']:
                self.assertEqual(self.s.layer_role(prefix + '.transformer_blocks.0.' + name), 'text')
            for name in ['attn1.to_k', 'attn2.to_q', 'attn2.to_out.0', 'ff.net.0.proj', 'ff.net.2']:
                self.assertEqual(self.s.layer_role(prefix + '.transformer_blocks.0.' + name), 'image')
            self.assertEqual(self.s.layer_role(prefix + '.proj_in'), 'image')
        with self.assertRaises(ValueError):
            self.s.layer_role('input_blocks.4.0.emb_layers.1')

    def test_sdxl_multi_resolution_image_deltas(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 2, 8)
        got = self.shared.sdxl_layer_forward(layer, [(self.adapter, self.mask, [1., 0.])], 'image', (2, 4), [2, 3, 3], x)
        delta = F.linear(F.linear(x, self.down), self.up)
        torch.testing.assert_close(got, layer(x) + delta * x.new_tensor([1., 0.])[None, :, None])

    def test_sdxl_caption_tokens_never_use_spatial_shape(self):
        layer = torch.nn.Linear(8, 8)
        x = torch.randn(2, 8, 8)
        got = self.shared.sdxl_layer_forward(layer, [(self.adapter, self.mask, [1., 0.])], 'text', (2, 4), [2, 3, 3], x)
        expected = layer(x) + F.linear(F.linear(x, self.down), self.up) * x.new_tensor([.5, .5, 1., 1., 1., 0., 0., 0.])[None, :, None]
        torch.testing.assert_close(got, expected)

    def test_modes_select_shared_or_independent_without_mutating_sources(self):
        from unittest.mock import Mock
        from comfy.hooks import HookGroup, WeightHook
        from comfy.model_base import Anima
        regional = importlib.import_module(PKG + '.regional_lora')
        loras = regional.RegionalLoras.__new__(regional.RegionalLoras)
        loras.hooks = [HookGroup(), HookGroup()]
        for group in loras.hooks:
            group.add(WeightHook())
        loras.install = Mock()
        model = SimpleNamespace(model=Anima.__new__(Anima))
        masks = torch.stack((self.mask, 1 - self.mask))
        regions = [SimpleNamespace(bbox=None), SimpleNamespace(bbox=None)]
        positive, negative = [[torch.randn(1, 3, 8), {}]], [[torch.randn(1, 2, 8), {}]]
        with patch.object(self.s, 'SharedRegionalLora') as shared:
            got = loras.condition_pair(model, positive, negative, masks, regions, mode='normal')
            self.assertIs(got[0], positive)
            shared.return_value.install.assert_called_once_with(model)
            loras.install.assert_not_called()
            self.assertEqual(loras.execution['effective'], 'normal')
        with patch.object(self.s, 'SharedRegionalLora', side_effect=AssertionError('must not share')):
            got = loras.condition_pair(model, positive, negative, masks, regions, mode='precision')
        self.assertEqual(loras.execution['effective'], 'precision')
        self.assertEqual(len(got[0]), 2)
        for cond, hook in zip(got[0], loras.hooks):
            self.assertIs(cond[1]['hooks'], hook)
        torch.testing.assert_close(sum(v[1]['mask'] for v in got[0]), torch.ones_like(masks[:1]))
        self.assertEqual(positive[0][1], {})
        self.assertEqual(negative[0][1], {})

    def test_normal_falls_back_for_capability_limits_but_not_runtime_bugs(self):
        from unittest.mock import Mock
        from comfy.hooks import HookGroup, WeightHook
        regional = importlib.import_module(PKG + '.regional_lora')
        loras = regional.RegionalLoras.__new__(regional.RegionalLoras)
        loras.hooks = [HookGroup()]
        loras.hooks[0].add(WeightHook())
        loras.install = Mock()
        model = SimpleNamespace()
        cond = [[torch.randn(1, 3, 8), {}]]
        masks = torch.ones(1, 2, 4)
        regions = [SimpleNamespace(bbox=None)]
        with patch.object(self.s, 'SharedRegionalLora', side_effect=self.s.SharedLoraUnsupported('unsupported adapter')):
            got = loras.condition_pair(model, cond, cond, masks, regions, mode='normal')
        self.assertEqual(loras.execution, {'requested': 'normal', 'effective': 'precision', 'fallback_reason': 'unsupported adapter'})
        self.assertIs(got[0][0][1]['hooks'], loras.hooks[0])
        for error in [RuntimeError('runtime failure'), ValueError('router mismatch')]:
            with patch.object(self.s, 'SharedRegionalLora', side_effect=error):
                with self.assertRaisesRegex(type(error), str(error)):
                    loras.condition_pair(model, cond, cond, masks, regions, mode='normal')

    def test_clip_only_and_invalid_modes_do_not_install_model_wrappers(self):
        from unittest.mock import Mock
        regional = importlib.import_module(PKG + '.regional_lora')
        loras = regional.RegionalLoras.__new__(regional.RegionalLoras)
        loras.hooks = [None]
        loras.install = Mock()
        positive, negative = [], []
        for mode in regional.LORA_MODES:
            got = loras.condition_pair(None, positive, negative, None, None, mode=mode)
            self.assertIs(got[0], positive)
            self.assertIs(got[1], negative)
            self.assertEqual(loras.execution['effective'], 'none')
        loras.install.assert_not_called()
        with self.assertRaises(ValueError):
            loras.condition_pair(None, positive, negative, None, None, mode='typo')


@unittest.skipUnless(os.environ.get('RS_MC_TEST_COMFYUI'), 'Requires native ComfyUI')
class SharedLoraCoreCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ['RS_MC_TEST_COMFYUI'])
        from comfy.cli_args import args
        args.cpu = True
        cls.regional = importlib.import_module(PKG + '.regional_lora')

    def test_missing_native_bypass_falls_back_before_model_or_router_setup(self):
        from unittest.mock import Mock
        from comfy.hooks import HookGroup, WeightHook
        loras = self.regional.RegionalLoras.__new__(self.regional.RegionalLoras)
        loras.hooks = [HookGroup()]
        loras.hooks[0].add(WeightHook())
        loras.install = Mock()
        model = SimpleNamespace()
        cond = [[torch.randn(1, 3, 8), {}]]
        masks = torch.ones(1, 2, 4)
        regions = [SimpleNamespace(bbox=None)]
        with patch.dict(sys.modules, {'comfy.weight_adapter.bypass': None}):
            got = loras.condition_pair(model, cond, cond, masks, regions, mode='normal')
        self.assertEqual(loras.execution['effective'], 'precision')
        self.assertIn('native LoRA bypass', loras.execution['fallback_reason'])
        loras.install.assert_called_once_with(model)
        self.assertIs(got[0][0][1]['hooks'], loras.hooks[0])
        self.assertIs(got[1][0][1]['hooks'], loras.hooks[0])
        self.assertEqual(cond[0][1], {})

    def test_actual_core_without_native_bypass_uses_weight_hooks(self):
        from comfy.model_base import SDXL
        from comfy.weight_adapter.lora import LoRAAdapter
        bypass = importlib.import_module(PKG + '.lora_bypass')
        try:
            from comfy.weight_adapter.bypass import BypassForwardHook
        except ImportError:
            pass
        else:
            self.skipTest('This core provides native bypass')
        base = SDXL.__new__(SDXL)
        # Keep this lightweight fixture a valid Module: packed-weight detection
        # walks its children before falling back on cores without native bypass.
        torch.nn.Module.__init__(base)
        model = SimpleNamespace(model=base)
        adapter = LoRAAdapter(set(), (torch.ones(8, 2), torch.ones(2, 8), 2., None, None, None))
        plan, reason = bypass.prepare_bypass(model, {'diffusion_model.0.weight': adapter})
        self.assertIsNone(plan)
        self.assertEqual(reason, 'core_without_bypass')
