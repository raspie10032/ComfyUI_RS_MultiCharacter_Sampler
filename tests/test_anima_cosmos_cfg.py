# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the CFG decision on CPU, independently of the optional GPU kernels."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
cfg = importlib.import_module(root.name + '.anima_boost_cfg')
boost = importlib.import_module(root.name + '.anima_boost')
text = importlib.import_module(root.name + '.anima_boost_text')


class CosmosAttentionTests(unittest.TestCase):
    def setUp(self):
        self.kitchen = SimpleNamespace(container_function=object())
        self.registry = {'comfy_kitchen_int8': self.kitchen}
        self.attention = SimpleNamespace(attention_pytorch=object(), attention_comfy_kitchen_int8=self.kitchen,
                                         _attention_comfy_kitchen_int8_containers=self.kitchen.container_function,
                                         REGISTERED_ATTENTION_FUNCTIONS=self.registry)
        op = object()
        self.core = SimpleNamespace(optimized_attention=self.kitchen, Attention=SimpleNamespace, torch_attention_op=op)
        self.enterContext(patch.dict(sys.modules, {
            'comfy.ldm.cosmos': SimpleNamespace(predict2=self.core),
            'comfy.ldm.modules': SimpleNamespace(attention=self.attention),
        }))
        self.block = SimpleNamespace(forward=SimpleNamespace(rs_anima_boost=True), modules=lambda: (),
                                     self_attn=SimpleNamespace(attn_op=op, comfy_attention=SimpleNamespace(function=None)),
                                     cross_attn=SimpleNamespace(attn_op=op, comfy_attention=SimpleNamespace(function=None)))
        self.net = SimpleNamespace(blocks=[self.block])
        self.options = {'wrappers': {'diffusion_model': {cfg.COSMOS: [object()], boost.BOOST_KEY: [object()]}}}
        self.report = self.options[boost.SAMPLE_LOG] = boost.SampleLog(self.options)

    def test_registered_kitchen_allows_probe_but_not_module_overrides(self):
        self.assertTrue(cfg.stock_cosmos(self.net, self.options))
        self.assertFalse(self.report.reasons)
        self.block.cross_attn.comfy_attention.function = self.kitchen
        self.assertFalse(cfg.stock_cosmos(self.net, self.options))
        self.assertEqual(self.report.reasons, {'custom attention module'})

    def test_registry_entry_and_backend_must_both_match(self):
        replacement = object()
        for backend, registered in ((replacement, self.kitchen), (self.kitchen, replacement),
                                    (replacement, replacement), (self.kitchen, None)):
            with self.subTest(backend=backend, registered=registered):
                self.core.optimized_attention = backend
                self.registry['comfy_kitchen_int8'] = registered
                self.assertFalse(cfg.stock_cosmos(self.net, self.options))
        self.assertEqual(self.report.reasons, {'unsupported default attention'})

    def test_replaced_or_missing_kitchen_container_handler_skips_probe(self):
        self.kitchen.container_function = object()
        self.assertFalse(cfg.stock_cosmos(self.net, self.options))
        del self.attention._attention_comfy_kitchen_int8_containers, self.kitchen.container_function
        self.assertFalse(cfg.stock_cosmos(self.net, self.options))
        self.assertEqual(self.report.reasons, {'unsupported default attention'})

    def test_missing_kitchen_does_not_enable_unknown_backends_or_disable_pytorch(self):
        del self.attention.attention_comfy_kitchen_int8, self.attention.REGISTERED_ATTENTION_FUNCTIONS
        self.core.optimized_attention = None
        self.assertFalse(cfg.stock_cosmos(self.net, self.options))
        self.core.optimized_attention = self.attention.attention_pytorch
        self.assertTrue(cfg.stock_cosmos(self.net, self.options))


class ConvRotTests(unittest.TestCase):
    """Exercise both optional loader layouts without importing a custom node."""

    def setUp(self):
        class LowVramPatch:
            pass

        class INT8LowVramPatch:
            pass

        class LoRAAdapter:
            pass

        self.name = 'test_loader.int8_quant'
        self.fast = SimpleNamespace(Linear=type('Linear', (), {'__module__': self.name}),
                                    dynamic_lora=False, lora_mode='None')
        linear = SimpleNamespace(Linear=torch.nn.Linear)
        self.ops = SimpleNamespace(manual_cast=linear, disable_weight_init=linear,
                                   MixedPrecisionOp=type('MixedPrecisionOp', (), {}),
                                   QuantizedTensor=type('QuantizedTensor', (torch.Tensor,), {}))
        self.enterContext(patch.dict(sys.modules, {
            self.name: SimpleNamespace(Int8TensorwiseOps=self.fast, INT8LowVramPatch=INT8LowVramPatch),
            'comfy': SimpleNamespace(ops=self.ops),
            'comfy.model_patcher': SimpleNamespace(LowVramPatch=LowVramPatch),
            'comfy.weight_adapter': SimpleNamespace(LoRAAdapter=LoRAAdapter),
        }))
        self.fast_patch = INT8LowVramPatch()
        self.native_patch = LowVramPatch()
        for adapter in (self.fast_patch, self.native_patch):
            adapter.key = 'q.weight'
            adapter.patches = {adapter.key: [(1., LoRAAdapter(), 1., None, None)]}

    def test_int8_log_counts_only_loaded_int8_weights(self):
        block = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.assertEqual(boost._int8_label([block]), '')
        cls = self.fast.Linear = type('Linear', (torch.nn.Module,), {'__module__': self.name})
        layer = cls()
        layer._is_quantized = True
        layer.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.int8), requires_grad=False)
        block.append(layer)
        self.assertEqual(boost._int8_label([block]), ' | int8_fast_layers=1')
        block[0].quant_format = 'int8_tensorwise'
        block[0].weight._qdata = torch.ones(4, 4, dtype=torch.int8)
        self.assertEqual(boost._int8_label([block]), ' | int8_fast_layers=1 | int8_native_layers=1')
        layer._is_quantized = False
        self.assertEqual(boost._int8_label([block]), ' | int8_native_layers=1')

    def test_fast_norm_must_be_registered_and_inherit_without_overrides(self):
        base = torch.nn.LayerNorm
        norm = self.fast.LayerNorm = type('LayerNorm', (base,), {'__module__': self.name})
        self.assertTrue(boost._plain_norm_type(norm, (base,)))
        other = type('LayerNorm', (base,), {'__module__': self.name})
        self.assertFalse(boost._plain_norm_type(other, (base,)))
        self.assertFalse(boost._plain_norm_type(norm, (torch.nn.Module,)))
        with patch.object(norm, 'forward', Mock()):
            self.assertFalse(boost._plain_norm_type(norm, (base,)))
        instance = norm(2048, elementwise_affine=False)
        block = SimpleNamespace(layer_norm_self_attn=instance, layer_norm_mlp=instance,
                                layer_norm_cross_attn=instance)
        self.assertTrue(boost._stock_norms(block, (base,)))
        instance.forward_comfy_cast_weights = Mock()
        self.assertFalse(boost._stock_norms(block, (base,)))

    def test_fast_convrot_lora_checks_mode_owner_scale_and_unquantized_projections(self):
        layer = self.fast.Linear()
        layer.weight_lowvram_function = self.fast_patch
        self.fast_patch.module, self.fast_patch.lora_mode = layer, 'None'
        layer.comfy_cast_weights, layer._v, layer.bias = True, object(), None
        layer._is_quantized = layer._is_per_row = layer._use_convrot = True
        layer._convrot_groupsize = 256
        layer.weight_scale = torch.ones(2, 1)
        layer.weight = layer._v_weight = torch.ones(2, 256, dtype=torch.int8)
        layer._v_signature = b'a'
        initial = cfg._lora_state([layer])
        self.assertIsNotNone(initial)
        for obj, name, invalid in ((self.fast, 'dynamic_lora', True), (self.fast, 'lora_mode', 'Stochastic'),
                                   (self.fast_patch, 'module', object()), (self.fast_patch, 'lora_mode', 'Dynamic'),
                                   (layer, '_is_per_row', False), (layer, '_use_convrot', False),
                                   (layer, 'lora_patches', [object()]), (layer, 'weight_scale', None),
                                   (layer, 'weight_lowvram_function', self.native_patch)):
            with self.subTest(name=name), patch.object(obj, name, invalid, create=True):
                self.assertIsNone(cfg._lora_state([layer]))
        layer.weight_scale = layer.weight_scale.clone()
        self.assertNotEqual(initial, cfg._lora_state([layer]))
        layer.weight = layer._v_weight = layer.weight.bfloat16()
        layer._is_quantized = False
        self.assertFalse(cfg._stock_lora(layer))
        layer.weight_lowvram_function = self.native_patch
        self.assertIsNotNone(cfg._lora_state([layer]))

    def test_fast_stochastic_is_text_only_and_requires_matching_baked_mode(self):
        layer = self.fast.Linear()
        layer.weight_lowvram_function = self.fast_patch
        self.fast_patch.module = layer
        self.fast.lora_mode = self.fast_patch.lora_mode = 'Stochastic'
        layer.comfy_cast_weights, layer._v, layer.bias = True, object(), None
        layer._is_quantized = layer._is_per_row = layer._use_convrot = True
        layer.weight_scale = torch.ones(2, 1)
        layer.weight = layer._v_weight = torch.ones(2, 256, dtype=torch.int8)
        layer._v_signature = b'a'
        self.assertIsNone(cfg._lora_state([layer]))
        initial = text._projection_state(layer)
        self.assertIsNotNone(initial)
        for obj, key, value in ((self.fast_patch, 'lora_mode', 'None'), (self.fast, 'dynamic_lora', True),
                                (layer, 'lora_patches', [object()]), (layer, '_v_signature', None),
                                (layer, '_combined_linear', object()), (layer, 'forward', Mock())):
            with self.subTest(key=key), patch.object(obj, key, value, create=True):
                self.assertIsNone(text._projection_state(layer))
        self.fast.lora_mode = self.fast_patch.lora_mode = 'None'
        self.assertNotEqual(initial, text._projection_state(layer))
        self.fast.lora_mode = self.fast_patch.lora_mode = 'Dynamic'
        self.assertIsNone(text._projection_state(layer))

    def test_native_requires_recognized_quantization_and_stable_resident_data(self):
        cls = type('Linear', (torch.nn.Module, self.ops.MixedPrecisionOp), {
            '__module__': 'comfy.ops', '__qualname__': 'mixed_precision_ops.<locals>.MixedPrecisionOps.Linear'})
        layer = cls()
        layer.comfy_cast_weights, layer._v, layer.bias = True, object(), None
        layer.weight_lowvram_function = self.native_patch
        layer._v_signature = b'a'
        layer.quant_format = 'int8_tensorwise'

        def weight():
            w = self.ops.QuantizedTensor(torch.empty(2, 256, dtype=torch.bfloat16))
            w._qdata = torch.zeros(2, 256, dtype=torch.int8)
            w._params = SimpleNamespace(convrot=True, convrot_groupsize=256, scale=torch.ones(2, 1))
            return w

        layer.weight, layer._v_weight = weight(), weight()
        initial = cfg._lora_state([layer])
        self.assertIsNotNone(initial)
        for obj, name, invalid in ((layer, 'quant_format', 'nvfp4'), (layer, '_combined_linear', object()),
                                   (layer, 'pre_quant_scale', torch.ones(1)), (layer.weight._params, 'convrot', False),
                                   (layer._v_weight._params, 'scale', None), (layer, '_v_weight', torch.zeros(1))):
            with self.subTest(name=name), patch.object(obj, name, invalid, create=True):
                self.assertIsNone(cfg._lora_state([layer]))
        layer._v_weight._qdata = layer._v_weight._qdata.clone()
        self.assertNotEqual(initial, cfg._lora_state([layer]))
        layer.quant_format = None
        layer.weight = layer._v_weight = torch.zeros(2, 256, dtype=torch.bfloat16)
        self.assertIsNotNone(cfg._lora_state([layer]))


class CosmosBudgetTests(unittest.TestCase):
    @torch.inference_mode()
    def test_two_row_probe_does_not_spend_the_text_cache_reserve(self):
        mib = 2**20
        host = SimpleNamespace(CallbacksMP=SimpleNamespace(ON_PREPARE_STATE=0, ON_APPLY_HOOKS=1))
        net = torch.nn.Module()
        net.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        inner = SimpleNamespace(diffusion_model=net, memory_required=Mock(return_value=1000 * mib))
        patcher = SimpleNamespace(get_all_callbacks=lambda _: [])
        guider = SimpleNamespace(model_patcher=patcher, inner_model=inner, conds={'pos': [{}], 'neg': [{}]})
        noise = SimpleNamespace(is_cuda=True, device='cuda', shape=(1, 16, 1, 200, 159))
        options = {'wrappers': {'diffusion_model': {cfg.COSMOS: [object()]}}}
        extra = {'model_options': {'transformer_options': options}}

        def run(free, short=False):
            patcher.get_free_memory = lambda _: free * mib
            cache = text.sample_text_kv(lambda *_: options.get(text.TEXT_KV_KEY), guider, range(3),
                                        extra, None, noise, short_text=short)
            self.assertNotIn(text.TEXT_KV_KEY, options)
            return cache

        with (patch.dict(sys.modules, {'comfy.patcher_extension': host}),
              patch.object(cfg, 'stock_cosmos', return_value=True) as stock):
            self.assertIsNone(run(1406))
            report = options[boost.SAMPLE_LOG] = boost.SampleLog(options)
            self.assertIsNone(run(1406))
            self.assertIn('low VRAM, free 1406.0 MiB, need >1406.0 MiB', report.reasons)
            del options[boost.SAMPLE_LOG]
            self.assertIsNone(run(1406, short=True).cosmos_cfg)
            stock.assert_not_called()
            for free in (1407, 1756, 1757):
                cache = run(free)
                self.assertIsInstance(cache.cosmos_cfg, cfg.CosmosCFG)
                self.assertEqual(cache.budget, max(0, free - 1756) * mib)
                inner.memory_required.assert_called_with((2, 16, 2, 200, 159))
            with patch.object(cfg, 'stock_cosmos', side_effect=[False, True]) as gate:
                cache = run(1757)
                self.assertIsNone(cache.cosmos_cfg)
                self.assertTrue(cache.text_only)
                gate.assert_called_with(net, options, text_only=True)
            stock.return_value = False
            self.assertIsNone(run(1500))
            self.assertIsNone(run(1500, short=True).cosmos_cfg)
            stock.return_value = True
            noise.shape = (2, 16, 1, 200, 159)
            self.assertIsNone(run(1500))
            options.clear()
            noise.shape = (1, 16, 1, 200, 159)
            self.assertIsNone(run(1500))

    def test_dynamic_patch_must_be_stock_linear_and_plain_lora(self):
        class LowVramPatch:
            key = 'q_proj.weight'
            patches = {}

        class LoRAAdapter:
            pass

        ops = SimpleNamespace(Linear=torch.nn.Linear)
        modules = {
            'comfy': SimpleNamespace(ops=SimpleNamespace(disable_weight_init=ops, manual_cast=ops)),
            'comfy.model_patcher': SimpleNamespace(LowVramPatch=LowVramPatch),
            'comfy.weight_adapter': SimpleNamespace(LoRAAdapter=LoRAAdapter),
        }
        layer = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        layer.comfy_cast_weights = True
        layer._v = object()
        adapter = layer.weight_lowvram_function = LowVramPatch()
        entry = (1., LoRAAdapter(), 1., None, None)
        with patch.dict(sys.modules, modules):
            self.assertFalse(cfg._stock_lora(layer))
            adapter.patches[adapter.key] = [entry, entry]
            self.assertTrue(cfg._stock_lora(layer))
            for obj, name, value in ((adapter, 'convert_func', Mock()), (adapter, 'set_func', Mock()),
                                     (layer, '_v', None), (layer, 'bias_lowvram_function', Mock()),
                                     (layer, 'weight_lowvram_function', object())):
                with self.subTest(name=name), patch.object(obj, name, value, create=True):
                    self.assertFalse(cfg._stock_lora(layer))
            for invalid in (entry[:4], (1., object(), 1., None, None), (*entry[:3], (0, 1), None),
                            (torch.tensor(1.), *entry[1:]),
                            (*entry[:4], Mock())):
                adapter.patches[adapter.key] = [entry, invalid]
                self.assertFalse(cfg._stock_lora(layer))


class CosmosCFGTests(unittest.TestCase):
    def setUp(self):
        self.audit = {}
        self.cache = cfg.CosmosCFG(self.audit)
        self.x = torch.zeros(2, 2, 2, 3, 4, dtype=torch.bfloat16)
        self.x[:, 1] = 2  # The reference frame differs from the target.
        self.emb = torch.zeros(2, 1, 2048, dtype=self.x.dtype)
        self.offset = torch.zeros(2, 1, 6144, dtype=self.x.dtype)
        self.caption = torch.zeros(2, 8, 1024, dtype=self.x.dtype)
        self.options = {'cond_or_uncond': [1, 0]}
        self.compute = Mock(side_effect=lambda x, c: x.clone())
        self.native = Mock(return_value=self.x.clone())
        self.config = self.enterContext(patch.object(cfg, 'sdpa_configuration', return_value=()))
        matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        self.enterContext(patch.object(torch.backends.cuda, 'matmul', matmul))

    def apply(self, block=0, bundled=False, options=None):
        return self.cache.run(self.compute, self.native, block, self.x, self.emb, self.caption,
                              self.offset, self.options if options is None else options, bundled)

    def test_trial_returns_native_then_shares_both_frames(self):
        self.assertIs(self.apply(), self.native.return_value)
        shared = self.apply()
        self.assertEqual(self.audit, {'cosmos_cfg_verified': 1, 'cosmos_cfg_shared': 1})
        self.assertTrue(shared.is_contiguous())
        self.assertTrue(torch.equal(shared.view(torch.int16), self.x.view(torch.int16)))
        self.native.assert_called_once()
        self.assertEqual(self.compute.call_args.args[0].shape[:2], (1, 2))
        self.assertEqual(self.compute.call_args.args[1].shape[0], 1)
        self.apply(block=1)
        self.apply(bundled=True)
        self.config.return_value = (False,)
        self.apply()
        self.assertEqual(self.native.call_count, 4)

    def test_rejects_one_bit_mismatch_and_remembers_per_block(self):
        self.native.return_value.view(torch.int16)[1, 1, 0, 0, 0] = 1
        for _ in range(2):
            self.assertIs(self.apply(), self.native.return_value)
        self.compute.assert_called_once()
        self.assertEqual(self.native.call_count, 2)
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1})

    @staticmethod
    def mismatch_single(x, caption):
        result = x.clone()
        if x.shape[0] == 1:
            result.view(torch.int16)[0, 0, 0, 0, 0] ^= 1
        return result

    def test_single_row_mismatch_keeps_verified_two_row_boost(self):
        self.compute.side_effect = self.mismatch_single
        self.assertIs(self.apply(bundled=True), self.native.return_value)
        # A preceding shared block can hand off a zero-stride batch.
        self.x = self.x[:1].expand_as(self.x)
        self.assertTrue(torch.equal(self.apply(bundled=True), self.x))
        self.assertTrue(self.compute.call_args.args[0].is_contiguous())
        self.x = self.x.clone()
        self.x[1, 0] += 1
        self.assertTrue(torch.equal(self.apply(bundled=True), self.x))
        self.assertEqual([args[0].shape[0] for args, _ in self.compute.call_args_list], [1, 2, 2, 2])
        self.native.assert_called_once()
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1, 'cosmos_cfg_paired_verified': 1,
                                      'cosmos_cfg_paired': 2})

    def test_two_row_mismatch_or_oom_keeps_native(self):
        for block, failure in enumerate((self.x + 1, torch.OutOfMemoryError('paired probe'))):
            self.compute.side_effect = [self.x[:1] + 1, failure]
            for _ in range(2):
                self.assertIs(self.apply(block, bundled=True), self.native.return_value)
        self.assertEqual(self.compute.call_count, 4)
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1, 'cosmos_cfg_probe_oom': 1})

    def test_two_row_boost_stops_if_page_changes_during_use(self):
        self.cache.dynamic[0] = (object(),)
        self.compute.side_effect = self.mismatch_single
        with patch.object(cfg, '_lora_state', return_value=1) as state:
            self.assertIs(self.apply(bundled=True), self.native.return_value)
            state.side_effect = [1, 2]
            for _ in range(2):
                self.assertIs(self.apply(bundled=True), self.native.return_value)
        self.assertEqual(self.compute.call_count, 3)
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1, 'cosmos_cfg_paired_verified': 1,
                                      'cosmos_cfg_lora_changed': 1})

    def test_no_two_row_probe_if_single_row_trial_changed_lora(self):
        self.cache.dynamic[0] = (object(),)
        self.compute.side_effect = self.mismatch_single
        with patch.object(cfg, '_lora_state', side_effect=[1, 2]):
            self.assertIs(self.apply(bundled=True), self.native.return_value)
        self.compute.assert_called_once()
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1})

    def test_dynamic_lora_requires_stable_residency_and_patch_strength(self):
        self.enterContext(patch.object(cfg, '_stock_lora', return_value=True))
        entry = (1., object(), 1., None, None)
        patcher = SimpleNamespace(key='k', patches={'k': [entry]})
        layer = SimpleNamespace(weight_lowvram_function=patcher, weight_function=[], bias_function=[],
                                _v_weight=self.x, _v_signature=None)
        self.cache.dynamic[0] = (layer,)
        self.assertIs(self.apply(), self.native.return_value)
        layer._v_signature = b'a'
        layer._prefetch = {'signature': None, 'resident': False}
        self.assertIs(self.apply(), self.native.return_value)
        self.compute.assert_not_called()
        layer._prefetch = {'signature': b'a', 'resident': True}
        self.assertIs(self.apply(), self.native.return_value)
        self.apply()
        self.assertEqual(self.audit['cosmos_cfg_shared'], 1)
        patcher.patches['k'] = [(0.5, *entry[1:])]
        self.assertIs(self.apply(), self.native.return_value)
        self.cache.dynamic[1] = (layer,)
        self.apply(block=1)
        layer._v_signature = layer._prefetch['signature'] = b'b'
        self.assertIs(self.apply(block=1), self.native.return_value)
        self.assertEqual(self.audit['cosmos_cfg_lora_changed'], 2)
        self.assertEqual(self.audit['cosmos_cfg_shared'], 1)

    def test_page_reloaded_during_projection_discards_current_shared_result(self):
        layer = object()
        self.cache.dynamic[0] = (layer,)
        with patch.object(cfg, '_lora_state', side_effect=[1, 1, 1, 2]):
            self.assertIs(self.apply(), self.native.return_value)
            self.compute.side_effect = lambda x, c: x + 1
            self.assertIs(self.apply(), self.native.return_value)
            self.assertIs(self.apply(), self.native.return_value)
        self.assertEqual(self.compute.call_count, 2)
        self.assertEqual(self.audit, {'cosmos_cfg_verified': 1, 'cosmos_cfg_lora_changed': 1})

    def test_probe_oom_keeps_completed_native_result_and_disables_only_this_block(self):
        self.compute.side_effect = torch.OutOfMemoryError('probe')
        for _ in range(2):
            self.assertIs(self.apply(), self.native.return_value)
        self.compute.assert_called_once()
        self.assertEqual(self.native.call_count, 2)
        self.compute.side_effect = lambda x, c: x.clone()
        self.apply(block=1)
        self.assertEqual(self.audit, {'cosmos_cfg_probe_oom': 1, 'cosmos_cfg_verified': 1})

    def test_native_oom_and_unrelated_probe_errors_propagate(self):
        self.native.side_effect = torch.OutOfMemoryError('native')
        with self.assertRaisesRegex(torch.OutOfMemoryError, 'native'):
            self.apply()
        self.compute.assert_not_called()
        self.native.side_effect = None
        self.compute.side_effect = RuntimeError('unexpected failure')
        with self.assertRaisesRegex(RuntimeError, 'unexpected failure'):
            self.apply()
        self.assertEqual(self.cache.verified, {})

    def test_signed_zero_or_changed_image_forces_two_rows(self):
        self.apply()
        for tensor in (self.x, self.caption, self.emb, self.offset):
            with self.subTest(shape=tensor.shape):
                tensor[1].flatten()[0] = -0.
                self.apply(options={'cond_or_uncond': [0, 1]})
                self.assertIs(self.compute.call_args.args[0], self.x)
                self.assertIs(self.compute.call_args.args[1], self.caption)
                tensor[1].flatten()[0] = 0.
        self.assertEqual(self.audit, {'cosmos_cfg_verified': 1})

    def test_condition_and_view_live_for_exactly_one_forward(self):
        def call(transformer_options):
            self.apply(options=transformer_options)
            first = self.compute.call_args.args[1]
            self.apply(block=1, options=transformer_options)
            self.assertIs(first, self.compute.call_args.args[1])
            return first.shape[0]

        with patch.object(cfg, 'same_rows', wraps=cfg.same_rows) as compare:
            for value, batch in ((0, 1), (1, 2), (0, 1)):
                self.caption[1, 0, 0] = value
                self.assertEqual(boost._mark_diffusion_call(call, transformer_options=self.options), batch)
            self.assertEqual(compare.call_count, 3)
        self.assertEqual(self.options, {'cond_or_uncond': [1, 0]})

    def test_non_cfg_and_patched_attention_bypass_trial(self):
        for flags in ({'cond_or_uncond': [0, 0]}, {'rs_reference_frame': True},
                      {'optimized_attention_override': object()}):
            self.apply(options={**self.options, **flags})
            self.assertIs(self.compute.call_args.args[0], self.x)
        self.native.assert_not_called()
        self.assertEqual(self.cache.verified, {})

    def test_condition_mismatch_and_probe_failure_have_separate_diagnostics(self):
        self.options['wrappers'] = {'diffusion_model': {cfg.COSMOS: [object()]}}
        report = self.options[boost.SAMPLE_LOG] = boost.SampleLog(self.options)
        report.observe(self.audit)
        report.forward(self.options)
        self.caption[1, 0, 0] = 1
        self.apply()
        report.blocks = 1
        self.assertIn('(conditioning differs)', report.summary())
        self.caption[1, 0, 0] = 0
        self.compute.side_effect = torch.OutOfMemoryError('probe')
        self.apply(options={'cond_or_uncond': [0, 1], boost.SAMPLE_LOG: report})
        report.blocks += 1
        self.assertIn('(conditioning differs, probe OOM=1)', report.summary())
