"""Reference ownership, CFG branches, and exception cleanup invariants."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
package = Path(__file__).resolve().parents[1].name
engine = importlib.import_module(package + '.anima_role_engine')
runtime = importlib.import_module(package + '.anima_role_kv')
routing = importlib.import_module(package + '.routing')
reference = importlib.import_module(package + '.image_reference')
builder = importlib.import_module(package + '.character_builder')


class RoleRoutingTests(unittest.TestCase):
    def test_exclusive_overlap_background_and_disabled_bank(self):
        masks = torch.tensor([[[1, 0, 1, 0]], [[0, 1, 1, 0.]]])
        groups = routing.token_groups(masks, 1, 4, boxes=True)
        # Uniform attention makes ownership numerically observable. Generated
        # values are zero; one-token reference A=2, reference B=6.
        q = k = torch.zeros(1, 4, 1, 1)
        v = torch.zeros_like(q)
        banks = [(torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), n)) for n in (2., 6.)]
        actual = engine.regional_cached_attention(q, k, v, groups, None, banks, [1., 1.])
        torch.testing.assert_close(actual.flatten(), torch.tensor([2/5, 6/5, 8/6, 0.]))
        disabled = engine.regional_cached_attention(q, k, v, groups, None, banks, [0., 1.])
        torch.testing.assert_close(disabled.flatten(), torch.tensor([0., 6/5, 6/5, 0.]))
        # Skipping the dense all-zero target bias must preserve exact results.
        dense = engine.regional_cached_attention(q, k, v, groups, torch.zeros(4, 4), banks, [1., 1.])
        torch.testing.assert_close(actual, dense, rtol=0, atol=0)

    def test_point_regions_preserve_voronoi_partition(self):
        obj = object.__new__(engine.RegionalRoleEngine)
        obj.masks = torch.tensor([[[1., .7, .3, 0.]], [[0., .3, .7, 1.]]])
        obj.device = 'cpu'; obj.grid = None; obj.boxes = False
        obj.configure(0, 30, (1, 4), [2, 2], True)
        self.assertFalse(hasattr(obj.groups, 'cells'))
        self.assertEqual([g.tolist() for g in obj.groups], [[0, 1], [2, 3]])

    def test_role_kv_rejects_fp16_inference_even_on_cached_grid(self):
        obj = object.__new__(runtime.RoleKVRuntime)
        obj.grid = (1, 1)
        with self.assertRaisesRegex(ValueError, 'requires BF16 or FP32 inference'):
            obj.prepare_grid(SimpleNamespace(patch_spatial=2), torch.zeros(1, 16, 1, 2, 2, dtype=torch.float16))

    def test_cfg_keeps_reference_banks_out_of_negative(self):
        obj = object.__new__(runtime.RoleKVRuntime)
        obj.grid = (1, 1); obj.banks = object()
        obj.routing = SimpleNamespace(contexts=[torch.zeros(1, 3, 4)], sigmas=[1., 0.],
                                      audit={'cross_calls': 0, 'self_calls': 0})
        seen = []
        obj.engine = SimpleNamespace(configure=lambda *args: None, net=SimpleNamespace(blocks=[0]))
        def velocity(x, timestep, context, banks):
            seen.append(banks)
            return x
        obj.engine.velocity = velocity
        with patch.object(runtime, 'check_interrupted'):
            obj.forward(None, torch.zeros(2, 16, 1, 2, 2), torch.ones(2), torch.zeros(2, 3, 4),
                        transformer_options={'cond_or_uncond': [0, 1], 'sigmas': [1.]})
        self.assertIs(seen[0], obj.banks)
        self.assertIsNone(seen[1])

    def test_snapref_respects_slot_ownership_weight_and_negative_cfg(self):
        module = importlib.import_module(package + '.anima_snapref')
        obj = object.__new__(module.SnapRefRuntime)
        masks = torch.tensor([[[1., 0., 1., 0.]], [[0., 1., 1., 0.]]])
        groups = routing.token_groups(masks, 1, 4, boxes=True)
        q = k = v = torch.zeros(2, 4, 1, 1)
        obj.banks = {slot: [(torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), value))]
                     for slot, value in enumerate((2., 6.))}
        obj.strengths = [1., .5]
        actual = obj.attention(q, k, v, groups, q.new_zeros(4, 4), [1, 0], 0)
        torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]))
        torch.testing.assert_close(actual[1].flatten(), torch.tensor([2/5, 3/4.5, 5/5.5, 0.]))

    def test_snapref_mix_reads_style_once_in_every_cell_at_the_selected_depth(self):
        module = importlib.import_module(package + '.anima_snapref')
        obj = module.SnapRefRuntime(
            [(0, SimpleNamespace(character_id=2, mode='char', strength=1.)),
             (1, SimpleNamespace(character_id=4, mode='cs', strength=.5)),
             (None, SimpleNamespace(mode='style', strength=.5))],
            {}, None, Path('snapref_v2s_pre1.safetensors'), 2, {})
        groups = routing.token_groups(torch.tensor([[[1., 0., 1., 0.]], [[0., 1., 1., 0.]]]), 1, 4, boxes=True)
        q = k = v = torch.zeros(2, 4, 1, 1)
        obj.banks = {slot: [(torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), value))] * 11
                     for slot, value in ((0, 2.), (1, 6.), (None, 8.))}
        obj.style_start = 10
        self.assertEqual(obj.audit['slots'], {'2': 'char', '4': 'cs'})
        for block, expected in [(9, [2/5, 3/4.5, 5/5.5, 0.]), (10, [6/5.5, 7/5, 9/6, 4/4.5])]:
            actual = obj.attention(q, k, v, groups, q.new_zeros(4, 4), [0, 1], block)
            torch.testing.assert_close(actual[0].flatten(), torch.tensor(expected))
            torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]))

    def test_snapref_style_branch_runs_only_in_style_prefill(self):
        module = importlib.import_module(package + '.anima_snapref')
        obj = module.SnapRefRuntime([], {}, None, Path('adapter'), 1, {})
        linear = torch.nn.Linear(1, 1, bias=False)
        linear.weight.data.zero_()
        ref = [torch.ones(1, 1), torch.ones(1, 1), 2.]
        style = [torch.ones(1, 1), torch.ones(1, 1), 3.]
        obj.weights = {'ref': [(linear, ref, {'style': style})], 'tgt': [(linear, ref, {})]}
        for stream, mode, expected in [('ref', 'char', 2.), ('ref', 'style', 5.), ('tgt', None, 2.)]:
            with obj.lora(stream, mode=mode):
                self.assertEqual(linear(torch.ones(1, 1)).item(), expected)
            self.assertEqual(linear(torch.ones(1, 1)).item(), 0.)

    def test_snapref_style_survives_builder_roundtrip_and_can_be_cleared(self):
        image = torch.zeros(1, 32, 64, 3)
        style_node = reference.RSAnimaSnapRefStyle()
        styled, = style_node.apply(image)
        prompts, = builder.RSMultiCharacterPrompt().apply(character_count=1, building_pipe=styled, character1='adult woman')
        pipe = builder.finalize(prompts)
        self.assertIs(pipe.snapref_style, styled.snapref_style)
        self.assertEqual(pipe.snapref_style.mode, 'style')
        self.assertIsNone(pipe.characters[0].reference)
        cleared, = style_node.apply(None, strength=0., building_pipe=pipe)
        self.assertIsNone(builder.finalize(cleared).snapref_style)
        self.assertIsNotNone(pipe.snapref_style)

    def test_exception_restores_model_forward_and_releases_caches(self):
        obj = object.__new__(runtime.RoleKVRuntime)
        original = lambda *args: None
        obj.net = SimpleNamespace(_forward=original)
        obj.audit = {}; obj.engine = object(); obj.banks = object(); obj.grid = (2, 2)
        obj.latents = {0: object()}; obj.pose_latents = {0: object()}
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            with obj.sampling():
                self.assertIs(obj.net._forward, original)
                raise RuntimeError('interrupted')
        self.assertIs(obj.net._forward, original)
        self.assertIsNone(obj.engine); self.assertIsNone(obj.banks)
        self.assertIsNone(obj.grid); self.assertEqual(obj.latents, {})
        self.assertEqual(obj.pose_latents, {})
        self.assertTrue(obj.audit['cache_released'])

    def test_role_method_does_not_change_old_widget_order_or_disabled_input(self):
        schema = reference.RSMultiCharacterReference.INPUT_TYPES()
        self.assertEqual(list(schema['required']), ['image', 'character_id', 'resolution', 'strength', 'enabled'])
        self.assertEqual(schema['optional']['anima_method'][1]['default'], 'reference_frame')
        p = builder.update_slot(None, 1, prompt='adult woman')
        p = reference.RSMultiCharacterReference().apply(torch.zeros(1, 64, 64, 3), building_pipe=p, anima_method='role_kv')[0]
        self.assertIsInstance(p.slots[0].reference, reference.RoleKVImageReference)
        p = reference.RSMultiCharacterReference().apply(None, building_pipe=p, anima_method='role_kv', enabled=False)[0]
        self.assertIsNone(p.slots[0].reference)
        self.assertEqual(p.slots[0].prompt, 'adult woman')

    def test_v3_pose_keeps_its_own_pixels_and_requires_v3(self):
        image = torch.zeros(1, 64, 32, 3)
        pose = torch.ones(1, 32, 64, 3)
        node = reference.RSMultiCharacterReference()
        pipe, = node.apply(image, anima_method='role_kv_v3', pose_image=pose)
        ref = pipe.slots[0].reference
        self.assertEqual(ref.version, 'v3')
        self.assertGreater(ref.pose.size[0], ref.pose.size[1])
        self.assertNotEqual(ref.source, ref.pose.source)
        with self.assertRaisesRegex(ValueError, 'role_kv_v3'):
            node.apply(image, anima_method='role_kv_v2', pose_image=pose)


if __name__ == '__main__':
    unittest.main()
