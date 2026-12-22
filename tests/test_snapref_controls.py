import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
controls = importlib.import_module(root.name + '.snapref_controls')
snap = importlib.import_module(root.name + '.anima_snapref')
moss = importlib.import_module(root.name + '.moss_snapref')


class Controls(unittest.TestCase):
    def setUp(self):
        self.images = torch.zeros(2, 32, 48, 3)
        self.mix = controls.RSSnapRefMix()

    def test_groups(self):
        pipe, = self.mix.apply(image_1=self.images, image_2=self.images, weight_2=0)
        ref = pipe.slots[0].reference
        self.assertEqual(len(ref.additional), 1)
        with self.assertRaises(ValueError):
            snap.select_snapref('auto', True, [(0, ref)], None)
        style, = self.mix.apply(target='style', building_pipe=pipe, image_1=self.images, weight_1=.7)
        self.assertIs(style.slots[0].reference, ref)
        self.assertEqual(style.snapref_style.additional[0].strength, .7)
        self.assertEqual(style.snapref_style.mode, 'style')

    def test_moss(self):
        pipe, = self.mix.apply(target='moss', image_1=self.images[:1], image_2=self.images,
                               weight_2=.5, background='keep')
        ref = pipe.slots[0].reference
        bias = moss.MossSnapRefRuntime.key_bias((ref, *ref.additional), (2,1,1), 'cpu', torch.float32)
        torch.testing.assert_close(bias.flatten(), torch.tensor([1.,1.,.5,.5]).log())
        self.assertEqual(ref.background, 'keep')

    def test_fidelity(self):
        self.assertEqual(controls.Guidance(fidelity=.25).negative_scale, .75)
        self.assertEqual(controls.Guidance(ref_in_uncond=True).negative_scale, 1.)
        self.assertEqual(controls.Guidance(ref_guidance_on=True).negative_scale, 1.)

    def test_cache(self):
        pipe, = self.mix.apply(image_1=self.images)
        ref = pipe.slots[0].reference
        x = torch.zeros(1, 16, 1, 16, 16)
        cond = (x, dict(t5xxl_ids=x, t5xxl_weights=x))
        runtime = snap.SnapRefRuntime([(0,ref)], {0:x, (0,0):x}, cond, Path('adapter'), 1, {})
        runtime.weights = {}
        runtime.prefill = Mock(return_value=[(x, x)])
        net = SimpleNamespace(patch_spatial=2, preprocess_text_embeds=Mock(return_value=x))
        for tensor in (x, x, x[..., :8]):
            runtime.prepare_grid(net, tensor, [0])
        self.assertEqual(runtime.prefill.call_count, 2)
        self.assertIs(runtime.banks[0], runtime.banks[0,0])

    def test_roles_and_log_strength(self):
        pipe, = self.mix.apply(image_1=self.images[:1], image_2=self.images, role_2='style',
                               weight_2=.25, anima_log_strength=1.)
        self.assertAlmostEqual(pipe.snapref_style.strength * 4, pipe.slots[0].reference.strength)
        self.assertEqual(len(pipe.snapref_style.additional), 1)
        self.assertIs(self.mix.apply(building_pipe=pipe, image_1=self.images, weight_1=0)[0], pipe)

    def test_duplicate_moss_encoding_keeps_weights(self):
        pipe, = self.mix.apply(target='moss', image_1=self.images[:1], image_2=self.images[:1],
                               weight_2=.25, background='keep')
        vae = Mock()
        vae.encode.side_effect = lambda x: torch.zeros(1, 128, x.shape[1]//16, x.shape[2]//16)
        a,b = moss.Reference.encode_groups([(0, pipe.slots[0].reference)], vae, lambda x:x)
        self.assertIs(a.latent, b.latent)
        self.assertEqual((a.weight, b.weight), (1., .25))
        vae.encode.assert_called_once()

    def test_anima_uses_lanczos_input_bytes(self):
        pipe, = self.mix.apply(image_1=self.images[:1] + .5)
        self.assertEqual(pipe.slots[0].reference.image().tobytes(), bytes([127]) * (32 * 48 * 3))

    def test_full_canvas_reference_first(self):
        pipe, = self.mix.apply(image_1=self.images[:1])
        ref = pipe.slots[0].reference
        runtime = snap.SnapRefRuntime([(0, ref)], {}, None, Path('adapter'), 1, {})
        gen = torch.Generator().manual_seed(123)
        q, k, v = torch.randn(3, 1, 17, 2, 16, generator=gen)
        rk, rv = torch.randn(2, 1, 5, 2, 16, generator=gen)
        runtime.banks[0] = [(rk.transpose(1, 2), rv.transpose(1, 2))]
        actual = runtime.attention(q, k, v, [torch.arange(17)], None, [0], 0)
        expected = snap.sdpa(q, torch.cat([rk, k], 1), torch.cat([rv, v], 1), q.new_zeros(1, 22))
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def test_regional_target_first(self):
        pipe, = self.mix.apply(image_1=self.images[:1])
        runtime = snap.SnapRefRuntime([(0, pipe.slots[0].reference)], {}, None, Path('adapter'), 2, {})
        gen = torch.Generator().manual_seed(123)
        q, k, v = torch.randn(3, 1, 17, 2, 16, generator=gen)
        rk, rv = torch.randn(2, 1, 5, 2, 16, generator=gen)
        runtime.banks[0] = [(rk.transpose(1, 2), rv.transpose(1, 2))]
        groups = [torch.arange(8), torch.arange(8, 17)]
        actual = runtime.attention(q, k, v, groups, None, [0], 0)
        left = snap.sdpa(q[:, :8], torch.cat([k, rk], 1), torch.cat([v, rv], 1), q.new_zeros(1, 22))
        right = snap.sdpa(q[:, 8:], k, v, q.new_zeros(1, 17))
        expected = torch.cat([left, right], 1)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def test_guidance_without_unconditional_prediction(self):
        from unittest.mock import patch
        pos = torch.ones(1, 1, 2, 2)
        args = dict(denoised=pos, cond_denoised=pos, cond='positive', uncond=None,
                    sigma=None, model=None, input=pos, model_options={})
        samplers = SimpleNamespace(calc_cond_batch=Mock(return_value=[torch.zeros_like(pos)]))
        with patch.dict(sys.modules, {'comfy.samplers': samplers}):
            result = controls.Guidance(ref_guidance=2., correction='none').post_cfg(args)
        self.assertEqual(samplers.calc_cond_batch.call_args.args[1], ['positive'])
        self.assertTrue(torch.equal(result, 2 * pos))

    def test_cfg_slicing(self):
        attention = importlib.import_module(root.name + '.snapref_attention')
        options = dict(cond_or_uncond=[1, 0], uuids=['a', 'b'], sigmas=torch.tensor([2., 3.]))
        args = dict(transformer_options=options, mask=torch.tensor([[1], [2]]))
        row = attention._chunk_kwargs(args, slice(1, 2), 2, 1, 2)
        self.assertEqual(row['transformer_options']['cond_or_uncond'], [0])
        self.assertEqual(row['transformer_options']['uuids'], ['b'])
        self.assertEqual(row['transformer_options']['sigmas'].tolist(), [3.])
        self.assertEqual(row['mask'].tolist(), [[2]])
        self.assertEqual(options['cond_or_uncond'], [1, 0])
