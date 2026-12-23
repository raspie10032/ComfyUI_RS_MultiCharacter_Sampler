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

    def test_moss_v4_keeps_existing_socket_indices(self):
        optional = self.mix.INPUT_TYPES()['optional']
        sockets = [name for name in optional if name.startswith(('image_', 'mask_'))]
        self.assertEqual(sockets, ['image_1', 'mask_1', 'image_2', 'mask_2',
                                   'image_3', 'mask_3', 'image_4', 'mask_4',
                                   'image_5', 'image_6', 'image_7', 'image_8',
                                   'mask_5', 'mask_6', 'mask_7', 'mask_8'])

    def test_moss_v4_mix_branches_share_vae_and_keep_separate_scales(self):
        pipe, = self.mix.apply(target='moss_v4_fp8', image_1=self.images[:1], role_1='cs',
                               image_8=self.images[:1]+1, role_8='char', weight_1=.5,
                               multi_character=True, moss_mode='Mix', style_share=.25,
                               background='keep')
        vae = Mock()
        vae.encode.side_effect = lambda x: torch.zeros(1, 128, x.shape[1]//16, x.shape[2]//16)
        refs = moss.Reference.encode_groups([(0, pipe.slots[0].reference)], vae, lambda x:x)
        self.assertEqual([r.branch for r in refs], ['multi','multi','style'])
        self.assertEqual([r.strength for r in refs], [.75,.75,.125])
        self.assertIs(refs[0].latent, refs[2].latent)
        self.assertEqual(vae.encode.call_count, 2)
        self.assertTrue(all(r.adapter == 'moss_snapref_v4_fp8' for r in refs))

    def test_moss_v4_inputs_and_endpoints(self):
        images = self.images.repeat(4,1,1,1)
        with self.assertRaises(ValueError):
            self.mix.apply(target='moss_v4', image_1=images, image_8=images)
        for share, expected in [(0., 'char'), (1., 'style')]:
            pipe, = self.mix.apply(target='moss_v4', image_1=images, style_share=share,
                                   background='keep', moss_mode='Character & Style')
            vae = Mock()
            vae.encode.side_effect = lambda x: torch.zeros(1,128,x.shape[1]//16,x.shape[2]//16)
            refs = moss.Reference.encode_groups([(0, pipe.slots[0].reference)], vae, lambda x:x)
            self.assertEqual([r.branch for r in refs], [expected]*8)
            vae.encode.assert_called_once()

    def test_v41_independent_gains(self):
        options = self.mix.INPUT_TYPES()['optional']
        self.assertEqual(list(options)[-3:], ['multi_character', 'character_strength', 'style_strength'])
        self.assertEqual(options['style_share'][1]['default'], -1.)
        for target in ('moss_v4', 'moss_v4_fp8'):
            def gains(**kw):
                pipe, = self.mix.apply(target=target, image_1=self.images[:1], strength=.8,
                    moss_mode='Character & Style', background='keep', **kw)
                vae = Mock()
                vae.encode.return_value = torch.zeros(1, 128, 2, 3)
                refs = moss.Reference.encode_groups([(0, pipe.slots[0].reference)], vae, lambda x:x)
                vae.encode.assert_called_once()
                return {r.branch:r.strength for r in refs}
            self.assertEqual(gains(), {'char':.4, 'style':.4})
            self.assertEqual(gains(style_share=-1), {'char':.8, 'style':.8})
            self.assertEqual(gains(character_strength=1, style_strength=2), {'char':.8, 'style':1.6})
            self.assertEqual(gains(character_strength=0), {'style':.8})
            self.assertEqual(gains(style_strength=0), {'char':.8})
            self.assertEqual(gains(style_share=.35), gains(character_strength=.65, style_strength=.35))
            self.assertEqual(gains(style_share=.25, style_strength=2), gains(style_share=.25))
            for value in (-.1, 2.1, float('nan'), float('inf')):
                with self.assertRaises(ValueError):
                    gains(character_strength=value)

    def test_v41_disabled_roles_and_single_role_mix(self):
        pipe, = self.mix.apply()
        for role, c, s in [('cs',0,0), ('char',0,1), ('style',1,0)]:
            out, = self.mix.apply(target='moss_v4', building_pipe=pipe, moss_mode='Mix',
                role_1=role, image_1=self.images, character_strength=c, style_strength=s)
            self.assertIs(out, pipe)
        self.assertEqual(controls.moss_gains('Mix', {'char'}, -.5, .8, 2), (.8, 0))
        self.assertEqual(controls.moss_gains('Mix', {'char'}, .6, .8, 2), (1, 0))
        self.assertEqual(controls.moss_gains('Style', {'style'}, -1, 0, 0), (0, 1))

    def test_v4_auto_follows_style_file(self):
        pipe, = self.mix.apply(target='moss_v4', image_1=self.images[:1], moss_mode='Auto')
        self.assertEqual(pipe.slots[0].reference.role, 'style')

    def test_moss_v4_reference_node(self):
        module = importlib.import_module(root.name + '.image_reference')
        for suffix in ('v4','v4_fp8'):
            pipe, = module.RSMultiCharacterReference().apply(self.images[:1], moss_method='snapref_moss_'+suffix)
            self.assertEqual(pipe.slots[0].reference.adapter, 'moss_snapref_'+suffix)

    def test_v4_rank_slices_are_exact(self):
        reader = object.__new__(moss.MossSnapRefRuntime)
        reader.rank = 3
        reader.weights = {'read.layers.0.q.A':torch.randn(7,13), 'read.layers.0.q.B':torch.randn(13,7)}
        args = ('read',0,['q'],'cpu',torch.bfloat16)
        both = reader.branch_factors(['char','style'], *args)
        for branch in both:
            for a,b in zip(both[branch]['q'], reader.factors(branch,*args)['q'],strict=True):
                self.assertTrue(torch.equal(a.view(torch.uint8),b.contiguous().view(torch.uint8)))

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
