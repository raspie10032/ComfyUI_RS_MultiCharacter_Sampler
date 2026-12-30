# SPDX-License-Identifier: GPL-3.0-only
"""Check frame ordering and RS routing with tiny CPU tensors and no weights."""
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
pkg = importlib.import_module(root.name)
cosmos = importlib.import_module(root.name + '.anima_cosmos')
spatial = importlib.import_module(root.name + '.reference_spatial')
routing = importlib.import_module(root.name + '.routing')
interaction = importlib.import_module(root.name + '.interaction')


class CosmosTests(unittest.TestCase):
    def test_examples_are_self_contained_and_encode_once(self):
        for name in ('anima-cosmos-regional', 'universal-boost-ksampler-anima-cosmos'):
            path = root / 'examples' / ('boost' if name.startswith('universal-') else 'cosmos')
            ui = json.loads((path / (name + '.json')).read_text(encoding='utf-8'))
            api = json.loads((path / (name + '-api.json')).read_text(encoding='utf-8'))
            nodes = {n['id']: n for n in ui['nodes']}
            self.assertEqual({str(i): n['type'] for i, n in nodes.items()},
                             {i: n['class_type'] for i, n in api.items()})
            self.assertNotIn('ApplyCosmosReferenceLatent', [n['type'] for n in nodes.values()])
            for link, src, slot, dst, index, kind in ui['links']:
                output = nodes[src]['outputs'][slot]
                inp = nodes[dst]['inputs'][index]
                self.assertIn(link, output['links'])
                self.assertEqual((link, kind, kind), (inp['link'], inp['type'], output['type']))
                self.assertEqual(api[str(dst)]['inputs'][inp['name']], [str(src), slot])
            encoded, = [i for i, n in api.items() if n['class_type'] == 'VAEEncode']
            inputs = {n['class_type']: n['inputs'] for n in api.values()}
            if 'KSampler' in inputs:
                self.assertEqual(inputs['RSAnimaCosmosReference']['cosmos_reference'], [encoded, 0])
                self.assertEqual(inputs['KSampler']['latent_image'], [encoded, 0])
                self.assertEqual(inputs['KSampler']['cfg'], 5.)
            else:
                sampler = inputs['RSMultiCharacterSampler']
                self.assertEqual(sampler['cosmos_reference'], [encoded, 0])
                self.assertTrue(sampler['anima_boost'])
                for dim in ('height', 'width'):
                    self.assertEqual(sampler[dim], inputs['ImageScale'][dim])

    def test_cfg_keeps_page_order_and_returns_only_target(self):
        pages = torch.arange(2.).view(2, 1, 1, 1, 1).expand(2, 16, 1, 4, 6)
        target = torch.randn(4, 16, 1, 4, 6, dtype=torch.bfloat16)
        times = torch.tensor([.4, .7, .4, .7])
        options = {'cond_or_uncond': [1, 0]}
        for count in (1, 2):
            runtime = cosmos.CosmosReference(pages[:count])
            call = Mock(side_effect=lambda joint, *args, **kw: joint + 1)
            output = runtime.forward(call, target, times, transformer_options=options)
            joint, t = call.call_args.args
            self.assertIs(t, times)
            self.assertIs(call.call_args.kwargs['transformer_options'], options)
            torch.testing.assert_close(joint[:, :, :1], target)
            torch.testing.assert_close(joint[:, :, 1:], pages[:count].to(target).repeat(4 // count, 1, 1, 1, 1))
            torch.testing.assert_close(output, target + 1)

    def test_rejects_ambiguous_batch_extra_frame_and_mismatched_grid(self):
        page = torch.zeros(2, 16, 1, 4, 6)
        runtime = cosmos.CosmosReference(page)
        run = Mock()
        for x, opts in [(page, {'cond_or_uncond': [0, 1]}), (page[:1], {}),
                        (page[:, :, :, :3], {}), (page.repeat(1, 1, 2, 1, 1), {}),
                        (page, {'rs_reference_frame': True}), (page, {'patches': {'post_input': [1]}}),
                        (page, {'wrappers': {'diffusion_model': {cosmos.EXTERNAL: [1]}}})]:
            with self.assertRaises(ValueError):
                runtime.forward(run, x, transformer_options=opts)
        run.assert_not_called()

    def test_progressive_always_uses_original_and_releases_cache_on_interrupt(self):
        page = torch.randn(1, 16, 1, 8, 12)
        runtime = cosmos.CosmosReference(page)
        opts = {'rs_resolution_separation': {'final_latent_grid': [8, 12]}}
        extra = {'model_options': {'transformer_options': opts}}

        def run(*args):
            for h, w in [(4, 6), (4, 6), (6, 10), (8, 12)]:
                target = page[..., :h, :w]
                expected = torch.nn.functional.interpolate(page.squeeze(2), (h, w), mode='area')
                joint = Mock(side_effect=lambda x, **kw: x)
                runtime.forward(joint, target, transformer_options=opts)
                torch.testing.assert_close(joint.call_args.args[0][:, :, 1], expected)
            raise RuntimeError('cancel')

        with patch.object(runtime, '_prepare', wraps=runtime._prepare) as prepare:
            with self.assertRaisesRegex(RuntimeError, 'cancel'):
                runtime.sample(run, None, None, extra)
            self.assertEqual(prepare.call_count, 3)
        self.assertNotIn(cosmos._CACHE, opts)

    def test_joint_bias_matches_dense_zero_padded_mask(self):
        masks = torch.tensor([[[1., 1., 0., 0.]], [[0., 1., 1., 0.]]])
        for groups in ([torch.tensor([0, 1]), torch.tensor([2, 3])],
                       routing.token_groups(masks, 1, 4, boxes=True)):
            q, k, v = torch.randn(3, 2, 8, 2, 4)
            bias = spatial.cosmos_bias(groups, 4, 8, q, .3, .9)
            dense = torch.nn.functional.pad(interaction.protected_self_bias(groups, 4, q, .3, .9), (0, 4, 0, 4))
            rows = torch.cat([ix for _, ix in bias.cells]).sort().values
            self.assertEqual(rows.tolist(), list(range(8)))
            self.assertFalse(bias.rows[:, 4:].any())
            self.assertFalse(bias.rows[-1].any())
            torch.testing.assert_close(spatial.compact_attention(q, k, v, bias), routing.sdpa(q, k, v, dense))
        with self.assertRaises(ValueError):
            spatial.cosmos_bias(groups, 4, 9, q, .3)


@unittest.skipUnless(os.environ.get('RS_MC_TEST_COMFYUI'), 'Native ComfyUI required')
class ComfyCosmosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ['RS_MC_TEST_COMFYUI'])
        cls.addClassCleanup(sys.path.remove, os.environ['RS_MC_TEST_COMFYUI'])
        from comfy.cli_args import args
        args.cpu = True
        from comfy import model_base, patcher_extension
        if not hasattr(model_base, 'Anima'):
            raise unittest.SkipTest('ComfyUI predates Anima')
        cls.pe = patcher_extension
        cls.anima = model_base.Anima

    def setUp(self):
        self.w = self.pe.WrappersMP
        self.page = torch.randn(1, 16, 8, 12)
        self.process = Mock(side_effect=lambda t: t * 2)
        self.model = SimpleNamespace(model=self.anima.__new__(self.anima), model_options={},
                                     get_model_object=lambda name: self.process, wrappers={})
        self.model.get_wrappers = lambda group, key: self.model.wrappers.get(group, {}).get(key, [])

        def clone():
            result = SimpleNamespace(**vars(self.model))
            result.wrappers = self.pe.copy_nested_dicts(self.model.wrappers)
            result.get_wrappers = lambda group, key: result.wrappers.get(group, {}).get(key, [])
            result.add_wrapper_with_key = lambda group, key, cb: result.wrappers.setdefault(
                group, {}).setdefault(key, []).append(cb)
            return result
        self.model.clone = clone
        self.node = pkg.NODE_CLASS_MAPPINGS['RSAnimaCosmosReference']()

    def prepare(self, latent=None, model=None, **kw):
        return cosmos.prepare_sampler(model or self.model, latent, {'height': 64, 'width': 96},
                                      **{'other_reference': False, 'pose': False, **kw})

    def test_sampler_socket_and_model_only_paths(self):
        self.assertEqual(self.prepare(), (self.model, None, None))
        for name in ('RSMultiCharacterSampler', 'RSMultiCharacterProgressiveSampler'):
            schema = pkg.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()
            self.assertEqual(schema['optional']['cosmos_reference'][0], 'LATENT')
        model, source, initial = self.prepare({'samples': self.page})
        self.assertEqual(source, 'sampler')
        self.assertEqual(self.model.wrappers, {})
        torch.testing.assert_close(initial, self.page.unsqueeze(2))
        self.process.assert_called_once()
        self.assertEqual(self.process.call_args.args[0].shape, initial.shape)
        self.assertEqual(self.prepare(model=model), (model, 'rs', None))
        if hasattr(self.w, 'PREPARE_SAMPLING'):
            prepare, = model.get_wrappers(self.w.PREPARE_SAMPLING, cosmos.COSMOS)
            estimate = Mock()
            prepare(estimate, model, initial.shape, {}, force_full_load=False)
            estimate.assert_called_once_with(model, (1, 16, 2, 8, 12), {}, force_full_load=False)
            self.assertEqual(initial.shape[2], 1)
        wrapper, = model.get_wrappers(self.w.DIFFUSION_MODEL, cosmos.COSMOS)
        joint = Mock(side_effect=lambda x: x)
        wrapper(joint, initial)
        torch.testing.assert_close(joint.call_args.args[0][:, :, 1], self.page * 2)
        with self.assertRaisesRegex(ValueError, 'only one'):
            self.prepare({'samples': self.page}, model)

    def test_conflicts_and_invalid_inputs(self):
        for value in (None, self.page[:, :4], self.page.long(), self.page * float('nan'),
                      self.page.unsqueeze(2).expand(-1, -1, 2, -1, -1)):
            with self.assertRaises(ValueError):
                self.node.apply(self.model, {'samples': value})
        for flags in ({'other_reference': True}, {'pose': True}):
            with self.assertRaises(ValueError):
                self.prepare({'samples': self.page}, **flags)
        for page in (self.page[:, :, :-1], self.page.expand(2, -1, -1, -1)):
            with self.assertRaisesRegex(ValueError, 'one page'):
                self.prepare({'samples': page})
        self.model.model = object()
        with self.assertRaisesRegex(ValueError, 'requires Anima'):
            self.node.apply(self.model, {'samples': self.page})

    def test_external_wrapper_alone_is_allowed_at_full_size(self):
        self.model.wrappers[self.w.DIFFUSION_MODEL] = {cosmos.EXTERNAL: [object()]}
        self.assertEqual(self.prepare(), (self.model, 'external', None))
        with self.assertRaisesRegex(ValueError, 'only one'):
            self.prepare({'samples': self.page})
        self.model.model_options['rs_progressive_scale'] = .67
        with self.assertRaisesRegex(ValueError, 'start_scale'):
            self.prepare()

    def test_sampler_builds_real_model_patcher_chain_without_sampling(self):
        from comfy.latent_formats import Wan21
        from comfy.model_patcher import ModelPatcher
        chars = importlib.import_module(root.name + '.characters')
        pipe = chars.CharacterPipe((chars.Character('red', x=.25), chars.Character('blue', x=.75)))
        inner = self.anima.__new__(self.anima)
        torch.nn.Module.__init__(inner)
        inner.latent_format = Wan21()
        device = torch.device('cpu')
        original = ModelPatcher(inner, device, device)
        clip = Mock()
        clip.encode_from_tokens_scheduled.return_value = [[torch.zeros(1, 2, 4), {'t5xxl_ids': [1, 2]}]]
        vae = Mock()
        page = torch.randn(1, 16, 1, 64, 96)
        upstream, = self.node.apply(original, {'samples': page})
        for name in ('RSMultiCharacterSampler', 'RSMultiCharacterProgressiveSampler'):
            for direct in (True, False):
                sampler = pkg.NODE_CLASS_MAPPINGS[name]()
                # Inspect the exact model passed to the solver, without generating noise or images.
                with patch.object(sampler, '_sample_latent', side_effect=InterruptedError) as stop:
                    with self.assertRaises(InterruptedError):
                        sampler.generate(model=original if direct else upstream, clip=clip, vae=vae,
                            character_pipe=pipe, prompt='', negative_prompt='', width=768, height=512,
                            cosmos_reference={'samples': page} if direct else None, anima_boost=True, autosave=False)
                work, start, _, _, _, audit = stop.call_args.args
                torch.testing.assert_close(start, page if direct else torch.zeros_like(page))
                self.assertEqual(audit['anima_cosmos'], {'source': 'sampler' if direct else 'rs',
                                                         'initial_page': direct})
                ref, router = work.get_all_wrappers(self.w.DIFFUSION_MODEL)
                self.assertTrue(router.__self__.cosmos)
                torch.testing.assert_close(ref.__self__.reference, inner.process_latent_in(page))
        self.assertFalse(original.get_all_wrappers(self.w.DIFFUSION_MODEL))
        vae.decode.assert_not_called()

    def test_rs_conditioning_and_reference_through_wrapper_chain(self):
        engine = importlib.import_module(root.name + '.engine')
        masks = torch.tensor([[[1., 0.]], [[0., 1.]]])
        audit = dict(forwards=[], restored_forwards=0, self_calls=0, cross_calls=0)
        router = engine.AnimaRouting([], masks, 'character_first', audit, 1,
                                     initial_spatial_separation=.9, late_spatial_separation=0.)
        router.cosmos = True
        router.contexts = [torch.full((1, 1, 4), i) for i in (3., 5.)]
        router.sigmas = [1., 0.]
        block = SimpleNamespace(cross_attn=SimpleNamespace(attn_op=None), self_attn=SimpleNamespace(attn_op=None))
        dm = SimpleNamespace(blocks=[block], patch_spatial=2)
        context = torch.ones(2, 1, 4)
        x = torch.randn(2, 16, 1, 2, 4)
        opts = {'cond_or_uncond': [0, 1], 'sigmas': [1.]}
        q = torch.zeros(2, 4, 1, 4)
        v = torch.randn_like(q)

        def inner(joint, times, text, transformer_options):
            self.assertTrue(transformer_options['rs_reference_frame'])
            self.assertEqual(joint.shape[2], 2)
            text = text.unsqueeze(2)
            cross = block.cross_attn.attn_op(q, torch.zeros_like(text), text, {'block_index': 0})
            self.assertTrue(torch.all(cross[0, :2] > 1))
            self.assertTrue(torch.all(cross[0, 2:] == 1))
            self.assertTrue(torch.all(cross[1] == 1))
            out = block.self_attn.attn_op(q, q, v, {'block_index': 0})
            dense = torch.zeros(4, 4)
            if opts['sigmas'][0] == 1.:
                dense[0, 1] = dense[1, 0] = torch.log(torch.tensor(.1))
            torch.testing.assert_close(out, routing.sdpa(q, q, v, dense))
            return joint

        ref = cosmos.CosmosReference(x[:1])
        call = self.pe.WrapperExecutor.new_class_executor(inner, dm, [ref.forward, router.forward])
        for sigma in (1., 0.):
            opts['sigmas'] = [sigma]
            torch.testing.assert_close(call.execute(x, torch.tensor([sigma]), context, transformer_options=opts), x)
            self.assertNotIn('rs_reference_frame', opts)
            self.assertIsNone(block.cross_attn.attn_op)
            self.assertIsNone(block.self_attn.attn_op)
        self.assertEqual(audit['forwards'][-1]['cosmos_unmasked_calls'], 1)
        self.assertTrue(audit['compact_reference_spatial'])
