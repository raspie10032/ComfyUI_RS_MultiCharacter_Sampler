"""Small CPU integrations against a real optional ComfyUI checkout.

RS_MC_TEST_COMFYUI=/path/to/ComfyUI python -m unittest discover -s tests -q
No model downloads, CUDA context or random full-size model allocation.
"""
import copy
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import tempfile
from dataclasses import replace
from unittest.mock import Mock, patch

import torch

PKG = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@unittest.skipUnless(os.environ.get('RS_MC_TEST_COMFYUI'), 'Set RS_MC_TEST_COMFYUI for native CPU integrations')
class NativeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ['RS_MC_TEST_COMFYUI'])
        from comfy.cli_args import args
        args.cpu = True
        import comfy.ops
        import comfy.model_management
        cls.ops = comfy.ops.manual_cast
        cls.mm = comfy.model_management
        cls.previous_training = getattr(cls.mm, "in_training", None)
        if cls.previous_training is not None:
            cls.mm.in_training = True  # differentiable CPU norm/rope kernels

    @classmethod
    def tearDownClass(cls):
        if cls.previous_training is not None:
            cls.mm.in_training = cls.previous_training
        sys.path.remove(os.environ['RS_MC_TEST_COMFYUI'])

    def test_literal_lettering_is_not_converted_as_prompt_weights(self):
        c = importlib.import_module(PKG + ".characters")
        n = importlib.import_module(PKG + ".nodes")
        from comfy.sd1_clip import escape_important, unescape_important, token_weights
        region = c.TextRegion('{bold}', bbox=(.1,.4,.9,.6), text='{HELLO} (1:2)')
        convert = lambda value: n.to_comfyui(n.parse_naiv4(value))
        caption = n.text_region_caption(region, convert)
        parsed = [(unescape_important(text), weight) for text, weight in token_weights(escape_important(caption), 1)]
        self.assertIn('{HELLO} (1:2)', ''.join(text for text, _ in parsed))
        self.assertFalse(any(weight == 2 for _, weight in parsed))
        self.assertIn('{HELLO} (1:2)', n.text_region_caption(region, convert, weighted=False))

    def test_sdxl_node_native_sampling_without_optional_architectures(self):
        self.unet_node("SDXL")

    def test_moss_snapref_position_and_rounding_follow_region_layout(self):
        snap = importlib.import_module(PKG + '.moss_snapref')
        dm = SimpleNamespace(layers=[SimpleNamespace(num_heads=24)] * 42, latent_channels=128)
        x = torch.zeros(1, 128, 2, 2)
        opts = dict(rs_snapref_text_length=16, rope_options=dict(shift_t=3.))
        for slots, expected in ((1, 16), (2, 51)):
            with self.subTest(slots=slots), patch(PKG + '.anima_snapref._adapter_data', return_value=({}, None)):
                refs = [snap.Reference(i, None, None, 1., 1.) for i in range(slots)]
                runtime = snap.MossSnapRefRuntime(dm, refs, None, [None] * slots, False, {})
                self.assertEqual(runtime.fused_query, slots == 1)
                runtime.device_weights = (x.device, x.dtype)
                with patch.object(runtime, 'rotate_keys', side_effect=StopIteration) as rotate:
                    with self.assertRaises(StopIteration):
                        runtime.forward(None, x, None, torch.empty(1, 48, 4), opts)
                    rotate.assert_called_once_with(expected)

    def test_moss_snapref_reads_only_own_slot_and_averages_overlap(self):
        snapref = importlib.import_module(PKG + '.moss_snapref')
        try:
            from comfy.ldm.moss_image import model as moss
        except ImportError:
            self.skipTest('ComfyUI does not provide native MOSS-Image')
        if not hasattr(moss, 'modulate'):
            self.skipTest('ComfyUI does not provide the MOSS edit/reference block API')
        dm = moss.MOSSImage(dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16,
                            latent_channels=4, operations=self.ops)
        block = dm.layers[0]
        with torch.no_grad():
            for param in dm.parameters():
                param.zero_()
            block.proj['o'].weight.copy_(torch.eye(32))
        refs = [snapref.Reference(0, None, None, 1., 1.),
                snapref.Reference(1, None, None, 1., .5)]
        runtime = snapref.MossSnapRefRuntime.__new__(snapref.MossSnapRefRuntime)
        runtime.dm, runtime.audit = dm, {'blocks': 0}
        runtime.draw_scales = {}
        runtime.banks = [(ref, torch.stack((torch.zeros(1, 1, 32),
                          torch.full((1, 1, 32), value)), 1).unsqueeze(0), None, None)
                         for ref, value in zip(refs, (2., 8.))]
        factors = (torch.zeros(1, 32), torch.zeros(32, 1))
        runtime.device_weights = ('cpu', torch.float32, {'pre1': ([dict(q=factors, o=factors)], torch.ones(1, 2))})
        x = torch.zeros(2, 5, 32)
        mod = [torch.zeros(2, 1, 32) for _ in range(6)]
        mod[2].fill_(1)
        args = {'img': x, 'mod': mod, 'pe': dm.rope(1, 4, 1, x.device),
                'transformer_options': {}}
        groups = [torch.tensor([0, 1]), torch.tensor([1, 2])]
        counts = torch.tensor([1, 2, 1, 1])
        with torch.no_grad():
            result = runtime.draw(0, args, 4, [0, 1], (groups, counts), None)
        expected = torch.tensor([[2., 5., 8., 0., 0.], [0., 2., 4., 0., 0.]])
        torch.testing.assert_close(result, expected[:, :, None].expand_as(result))

        # Packed projections must retain the same per-slot read and CFG logic.
        mx = importlib.import_module(PKG + '.moss_mxfp8')
        for full in (False, True):
            packed = Mock(full=full)
            packed.project.side_effect = lambda y, name: (torch.cat([y] * 3, -1) if name == 'qkv' else y)
            packed.ffn.side_effect = torch.zeros_like
            saved = mx._active.set({block: packed})
            try:
                with torch.no_grad():
                    boosted = runtime.draw(0, args, 4, [0, 1], (groups, counts), None)
                torch.testing.assert_close(boosted, result, rtol=0, atol=0)
                self.assertEqual([c.args[1] for c in packed.project.call_args_list], ['qkv', 'o'] if full else [])
                packed.ffn.assert_called_once()
                self.assertIsNone(mx.active_projections(object()))
            finally:
                mx._active.reset(saved)
            self.assertIsNone(mx.active_projections(block))

    def test_sd15_node_native_sampling_encoder_and_model_guards(self):
        self.unet_node("SD1.5")

    def test_sdxl_boxes_native_sampling(self): self.unet_node("SDXL", boxes=True)

    def test_sd15_boxes_native_sampling(self): self.unet_node("SD1.5", boxes=True)

    def test_sdxl_mixed_native_sampling(self): self.unet_node("SDXL", boxes="mixed")
    def test_sd15_mixed_native_sampling(self): self.unet_node("SD1.5", boxes="mixed")

    def test_regional_lora_uses_native_hooks_and_restores_shared_model(self):
        self.unet_node("SD1.5", lora_trial=True)

    def test_sdxl_shape_mask_native_sampling(self): self.unet_node("SDXL", boxes="shape")
    def test_sd15_shape_mask_native_sampling(self): self.unet_node("SD1.5", boxes="shape")

    def test_nai_scene_and_negatives_reach_real_cpu_samplers(self):
        for family in ("SD1.5", "SDXL"):
            with self.subTest(family=family):
                self.unet_node(family, nai_trial=True)

    def unet_node(self, family, boxes=False, lora_trial=False, nai_trial=False):
        """Run the public node through real SD1.5/SDXL U-Net/sampler wrappers on CPU.

        A small random UNet and synthetic CLIP/VAE keep this an API integration
        test, not image-quality evidence. This also runs on pre-Anima ComfyUI.
        """
        from comfy import model_base, supported_models, model_patcher
        from comfy.cli_args import args, LatentPreviewMethod
        nodes = importlib.import_module(PKG + '.nodes')
        chars = importlib.import_module(PKG + '.characters')
        torch.manual_seed(617)
        sd15 = family == "SD1.5"
        context_dim = 768 if sd15 else 2048
        config_type = supported_models.SD15 if sd15 else supported_models.SDXL
        config = config_type(dict(
            image_size=32, in_channels=4, out_channels=4, model_channels=32,
            num_res_blocks=1, channel_mult=[1, 2], use_spatial_transformer=True,
            transformer_depth=[1, 1], transformer_depth_output=[1, 1, 1, 1],
            transformer_depth_middle=1, context_dim=context_dim,
            num_classes=None if sd15 else 'sequential',
            adm_in_channels=None if sd15 else 2816, dtype=torch.float32))
        config.unet_config.update(num_heads=2, num_head_channels=-1)
        config.custom_operations = self.ops
        base_type = model_base.BaseModel if sd15 else model_base.SDXL
        base = base_type(config, device=torch.device('cpu'))
        for p in base.parameters():
            p.data.uniform_(-.05, .05)
        model = model_patcher.ModelPatcher(base, torch.device('cpu'), torch.device('cpu'))
        original = copy.deepcopy(model.model_options)
        contexts = {s: [[torch.randn(1, 3 + i, context_dim),
                         {} if sd15 else {'pooled_output': torch.randn(1, 1280)}]]
                    for i, s in enumerate(('common', 'negative', 'left', 'right'))}
        clip = SimpleNamespace(tokenize=lambda text: text,
            encode_from_tokens_scheduled=lambda text: contexts[text])
        vae = SimpleNamespace(decode=lambda latent: latent[:, :3].movedim(1, -1).sigmoid())
        pipe = chars.CharacterPipe((chars.Character('left', x=.3 if boxes else .25, bbox=(.1,.1,.5,.9) if boxes else None), chars.Character('right', x=.65 if boxes else .75, bbox=(.4,.1,.9,.9) if boxes else None)))
        if boxes == "mixed":
            pipe = chars.CharacterPipe((chars.Character('left', x=.25), chars.Character('right', x=.75, bbox=(.6,.2,.9,.8))))
        if boxes == "shape":
            mask = torch.zeros(1,64,64); mask[:,8:56,8:24]=1; mask[:,8:24,24:48]=1
            region = importlib.import_module(PKG+'.region_mask').prepare_mask(mask, margin=0)
            pipe = chars.CharacterPipe((chars.Character('left', region_mask=region), chars.Character('right', x=.75)))
        with patch.object(args, 'preview_method', LatentPreviewMethod.NoPreviews), torch.no_grad():
            output = nodes.RSMultiCharacterSampler().generate(
                model, clip, vae, pipe, 'common', 'negative', width=64, height=64,
                seed=617, steps=2, cfg=3., sampler_name='euler_ancestral', scheduler='normal', autosave=False)
        image, latent, restored_pipe, info = output['result']
        audit = json.loads(info)['routing_audit']
        self.assertTrue(torch.isfinite(image).all())
        self.assertEqual(latent['samples'].shape, (1, 4, 8, 8))
        self.assertEqual(restored_pipe.characters, pipe.characters)
        self.assertGreater(audit['cross_calls'], 0)
        self.assertGreater(audit['self_calls'], 0)
        self.assertEqual(audit['restored_forwards'], len(audit['forwards']))
        self.assertEqual(model.model_options, original)
        self.assertEqual(audit['pooled_conditioning'], 'none' if sd15 else 'common_prompt_native_adm')
        self.assertEqual(json.loads(restored_pipe.generation_json)['engine'], family.lower() + '-spatial-alpha-1')
        if nai_trial:
            nai_pipe = chars.CharacterPipe((chars.Character('left, -3::hat::', 'blur', .25),
                                            chars.Character('right', '', .75)),
                                           '2::common::, -2::text::', 'negative', 'NovelAI')
            # Synthetic encodings, real model/sampler execution. Assert the
            # exact strings that arrive at the encoder, including local UC.
            encodings = {'(common:2)': contexts['common'], 'left': contexts['left'], 'right': contexts['right'],
                         'negative, text, local bad': contexts['negative'],
                         'negative, text, local bad, blur, hat': contexts['negative']}
            seen = []
            def encode(text):
                seen.append(text)
                return encodings[text]
            with patch.object(clip, 'encode_from_tokens_scheduled', side_effect=encode), patch.object(args, 'preview_method', LatentPreviewMethod.NoPreviews), torch.no_grad():
                result = nodes.RSMultiCharacterSampler().generate(model, clip, vae, nai_pipe, 'ignored', 'local bad',
                    width=64, height=64, seed=617, steps=2, cfg=3., sampler_name='euler_ancestral', scheduler='normal', autosave=False)
                again = nodes.RSMultiCharacterSampler().generate(model, clip, vae, result['result'][2], 'ignored', 'local bad',
                    width=64, height=64, seed=617, steps=2, cfg=3., sampler_name='euler_ancestral', scheduler='normal', autosave=False)
            self.assertTrue(torch.isfinite(result['result'][0]).all())
            self.assertTrue(torch.equal(result['result'][0], again['result'][0]))
            self.assertEqual(set(seen), set(encodings))
            self.assertEqual(result['result'][2].characters[0].uc, 'blur, hat')
            self.assertEqual(result['result'][2].negative_prompt, 'negative, text, local bad')
            self.assertEqual(nai_pipe.syntax, 'NovelAI')
        if boxes == "shape":
            self.assertEqual(audit['mask_slots'], [1])
            self.assertEqual(json.loads(restored_pipe.generation_json)['character_masks'][0], region.record())
        if lora_trial:
            self.check_regional_lora(model, clip, vae, pipe, nodes)
        if sd15:
            def invoke():
                return nodes.RSMultiCharacterSampler().generate(
                    model, clip, vae, pipe, 'common', 'negative',
                    width=64, height=64, steps=2, autosave=False)
            with patch.object(base.diffusion_model, 'in_channels', 9):
                with self.assertRaisesRegex(ValueError, 'inpainting'):
                    invoke()
            with patch.object(base, 'model_config', supported_models.SD20({})):
                with self.assertRaisesRegex(ValueError, 'SD2'):
                    invoke()
            for bad_shape in ((1, 3, 2048), (2, 3, 768)):
                with patch.dict(contexts, common=[[torch.zeros(bad_shape), {}]]):
                    with self.assertRaisesRegex(ValueError, 'matching CLIP-L'):
                        invoke()

    def check_regional_lora(self, model, clip, vae, pipe, node_module):
        import folder_paths
        model.model.model_config.unet_config['num_res_blocks'] = [1, 1]
        clip.cond_stage_model = torch.nn.Linear(1, 1)
        weights = {}
        for key, value in model.model.state_dict().items():
            if '.attn2.to_v.weight' in key:
                stem = key[:-len('.weight')]
                weights[stem + '.lora_up.weight'] = torch.randn(value.shape[0], 2) * .3
                weights[stem + '.lora_down.weight'] = torch.randn(2, value.shape[1]) * .3
        self.assertTrue(weights)
        original = {k: v.clone() for k,v in model.model.state_dict().items()}
        import latent_preview
        first_steps = []
        def generate(p):
            captures = []
            def capture(step, x0, x, total):
                if step == 0: captures.append(x0.detach().clone())
            with torch.no_grad(), patch.object(latent_preview, 'prepare_callback', return_value=capture):
                result = node_module.RSMultiCharacterSampler().generate(model, clip, vae, p, 'common', 'negative',
                    width=64, height=64, seed=771, steps=2, cfg=3., sampler_name='euler_ancestral', scheduler='normal',
                    region_feather=0., autosave=False)['result'][1]['samples']
            first_steps.append(captures[0])
            return result
        with tempfile.TemporaryDirectory() as tmp:
            file = str(Path(tmp) / 'synthetic.pt')
            torch.save(weights, file)
            with patch.object(folder_paths, 'get_filename_list', return_value=['synthetic.pt']), \
                 patch.object(folder_paths, 'get_full_path_or_raise', return_value=file):
                base = generate(pipe)
                left = replace(pipe, characters=(replace(pipe.characters[0],lora_name='synthetic.pt',lora_clip_strength=0.),pipe.characters[1]))
                loader = importlib.import_module(PKG + '.regional_lora').RegionalLoras
                repeated = loader(model, clip, (left.characters[0], replace(left.characters[0], lora_clip_strength=.8)))
                self.assertIs(repeated.hooks[0], repeated.hooks[1])
                right = replace(pipe, characters=(pipe.characters[0],replace(pipe.characters[1],lora_name='synthetic.pt',lora_clip_strength=0.)))
                a,b = generate(left),generate(right)
                self.assertFalse(torch.equal(a,base));self.assertFalse(torch.equal(b,base));self.assertFalse(torch.equal(a,b))
                base_step, left_step, right_step = first_steps[:3]
                torch.testing.assert_close(left_step[...,4:],base_step[...,4:],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(right_step[...,:4],base_step[...,:4],atol=1e-5,rtol=1e-5)
                self.assertGreater((left_step[...,:4]-base_step[...,:4]).abs().max().item(),1e-4)
                self.assertGreater((right_step[...,4:]-base_step[...,4:]).abs().max().item(),1e-4)
                self.assertTrue(torch.equal(generate(pipe),base))
                zero = replace(left,characters=(replace(left.characters[0],lora_strength=0.),left.characters[1]))
                self.assertTrue(torch.equal(generate(zero),base))
                with patch.object(model.model, 'apply_model', side_effect=RuntimeError('injected denoising failure')):
                    with self.assertRaisesRegex(RuntimeError, 'injected denoising failure'):
                        generate(left)
                self.assertTrue(torch.equal(generate(pipe),base))
                for key,value in original.items():self.assertTrue(torch.equal(model.model.state_dict()[key],value),key)
                missing = replace(left,characters=(replace(left.characters[0],lora_name='../outside.pt'),left.characters[1]))
                with self.assertRaisesRegex(ValueError, 'missing'):generate(missing)
                self.assertTrue(torch.equal(generate(pipe),base))

    def joint(self, family, boxes=False):
        j = importlib.import_module(PKG+'.joint_engine')
        defaults = importlib.import_module(PKG+'.nodes').DEFAULTS
        from comfy import model_base
        if not hasattr(model_base, "Krea2" if family == "Krea2" else "MOSSImage"):
            self.skipTest(f"{family} is not implemented in this ComfyUI checkout")
        if family == "Krea2":
            from comfy.ldm.krea2.model import SingleStreamDiT
        else:
            from comfy.ldm.moss_image.model import MOSSImage
        torch.manual_seed(123)
        net = (SingleStreamDiT(features=128,tdim=32,txtdim=64,heads=4,kvheads=2,multiplier=2,layers=2,patch=2,channels=16,txtlayers=2,txtheads=4,txtkvheads=4,operations=self.ops,dtype=torch.float32)
            if family=='Krea2' else MOSSImage(dim=128,ffn_dim=256,num_heads=4,num_layers=2,text_dim=64,latent_channels=128,operations=self.ops,dtype=torch.float32))
        for p in net.parameters(): p.data.uniform_(-.1,.1)
        x = torch.randn(1,16 if family=='Krea2' else 128,4,8)
        width = 128 if family=='Krea2' else 64
        common = torch.randn(1,3,width)
        conditions = [(torch.randn(1,n,width),{}) for n in (4,5)]
        masks = torch.zeros(2,4,8)
        masks[0,:,:4]=1
        masks[1,:,4:]=1
        audit = dict(forwards=[],cross_calls=0,self_calls=0,text_refiner_calls=0,restored_forwards=0)
        if boxes == "mixed":
            masks[0]=1
            masks[1].zero_()
            masks[1,1:3,3:7]=1
            boxes = (False, True)
        elif boxes == "shape":
            masks.zero_()
            masks[0,0:3,0:2]=1; masks[0,1,2:5]=1
            masks[1,1:4,6:8]=1; masks[1,1,3:6]=1
            boxes = (True, True)
        elif boxes:
            masks.zero_()
            masks[0,1:3,1:5]=1
            masks[1,1:3,3:7]=1
        r = j.JointRouting(family,conditions,masks,defaults,audit,boxes=boxes)
        r.sigmas=[1.,.5,.1]
        opts = {'cond_or_uncond':[0],'sigmas':torch.tensor([.5]),'optimized_attention_override':r.attention}
        grid = (2,4) if family=='Krea2' else (4,8)
        def invoke(x,t,c,o): return net(x,t,c,transformer_options=o)
        with torch.no_grad():
            out = r.forward(invoke,x,torch.tensor([.5]),common,opts,grid)
            self.assertEqual(out.shape,x.shape)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(audit['cross_calls'],2)
            self.assertEqual(audit['text_refiner_calls'],2)
            self.assertIsNone(r.state)
            opts['cond_or_uncond']=[1]
            native = invoke(x,torch.tensor([.5]),common,{})
            negative = r.forward(invoke,x,torch.tensor([.5]),common,opts,grid)
            torch.testing.assert_close(native,negative,atol=0,rtol=0)

    def test_krea_native_refiners_joint_attention_and_negative(self): self.joint('Krea2')
    def test_moss_native_rope_joint_attention_and_negative(self): self.joint('MOSS')

    def test_unused_snapref_controls_do_not_require_images(self):
        from comfy import model_base
        if not hasattr(model_base, 'Anima'):
            self.skipTest('Requires native Anima')
        nodes = importlib.import_module(PKG + '.nodes')
        prog = importlib.import_module(PKG + '.progressive')
        chars = importlib.import_module(PKG + '.characters')
        refs = importlib.import_module(PKG + '.image_reference')
        cosmos = importlib.import_module(PKG + '.anima_cosmos')
        snap = importlib.import_module(PKG + '.anima_snapref')
        pipe = chars.CharacterPipe((chars.Character('left'),))
        model = SimpleNamespace(model=object.__new__(model_base.Anima), model_options={})
        model.clone = lambda: model
        for cls in (nodes.RSMultiCharacterSampler, prog.RSMultiCharacterProgressiveSampler):
            self.assertIsNot(cls.VALIDATE_INPUTS('typo'), True)
            for adapter in ('', 'auto', 'v3_fp8'):
                self.assertIs(cls.VALIDATE_INPUTS(adapter), True)
                with self.subTest(node=cls.__name__, adapter=adapter), \
                        patch.object(cosmos, 'prepare_sampler', return_value=(model, None, None)) as prepare, \
                        patch.object(snap, 'select_snapref') as select, \
                        patch.object(refs, 'prepare_model_references', side_effect=RuntimeError('past SnapRef')):
                    with self.assertRaisesRegex(RuntimeError, 'past SnapRef'):
                        cls().generate(model=model, clip=None, vae=None, character_pipe=pipe,
                                       prompt='test', negative_prompt='', snapref_adapter=adapter,
                                       snapref_two_characters=True)
                    self.assertFalse(prepare.call_args.kwargs['other_reference'])
                    select.assert_not_called()

        model.get_wrappers = lambda *args: []
        style = refs.SnapRefImageReference(bytes(3), (1, 1), 512, .8, mode='style')
        for cls in (nodes.RSMultiCharacterSampler, prog.RSMultiCharacterProgressiveSampler):
            with self.subTest(node=cls.__name__, style_only=True), \
                    patch.object(cosmos, 'prepare_sampler', return_value=(model, None, None)), \
                    patch.object(snap, 'select_snapref', side_effect=RuntimeError('style only')) as select:
                with self.assertRaisesRegex(RuntimeError, 'style only'):
                    cls().generate(model=model, clip=None, vae=None, character_pipe=replace(pipe, snapref_style=style),
                                   prompt='test', negative_prompt='', snapref_adapter='', snapref_two_characters=True)
                select.assert_called_once_with('auto', False, [], style)

    def test_scene_pose_reference_conflicts_report_available_controls(self):
        from comfy import model_base
        if not all(hasattr(model_base, name) for name in ('Krea2', 'MOSSImage')):
            self.skipTest('Requires Krea2 and MOSS model classes')
        nodes = importlib.import_module(PKG + '.nodes')
        chars = importlib.import_module(PKG + '.characters')
        refs = importlib.import_module(PKG + '.image_reference')
        pose = importlib.import_module(PKG + '.pose3d')
        pipe = chars.CharacterPipe((chars.Character('left', reference=refs.ImageReference(bytes(3), (1, 1), 384, 1.)),))
        plan = dict(scene=pose.default_scene(), mode='auto', strength=1., start=0., end=1.)
        sample = nodes.RSMultiCharacterSampler().generate

        class ReferencePreparationReached(Exception):
            pass

        for family, model_class in (('Krea2', model_base.Krea2), ('MOSS', model_base.MOSSImage)):
            with self.subTest(family=family), patch.object(refs, 'prepare_model_references', side_effect=ReferencePreparationReached) as prepare:
                model = SimpleNamespace(model=object.__new__(model_class), model_options={})
                args = (model, None, None)
                with self.assertRaisesRegex(ValueError, rf'{family} learned 3D pose.*pose_control=masks_only.*regional') as conflict:
                    sample(*args, replace(pipe, pose3d_json=json.dumps(plan)), 'common', '')
                self.assertNotRegex(str(conflict.exception), 'Anima|SnapRef|Reference Frame v2')

                model.model_options['rs_3d_pose'] = {'family': family}
                with self.assertRaisesRegex(ValueError, rf'{family} learned 3D pose.*strength=0.*regional'):
                    sample(*args, pipe, 'common', '')
                prepare.assert_not_called()

                model.model_options.clear()
                masks_only = json.dumps({**plan, 'mode': 'masks_only'})
                snap = refs.SnapRefImageReference(bytes(3), (1, 1), 384, 1.)
                snap_pipe = replace(pipe, characters=(replace(pipe.characters[0], reference=snap),), pose3d_json=masks_only)
                with self.assertRaisesRegex(ValueError, rf'anima_method=reference_frame.*{family}'):
                    sample(*args, snap_pipe, 'common', '')
                with self.assertRaises(ReferencePreparationReached):
                    sample(*args, replace(pipe, pose3d_json=masks_only), 'common', '')
                self.assertEqual(prepare.call_args.args[4:6], (family, 'regional'))

    def test_krea_mixed_native_attention_and_negative(self): self.joint('Krea2',boxes='mixed')
    def test_moss_mixed_native_attention_and_negative(self): self.joint('MOSS',boxes='mixed')

    def test_krea_boxes_native_attention_and_negative(self): self.joint('Krea2',boxes=True)
    def test_moss_boxes_native_attention_and_negative(self): self.joint('MOSS',boxes=True)
    def test_krea_shape_native_attention_and_negative(self): self.joint('Krea2',boxes='shape')
    def test_moss_shape_native_attention_and_negative(self): self.joint('MOSS',boxes='shape')

    def test_anima_cross_modes_and_shortened_hold_schedule(self):
        engine = importlib.import_module(PKG + '.engine')
        def invoke(x, t, context, **kwargs):
            return context
        invoke.class_obj = SimpleNamespace(blocks=[], patch_spatial=1)
        for mode in ('cross', 'cross_self', 'cross_compact', 'cross_exclusive', 'character_first'):
            with self.subTest(mode=mode):
                audit = dict(forwards=[], restored_forwards=0)
                router = engine.AnimaRouting([], torch.ones(1, 2, 2), mode, audit, 1,
                                             spatial_separation_schedule='hold_decay', boundary_hold_steps=3)
                router.contexts = [torch.randn(1, 1, 8)]
                router.sigmas = [1., .5]
                t = torch.tensor([.5])
                out = router.forward(invoke, torch.randn(1, 4, 1, 2, 2), t, torch.randn(1, 1, 8),
                                     transformer_options=dict(cond_or_uncond=[0], sigmas=t))
                self.assertEqual(out.shape, (1, 2, 8))
                if mode == 'character_first':
                    self.assertEqual(audit['forwards'][0]['spatial_separation'], router.initial_spatial_separation)

    def test_anima_native_tensor_containers_and_backend_argument(self):
        from comfy import model_base
        if not hasattr(model_base, "Anima"):
            self.skipTest("Anima is not implemented in this ComfyUI checkout")
        from comfy.ldm.cosmos.predict2 import Attention
        engine = importlib.import_module(PKG+'.engine')
        torch.manual_seed(44)
        block = SimpleNamespace(
            self_attn=Attention(16,n_heads=2,head_dim=8,operations=self.ops,dtype=torch.float32),
            cross_attn=Attention(16,context_dim=16,n_heads=2,head_dim=8,operations=self.ops,dtype=torch.float32))
        for module in [block.self_attn,block.cross_attn]:
            for p in module.parameters(): p.data.uniform_(-.1,.1)
        saved = [block.self_attn.attn_op,block.cross_attn.attn_op]
        masks = torch.zeros(2,2,4)
        masks[0,:,:2]=1
        masks[1,:,2:]=1
        audit = dict(forwards=[],cross_calls=0,self_calls=0,restored_forwards=0)
        r = engine.AnimaRouting([],masks,'character_first',audit,3)
        r.contexts=[torch.randn(1,4,16),torch.randn(1,5,16)]
        r.sigmas=[1.,.5,.1]
        def invoke(x,t,context,**kwargs):
            opts={**kwargs['transformer_options'],'block_index':0}
            tokens=x.flatten(2).transpose(1,2)
            tokens=block.self_attn(tokens,transformer_options=opts)
            return block.cross_attn(tokens,context,transformer_options=opts)
        invoke.class_obj=SimpleNamespace(blocks=[block],patch_spatial=1)
        with torch.no_grad():
            out=r.forward(invoke,torch.randn(1,16,1,2,4),torch.tensor([.5]),torch.randn(1,3,16),
                          transformer_options={'cond_or_uncond':[0],'sigmas':torch.tensor([.5])})
        self.assertEqual(out.shape,(1,8,16))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(audit['cross_calls'],1)
        self.assertEqual(audit['self_calls'],1)
        self.assertEqual(saved,[block.self_attn.attn_op,block.cross_attn.attn_op])


if __name__=='__main__': unittest.main()
