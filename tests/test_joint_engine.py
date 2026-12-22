import copy
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pkg = Path(__file__).resolve().parents[1].name
j = importlib.import_module(pkg+'.joint_engine')
n = importlib.import_module(pkg+'.nodes')
m = importlib.import_module(pkg+'.metadata')
c = importlib.import_module(pkg+'.characters')


def attention(q,k,v,heads,mask=None,skip_reshape=False,skip_output_reshape=False,**kwargs):
    if not skip_reshape:
        q,k,v = [a.unflatten(-1,(heads,-1)).transpose(1,2) for a in (q,k,v)]
    out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    return out if skip_output_reshape else out.transpose(1,2).flatten(2)


class JointTests(unittest.TestCase):
    def make(self,family):
        masks=torch.zeros(2,2,4)
        masks[0,:,:2]=1
        masks[1,:,2:]=1
        audit=dict(cross_calls=0,self_calls=0,text_refiner_calls=0,forwards=[],restored_forwards=0)
        r=j.JointRouting(family,[(torch.randn(1,3,6),{}),(torch.randn(1,4,6),{})],masks,n.DEFAULTS,audit)
        r.sigmas=[10.,5.,1.]
        r.state=dict(lengths=[2,3,4],groups=[torch.tensor([0,1,4,5]),torch.tensor([2,3,6,7])],
                     image_tokens=8,common=.3,gain=1.2,separation=.5,
                     record=dict(joint_calls=0,text_refiner_calls=0))
        return r

    def test_krea_boost_rejects_signed_zero_mismatch_and_uses_native_afterward(self):
        boost_class = importlib.import_module(pkg + '.krea2_boost').KreaBoost
        audit = {}
        boost = boost_class('cpu', audit)
        self.assertIn('NVIDIA CUDA', audit['fallback_reason'])
        native = lambda: torch.zeros(1, dtype=torch.bfloat16)
        calls = []

        def candidate():
            calls.append(True)
            return torch.full((1,), -0.0, dtype=torch.bfloat16)

        for _ in range(2):
            output = boost._try('norm', (1,), native, candidate)
            self.assertTrue(torch.equal(output.view(torch.int16), native().view(torch.int16)))
        self.assertEqual(calls, [True])
        self.assertEqual(audit['bit_checks_failed'], 1)

    def test_krea_boost_falls_back_when_a_kernel_cannot_load(self):
        boost_class = importlib.import_module(pkg + '.krea2_boost').KreaBoost
        audit = {}
        boost = boost_class('cpu', audit)
        expected = torch.zeros(1, dtype=torch.bfloat16)

        def missing_kernel():
            raise RuntimeError('CUDA driver load failed')

        self.assertIs(boost._try('norm', (1,), lambda: expected, missing_kernel), expected)
        self.assertEqual(audit['kernel_fallback_reason'], 'CUDA driver load failed')
        self.assertFalse(boost.verified['norm', (1,)])

    def test_krea_compact_attention_checks_the_original_dense_mask(self):
        boost_class = importlib.import_module(pkg + '.krea2_boost').KreaBoost
        boost = boost_class('cpu', {})
        q = torch.zeros(1, 4, 3, 8, dtype=torch.float16)
        kv = q[:, :2].contiguous()
        mask = q.new_zeros((1, 5)).expand(3, -1)
        calls = []

        def sdpa(q, k, v, heads, mask, enable_gqa=False, **kwargs):
            calls.append((mask.is_contiguous(), k.shape[1], enable_gqa))
            return torch.full_like(q, 0. if mask.is_contiguous() else -0.)

        boost.sdpa = sdpa
        for _ in range(3):
            out = boost.regional_attention(sdpa, q, kv, kv, 4, mask,
                                           grouped=True, compact_bias=True, skip_reshape=True)
            self.assertTrue(torch.equal(out.view(torch.int16), q.view(torch.int16)))
        self.assertEqual(calls, [(True, 4, False), (False, 2, True), (True, 4, False),
                                 (False, 4, False), (True, 4, False)])
        self.assertEqual(boost.audit['bit_checks_failed'], 2)

    def test_krea_keeps_the_compact_mask_when_gqa_is_unavailable(self):
        boost_class = importlib.import_module(pkg + '.krea2_boost').KreaBoost
        boost = boost_class('cpu', {})
        q = torch.zeros(1, 4, 3, 8, dtype=torch.float16)
        kv = q[:, :2].contiguous()
        mask = q.new_zeros((1, 5)).expand(3, -1)
        calls = []

        def sdpa(q, k, v, heads, mask, enable_gqa=False, **kwargs):
            calls.append((mask.is_contiguous(), k.shape[1], enable_gqa))
            if enable_gqa:
                raise RuntimeError('no grouped backend')
            return q

        boost.sdpa = sdpa
        for _ in range(3):
            out = boost.regional_attention(sdpa, q, kv, kv, 4, mask,
                                           grouped=True, compact_bias=True, skip_reshape=True)
            self.assertIs(out, q)
        self.assertEqual(calls, [(True, 4, False), (False, 2, True), (True, 4, False),
                                 (False, 4, False), (False, 4, False)])
        self.assertEqual(boost.audit['compact_bias_calls'], 2)

    def test_krea_fp16_only_uses_compact_attention_above_dense_cache_limit(self):
        routing = self.make('Krea2')
        routing.state['image_tokens'] = 4096
        self.assertFalse(routing.dense_bias_exceeds_cache(2))
        routing.state['image_tokens'] = 16384
        self.assertTrue(routing.dense_bias_exceeds_cache(2))
        routing.state = None
        self.assertFalse(routing.dense_bias_exceeds_cache(2))

    def test_moss_compact_bias_preserves_every_mask_value(self):
        for boxes in (False, True):
            with self.subTest(boxes=boxes):
                r = self.make('MOSS')
                if boxes:
                    r.masks[0, :, 2] = 1
                    r.state['groups'] = j.token_groups(r.masks, 2, 4, boxes=True)
                    r.state['exclusive'] = .75
                q = torch.zeros(1, 17, 16, dtype=torch.bfloat16)
                dense = list(r.attention_calls(r.state, q, True, 0, 8))
                compact = list(r.attention_calls(r.state, q, True, 0, 8, compact=True))
                self.assertEqual(len(compact), len(dense))
                for actual, expected in zip(compact, dense, strict=True):
                    for a, b in zip(actual, expected, strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    bias = actual[2]
                    if bias is not None:
                        self.assertEqual(bias.untyped_storage().nbytes(), bias.shape[1] * bias.element_size())

    def test_moss_compact_attention_rejects_a_bit_mismatch_and_reuses_the_decision(self):
        MossAttentionBoost = importlib.import_module(pkg + '.moss_boost').MossAttentionBoost
        audit = dict(compact_attention_calls=0, dense_fallback_calls=0,
                     verified_layouts=0, rejected_layouts=0)
        boost = MossAttentionBoost('cpu', audit)
        q = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
        bias = q.new_zeros((1, 2)).expand(2, -1)
        strides = []

        def attention(q, k, v, heads, mask):
            strides.append(mask.stride(0))
            return torch.full_like(q, -0. if mask.stride(0) == 0 else 0.)

        for _ in range(2):
            result = boost.attention(attention, q, q, q, 1, bias)
            self.assertTrue(torch.equal(result.view(torch.int16), q.view(torch.int16)))
        self.assertEqual(strides, [2, 0, 2])
        self.assertEqual(audit['rejected_layouts'], 1)
        self.assertEqual(audit['dense_fallback_calls'], 2)

    def test_moss_compact_attention_falls_back_after_a_verified_layout_stops_working(self):
        MossAttentionBoost = importlib.import_module(pkg + '.moss_boost').MossAttentionBoost
        audit = dict(compact_attention_calls=0, dense_fallback_calls=0,
                     verified_layouts=0, rejected_layouts=0)
        boost = MossAttentionBoost('cpu', audit)
        q = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
        bias = q.new_zeros((1, 2)).expand(2, -1)
        compact_supported = True

        def attention(q, k, v, heads, mask):
            if not compact_supported and not mask.is_contiguous():
                raise RuntimeError('compact bias unavailable')
            return q

        self.assertIs(boost.attention(attention, q, q, q, 1, bias), q)
        compact_supported = False
        for _ in range(2):
            self.assertIs(boost.attention(attention, q, q, q, 1, bias), q)
        self.assertEqual(audit['compact_attention_calls'], 1)
        self.assertEqual(audit['dense_fallback_calls'], 2)
        self.assertEqual(audit['rejected_layouts'], 1)

    def test_moss_packaged_attention_rejects_and_reuses_a_layout_check(self):
        module = importlib.import_module(pkg + '.moss_boost')
        boost = module.MossAttentionBoost('cpu', {})
        boost.active = True
        q = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        mask = q.new_zeros((1, 2)).expand(2, -1)
        launches = []
        calls = []

        def launch(q, k, v, heads, mask):
            launches.append(mask.stride())
            return torch.full_like(q, -0.)

        def native(q, k, v, heads, mask):
            calls.append(mask.stride())
            return q

        target = pkg + '.moss_boost_attention'
        kernels = SimpleNamespace(masked_attention=launch)
        parent = sys.modules[pkg]
        with patch.dict(sys.modules, {target: kernels}), patch.object(
            parent, 'moss_boost_attention', kernels, create=True,
        ):
            self.assertIs(boost.kernel_attention(native, q, q, q, 1, mask), q)
            self.assertIsNone(boost.kernel_attention(native, q, q, q, 1, mask))
        self.assertEqual(launches, [(0, 1)])
        self.assertEqual(calls, [(2, 1)])
        self.assertEqual(boost.audit['kernel_checks_failed'], 1)

    def test_matches_dense_joint_reference_for_both_token_orders_and_layouts(self):
        torch.manual_seed(49)
        for family in ('Krea2','MOSS'):
            for shaped in (False,True):
                for output_shaped in (False,True):
                    r=self.make(family)
                    q,k,v=[torch.randn(1,17,16,dtype=torch.float64) for _ in range(3)]
                    mask=torch.full((17,17),-torch.inf,dtype=q.dtype)
                    ts=8 if family=='MOSS' else 0
                    im=0 if family=='MOSS' else 9
                    text=[torch.arange(ts+a,ts+b) for a,b in [(0,2),(2,5),(5,9)]]
                    images=torch.arange(im,im+8)
                    mask[text[0][:,None],torch.cat([text[0],images])]=0
                    vv=v[:,None,:,:].expand(1,17,17,16).clone()
                    for slot,group in enumerate(r.state['groups']):
                        own=group+im
                        mask[text[slot+1][:,None],torch.cat([text[slot+1],own])]=0
                        mask[own[:,None],images]=math.log(.5)
                        mask[own[:,None],own]=0
                        mass=2/1.3
                        mask[own[:,None],text[0]]=math.log(.3*mass/2)
                        mask[own[:,None],text[slot+1]]=math.log(mass/len(text[slot+1]))
                        vv[:,own[:,None],text[slot+1]]*=1.2
                    # Gains apply to image queries only, so use a per-query reference.
                    qr, kr = (j.moss_caption_positions(q,2,[2,3,4],8), j.moss_caption_positions(k,2,[2,3,4],8)) if family=="MOSS" else (q,k)
                    expected=torch.cat([attention(qr[:,i:i+1],kr,vv[:,i],2,mask[i:i+1]) for i in range(17)],1)
                    if shaped:q,k,v=[a.unflatten(-1,(2,8)).transpose(1,2) for a in (q,k,v)]
                    actual=r.attention(attention,q,k,v,2,skip_reshape=shaped,skip_output_reshape=output_shaped,
                                       transformer_options={'block_index':0})
                    if output_shaped:expected=expected.unflatten(-1,(2,8)).transpose(1,2)
                    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)

    def test_moss_rotary_translation_matches_native_single_caption_distances(self):
        # Independent scalar rotation reference for the f-axis of 32-D heads.
        torch.manual_seed(4)
        raw=torch.randn(1,17,2,32,dtype=torch.float32)
        native=torch.tensor([9]*8+list(range(9)))
        desired=torch.tensor([9]*8+[7,8]+[6,7,8]+[5,6,7,8])
        def rotate(positions):
            out=raw.clone()
            for tok,pos in enumerate(positions):
                for freq in range(4):
                    angle=float(pos)/(10000**(freq/4))
                    a,b=raw[:,tok,:,4+freq],raw[:,tok,:,20+freq]
                    out[:,tok,:,4+freq]=a*math.cos(angle)-b*math.sin(angle)
                    out[:,tok,:,20+freq]=b*math.cos(angle)+a*math.sin(angle)
            return out
        actual=j.moss_caption_positions(rotate(native).flatten(2),2,[2,3,4],8)
        torch.testing.assert_close(actual,rotate(desired).flatten(2),atol=5e-7,rtol=5e-7)
        torch.testing.assert_close(actual[:,:8],rotate(native).flatten(2)[:,:8],atol=0,rtol=0)

    def test_foreign_caption_cannot_change_own_image_queries_or_text_refiners(self):
        torch.manual_seed(19)
        for family in ('Krea2','MOSS'):
            r=self.make(family)
            q,k,v=[torch.randn(1,17,16,dtype=torch.float64) for _ in range(3)]
            ts=8 if family=='MOSS' else 0
            im=0 if family=='MOSS' else 9
            kwargs={'transformer_options':{'block_index':0}}
            actual=r.attention(attention,q,k,v,2,**kwargs)
            k[:,ts+5:ts+9]+=100.
            v[:,ts+5:ts+9]-=200.
            other=r.attention(attention,q,k,v,2,**kwargs)
            torch.testing.assert_close(actual[:,r.state['groups'][0]+im],other[:,r.state['groups'][0]+im],atol=0,rtol=0)
            q,k,v=[torch.randn(1,9,16,dtype=torch.float64) for _ in range(3)]
            actual=r.attention(attention,q,k,v,2)
            k[:,5:]+=100.
            v[:,5:]-=200.
            other=r.attention(attention,q,k,v,2)
            torch.testing.assert_close(actual[:,:5],other[:,:5],atol=0,rtol=0)

    def test_cfg_negative_keeps_native_context_and_scope_restores_on_failure(self):
        for family in ('Krea2','MOSS'):
            for kinds in ([0,1],[1,0],[0],[1]):
                r=self.make(family)
                r.state=None
                x=torch.randn(len(kinds),4,2,4)
                t=torch.ones(len(kinds))
                ctx=torch.randn(len(kinds),2,6)
                seen=[]
                def invoke(xb,tb,cb,options):
                    index=len(seen)
                    kind=kinds[index]
                    seen.append(kind)
                    self.assertEqual(options['cond_or_uncond'],[kind])
                    if kind==1:
                        torch.testing.assert_close(cb,ctx[index:index+1])
                        self.assertIsNone(r.state)
                    else:self.assertEqual(cb.shape[1],9)
                    return xb
                out=r.forward(invoke,x,t,ctx,{'cond_or_uncond':kinds,'sigmas':torch.tensor([5.])},(2,4))
                torch.testing.assert_close(out,x)
                self.assertIsNone(r.state)
                def broken(*args):raise RuntimeError('cancelled')
                with self.assertRaisesRegex(RuntimeError,'cancelled'):
                    r.forward(broken,x,t,ctx,{'cond_or_uncond':kinds,'sigmas':torch.tensor([5.])},(2,4))
                self.assertIsNone(r.state)

    def test_plan_reuse_preserves_attention_bits_and_rebuilds_for_next_step(self):
        for family in ('Krea2', 'MOSS'):
            with self.subTest(family=family):
                r = self.make(family)
                r.state = None
                r.settings = {**r.settings, 'boundary_hold_steps': 1}
                x = torch.randn(1, 4, 2, 4)
                t = torch.ones(1)
                context = torch.randn(1, 2, 6)
                options = {'cond_or_uncond': [0]}
                q, k, v = [torch.randn(1, 2, 17, 8) for _ in range(3)]
                v.view(torch.int32)[:, :, 0, :2] = torch.tensor([-(2**31), 0x7f800001], dtype=torch.int32)
                saved_v = v.view(torch.uint8).clone()
                kwargs = dict(skip_reshape=True, skip_output_reshape=True, transformer_options={'block_index': 0})

                def execute(results):
                    def backend(q, k, v, heads, mask, **kwargs):
                        results.append(tuple((tensor.stride(), tensor.contiguous().view(torch.uint8).clone())
                                             for tensor in (q, k, v, mask) if tensor is not None))
                        return q
                    # Only the host PyTorch backend is allowed to share plans.
                    host = SimpleNamespace(attention_pytorch=backend)
                    with patch.dict(sys.modules, {"comfy.ldm.modules.attention": host}):
                        return r.attention(backend, q, k, v, 2, **kwargs)

                plans, outputs = [], []

                def invoke(xb, *_):
                    reference, optimized = [], []
                    state = r.state
                    # Compare against streaming masks and out-of-place gain.
                    plan_cache = state.pop('attention_plans')
                    expected = execute(reference)
                    state['attention_plans'] = plan_cache
                    actual = execute(optimized)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
                    for baseline, cached in zip(reference, optimized, strict=True):
                        for (stride1, bits1), (stride2, bits2) in zip(baseline, cached, strict=True):
                            self.assertEqual(stride1, stride2)
                            self.assertTrue(torch.equal(bits1, bits2))
                    plan = plan_cache[True][1]
                    execute([])
                    self.assertIs(plan_cache[True][1], plan)
                    with patch.object(j, 'MAX_CACHED_BIAS_BYTES', 0):
                        plan_cache.clear()
                        self.assertTrue(torch.equal(execute([]).view(torch.uint8), expected.view(torch.uint8)))
                        self.assertFalse(plan_cache)
                    plans.append(plan)
                    outputs.append(reference)
                    return xb

                def sample(*_):
                    for sigma in (10., 1.):
                        r.forward(invoke, x, t, context, {**options, 'sigmas': torch.tensor([sigma])}, (2, 4))

                r.sample(sample, None, torch.tensor([10., 5., 1., 0.]))
                self.assertIsNot(plans[0], plans[1])
                self.assertFalse(torch.equal(outputs[0][-1][-1][1], outputs[1][-1][-1][1]))
                self.assertTrue(torch.equal(v.view(torch.uint8), saved_v))
                self.assertIsNone(r.grid_groups)

    def test_text_cache_validates_bit_patterns_and_restores_forward(self):
        class Embedder(torch.nn.Module):
            calls = 0

            def forward(self, x, pe, transformer_options=None, mask=None):
                self.calls += 1
                return x.clone()

        module = Embedder().eval()
        model = SimpleNamespace(text_embedder=module)
        input = torch.ones(1, 2, 3)
        pe = torch.zeros_like(input)
        mask = torch.zeros(1, 2)
        cache, audit = {}, {'text_cache_hits': 0}
        layout = (0, (1, 1), 'patch-id')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            with j.reuse_text(model, 'MOSS', cache, layout, audit):
                first = module(input, pe, {}, mask)
                self.assertIs(module(input.clone(), pe=pe.clone(), mask=mask.clone()), first)
                pe[0, 0, 0] = -0.
                self.assertIsNot(module(input, pe, {}, mask), first)
                mask[0, 0] = -0.
                module(input, pe, {}, mask)
                raise RuntimeError('cancelled')
        self.assertEqual(module.calls, 3)
        self.assertEqual(audit['text_cache_hits'], 1)
        self.assertNotIn('forward', vars(module))
        with j.reuse_text(model, 'MOSS', cache, (0, (2,), 'patch-id'), audit):
            module(input, pe, {}, mask)
        self.assertEqual(module.calls, 4)
        with module.register_forward_hook(lambda *args: None):
            with j.reuse_text(model, 'MOSS', cache, layout, audit):
                self.assertNotIn('forward', vars(module))

    def test_short_schedules_and_engine_metadata_replay(self):
        host=SimpleNamespace(KSampler=SimpleNamespace(SAMPLERS=['euler_ancestral'],SCHEDULERS=['sgm_uniform']))
        with patch.dict(sys.modules,{'comfy.samplers':host}):
            for steps in (1,2,8,30,50,100,101,10000):n.validate_settings({**n.DEFAULTS,'seed':0,'steps':steps})
            for steps in (0,10001,True,8.5):
                with self.assertRaises(ValueError):n.validate_settings({**n.DEFAULTS,'seed':0,'steps':steps})
        pipe=c.CharacterPipe((c.Character('woman',x=.25),c.Character('man',x=.75)),'campus','bad')
        with tempfile.TemporaryDirectory() as tmp:
            for engine,steps in [('krea2-spatial-alpha-1',8),('moss-spatial-alpha-1',50)]:
                record=m.build_record(pipe,{**n.DEFAULTS,'seed':3,'steps':steps},{},[[.25,.5],[.75,.5]],{'spatial_slots':2},engine)
                for fmt in m.FORMATS:
                    path=m.save_image(Image.new('RGB',(16,16)),Path(tmp)/engine,record,fmt)
                    with Image.open(path) as image:
                        restored=m.pipe_from_record(m.read_record(image))
                        self.assertEqual(restored.characters,pipe.characters)
                        self.assertEqual(json.loads(restored.generation_json)['engine'],engine)
                        self.assertEqual(json.loads(restored.generation_json)['settings']['steps'],steps)
                        if fmt=='PNG':self.assertEqual(image.info['Source'],m.ENGINE_SOURCES[engine])
                        self.assertNotIn('workflow',image.info)

if __name__=='__main__':unittest.main()
