"""Check the Blackwell FFN's partial tiles and per-CFG gates."""

import importlib
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boost = importlib.import_module(Path(__file__).resolve().parents[1].name + '.anima_boost_blackwell')


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (12, 0) and not boost.portable_cuda.prefer_ptx(),
                     'requires the SM 12.0 TMA cubin path')
class AnimaRuntimeFFNTests(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_tiles_do_not_write_into_next_cfg_item(self):
        device = torch.device('cuda', torch.cuda.current_device())
        rng = torch.Generator(device=device).manual_seed(281)

        def random(*shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

        # Use a shape in the routed range. Tiny GEMMs can use a different
        # PyTorch accumulation order and are outside the production route.
        tokens = 4097
        inputs = random(2, tokens, 2048)
        gate = random(2, 1, 2048)
        residual = random(*inputs.shape)
        table = boost._gelu_table(torch.cuda.current_stream(device))
        up_weight, down_weight = random(8192, 2048) * 0.02, random(2048, 8192) * 0.02
        up = torch.empty((2, tokens, 8192), device=device, dtype=inputs.dtype)
        result = torch.empty_like(inputs)

        def project(values, weight, out, epilogue, gelu=0, skip=0, scale=0):
            args = boost._runtime_ffn_args.pack(out.data_ptr(), gelu, skip, scale, tokens, 0, 0)
            boost.cuda.blackwell_tma(values, weight, f'tma-ffn-runtime-{epilogue}', out, args, image_tokens=tokens)

        project(inputs, up_weight, up, 1, gelu=table.data_ptr())
        project(up, down_weight, result, 2, skip=residual.data_ptr(), scale=gate.data_ptr())
        up_expected = torch.nn.functional.gelu(torch.nn.functional.linear(inputs, up_weight))
        expected = torch.addcmul(residual, gate, torch.nn.functional.linear(up_expected, down_weight))
        self.assertTrue(torch.equal(up.view(torch.int16), up_expected.view(torch.int16)))
        self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
