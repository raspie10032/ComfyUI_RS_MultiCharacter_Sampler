"""Check the MOSS lookup tables against PyTorch across the finite BF16 input domain."""
import importlib
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
package = Path(__file__).resolve().parents[1].name


class MossSiTUTests(unittest.TestCase):
    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8, "requires NVIDIA Ampere or later")
    @torch.inference_mode()
    def test_finite_codes_with_permuted_gates(self):
        if importlib.util.find_spec("triton") is None:
            self.skipTest("Triton unavailable")
        situ = importlib.import_module(package + ".moss_situ")
        kernel = importlib.import_module(package + ".moss_situ_cuda")
        codes = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        finite = torch.where(codes.isfinite(), codes, 0).reshape(1, 8, 8192)
        gates = finite.flatten().roll(22391).reshape_as(finite)
        expected = (4.0 * torch.tanh(gates / 4.0) * torch.sigmoid(gates)) * (25.0 * torch.tanh(finite / 25.0))
        table_gate, table_hidden, ready = situ._tables(finite.device)
        torch.cuda.current_stream().wait_event(ready)
        out = torch.empty_like(finite)
        kernel.launch(torch.cat((finite, gates), dim=-1), table_gate, table_hidden, out)
        self.assertTrue(torch.equal(expected.view(torch.int16), out.view(torch.int16)))
