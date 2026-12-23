from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class _Packed:
    values: torch.Tensor
    scales: torch.Tensor


def _product(a, b, *, output_dtype=torch.float32):
    return F.scaled_mm(
        a.values,
        b.values.T,
        a.scales,
        F.ScalingType.BlockWise1x32,
        b.scales,
        F.ScalingType.BlockWise1x32,
        F.SwizzleType.SWIZZLE_32_4_4,
        F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=output_dtype,
        use_fast_accum=False,
    )
