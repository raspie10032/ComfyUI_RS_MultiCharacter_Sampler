# SPDX-License-Identifier: GPL-3.0-only
"""GPU encoder for RS byte and word packets. Every packet is decoded before publication."""
import numpy as np
import torch

from .delta_cuda import T, launch, empty


def _dictionary(counts, budget):
    """Reserve one slot per observed symbol, then approximate its empirical frequency."""
    counts = counts.astype(np.float64)
    lo, hi = 0.0, float(budget)
    prob = counts / counts.sum()
    for _ in range(40):
        mid = (lo + hi) * .5
        if np.maximum(1, np.floor(mid * prob)).sum() <= budget:
            lo = mid
        else:
            hi = mid
    f = np.maximum(1, np.floor(lo * prob)).astype('<u4')
    extra = budget - int(f.sum())
    if extra:
        f[np.argsort(-counts * np.log1p(1.0/f))[:extra]] += 1
    if int(f.sum()) != budget or not f.all():
        raise ValueError("Invalid RS frequency table")
    return f


def _gpu(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda()


def _encode(raw, dt, shape, byte):
    n = len(raw)
    x = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    if byte:
        size = n
        hist = torch.zeros(256, dtype=torch.int32, device='cuda')
        launch('bytes', 'histogram', (size+255)//256, 256, x, hist, size)
    else:
        wide = dt == 'F32' and not np.any(np.frombuffer(raw, '<u2')[::2])
        if n % 2:
            x = torch.nn.functional.pad(x, (0, 1))
        x = x.view(torch.int16)
        if wide:
            x = x[1::2].contiguous()
        size = (x.numel()+T-1)//T*T
        rows = cols = 0
        axes = empty(0, torch.int16)
        if (x.numel() == size and (wide or dt == 'BF16') and len(shape) == 2
                and min(shape) >= 128 and sum(shape) % 2 == 0):
            rows, cols = shape
            a = x.view(shape).bitwise_and(32767).float()
            r, c = a.mean(1), a.mean(0)
            axes = torch.cat((c-r.mean(), r-r.mean())).round().short()
            del a
        if x.numel() < size:
            x = torch.nn.functional.pad(x, (0, size-x.numel()))
        hist = torch.zeros(65536, device='cuda', dtype=torch.int32)
        launch('words', 'shift', (size+255)//256, 256, x, axes, cols, size, hist)
    counts = hist.cpu().numpy()
    keys = np.flatnonzero(counts).astype('<u4')
    f = _dictionary(counts[keys], 4096 if byte else 65536)
    tiles = (size+T-1)//T
    tmp = empty((tiles, T+64), torch.uint16)
    lengths = empty(tiles, torch.int32)
    if byte:
        cdf = np.zeros((2, 257), dtype='<u2')
        cdf[0, keys+1] = f
        cdf[0] = cdf[0].cumsum()
        cdf[1] = np.arange(257)*16
        table = _gpu(cdf)
        launch('bytes', 'compress', (tiles+3)//4, 128, x, table, tmp, lengths, size)
        sections = [table.view(torch.uint8).flatten()]
        spec = dict(codec='qbyte12')
    else:
        table = np.zeros(65536, dtype='<u4')
        table[keys] = (np.cumsum(f, dtype='<u4') - f) | ((f-1)<<16)
        launch('words', 'code', (tiles+3)//4, 128, x, _gpu(table), tmp, lengths, tiles)
        entries = _gpu(np.stack((keys, table[keys]), 1))
        sections = [entries.view(torch.uint8).flatten(), axes.view(torch.uint8)]
        spec = dict(codec='words', k=len(keys), tiles=tiles, rows=rows, cols=cols, wide=int(wide))
    offsets = empty(tiles+1, torch.int32)
    offsets[0] = 0
    torch.cumsum(lengths, 0, dtype=torch.int32, out=offsets[1:])
    length = int(offsets[-1])
    if not tiles*64 <= length <= tiles*(T+64):
        raise ValueError("Invalid encoded tile lengths")
    head = torch.cat([*sections, offsets.view(torch.uint8)])
    total = (head.numel()+2*length+2+7)//8*8
    if total >= n:
        return None
    packet = empty(total)
    packet[:head.numel()].copy_(head)
    packet[head.numel()+2*length:].zero_()
    launch('words', 'collect', tiles, 256, tmp, offsets, packet[head.numel():])
    return packet.cpu().numpy(), spec


def encode(raw, dt, shape):
    if len(raw) >= 1024:
        result = _encode(raw, dt, shape, dt in ('I8', 'F8_E4M3', 'F8_E5M2'))
        if result is not None:
            return result
    return np.frombuffer(raw + bytes(-len(raw) % 8), dtype=np.uint8), dict(codec='raw')
