# SPDX-License-Identifier: GPL-3.0-only
"""Single-safetensors RSDELTA1 archives. The archive never selects paths or executable code."""
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open

from .archive import _identity, DELTA_FORMAT, SUFFIX
from .pack import _MAX_HEADER

MAGIC = b'RSDELTA1'
_BASE = 512
_DATA = '__rs_packed__.frames'
_INDEX = '__rs_packed__.index'


def _container(end, index):
    def entry(a, b):
        return dict(dtype='U8', shape=[b-a], data_offsets=[a,b])

    n = end - _BASE
    doc = {_DATA: entry(0, n), _INDEX: entry(n, n + len(index)),
           '__metadata__': {DELTA_FORMAT: sha256(index).hexdigest()}}
    encoded = json.dumps(doc, separators=(',', ':')).encode()
    if len(encoded) > _BASE - 8:
        raise ValueError("RS container header overflow")
    return struct.pack('<Q', _BASE - 8) + encoded.ljust(_BASE - 8, b' ')


def is_delta(path):
    if str(path).endswith('.rsdelta1'):
        return True
    with open(path, 'rb') as f:
        if int.from_bytes(f.read(8), 'little') != _BASE - 8:
            return False
        try:
            return DELTA_FORMAT in json.loads(f.read(_BASE - 8)).get('__metadata__', {})
        except (ValueError, AttributeError):
            return False

TYPES = dict(F32=torch.float32, F16=torch.float16, BF16=torch.bfloat16, U8=torch.uint8,
             I8=torch.int8, I32=torch.int32, I64=torch.int64, BOOL=torch.bool)
for key, attr in [('F8_E4M3', 'float8_e4m3fn'), ('F8_E5M2', 'float8_e5m2')]:
    if hasattr(torch, attr):
        TYPES[key] = getattr(torch, attr)


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate field in checkpoint")
    return obj


def header(data):
    if not 8 < len(data) <= _MAX_HEADER + 8 or int.from_bytes(data[:8], 'little') != len(data) - 8:
        raise ValueError("Invalid safetensors header length")
    spec = json.loads(data[8:], object_pairs_hook=_unique)
    meta = spec.pop('__metadata__', {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("Invalid safetensors metadata")
    tensors = []
    for name, rec in spec.items():
        dt, shape, (a, b) = rec['dtype'], rec['shape'], rec['data_offsets']
        if (not name or name.startswith('@') or dt not in TYPES or not isinstance(shape, list)
                or len(shape) > 16 or any(type(d) is not int or not 0 < d < (1 << 48) for d in shape)
                or type(a) is not int or type(b) is not int or b-a != prod(shape)*TYPES[dt].itemsize):
            raise ValueError(f"Unsupported tensor {name} ({dt})")
        tensors.append((a, b, name, dt, shape))
    tensors.sort()
    pos = 0
    for a, b, *_ in tensors:
        if a != pos:
            raise ValueError("Noncontiguous safetensors layout")
        pos = b
    if not tensors:
        raise ValueError("Empty checkpoint")
    return tensors, meta


def read_index(src):
    src.seek(0)
    if src.read(8) == MAGIC:
        # Legacy standalone archive with trailing length, hash and magic.
        src.seek(-16, 2)
        length, = struct.unpack('<Q', src.read(8))
        if src.read(8) != MAGIC or not 0 < length < 64 << 20:
            raise ValueError("Invalid RSDELTA1 footer")
        end = src.seek(-48-length, 2)
        tail = src.read(length)
        if sha256(tail).digest() != src.read(32):
            raise ValueError("Damaged RSDELTA1 index")
        pos = 8
    else:
        src.seek(0)
        head = src.read(_BASE)
        tensors, meta = header(head)
        if (len(tensors) != 2 or tensors[0][2:4] != (_DATA, 'U8') or
                tensors[1][2:4] != (_INDEX, 'U8') or DELTA_FORMAT not in meta or
                tensors[-1][1]+_BASE != src.seek(0, 2)):
            raise ValueError("Expected an RS delta .comp.safetensors file")
        a, b = tensors[1][:2]
        if not 0 < b - a < 64 << 20:
            raise ValueError("Oversized RS delta index")
        end = src.seek(_BASE+a)
        tail = src.read(b-a)
        if head != _container(end, tail):
            raise ValueError("Invalid RS delta container or index checksum")
        pos = _BASE
    item, = json.loads(tail, object_pairs_hook=_unique)
    total = 0
    for r in item['frames']:
        if (type(r['offset']) is not int or r['offset'] != pos or
                any(type(r[k]) is not int or not 0 < r[k] <= 1 << 28 for k in ('raw','size'))
                or r['size'] % 8):
            raise ValueError("Invalid frame extent")
        pos += r['size']
        total += r['raw']
    if pos != end or total != item['raw']:
        raise ValueError("Mismatched archive size")
    return item


def restore(path, device, *, stream_int8=False, interrupt=None):
    """Verify original file hash. Keep compressed CPU packets for streamed Linear weights."""
    from .delta_cuda import validate, decode

    state, packed = {}, {}
    digest = sha256()
    with torch.cuda.device(device), Path(path).open('rb') as src:
        info = read_index(src)
        frames = iter(info['frames'])
        err = torch.zeros(1, dtype=torch.int32, device=device)

        def read(r):
            if interrupt:
                interrupt()
            packet = torch.empty(r['size'], dtype=torch.uint8, device='cpu')
            buf = packet.numpy()
            if src.readinto(buf) != len(buf) or sha256(buf).hexdigest() != r['sha']:
                raise ValueError(f"Damaged packet for {r['name']}")
            validate(buf, r)
            raw = decode(packet.to(device), r, err).cpu()
            digest.update(raw.numpy())
            return packet, raw

        first = next(frames, None)
        if not first or first['name'] != '@header' or first['raw'] > _MAX_HEADER+8:
            raise ValueError("Missing safetensors header")
        src.seek(first['offset'])
        tensors, meta = header(read(first)[1].numpy().tobytes())
        if tensors[-1][1] + first['raw'] != info['raw']:
            raise ValueError("Invalid original tensor lengths")
        for a, b, name, dt, shape in tensors:
            remaining, chunks = b-a, []
            matrix = stream_int8 and dt == 'I8' and name.endswith('.weight') and len(shape) == 2
            while remaining:
                r = next(frames, None)
                if not r or r['name'] != name or r['dt'] != dt or r['raw'] > remaining:
                    raise ValueError(f"Wrong frame for {name}")
                packet, raw = read(r)
                if matrix:
                    if r['raw'] != b-a or r['codec'] not in ('raw', 'qbyte12'):
                        raise ValueError(f"Expected one byte packet per integer matrix at {name}")
                    packed[name] = packet, r, shape
                else:
                    chunks.append(raw)
                remaining -= r['raw']
            if not matrix:
                data = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
                state[name] = data.view(TYPES[dt]).reshape(shape)
        if next(frames, None) or err.item() or digest.hexdigest() != info['sha256']:
            raise ValueError("RSDELTA1 restoration failed, original file digest mismatch")
    return state, meta, packed


def pack(source, destination, device, progress=None, *, diffusion=False):
    """Create a single verified archive. Never overwrite a previous conversion."""
    from .delta_encode import encode
    from .delta_cuda import validate, decode
    from .pack import _source_header

    source, destination = Path(source), Path(destination)
    if not destination.name.endswith(SUFFIX):
        raise ValueError(f"Expected a new {SUFFIX} file")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    partial = None
    try:
        with torch.cuda.device(device), source.open('rb') as src, NamedTemporaryFile(
                dir=destination.parent, prefix='.rs-delta-', suffix='.part', delete=False) as dst:
            partial = Path(dst.name)
            initial = _identity(os.fstat(src.fileno()))
            specs, meta, base = _source_header(source, src)
            if diffusion:
                from .delta_loader import check_source
                check_source(specs, meta, src, base)
            src.seek(0)
            tensors, _ = header(src.read(base))
            if tensors[-1][1]+base != initial[2]:
                raise ValueError("Source size mismatch")
            dst.write(bytes(_BASE))
            frames, digest = [], sha256()
            err = torch.zeros(1, dtype=torch.int32, device=device)
            src.seek(0)
            plan = [(0, base, '@header', 'bytes', [])] + tensors
            for i, (a, b, name, dt, shape) in enumerate(plan):
                remaining = b-a
                while remaining:
                    n = min(remaining, 1 << 28)
                    raw = bytearray(n)
                    if src.readinto(raw) != n:
                        raise EOFError(name)
                    digest.update(raw)
                    packet, r = encode(raw, dt, shape if n == b-a else [])
                    r.update(name=name, dt=dt, size=len(packet), raw=n, offset=dst.tell(), sha=sha256(packet).hexdigest())
                    validate(packet, r)
                    y = decode(torch.from_numpy(packet).to(device), r, err)
                    if not torch.equal(y.cpu(), torch.frombuffer(raw, dtype=torch.uint8)) or err.item():
                        raise ValueError(f"Lossless verification failed at {name}")
                    dst.write(packet)
                    frames.append(r)
                    remaining -= n
                    del packet, y, raw
                if progress:
                    progress(i+1, len(plan))
            info = dict(name=source.name, raw=initial[2], frames=frames, sha256=digest.hexdigest())
            tail = json.dumps([info], separators=(',', ':')).encode()
            if len(tail) >= 64 << 20 or _identity(source.stat()) != initial:
                raise ValueError("Oversized index or source changed during conversion")
            head = _container(dst.tell(), tail)
            dst.write(tail)
            dst.seek(0)
            dst.write(head)
            dst.flush()
            os.fsync(dst.fileno())
        with safe_open(partial, framework="pt", device="cpu") as sf, partial.open('rb') as f:
            if set(sf.keys()) != {_DATA, _INDEX} or read_index(f)['sha256'] != info['sha256']:
                raise ValueError("Incomplete RS delta checkpoint")
        os.link(partial, destination)
        return partial.stat().st_size
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
