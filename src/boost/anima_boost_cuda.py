# SPDX-License-Identifier: GPL-3.0-only
"""Load the packaged CUDA images on PyTorch's current CUDA stream."""

import ctypes as ct
import json
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from struct import Struct
import sys
from threading import Lock
from zipfile import BadZipFile, ZipFile

import torch
from torch.nn.functional import layer_norm

from . import portable_cuda


BUNDLE = Path(__file__).with_name("anima_boost_kernels.zip")
_pointer = ct.c_void_p
_int = ct.c_int
_uint = ct.c_uint
_uint64 = ct.c_uint64
_parameters = _pointer * 5
_adaln_args = Struct("@7Qif")
_attention_args = Struct("@6Q11i2Q")
_projection_args = Struct("@10Q4i2Q")
_tensor_map_args = Struct("<128sIIQQ")


def _check(function, *arguments):
    status = function(*arguments)
    if status == 2:  # CUDA_ERROR_OUT_OF_MEMORY
        raise torch.cuda.OutOfMemoryError(f"{function.__name__} ran out of CUDA memory")
    if status:
        raise RuntimeError(f"{function.__name__} returned CUDA error {status}")


def supports_bundled_cuda_platform():
    return ct.sizeof(_pointer) == 8 and (sys.platform.startswith("linux") or sys.platform == "win32")


def _bind_driver_function(driver, name, arguments):
    try:
        function = getattr(driver, name)
    except AttributeError as error:
        raise RuntimeError(f"NVIDIA CUDA driver does not export {name}") from error
    function.argtypes = arguments
    function.restype = _int
    return function


@lru_cache(maxsize=1)
def _driver():
    if not supports_bundled_cuda_platform():
        raise RuntimeError("Bundled CUDA kernels require 64-bit Linux or Windows")
    if sys.platform == "win32":
        # LOAD_LIBRARY_SEARCH_SYSTEM32 uses the DLL installed by the NVIDIA driver.
        driver = ct.WinDLL("nvcuda.dll", winmode=0x00000800)
    else:
        driver = ct.CDLL("libcuda.so.1")
    signatures = {
        "cuModuleLoadData": [ct.POINTER(_pointer), _pointer],
        "cuModuleGetFunction": [ct.POINTER(_pointer), _pointer, ct.c_char_p],
        "cuModuleUnload": [_pointer],
        "cuFuncSetAttribute": [_pointer, _int, _int],
        "cuLaunchKernel": [_pointer] + [_uint] * 7 + [_pointer] * 3,
    }
    for name, arguments in signatures.items():
        _bind_driver_function(driver, name, arguments)
    return driver


@lru_cache(maxsize=1)
def _manifest():
    try:
        with ZipFile(BUNDLE) as bundle:
            return json.loads(bundle.read("manifest.json"))
    except (BadZipFile, KeyError, ValueError) as error:
        raise RuntimeError("Invalid packaged Anima Boost kernels") from error


@lru_cache(maxsize=1)
def _context_query():
    driver = _driver()
    if hasattr(driver, "cuCtxGetId"):
        return _bind_driver_function(driver, "cuCtxGetId", [_pointer, ct.POINTER(_uint64)]), True
    # Older NVIDIA drivers expose only the current context handle.
    return _bind_driver_function(driver, "cuCtxGetCurrent", [ct.POINTER(_pointer)]), False


def _context_id():
    query, unique = _context_query()
    if unique:
        value = _uint64()
        _check(query, None, ct.byref(value))
        return value.value
    handle = _pointer()
    _check(query, ct.byref(handle))
    if not handle.value:
        raise RuntimeError("No current CUDA context")
    return handle.value


def _context_cache(load):
    # Callers select the device before entry. Keep the finite set of loaded
    # symbols resident while their context may still have queued launches.
    entries = {}
    lock = Lock()

    @wraps(load)
    def lookup(*args):
        key = _context_id(), args
        if key not in entries:
            with lock:
                if key not in entries:
                    entries[key] = load(*args)
        return entries[key]

    return lookup


@contextmanager
def _module_from_image(driver, image):
    module = _pointer()
    _check(driver.cuModuleLoadData, ct.byref(module), ct.cast(ct.c_char_p(image), _pointer))
    try:
        yield module
    except BaseException:
        # A group can contain several symbols. Roll back once on construction
        # failure. Successful modules live until their owning context is freed.
        driver.cuModuleUnload(module)
        raise


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _stream(device, *buffers):
    stream = torch.cuda.current_stream(device)
    for tensor in buffers:
        if tensor is not None and tensor.is_cuda and tensor.numel():
            tensor.record_stream(stream)
    return stream.cuda_stream


def _load_module(driver, arch, name):
    try:
        if portable_cuda.use_ptx(arch, anima=True, name=name):
            image, _ = portable_cuda.image(f"anima/{name}")
        else:
            with ZipFile(BUNDLE) as bundle:
                image = bundle.read(f"{arch}/{name}.cubin")
    except (BadZipFile, KeyError) as error:
        raise RuntimeError(f"Missing packaged Anima Boost kernel: {arch}/{name}") from error
    return _module_from_image(driver, image)


class _Kernel:
    def __init__(self, driver, module, symbol, threads, shared, tensor_maps=()):
        self.module = module
        self.function = _pointer()
        self.threads = threads
        self.shared = shared
        self.tensor_maps = tensor_maps
        self.launch = driver.cuLaunchKernel
        _check(driver.cuModuleGetFunction, ct.byref(self.function), module, symbol.encode())
        if shared > 48 * 1024:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _check(driver.cuFuncSetAttribute, self.function, 8, shared)

    def __call__(self, grid, stream, arguments):
        value = ct.c_char_p(arguments)
        size = ct.c_size_t(len(arguments))
        # CUDA's packed argument buffer avoids constructing one pointer per parameter.
        extra = _parameters(1, ct.cast(value, _pointer), 2, ct.cast(ct.byref(size), _pointer), None)
        _check(self.launch, self.function, *grid, self.threads, 1, 1, self.shared, stream, None, extra)


def _arch(device):
    major, minor = torch.cuda.get_device_capability(device)
    return str(major * 10 + minor)


@_context_cache
def _load_kernel(device, arch, name):
    if portable_cuda.use_ptx(arch, anima=True, name=name):
        _, metadata = portable_cuda.image(f"anima/{name}")
    else:
        metadata = _manifest()[arch][name]
    driver = _driver()
    with _load_module(driver, arch, name) as module:
        return _Kernel(driver, module, **metadata)


@lru_cache(maxsize=1)
def _encode_tensor_map():
    arguments = [_pointer, _int, _uint, _pointer, ct.POINTER(_uint64), ct.POINTER(_uint64),
                 ct.POINTER(_uint), ct.POINTER(_uint), _int, _int, _int, _int]
    return _bind_driver_function(_driver(), "cuTensorMapEncodeTiled", arguments)


@lru_cache(maxsize=2048)
def _tensor_map(pointer, rows, cols, tile_rows, tile_cols, swizzle):
    storage = ct.create_string_buffer(128 + 63)
    address = (ct.addressof(storage) + 63) & ~63
    # CUDA expects the inner dimension first. The map uses BF16, no interleave
    # or special OOB fill, and 128 B L2 promotion, as in the build compiler.
    _check(_encode_tensor_map(), address, 9, 2, pointer,
           (_uint64 * 2)(cols, rows), (_uint64 * 1)(2 * cols),
           (_uint * 2)(tile_cols, tile_rows), (_uint * 2)(1, 1),
           0, swizzle, 2, 0)
    return _tensor_map_args.pack(ct.string_at(address, 128), rows, cols, cols, 1)


def blackwell_tma(inputs, weight, name, output, epilogue, *, buffers=(), image_tokens=None):
    n, k = weight.shape
    m = inputs.numel() // k
    with torch.cuda.device(inputs.device):
        kernel = _load_kernel(inputs.device, "120", name)
        input_layout, weight_layout = kernel.tensor_maps
        # The second 128 B map starts at byte 192 due to its 64 B alignment.
        arguments = (_tensor_map(inputs.data_ptr(), m, k, *input_layout["tile"], input_layout["swizzle"])
                     + bytes(40)
                     + _tensor_map(weight.data_ptr(), n, k, *weight_layout["tile"], weight_layout["swizzle"])
                     + epilogue)
        tile_m, _ = input_layout["tile"]
        tile_n, _ = weight_layout["tile"]
        rows = m if image_tokens is None else image_tokens
        grid = ((rows + tile_m - 1) // tile_m * (n // tile_n), m // rows, 1)
        kernel(grid, _stream(inputs.device, inputs, weight, output, *buffers), arguments)
    return output


def _validate(normalize, device):
    rng = torch.Generator(device=device).manual_seed(731)

    def random(shape, factor=1):
        return torch.randn(shape, generator=rng, device=device, dtype=torch.bfloat16) * factor

    for magnitude in (1, 16):
        x = random((2, 1, 7, 32, 2048), magnitude)
        update = random(x.shape, magnitude)
        scale, shift, gate = (random((2, 1, 1, 1, 2048)) for _ in range(3))
        for project in (None, update):
            residual, result = normalize(x, scale, shift, 1e-6, project, gate)
            expected = x if project is None else torch.addcmul(x, gate, project)
            expected_norm = layer_norm(expected, (2048,), eps=1e-6) * (1 + scale) + shift
            if not (torch.equal(residual.view(torch.int16), expected.view(torch.int16))
                    and torch.equal(result.view(torch.int16), expected_norm.view(torch.int16))):
                raise RuntimeError("kernel output differs from PyTorch in the BF16 self-check")


def load_adaln(device):
    """Load the packaged AdaLN kernels and compare them with PyTorch."""
    with torch.cuda.device(device):
        return _load_adaln(device)


@_context_cache
def _load_adaln(device):
    driver = _driver()
    with _load_module(driver, _arch(device), "adaln") as module:
        plain = _Kernel(driver, module, "without_gate", 128, 0)
        gated = _Kernel(driver, module, "with_gate", 128, 0)

        def normalize(x, scale, shift, eps, projected=None, gate=None):
            use_gate = projected is not None
            with torch.cuda.device(device):
                scale, shift = scale.contiguous(), shift.contiguous()
                gate = gate.contiguous() if use_gate else None
                result = torch.empty_like(x)
                residual = torch.empty_like(x) if use_gate else x
                buffers = (x, projected, gate, shift, scale, residual, result)
                if any(t is not None and t.data_ptr() % 8 for t in buffers):
                    raise RuntimeError("unaligned AdaLN vector")
                # The kernel advances to the next modulation row after H*W
                # tokens per timestep, or T*H*W for a shared timestep.
                tokens_per_row = x.numel() // scale.numel()
                arguments = _adaln_args.pack(*(t.data_ptr() if t is not None else 0 for t in buffers),
                                            tokens_per_row, eps)
                kernel = gated if use_gate else plain
                kernel((x.numel() // 2048, 1, 1), _stream(device, *buffers), arguments)
                return residual, result

        _validate(normalize, device)
    return normalize


def masked_attention(q, k, v, cells, priors, capability, *, variant):
    batch, heads, tokens, width = q.shape
    if variant.removesuffix('-mma8') in ('staged-padded', 'blackwell-padded-tail'):
        if (tokens < 128 or priors.ndim != 2 or priors.shape[1] < (tokens + 127) // 128 * 128
                or priors.stride(1) != 1 or priors.stride(0) % 8 or priors.data_ptr() % 16):
            raise ValueError("This attention kernel requires a padded, aligned 128-key bias tile")
    output = q.new_empty((batch, tokens, heads, width))
    arch = str(capability[0] * 10 + capability[1])
    with torch.cuda.device(q.device):
        kernel = _load_kernel(q.device, arch, f"attention-{variant}")
        query_tile = kernel.threads // 2
        grid = ((tokens + query_tile - 1) // query_tile, heads, batch)
        buffers = (q, k, v, cells, priors, output)
        strides = (*q.stride()[:-1], *k.stride()[:-1], *v.stride()[:-1], priors.stride(0))
        # The compiled Triton ABI ends with two unused scratch pointers.
        arguments = _attention_args.pack(*(t.data_ptr() for t in buffers), tokens, *strides, 0, 0)
        kernel(grid, _stream(q.device, *buffers), arguments)
    return output.flatten(2)


def project(x, w, *, kind, capability, table=None, factors=(), positive=0, residual=None, gate=None, ada_ffn=False):
    m = x.numel() // x.shape[-1]
    n = w.shape[0]
    batch = x.shape[0]
    tokens = m // batch
    ada = capability == (8, 9) and not portable_cuda.prefer_ptx()
    tiles_m = 64 if not ada and kind == "ffn_up" else 128
    tiles_n = 256 if ada and kind != "ffn_down" else 128
    if ada_ffn:
        # The aligned SM89 kernels have no tail or per-frame gate path.
        up = kind == "ffn_up"
        if (not ada or factors or tokens % 1024 or (not up and kind != "ffn_down")
                or w.shape != ((8192, 2048) if up else (2048, 8192)) or x.shape[-1] != w.shape[1]
                or up and (table is None or table.numel() != 65536)
                or not up and (gate is None or gate.numel() != batch * n
                               or residual is None or residual.shape != (*x.shape[:-1], n))):
            raise ValueError("invalid Ada FFN configuration")
        tiles_m, tiles_n = (256, 128) if up else (128, 256)
    tail = tokens % tiles_m != 0
    tiles = ((tokens if tail else m) + tiles_m - 1) // tiles_m * (n // tiles_n)
    grid = (tiles, batch if tail else 1, 1)
    spatial = m // (gate.numel() // n) if gate is not None else 1
    out = x.new_empty((*x.shape[:-1], n))
    buffers = (x, w, table, *(v for pair in factors for v in pair), *([None] * (2 * (2 - len(factors)))),
               residual, gate, out)
    if any(t.device != x.device or t.dtype != torch.bfloat16 or t.is_neg()
           or not t.is_contiguous() for t in buffers if t is not None):
        raise RuntimeError("projection needs contiguous BF16 operands on one device without negative views")
    arguments = _projection_args.pack(*(t.data_ptr() if t is not None else 0 for t in buffers),
                                      m, spatial, positive * tokens, tokens, 0, 0)
    arch = str(capability[0] * 10 + capability[1])
    variant = "linear" if kind in ("qkv", "output") else kind
    with torch.cuda.device(x.device):
        name = f"ada-{kind}" if ada_ffn else f"projection-{variant}-{len(factors)}-{int(tail)}"
        kernel = _load_kernel(x.device, arch, name)
        kernel(grid, _stream(x.device, *buffers), arguments)
    return out


_slot_args = Struct("@22Q3i2Q")


def slot_updates(base, factors):
    """Sum 3–10 ordered BF16 updates without materializing full-size deltas."""
    count = len(factors)
    n = base.shape[-1]
    m = base.numel() // max(1, n)
    ranks = [up.shape[-1] for _, up in factors]
    if (not base.is_cuda or n not in (2048, 8192) or not 0 < m <= 16384 or not 3 <= count <= 10
            or any(rank not in (32, 64, 128) or low.shape != (*base.shape[:-1], rank) or up.shape != (n, rank)
                   for (low, up), rank in zip(factors, ranks))):
        raise ValueError("Invalid Anima slot update geometry")
    buffers = [base, *(v for pair in factors for v in pair)]
    if any(t.device != base.device or t.dtype != torch.bfloat16 or t.is_neg()
           or not t.is_contiguous() or t.data_ptr() % 16 for t in buffers):
        raise ValueError("Expected aligned contiguous BF16 slot operands")
    with torch.cuda.device(base.device):
        name, layout = "slot-updates", count
        if max(ranks) > 32:
            name = "slot-mixed"
            layout = sum((rank // 32) << (3 * i) for i, rank in enumerate(ranks))
        kernel = _load_kernel(base.device, _arch(base.device), name)
        output = torch.empty_like(base)
        pointers = [t.data_ptr() for t in buffers[1:]]
        arguments = _slot_args.pack(base.data_ptr(), output.data_ptr(), *pointers,
                                    *([0] * (20 - len(pointers))), m, n, layout, 0, 0)
        kernel(((m + 63) // 64, n // 128, 1), _stream(base.device, *buffers), arguments)
    return output
