# SPDX-License-Identifier: GPL-3.0-only
"""Only gather indices produced by JointRouting.attention_calls."""
import torch
from .gate_patterns import kernel_errors
from .universal_boost import count


def _fallback_errors():
    return kernel_errors() + (AssertionError, ValueError, TypeError, AttributeError)


def _triton(*args):
    from .joint_gather_cuda import launch
    return launch(*args)


def _ptx(*args):
    from .joint_gather_ptx import launch
    return launch(*args)


def select(runtime, q, k, v, axis):
    if (runtime is None or axis not in (1, 2) or not q.is_cuda or torch.cuda.current_device() != q.device.index
            or q.dtype not in (torch.bfloat16, torch.float16)
            or q.device != runtime.stream.device or torch.cuda.current_stream(q.device) != runtime.stream
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda")
            or not torch.is_inference_mode_enabled() or not q.shape[-1] or q.shape[-1] % 128
            or k.shape != v.shape or q.shape[-1] != k.shape[-1]
            or any(type(t) is not torch.Tensor or t.device != q.device or t.dtype != q.dtype
                   or t.ndim != axis + 2 or t.shape[0] != 1 or t.stride(-1) != 1 or t.is_neg()
                   or not t.numel() or t.numel() >= 2**30 or max(t.stride()) >= 2**30 for t in (q, k, v))):
        return None
    if runtime.gather is None:
        from .portable_cuda import prefer_ptx
        runtime.gather = _ptx if prefer_ptx() else _triton
    if not runtime.gather:
        return None
    # Equal strides can still select different PTX kernels for offset views.
    signature = (q.dtype, q.shape, k.shape, q.stride(), k.stride(), v.stride(),
                 (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 8 == 0)

    def pack(queries, keys, gain):
        if (not queries.numel() or not keys.numel()
                or queries.numel() > q.shape[axis] or keys.numel() > k.shape[axis] or
                any(type(t) is not torch.Tensor or t.device != q.device or t.dtype != torch.long
                    or t.ndim != 1 or not t.is_contiguous() or t.is_neg()
                    for t in (queries, keys)) or
                (gain is not None and (type(gain) is not torch.Tensor or gain.is_neg()
                                       or gain.shape != keys.shape or gain.device != q.device
                                       or gain.dtype != q.dtype or not gain.is_contiguous()))):
            return None
        layout = (signature, queries.numel(), keys.numel(), gain is not None)
        passed = runtime.gather_checks.get(layout)
        if passed is False or runtime.gather is False:
            return None
        reference = None
        while True:
            # Keep the native result if verification cannot allocate a second set.
            if passed is None and reference is None:
                reference = (q.index_select(axis, queries), k.index_select(axis, keys), v.index_select(axis, keys))
                if gain is not None:
                    reference[2].mul_(gain.reshape(-1, 1))
                if sum(t.nbytes for t in reference) > runtime.budget - runtime.reserved:
                    runtime.gather_checks[layout] = False
                    count("gather_budget_skips")
                    return reference
            try:
                candidate = runtime.gather(q, k, v, queries, keys, gain, axis)
                if reference is not None:
                    passed = all(a.shape == b.shape and a.dtype == b.dtype and
                                 torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                                 for a, b in zip(reference, candidate, strict=True))
                break
            except torch.cuda.OutOfMemoryError:
                if reference is None:
                    raise
                return reference
            except _fallback_errors():
                if runtime.gather is not _triton:
                    count("gather_unavailable")
                    runtime.gather = False
                    return reference
                # Triton can fail on import, compilation or a later launch.
                # Never carry byte checks from one backend over to the other.
                count("gather_triton_unavailable")
                runtime.gather = _ptx
                runtime.gather_checks.clear()
                passed = candidate = None
        if reference is not None:
            runtime.gather_checks[layout] = passed
            if not passed:
                count("gather_rejected")
                return reference
            count("gather_verified")
        count("joint_gathers")
        if runtime.gather is _ptx:
            count("joint_gathers_ptx")
        return candidate

    return pack
