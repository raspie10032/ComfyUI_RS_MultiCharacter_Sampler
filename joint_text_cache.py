# SPDX-License-Identifier: GPL-3.0-only
"""Reuse native Krea 2 and MOSS text processing within one sample."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

import torch


_text_cache_scope = ContextVar('rs_joint_text_cache_scope', default=None)
# The diffusion model can be shared by ComfyUI clones. Another caller stays
# on its original forward while the current caller has temporary wrappers.
_text_forward_lock = Lock()


def _tensor_bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def _same_input(tensor, saved):
    if tensor is None or saved is None:
        return tensor is saved
    layout, bits = saved
    return (layout == (tensor.shape, tensor.stride(), tensor.device, tensor.dtype)
            and torch.equal(_tensor_bits(tensor), bits))


def _snapshot(tensor):
    if tensor is not None:
        return (tensor.shape, tensor.stride(), tensor.device, tensor.dtype), _tensor_bits(tensor).clone()


@contextmanager
def reuse_text(model, family, cache, branch, audit):
    names = ('txtfusion', 'txtmlp') if family == 'Krea2' else ('text_embedder',)
    modules = [getattr(model, name, None) for name in names]
    torch_modules = torch.nn.modules.module
    if (torch_modules._global_forward_pre_hooks or torch_modules._global_forward_hooks
            or getattr(model, '_forward_pre_hooks', None) or getattr(model, '_forward_hooks', None)
            or any(module is None or module.training or 'forward' in vars(module) for module in modules)
            or any(child._forward_pre_hooks or child._forward_hooks
                   for module in modules for child in module.modules())
            or not _text_forward_lock.acquire(blocking=False)):
        yield
        return

    scope = object()
    scope_token = _text_cache_scope.set(scope)
    installed = []

    def wrap(original, name):
        @wraps(original)
        def cached(x, *args, **kwargs):
            if _text_cache_scope.get() is not scope or torch.is_autocast_enabled(x.device.type):
                return original(x, *args, **kwargs)
            inputs = (x,)
            if name == 'text_embedder':
                inputs += (args[0] if args else kwargs['pe'], args[2] if len(args) > 2 else kwargs.get('mask'))
            elif name == 'txtfusion':
                inputs += (args[0] if args else kwargs.get('mask'),)
            key = (name, branch[0])
            previous = cache.get(key)
            if previous is not None:
                layout, saved, result = previous
                if layout == branch and all(_same_input(t, s) for t, s in zip(inputs, saved, strict=True)):
                    audit['text_cache_hits'] += 1
                    return result
            saved = tuple(_snapshot(t) for t in inputs)
            result = original(x, *args, **kwargs)
            cache[key] = (branch, saved, result)
            return result
        return cached

    try:
        for module, name in zip(modules, names, strict=True):
            replacement = wrap(module.forward, name)
            installed.append((module, replacement))
            module.forward = replacement
        yield
    finally:
        for module, replacement in reversed(installed):
            if vars(module).get('forward') is replacement:
                vars(module).pop('forward', None)
        _text_cache_scope.reset(scope_token)
        _text_forward_lock.release()
