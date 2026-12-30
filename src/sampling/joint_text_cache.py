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


def _input_layout(tensor, *, ignore_singleton_strides=False):
    strides = tensor.stride()
    if ignore_singleton_strides:
        strides = tuple(0 if n == 1 else stride for n, stride in zip(tensor.shape, strides, strict=True))
    return tensor.shape, strides, tensor.device, tensor.dtype


def _same_input(tensor, saved, *, ignore_singleton_strides=False):
    if tensor is None or saved is None:
        return tensor is saved
    layout, bits = saved
    return (layout == _input_layout(tensor, ignore_singleton_strides=ignore_singleton_strides)
            and torch.equal(_tensor_bits(tensor), bits))


def _snapshot(tensor, *, ignore_singleton_strides=False):
    if tensor is not None:
        return _input_layout(tensor, ignore_singleton_strides=ignore_singleton_strides), _tensor_bits(tensor).clone()


@contextmanager
def reuse_text(model, family, cache, branch, audit, *, relax_moss_pe_layout=False, cache_moss_rope=False):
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
            ignore_singleton_strides = tuple(
                relax_moss_pe_layout and name == 'text_embedder' and index == 1
                for index in range(len(inputs))
            )
            key = (name, branch[0])
            previous = cache.get(key)
            if previous is not None:
                layout, saved, result = previous
                if layout == branch and all(
                    _same_input(t, s, ignore_singleton_strides=ignore)
                    for t, s, ignore in zip(inputs, saved, ignore_singleton_strides, strict=True)
                ):
                    audit['text_cache_hits'] += 1
                    return result
            saved = tuple(
                _snapshot(t, ignore_singleton_strides=ignore)
                for t, ignore in zip(inputs, ignore_singleton_strides, strict=True)
            )
            result = original(x, *args, **kwargs)
            cache[key] = (branch, saved, result)
            return result
        return cached

    def wrap_rope(original):
        @wraps(original)
        def cached(h, w, text_len, device, transformer_options=None, ref_shapes=(), f_offset=0):
            options = transformer_options if transformer_options is not None else {}
            if (_text_cache_scope.get() is not scope or options.get('rope_options')
                    or ref_shapes or f_offset or torch.is_autocast_enabled(device.type)):
                return original(h, w, text_len, device, options, ref_shapes, f_offset)
            key = ('moss_rope', branch[0])
            shape = (h, w, text_len, device, tuple(model.rope_axes_dim))
            previous = cache.get(key)
            if previous is not None and previous[0] == shape:
                audit['moss_rope_cache_hits'] = audit.get('moss_rope_cache_hits', 0) + 1
                return previous[1]
            output = original(h, w, text_len, device, options)
            cache[key] = (shape, output)
            return output
        return cached

    rope = None
    try:
        for module, name in zip(modules, names, strict=True):
            replacement = wrap(module.forward, name)
            installed.append((module, replacement))
            module.forward = replacement
        if cache_moss_rope and 'rope' not in vars(model):
            rope = wrap_rope(model.rope)
            model.rope = rope
        yield
    finally:
        if rope is not None and vars(model).get('rope') is rope:
            vars(model).pop('rope', None)
        for module, replacement in reversed(installed):
            if vars(module).get('forward') is replacement:
                vars(module).pop('forward', None)
        _text_cache_scope.reset(scope_token)
        _text_forward_lock.release()
