# SPDX-License-Identifier: GPL-3.0-only
"""Recognise small feed-forward gates by the instructions their forward executes."""

import sys
from functools import lru_cache, wraps
from operator import mul
from types import FunctionType, MethodType

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as nn_module


_SILU_FORWARD = nn.SiLU.forward
_UNSET = object()


def kernel_errors():
    # Triton is optional and loads on first launch. Its compiler and resource
    # errors have their own base class, separate from Python's RuntimeError.
    errors = (ImportError, OSError, RuntimeError)
    triton_error = getattr(sys.modules.get("triton.errors"), "TritonError", None)
    return errors + (triton_error,) if triton_error is not None else errors


# Compile the reference operations with the same Python as the model. Rebinding
# the input versus assigning a fresh local produces different instructions.
def _projected_gelu(self, x):
    x, gate = self.proj(x).chunk(2, dim=-1)
    return x * F.gelu(gate)


def _projected_gelu_locals(self, x):
    value, gate = self.proj(x).chunk(2, dim=-1)
    return value * F.gelu(gate)


def _split_silu(self, x):
    return self.down(F.silu(self.gate(x)).mul_(self.up(x)))


def _split_silu_mul(self, x):
    return self.down(F.silu(self.gate(x)) * self.up(x))


def _split_silu_nn_mul(self, x):
    return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


def _packed_silu(self, x):
    gate, value = x.chunk(2, dim=-1)
    return self.activation(gate) * value


def _packed_silu_mul(self, x):
    gate, value = x.chunk(2, dim=-1)
    return self.activation(gate).mul_(value)


_TEMPLATES = (
    (_packed_silu_mul, 'packed_silu', ('activation',)),
    (_projected_gelu, 'gelu', ('proj',)),
    (_projected_gelu_locals, 'gelu', ('proj',)),
    (_split_silu, 'split_silu', ('down', 'gate', 'up')),
    (_split_silu_mul, 'split_silu_mul', ('down', 'gate', 'up')),
    (_split_silu_nn_mul, 'split_silu_mul', ('down', 'gate', 'up')),
    (_packed_silu, 'packed_silu', ('activation',)),
)


@lru_cache(maxsize=512)
def _match(code):
    if (code.co_argcount != 2 or code.co_kwonlyargcount or code.co_freevars
            or code.co_cellvars or getattr(code, 'co_exceptiontable', None)):
        return None
    for template, kind, attributes in _TEMPLATES:
        reference = template.__code__
        if (code.co_code != reference.co_code or len(code.co_consts) != len(reference.co_consts)
                or any(type(a) is not type(b) or a != b for a, b in zip(code.co_consts, reference.co_consts))
                or len(code.co_names) != len(reference.co_names)):
            continue
        names = dict(zip(reference.co_names, code.co_names))
        if any(key != name for key, name in names.items() if key not in attributes and key not in ('F', 'nn')):
            continue
        globals_used = tuple((names[key], template.__globals__[key]) for key in ('F', 'nn') if key in names)
        return kind, tuple(names[key] for key in attributes), globals_used
    return None


def _has_hooks(module):
    return (module._forward_hooks or module._forward_pre_hooks
            or module._backward_hooks or module._backward_pre_hooks
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)


@lru_cache(maxsize=4)
def _mixed_linear_reference(factory):
    # No layers or weights are allocated. The factory generates operation classes.
    try:
        return factory().Linear
    except (AttributeError, TypeError):
        return None


def _is_stock_linear(cls):
    # These operators materialise fresh activations. The mixed-precision factory
    # returns a distinct class for each configuration, sharing method code.
    ops = sys.modules.get('comfy.ops')
    if cls is torch.nn.Linear or any(cls is getattr(getattr(ops, key, None), 'Linear', None)
                                     for key in ('manual_cast', 'disable_weight_init')):
        return True
    factory = getattr(ops, 'mixed_precision_ops', None)
    if (not isinstance(factory, FunctionType) or cls.__module__ != ops.__name__
            or cls.__qualname__ != factory.__qualname__ + '.<locals>.MixedPrecisionOps.Linear'):
        return False
    ref = _mixed_linear_reference(factory)
    methods = ('__init__', 'forward', 'forward_comfy_cast_weights', '_forward')
    return (ref is not None and cls.__bases__ == ref.__bases__
            and all(isinstance(ref_method := vars(ref).get(k), FunctionType)
                    and getattr(vars(cls).get(k), '__code__', None) is ref_method.__code__
                    for k in methods))


def _is_native_binding(method, module, function):
    return isinstance(method, MethodType) and method.__self__ is module and method.__func__ is function


def _has_method_override(module, name):
    # Comfy restores a bound method with setattr when it removes object patches.
    if name not in vars(module):
        return False
    return not _is_native_binding(vars(module)[name], module, getattr(type(module), name, None))


def build_gate_forward(module, fused_gate, original=_UNSET):
    """Return a bound inference forward or None. fused_gate takes (value, gate, activation)."""
    function = getattr(type(module), 'forward', None)
    if original is _UNSET:
        original = module.forward
    # A sibling patcher may currently be active on this shared module. Inspect
    # the caller's effective original and retain it for all native fallbacks.
    if not isinstance(function, FunctionType) or not _is_native_binding(original, module, function):
        return None
    match = _match(function.__code__)
    if match is None:
        return None
    kind, names, globals_used = match
    if (any(function.__globals__.get(key) is not expected for key, expected in globals_used)
            or any(not isinstance(module._modules.get(name), nn.Module) for name in names)):
        return None
    if kind == 'gelu':
        projection, = names

        def apply(x):
            value, gate = getattr(module, projection)(x).chunk(2, dim=-1)
            return fused_gate(value, gate, 'gelu')

    elif kind == 'packed_silu':
        activation_name, = names
        if type(getattr(module, activation_name)) is not torch.nn.SiLU:
            return None

        def apply(x):
            activation = getattr(module, activation_name)
            # Hooks or replacements may be attached after installing the boost.
            if (type(activation) is not torch.nn.SiLU or activation.inplace or nn.SiLU.forward is not _SILU_FORWARD
                    or _has_method_override(activation, 'forward') or activation._compiled_call_impl
                    or _has_hooks(activation)):
                return original(x)
            gate, value = x.chunk(2, dim=-1)
            return fused_gate(value, gate, 'silu')

    else:
        down_name, gate_name, up_name = names
        gate_type = type(getattr(module, gate_name))
        if not _is_stock_linear(gate_type):
            return None

        def multiply_inplace(activated, value):
            return activated.mul_(value)

        native_mul = multiply_inplace if kind == 'split_silu' else mul

        def apply(x):
            down = getattr(module, down_name)
            project_gate = getattr(module, gate_name)
            # The native expression materialises SiLU before it projects up.
            # Only defer it when the gate is a fresh, unobserved linear output.
            project_up = getattr(module, up_name)
            if (type(project_gate) is not gate_type or not isinstance(project_up, nn.Module)
                    or _has_hooks(project_gate) or _has_hooks(project_up)
                    or project_gate._compiled_call_impl or _has_method_override(project_gate, 'forward')
                    or _has_method_override(project_gate, 'forward_comfy_cast_weights')
                    or _has_method_override(project_gate, '_forward')):
                return original(x)
            gate = project_gate(x)
            if type(gate) is not torch.Tensor or not gate.is_floating_point():
                return down(native_mul(F.silu(gate), getattr(module, up_name)(x)))
            value = getattr(module, up_name)(x)
            if (type(value) is not torch.Tensor or gate.dtype != value.dtype
                    or gate.shape != value.shape or gate.device != value.device):
                return down(native_mul(F.silu(gate), value))
            return down(fused_gate(value, gate, 'silu'))

    @wraps(original)
    def forward(*args, **kwargs):
        if (len(args) == 1 and not kwargs and type(args[0]) is torch.Tensor
                and not torch.is_grad_enabled() and not module.training
                and not module._compiled_call_impl and not torch.compiler.is_compiling()):
            return apply(args[0])
        return original(*args, **kwargs)

    return forward
