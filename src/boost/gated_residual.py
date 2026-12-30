# SPDX-License-Identifier: GPL-3.0-only
"""Fuse in-place gated residual statements while preserving the enclosing forward."""

import ast
import inspect
import linecache
import logging
import operator
from functools import lru_cache, wraps
from types import CodeType, FunctionType, MethodType

import torch


log = logging.getLogger(__name__)
_HELPER = "_rs_apply_gated_residual"
_UNSET = object()


def _apply_mod_reference(tensor, m_mult, m_add=None, modulation_dims=None):
    if modulation_dims is None:
        if m_add is not None:
            return torch.addcmul(m_add, tensor, m_mult)
        else:
            return tensor * m_mult
    else:
        for d in modulation_dims:
            tensor[:, d[0]:d[1]] *= m_mult[:, d[2]:d[2] + 1]
            if m_add is not None:
                tensor[:, d[0]:d[1]] += m_add[:, d[2]:d[2] + 1]
        return tensor


def _code_matches(code, reference):
    return (code.co_code == reference.co_code and code.co_consts == reference.co_consts
            and code.co_names == reference.co_names and code.co_varnames == reference.co_varnames
            and code.co_freevars == reference.co_freevars and code.co_cellvars == reference.co_cellvars
            and code.co_argcount == reference.co_argcount and code.co_posonlyargcount == reference.co_posonlyargcount
            and code.co_kwonlyargcount == reference.co_kwonlyargcount
            and code.co_exceptiontable == reference.co_exceptiontable)


@lru_cache(maxsize=16)
def _is_multiply_code(code):
    return _code_matches(code, _apply_mod_reference.__code__)


def _is_multiply_helper(fn):
    return type(fn) is FunctionType and _is_multiply_code(fn.__code__)


def _extract_code(root, name):
    return next(c for c in root.co_consts if isinstance(c, CodeType) and c.co_name == name)


class _FuseResidual(ast.NodeTransformer):
    def __init__(self):
        self.changed = False

    def visit_AugAssign(self, node):
        if not (isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name)
                and isinstance(node.value, ast.Call)):
            return node
        call = node.value
        if not (isinstance(call.func, ast.Name) and call.func.id == 'apply_mod'
                and not call.keywords and len(call.args) == 4
                and isinstance(call.args[2], ast.Constant) and call.args[2].value is None):
            return node
        # Preserve the evaluation order of the augmented assignment.
        first = ast.Name(id=node.target.id, ctx=ast.Load())
        result = ast.Call(ast.Name(id=_HELPER, ctx=ast.Load()), [first, call.func, *call.args], [])
        self.changed = True
        return ast.copy_location(ast.Assign([node.target], result), node)


def _find_code(root, fn):
    for child in root.co_consts:
        if isinstance(child, CodeType):
            if child.co_qualname == fn.__qualname__ and child.co_firstlineno == fn.__code__.co_firstlineno:
                return child
            found = _find_code(child, fn)
            if found is not None:
                return found
    return None


@lru_cache(maxsize=128)
def _residual_code(fn, live_code):
    # Compile without running any module-level code, defaults, annotations or
    # decorators. Python optimizes imported names at file scope, so recompile
    # the original file and check the exact live forward before transforming it.
    if ('apply_mod' not in live_code.co_names or live_code.co_freevars or live_code.co_cellvars
            or _HELPER in live_code.co_names or _HELPER in live_code.co_varnames
            or any(isinstance(c, CodeType) for c in live_code.co_consts)):
        return None
    try:
        filename = inspect.getsourcefile(fn)
        if not filename:
            return None
        tree = ast.parse(''.join(linecache.getlines(filename)), filename)
        native = _find_code(compile(tree, filename, 'exec', dont_inherit=True), fn)
        if native is None or not _code_matches(live_code, native):
            return None
        body = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                    and n.name == fn.__name__ and n.lineno == live_code.co_firstlineno)
        if body.decorator_list or {'locals', 'vars', 'eval', 'exec'} & set(live_code.co_names):
            return None
        # The replacement factory is outside the class lexical scope; private
        # names there would be mangled differently from methods in the class.
        for n in ast.walk(body):
            name = getattr(n, 'id', None) or getattr(n, 'attr', None) or getattr(n, 'arg', None)
            if isinstance(name, str) and name.startswith('__') and not name.endswith('__'):
                return None
        rewrite = _FuseResidual()
        rewrite.visit(body)
        if not rewrite.changed:
            return None
        factory = ast.parse(f'def _factory({_HELPER}): pass')
        factory.body[0].body = [body]
        ast.fix_missing_locations(factory)
        compiled = compile(factory, filename, 'exec', dont_inherit=True)
        return _extract_code(_extract_code(compiled, '_factory'), body.name)
    except (OSError, TypeError, ValueError, SyntaxError, StopIteration):
        return None


def _cell(value):
    return (lambda: value).__closure__[0]


class GatedResidual:
    """Per-model audit and first-call validation; share across sampler invocations."""

    def __init__(self, audit=None):
        self.audit = audit
        self.verified = {}

    def __call__(self, x, apply_mod, branch, gate, extra, dims):
        if (dims is not None or extra is not None or not _is_multiply_helper(apply_mod)
                or type(x) is not torch.Tensor or type(branch) is not torch.Tensor
                or type(gate) is not torch.Tensor or not x.is_cuda or not x.is_inference()
                or x.dtype not in (torch.float16, torch.bfloat16)
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cuda')
                or torch.compiler.is_compiling()
                or branch.dtype != x.dtype or gate.dtype != x.dtype
                or x.device != branch.device or x.device != gate.device
                or x.layout != torch.strided or branch.layout != torch.strided or gate.layout != torch.strided
                or x.is_neg() or branch.is_neg() or gate.is_neg()
                or x.ndim != 3 or x.shape != branch.shape or gate.shape != (x.shape[0], 1, x.shape[2])
                or not x.is_contiguous() or not branch.is_contiguous() or gate.stride(-1) != 1
                or x.numel() < 262144 or x.numel() > 2**31 - 1 or x.size(1) > 65535 or x.size(0) > 65535
                or gate.stride(0) * (x.size(0) - 1) + x.size(-1) > 2**31 - 1
                or x.untyped_storage().data_ptr() in (branch.untyped_storage().data_ptr(), gate.untyped_storage().data_ptr())):
            return operator.iadd(x, apply_mod(branch, gate, extra, dims))
        key = (x.device, x.dtype, tuple(x.shape), gate.stride(0))
        checked = self.verified.get(key)
        with torch.cuda.device(x.device):
            if checked is False or torch.cuda.is_current_stream_capturing():
                return operator.iadd(x, apply_mod(branch, gate, extra, dims))
            if checked is None:
                # Validate without mutating x. Errors and mismatches can always use the native result.
                reference = None
                try:
                    from .gated_residual_cuda import launch
                    out = torch.empty_like(x)
                    launch(x, branch, gate, out)
                    reference = x.clone().add_(branch * gate)
                    self.verified[key] = torch.equal(out.view(torch.int16), reference.view(torch.int16))
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as error:
                    # Optional Triton versions have different driver/compiler exception types.
                    self.verified[key] = False
                    log.debug("RS Model Boost gated residual unavailable: %s", error)
                if not self.verified[key]:
                    # Release verification buffers before attempting the lower-memory stock operation.
                    reference = out = None
                    return operator.iadd(x, apply_mod(branch, gate, extra, dims))
                x.copy_(reference)
            else:
                from .gated_residual_cuda import launch
                launch(x, branch, gate, x)
        if self.verified[key] and self.audit is not None:
            self.audit("gated_residual")
        return x


def build_residual_forward(module, product, *, original=_UNSET):
    if original is _UNSET:
        original = module.forward
    fn = getattr(type(module), 'forward', None)
    if (type(fn) is not FunctionType or not isinstance(original, MethodType)
            or original.__self__ is not module or original.__func__ is not fn
            or 'apply_mod' not in fn.__code__.co_names or not _is_multiply_helper(fn.__globals__.get('apply_mod'))):
        return None
    code = _residual_code(fn, fn.__code__)
    if code is None or code.co_freevars != (_HELPER,):
        return None
    patched = FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, (_cell(product),))
    patched.__kwdefaults__ = fn.__kwdefaults__
    bound = MethodType(patched, module)

    @wraps(original)
    def forward(*args, **kwargs):
        if (module.training or module._compiled_call_impl or not torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling()):
            return original(*args, **kwargs)
        return bound(*args, **kwargs)
    return forward
