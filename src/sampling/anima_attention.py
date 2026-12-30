# SPDX-License-Identifier: GPL-3.0-only
"""Guarded ComfyUI attention selectors and opt-in Anima spatial attention."""

from dataclasses import replace
from functools import partial
import logging
from pathlib import Path
import sys
from types import FunctionType

import torch


log = logging.getLogger(__name__)


def sdpa_configuration():
    backends = torch.backends.cuda
    priority_order = getattr(torch._C, '_get_sdp_priority_order', None)
    fa3_enabled = getattr(torch._C, '_get_fa3_sdp_enabled', None)
    return (backends.flash_sdp_enabled(), backends.mem_efficient_sdp_enabled(),
            backends.math_sdp_enabled(), backends.cudnn_sdp_enabled(),
            None if fa3_enabled is None else fa3_enabled(),
            () if priority_order is None else tuple(priority_order()))


def _defined_by(fn, factory):
    return (isinstance(fn, FunctionType) and fn.__globals__ is factory.__globals__
            and any(fn.__code__ is code for code in factory.__code__.co_consts))


def native_attention_override(fn):
    """Recognize stock selectors. Unrecognized ComfyUI revisions keep the native block."""
    if not isinstance(fn, FunctionType):
        return False
    try:
        from comfy import model_patcher
        from comfy.ldm.modules import attention

        # ComfyUI also loads extras by file path, outside the comfy_extras namespace.
        if fn.__code__.co_name == 'override':
            sparse = sys.modules.get(fn.__module__)
            if (sparse is None or hasattr(fn, 'container_function')
                    or not _defined_by(fn, sparse.make_attention_override)):
                return False
            if fn.__module__ != 'comfy_extras.nodes_sparse_attention':
                expected = Path(model_patcher.__file__).parent.parent / 'comfy_extras' / 'nodes_sparse_attention.py'
                if Path(sparse.__file__).absolute() != expected.absolute():
                    return False
            cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
            if set(cells) != {'patch', 'previous'}:
                return False
            patch = cells['patch'].cell_contents
            if type(patch) is not sparse.SparseAttnPatch or patch.vsa or fn not in patch.installed:
                return False
            fn = cells['previous'].cell_contents
            if fn is None:
                return True

        if (not _defined_by(fn, model_patcher.ModelPatcher.set_model_optimized_attention)
                or fn.__code__.co_freevars != ('optimized_attention',)):
            return False
        impl = fn.__closure__[0].cell_contents
        if impl is not attention.attention_pytorch and impl is not attention.attention_comfy_kitchen_int8:
            return False
        container = getattr(impl, 'container_function', None)
        if container is None:
            return not hasattr(fn, 'container_function')
        return getattr(fn, 'container_function', None) is container
    except (AttributeError, ImportError, KeyError, TypeError, ValueError, IndexError, OSError):
        return False


def regional_backend(preferred, zero_bias):
    """Require an explicit RS config, never reinterpret an ordinary LoRA or global override."""
    config = getattr(preferred, 'config', None)
    if (type(config) is not dict or config.get('attention') != getattr(preferred, 'method', None)
            or not callable(getattr(preferred, 'function', None))):
        return None
    from comfy.ldm.modules import attention

    fn = preferred.function
    if (config.get('rs_regional') is True
            and config == {'attention': 'comfy_kitchen_int8', 'rs_regional': True}
            and fn is getattr(attention, 'attention_comfy_kitchen_int8', None)):
        return 'int8'
    if (zero_bias and config.get('rs_zero_bias_only') is True and type(config.get('tau')) in (float, int)
            and config == {'attention': 'comfy_kitchen_sol', 'tau': 1.0, 'rs_zero_bias_only': True}
            and type(fn) is partial and fn.func is getattr(attention, 'attention_comfy_kitchen_sol', None)
            and not fn.args and type(fn.keywords.get('tau')) in (float, int) and fn.keywords == {'tau': 1.0}):
        return 'sol'
    return None


def _zero_attention(q, k, v, bias):
    # Keep the dense bias at prequantization. Dropping it or broadcasting it early
    # can choose a different kernel or prepack it as a key-only mask.
    import comfy_kitchen as ck

    packed = ck.prequantize_int8_attention(q, k, v, attn_mask=bias)
    mask = packed.attn_mask
    if (packed.cta_k != 64 or mask is None or mask.dtype != bias.dtype
            or mask.shape != (*q.shape[:3], k.shape[2])
            or mask.stride() != (0, 0, bias.shape[1], 1) or mask.data_ptr() != bias.data_ptr()):
        return None
    view = mask[:, :, :1, :1].expand_as(mask)
    out = ck.int8_attention_from_prequantized(replace(packed, attn_mask=view))
    return out.transpose(1, 2).flatten(2)


class RegionalKitchen:
    """One sampling job. Validate the first optimized zero-mask call per layout."""

    def __init__(self):
        self.checked = {}

    def attend(self, preferred, q, k, v, bias, boost, zero_bias, record):
        def dense():
            return preferred.function(q, k, v, q.shape[1], mask=bias, skip_reshape=True)

        record['kitchen_int8_calls'] = record.get('kitchen_int8_calls', 0) + 1
        if (not boost or not zero_bias or torch.version.hip or torch.compiler.is_compiling()
                or torch.cuda.is_current_stream_capturing()):
            return dense()
        key = (q.device, q.shape, q.stride(), k.stride(), v.stride(), bias.stride())
        valid = self.checked.get(key)
        if valid is False:
            return dense()
        expected = dense() if valid is None else None
        try:
            out = _zero_attention(q, k, v, bias)
        except torch.OutOfMemoryError:
            raise
        except (AttributeError, ImportError, TypeError, ValueError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and 'cuda error' in str(error).lower():
                raise
            log.warning('RS Anima Boost: Kitchen mask layout unavailable (%s)', error)
            out = None
        if out is None or (expected is not None and (out.dtype != expected.dtype or out.shape != expected.shape
                or not torch.equal(out.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))):
            self.checked[key] = False
            log.warning('RS Anima Boost: keeping standard Kitchen INT8 mask for %s', q.shape)
            return expected if expected is not None else dense()
        self.checked[key] = True
        record['kitchen_zero_view_calls'] = record.get('kitchen_zero_view_calls', 0) + 1
        return out
