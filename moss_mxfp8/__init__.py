"""Opt-in approximate MOSS inference. Triton imports stay off the default path."""
import logging
from contextvars import ContextVar
from functools import wraps

import torch

KEY = "rs_moss_mxfp8"
MODES = ("off", "MXFP8 FFN", "MXFP8 Full")
_active = ContextVar(KEY, default=None)
_shapes = {"ffn_up_gate": (16384, 3072), "ffn_down": (3072, 8192),
           "qkv": (9216, 3072), "o": (3072, 3072)}


def patch(model, mode):
    from comfy.patcher_extension import WrappersMP
    device = model.load_device
    if mode not in MODES[1:]:
        raise ValueError("Unknown Blackwell boost mode")
    if (device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device) != (12, 0)
            or not hasattr(torch.nn.functional, "scaled_mm") or not hasattr(torch, "float8_e8m0fnu")):
        raise RuntimeError("Lossy MXFP8 needs Blackwell SM120 and PyTorch scaled_mm. Select off for standard Boost.")
    if type(model.get_model_object("diffusion_model")).__module__ != "comfy.ldm.moss_image.model":
        raise ValueError("Blackwell MXFP8 requires MOSS Image BF16")
    try:
        from . import fused_up8
    except ImportError as exc:
        raise RuntimeError("Blackwell MXFP8 requires Triton with dot_scaled support") from exc
    selected = model.clone()
    selected.remove_wrappers_with_key(WrappersMP.PREPARE_SAMPLING, KEY)
    selected.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, KEY, Reserve(mode))
    selected.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, KEY)
    selected.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, Scope(mode))
    return (selected,)


class Reserve:
    """Let Comfy account for packed weights when deciding how many layers to offload."""
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, executor, model, *args, **kwargs):
        import comfy.model_management as mm
        device = model.load_device
        layers = model.get_model_object("diffusion_model").layers
        size = len(layers) * sum(m * (k + k // 32 + 4) for m, k in _shapes.values()
                                 if self.mode == MODES[2] or m == 16384 or k == 8192)
        mm.free_memory(size + mm.minimum_inference_memory(), device)
        reserve = torch.empty(size, dtype=torch.uint8, device=device)
        try:
            return executor(model, *args, **kwargs)
        finally:
            del reserve


def _forward(block, original, token, weights, table, bad):
    from comfy.ldm.moss_image import model as core
    from . import fused_up8
    from .gb206_accel import _product
    from .gb206_kernels import encode

    @wraps(original)
    def forward(x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
        if transformer_options is None:
            transformer_options = {}
        if _active.get() is not token:
            return original(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)
        if x.ndim != 3 or x.shape[-1] != 3072 or x.dtype != torch.bfloat16 or x.device != bad.device:
            raise ValueError("MXFP8 requires MOSS BF16 activations on the sampling device")
        n = x.numel() // 3072

        def pack(t):
            return encode(t.reshape(n, -1).contiguous(), bad)

        def dot(p, name):
            w, g = weights[name]
            return (_product(p, w)[:n] * g).bfloat16().view(*x.shape[:2], -1)

        y = core.modulate(x, block.norm1, mod, 0, ref)
        qkv = dot(pack(y), "qkv") if "qkv" in weights else block.proj["qkv"](y)
        q, k, v = qkv.chunk(3, -1)
        out = core.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
                             block.comfy_attention, transformer_options, ref_kv, kv_out, mask)
        del qkv, q, k, v, y
        out = dot(pack(out), "o") if "o" in weights else block.proj["o"](out)
        x = core.residual(x, out, mod, 2, ref)
        y = core.modulate(x, block.norm2, mod, 3, ref).reshape(n, 3072)
        w, g = weights["ffn_up_gate"]
        p = fused_up8.run(pack(y), w, y, None, table, 1., g, bad=bad)[2]
        return core.residual(x, dot(p, "ffn_down"), mod, 5, ref)
    return forward


class Scope:
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, executor, guider, *args, **kwargs):
        from comfy.ldm.moss_image import model as core
        from comfy import ops
        from ..generic_boost import _patch_lock
        from ..moss_blackwell import _eligible
        from ..krea2_boost import _source_signature
        from ..moss_situ import _tables
        from .calibrated import calibrated_weight

        net = guider.inner_model.diffusion_model
        if (not torch.is_inference_mode_enabled()
                or _source_signature(core.Block.forward) != "2d3a786a50cd45baf229679e"
                or _source_signature(ops._situ_eager) != "3f8348a85e31e1182f8cecb3"):
            raise RuntimeError("Unsupported MOSS core for MXFP8. Select off for standard Boost.")
        device = guider.model_patcher.load_device
        keys = tuple(_shapes) if self.mode == MODES[2] else tuple(_shapes)[:2]
        installed = []
        token = object()
        with torch.cuda.device(device):
            saved = _active.set(token)
            try:
                bad = torch.zeros(1, device=device, dtype=torch.int32)
                gate, hidden, _ = _tables(bad.device)
                table = torch.cat([hidden, gate])
                with _patch_lock:
                    for block in net.layers:
                        if type(block) is not core.Block or not block.fused_qkv or "forward" in vars(block):
                            raise RuntimeError("MXFP8 needs stock fused-QKV MOSS blocks")
                        weights = {}
                        for key in keys:
                            layer = block.proj[key]
                            if (not _eligible(layer, ops) or layer.weight.shape != _shapes[key]
                                    or getattr(layer, "weight_lowvram_function", None)):
                                raise RuntimeError(f"Unsupported MXFP8 projection {key}. Disable dynamic patches or select off.")
                            weights[key] = calibrated_weight(layer.weight.to(device).contiguous(), bad)
                        fn = _forward(block, block.forward, token, weights, table, bad)
                        block.forward = fn
                        installed.append((block, fn))
                if bad.item():
                    raise FloatingPointError("Nonfinite MXFP8 weights")
                logging.warning("[RS Model Boost] Lossy %s enabled on %d MOSS blocks", self.mode, len(installed))
                result = executor(guider, *args, **kwargs)
                if bad.item():
                    raise FloatingPointError("Nonfinite MXFP8 activations")
                return result
            finally:
                for block, fn in reversed(installed):
                    if vars(block).get("forward") is fn:
                        del block.forward
                _active.reset(saved)
