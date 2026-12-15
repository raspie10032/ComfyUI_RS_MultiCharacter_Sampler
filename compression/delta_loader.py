# SPDX-License-Identifier: GPL-3.0-only
"""Native Comfy integer matrices in a lossless delta container."""
import json
from math import prod

from .pack import _plan, _check_integer_configs


def check_source(specs, meta, src, base):
    codec, _, groups = _plan(specs, meta, stream_scales=False)
    selected = {key for group in groups for key in group["members"]}
    matrices = {k for k, v in specs.items() if v["dtype"] == "I8" and k.endswith(".weight")}
    if codec != "int8-escape" or selected != matrices:
        raise ValueError("For GPU delta compression select a native integer model with supported Linear weights. "
                         "Use CPU packing for other models.")
    if any(prod(specs[key]["shape"]) > 1 << 28 for key in matrices):
        raise ValueError("RS delta streaming supports integer matrices up to 256 MiB")
    _check_integer_configs(src, base, specs, selected)


def device():
    import torch
    from comfy import model_management as mm
    target = mm.get_torch_device()
    if target.type != 'cuda' or torch.version.hip or torch.cuda.get_device_capability(target)[0] < 8:
        raise RuntimeError("RS delta requires an NVIDIA GPU (SM80+) and a driver supporting CUDA 13 PTX")
    return target


def _restore(path, stream=False):
    from comfy.model_management import throw_exception_if_processing_interrupted
    from .delta import restore
    return restore(path, device(), stream_int8=stream, interrupt=throw_exception_if_processing_interrupted)


def load_clip(path, clip_type):
    import torch
    import folder_paths
    import comfy.sd
    import comfy.utils
    sd, meta, _ = _restore(path)
    sd, meta = comfy.utils.convert_old_quants(sd, model_prefix='', metadata=meta)
    tokenizer = {k: v for k, v in (meta or {}).items() if k.endswith('_tokenizer_json')}
    return comfy.sd.load_text_encoder_state_dicts(
        [sd], embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType[clip_type.upper()], disable_dynamic=True, tokenizer_data=tokenizer,
        model_options=dict(load_device=device(), initial_device=torch.device('cpu')))


def load_vae(path):
    import comfy.sd
    sd, meta, _ = _restore(path)
    vae = comfy.sd.VAE(sd=sd, metadata=meta)
    vae.throw_exception_if_invalid()
    return vae


def _validate_state(sd, meta, packets):
    # Reuse the file-level validation rules on restored tags and scales.
    from io import BytesIO
    import torch
    from .delta import TYPES
    tags = BytesIO()
    names = {v: k for k, v in TYPES.items()}
    specs = {}
    for name, t in sd.items():
        spec = dict(dtype=names[t.dtype], shape=list(t.shape))
        if name.endswith('.comfy_quant'):
            if t.dtype != torch.uint8 or t.ndim != 1 or t.numel() > 65536:
                raise ValueError("Invalid integer tag")
            start = tags.tell()
            tags.write(t.numpy())
            spec['data_offsets'] = (start, tags.tell())
        specs[name] = spec
    for name, (_, _, shape) in packets.items():
        specs[name] = dict(dtype='I8', shape=shape)
    check_source(specs, meta, tags, 0)


def load_model(path, *, disable_dynamic=True):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import torch
    from .loader import _load, _attach, _reserve_memory, InferenceOnlyPatcher
    from .delta_cuda import decode

    target = device()
    sd, meta, packets = _restore(path, True)
    _validate_state(sd, meta, packets)

    # The original Krea 2 INT8 experiment uses a BF16 Linear with one scalar
    # per matrix. Other layouts use the native Comfy quantized operator.
    scalar = (any(k.endswith("blocks.0.attn.wq.weight") for k in packets)
              and "_quantization_metadata" not in meta and all(
                  json.loads(sd[k.removesuffix("weight") + "comfy_quant"].numpy().tobytes())
                  == {"format": "int8_tensorwise"} and sd[k + "_scale"].ndim == 0
                  and sd[k + "_scale"].dtype == torch.float32 for k in packets))
    dtype = torch.bfloat16 if scalar else torch.int8
    scales = {}
    for name, (_, _, shape) in packets.items():
        sd[name] = torch.zeros((), dtype=dtype).expand(shape)
        if scalar:
            sd.pop(name.removesuffix('weight') + 'comfy_quant')
            scale = sd.pop(name + '_scale')
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid INT8 scale for {name}")
            scales[name] = scale

    archive = SimpleNamespace(state=lambda: sd, metadata=meta, dtype=dtype, selected={
        key: dict(shape=shape) for key, (_, _, shape) in packets.items()},
        codec="planes-flat" if scalar else "int8-escape")
    model, prefix = _load(archive, target)
    diffusion = model.diffusion_model

    class Packet(torch.nn.Module):
        # Static ModelPatcher can count, offload and reload these bytes like
        # any other leaf weight. Never retain a shadow copy in a closure.
        comfy_cast_weights = True
        bias = None

        def __init__(self, key, data, frame):
            super().__init__()
            self.weight = torch.nn.Parameter(data, requires_grad=False)
            self.frame = frame
            if scalar:
                self.register_buffer("scale", scales.pop(key))

        def unpack(self, dev, error):
            data = self.weight.to(dev, non_blocking=True)
            codes = decode(data, self.frame, error).view(torch.int8)
            if scalar:
                return codes.float().mul_(self.scale.to(dev)).bfloat16()
            return codes

    class Matrices(torch.nn.ModuleList):
        pipeline = False

        @contextmanager
        def use(self, index, dev):
            if dev != target:
                raise RuntimeError("RS delta requires single-device CUDA inference")
            with torch.cuda.device(dev):
                if self.error is None:
                    self.error = torch.zeros(1, dtype=torch.int32, device=dev)
                yield self[index].unpack(dev, self.error)

        def finish(self):
            error, self.error = self.error, None
            if error is not None and error.item():
                raise ValueError("RS delta decoder reported an invalid matrix")

    class DeltaPatcher(InferenceOnlyPatcher):
        def cleanup(self):
            try:
                super().cleanup()
            finally:
                self.model.rs_packets.finish()

    bank = Matrices()
    bank.error = None
    bank.archive = archive
    archive.blocks = [dict(name=k.removeprefix(prefix).removesuffix('.weight'), members=[k]) for k in packets]
    for key, (data, frame, _) in packets.items():
        bank.append(Packet(key, data, frame))
    archive.state = None
    _attach(diffusion, bank, prefix)
    model.rs_packets = bank
    # Reserve decoder output, temporary dequantization and a possible staging copy.
    scratch = max(r['raw'] * (7 if scalar else 3) + r['size'] for _, r, _ in packets.values()) + (1 << 20)
    _reserve_memory(model, lambda: scratch)
    patcher = DeltaPatcher(model, load_device=target, offload_device=torch.device('cpu'))
    patcher.cached_patcher_init = (load_model, (path,))
    return patcher
