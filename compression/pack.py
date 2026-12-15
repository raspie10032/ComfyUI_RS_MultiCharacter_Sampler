# SPDX-License-Identifier: GPL-3.0-only
"""Convert an original diffusion model into a file-backed RS v1 archive on CPU.

From the directory containing this package, run
python -m ComfyUI_RS_MultiCharacter_Sampler.compression.pack model.safetensors model.comp.safetensors
"""

import argparse
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile

from safetensors import safe_open
import torch

from .archive import DTYPES, FORMAT, SUFFIX, DELTA_FORMAT, LEGACY_SUFFIX
from .codec import CODEC_DTYPES, GROUP, INTEGER_CODECS, decode_cpu, encode


# The v1 reader walks Linear submodules in registration order. Nested text
# encoders and Anima cross-attention K/V stay in the regular state dict.
_PREFIXES = ("", "model.diffusion_model.", "model.model.", "net.", "model.")
_MOSS = ("proj.qkv", "proj.q", "proj.k", "proj.v", "proj.o",
         "proj.ffn_up_gate", "proj.ffn_down")
_H3 = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
INTEGER_BITS = {"int8_tensorwise": 8, "asym_w4a8_int8": 4, "w6a8_int8": 6, "convrot_w4a4": 4}
_ANIMA = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
    "cross_attn.q_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2",
    "adaln_modulation_self_attn.2", "adaln_modulation_cross_attn.2", "adaln_modulation_mlp.2",
)
_KREA = (("attn", (".wq", ".wk", ".wv", ".gate", ".wo")),
         ("mlp.gate", ("",)), ("mlp.up", ("",)), ("mlp.down", ("",)))
_MAX_HEADER = 100_000_000  # safetensors format limit
_MAX_GROUP = 512 << 20  # largest supported reference checkpoint uses 252 MiB


def _plan(header, metadata, *, stream_scales=True):
    """Find ordered member names using only tensor descriptors."""
    signatures = (("layers", "proj.qkv", "moss"), ("layers", "proj.q", "moss"),
                  ("blocks", "self_attn.q_proj", "anima"), ("blocks", "attn.wq", "krea"),
                  ("blocks", "attn.qkv_proj", "h3"))
    matches = [(prefix, root, family) for prefix in _PREFIXES
               for root, key, family in signatures
               if f"{prefix}{root}.0.{key}.weight" in header]
    if len(matches) != 1:
        raise ValueError("Expected one Anima, MOSS Image, Krea 2 or MiniMax H3 Image diffusion model")
    prefix, root, family = matches[0]
    if family == "h3" and (prefix + "audio_patch_proj.weight" in header or
            any(prefix + k not in header for k in ("video_patch_proj.weight", "condition_proj.weight"))):
        raise ValueError("Expected MiniMax H3 Image without an audio stream")
    pattern = re.compile(re.escape(prefix + root) + r"\.(\d+)\.")
    layers = set()
    integers = set()
    for key, spec in header.items():
        if m := pattern.match(key):
            layers.add(int(m[1]))
            # Never silently select only the modulation layers of an
            # unsupported integer checkpoint. FITQ uses different I32 tiles.
            if key.endswith(".weight") and spec["dtype"].startswith(("I", "U")):
                base = key.removesuffix(".weight")
                config = header.get(base + ".comfy_quant", {})
                if (len(spec["shape"]) != 2 or spec["dtype"] != "I8" or config.get("dtype") != "U8"
                        or len(config["shape"]) != 1 or not 0 < config["shape"][0] <= 65536):
                    raise ValueError(f"Integer-packed weights require a native I8 matrix and .comfy_quant: {key}")
                integers.add(key)
    indices = sorted(layers)
    if indices != list(range(len(indices))):
        raise ValueError(f"Missing layers in {prefix}{root}")

    groups = []
    for i in indices:
        base = f"{root}.{i}"
        if family == "krea":
            for suffix, children in _KREA:
                name = f"{base}.{suffix}"
                groups.append((name, [f"{prefix}{name}{k}.weight" for k in children]))
        else:
            keys = {"anima": _ANIMA, "moss": _MOSS, "h3": _H3}[family]
            groups.append((base, [f"{prefix}{base}.{k}.weight" for k in keys]))

    if len(groups) > 4096:
        raise ValueError("Too many groups for a v1 archive")
    # A v1 archive has one codec. Keep other precision tensors as passthrough
    # and require the selected dtype to cover every execution group.
    candidates = []
    for codec, dtype in CODEC_DTYPES.items():
        if codec == "int8-scales4":
            continue  # Chosen after identifying every grouped scale below.
        if integers and dtype != "I8":
            continue
        blocks = []
        for name, keys in groups:
            members = [k for k in keys if k in header and header[k]["dtype"] == dtype
                       and len(header[k]["shape"]) == 2 and prod(header[k]["shape"]) > 0
                       and prod(header[k]["shape"]) % GROUP == 0]
            if not members:
                break
            nwords = sum(prod(header[k]["shape"]) for k in members)
            blocks.append(dict(name=name, members=members, nwords=nwords,
                               payload=f"__rs_packed__.{len(blocks)}"))
        else:
            candidates.append((sum(b["nwords"] for b in blocks), codec, blocks))
    if not candidates:
        raise ValueError("Every group needs a common BF16, F16, E4M3 or native I8 matrix dtype and 256-word alignment")
    _, codec, blocks = max(candidates)
    # Anima cross-attention K/V are deliberately kept in the original state.
    skipped = integers.difference(k for block in blocks for k in block["members"])
    if skipped:
        if family != "anima" or any(not k.endswith((".cross_attn.k_proj.weight", ".cross_attn.v_proj.weight"))
                                    for k in skipped):
            raise ValueError("Integer-packed weights outside the supported groups or missing 256-byte alignment")
    if family == "h3" and not integers:
        raise ValueError("MiniMax H3 Image currently requires native integer weights")
    if stream_scales and integers:
        # Keep one storage layout throughout the archive. Unusual or mixed
        # scale layouts remain ordinary ComfyUI parameters.
        tails = [[k.removesuffix(".weight") + ".weight_s_rel" for k in b["members"]] for b in blocks]
        if all(k in header and header[k]["dtype"] in ("F8_E4M3", "U8") and len(header[k]["shape"]) == 2
               and prod(header[k]["shape"]) > 0 and prod(header[k]["shape"]) % GROUP == 0
               for tail in tails for k in tail):
            codec = "int8-scales4"
            for block, scales in zip(blocks, tails):
                block["weight_bytes"] = block["nwords"]
                block["members"].extend(scales)
                block["nwords"] += sum(prod(header[k]["shape"]) for k in scales)
    if codec == "fp8-pairs":
        for block in blocks:
            for key in block["members"]:
                layer = key.removesuffix(".weight")
                if not (layer + ".comfy_quant" in header or "_quantization_metadata" in metadata
                        or (layer + ".scale_weight" in header and
                            ("scaled_fp8" in header or prefix + "scaled_fp8" in header))):
                    raise ValueError(f"Expected a Comfy scaled FP8 checkpoint, missing metadata for {layer}")
    return codec, "linear" if family == "krea" else "0", blocks


def _source_header(path, file):
    # Validate shapes, offsets and metadata with safetensors, but use readinto
    # for data so we never retain a mapping of all previously read weights.
    with safe_open(path, framework="pt", device="cpu") as tensors:
        size, = struct.unpack("<Q", file.read(8))
        if size > _MAX_HEADER:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(file.read(size))
        metadata = header.pop("__metadata__", None)
        if set(tensors.keys()) != set(header):
            raise ValueError("Inconsistent source tensor names")
    if {FORMAT, DELTA_FORMAT}.intersection(metadata or {}) or any(key.startswith("__rs_packed__.") for key in header):
        raise ValueError("Expected an unpacked source without reserved RS tensors")
    return header, metadata, 8 + size


def _serialize(header, manifest):
    def compact(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    return compact({**header, "__metadata__": {FORMAT: compact(manifest)}}).encode("utf-8")


def _reserve_header(header, manifest):
    # Reserve once, then backfill the actual offsets. Six parts is the maximum
    # v1 layout. Use upper bounds for all unknown integers and hash lengths.
    upper = (1 << 63) - 1
    for block in manifest["blocks"]:
        block.update(size=upper, sha256="0" * 64, layout=[(upper, upper, "torch.int32")] * 6)
        header[block["payload"]] = {"dtype": "U8", "shape": [upper]}
    for entry in header.values():
        entry["data_offsets"] = [upper, upper]
    size = len(_serialize(header, manifest))
    size += -(8 + size) % 16
    if size > _MAX_HEADER:
        raise ValueError("Packed header exceeds safetensors size limit")
    return size


def _write_group(src, dst, data_start, header, block, codec):
    size = block["nwords"] * DTYPES[CODEC_DTYPES[codec]].itemsize
    if size > _MAX_GROUP:
        raise ValueError(f"Group {block['name']} exceeds the {_MAX_GROUP >> 20} MiB raw size limit")
    raw = torch.empty(size, dtype=torch.uint8, device="cpu")
    view = memoryview(raw.numpy())
    for key in block["members"]:
        start, stop = header[key]["data_offsets"]
        src.seek(data_start + start)
        length = stop - start
        if src.readinto(view[:length]) != length:
            raise EOFError(f"Incomplete tensor {key}")
        view = view[length:]
    if view:
        raise ValueError(f"Unexpected source tensor size in {block['name']}")
    payload, layout = encode(codec, raw, weight_bytes=block.get("weight_bytes", 0))
    if not torch.equal(raw, decode_cpu(codec, payload, layout, block["nwords"])):
        raise ValueError(f"Lossless verification failed for {block['name']}")
    data = memoryview(payload.numpy())
    block.update(layout=layout, size=len(data), sha256=sha256(data).hexdigest())
    dst.write(data)
    dst.write(b"\0" * (-len(data) % 16))


def _copy_tensor(src, dst, data_start, offsets):
    start, end = offsets
    src.seek(data_start + start)
    remaining = end - start
    digest = sha256()
    while remaining:
        chunk = src.read(min(remaining, 8 << 20))
        if not chunk:
            raise EOFError("Incomplete passthrough tensor")
        digest.update(chunk)
        dst.write(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def _check_integer_configs(src, start, header, selected):
    # Inspect the small per-layer tags before allocating or writing a group.
    # A header-only probe cannot distinguish packed nibbles from full I8.
    for key in selected:
        if key.endswith(".weight_s_rel"):
            continue
        base = key.removesuffix(".weight")
        a, b = header[base + ".comfy_quant"]["data_offsets"]
        src.seek(start + a)
        try:
            config = json.loads(src.read(b - a))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid .comfy_quant for {key}") from exc
        fmt = config.get("format") if isinstance(config, dict) else None
        if not isinstance(fmt, str) or fmt not in INTEGER_BITS:
            raise ValueError(f"Unsupported native integer format for {key}: {fmt!r}")
        rows, width = header[key]["shape"]
        columns, extra = divmod(width * 8, INTEGER_BITS[fmt])
        if extra:
            raise ValueError(f"Invalid {fmt} packed width for {key}")
        params = config.get("params")
        params = params if isinstance(params, dict) else {}

        def option(name, default):
            return config.get(name, params.get(name, default))

        if fmt != "int8_tensorwise" or option("convrot", False):
            rotation = option("convrot_groupsize", 256)
            if type(rotation) is not int or rotation <= 0 or columns % rotation:
                raise ValueError(f"Invalid ConvRot group size for {key}")

        floats = ("F32", "F16", "BF16")
        if fmt in ("asym_w4a8_int8", "w6a8_int8"):
            group = option("group_size", 16)
            if (type(group) is not int or group < 4 or columns % group or columns % 16
                    or (16 % group and group % 16)):
                raise ValueError(f"Invalid {fmt} group size for {key}")
            relative = header.get(base + ".weight_s_rel", {})
            channel = header.get(base + ".weight_s_channel", {})
            table = header.get(base + ".weight_codebook")
            if (relative.get("shape") != [rows, columns // group]
                    or relative.get("dtype") not in ("F8_E4M3", "U8", "F32")
                    or channel.get("shape") != [rows] or channel.get("dtype") not in floats
                    or (table is not None and (table["shape"] != [16] or table["dtype"] not in floats))):
                raise ValueError(f"Missing or invalid {fmt} scales or codebook for {key}")
        else:
            if fmt == "convrot_w4a4" and (option("linear_dtype", "int4") not in ("int4", "int8")
                                         or columns % 64):
                raise ValueError(f"Invalid ConvRot W4A4 layout for {key}")
            scale = header.get(base + ".weight_scale", {})
            shapes = ([rows], [rows, 1]) if fmt == "convrot_w4a4" else ([], [1], [1, 1], [rows], [rows, 1])
            if (scale.get("shape") not in shapes or scale.get("dtype") not in floats
                    or base + ".weight_s_rel" in header):
                raise ValueError(f"Missing or invalid {fmt} scale for {key}")


def _write_archive(source, src, dst, progress):
    initial = os.fstat(src.fileno())
    original, metadata, start = _source_header(source, src)
    codec, grouping, blocks = _plan(original, metadata or {})
    selected = {key: {"shape": original[key]["shape"], "dtype": original[key]["dtype"]}
                for block in blocks for key in block["members"]}
    if codec in INTEGER_CODECS:
        _check_integer_configs(src, start, original, selected)
    rest = {key: "0" * 64 for key in sorted(original.keys() - selected.keys())}
    manifest = dict(codec=codec, grouping=grouping, source=source.name,
                    source_bytes=initial.st_size, original_metadata=metadata,
                    selected=selected, blocks=blocks, rs_rest_sha256=rest)
    header = {key: original[key].copy() for key in rest}
    header_size = _reserve_header(header, manifest)
    base = 8 + header_size
    dst.seek(base)
    for done, block in enumerate(blocks, 1):
        before = dst.tell()
        _write_group(src, dst, start, original, block, codec)
        entry = header[block["payload"]]
        entry["shape"] = [dst.tell() - before]
        entry["data_offsets"] = [before - base, dst.tell() - base]
        if progress is not None:
            progress(done, len(blocks))
    for key in rest:
        before = dst.tell()
        rest[key] = _copy_tensor(src, dst, start, original[key]["data_offsets"])
        header[key]["data_offsets"] = [before - base, dst.tell() - base]
    final = source.stat()
    if (not os.path.samestat(initial, final) or initial.st_size != final.st_size
            or initial.st_mtime_ns != final.st_mtime_ns):
        raise ValueError("Source changed during conversion")
    encoded = _serialize(header, manifest)
    if len(encoded) > header_size:
        raise ValueError("Packed header exceeds reserved space")
    dst.seek(0)
    dst.write(struct.pack("<Q", header_size))
    dst.write(encoded.ljust(header_size, b" "))
    dst.flush()
    os.fsync(dst.fileno())
    return header


def pack(source, destination, *, progress=None):
    """Verify and write a new RS checkpoint. Return the file size in bytes."""
    source, destination = Path(source), Path(destination)
    if not source.is_file() or source.suffix.lower() != ".safetensors":
        raise ValueError("Expected an existing .safetensors source file")
    if not destination.name.endswith((SUFFIX, LEGACY_SUFFIX)):
        raise ValueError(f"Expected a new {SUFFIX} file")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        with source.open("rb") as src, NamedTemporaryFile(
            dir=destination.parent, prefix=".rs-pack-", suffix=".part", delete=False
        ) as dst:
            partial = Path(dst.name)
            header = _write_archive(source, src, dst, progress)
        with safe_open(partial, framework="pt", device="cpu") as packed:
            if set(packed.keys()) != set(header):
                raise ValueError("Incomplete packed checkpoint")
        # A hard link publishes the completed same-directory file atomically,
        # including when a second converter races us for the same path.
        os.link(partial, destination)
        return partial.stat().st_size
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Losslessly pack an Anima, MOSS Image, Krea 2 or MiniMax H3 Image model on CPU")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help=f"new path ending in {SUFFIX}")
    args = parser.parse_args()
    size = pack(args.source, args.destination,
                progress=lambda done, total: print(f"Verified group {done}/{total}", flush=True))
    print(f"Wrote {args.destination} ({size:,} bytes)")


if __name__ == "__main__":
    main()
