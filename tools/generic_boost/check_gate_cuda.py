# SPDX-License-Identifier: GPL-3.0-only
"""Compare the raw driver kernels with eager PyTorch, including all 16-bit gate codes.

Run with the ComfyUI Python interpreter and select the GPU via CUDA_VISIBLE_DEVICES.
"""
import argparse
import importlib
import json
from pathlib import Path
from statistics import median
import sys
from types import ModuleType

import torch
import torch.nn.functional as F


def load_modules():
    # Load just the backend so the checks can run without starting a ComfyUI server.
    package = ModuleType("rs_boost_check")
    package.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules[package.__name__] = package
    importlib.import_module(package.__name__ + "._layout").add_source_paths(package.__path__)
    return (importlib.import_module(f"{package.__name__}.gate_cuda"),
            importlib.import_module(f"{package.__name__}.generic_boost"))


def check(backend, value, gate, lookup, activation):
    out = torch.empty_like(value, memory_format=torch.contiguous_format)
    backend.launch(value, gate, lookup, out, value.size(-1), value.stride(-2),
                   gate.stride(-2), activation)
    expected = value * F.gelu(gate) if activation == "gelu" else F.silu(gate) * value
    if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
        mismatch = (out.view(torch.int16) != expected.view(torch.int16)).nonzero()
        row, col = mismatch[0].tolist()
        codes = [t.view(torch.int16)[row, col].item() & 0xffff for t in (value, gate, out, expected)]
        raise AssertionError(f"{value.dtype} {activation} shape={tuple(value.shape)} "
                             f"mismatches={len(mismatch)} first={row, col} "
                             f"value/gate/result/expected={[hex(code) for code in codes]}")


def check_codes(backend, device):
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        codes = torch.arange(65536, device=device, dtype=torch.int32)
        for dtype in (torch.float16, torch.bfloat16):
            all_bits = codes.to(torch.int16).view(dtype)
            for activation in ("gelu", "silu"):
                op = F.gelu if activation == "gelu" else F.silu
                lookup = op(all_bits)
                # Odd multiplier permutes all 16-bit encodings. The second pairing
                # explicitly exercises zero * infinity and both signs of zero.
                signed_zeros = ((codes & 1) << 15).to(torch.int16).view(dtype)
                for value_bits in ((codes * 131 + 17003).to(torch.int16).view(dtype), signed_zeros):
                    pair = torch.stack((value_bits.reshape(256, 256), all_bits.reshape(256, 256)), dim=1)
                    check(backend, pair[:, 0], pair[:, 1], lookup, activation)
                # Independent strides, odd width, unaligned data pointer, partial tile.
                value = torch.zeros((256, 263), device=device, dtype=dtype)[:, 2:259]
                gate = torch.zeros((256, 261), device=device, dtype=dtype)[:, 1:258]
                gate[:, :256].copy_(all_bits.reshape(256, 256))
                value[:, :256].copy_(all_bits.flip(0).reshape(256, 256))
                check(backend, value, gate, lookup, activation)
                # Rows beyond grid.y must be visited on the second grid-stride iteration.
                tall = torch.cat((all_bits, all_bits[-1:])).view(-1, 1)
                check(backend, tall, tall, lookup, activation)


def time_operations(operations, repeats):
    order = tuple(operations)
    samples = {name: [] for name in order}
    for repeat in range(6):
        for name in order if repeat % 2 == 0 else reversed(order):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                operations[name]()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / repeats)
    return {name: round(median(values), 3) for name, values in samples.items()}


def check_streams_and_time(generic, device, dtype, activation, rows, width, repeats):
    # Inputs are ready before the LUT. The generic path must independently wait
    # for the LUT ready event when it launches the kernel on the consumer stream.
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    with torch.cuda.stream(producer):
        if activation == "gelu":
            value, gate = torch.randn(rows, 2 * width, device=device, dtype=dtype).chunk(2, -1)
        else:
            gate = torch.randn(rows, width, device=device, dtype=dtype)
            value = torch.randn_like(gate)
        inputs_ready = producer.record_event()
        generic._table(device, dtype, activation)
    with torch.cuda.stream(consumer):
        consumer.wait_event(inputs_ready)
        eager = lambda: generic._native(value, gate, activation)
        product = generic._GateProduct()
        fused = lambda: product(value, gate, activation)
        with generic.audit_generic_boost() as audit:
            assert torch.equal(eager().view(torch.int16), fused().view(torch.int16))
            assert audit[activation] == 1, f"{dtype} {activation} selected the eager fallback"
        for _ in range(4):
            eager()
            fused()
        timings = time_operations({"eager": eager, "boost": fused}, repeats)
    return {"dtype": str(dtype), "activation": activation, "rows": rows, "width": width,
            "median_us": timings, "speedup": round(timings["eager"] / timings["boost"], 3)}


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path)
    args.add_argument("--repeats", type=int, default=12, choices=range(1, 1001), metavar="N")
    options = args.parse_args()
    backend, generic = load_modules()
    device = torch.device("cuda", torch.cuda.current_device())
    check_codes(backend, device)
    measurements = [
        check_streams_and_time(generic, device, dtype, activation, rows, width, options.repeats)
        for dtype in (torch.float16, torch.bfloat16)
        for activation, rows, width in (("gelu", 4096, 1280), ("silu", 2048, 8192))
    ]
    result = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "all_gate_codes_bit_exact": True, "cross_stream_bit_exact": True,
              "launches_per_timing": options.repeats, "timing_rounds": 6, "measurements": measurements}
    report = json.dumps(result, indent=2)
    print(report)
    if options.output:
        options.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
