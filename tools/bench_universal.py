# SPDX-License-Identifier: GPL-3.0-only
"""Compare native ComfyUI KSampler with RS Universal Model Boost on one CUDA device.

Run under the ComfyUI Python environment with CUDA_VISIBLE_DEVICES set. The
first pair audits the node and copies every callback to CPU. Only subsequent
alternating pairs are timed. Synthetic embeddings bypass CLIP and VAE.
"""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
import time


# Comfy model config, synthetic text length, CFG.
FAMILIES = {
    "sd15": ("SD15", 77, 7.0),
    "sdxl": ("SDXL", 77, 5.0),
    "flux2": ("Flux2", 512, 1.0),
    "anima": ("Anima", 512, 4.0),
    "krea2": ("Krea2", 64, 1.0),
    "moss": ("MOSSImage", 64, 4.0),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, default=Path.home() / "AI/ComfyUI")
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=4, help="timed pairs after trace (0 for trace only)")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--cfg", type=float)
    parser.add_argument("--seed", type=int, default=2026121263)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--scheduler", default="simple")
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--dynamic", action="store_true", help="enable ComfyUI Dynamic VRAM")
    parser.add_argument("--versioned-weights", action="store_true",
                        help="diagnostic only: load outside inference mode to allow versioned weights")
    args = parser.parse_args()
    _, tokens, cfg = FAMILIES[args.family]
    if args.tokens is None:
        args.tokens = tokens
    if args.cfg is None:
        args.cfg = cfg
    if min(args.width, args.height, args.tokens, args.steps) < 1 or args.pairs < 0:
        parser.error("sizes, tokens and steps must be positive and pairs nonnegative")
    if not args.model.is_file():
        parser.error(f"missing model {args.model}")
    if args.out.resolve() == args.model.resolve():
        parser.error("the output path must differ from the model")
    return args


def load_package(folder):
    spec = importlib.util.spec_from_file_location("rs_bench", folder.resolve() / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


def inputs(args, model):
    import comfy.sample

    config = model.model.model_config
    if type(config).__name__ != FAMILIES[args.family][0]:
        raise ValueError(f"--family {args.family} does not match {type(config).__name__}")
    unet = config.unet_config
    if args.family in ("sd15", "sdxl"):
        features = unet["context_dim"]
    elif args.family == "flux2":
        features = unet["context_in_dim"]
    elif args.family == "anima":
        features = unet["crossattn_emb_channels"]  # after LLM adapter
    elif args.family == "krea2":
        features = unet["txtlayers"] * unet["txtdim"]
    else:
        features = model.get_model_object("diffusion_model").text_embedder.proj.in_features

    generator = torch.Generator(device="cpu").manual_seed(args.seed ^ 0x5253)

    def conditioning():
        text = torch.randn(1, args.tokens, features, generator=generator)
        extras = {}
        if args.family == "sdxl":
            extras.update(width=args.width, height=args.height,
                          pooled_output=torch.randn(1, 1280, generator=generator))
        return [[text, extras]]

    fmt = model.get_model_object("latent_format")
    scale = fmt.spacial_downscale_ratio
    if args.width % scale or args.height % scale:
        raise ValueError(f"width and height must be multiples of {scale}")
    latent = torch.zeros(1, fmt.latent_channels, args.height // scale, args.width // scale)
    return comfy.sample.fix_empty_latent_channels(model, latent), conditioning(), conditioning()


def capture(tensor):
    return tensor.detach().to(device="cpu", copy=True).contiguous()


def digest(tensor):
    return hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()


def compare(native, boosted):
    a, b = native.view(torch.uint8), boosted.view(torch.uint8)
    same_format = native.dtype == boosted.dtype and native.shape == boosted.shape
    row = dict(native_sha256=digest(native), boost_sha256=digest(boosted),
               dtype=str(native.dtype), shape=list(native.shape),
               bit_equal=same_format and torch.equal(a, b),
               finite=bool(torch.isfinite(native).all() and torch.isfinite(boosted).all()))
    if not same_format:
        row.update(boost_dtype=str(boosted.dtype), boost_shape=list(boosted.shape))
    elif not row["bit_equal"]:
        row["different_bytes"] = torch.count_nonzero(a != b).item()
    return row


def run(args):
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfyui_version

    comfy.utils.PROGRESS_BAR_ENABLED = False
    device = mm.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("select a CUDA device with CUDA_VISIBLE_DEVICES")
    package = load_package(args.package)
    node = package.NODE_CLASS_MAPPINGS["RSUniversalModelBoost"]()
    with torch.inference_mode(not args.versioned_weights), torch.no_grad():
        if args.family in ("sd15", "sdxl"):
            model = comfy.sd.load_checkpoint_guess_config(
                str(args.model), output_vae=False, output_clip=False, disable_dynamic=not args.dynamic)[0]
        else:
            model = comfy.sd.load_diffusion_model(str(args.model), disable_dynamic=not args.dynamic)
    if args.dynamic and not model.is_dynamic():
        raise RuntimeError("Dynamic VRAM unavailable")
    latent, positive, negative = inputs(args, model)
    report = dict(settings=vars(args), gpu=torch.cuda.get_device_name(device),
                  visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                  cuda=torch.version.cuda, comfy=comfyui_version.__version__,
                  dtype=str(model.model.get_dtype_inference()), dynamic=model.is_dynamic(),
                  latent_shape=list(latent.shape), synthetic_text_shape=list(positive[0][0].shape),
                  effective_tokens=max(args.tokens, 512) if args.family == "flux2" else args.tokens,
                  files={name: hashlib.sha256((args.package / name).read_bytes()).hexdigest()
                         for name in ("__init__.py", "src/boost/universal_boost.py", "src/boost/generic_boost.py")
                         if (args.package / name).is_file()},
                  audit={}, timed=[])

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    def sample(target, callback=None):
        # Restore both RNG state and noise before the timed region.
        noise = comfy.sample.prepare_noise(latent, args.seed)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = comfy.sample.sample(target, noise, args.steps, args.cfg, args.sampler, args.scheduler,
                                     positive, negative, latent, callback=callback, disable_pbar=True,
                                     seed=args.seed)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**20
        return capture(result), seconds, peak

    def trace(label, target):
        steps = []

        def callback(step, x0, x, total_steps):
            if step != len(steps) or total_steps != args.steps:
                raise RuntimeError(f"{label}: invalid callback {step}/{total_steps}")
            steps.append({"x": capture(x), "x0": capture(x0)})

        generic = getattr(getattr(package, "generic_boost", None), "audit_generic_boost", None)
        with package.universal_boost.audit_universal_boost() as counts, \
                (generic() if generic else nullcontext({})) as gates:
            final, _, _ = sample(target, callback)
        if len(steps) != args.steps:
            raise RuntimeError(f"{label}: incomplete trace ({len(steps)}/{args.steps})")
        report["audit"][label] = dict(universal=dict(counts), generic=dict(gates))
        from comfy.patcher_extension import WrappersMP
        for wrapper in target.get_all_wrappers(WrappersMP.DIFFUSION_MODEL):
            owner = getattr(getattr(wrapper, "func", None), "__self__", None)
            if owner is not None and hasattr(owner, "audit"):
                report["audit"][label][type(owner).__name__] = dict(owner.audit)
        print(label, report["audit"][label], digest(final), flush=True)
        return steps, final

    # Native residency can affect the device used to generate the sigma schedule.
    # Warm it up before comparing traces or measuring the separate variants.
    sample(model)
    # Capture a pristine reference before the node can touch the shared weights.
    before, reference = trace("native", model)
    boosted = node.patch(model)[0]
    report["same_patcher"] = boosted is model
    after, candidate = trace("boost", boosted)
    report["trace"] = [
        dict(step=i, x=compare(a["x"], b["x"]), x0=compare(a["x0"], b["x0"]))
        for i, (a, b) in enumerate(zip(before, after, strict=True))]
    report["final"] = compare(reference, candidate)
    checks = [(f"{row['step']}/{k}", row[k]) for row in report["trace"] for k in ("x", "x0")]
    checks.append(("final", report["final"]))
    report["bit_equal"] = all(row["bit_equal"] for _, row in checks)
    save()
    for key, row in checks:
        if not row["bit_equal"] or not row["finite"]:
            raise RuntimeError(f"invalid trace at {key}: {row}")
    del before, after, candidate

    models = {"native": model, "boost": boosted}
    for index in range(args.pairs):
        order = list(models) if index % 2 == 0 else list(reversed(models))
        pair = {"order": order}
        report["timed"].append(pair)
        for label in order:
            result, seconds, peak = sample(models[label])
            row = compare(reference, result)
            pair[label] = dict(seconds=seconds, peak_MiB=peak, sha256=row["boost_sha256"],
                               bit_equal=row["bit_equal"])
            report["bit_equal"] &= row["bit_equal"]
            print(index + 1, label, round(seconds, 5), round(peak), row["boost_sha256"][:12], flush=True)
            if not row["bit_equal"] or not row["finite"]:
                save()
                raise RuntimeError(f"invalid final latent in pair {index + 1} ({label}): {row}")
        save()
    if args.pairs:
        a, b = ([pair[key]["seconds"] for pair in report["timed"]] for key in models)
        report["summary"] = dict(native=median(a), boost=median(b), speedup=median(a) / median(b),
                                 paired_percent_less=median((1 - y / x) * 100 for x, y in zip(a, b)))
        print(report["summary"], flush=True)
        save()


if __name__ == "__main__":
    args = parse_args()
    sys.path.insert(0, str(args.comfy.resolve()))
    sys.argv = [sys.argv[0], "--use-pytorch-cross-attention", "--cpu-vae", "--disable-all-custom-nodes",
                "--enable-dynamic-vram" if args.dynamic else "--disable-dynamic-vram"]
    if args.dtype != "auto":
        sys.argv.append(f"--{args.dtype}-unet")
    import torch
    torch.set_num_threads(4)
    import comfy.options
    comfy.options.enable_args_parsing()
    if args.dynamic:
        import main  # initialize Dynamic VRAM
    with torch.inference_mode():
        run(args)
