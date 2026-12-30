#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Estimate 3D scene presets from one local ComfyUI input subfolder."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = '_rs_pose_folder_import'
DETECTOR = 'rt_detr_v4-x-hgnet_fp16.safetensors'
SCHEMA = 'rs.pose-scene-library.v1'
MAX_BYTES = 32_000_000
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}


def input_images(root, selection):
    directory = (root / selection).resolve()
    if Path(selection).is_absolute() or directory == root or not directory.is_relative_to(root):
        raise ValueError('Select a subfolder inside the ComfyUI input directory.')
    if not directory.is_dir():
        raise ValueError(f'Input folder does not exist: {directory}')
    images = [file for file in sorted(directory.iterdir())
              if file.suffix.lower() in EXTENSIONS and not file.is_symlink() and file.is_file()]
    if not images:
        raise ValueError('The folder contains no PNG, JPEG or WebP images.')
    return images


def load_image(path):
    import numpy as np
    from PIL import Image, ImageOps
    import torch

    try:
        with Image.open(path, formats=('PNG', 'JPEG', 'WEBP')) as image:
            if getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Animated images are not supported.')
            image = ImageOps.exif_transpose(image).convert('RGB')
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            if min(image.size) < 64:
                raise ValueError('Images need at least 64 pixels on each side after resizing.')
            return path, torch.from_numpy(np.array(image)).float().div_(255)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        print(f'Skipped {path.name}: {error}', file=sys.stderr, flush=True)
        return path, None


def append_scenes(target, entries):
    if not entries:
        return 0
    validate = importlib.import_module(PACKAGE + '.pose_library')._read_scene_preset
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_suffix('.import-lock')
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f'Catalogue import is locked: {lock}') from error
    temp = None
    try:
        if target.is_symlink():
            raise ValueError('Choose a catalogue file that is not a symlink.')
        if target.exists():
            with target.open('rb') as stream:
                content = stream.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise ValueError('Existing catalogue exceeds 32 MB.')
            catalogue = json.loads(content)
        else:
            catalogue = dict(schema=SCHEMA, scenes=[])
        if (not isinstance(catalogue, dict) or catalogue.get('schema') != SCHEMA
                or not isinstance(catalogue.get('scenes'), list)):
            raise ValueError('Existing catalogue has the wrong scene library schema.')
        existing = set()
        for entry in catalogue['scenes']:
            identity = entry.get('id') if isinstance(entry, dict) else None
            if not isinstance(identity, str) or not 1 <= len(identity) <= 160 or identity in existing:
                raise ValueError('Existing catalogue contains invalid or duplicate scene IDs.')
            validate(entry)
            existing.add(identity)
        additions = {entry['id']: entry for entry in entries if entry['id'] not in existing}
        if not additions:
            return 0
        catalogue['scenes'].extend(additions.values())
        content = json.dumps(catalogue, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
        if len(content) > MAX_BYTES:
            raise ValueError('Updated catalogue would exceed the scene loader limit of 32 MB.')
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(target)
        return len(additions)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
        lock.rmdir()


def import_images(args, paths):
    import folder_paths
    import comfy.sd
    from comfy_extras.nodes_rtdetr import RTDETR_detect
    import torch

    estimator = importlib.import_module(PACKAGE + '.pose_estimator')
    rasterize = importlib.import_module(PACKAGE + '.pose3d').rasterize
    detector_path = folder_paths.get_full_path('diffusion_models', args.detector)
    if not detector_path:
        raise ValueError(f'Install {args.detector} in ComfyUI/models/diffusion_models.')
    detector = comfy.sd.load_diffusion_model(detector_path)
    model, predict = estimator.load_estimator()
    entries, skipped = [], 0
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=min(args.batch_size, 8)) as pool:
        for offset in range(0, len(paths), args.batch_size):
            groups = defaultdict(list)
            chunk = paths[offset:offset + args.batch_size]
            for path, image in pool.map(load_image, chunk):
                if image is None:
                    skipped += 1
                else:
                    groups[tuple(image.shape)].append((path, image))
            for group in groups.values():
                images = torch.stack([image for _, image in group])
                boxes = RTDETR_detect.execute(detector, images, args.threshold, 'person', 4).result[0]
                selected = []
                for i, detections in enumerate(boxes):
                    count = len(detections)
                    if not 1 <= count <= 3 or (args.people and count != args.people):
                        print(f'Skipped {group[i][0].name}: detected {count} people '
                              f'(need {args.people or "1–3"}).',
                              file=sys.stderr, flush=True)
                        skipped += 1
                        continue
                    detections.sort(key=lambda box: (box['x'] + box['width']/2, box['y']))
                    selected.append(i)
                if not selected:
                    continue
                result = predict(model, images[selected], bboxes=[boxes[i] for i in selected],
                                 run_hand_refinement=False, fov=50., batch_size=args.batch_size).result[0]
                for i, predictions in zip(selected, result['frames'], strict=True):
                    path = group[i][0]
                    try:
                        if len(predictions) != len(boxes[i]):
                            raise ValueError('Pose prediction count differs from the detector.')
                        scene = estimator.import_group(predictions, result['image_size'])
                        _, masks = rasterize(scene, max_side=128)
                        if not masks.any(axis=(1, 2)).all():
                            raise ValueError('At least one detected body is fully hidden.')
                    except (ValueError, KeyError, TypeError) as error:
                        print(f'Skipped {path.name}: {error}', file=sys.stderr, flush=True)
                        skipped += 1
                        continue
                    # Use the selected rating and mannequin data for the identifier.
                    identity = json.dumps([args.rating, scene], sort_keys=True)
                    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
                    entries.append(dict(id=f'folder-pose-{digest}', name=f'Imported pose {digest[:8]}',
                                        rating=args.rating, scene=scene))
            print(f'{offset + len(chunk)}/{len(paths)} images processed', flush=True)
    return entries, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', help='One subfolder relative to ComfyUI/input.')
    parser.add_argument('--rating', required=True, choices=tuple('GSQE'), help='Rating assigned to the imported scenes.')
    parser.add_argument('--people', type=int, choices=(1, 2, 3), help='Only import images with this detected person count.')
    parser.add_argument('--comfyui', type=Path, default=Path.cwd(), help='ComfyUI directory (default: current directory).')
    parser.add_argument('--detector', default=DETECTOR, help='Installed native RT-DETR model filename.')
    parser.add_argument('--batch-size', type=int, choices=range(1, 17), default=4)
    parser.add_argument('--threshold', type=float, default=.45, help='Minimum person detection score, from 0 to 1.')
    parser.add_argument('--catalogue-dir', type=Path, help='Optional alternative local rs_pose3d directory.')
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error('--threshold must be between 0 and 1.')
    comfy = args.comfyui.resolve()
    if not (comfy / 'folder_paths.py').is_file():
        parser.error('Run from the ComfyUI directory or set --comfyui.')
    sys.path.insert(0, str(comfy))
    # Load the pose modules without registering nodes or relying on the folder name.
    package = ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package
    importlib.import_module(package.__name__ + "._layout").add_source_paths(package.__path__)
    import folder_paths
    from utils.extra_config import load_extra_path_config

    extra_models = comfy / 'extra_model_paths.yaml'
    if extra_models.is_file():
        load_extra_path_config(str(extra_models))
    try:
        paths = input_images(Path(folder_paths.get_input_directory()).resolve(), args.folder)
        entries, skipped = import_images(args, paths)
        directory = args.catalogue_dir or Path(folder_paths.models_dir) / 'rs_pose3d'
        target = directory / 'scene-presets.json'
        added = append_scenes(target, entries)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(f'{added} added, {len(entries)-added} duplicates, {skipped} skipped.\n{target}')
    return 0 if entries else 1


if __name__ == '__main__':
    sys.exit(main())
