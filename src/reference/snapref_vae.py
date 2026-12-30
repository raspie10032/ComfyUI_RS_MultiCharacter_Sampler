# SPDX-License-Identifier: GPL-3.0-only
"""Reuse deterministic CPU reference encodes. Never cache processed model latents."""
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
import weakref

import torch

_lock = Lock()
_entries = OrderedDict()
_limit = 32 << 20


def _signature(vae):
    if type(vae).__module__ != 'comfy.sd' or type(vae).__name__ != 'VAE':
        return None
    if getattr(vae.device, 'type', None) != 'cpu' or not torch.is_inference_mode_enabled():
        return None
    net = vae.first_stage_model
    kind = type(net).__module__, type(net).__name__
    if kind[0] == 'comfy.ldm.models.autoencoder' and kind[1] in ('AutoencodingEngine', 'AutoencoderKL'):
        if getattr(getattr(net, 'regularization', None), 'sample', True):
            return None
    elif kind != ('comfy.ldm.wan.vae', 'WanVAE'):
        return None
    patcher = vae.patcher
    if (net.training or 'encode' in vars(vae) or 'encode' in vars(net)
            or not hasattr(patcher, 'patches_uuid') or patcher.patches
            or getattr(patcher, 'object_patches', True) or not hasattr(vae, 'vae_output_dtype')
            or not hasattr(vae, 'seamless_tiling') or net._forward_hooks or net._forward_pre_hooks):
        return None
    versions = []
    digest = sha256()
    for name, tensor in (*net.named_parameters(), *net.named_buffers()):
        if name.startswith("decoder."):
            continue
        versions.append((name, tensor.dtype, tensor.shape, tensor.stride()))
        if tensor.is_inference():
            if tensor.device.type != "cpu":
                return None
            digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
        else:
            versions.append((id(tensor), tensor._version))
    versions.append(digest.digest())
    return (weakref.ref(vae), weakref.ref(net), patcher.patches_uuid, tuple(versions),
            vae.vae_dtype, vae.vae_output_dtype(), vae.process_input, tuple(vae.seamless_tiling),
            torch.get_num_threads(), torch.backends.mkldnn.enabled, torch.get_float32_matmul_precision())


def encode_reference(vae, pixels):
    if pixels.device.type != 'cpu' or pixels.dtype != torch.float32 or torch.is_autocast_enabled('cpu'):
        return vae.encode(pixels)
    signature = _signature(vae)
    if signature is None:
        return vae.encode(pixels)
    key = signature, pixels.shape, pixels.dtype, sha256(pixels.contiguous().numpy()).digest()
    with _lock:
        if key in _entries:
            _entries.move_to_end(key)
            return _entries[key].clone()
    latent = vae.encode(pixels)
    if latent.device.type == 'cpu' and latent.nbytes <= _limit:
        with _lock:
            _entries[key] = latent.clone()
            while len(_entries) > 16 or sum(x.nbytes for x in _entries.values()) > _limit:
                _entries.popitem(last=False)
    return latent
