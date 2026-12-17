# SPDX-License-Identifier: GPL-3.0-only
"""One local console summary per Anima Boost sampler call."""

from collections import Counter

from .anima_cosmos import COSMOS, EXTERNAL


SAMPLE_LOG = 'rs_anima_boost_sample_log'


def cfg_skip(options, reason):
    report = options.get(SAMPLE_LOG)
    if report is not None:
        report.reasons.add(reason)
    return False


def attention_label(core, attention):
    # Keep the configured default distinct from any per-model override.
    backend = getattr(core, 'optimized_attention', None)
    if backend is not None and backend is getattr(attention, 'attention_pytorch', None):
        return 'pytorch'
    registry = getattr(attention, 'REGISTERED_ATTENTION_FUNCTIONS', {})
    names = ('sage', 'sage3', 'flash', 'xformers', 'comfy_kitchen_int8', 'split', 'sub_quad')
    return next((name for name in names if backend is not None and registry.get(name) is backend), 'other')


class SampleLog:
    def __init__(self, options):
        wrappers = options.get('wrappers', {}).get('diffusion_model', {})
        self.cosmos = COSMOS in wrappers or EXTERNAL in wrappers
        self.batches = set()
        self.reasons = set()
        self.blocks = 0
        self.adaln = 0
        self.kernels = Counter()
        self.audit = {}
        self.before = {}
        self.reserved = 0

    def observe(self, audit):
        # The RS sampler can supply a cumulative audit across several calls.
        self.audit = {} if audit is None else audit
        self.before = dict(self.audit)
        return self.audit

    def kernel(self, name, tokens):
        self.kernels[name] += 1

    def forward(self, options):
        flags = tuple(options.get('cond_or_uncond') or ())
        if flags in ((0, 1), (1, 0)):
            self.batches.add('paired')
        else:
            self.batches.add({(0,): 'pos', (1,): 'neg'}.get(flags, 'other'))
        if options.get('optimized_attention_override') is not None:
            self.reasons.add('attention override')
        if options.get('patches') or options.get('patches_replace'):
            self.reasons.add('transformer patches')

    def summary(self):
        def delta(key):
            return self.audit.get(key, 0) - self.before.get(key, 0)

        k = self.kernels
        up = k['ada_ffn_up'] + k['ffn_up'] + k['ffn_up_runtime']
        down = k['ada_ffn_down'] + k['ffn_down'] + k['ffn_down_runtime']
        counts = f'AdaLN={self.adaln} FFN(up/down)={up}/{down}'
        if k['qk_rope']:
            counts += f" QK-RoPE={k['qk_rope']}"
        if k['ada_flash'] or k['ada_flash_check']:
            counts += f" short-text={k['ada_flash']}"
            if k['ada_flash_check']:
                counts += f" (+{k['ada_flash_check']} check)"
        counts += f" KV={delta('text_kv_hits')} hits ({self.reserved / 2**20:.1f} MiB reserved)"
        if delta('text_kv_lora_hits'):
            counts += f" LoRA_KV={delta('text_kv_lora_hits')}"
        elif delta('text_kv_lora_skips'):
            counts += " (LoRA cache bypassed)"
        if not self.blocks:
            return 'no Boost blocks reached | ' + counts
        batch = 'split' if self.batches == {'pos', 'neg'} else '+'.join(sorted(self.batches)) or 'unknown'
        if not self.cosmos or self.batches in ({'pos'}, {'neg'}):
            reason = 'no Cosmos' if not self.cosmos else 'one condition only'
            if 'attention override' in self.reasons:
                reason += ', attention override'
            return f'CFG n/a ({reason}) | batch={batch} | {counts}'

        shared = delta('cosmos_cfg_shared')
        verified = delta('cosmos_cfg_verified')
        cfg = f'CFG {shared}/{self.blocks} shared, {verified} verified'
        reasons = sorted(self.reasons)
        for name, label in (('probe_oom', 'probe OOM'), ('rejected', 'verification failed'),
                            ('lora_unavailable', 'LoRA state unavailable'), ('lora_changed', 'LoRA changed')):
            n = delta('cosmos_cfg_' + name)
            if n:
                reasons.append(f'{label}={n}')
        if not shared and not reasons:
            reasons.append('verification only' if verified else 'CFG path not reached')
        if reasons:
            cfg += ' (' + ', '.join(reasons) + ')'
        if delta('cosmos_cfg_paired_verified'):
            cfg += (f" | two-row Boost={delta('cosmos_cfg_paired')} calls, "
                    f"{delta('cosmos_cfg_paired_verified')} verified")
        return f'{cfg} | batch={batch} | {counts}'
