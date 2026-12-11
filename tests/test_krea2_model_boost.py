import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boost_module = importlib.import_module(Path(__file__).resolve().parents[1].name + '.krea2_boost')


class NativeScopeTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module().eval()
        self.model.blocks = nn.ModuleList([])
        self.model.last = nn.Identity().eval()
        self.boost = boost_module.KreaBoost('cpu', {})
        self.boost.core = SimpleNamespace(SingleStreamDiT=nn.Module, LastLayer=nn.Identity)
        self.patcher = SimpleNamespace(current_hooks=None, forced_hooks=None, model_options={})
        self.base = SimpleNamespace(diffusion_model=self.model, current_patcher=self.patcher)
        self.x = torch.ones(1, dtype=torch.bfloat16)
        self.options = {'wrappers': {'diffusion_model': {boost_module.NATIVE_BOOST_KEY: [self.boost]}}}
        self.executor = Mock(class_obj=self.model)

    def call(self, **kwargs):
        with torch.inference_mode(), patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False):
            return self.boost.native_forward(lambda: self.base, self.executor, self.x, 0, 1,
                                             transformer_options=self.options, **kwargs)

    def test_forward_binding_is_scoped_and_cleaned_on_exception(self):
        def fail(*args, **kwargs):
            self.assertIn('forward', vars(self.model.last))
            self.assertIs(args[5], self.options)
            raise ValueError('sampler interrupted')

        self.executor.side_effect = fail
        with self.assertRaisesRegex(ValueError, 'sampler interrupted'):
            self.call()
        self.assertNotIn('forward', vars(self.model.last))
        self.assertIsNone(boost_module._ACTIVE.get())
        self.assertFalse(boost_module._FORWARD_LOCK.locked())

    def test_references_overrides_and_changed_models_keep_native_forward(self):
        self.executor.side_effect = lambda *args, **kwargs: 'forward' in vars(self.model.last)
        self.assertFalse(self.call(ref_latents=[self.x]))
        self.assertFalse(self.call(attention_mask=self.x))
        self.options['optimized_attention_override'] = lambda: None
        self.assertFalse(self.call())
        del self.options['optimized_attention_override']
        self.options['wrappers']['diffusion_model']['custom'] = [object()]
        self.assertFalse(self.call())
        del self.options['wrappers']['diffusion_model']['custom']
        self.patcher.current_hooks = object()
        self.assertFalse(self.call())
        self.patcher.current_hooks = None
        self.base.diffusion_model = nn.Linear(1, 1)
        self.assertFalse(self.call())

    def test_custom_or_hooked_linears_do_not_share_fp8_input(self):
        linear = nn.Linear(2, 2).eval()
        self.assertTrue(boost_module._native_linears(linear))
        with linear.register_forward_hook(lambda *args: None):
            self.assertFalse(boost_module._native_linears(linear))
        linear.forward = lambda x: x
        self.assertFalse(boost_module._native_linears(linear))


if __name__ == '__main__':
    unittest.main()
