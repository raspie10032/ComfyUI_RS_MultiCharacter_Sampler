import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as functional
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "boost"))
from gate_patterns import build_gate_forward


class Projected(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(4, 8)

    def forward(self, states):
        a, b = self.expand(states).chunk(2, dim=-1)
        return a * functional.gelu(b)


class Split(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 8)
        self.second = nn.Linear(4, 8)
        self.last = nn.Linear(8, 4)

    def forward(self, states):
        return self.last(functional.silu(self.first(states)).mul_(self.second(states)))


class SplitMultiply(Split):
    def forward(self, states):
        return self.last(functional.silu(self.first(states)) * self.second(states))


class Packed(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.SiLU()

    def forward(self, states):
        a, b = states.chunk(2, dim=-1)
        return self.shared(a) * b


class PackedMul(Packed):
    def forward(self, x):
        gate, value = x.chunk(2, dim=-1)
        return self.shared(gate).mul_(value)


def native(value, gate, activation):
    return value * getattr(functional, activation)(gate)


class GatePatternTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 3, 4)
        self.fused = Mock(side_effect=native)

    def check_fusion(self, module, activation):
        module.eval()
        forward = build_gate_forward(module, self.fused)
        with torch.inference_mode():
            expected = module(self.x)
            actual = forward(self.x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(self.fused.call_args.args[2], activation)

    def test_renamed_projections_and_locals(self):
        for cls, activation in ((Projected, 'gelu'), (Split, 'silu'),
                                (SplitMultiply, 'silu'), (Packed, 'silu'), (PackedMul, 'silu')):
            with self.subTest(cls=cls):
                self.fused.reset_mock()
                self.check_fusion(cls(), activation)
                self.fused.assert_called_once()

    def test_other_forward_or_custom_activation(self):
        class Residual(Projected):
            def forward(self, states):
                return super().forward(states) + states

        class ChangedAxis(Projected):
            def forward(self, states):
                a, b = self.expand(states).chunk(2, dim=0)
                return a * functional.gelu(b)

        class WrongOperator(Projected):
            def forward(self, states):
                a, b = self.expand(states).chunk(2, dim=-1)
                return a + functional.gelu(b)

        packed = Packed()
        packed.shared = nn.GELU()
        instance_override = Packed()
        instance_override.forward = lambda x: x + 2
        for module in (Residual(), ChangedAxis(), WrongOperator(), packed, instance_override):
            self.assertIsNone(build_gate_forward(module, self.fused))

    def test_active_sibling_and_effective_original(self):
        module = Packed().eval()
        original = module.forward
        module.forward = lambda x: x + 2
        self.assertIsNone(build_gate_forward(module, self.fused))
        self.assertIsNone(build_gate_forward(module, self.fused, original=Packed().forward))
        self.assertIsNone(build_gate_forward(module, self.fused, original=None))
        with torch.inference_mode():
            forward = build_gate_forward(module, self.fused, original=original)
            torch.testing.assert_close(forward(self.x), original(self.x))
            self.fused.assert_called_once()
            module.train()
            torch.testing.assert_close(forward(self.x), original(self.x))
            self.fused.assert_called_once()

    def test_native_methods_restored_by_unpatch(self):
        for module, child in ((Split(), 'first'), (Packed(), 'shared')):
            with self.subTest(module=type(module)):
                module.forward = module.forward
                projection = getattr(module, child)
                projection.forward = projection.forward
                self.fused.reset_mock()
                self.check_fusion(module, 'silu')
                self.fused.assert_called_once()
                restored = projection.forward
                projection.forward = lambda x: restored(x) + 2
                forward = build_gate_forward(module, self.fused)
                with torch.inference_mode():
                    torch.testing.assert_close(forward(self.x), module(self.x))
                self.fused.assert_called_once()

    def test_compile_uses_original(self):
        module = Projected().eval()
        forward = build_gate_forward(module, self.fused)
        with patch.object(torch.compiler, 'is_compiling', return_value=True), torch.inference_mode():
            torch.testing.assert_close(forward(self.x), module(self.x))
        self.fused.assert_not_called()

    def test_grad_training_and_keyword_binding(self):
        module = Projected().eval()
        forward = build_gate_forward(module, self.fused)
        x = self.x.requires_grad_()
        forward(x).sum().backward()
        self.assertIsNotNone(x.grad)
        with torch.inference_mode():
            torch.testing.assert_close(forward(states=x), module(states=x))
            module.train()
            torch.testing.assert_close(forward(x), module(x))
        self.fused.assert_not_called()

    def test_child_and_global_hooks_added_after_install(self):
        module = Packed().eval()
        forward = build_gate_forward(module, self.fused)
        def add_offset(child, args, output):
            if child is module.shared:
                return output + 2
        for attach in (module.shared.register_forward_hook, nn.modules.module.register_module_forward_hook):
            with attach(add_offset), torch.inference_mode():
                torch.testing.assert_close(forward(self.x), module(self.x))
        self.fused.assert_not_called()

    def test_replaced_or_inplace_child_after_install(self):
        module = Packed().eval()
        forward = build_gate_forward(module, self.fused)
        with torch.inference_mode():
            module.shared.inplace = True
            x = self.x.clone()
            y = self.x.clone()
            torch.testing.assert_close(forward(x), module(y))
            torch.testing.assert_close(x, y)
            module.shared = nn.ReLU()
            torch.testing.assert_close(forward(x), module(x))
        self.fused.assert_not_called()

    def test_projection_hook_can_modify_saved_gate(self):
        module = Split().eval()
        forward = build_gate_forward(module, self.fused)
        observed = []
        def mutate_gate(child, args):
            observed[-1].add_(1)
        with module.first.register_forward_hook(lambda child, args, output: observed.append(output)):
            with module.second.register_forward_pre_hook(mutate_gate), torch.inference_mode():
                torch.testing.assert_close(forward(self.x), module(self.x))
        self.fused.assert_not_called()

    def test_inplace_multiply_retains_gate_dtype(self):
        class CastUp(nn.Linear):
            def forward(self, x):
                return super().forward(x).double()

        module = Split().eval()
        module.second = CastUp(4, 8)
        forward = build_gate_forward(module, self.fused)
        with torch.inference_mode():
            torch.testing.assert_close(forward(self.x), module(self.x))
        self.fused.assert_not_called()

    @unittest.skipUnless(os.environ.get('RS_MC_TEST_COMFYUI'), 'Requires native ComfyUI')
    def test_installed_models(self):
        sys.path.insert(0, os.environ['RS_MC_TEST_COMFYUI'])
        self.addCleanup(sys.path.remove, os.environ['RS_MC_TEST_COMFYUI'])
        from comfy.cli_args import args
        with patch.object(args, 'cpu', True):
            import comfy.ops
            from comfy.ldm.flux import layers
            from comfy.ldm.modules.attention import GEGLU
            from comfy.ldm.modules.diffusionmodules import mmdit

            modules = [(GEGLU(4, 4), 'gelu')]
            if hasattr(layers, 'SiLUActivation'):
                modules.append((layers.SiLUActivation(), 'silu'))
            if hasattr(mmdit, 'SwiGLUFeedForward'):
                modules.append((mmdit.SwiGLUFeedForward(4, 12, 4), 'silu'))
            if find_spec('comfy.ldm.krea2') is not None:
                from comfy.ldm.krea2.model import SwiGLU
                modules.append((SwiGLU(4, 2, operations=comfy.ops.manual_cast), 'silu'))
                if hasattr(comfy.ops, 'mixed_precision_ops'):
                    mixed = SwiGLU(4, 2, operations=comfy.ops.mixed_precision_ops(compute_dtype=torch.float32))
                    state = {key: torch.randn_like(value) * 0.1 for key, value in
                             SwiGLU(4, 2, operations=nn).state_dict().items()}
                    mixed.load_state_dict(state)
                    modules.append((mixed, 'silu'))

            for module, activation in modules:
                with self.subTest(cls=type(module)):
                    self.fused.reset_mock()
                    for parameter in module.parameters():
                        with torch.no_grad():
                            parameter.uniform_(-0.1, 0.1)
                    self.check_fusion(module, activation)
                    self.fused.assert_called_once()
