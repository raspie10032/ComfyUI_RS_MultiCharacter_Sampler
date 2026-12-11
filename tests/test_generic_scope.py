"""Exercise the sampler wrapper on shared CPU modules without loading a checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boost = importlib.import_module(Path(__file__).resolve().parents[1].name + ".generic_boost")


class Gate(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.proj = nn.Linear(2, 4, bias=False)
        nn.init.constant_(self.proj.weight, weight)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.gelu(gate)


def diffusion(weight):
    root = nn.Module()
    root.block = nn.Module()
    root.block.gate = Gate(weight)
    return root.eval()


def execute(guider, x):
    return guider.inner_model.diffusion_model.block.gate(x)


class GenericScopeTests(unittest.TestCase):
    def setUp(self):
        self.scope = boost._GateScope(("block.gate",))
        self.scope.product = Mock(side_effect=lambda value, gate, activation: value * F.gelu(gate))
        self.root = diffusion(1)
        self.guider = SimpleNamespace(inner_model=SimpleNamespace(diffusion_model=self.root))
        self.x = torch.tensor([[1.5, 0.5]])

    @torch.inference_mode()
    def test_downstream_parent_and_gate_replacements(self):
        for replace_parent in (True, False):
            with self.subTest(replace_parent=replace_parent):
                previous = self.root.block.gate
                replacement = diffusion(2 if replace_parent else 3).block
                if replace_parent:
                    self.root.block = replacement
                else:
                    self.root.block.gate = replacement.gate
                expected = replacement.gate(self.x)
                self.assertFalse(torch.equal(expected, previous(self.x)))
                self.scope.product.reset_mock()
                torch.testing.assert_close(self.scope(execute, self.guider, self.x), expected)
                self.scope.product.assert_called_once()
                self.assertNotIn("forward", vars(previous))
                self.assertNotIn("forward", vars(replacement.gate))

        self.root.block = nn.Module()
        self.scope.product.reset_mock()
        self.assertEqual(self.scope(lambda guider, **kw: kw["seed"], self.guider, seed=42), 42)
        self.scope.product.assert_not_called()

    @torch.inference_mode()
    def test_repeated_call_and_fresh_delegate(self):
        for root in (self.root, self.root, diffusion(9)):
            self.guider.inner_model = SimpleNamespace(diffusion_model=root)
            expected = root.block.gate(self.x)
            self.scope.product.reset_mock()
            torch.testing.assert_close(self.scope(execute, self.guider, self.x), expected)
            self.scope.product.assert_called_once()
            self.assertNotIn("forward", vars(root.block.gate))

    @torch.inference_mode()
    def test_foreign_override_then_restored_bound_method(self):
        gate = self.root.block.gate
        original = gate.forward
        foreign = lambda x: x - 3
        gate.forward = foreign
        torch.testing.assert_close(self.scope(execute, self.guider, self.x), foreign(self.x))
        self.scope.product.assert_not_called()
        self.assertIs(gate.forward, foreign)

        gate.forward = original
        torch.testing.assert_close(self.scope(execute, self.guider, self.x), original(self.x))
        self.scope.product.assert_called_once()
        self.assertIs(gate.forward, original)

    @torch.inference_mode()
    def test_sampler_exception_restores_original_and_context(self):
        def interrupt(guider, x):
            execute(guider, x)
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.scope(interrupt, self.guider, self.x)
        self.assertNotIn("forward", vars(self.root.block.gate))
        execute(self.guider, self.x)
        self.scope.product.assert_called_once()
        self.scope(execute, self.guider, self.x)
        self.assertEqual(self.scope.product.call_count, 2)

    @torch.inference_mode()
    def test_scope_exit_preserves_override_added_during_sampling(self):
        foreign = lambda x: x + 11

        def replace(guider, x):
            execute(guider, x)
            self.root.block.gate.forward = foreign
            return execute(guider, x)

        torch.testing.assert_close(self.scope(replace, self.guider, self.x), foreign(self.x))
        self.scope.product.assert_called_once()
        self.assertIs(self.root.block.gate.forward, foreign)

    @torch.inference_mode()
    def test_concurrent_unboosted_sibling_uses_native_forward(self):
        native = execute(self.guider, self.x)
        self.scope.product.side_effect = lambda value, gate, activation: native + 17

        @torch.inference_mode()
        def unboosted():
            return execute(self.guider, self.x)

        def sample(guider, x):
            with ThreadPoolExecutor(max_workers=1) as pool:
                torch.testing.assert_close(pool.submit(unboosted).result(timeout=10), native)
            return execute(guider, x)

        torch.testing.assert_close(self.scope(sample, self.guider, self.x), native + 17)
        self.scope.product.assert_called_once()
        torch.testing.assert_close(unboosted(), native)
        self.assertNotIn("forward", vars(self.root.block.gate))

    @unittest.skipUnless(os.environ.get("RS_MC_TEST_COMFYUI"), "Requires native ComfyUI")
    @torch.inference_mode()
    def test_comfy_model_patcher_and_sampler_executor(self):
        sys.path.insert(0, os.environ["RS_MC_TEST_COMFYUI"])
        self.addCleanup(sys.path.remove, os.environ["RS_MC_TEST_COMFYUI"])
        from comfy.cli_args import args
        with patch.object(args, "cpu", True):
            from comfy.model_patcher import ModelPatcher
            from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers
            from comfy.sampler_helpers import prepare_model_patcher

        base = nn.Module()
        base.diffusion_model = self.root
        cpu = torch.device("cpu")
        source = ModelPatcher(base, cpu, cpu)
        # Report an eligible GPU during node construction only. Weights and execution stay on CPU.
        with (patch.object(source, "load_device", torch.device("cuda")),
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_capability", return_value=(12, 0))):
            boosted = boost.patch_generic_boost(source)
            self.assertIs(boost.patch_generic_boost(boosted), boosted)
        wrapper_type = WrappersMP.SAMPLER_SAMPLE
        self.assertFalse(source.get_all_wrappers(wrapper_type))
        self.assertFalse(boosted.object_patches)
        child = boosted.clone()
        original = self.root.block
        replacement = diffusion(5).block
        child.add_object_patch("diffusion_model.block", replacement)
        options = {"transformer_options": {}}
        prepare_model_patcher(child, {}, options)
        wrappers = get_all_wrappers(wrapper_type, options, is_model_options=True)
        self.assertEqual(len(wrappers), 1)
        wrappers[0].product = self.scope.product
        executor = WrapperExecutor.new_class_executor(execute, object(), wrappers)
        guider = SimpleNamespace(inner_model=child.patch_model(load_weights=False))
        try:
            actual = executor.execute(guider, self.x)
            torch.testing.assert_close(actual, replacement.gate(self.x))
            self.scope.product.assert_called_once()
        finally:
            child.unpatch_model(unpatch_weights=False)
        self.assertIs(self.root.block, original)
        self.assertNotIn("forward", vars(original.gate))
        self.assertNotIn("forward", vars(replacement.gate))
        boost.remove_generic_boost(child)
        self.assertFalse(child.get_all_wrappers(wrapper_type))
        self.assertEqual(len(boosted.get_all_wrappers(wrapper_type)), 1)
