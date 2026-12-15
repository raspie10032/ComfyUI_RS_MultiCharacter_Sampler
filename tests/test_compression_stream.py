# SPDX-License-Identifier: GPL-3.0-only
"""Exercise scheduling on CPU and real asynchronous consumption with RS_CUDA_TESTS=1."""

from contextlib import nullcontext
from hashlib import sha256
import importlib
from itertools import cycle
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from safetensors.torch import save_file
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    stream = importlib.import_module(f"{PKG}.stream")
    packer = importlib.import_module(f"{PKG}.pack")
    Archive = importlib.import_module(f"{PKG}.archive").Archive
    Native = importlib.import_module(f"{PKG}.native_archive").NativeIntegerArchive
    native_plan = importlib.import_module(f"{PKG}.native_plan")
    cache_encode = importlib.import_module(f"{PKG}.cache_encode")


class Fixture(unittest.TestCase):
    def make_integer_archive(self, grouped, *, native=False):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        tensors, raw = {}, []
        for i in range(5):
            layer = f"layers.{i}.proj.qkv."
            fmt = "asym_w4a8_int8" if grouped else "int8_tensorwise"
            tag = ('{"format":"' + fmt + '"}').encode()
            tensors[layer + "comfy_quant"] = torch.tensor(list(tag), dtype=torch.uint8)
            # Place the native fixture slightly beyond a 1 MiB host cache.
            factor = (47 if grouped else 53) if native else 1
            data = torch.arange(4096 * factor).to(torch.uint8).roll(i)
            if grouped:
                scale = torch.arange(512 * factor).to(torch.uint8).roll(i)
                if i != 1:
                    scale = scale.remainder(15) + 96 + i
                tensors[layer + "weight_s_channel"] = torch.ones(16)
                tensors[layer + "weight_s_rel"] = scale.view(torch.float8_e4m3fn).view(16, -1)
                raw.append(torch.cat((data, scale)))
            else:
                tensors[layer + "weight_scale"] = torch.tensor(1.0)
                if i != 1:
                    data = data.remainder(60)
                raw.append(data)
            tensors[layer + "weight"] = data.view(torch.int8).view(16, -1)
        save_file(tensors, root / "model.safetensors")
        if native:
            archive = Native(root / "model.safetensors")
            self.addCleanup(archive.close)
            return archive, raw
        path = root / ("model" + packer.SUFFIX)
        packer.pack(root / "model.safetensors", path)
        archive = Archive(path)
        self.addCleanup(archive.close)
        return archive, raw

    def make_archive(self, dtype=torch.bfloat16, width=16, groups=(2, 1, 3, 2, 1)):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        generator = torch.Generator().manual_seed(83)
        raw = [torch.randint(256, (16 * n, width * dtype.itemsize), dtype=torch.uint8,
                             generator=generator) for n in groups]
        save_file({f"layers.{i}.proj.qkv.weight": bits.view(dtype) for i, bits in enumerate(raw)},
                  root / "model.safetensors", metadata={"_quantization_metadata": "{}"})
        path = root / ("model" + packer.SUFFIX)
        packer.pack(root / "model.safetensors", path)
        archive = Archive(path)
        self.addCleanup(archive.close)
        return archive, [x.flatten() for x in raw]


class WindowHashTest(Fixture):
    def test_hash_and_next_read_overlap_and_drain_in_order(self):
        archive, _ = self.make_archive()
        size = archive.blocks[0]["size"]
        width = (size - 1) // 2
        ring = [torch.empty(width, dtype=torch.uint8) for _ in range(2)]
        archive.reader = archive.path.open("rb", buffering=0)
        read = archive.reader.readinto
        started, next_read, done = Event(), Event(), Event()
        digest = sha256()
        calls, output = [], bytearray()

        def update(data):
            if not started.is_set():
                started.set()
                self.assertTrue(next_read.wait(5), "next read did not overlap checksum")
                digest.update(data)
                done.set()
            else:
                digest.update(data)

        def readinto(data):
            if len(calls) == 1:
                self.assertTrue(started.wait(5))
                next_read.set()
            if len(calls) > 1:
                self.assertTrue(done.is_set(), "window recycled before checksum")
            calls.append(len(data))
            return read(data)

        def filled(offset, data):
            self.assertEqual(offset, len(output))
            output.extend(data.numpy().tobytes())

        wrapped = Mock(update=update, hexdigest=digest.hexdigest)
        with patch.object(archive.reader, "readinto", side_effect=readinto), \
                patch.object(sys.modules[Archive.__module__], "sha256", return_value=wrapped):
            archive.read_windows(0, cycle(ring), filled, overlap_hash=True)
        self.assertEqual(calls, [width, width, size - 2 * width])
        self.assertEqual(sha256(output).hexdigest(), archive.blocks[0]["sha256"])
        with patch.object(archive._hash_pool, "submit", side_effect=AssertionError):
            archive.read_windows(0, cycle(ring), overlap_hash=True)

    def test_worker_or_read_error_does_not_publish_partial_group(self):
        for failure in ("hash", "read", "submit"):
            with self.subTest(failure=failure):
                archive, _ = self.make_archive()
                archive.reader = archive.path.open("rb", buffering=0)
                read = archive.reader.readinto
                finished = Event()
                ring = [torch.empty(128, dtype=torch.uint8) for _ in range(2)]
                reads = 0

                def update(data):
                    finished.set()
                    if failure == "hash":
                        raise OSError("hash")

                def readinto(data):
                    nonlocal reads
                    reads += 1
                    if failure == "read" and reads == 2:
                        raise OSError("read")
                    return read(data)

                def filled(offset, part):
                    if failure == "submit":
                        raise OSError("submit")

                with patch.object(archive.reader, "readinto", side_effect=readinto), \
                        patch.object(sys.modules[Archive.__module__], "sha256", return_value=Mock(update=update)), \
                        self.assertRaisesRegex(OSError, failure):
                    archive.read_windows(0, cycle(ring), filled, overlap_hash=True)
                self.assertTrue(finished.is_set())
                self.assertIsNone(archive.reader)
                self.assertIsNone(archive._hash_pool)
                self.assertNotIn(0, archive.verified)
                # Retry with overlapping views, then check automatic pool cleanup.
                shared = torch.empty(160, dtype=torch.uint8)
                for index in range(len(archive.blocks)):
                    archive.read_windows(index, cycle([shared[:128], shared[32:]]), overlap_hash=True)
                self.assertIsNone(archive._hash_pool)
                self.assertEqual(len(archive.verified), len(archive.blocks))


class StreamTest(Fixture):
    def adaptive(self):
        archive, raw = self.make_integer_archive(False, native=True)
        s = stream.Stream(archive, 2, 1, pipeline=True, adaptive=True)
        self.addCleanup(s.close)
        return s, raw

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_one_integer_slot_keeps_residency_without_prefetch(self):
        for grouped in (False, True):
            archive, raw = self.make_integer_archive(grouped, native=True)
            s = stream.Stream(archive, 1, 1, resident_mb=1, pipeline=True)
            self.addCleanup(s.close)
            self.assertTrue(0 < len(s._resident_plan) < len(raw))
            self._check_weights(s, raw, [0])
            self.assertEqual(s.stats["reads"], 1)
            self._check_weights(s, raw, range(1, 5))
            self.assertEqual(len(s._buffers), 1)
            before = s.device_bytes()
            s.finish()
            self.assertEqual(s.device_bytes(), before)
            self._check_weights(s, raw, range(5))
            self.assertEqual(s.stats["reads"], 5)
            self.assertEqual(s.stats["resident_hits"], len(s._resident_plan))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_mixed_auto_cache_and_scan_oom(self):
        s, raw = self.adaptive()
        self.assertEqual(set(s._encode_plan), {0, 2})
        self.assertTrue(0 < s.stats["cache_scan_bytes"] <= sum(map(len, raw)))
        self._check_weights(s, raw, range(5))
        s.finish()
        self._check_weights(s, raw, range(5))
        self.assertEqual(s.stats["cache_encodes"], 2)
        self.assertEqual(s.stats["reads"], 5)
        self.assertEqual(s.stats["host_cache_bytes"], s.host_required_bytes)
        self.assertLessEqual(s.host_required_bytes, 1 << 20)
        with patch.object(native_plan, "predict_packed", side_effect=MemoryError):
            s, raw = self.adaptive()
        self.assertEqual(s.stats["cache_scan_oom"], 1)
        self.assertFalse(s._encode_plan)
        self._check_weights(s, raw, range(5))
        with patch.object(native_plan, "predict_packed", side_effect=RuntimeError("invalid")):
            with self.assertRaisesRegex(RuntimeError, "invalid"):
                self.adaptive()

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_oom_once_per_group_then_retry_next_sample(self):
        for error in (MemoryError(), RuntimeError("DefaultCPUAllocator: can't allocate memory")):
            s, raw = self.adaptive()
            with patch.object(cache_encode.integer, "encode", side_effect=error) as encode:
                self._check_weights(s, raw, list(range(5)) * 3)
                self.assertEqual(encode.call_count, 2)
            self.assertEqual(s.stats["failed_encode_read_bytes"], len(raw[0]) * 2)
            self.assertEqual(s.stats["cache_encodes"], 0)
            s.finish()
            self._check_weights(s, raw, range(5))
            self.assertEqual(s.stats["cache_encodes"], 2)
        s, raw = self.adaptive()
        with patch.object(cache_encode.integer, "encode", side_effect=RuntimeError("corrupt")):
            with self.assertRaisesRegex(RuntimeError, "corrupt"):
                self._check_weights(s, raw, range(5))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_oom_after_scratch_trim_preserves_cached_encoding(self):
        s, raw = self.adaptive()
        self._check_weights(s, raw, range(5))
        s.finish()
        s.trim_device(1)
        allocate = stream.torch.empty.side_effect

        def fail_scratch(n, **options):
            if n == s._packed:
                raise torch.OutOfMemoryError()
            return allocate(n, **options)

        with patch.object(stream.torch, "empty", side_effect=fail_scratch):
            self._check_weights(s, raw, list(range(5)) * 2)
        self.assertEqual(s.stats["cache_scratch_oom"], 1)
        reads = s.stats["reads"]
        self.assertGreater(reads, 5)
        s.finish()
        self._check_weights(s, raw, range(5))
        self.assertEqual(s.stats["reads"], reads)
        self.assertEqual(s.stats["cache_encodes"], 2)

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_second_slot_preempts_adaptive_scratch(self):
        s, raw = self.adaptive()
        allocate = stream.torch.empty.side_effect
        failures = []

        def tight_memory(n, **kwargs):
            if (kwargs["device"] == self.producer.device and n == s._slot_sizes[1]
                    and s._payload is not None):
                failures.append(n)
                raise torch.OutOfMemoryError()
            return allocate(n, **kwargs)

        with patch.object(stream.torch, "empty", side_effect=tight_memory):
            self._check_weights(s, raw, list(range(5)) * 2)
            self.assertEqual(failures, [s._slot_sizes[1]])
            self.assertEqual(s.stats["cache_scratch_oom"], 1)
            self.assertIsNone(s._payload)
            self.assertEqual(s.stats["cache_encodes"], 1)
        s.finish()
        self._check_weights(s, raw, range(5))
        self.assertEqual(s.stats["cache_encodes"], 2)
        self.assertEqual(s.remaining_device_bytes(), 0)
        self.assertEqual(s.stats["host_cache_bytes"], s.host_required_bytes)

    def test_integer_groups_and_planning(self):
        for grouped in (False, True):
            archive, raw = self.make_integer_archive(grouped)
            self.assertEqual(archive.codec, "int8-scales4" if grouped else "int8-escape")
            state = archive.state()
            for key, spec in archive.selected.items():
                self.assertEqual(state[key].stride(), (0, 0))
                self.assertEqual(state[key].dtype, torch.int8 if spec["dtype"] == "I8" else torch.float8_e4m3fn)
            s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
            self.assertEqual(s._direct, {1})
            self.assertFalse(s._dma_enabled)
            self.assertEqual(s.scratch_bytes, s._packed + sum(s._slot_sizes))
            if grouped:
                self.assertEqual(s._split, {0, 2, 3, 4})
                self.assertLess(s._packed, 512)
            else:
                self._check_weights(s, raw, range(5))
                self.assertEqual(s.remaining_device_bytes(), 0)
                self.assertEqual(s.device_bytes(), s.scratch_bytes)
                s.finish()
                self._check_weights(s, raw, list(range(5)) * 2)
                self.assertEqual(s.stats["reads"], 5)
                self.assertGreater(s.stats["direct_uploads"], 0)
                self.assertGreater(s.stats["slot_hits"], 0)
                self.assertEqual(s.stats["async_copies"], 0)
            s.close()
            # Uncompressed groups count towards the GPU budget only once.
            s = stream.Stream(archive, packed_gpu_mb=1, pipeline=True)
            self.assertEqual(s._resident_plan, {1})
            self.assertEqual(s.resident_limit + s.gpu_limit, sum(b["size"] for b in archive.blocks))
            self.assertEqual(s._packed, 0)
            self._check_weights(s, raw, list(range(5)) * 2)
            self.assertEqual(s.stats["h2d_bytes"], s.resident_limit + s.gpu_limit)
            s.close()

    def test_integer_trim_reclaims_scratch_then_only_missing_groups(self):
        archive, raw = self.make_integer_archive(False)
        for resident, packed in ((1, 0), (0, 1)):
            s = stream.Stream(archive, 2, 0, resident, packed, pipeline=True)
            self.addCleanup(s.close)
            self._check_weights(s, raw, range(5))
            with s.use(0, "cuda"), self.assertRaisesRegex(RuntimeError, "borrowed"):
                s.trim_device(1)
            s.finish()
            full = s.device_bytes()
            self.assertEqual(s.trim_device(0), 0)
            dropped = s.scratch_bytes if resident else s._slot_sizes[1]
            self.assertEqual(s.trim_device(1), dropped)
            self._check_weights(s, raw, range(5))
            self.assertEqual(s.stats["reads"], 5)
            before = s.device_bytes()
            freed = s.trim_device((0 if resident else s.scratch_bytes) + 1)
            self.assertEqual(s.device_bytes(), before - freed)
            self.assertEqual(freed, s._sizes[4] if resident else s.scratch_bytes + archive.blocks[4]["size"])
            self.assertEqual(s.remaining_device_bytes(), full - s.device_bytes())
            self._check_weights(s, raw, range(5))
            self.assertEqual(s.stats["reads"], 6)
            self.assertEqual(s.stats["trim_freed_bytes"], dropped + freed)
            self.assertEqual(s.trim_device(full), full)
            self.assertEqual(s.device_bytes(), 0)
            self._check_weights(s, raw, range(5))
            self.assertEqual(s.stats["reads"], 11)

    def test_split_copy_at_arbitrary_boundaries(self):
        src = torch.arange(257).to(torch.uint8)
        for split in (1, 64, 113, 256):
            left, right = torch.empty_like(src[:split]), torch.empty_like(src[split:])
            for start in range(0, len(src), 64):
                stream._copy_part(left, right, start, src[start:start + 64])
            self.assertTrue(torch.equal(torch.cat((left, right)), src))

    def test_copy_range_across_cache_parts(self):
        src = torch.arange(257).to(torch.uint8)
        parts = src.split([5, 128, 100, 24])
        for start, end in ((0, 257), (5, 133), (4, 134), (133, 135), (230, 257), (256, 257)):
            dest = torch.empty(end - start, dtype=torch.uint8)
            stream._copy_range(dest, parts, start)
            self.assertTrue(torch.equal(dest, src[start:end]))
        with self.assertRaisesRegex(ValueError, "Short pinned"):
            stream._copy_range(torch.empty_like(src), parts, 1)

    def setUp(self):
        # Keep the archive, weights and decoder real. Replace only the device
        # operations so CPU builders can verify scheduling, hits and cleanup.
        self.consumer = Mock(device=torch.device("cuda:0"))
        self.producer = Mock(device=self.consumer.device)
        runtime = Mock(wraps=torch, uint8=torch.uint8, version=torch.version)
        runtime.OutOfMemoryError = torch.OutOfMemoryError
        runtime.cuda.current_stream.return_value = self.consumer
        runtime.cuda.Stream.return_value = self.producer
        runtime.cuda.Event.side_effect = Mock
        runtime.cuda.stream.return_value = nullcontext()
        runtime.empty.side_effect = lambda n, **kw: torch.empty(n, dtype=kw["dtype"], device="cpu")

        def decode(codec, payload, layout, nwords, target):
            bits = packer.decode_cpu(codec, payload, layout, nwords)
            target[:bits.numel()].copy_(bits)

        for p in (patch.object(stream, "torch", runtime), patch.object(stream, "decode_cuda", decode),
                  patch.object(torch.Tensor, "record_stream", lambda *_: None)):
            p.start()
            self.addCleanup(p.stop)

    def test_input_and_lazy_close(self):
        archive, _ = self.make_archive()
        for args in ((3, 0, 0), (True, 0, 0), (1, -1, 0), (1, 0, 0.5)):
            with self.assertRaises(ValueError):
                stream.Stream(archive, *args)
        for slots, pipeline in ((1, True), (2, 1), (2, "on"), (2, None)):
            with self.assertRaises(ValueError):
                stream.Stream(archive, slots, pipeline=pipeline)
        s = stream.Stream(archive)
        for i, device, error in ((-1, "cuda", IndexError), (5, "cuda", IndexError), (0, "cpu", ValueError)):
            with self.assertRaises(error), s.use(i, device):
                self.fail("Invalid input accepted")
        s.close()
        stream.torch.cuda.Stream.assert_not_called()
        stream.torch.empty.assert_not_called()

    def _check_weights(self, s, raw, indices):
        for i in indices:
            with s.use(i, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[i]), f"group {i}")

    def _warm_pipeline(self):
        archive, raw = self.make_archive()
        dma = Mock(device=self.producer.device)
        stream.torch.cuda.Stream.side_effect = cycle((self.producer, dma))
        s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
        self.addCleanup(s.close)
        self._check_weights(s, raw, range(len(raw)))
        self.assertIsNone(s._dma)
        self.assertEqual(s.remaining_device_bytes(), s._packed)
        self._check_weights(s, raw, range(len(raw)))
        self.assertIs(s._dma, dma)
        self.assertEqual(s.remaining_device_bytes(), 0)
        return s, raw, dma

    @patch.object(stream, "_available_ram", return_value=8 << 30)
    def test_pipeline_recycles_dma_across_finish(self, ram):
        s, raw, dma = self._warm_pipeline()
        ring = tuple(s._ring)
        self.assertEqual(len({item.data.data_ptr() for item in ring}), 2)
        self.assertIs(ring[0].data, s._payload)
        s.finish()
        self.assertIsNone(s.archive.reader)
        self._check_weights(s, raw, range(len(raw)))
        self.assertEqual(tuple(s._ring), ring)
        self.assertEqual(s.stats["reads"], len(raw))
        # Two warm passes and one speculative upload for the next pass.
        self.assertEqual(s.stats["async_copies"], 2 * len(raw) + 1)
        self.assertEqual(s.stats["async_hits"], 2 * len(raw) - 1)
        self.assertEqual(s.stats["h2d_bytes"], 3 * s.stats["read_bytes"] + s.archive.blocks[0]["size"])
        for item in ring:
            dma.wait_event.assert_any_call(item.event)
            self.producer.wait_event.assert_any_call(item.event)
            # Before reusing an uploaded slot, the decode must hand it back.
            owners = [c.args[0] for c in item.event.record.call_args_list]
            self.assertGreater(len(owners), 2)
            for owner, expected in zip(owners, cycle((self.producer, dma))):
                self.assertIs(owner, expected)
        self.assertEqual(dma.wait_event.call_count, s.stats["async_copies"])
        self._check_weights(s, raw, (3, 3, 0, 4, 2, 1, 0, 2))
        with s.use(2, "cuda"), self.assertRaisesRegex(RuntimeError, "borrowed"):
            s.finish()
        self.producer.synchronize.assert_not_called()
        dma.synchronize.assert_not_called()
        s.close(keep_host=True)
        self.producer.synchronize.assert_called_once()
        dma.synchronize.assert_called_once()
        self.assertFalse(s._ring or s._successor or s._buffers)
        self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)
        self._check_weights(s, raw, range(len(raw)))
        self.assertEqual(s.stats["reads"], len(raw))
        ram.return_value = 1
        s.finish()
        self.assertEqual(dma.synchronize.call_count, 2)
        self.assertFalse(s._ring or s._cache)
        self.assertEqual(s.stats["host_cache_bytes"], 0)
        self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_validates_once_per_cached_request(self):
        s, raw, _ = self._warm_pipeline()
        # Keep the pinned weights, so Archive.read_windows never needs to open
        # a reader and perform its own independent file identity checks.
        s.close(keep_host=True)
        with patch.object(s.archive, "check_file", wraps=s.archive.check_file) as check, \
                patch.object(s.archive, "path", wraps=s.archive.path) as path:
            for request, first in enumerate((0, 4, 2), 1):
                self._check_weights(s, raw, (first,))
                self.assertEqual(check.call_count, request)
                self.assertEqual(path.stat.call_count, request)
                self._check_weights(s, raw, list(range(len(raw))) * 2)
                s.finish()
                self.assertEqual(check.call_count, request)
                self.assertEqual(path.stat.call_count, request)
                path.open.assert_not_called()
        self.assertEqual(s.stats["reads"], len(raw))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_rechecks_source_before_nonzero_warm_hit(self):
        s, raw, dma = self._warm_pipeline()
        s.finish()
        with s.archive.path.open("ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "changed"), s.use(len(raw) - 1, "cuda"):
            self.fail("Stale decoded slot returned")
        self.producer.synchronize.assert_called_once()
        dma.synchronize.assert_called_once()
        self.assertFalse(s._cache or s._ring or s._successor or s._buffers)

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_partial_host_stays_on_windows(self):
        archive, raw = self.make_archive(width=8192)
        s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
        self.addCleanup(s.close)
        self.assertGreater(s.host_required_bytes, s.host_limit)
        self.assertEqual(s.stats["host_cache_bytes"], 0)
        self._check_weights(s, raw, list(range(len(raw))) * 2)
        self.assertGreater(s.stats["host_hits"], 0)
        self.assertGreater(s.stats["reads"], len(raw))
        self.assertGreater(s.stats["staging_copies"], 0)
        self.assertEqual(s.stats["async_copies"], 0)
        self.assertEqual(s.remaining_device_bytes(), 0)
        stream.torch.cuda.Stream.assert_called_once()

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_dma_skips_resident_and_packed_groups(self):
        archive, raw = self.make_archive(width=16384)
        s = stream.Stream(archive, host_cache_mb=8, resident_mb=1, packed_gpu_mb=2, pipeline=True)
        self.addCleanup(s.close)
        self.assertEqual(s.stats["host_cache_bytes"], 0)
        self.assertGreater(s.host_required_bytes, 0)
        self.assertLess(s.host_required_bytes, 8 << 20)
        self._check_weights(s, raw, list(range(len(raw))) * 3)
        self.assertEqual(s.stats["host_cache_bytes"], s.host_required_bytes)
        self.assertGreater(s.stats["resident_hits"], 0)
        self.assertGreater(s.stats["packed_gpu_hits"], 0)
        self.assertGreater(s.stats["async_hits"], 0)
        self.assertEqual(s.stats["reads"], len(raw))
        self.assertEqual(s.remaining_device_bytes(), 0)
        self.assertEqual(set(s._successor), set(s._cache))
        self.assertEqual(set(s._successor.values()), set(s._cache))
        self.assertTrue(set(s._cache).isdisjoint(s._resident))
        self.assertTrue(set(s._cache).isdisjoint(s._gpu_cache))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_dma_skips_pinned_group_with_dedicated_slot(self):
        archive, raw = self.make_archive(groups=(2, 1, 3))
        s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
        self.addCleanup(s.close)
        self._check_weights(s, raw, (0, 1, 2) * 3)
        self.assertEqual(set(s._cache), {0, 1, 2})
        self.assertEqual(s._successor, {0: 2, 2: 0})
        self.assertEqual(s.stats["async_copies"], 2)
        self.assertEqual(s.stats["h2d_bytes"], s.stats["read_bytes"]
                         + archive.blocks[0]["size"] + archive.blocks[2]["size"])
        # Reopening with pinned weights clears the decoded slot. Its first
        # upload must finish before the DMA ring takes over shared staging.
        s.close(keep_host=True)
        self._check_weights(s, raw, (0, 1, 2, 0))
        self.assertEqual(s._successor, {0: 2, 2: 0})
        self.assertEqual(s.stats["reads"], 3)

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_stages_largest_resident_even_with_packed_gpu(self):
        archive, raw = self.make_archive(width=16384)
        for decoded, packed in ((3, 1), (3, 4), (5, 0)):
            with self.subTest(decoded=decoded, packed=packed):
                s = stream.Stream(archive, host_cache_mb=8, resident_mb=decoded,
                                  packed_gpu_mb=packed, pipeline=True)
                self.addCleanup(s.close)
                initial = s.remaining_device_bytes()
                self.assertIn(2, s._resident_plan)
                self.assertGreaterEqual(s._packed, archive.blocks[2]["size"])
                self._check_weights(s, raw, list(range(len(raw))) * 2)
                self.assertEqual(s.stats["reads"], len(raw))
                self.assertEqual(s.stats["resident_bytes"], s.resident_limit)
                self.assertEqual(s.stats["packed_gpu_bytes"], s.gpu_limit)
                if packed:
                    self.assertTrue(s._gpu_cache)
                if packed == 1:
                    self.assertTrue(s._cache)
                else:
                    self.assertFalse(s._cache)
                # Each of the two remaining groups has a dedicated decoded
                # slot. Even a pinned group needs no extra DMA buffer here.
                self.assertEqual(s.remaining_device_bytes(), 0)
                s.close()
                self.assertEqual(s.remaining_device_bytes(), initial)

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_non_pipeline_finish_preserves_only_host(self):
        archive, raw = self.make_archive()
        s = stream.Stream(archive, host_cache_mb=1)
        self.addCleanup(s.close)
        self._check_weights(s, raw, (0,))
        s.finish()
        self.producer.synchronize.assert_called_once()
        self.assertTrue(s._cache)
        self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)
        self._check_weights(s, raw, (0,))
        self.assertEqual(s.stats["reads"], 2)

    def test_repeated_skipped_and_reopened(self):
        archive, raw = self.make_archive()
        for slots in (1, 2):
            s = stream.Stream(archive, slots)
            self.addCleanup(s.close)
            self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)
            pointers = set()
            with s.use(3, "cuda") as x:
                self.assertEqual(s.stats["decodes"], slots)
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[3]))
                pointers.add(x.data_ptr())
            for i in (3, 4, 2, 0, 2, 4, 0, 1):
                with s.use(i, "cuda") as x:
                    self.assertTrue(torch.equal(x.view(torch.uint8), raw[i]))
                    pointers.add(x.data_ptr())
            self.assertEqual(len(pointers), slots)
            self.assertEqual(s.remaining_device_bytes(), 0)
            self.assertEqual(s.stats["reads"], s.stats["decodes"])
            self.assertEqual(s.stats["read_bytes"], s.stats["h2d_bytes"])
            self.assertGreater(s.stats["slot_hits"], 0)
            self.assertGreater(self.producer.wait_event.call_count, 0)
            self.producer.synchronize.assert_not_called()
            s.close()
            s.close()
            self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)
            self.assertIsNone(archive.reader)
            self.producer.synchronize.reset_mock()
            with s.use(1, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[1]))

    def test_cache_limits_and_reuse(self):
        archive, raw = self.make_archive(width=8192)
        s = stream.Stream(archive, 1, host_cache_mb=1, resident_mb=1)
        self.addCleanup(s.close)
        for i in list(range(5)) * 2:
            with s.use(i, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[i]))
                self.assertLessEqual(s.stats["resident_bytes"], 1 << 20)
                self.assertLessEqual(s.stats["host_cache_bytes"], 1 << 20)
        self.assertGreater(s.stats["resident_hits"], 0)
        self.assertGreater(s.stats["host_hits"], 0)
        self.assertLess(s.stats["reads"], s.stats["decodes"])
        s.close()
        self.assertEqual(s.stats["resident_bytes"] + s.stats["host_cache_bytes"], 0)

    def test_device_switch_drains_resident_weights(self):
        archive, raw = self.make_archive()
        s = stream.Stream(archive, 2, host_cache_mb=1, resident_mb=1)
        self.addCleanup(s.close)
        with s.use(2, "cuda:0"):
            self.assertEqual(s.stats["decodes"], 2)
            self.assertEqual(s.stats["host_cache_bytes"], 0)
        first = self.consumer.wait_event.call_args.args[0]
        second = Mock(device=torch.device("cuda:1"))
        stream.torch.cuda.current_stream.return_value = second
        stream.torch.cuda.Stream.return_value = Mock(device=second.device)
        with s.use(2, "cuda:1") as x:
            self.producer.synchronize.assert_called_once()
            first.synchronize.assert_called_once()
            self.assertEqual(s.stats["decodes"], 4)
            self.assertTrue(torch.equal(x.view(torch.uint8), raw[2]))

    def test_encoded_gpu_and_host_split(self):
        archive, raw = self.make_archive(width=16384)
        with patch.object(stream, "_available_ram", return_value=8 << 30):
            for slots in (1, 2):
                for decoded, encoded, host in ((0, 1, 8), (1, 2, 8), (0, 8, 0)):
                    s = stream.Stream(archive, slots, host, decoded, encoded)
                    self.addCleanup(s.close)
                    initial = s.remaining_device_bytes()
                    for i in list(range(5)) * 3:
                        with s.use(i, "cuda") as x:
                            self.assertTrue(torch.equal(x.view(torch.uint8), raw[i]))
                    self.assertEqual(s.remaining_device_bytes(), 0)
                    self.assertTrue(s.stats["packed_gpu_hits"])
                    self.assertLessEqual(s.stats["packed_gpu_bytes"], encoded << 20)
                    self.assertTrue(set(s._gpu_cache).isdisjoint(s._cache))
                    self.assertTrue(set(s._gpu_cache).isdisjoint(s._resident))
                    self.assertEqual(s.stats["reads"], 5)
                    self.assertEqual(s.stats["packed_gpu_saved_bytes"], 2 * s.gpu_limit)
                    self.assertEqual(s.stats["h2d_bytes"], s.stats["read_bytes"] + 2 * s.stats["host_cache_bytes"])
                    s.close(keep_host=True)
                    self.assertEqual(s.remaining_device_bytes(), initial)
                    self.assertEqual(s.stats["packed_gpu_bytes"], 0)
                    for i in reversed(range(5)):
                        with s.use(i, "cuda") as x:
                            self.assertTrue(torch.equal(x.view(torch.uint8), raw[i]))
                    self.assertEqual(s.stats["reads"], 5 + len(s._resident_plan) + len(s._gpu_plan))
                    s.close()

    def test_persistent_cache_checks_source_and_handles_pressure(self):
        archive, raw = self.make_archive(width=65536)
        s = stream.Stream(archive, 1, host_cache_mb=10)
        self.addCleanup(s.close)
        with patch.object(stream, "_available_ram", return_value=4 << 30):
            for _ in range(2):
                with s.use(0, "cuda") as x:
                    self.assertTrue(torch.equal(x.view(torch.uint8), raw[0]))
                s.close(keep_host=True)
                self.assertIsNone(archive.reader)
                self.assertEqual(s.remaining_device_bytes(), s.scratch_bytes)
                self.assertGreater(len(s._cache[0]), 1)
        self.assertEqual(s.stats["reads"], 1)
        self.assertEqual(s.stats["host_hits"], 1)
        with patch.object(stream, "_available_ram", return_value=1):
            with s.use(0, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[0]))
            self.assertFalse(s._cache)
            self.assertEqual(s.stats["host_cache_skips"], 1)
        s.close()
        with s.use(0, "cuda"):
            pass
        s.close(keep_host=True)
        with archive.path.open("ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "changed"), s.use(0, "cuda"):
            self.fail("Stale cache reused")
        self.assertEqual(s.stats["host_cache_bytes"], 0)

    def test_host_oom_uses_staging(self):
        archive, raw = self.make_archive()
        s = stream.Stream(archive, 1, host_cache_mb=1)
        self.addCleanup(s.close)
        with patch.object(stream, "_host_parts", side_effect=torch.OutOfMemoryError):
            with s.use(0, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[0]))
            self.assertEqual(s.stats["host_cache_bytes"], 0)
            self.assertEqual(s.stats["host_cache_skips"], 1)

    def test_window_boundaries_short_reads_and_pin_fallback(self):
        archive, raw = self.make_archive()
        size = archive.blocks[0]["size"]
        archive.reader = archive.path.open("rb", buffering=0)
        read = archive.reader.readinto
        allocate = stream.torch.empty.side_effect
        attempts = 0

        def low_ram(n, **kw):
            nonlocal attempts
            if kw.get("pin_memory"):
                attempts += 1
                if attempts == 2:
                    raise torch.OutOfMemoryError("second window")
            return allocate(n, **kw)

        stream.torch.empty.side_effect = low_ram
        with patch.object(archive.reader, "readinto", side_effect=lambda data: read(data[:13])):
            for width in (64, size // 2, size - 1, size, size + 1):
                with self.subTest(width=width), patch.object(stream, "_WINDOW_BYTES", width):
                    s = stream.Stream(archive, 1)
                    self.addCleanup(s.close)
                    copies = 0
                    for index in (0, 1, 3, 4, 0):
                        with s.use(index, "cuda") as x:
                            self.assertTrue(torch.equal(x.view(torch.uint8), raw[index]))
                        copies += (archive.blocks[index]["size"] + width - 1) // width
                        self.assertEqual(s.stats["staging_copies"], copies)
                        self.assertLessEqual(s.stats["staging_host_peak"], 2 * width)
                    self.assertEqual(sum(event.synchronize.call_count for _, event in s._windows),
                                     copies - len(s._windows))
        self.assertGreaterEqual(attempts, 2)

    def test_corrupt_last_window_is_never_decoded_or_cached(self):
        archive, raw = self.make_archive()
        pos = archive.offsets[0] + archive.blocks[0]["size"] - 1

        def flip_byte():
            with archive.path.open("r+b") as file:
                file.seek(pos)
                value = file.read(1)[0]
                file.seek(pos)
                file.write(bytes([value ^ 1]))

        flip_byte()
        damaged = Archive(archive.path)
        self.addCleanup(damaged.close)
        with patch.object(stream, "_WINDOW_BYTES", 64):
            s = stream.Stream(damaged, 1, packed_gpu_mb=1)
            self.addCleanup(s.close)
            with patch.object(stream, "decode_cuda") as decode:
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"), s.use(0, "cuda"):
                    self.fail("Corrupt bytes returned")
                decode.assert_not_called()
            self.assertGreater(s.stats["staging_copies"], 1)
            self.assertIsNone(damaged.reader)
            self.assertNotIn(0, damaged.verified)
            self.assertFalse(s._windows or s._gpu_cache)
            self.assertEqual(s.stats["packed_gpu_peak"], 0)
            self.producer.synchronize.assert_called_once()
            flip_byte()
            retry = stream.Stream(Archive(archive.path), 1, packed_gpu_mb=1)
            self.addCleanup(retry.close)
            with retry.use(0, "cuda") as x:
                self.assertTrue(torch.equal(x.view(torch.uint8), raw[0]))

    def test_exception_and_retry(self):
        archive, raw = self.make_archive()
        s = stream.Stream(archive)
        self.addCleanup(s.close)
        with self.assertRaisesRegex(RuntimeError, "nest"), s.use(2, "cuda"), s.use(4, "cuda"):
            self.fail("Nested consumer accepted")
        last_event = self.consumer.wait_event.call_args.args[0]
        last_event.record.assert_called_with(self.consumer)
        last_event.synchronize.assert_called_once()
        with patch.object(stream, "decode_cuda", side_effect=torch.OutOfMemoryError):
            with self.assertRaises(torch.OutOfMemoryError), s.use(0, "cuda"):
                self.fail("Decoder failure ignored")
        self.assertIsNone(archive.reader)
        with patch.object(archive, "read_into", side_effect=[None, EOFError()]):
            with patch.object(stream, "decode_cuda"):
                with self.assertRaises(EOFError), s.use(0, "cuda"):
                    self.fail("Prefetch failure ignored")
        with s.use(0, "cuda") as x:
            self.assertTrue(torch.equal(x.view(torch.uint8), raw[0]))


@unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
class CudaStreamTest(Fixture):
    @patch.object(stream, "_INT8_WINDOW", 32 << 10)
    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_windowed_adaptive_cache_after_trim(self):
        archive, raw = self.make_integer_archive(False, native=True)
        s = stream.Stream(archive, 2, 1, pipeline=True, adaptive=True)
        self.addCleanup(s.close)
        self.assertEqual(s._windowed, {0, 2})
        self.assertLess(s._packed, 32 << 10)
        pending = []
        streams = cycle((torch.cuda.Stream(), torch.cuda.Stream()))
        for _ in range(2):
            self._queue_copies(s, raw, streams, pending, range(5))
            s.finish()
            s.trim_device(s.scratch_bytes)
        self.assertEqual(s.stats["reads"], 5)
        self.assertEqual(s.stats["h2d_bytes"], 2 * s.host_required_bytes)
        self.assertEqual(s.stats["cache_encodes"], 2)
        s.close()
        for copied, expected in pending:
            self.assertTrue(torch.equal(copied.cpu(), expected))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_adaptive_cache_across_consumer_streams(self):
        for grouped, slots in ((False, 1), (True, 1), (False, 2), (True, 2)):
            archive, raw = self.make_integer_archive(grouped, native=True)
            s = stream.Stream(archive, slots, 1, pipeline=True, adaptive=True)
            self.addCleanup(s.close)
            pending = []
            consumers = cycle((torch.cuda.Stream(), torch.cuda.Stream()))
            self._queue_copies(s, raw, consumers, pending, list(range(5)) * 2)
            s.finish()
            s.trim_device(1)
            self._queue_copies(s, raw, consumers, pending, [2, 1, 3, 0, 4, 1])
            self.assertEqual(s.stats["reads"], 5)
            self.assertEqual(s.stats["cache_encodes"], 3 if grouped else 2)
            s.close()
            for copied, expected in pending:
                self.assertTrue(torch.equal(copied.cpu(), expected))

    @patch.object(stream, "_WINDOW_BYTES", 503)
    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_integer_direct_split_and_mixed_cache(self):
        for grouped in (False, True):
            archive, raw = self.make_integer_archive(grouped)
            for host, resident, packed in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
                with self.subTest(grouped=grouped, host=host, resident=resident, packed=packed):
                    s = stream.Stream(archive, 2, host, resident, packed, pipeline=True)
                    self.addCleanup(s.close)
                    pending = []
                    streams = cycle((torch.cuda.Stream(), torch.cuda.Stream()))
                    self._queue_copies(s, raw, streams, pending, list(range(5)) * 2)
                    s.finish()
                    self._queue_copies(s, raw, streams, pending, [2, 1, 3, 0, 4, 1])
                    self.assertGreater(s.stats["direct_uploads"], 0)
                    s.close()
                    for copied, expected in pending:
                        self.assertTrue(torch.equal(copied.cpu(), expected))

    def _queue_copies(self, s, raw, consumers, pending, indices):
        for step, i in enumerate(indices):
            with torch.cuda.stream(next(consumers)), s.use(i, "cuda") as x:
                if step == 0:
                    torch.cuda._sleep(4_000_000)
                pending.append((x.view(torch.uint8).clone(), raw[i]))

    def test_integer_trim_and_refill_across_consumer_streams(self):
        for grouped in (True, False):
            archive, raw = self.make_integer_archive(grouped)
            s = stream.Stream(archive, 2, 0, 1, 0, pipeline=True)
            self.addCleanup(s.close)
            consumers = cycle((torch.cuda.Stream(), torch.cuda.Stream()))
            pending = []
            self._queue_copies(s, raw, consumers, pending, range(5))
            s.finish()
            self.assertEqual(s.trim_device(s.scratch_bytes + 1), s.scratch_bytes + s._sizes[4])
            self._queue_copies(s, raw, consumers, pending, range(5))
            self.assertEqual(s.stats["reads"], 6)
            s.close()
            for copied, expected in pending:
                self.assertTrue(torch.equal(copied.cpu(), expected))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_handoff_across_finish(self):
        consumers = (torch.cuda.Stream(), torch.cuda.Stream())
        order = cycle(consumers)
        archive, raw = self.make_archive(width=1024)
        s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
        self.addCleanup(s.close)
        pending = []
        self._queue_copies(s, raw, order, pending, list(range(len(raw))) * 2)
        producer, dma = s._producer, s._dma
        self.assertIsNotNone(dma)
        self.assertEqual(len({st.cuda_stream for st in (producer, dma, *consumers)}), 4)
        for indices in ((4, 4, 0, 2, 1, 3), (1, 0, 1, 2, 3, 4), range(len(raw))):
            s.finish()
            self.assertIsNone(archive.reader)
            previous = s.stats["async_copies"]
            self._queue_copies(s, raw, order, pending, indices)
            self.assertIs(s._producer, producer)
            self.assertIs(s._dma, dma)
            self.assertGreater(s.stats["async_copies"], previous)
        self.assertGreater(s.stats["async_hits"], 0)
        self.assertEqual(s.stats["reads"], len(raw))
        # No synchronization between requests or between consumer streams.
        s.close()
        for copied, expected in pending:
            self.assertTrue(torch.equal(copied.cpu(), expected))

    @patch.object(stream, "_available_ram", lambda: 8 << 30)
    def test_pipeline_drains_errors_and_reopens(self):
        consumers = cycle((torch.cuda.Stream(), torch.cuda.Stream()))
        archive, raw = self.make_archive(width=1024)
        s = stream.Stream(archive, host_cache_mb=1, pipeline=True)
        self.addCleanup(s.close)
        initial = s.remaining_device_bytes()
        for failure in ("consumer", "decode"):
            with self.subTest(failure=failure):
                pending = []
                self._queue_copies(s, raw, consumers, pending, list(range(len(raw))) * 2)
                producer, dma = s._producer, s._dma
                self.assertIsNotNone(dma)
                if failure == "consumer":
                    with self.assertRaises(InterruptedError), torch.cuda.stream(next(consumers)), \
                            s.use(0, "cuda") as x:
                        torch.cuda._sleep(4_000_000)
                        pending.append((x.view(torch.uint8).clone(), raw[0]))
                        done = torch.cuda.current_stream().record_event()
                        raise InterruptedError
                    self.assertTrue(done.query())
                else:
                    with patch.object(stream, "decode_cuda", side_effect=torch.OutOfMemoryError), \
                            self.assertRaises(torch.OutOfMemoryError), s.use(0, "cuda"):
                        self.fail("Failed decode returned a weight")
                self.assertTrue(producer.query() and dma.query())
                self.assertIsNone(archive.reader)
                self.assertIsNone(s._dma)
                self.assertIsNone(s._producer)
                self.assertFalse(s._cache or s._ring or s._buffers or s._successor)
                self.assertEqual(s.remaining_device_bytes(), initial)
                for copied, expected in pending:
                    self.assertTrue(torch.equal(copied.cpu(), expected))
        with s.use(3, "cuda") as x:
            self.assertTrue(torch.equal(x.view(torch.uint8).cpu(), raw[3]))

    @patch.object(stream, "_WINDOW_BYTES", 257)
    def test_recycled_windows_on_cuda(self):
        self.test_async_consumer_and_failure()

    def test_async_consumer_and_failure(self):
        consumers = [torch.cuda.Stream(), torch.cuda.Stream()]
        for dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
            archive, raw = self.make_archive(dtype)
            for slots, host, resident, encoded in ((1, 0, 0, 0), (2, 0, 0, 0), (2, 1, 0, 0),
                                                    (2, 0, 1, 0), (1, 0, 0, 1), (2, 0, 0, 1)):
                with self.subTest(dtype=dtype, slots=slots, host=host, resident=resident, encoded=encoded):
                    s = stream.Stream(archive, slots, host, resident, encoded)
                    self.addCleanup(s.close)
                    pending = []
                    for step, i in enumerate((3, 3, 1, 0, 1, 2, 3, 4, 0, 2, 4)):
                        with torch.cuda.stream(consumers[step % 2]), s.use(i, "cuda") as x:
                            self.assertEqual(x.dtype, dtype)
                            if step == 0:
                                torch.cuda._sleep(4_000_000)
                            pending.append((x.view(torch.uint8).clone(), raw[i]))
                    with self.assertRaises(InterruptedError), s.use(1, "cuda") as x:
                        pending.append((x.view(torch.uint8).clone(), raw[1]))
                        raise InterruptedError
                    with s.use(3, "cuda") as x:
                        pending.append((x.view(torch.uint8).clone(), raw[3]))
                    s.close()
                    for copied, expected in pending:
                        self.assertTrue(torch.equal(copied.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
