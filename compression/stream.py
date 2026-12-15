# SPDX-License-Identifier: GPL-3.0-only
"""File -> pinned host -> CUDA decompression, scoped to one packed model."""

from contextlib import contextmanager
from threading import RLock

import torch

from .codec import INTEGER_CODECS, decode_cuda

_WINDOW_BYTES = 16 << 20
_INT8_WINDOW = 8 << 20  # decoded bytes, multiple of integer.TILE


def _int8_scratch(block):
    """Keep offsets, alignment padding, all literals and one window of codes."""
    return block["size"] - max(0, block["nwords"] - _INT8_WINDOW) // 8 * 7


def _copy_range(target, parts, start):
    """Upload a slice of an immutable, possibly fragmented pinned cache entry."""
    for part in parts:
        if start >= part.numel():
            start -= part.numel()
            continue
        n = min(part.numel() - start, target.numel())
        target[:n].copy_(part[start:start + n], non_blocking=True)
        if n == target.numel():
            return
        target = target[n:]
        start = 0
    raise ValueError("Short pinned INT8 cache entry")


def _decode_windows(block, sources, scratch, target):
    """Stream complete tiles in order. Every byte crosses the bus exactly once."""
    from .integer_cuda import decode_window_cuda

    (_, table_end, _), (begin, end, _), (_, size, _) = block["layout"]
    width = _INT8_WINDOW // 8 * 7
    offsets = scratch[:table_end]
    codes = scratch[begin:begin + width]
    literals = scratch[begin + width:begin + width + size - end]
    _copy_range(scratch[:begin + width], sources, 0)
    _copy_range(literals, sources, end)
    for start in range(0, block["nwords"], _INT8_WINDOW):
        count = min(_INT8_WINDOW, block["nwords"] - start)
        packed = codes[:count // 8 * 7]
        if start:
            _copy_range(packed, sources, begin + start // 8 * 7)
        decode_window_cuda(offsets, packed, literals, target, start, count)


def _allocation_failure(error):
    # CPU torch.empty can raise a plain RuntimeError. Do not suppress
    # unrelated failures such as a corrupt input or a CUDA kernel error.
    return (isinstance(error, (MemoryError, torch.OutOfMemoryError))
            or "DefaultCPUAllocator: can't allocate memory" in str(error)
            or "DefaultCPUAllocator: not enough memory" in str(error))


def _available_ram():
    try:
        from comfy.system_memory import virtual_memory_available
    except ImportError:
        import psutil
        return psutil.virtual_memory().available
    return virtual_memory_available()


def _host_parts(size):
    # PyTorch rounds pinned allocations to powers of two. For example one
    # 156 MiB group would otherwise tie up 256 MiB in the host allocator.
    while size:
        length = size if size <= 2 << 20 else 1 << (size.bit_length() - 1)
        yield torch.empty(length, device="cpu", dtype=torch.uint8, pin_memory=True)
        size -= length


def _copy_part(prefix, tail, offset, source):
    """Split a pinned source only when it crosses the weight/scale boundary."""
    length = source.numel()
    if tail is None:
        prefix.narrow(0, offset, length).copy_(source, non_blocking=True)
        return
    count = min(length, max(0, prefix.numel() - offset))
    if count:
        prefix.narrow(0, offset, count).copy_(source[:count], non_blocking=True)
    if count < length:
        tail.narrow(0, offset + count - prefix.numel(), length - count).copy_(source[count:], non_blocking=True)


class _Buffer:
    def __init__(self, size, device, data=None):
        self.data = torch.empty(size, device=device, dtype=torch.uint8) if data is None else data
        self.index = None
        # Each owner waits for the previous owner's last recording, then
        # records its own completion. This also chains repeated reads from
        # different consumer streams before the next write to this slot.
        self.event = torch.cuda.Event()


class Stream:
    """Lend decoded weights to one forward at a time on its current CUDA stream.

    Cache budgets count payload bytes, excluding the reusable staging buffers.
    Counters survive close(). Peak sizes include only cached tensor payloads.
    """

    def __init__(self, archive, slots=2, host_cache_mb=0, resident_mb=0, packed_gpu_mb=0, *,
                 pipeline=False, adaptive=False):
        if type(slots) is not int or slots not in (1, 2):
            raise ValueError("Expected one or two decode slots")
        if any(type(n) is not int or n < 0 for n in (host_cache_mb, resident_mb, packed_gpu_mb)):
            raise ValueError("Cache sizes must be non-negative integer MiB")
        self.archive = archive
        self.slots = slots
        # Integer streams can retain GPU weights across calls even with
        # one slot. use() prefetches only with a second independent slot.
        if type(pipeline) is not bool or (pipeline and slots != 2 and archive.codec not in INTEGER_CODECS):
            raise ValueError("Non-integer pipelines require two decode slots")
        if type(adaptive) is not bool or (adaptive and packed_gpu_mb):
            raise ValueError("Adaptive caching supports native GPU residency only")
        self.pipeline = pipeline
        self.krea_boost = None
        self._sizes = [b["nwords"] * archive.dtype.itemsize for b in archive.blocks]
        # A raw group is already in its final physical layout. Let
        # the transfer write straight into a guarded consumer slot.
        self._direct = {i for i, block in enumerate(archive.blocks)
                        if (archive.codec in ("int8-escape", "bf16-raw") and not block["layout"])
                        or (archive.codec == "int8-scales4" and len(block["layout"]) == 1)}
        # Stable placement across prefetches, clones and different forward orders.
        # Give decoded residency priority, then keep entire compressed blocks on
        # the GPU. Only the remainder is eligible for the pinned CPU cache.
        self._resident_plan = set()
        self._gpu_plan = set()
        self.resident_limit = self.gpu_limit = 0
        for i, (size, block) in enumerate(zip(self._sizes, archive.blocks)):
            length = block["size"]
            if self.resident_limit + size <= resident_mb << 20:
                self._resident_plan.add(i)
                self.resident_limit += size
            elif self.gpu_limit + length <= packed_gpu_mb << 20:
                self._gpu_plan.add(i)
                self.gpu_limit += length
        if pipeline:
            # Spread DMA across the whole denoising step. Preserve the byte
            # budget, even for different-sized groups, and fill any slack.
            available = [i for i in range(len(self._sizes)) if i not in self._resident_plan]
            lengths = {i: archive.blocks[i]["size"] for i in available}
            total = sum(lengths.values())
            goal = min(packed_gpu_mb << 20, total)
            self._gpu_plan.clear()
            self.gpu_limit = seen = 0
            for i, length in lengths.items():
                seen += length
                if (self.gpu_limit + length <= goal
                        and (2 * self.gpu_limit + length) * total <= 2 * seen * goal):
                    self._gpu_plan.add(i)
                    self.gpu_limit += length
            for i in sorted(lengths, key=lengths.get):
                if i not in self._gpu_plan and self.gpu_limit + lengths[i] <= goal:
                    self._gpu_plan.add(i)
                    self.gpu_limit += lengths[i]
        # A cached raw group also serves as its own resident slot. Charge it
        # once, under the decoded occupancy gauge, without changing placement.
        for i in self._gpu_plan.intersection(self._direct):
            self._resident_plan.add(i)
            self._gpu_plan.remove(i)
            self.gpu_limit -= self._sizes[i]
            self.resident_limit += self._sizes[i]
        self._encode_plan = {}
        self._encode_skips = set()
        self._scratch_unavailable = False
        scan_oom = False
        blocks = archive.blocks
        if adaptive:
            from .native_plan import plan_cache
            try:
                self._encode_plan = plan_cache(archive, self._resident_plan, host_cache_mb << 20)
            except (MemoryError, RuntimeError) as error:
                if not _allocation_failure(error):
                    raise
                scan_oom = True
                archive.check_file()
            # Preserve the native metadata and read windows for direct fallback.
            blocks = [self._encode_plan.get(i, b) for i, b in enumerate(archive.blocks)]
            self._direct.difference_update(self._encode_plan)
        self._slot_sizes = [0] * slots
        for i, size in enumerate(self._sizes):
            if i not in self._resident_plan:
                self._slot_sizes[i % slots] = max(self._slot_sizes[i % slots], size)
        # Encoded resident groups need staging on their first decode.
        # Send native W4/W6 bytes to the consumer slot directly and only
        # stage the scale stream. GPU-cached payloads have their own storage.
        self._split = {i for i in range(len(self._sizes)) if archive.codec == "int8-scales4"
                       and i not in self._direct and i not in self._gpu_plan}
        # Native adaptive entries always have immutable CPU backing. Packed
        # archives may need a full upload before checksum verification.
        self._windowed = {i for i, b in self._encode_plan.items()
                          if archive.codec == "int8-escape" and b["nwords"] > _INT8_WINDOW}
        self._packed = max((_int8_scratch(b) if i in self._windowed else
                            b["size"] - (b["weight_bytes"] if i in self._split else 0)
                            for i, b in enumerate(blocks)
                            if i not in self._gpu_plan and i not in self._direct), default=0)
        self._window_size = min(_WINDOW_BYTES, max(b["size"] for b in archive.blocks))
        self._window_count = 2 if any(b["size"] > self._window_size for b in archive.blocks) else 1
        self._host_budget = self._window_size * self._window_count
        host_indices = [i for i in range(len(self._sizes))
                        if i not in self._gpu_plan and i not in self._resident_plan]
        # Payload needed to cache every off-device group. This is a plan,
        # independent of allocation success and the host allocator's overhead.
        self.host_required_bytes = sum(blocks[i]["size"] for i in host_indices)
        slot_users = [0] * slots
        for i in range(len(archive.blocks)):
            if i not in self._resident_plan:
                slot_users[i % slots] += 1
        # A decoded group with a private slot never needs another upload.
        # Packed GPU groups still count as writers to shared decode slots.
        self._dma_indices = tuple(i for i in host_indices if slot_users[i % slots] > 1
                                  and i not in self._direct and i not in self._split)
        # INT8 already prefetches the next block on the producer stream.
        # Reuse one encoded buffer here. A second one cost 102 MiB on MOSS
        # at 2048px without a repeatable improvement in sampling time.
        self._dma_enabled = (pipeline and archive.codec != "int8-escape" and bool(self._dma_indices)
                             and self.host_required_bytes <= host_cache_mb << 20)
        self._dma = None
        self._ring = []
        self._successor = {}
        self.scratch_bytes = self._packed * (1 + self._dma_enabled) + sum(self._slot_sizes)
        self.host_limit = min(host_cache_mb << 20, sum(b["size"] for b in archive.blocks))
        self.stats = dict(uses=0, hits=0, slot_hits=0, resident_hits=0,
                          trim_requests=0, trim_requested_bytes=0, trim_freed_bytes=0,
                          host_hits=0, reads=0, read_bytes=0, h2d_bytes=0,
                          cache_encodes=0, cache_encoded_groups=0,
                          cache_scan_bytes=getattr(archive, "scan_bytes", 0) if adaptive else 0,
                          cache_scan_oom=int(scan_oom), cache_scratch_oom=0, failed_encode_read_bytes=0,
                          decodes=0, decoded_bytes=0, direct_uploads=0, direct_bytes=0,
                          host_cache_bytes=0, resident_bytes=0,
                          host_cache_skips=0, packed_gpu_hits=0, packed_gpu_bytes=0,
                          packed_gpu_peak=0, resident_peak=0, packed_gpu_saved_bytes=0,
                          staging_host_peak=0, staging_copies=0, async_copies=0, async_hits=0)
        self._lock = RLock()
        self._active = False
        self._recheck = False
        self._producer = self._payload = None
        self._windows = []
        self._next_window = 0
        self._buffers = {}
        self._resident = {}
        self._gpu_cache = {}
        self._cache = {}

    def device_bytes(self):
        """Live payload bytes. The first DMA slot aliases the staging buffer."""
        with self._lock:
            return (self.stats["resident_bytes"] + self.stats["packed_gpu_bytes"]
                    + sum(buf.data.numel() for buf in self._buffers.values())
                    + (self._payload.numel() if self._payload is not None else 0)
                    + sum(buf.data.numel() for buf in self._ring[1:]))

    def remaining_device_bytes(self):
        """Space still needed, excluding buffers already counted by CUDA."""
        with self._lock:
            staging = self._packed if self._payload is None and len(self._resident) != len(self._sizes) else 0
            if self._dma_enabled and not self._ring:
                staging += self._packed
            staging += sum(n for slot, n in enumerate(self._slot_sizes) if slot not in self._buffers)
            return (staging + self.resident_limit - self.stats["resident_bytes"]
                    + self.gpu_limit - self.stats["packed_gpu_bytes"])

    def _window(self):
        slot = self._next_window
        self._next_window = (slot + 1) % self._window_count
        if slot == len(self._windows):
            try:
                data = torch.empty(self._window_size, device="cpu", dtype=torch.uint8, pin_memory=True)
            except (MemoryError, RuntimeError) as error:
                if not _allocation_failure(error):
                    raise
                data = torch.empty(self._window_size, device="cpu", dtype=torch.uint8)
            self._windows.append((data, torch.cuda.Event()))
            self.stats["staging_host_peak"] = max(self.stats["staging_host_peak"],
                                                  len(self._windows) * self._window_size)
        else:
            # Only wait for DMA to finish reading this particular window.
            self._windows[slot][1].synchronize()
        return self._windows[slot]

    def _stream_into(self, index, payload, tail=None):
        # All copies and the following decode share a single producer stream.
        # Record the event as soon as the last copy from each window is queued.
        if tail is None and payload.numel() <= self._window_size:
            window, copied = self._window()
            part = window[:payload.numel()]
            self.archive.read_into(index, part)
            payload.copy_(part, non_blocking=True)
            copied.record(self._producer)
            self.stats["staging_copies"] += 1
            return

        copied = None

        def windows():
            nonlocal copied
            while True:
                window, copied = self._window()
                yield window

        def submit(offset, part):
            _copy_part(payload, tail, offset, part)
            copied.record(self._producer)
            self.stats["staging_copies"] += 1

        self.archive.read_windows(index, windows(), submit, overlap_hash=True)

    def _encode_once(self, index, block):
        """On pin pressure use raw windows. Never run a CPU encoder per step."""
        from .cache_encode import encode_into

        size = block["size"]
        # Input and output temporaries cover the scales only for W4/W6.
        temp = 2 * (block["nwords"] - block.get("weight_bytes", 0))
        if (self.stats["host_cache_bytes"] + size <= self.host_limit
                and _available_ram() >= size + temp + self._host_budget + (1 << 30)):
            before = self.archive.group_read_bytes
            try:
                sources = tuple(_host_parts(size))
                encode_into(self.archive, index, block, sources)
            except (MemoryError, RuntimeError) as error:
                if not _allocation_failure(error):
                    raise
                self.stats["failed_encode_read_bytes"] += self.archive.group_read_bytes - before
            else:
                self._cache[index] = sources
                self.stats["host_cache_bytes"] += size
                self.stats["cache_encodes"] += 1
                self.stats["cache_encoded_groups"] += 1
                return True
        self.stats["host_cache_skips"] += 1
        self._encode_skips.add(index)
        return False

    def _adaptive_ready(self, index, block):
        # A previous trim can leave compressed CPU entries without GPU
        # scratch. Keep them for the next request, but never copy them raw.
        if self._scratch_unavailable or index in self._encode_skips:
            return False
        if self._payload is None:
            try:
                self._payload = torch.empty(self._packed, device=self._producer.device, dtype=torch.uint8)
            except torch.OutOfMemoryError:
                self._scratch_unavailable = True
                self.stats["cache_scratch_oom"] += 1
                return False
        return index in self._cache or self._encode_once(index, block)

    def _upload(self, index, size, resident, *, destination=None, tail=None, new_encoding=False,
                raw_fallback=False):
        # The producer stream owns all encoded payloads, including reads by
        # decode_cuda. Never retain a view into the overwritten staging buffer.
        if index in self._gpu_cache:
            self.stats["packed_gpu_hits"] += 1
            self.stats["packed_gpu_saved_bytes"] += size
            return self._gpu_cache[index]
        keep_gpu = index in self._gpu_plan
        # Cached sources never change. For a transient source we only need
        # to wait for the DMA read to finish, not for the decode or forward.
        sources = None if raw_fallback else self._cache.get(index)
        needs_read = sources is None or new_encoding
        temporary = False
        if sources is not None:
            if not new_encoding:
                self.stats["host_hits"] += 1
        else:
            temporary = (keep_gpu or resident or index in self._encode_plan
                         or self.stats["host_cache_bytes"] + size > self.host_limit)
            if not temporary:
                # Keep room for activations and the shared staging buffer.
                if _available_ram() < size + self._host_budget + (1 << 30):
                    temporary = True
                else:
                    try:
                        sources = tuple(_host_parts(size))
                    except (MemoryError, RuntimeError) as error:
                        if not _allocation_failure(error):
                            raise
                        temporary = True
                if temporary:
                    self.stats["host_cache_skips"] += 1
            if not temporary:
                self.archive.read_parts(index, sources)
                self._cache[index] = sources
                self.stats["host_cache_bytes"] += size
        if destination is not None:
            payload = destination[:size]
        elif keep_gpu:
            payload = torch.empty(size, device=self._producer.device, dtype=torch.uint8)
        else:
            if self._payload is None:
                self._payload = torch.empty(self._packed, device=self._producer.device, dtype=torch.uint8)
            payload = self._payload[:size]
        if temporary:
            self._stream_into(index, payload, tail)
        else:
            offset = 0
            for source in sources:
                length = source.numel()
                _copy_part(payload, tail, offset, source)
                offset += length
        # A checksum error may arrive after earlier H2D copies were queued.
        # Publish only complete, validated payloads on the producer stream.
        if keep_gpu:
            self._gpu_cache[index] = payload
            self.stats["packed_gpu_bytes"] += size
            self.stats["packed_gpu_peak"] = max(self.stats["packed_gpu_peak"], self.stats["packed_gpu_bytes"])
        if needs_read:
            self.stats["reads"] += 1
            self.stats["read_bytes"] += self.archive.blocks[index]["size"]
        self.stats["h2d_bytes"] += size
        return payload

    def _begin_dma(self):
        # Only transition once the whole off-device working set is pinned.
        # Mixed disk/RAM streaming keeps the original checked window path.
        if (self._dma is not None or not self._dma_enabled or not self._cache or
                len(self._cache) + len(self._gpu_cache) + len(self._resident) != len(self._sizes)):
            return
        indices = self._dma_indices
        # After close(keep_host=True), rebuild dedicated slots before the
        # DMA ring takes ownership of the producer's upload buffer.
        dedicated = self._cache.keys() - indices - self._direct
        if dedicated.difference(b.index for b in self._buffers.values()):
            return
        self._successor = dict(zip(indices, indices[1:] + indices[:1]))
        self._dma = torch.cuda.Stream(device=self._producer.device)
        for slot in range(2):
            item = _Buffer(self._packed, self._producer.device, None if slot else self._payload)
            if not slot:
                self._payload = item.data
            item.data.record_stream(self._dma)
            item.event.record(self._producer)
            self._ring.append(item)

    def _enqueue(self, index, exclude=None):
        for item in self._ring:
            if item.index == index:
                return item
        item = next(b for b in self._ring if b is not exclude)
        with torch.cuda.stream(self._dma):
            self._dma.wait_event(item.event)
            start = 0
            for source in self._cache[index]:
                size = source.numel()
                item.data.narrow(0, start, size).copy_(source, non_blocking=True)
                start += size
            item.event.record(self._dma)
        item.index = index
        self.stats["async_copies"] += 1
        self.stats["h2d_bytes"] += start
        return item

    def _weight_buffer(self, size):
        """Give required slots priority over optional adaptive decode scratch."""
        try:
            return _Buffer(size, self._producer.device)
        except torch.OutOfMemoryError:
            if not self._encode_plan or self._payload is None or self._dma_enabled:
                raise
            # All scratch users run on this producer stream. No consumer
            # borrows the encoded storage. Reuse it for native weights.
            self._payload = None
            self._scratch_unavailable = True
            self.stats["cache_scratch_oom"] += 1
        return _Buffer(size, self._producer.device)

    def _stage(self, index, *, prefetch=False):
        """On the producer stream, queue a decode unless this exact group is ready."""
        slot = index % self.slots
        target = self._resident.get(index) or self._buffers.get(slot)
        if target is not None and target.index == index:
            if not prefetch:
                self.stats["hits"] += 1
                self.stats["resident_hits" if index in self._resident else "slot_hits"] += 1
            return target

        size = self._sizes[index]
        resident = index in self._resident_plan
        if resident:
            target = self._resident[index] = self._weight_buffer(size)
            self.stats["resident_bytes"] += size
            self.stats["resident_peak"] = max(self.stats["resident_peak"], self.stats["resident_bytes"])
        elif target is None:
            target = self._buffers[slot] = self._weight_buffer(self._slot_sizes[slot])

        block = self._encode_plan.get(index, self.archive.blocks[index])
        new_encoding = fallback = False
        if index in self._encode_plan:
            cached = index in self._cache
            fallback = not self._adaptive_ready(index, block)
            new_encoding = not (cached or fallback)
        if index in self._direct or index in self._split or fallback:
            if target.index is not None:
                self._producer.wait_event(target.event)
            direct = size
            if index in self._split and not fallback:
                from .scale4_cuda import decode_cuda as decode_scales
                direct = block["weight_bytes"]
                if self._payload is None:
                    self._payload = torch.empty(self._packed, device=self._producer.device, dtype=torch.uint8)
                tail = self._payload[:block["size"] - direct]
                self._upload(index, block["size"], resident, destination=target.data[:direct], tail=tail,
                             new_encoding=new_encoding)
                decode_scales(tail, block["layout"][1:], size - direct, target.data[direct:size])
                self.stats["decodes"] += 1
                self.stats["decoded_bytes"] += size - direct
            else:
                self._upload(index, size, resident, destination=target.data, raw_fallback=fallback)
            target.event.record(self._producer)
            target.index = index
            self.stats["direct_uploads"] += 1
            self.stats["direct_bytes"] += direct
            return target
        dma_item = None
        if index in self._windowed:
            # The shared scratch is overwritten in producer order. Do not
            # write the first output tile until the last consumer is done.
            if target.index is not None:
                self._producer.wait_event(target.event)
            _decode_windows(block, self._cache[index], self._payload, target.data)
            if new_encoding:
                self.stats["reads"] += 1
                self.stats["read_bytes"] += size
            else:
                self.stats["host_hits"] += 1
            self.stats["h2d_bytes"] += block["size"]
        elif self.pipeline and index in self._cache:
            self._begin_dma()
        if index in self._successor:
            if any(b.index == index for b in self._ring):
                self.stats["async_hits"] += 1
            self.stats["host_hits"] += 1
            dma_item = self._enqueue(index)
            self._producer.wait_event(dma_item.event)
            payload = dma_item.data[:block["size"]]
            self._enqueue(self._successor[index], exclude=dma_item)
        elif index not in self._windowed:
            payload = self._upload(index, block["size"], resident, new_encoding=new_encoding)
        if index not in self._windowed:
            if target.index is not None:
                self._producer.wait_event(target.event)
            decode_cuda(self.archive.codec, payload, block["layout"], block["nwords"], target.data)
        if dma_item is not None:
            # A repeated read on the producer must precede any DMA overwrite.
            dma_item.event.record(self._producer)
        target.event.record(self._producer)
        target.index = index
        self.stats["decodes"] += 1
        self.stats["decoded_bytes"] += size
        return target

    @contextmanager
    def use(self, index, device):
        """Borrow a flat view. Join any side streams on the caller's stream before exit."""
        if type(index) is not int or not 0 <= index < len(self._sizes):
            raise IndexError("Packed group index out of range")
        device = torch.device(device)
        if device.type != "cuda" or torch.version.hip:
            raise ValueError("RS streaming requires an NVIDIA CUDA device")

        with self._lock:
            if self._active:
                raise RuntimeError("Cannot nest packed weight consumers")
            self._active = True
            try:
                consumer = torch.cuda.current_stream(device)
                # Validate once per sampling request, including a nonzero first
                # group. A completely cached forward needs no filesystem calls.
                # Actual reads still verify the open file before and after I/O.
                if self.pipeline and self._producer is not None and self._recheck:
                    self.archive.check_file()
                    self._recheck = False
                if self._producer is not None and self._producer.device != consumer.device:
                    self._release()
                if self._producer is None:
                    self.archive.check_file()
                    self._recheck = False
                    if self._cache and _available_ram() < self._host_budget + (1 << 30):
                        self._cache.clear()
                        self.stats["host_cache_bytes"] = 0
                        self.stats["cache_encoded_groups"] = 0
                    self._producer = torch.cuda.Stream(device=consumer.device)
                with torch.cuda.stream(self._producer):
                    target = self._stage(index)
                    consumer.wait_event(target.event)
                    if self.slots == 2 and index + 1 < len(self._sizes):
                        self._stage(index + 1, prefetch=True)

                # Guard allocator reuse even if the model is dropped without
                # explicit cleanup. The event below guards in-place reuse.
                target.data.record_stream(consumer)
                self.stats["uses"] += 1
                try:
                    yield target.data[:self._sizes[index]].view(self.archive.dtype)
                finally:
                    target.event.record(consumer)
            except BaseException:
                self._release()
                raise
            finally:
                self._active = False

    def trim_device(self, needed):
        """Return scratch first, then whole groups until the request is met.

        Integer pipelines use one producer without a DMA ring. Keep the
        placement plan so remaining_device_bytes() budgets the next refill.
        """
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot trim while weights are borrowed")
            if needed <= 0:
                return 0
            before = self.device_bytes()
            self.stats["trim_requests"] += 1
            self.stats["trim_requested_bytes"] += int(needed)
            if needed >= before or self._dma_enabled:
                self._release(keep_host=True)
            else:
                # Finish queued writes. Each borrowed slot also carries its
                # last consumer event, possibly on another CUDA stream.
                self._producer.synchronize()
                self._payload = None
                for cache, counter in ((self._buffers, None), (self._gpu_cache, "packed_gpu_bytes"),
                                       (self._resident, "resident_bytes")):
                    while cache and before - self.device_bytes() < needed:
                        index = next(reversed(cache))
                        if cache is not self._gpu_cache:
                            cache[index].event.synchronize()
                        if counter:
                            self.stats[counter] -= (cache[index].numel() if cache is self._gpu_cache
                                                    else self._sizes[index])
                        del cache[index]
                self._recheck = True
            freed = before - self.device_bytes()
            self.stats["trim_freed_bytes"] += freed
            return freed

    def _release(self, keep_host=False):
        try:
            if self._producer is not None:
                self._producer.synchronize()
                if self._dma is not None:
                    self._dma.synchronize()
                for buffer in (*self._buffers.values(), *self._resident.values()):
                    if buffer.index is not None:
                        buffer.event.synchronize()
        finally:
            self._producer = self._payload = None
            self._dma = None
            self._ring.clear()
            self._successor.clear()
            self._windows.clear()
            self._next_window = 0
            self._buffers.clear()
            self._resident.clear()
            self._gpu_cache.clear()
            self.stats["packed_gpu_bytes"] = 0
            self.stats["resident_bytes"] = 0
            if not keep_host:
                self._cache.clear()
                self.stats["host_cache_bytes"] = 0
                self.stats["cache_encoded_groups"] = 0
            self.archive.close()

    def finish(self):
        """Keep the fast path warm only while this patcher remains attached."""
        if not self.pipeline:
            self.close(keep_host=True)
            return
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot finish while weights are borrowed")
            self._encode_skips.clear()
            self._scratch_unavailable = False
            self.archive.close()
            self._recheck = True
            if _available_ram() < self._host_budget + (1 << 30):
                self._release()

    def close(self, *, keep_host=False):
        """Drain outstanding work. A later use() lazily opens a fresh stream."""
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot close a stream while its weights are borrowed")
            self._encode_skips.clear()
            self._scratch_unavailable = False
            self._release(keep_host=keep_host)
