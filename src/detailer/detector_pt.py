# SPDX-License-Identifier: GPL-3.0-only
"""Static YOLO detector validation adapted from RS PT Safe. Never import checkpoint globals."""
from __future__ import annotations

from dataclasses import dataclass
import io
import pickletools
import re
import stat
import struct
import zipfile

from .detector_pt_scan import Audit, MAX_PICKLE, MAX_OPS

MiB = 1 << 20
LIMIT = 512 * MiB
MAX_KEYS = 16384
DTYPES = {
    "Double": ("F64", 8), "Float": ("F32", 4), "Half": ("F16", 2),
    "BFloat16": ("BF16", 2), "Long": ("I64", 8), "Int": ("I32", 4),
    "Short": ("I16", 2), "Char": ("I8", 1), "Byte": ("U8", 1), "Bool": ("BOOL", 1),
}
STORAGE = {"torch " + k + "Storage": v for k, v in DTYPES.items()}
TENSOR = "torch._utils _rebuild_tensor_v2"
PARAM = "torch._utils _rebuild_parameter"
ORDERED = "collections OrderedDict"
COMMON = {TENSOR, PARAM, ORDERED, *STORAGE}
# Only identifiers. None of these names are resolved into Python objects.
MODULES = {
    prefix + " " + name for prefix, names in {
        "torch.nn.modules.activation": "SiLU",
        "torch.nn.modules.batchnorm": "BatchNorm2d",
        "torch.nn.modules.container": "Sequential ModuleList",
        "torch.nn.modules.conv": "Conv2d ConvTranspose2d",
        "torch.nn.modules.linear": "Identity",
        "torch.nn.modules.loss": "BCEWithLogitsLoss",
        "torch.nn.modules.pooling": "MaxPool2d",
        "torch.nn.modules.upsampling": "Upsample",
        # YOLOv8.0.61 stored these identifiers before the modules were split.
        "ultralytics.nn.modules": "Conv C2f Bottleneck SPPF Concat Detect DFL",
        "ultralytics.yolo.utils": "IterableSimpleNamespace",
        "ultralytics.nn.modules.block": "Attention Bottleneck C2PSA C2f C3k C3k2 DFL PSABlock Proto SPPF",
        "ultralytics.nn.modules.conv": "Concat Conv DWConv",
        "ultralytics.nn.modules.head": "Detect Segment",
        "ultralytics.nn.tasks": "DetectionModel SegmentationModel",
        "ultralytics.utils": "IterableSimpleNamespace",
        "ultralytics.utils.loss": "BboxLoss v8SegmentationLoss v8DetectionLoss",
        "ultralytics.utils.tal": "TaskAlignedAssigner",
    }.items() for name in names.split()
}
YOLO = MODULES | {"__builtin__ set", "__builtin__ getattr", "torch Size", "torch device"}


# Older Ultralytics metadata identifiers.
LEGACY_INSPECTION = {"ultralytics.yolo.utils.loss v8DetectionLoss",
                     "ultralytics.yolo.utils.loss BboxLoss",
                     "ultralytics.yolo.utils.tal TaskAlignedAssigner"}


class Refused(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Refused(message)


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str


@dataclass(slots=True, eq=False)
class Record:
    kind: str
    fields: dict | None = None


@dataclass(frozen=True, slots=True)
class Storage:
    key: str
    dtype: str
    width: int
    count: int


@dataclass(frozen=True, slots=True)
class Tensor:
    storage: Storage
    shape: tuple
    start: int
    size: int
    contiguous: bool


def storage_ref(args):
    check(type(args) is tuple and len(args) == 5, "invalid storage record")
    tag, symbol, key, location, count = args
    check(tag == "storage" and isinstance(symbol, Symbol) and symbol.name in STORAGE, "unknown storage")
    check(type(key) is str and re.fullmatch(r"[0-9]{1,10}", key), "invalid storage id")
    check(type(location) is str and len(location) <= 64, "invalid device label")
    dtype, width = STORAGE[symbol.name]
    check(type(count) is int and 0 <= count <= LIMIT // width, "invalid storage size")
    return Storage(key, dtype, width, count)


def tensor_ref(args):
    check(len(args) == 6, "unsupported tensor metadata")
    st, offset, shape, stride, grad, hooks = args
    check(isinstance(st, Storage) and type(offset) is int and 0 <= offset <= st.count, "bad storage offset")
    check(type(grad) is bool and type(hooks) is dict and not hooks, "tensor hooks unsupported")
    check(type(shape) is tuple and type(stride) is tuple and len(shape) == len(stride) <= 16, "bad rank")
    n, span, contiguous = 1, 1, True
    for dim, step in reversed(tuple(zip(shape, stride))):
        check(type(dim) is int and 0 <= dim <= LIMIT and type(step) is int and step >= 0, "bad dimension")
        contiguous &= dim <= 1 or step == n
        span += max(0, dim - 1) * step
        n *= dim
        check(n <= LIMIT, "oversized tensor")
    check(offset + (span if n else 0) <= st.count, "tensor exceeds storage")
    return Tensor(st, shape, offset * st.width, n * st.width, contiguous or not n)


def describe(symbol, args):
    """Map a few exact metadata patterns to inert data. Never call a stream operand."""
    check(isinstance(symbol, Symbol) and type(args) is tuple, "invalid REDUCE operands")
    name = symbol.name
    if name == ORDERED and not args:
        return {}
    if name in ("ultralytics.utils IterableSimpleNamespace", "ultralytics.yolo.utils IterableSimpleNamespace") and not args:
        return Record(name)
    if name == TENSOR:
        return tensor_ref(args)
    if name == PARAM:
        check(len(args) == 3 and isinstance(args[0], Tensor) and type(args[1]) is bool
              and type(args[2]) is dict and not args[2], "bad parameter")
        return args[0]
    if name == "__builtin__ set" and len(args) == 1 and type(args[0]) is list:
        return args[0]
    if name == "__builtin__ getattr" and args == (Symbol("ultralytics.nn.modules.head Detect"), "forward"):
        return None  # historical Segment.detect alias, deliberately not resolved
    if name == "torch Size":
        check(len(args) == 1 and type(args[0]) is tuple and len(args[0]) <= 16
              and all(type(n) is int and 0 <= n <= LIMIT for n in args[0]), "unsupported cached size")
        return None
    if name == "torch device":
        check(1 <= len(args) <= 2 and type(args[0]) is str and args[0] in ("cpu", "cuda", "mps", "xpu")
              and (len(args) == 1 or (type(args[1]) is int and 0 <= args[1] <= 255)),
              "unsupported cached device")
        return None
    raise Refused("unsupported REDUCE: " + name[:100])


def put(mapping, items):
    check(type(mapping) is dict and not len(items) % 2, "bad dictionary")
    for i in range(0, len(items), 2):
        key = items[i]
        check(type(key) in (str, int) and key not in mapping, "duplicate or invalid key")
        mapping[key] = items[i + 1]


def parse(raw, stores):
    """Recognize a bounded subset of pickle's *data* grammar, without an unpickler."""
    stack, marks, memo = [], [], {}
    modules = MODULES | LEGACY_INSPECTION
    allowed = COMMON | YOLO | modules
    stream = io.BytesIO(raw)
    primitives = {"BININT", "BININT1", "BININT2", "BINFLOAT", "BINUNICODE", "SHORT_BINUNICODE", "LONG1"}
    for i, (op, arg, pos) in enumerate(pickletools.genops(stream)):
        code = op.name
        check(i < MAX_OPS and len(stack) <= 50_000 and len(marks) <= 256, "pickle resource limit")
        if i == 0:
            check(code == "PROTO" and 2 <= arg <= 5, "need protocol 2–5")
        elif code == "FRAME":
            check(0 <= arg <= len(raw) - stream.tell(), "bad frame size")
        elif code == "STOP":
            check(len(stack) == 1 and not marks and pos + 1 == len(raw), "ambiguous end of data.pkl")
            return stack[0]
        elif code in primitives:
            check(type(arg) is not str or len(arg) <= 65536, "text too long")
            stack.append(arg)
        elif code in ("NONE", "NEWTRUE", "NEWFALSE"):
            stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[code])
        elif code == "EMPTY_TUPLE":
            stack.append(())
        elif code == "EMPTY_DICT":
            stack.append({})
        elif code == "EMPTY_LIST":
            stack.append([])
        elif code == "MARK":
            marks.append(len(stack))
        elif code in ("APPENDS", "TUPLE", "SETITEMS"):
            start = marks.pop()
            check(start <= len(stack), "bad MARK")
            items = stack[start:]
            del stack[start:]
            if code == "TUPLE":
                stack.append(tuple(items))
            elif code == "APPENDS":
                check(type(stack[-1]) is list, "bad list")
                stack[-1].extend(items)
            else:
                put(stack[-1], items)
        elif code == "APPEND":
            item = stack.pop()
            check(type(stack[-1]) is list, "bad list")
            stack[-1].append(item)
        elif code == "SETITEM":
            value, key = stack.pop(), stack.pop()
            put(stack[-1], (key, value))
        elif code in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(code[-1])
            check(len(stack) >= n, "short tuple")
            stack[-n:] = [tuple(stack[-n:])]
        elif code in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            slot = len(memo) if code == "MEMOIZE" else arg
            check(slot not in memo and slot < 250_000, "invalid memo")
            memo[slot] = stack[-1]
        elif code in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif code in ("GLOBAL", "STACK_GLOBAL"):
            if code == "STACK_GLOBAL":
                name, group = stack.pop(), stack.pop()
                check(type(name) is str and type(group) is str, "bad symbol")
                check(len(group) + len(name) <= 512, "long symbol")
                arg = group + " " + name
            check(arg in allowed, f"unapproved symbol {arg[:120]!r}")
            stack.append(Symbol(arg))
        elif code == "BINPERSID":
            st = stack[-1] = storage_ref(stack[-1])
            check(stores.setdefault(st.key, st) == st, "inconsistent storage references")
        elif code == "REDUCE":
            args = stack.pop()
            stack[-1] = describe(stack[-1], args)
        elif code == "NEWOBJ":
            args, symbol = stack.pop(), stack.pop()
            check(isinstance(symbol, Symbol) and symbol.name in modules and args == (), "bad module record")
            stack.append(Record(symbol.name))
        elif code == "BUILD":
            state = stack.pop()
            dest = stack[-1]
            check(type(state) is dict, "invalid object state")
            if isinstance(dest, Record) and dest.fields is None:
                dest.fields = state
            else:
                check(type(dest) is dict and set(state) == {"_metadata"}, "unsupported BUILD")
        else:
            raise Refused("unsupported pickle instruction " + code)
    raise Refused("missing STOP")


def flatten(module, out, prefix="", seen=None, depth=0):
    if seen is None:
        seen = set()
    check(depth <= 128 and len(seen) <= MAX_KEYS and len(prefix) <= 1024, "nested module limit")
    check(isinstance(module, Record) and module.fields is not None and id(module) not in seen,
          "missing or aliased module")
    if module.kind == "torch.nn.modules.activation SiLU" and not any(
            module.fields[k] for k in ("_modules", "_parameters", "_buffers")):
        return
    seen.add(id(module))
    data = module.fields
    for field in ("_parameters", "_buffers"):
        for key, value in data[field].items():
            if value is None or (field == "_buffers" and key in data.get("_non_persistent_buffers_set", [])):
                continue
            check(len(out) < MAX_KEYS and type(key) is str and len(key) <= 1024, "parameter limit")
            check(prefix + key not in out, "duplicate parameter")
            out[prefix + key] = value
    for key, child in data["_modules"].items():
        if child is not None:
            check(type(key) is str and len(key) <= 1024, "invalid module name")
            flatten(child, out, prefix + key + ".", seen, depth+1)


def directory(data):
    """Bound the ZIP directory before constructing ZipInfo objects."""
    check(data.startswith(b"PK\x03\x04") and data[-22:-18] == b"PK\x05\x06"
          and data[-2:] == b"\0\0", "not a supported torch ZIP")
    _, disk, cd_disk, local_count, count, cd_size, cd_start, _ = struct.unpack_from("<4s4H2IH", data, -22)
    check(disk == cd_disk == 0 and 0 < count == local_count <= MAX_KEYS + 16
          and cd_size <= 4 * MiB, "bad or oversized ZIP directory")
    if data[-42:-38] == b"PK\x06\x07":
        check(data[-98:-94] == b"PK\x06\x06" and cd_start + cd_size == len(data) - 98
              and struct.unpack_from("<4Q", data, -74) == (count, count, cd_size, cd_start),
              "inconsistent ZIP64 directory")
    else:
        check(cd_start + cd_size == len(data) - 22, "inconsistent ZIP directory")
    return count


def members(data):
    """Accept uncompressed PyTorch ZIP members only. No filesystem extraction."""
    count = directory(data)
    result = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
        check(len(entries) == count and sum(info.file_size for info in entries) <= len(data), "ZIP size mismatch")
        folder = entries[0].filename.partition("/")[0]
        check(folder not in ("", ".", "..") and folder.isprintable() and "\\" not in folder, "bad ZIP root")
        for info in entries:
            name = info.filename
            check(info.orig_filename == name and name.startswith(folder + "/")
                  and info.compress_type == zipfile.ZIP_STORED and info.compress_size == info.file_size
                  and not (info.flag_bits & ~0x808) and not stat.S_ISLNK(info.external_attr >> 16),
                  "unsupported ZIP member")
            key = name[len(folder) + 1:]
            check(key not in result, "duplicate ZIP member")
            if key == "data.pkl":
                check(info.file_size <= MAX_PICKLE, "pickle metadata too large")
            elif not re.fullmatch(r"data/[0-9]{1,10}", key):
                check(key in ("byteorder", "version", ".format_version", ".storage_alignment",
                              ".data/serialization_id") and info.file_size <= 128, "unexpected ZIP member")
            if key.startswith("data/"):
                # Stream through the CRC without retaining a second copy of the weights.
                with z.open(info) as stream:
                    while stream.read(MiB):
                        pass
                result[key] = info.file_size
            else:
                result[key] = z.read(info)
    check(result.get("byteorder", b"little") == b"little", "only little-endian storage supported")
    check(result.get("version", b"").strip() == b"3", "unsupported torch archive version")
    check("data.pkl" in result, "missing data.pkl")
    return result


def validate_yolo(data, audit):
    archive = members(data)
    stores = {}
    root = parse(archive.pop("data.pkl"), stores)
    check(type(root) is dict, "expected a YOLO dictionary")
    for field in ("model", "ema"):
        model = root.get(field)
        if isinstance(model, Record) and type(model.fields) is dict:
            audit.model_config(model.fields.get("yaml"), field)
    model = root.get("ema") or root.get("model")
    check(isinstance(model, Record) and model.kind in (
        "ultralytics.nn.tasks DetectionModel", "ultralytics.nn.tasks SegmentationModel"), "unsupported model")
    weights = {}
    flatten(model, weights)
    check(0 < len(weights) <= MAX_KEYS, "invalid tensor count")
    for name, tensor in weights.items():
        check(0 < len(name) <= 1024 and name.isprintable(), "bad tensor name")
        check(isinstance(tensor, Tensor) and tensor.contiguous, "unsupported tensor")
    check(sum(t.size for t in weights.values()) <= LIMIT, "tensor size limit")
    check({"data/" + key for key in stores} == {key for key in archive if key.startswith("data/")},
          "unreferenced or missing storage")
    for key, store in stores.items():
        check(archive["data/" + key] == store.width * store.count, "truncated storage")


def scan_detector(data):
    """Require both the risk scan and the restricted YOLO grammar to finish."""
    check(0 < len(data) <= LIMIT, "expected a detector up to 512 MiB")
    audit = Audit(COMMON | YOLO | LEGACY_INSPECTION)
    try:
        audit.archive(data, directory)
        if audit.complete:
            validate_yolo(data, audit)
    except Refused as error:
        audit.add("unsupported", "detector_structure", str(error))
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError,
            RecursionError, struct.error, EOFError, zipfile.BadZipFile) as error:
        audit.add("invalid", "detector_structure", type(error).__name__)
    if not audit.complete or audit.level != "info":
        issue = next(f for f in audit.findings if f["severity"] == audit.level)
        where = f" at offset {issue['offset']}" if issue["offset"] is not None else ""
        raise Refused(f"{audit.level}: {issue['code']}{where} {issue['detail']!r}")
