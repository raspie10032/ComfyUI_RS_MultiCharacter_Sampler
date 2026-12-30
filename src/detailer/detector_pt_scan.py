# SPDX-License-Identifier: GPL-3.0-only
"""Detector checkpoint risk indicators from RS PT Safe. No unpickler, dynamic imports or file extraction."""
from __future__ import annotations

import io
import pickletools
import re
import stat
import struct
import zipfile
import zlib

MIB = 1 << 20
MAX_PICKLE = 8 * MIB
MAX_OPS = 500_000
MAX_STREAMS = 64
MAX_FINDINGS = 64
MAX_UNPACK = 16 * MIB
META = {"version", "byteorder", ".format_version", ".storage_alignment", ".data/serialization_id"}
EXEC_EXT = (".exe", ".dll", ".so", ".dylib", ".pyd", ".ps1", ".py", ".pyc", ".sh", ".cmd",
            ".bat", ".js", ".vbs", ".scr", ".jar", ".lnk", ".com", ".msi", ".hta", ".wasm")
GETATTR = {"__builtin__ getattr", "builtins getattr"}
FORWARD = "ultralytics.nn.modules.head Detect"
# Flag *references* to these capabilities, even without a subsequent call. Everything
# outside the separate positive grammar is blocked regardless of these heuristics.
CAPABILITIES = {
    "process": "os posix nt subprocess multiprocessing pty commands _posixsubprocess _winapi",
    "network": "socket _socket ssl http urllib urllib2 requests ftplib smtplib httpx aiohttp webbrowser",
    "filesystem": "shutil pathlib tempfile io _io fileinput glob",
    "dynamic_code": "ctypes _ctypes importlib runpy code codeop marshal types imp pkgutil operator _operator",
    "deserialization": "pickle _pickle cPickle dill cloudpickle joblib shelve yaml",
}
MODULE_RISKS = {name: risk for risk, names in CAPABILITIES.items() for name in names.split()}
BUILTIN_RISKS = {"eval", "exec", "execfile", "compile", "__import__", "open", "input", "breakpoint",
                 "setattr", "delattr", "globals", "locals", "vars", "getattr", "help", "apply"}
LOADERS = {"torch load", "torch.serialization load", "torch.jit load", "torch.storage _load_from_bytes",
           "numpy load", "numpy.lib.npyio load", "builtins __build_class__", "torch.hub load",
           "torch.hub download_url_to_file", "torch.hub load_state_dict_from_url"}
# High-risk evidence takes priority over malformed or unsupported features.
PRIORITY = {"info": 0, "unsupported": 1, "invalid": 2, "incomplete": 3, "suspicious": 4}


class Audit:
    def __init__(self, known):
        self.known = known
        self.level = "info"
        self.findings = []
        self.complete = True
        self.ops = self.streams = self.unpacked = 0
        self.member = None

    def add(self, severity, code, detail="", offset=None):
        record = dict(severity=severity, code=code, member=self.member,
                      offset=offset, detail=detail[:160])
        if severity != "info":
            self.complete = False
        higher = PRIORITY[severity] > PRIORITY[self.level]
        if higher:
            self.level = severity
        if len(self.findings) < MAX_FINDINGS:
            self.findings.append(record)
        elif higher:
            self.findings[-1] = record

    def model_config(self, config, field):
        """Review embedded settings as data. Never evaluate a checkpoint's YAML."""
        if config is None:
            return
        if type(config) is not dict:
            self.add("unsupported", "opaque_model_config", field)
            return
        if "activation" not in config or config["activation"] is None:
            return
        # The installed Ultralytics parser evaluates this string when constructing
        # a model from YAML. Only recognize a few fixed, argument-free layer names.
        value = config["activation"]
        if type(value) is str and re.fullmatch(
                r"(?:torch\.)?nn\.(?:SiLU|ReLU|ReLU6|LeakyReLU|GELU|Hardswish|Identity)\(\)", value):
            self.add("info", "activation_override", field + ": " + value)
        else:
            self.add("suspicious", "unrecognized_activation", field + ".yaml.activation")

    def symbol(self, name, pos):
        if name in GETATTR:
            return
        if name in self.known:
            return
        module, _, attr = name.partition(" ")
        risk = MODULE_RISKS.get(module.partition(".")[0])
        if module in ("builtins", "__builtin__") and attr.partition(".")[0] in BUILTIN_RISKS:
            risk = "dynamic_code"
        if module in ("builtins", "__builtin__") and attr == "open":
            risk = "filesystem"
        if name in LOADERS:
            risk = "nested_loader"
        if risk:
            self.add("suspicious", risk, name, pos)
        else:
            self.add("unsupported", "unknown_global", name, pos)

    def stream(self, stream):
        """Shadow only symbols, short strings and pairs. Other values are opaque.
        Continue gathering indicators even when a symbol is outside our grammar.
        The detector validator separately parses the full supported grammar before any use.
        """
        stack, marks, memo = [], [], {}
        pending = {}
        for op, arg, pos in pickletools.genops(stream):
            self.ops += 1
            if self.ops > MAX_OPS or len(stack) > 50_000 or len(marks) > 256 or len(memo) > 250_000:
                self.add("incomplete", "pickle_limit", offset=pos)
                return False
            code = op.name
            if code == "STOP":
                break
            if code == "MARK":
                marks.append(len(stack))
            elif code == "POP" and marks and len(stack) == marks[-1]:
                marks.pop()
            elif code in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
                memo[len(memo) if code == "MEMOIZE" else arg] = stack[-1] if stack else None
            elif code in ("GET", "BINGET", "LONG_BINGET", "DUP"):
                v = (stack[-1] if stack else None) if code == "DUP" else memo.get(arg)
                if isinstance(v, Ref) and v.name in GETATTR:
                    v = Ref(v.name, pos)
                    pending[pos] = v.name
                stack.append(v)
            elif code in ("GLOBAL", "STACK_GLOBAL", "INST"):
                if code == "STACK_GLOBAL":
                    mod, attr = stack[-2:] if len(stack) >= 2 else (None, None)
                    del stack[-2:]
                    if type(mod) is not str or type(attr) is not str:
                        self.add("suspicious", "unresolved_global", offset=pos)
                        stack.append(None)
                        continue
                    arg = mod + " " + attr
                if code == "INST":
                    del stack[marks.pop() if marks else 0:]
                if len(arg) > 512 or not arg.isprintable() or arg.count(" ") != 1:
                    self.add("suspicious", "ambiguous_global", arg, pos)
                arg = arg[:512]
                self.symbol(arg, pos)
                if arg in GETATTR:
                    pending[pos] = arg
                stack.append(Ref(arg, pos) if code != "INST" else None)
            elif code in ("TUPLE2", "TUPLE"):
                start = max(0, len(stack)-2) if code == "TUPLE2" else (marks.pop() if marks else 0)
                # Do not retain attacker-controlled object graphs.
                alias = (len(stack) == start+2 and isinstance(stack[start], Ref)
                         and stack[start].name == FORWARD and stack[start+1] == "forward")
                del stack[start:]
                stack.append(_ALIAS if alias else None)
            elif code == "REDUCE":
                func, args = stack[-2:] if len(stack) >= 2 else (None, None)
                del stack[-2:]
                if not isinstance(func, Ref):
                    self.add("suspicious", "dynamic_reduce", offset=pos)
                elif func.name in GETATTR:
                    pending.pop(func.at, None)
                    if args is _ALIAS and func.name == "__builtin__ getattr":
                        self.add("info", "yolo_forward_alias", "getattr(Detect, forward)", pos)
                    else:
                        self.add("suspicious", "dynamic_getattr", func.name, pos)
                elif func.name not in self.known:
                    self.add("unsupported", "unknown_reduce", func.name, pos)
                stack.append(None)
            elif code in ("EXT1", "EXT2", "EXT4"):
                self.add("suspicious", "extension_reference", code, pos)
                stack.append(None)
            elif code in ("STRING", "UNICODE", "BINUNICODE", "BINUNICODE8", "SHORT_BINUNICODE",
                          "SHORT_BINSTRING", "BINSTRING"):
                stack.append(arg if type(arg) is str and len(arg) <= 256 else None)
            else:
                if code in ("OBJ", "NEWOBJ_EX", "PERSID", "NEXT_BUFFER", "READONLY_BUFFER"):
                    self.add("unsupported", "indirect_or_external", code, pos)
                if pickletools.markobject in op.stack_before:
                    start = marks.pop() if marks else 0
                    n = op.stack_before.index(pickletools.markobject)
                    del stack[max(0, start-n):]
                elif op.stack_before:
                    del stack[-len(op.stack_before):]
                stack.extend([None] * len(op.stack_after))
        if pending:
            self.add("suspicious", "unverified_getattr", offset=min(pending))
        return True

    def pickle(self, raw, *, standalone=False):
        stream = io.BytesIO(raw)
        while stream.tell() < len(raw):
            start = stream.tell()
            if start and not standalone:
                self.add("suspicious", "trailing_pickle_data", offset=start)
            if self.streams >= MAX_STREAMS or self.ops >= MAX_OPS:
                self.add("incomplete", "pickle_limit", offset=start)
                return
            self.streams += 1
            try:
                if not self.stream(stream):
                    return
            except (ValueError, OverflowError, IndexError, UnicodeError, struct.error, EOFError) as exc:
                self.add("unsupported" if standalone else "invalid", "unparsed_pickle",
                         type(exc).__name__, stream.tell())
                return

    def layout(self, data, z, entries):
        """Check the local ZIP records against the directory before trusting either view."""
        cursor = 0
        for entry in sorted(entries, key=lambda item: item.header_offset):
            self.member = entry.orig_filename[:240]
            off = entry.header_offset
            if off < 0 or off + 30 > z.start_dir or data[off:off+4] != b"PK\x03\x04":
                self.add("invalid", "local_record")
                return
            if off != cursor:
                self.add("suspicious", "unindexed_data" if off > cursor else "overlap", offset=off)
            flags, method, _, _, crc, size, raw_size, n, m = struct.unpack_from("<HHHHIIIHH", data, off+6)
            name = data[off+30:off+30+n]
            encoding = "utf-8" if entry.flag_bits & 0x800 else "cp437"
            if (flags != entry.flag_bits or method != entry.compress_type
                    or name != entry.orig_filename.encode(encoding)):
                self.add("suspicious", "conflicting_header", offset=off)
            extra = data[off+30+n:off+30+n+m]
            # torch.save aligns tensor data with a single FB record padded with Z.
            if (entry.extra or entry.comment or (m and (m < 4 or extra[:2] != b"FB"
                    or int.from_bytes(extra[2:4], "little") != m-4 or extra[4:].strip(b"Z")))):
                self.add("unsupported", "nonstandard_zip_metadata", offset=off)
            cursor = off + 30 + n + m + entry.compress_size
            expected = (entry.CRC, entry.compress_size, entry.file_size)
            if flags & 8:
                if data[cursor:cursor+4] == b"PK\x07\x08":
                    cursor += 4
                if cursor + 12 > z.start_dir or struct.unpack_from("<III", data, cursor) != expected:
                    self.add("invalid", "descriptor_mismatch", offset=cursor)
                cursor += 12
            if (crc, size, raw_size) != expected and not (flags & 8 and crc == size == raw_size == 0):
                self.add("invalid", "local_size_or_crc", offset=off)
        self.member = None
        if cursor != z.start_dir:
            self.add("suspicious", "unindexed_data" if cursor < z.start_dir else "overlap", offset=cursor)

    def archive(self, data, check_directory):
        """Only inspect bounded, in-memory records. Strict ZIP and tensor checks follow."""
        if not data.startswith(b"PK\x03\x04"):
            if data.startswith(b"PK"):
                self.add("invalid", "invalid_zip")
                return
            if executable(data):
                self.add("suspicious", "executable_file")
            self.add("unsupported", "not_torch_zip")
            if data.startswith(b"\x80") or data[:1] in (b"c", b"(", b"i", b"}", b"]"):
                self.pickle(data[:MAX_PICKLE], standalone=True)
                if len(data) > MAX_PICKLE:
                    self.add("incomplete", "metadata_limit")
            return
        try:
            count = check_directory(data)
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                entries = z.infolist()
                if len(entries) != count:
                    self.add("invalid", "directory_count")
                    return
                self.layout(data, z, entries)
                seen = set()
                root = entries[0].filename.partition("/")[0]
                for info in entries:
                    self.member = info.orig_filename[:240]
                    name = info.filename
                    parent, _, key = name.partition("/")
                    if name in seen:
                        self.add("suspicious", "duplicate_member")
                    seen.add(name)
                    if (name != info.orig_filename or "\\" in name or not name.isprintable()
                            or stat.S_ISLNK(info.external_attr >> 16) or re.match("^[A-Za-z]:", name)
                            or any(p in ("", ".", "..") for p in name.split("/"))):
                        self.add("suspicious", "unsafe_path")
                    if parent != root:
                        self.add("suspicious", "multiple_roots")
                    try:
                        self.entry(z, info, key)
                    except (zipfile.BadZipFile, ValueError, RuntimeError, EOFError, zlib.error, struct.error) as exc:
                        self.add("invalid", "unreadable_member", type(exc).__name__)
                self.member = None
                if not any(n.endswith("/data.pkl") for n in seen):
                    self.add("invalid", "missing_pickle")
        except (ValueError, zipfile.BadZipFile, EOFError, struct.error, NotImplementedError) as exc:
            self.add("invalid", "invalid_zip", str(exc))

    def entry(self, z, info, key):
        name = info.filename.lower()
        is_pickle = name.endswith((".pkl", ".pickle", ".pt", ".pth"))
        is_storage = re.fullmatch(r"data/[0-9]{1,10}", key)
        if key != "data.pkl" and key not in META and not is_storage:
            if name.endswith(EXEC_EXT):
                self.add("suspicious", "executable_member")
            elif is_pickle:
                self.add("suspicious", "additional_pickle")
            else:
                self.add("unsupported", "extra_member")
        if info.flag_bits & 1:
            self.add("suspicious", "encrypted_member")
            self.complete = False
            return
        if info.compress_type != zipfile.ZIP_STORED:
            self.add("unsupported", "compressed_member")
            if info.compress_type != zipfile.ZIP_DEFLATED:
                return
        elif info.file_size != info.compress_size:
            self.add("invalid", "stored_size")
            return
        if is_storage:
            return  # Binary weights are checked by CRC and storage descriptors, never executed.
        if info.file_size > MAX_PICKLE or self.unpacked + info.file_size > MAX_UNPACK:
            self.add("incomplete", "metadata_limit")
            return
        self.unpacked += info.file_size
        # Limit both compressed input and the bytes returned by the decompressor.
        if info.compress_size > MAX_UNPACK:
            self.add("incomplete", "compressed_size_limit")
            return
        with z.open(info) as fp:  # Read each ZipInfo, not a last-wins name lookup.
            raw = fp.read(info.file_size + 1)
        if len(raw) != info.file_size:
            self.add("invalid", "short_member")
            return
        if executable(raw):
            self.add("suspicious", "executable_content")
        if is_pickle or raw.startswith(b"\x80"):
            if not is_pickle:
                self.add("suspicious", "embedded_pickle")
            self.pickle(raw)
        elif key in META and key not in ("version", "byteorder") and not re.fullmatch(rb"[0-9]{1,128}\n?", raw):
            self.add("invalid", "metadata_format")


class Ref:
    __slots__ = ("name", "at")

    def __init__(self, name, at):
        self.name, self.at = name, at


_ALIAS = object()


def executable(data):
    return data.startswith((b"MZ", b"\x7fELF", b"#!", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"))
