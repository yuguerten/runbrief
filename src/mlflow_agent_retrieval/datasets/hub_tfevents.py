"""Dependency-free reader for TensorBoard event files (``events.out.tfevents.*``).

Downloaded event files are untrusted input, so instead of pulling in TensorFlow or
TensorBoard we decode the two formats by hand:

* TFRecord framing: ``uint64 length | uint32 crc | data | uint32 crc`` (CRCs are not checked;
  a truncated tail, common in files uploaded mid-training, just ends the stream).
* The few protobuf fields we need from ``tensorflow.Event`` / ``Summary`` / ``TensorProto``.

Both scalar encodings are supported: the legacy ``simple_value`` (PyTorch ``SummaryWriter``,
which the HF Trainer uses) and TF2-style scalar tensors (Keras, JAX, CleanRL's newer runs).
Text summaries (the HF Trainer logs ``args`` as JSON) are returned too. Images, histograms
and audio are skipped.

``encode_event`` builds tiny event files for tests.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

# TensorProto dtypes we can turn into a scalar
_DT_FLOAT, _DT_DOUBLE, _DT_INT32, _DT_STRING, _DT_INT64, _DT_BOOL, _DT_HALF = 1, 2, 3, 7, 9, 10, 19
_CONTENT_FMT = {_DT_FLOAT: "<f", _DT_DOUBLE: "<d", _DT_INT32: "<i", _DT_INT64: "<q", _DT_HALF: "<e"}


@dataclass
class EventLog:
    """Everything we keep from one or more event files."""
    # tag -> {step: (wall_time_s, value)}
    scalars: dict[str, dict[int, tuple[float, float]]] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    wall_min: float | None = None
    wall_max: float | None = None
    n_records: int = 0
    truncated: bool = False

    def add(self, tag: str, step: int, wall: float, value: float) -> None:
        """Latest wall time wins for a repeated (tag, step): resumed runs re-log steps."""
        d = self.scalars.setdefault(tag, {})
        old = d.get(step)
        if old is None or wall >= old[0]:
            d[step] = (wall, value)

    def see_wall(self, wall: float) -> None:
        if wall and wall > 0:
            self.wall_min = wall if self.wall_min is None else min(self.wall_min, wall)
            self.wall_max = wall if self.wall_max is None else max(self.wall_max, wall)

    def merge(self, other: "EventLog") -> None:
        for tag, d in other.scalars.items():
            for step, (wall, v) in d.items():
                self.add(tag, step, wall, v)
        for k, v in other.texts.items():
            self.texts.setdefault(k, v)
        for w in (other.wall_min, other.wall_max):
            if w is not None:
                self.see_wall(w)
        self.n_records += other.n_records
        self.truncated |= other.truncated


# ----------------------------------------------------------------------------- protobuf wire


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        if i >= len(buf):
            raise ValueError("truncated varint")
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def _fields(buf: bytes):
    """Yield (field_number, wire_type, value); value is int for varint/fixed, bytes for len."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        if i > n:
            raise ValueError("truncated field")
        yield fno, wt, v


def _signed64(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _packed(v, wt: int, fmt: str) -> list:
    if wt == 2:  # packed
        size = struct.calcsize(fmt)
        return [struct.unpack_from(fmt, v, k)[0] for k in range(0, len(v) - len(v) % size, size)]
    if isinstance(v, bytes):
        return [struct.unpack(fmt, v)[0]]
    return [v]


def _packed_varints(v, wt: int) -> list[int]:
    if wt != 2:
        return [_signed64(v)]
    out, i = [], 0
    while i < len(v):
        x, i = _varint(v, i)
        out.append(_signed64(x))
    return out


def _tensor(buf: bytes) -> tuple[float | None, str | None]:
    """Return (scalar, text) from a TensorProto; at most the first element."""
    dtype, content = None, None
    vals: list = []
    strings: list[bytes] = []
    for fno, wt, v in _fields(buf):
        if fno == 1:
            dtype = v
        elif fno == 4:
            content = v
        elif fno == 5:
            vals += _packed(v, wt, "<f")
        elif fno == 6:
            vals += _packed(v, wt, "<d")
        elif fno in (7, 10, 11):
            vals += _packed_varints(v, wt)
        elif fno == 13:  # half_val: float16 bit patterns stored as int32
            vals += [struct.unpack("<e", struct.pack("<H", x & 0xFFFF))[0] for x in _packed_varints(v, wt)]
        elif fno == 8:
            strings.append(v)
    if dtype == _DT_STRING:
        return None, (strings[0].decode("utf-8", "replace") if strings else "")
    if vals:
        return float(vals[0]), None
    if content and dtype in _CONTENT_FMT:
        fmt = _CONTENT_FMT[dtype]
        if len(content) >= struct.calcsize(fmt):
            return float(struct.unpack_from(fmt, content)[0]), None
    return None, None


def _plugin_name(meta: bytes) -> str | None:
    for fno, wt, v in _fields(meta):
        if fno == 1 and wt == 2:  # plugin_data
            for f2, w2, v2 in _fields(v):
                if f2 == 1 and w2 == 2:
                    return v2.decode("utf-8", "replace")
    return None


def _summary_values(buf: bytes):
    for fno, wt, v in _fields(buf):
        if fno == 1 and wt == 2:
            yield v


def _read_value(vbuf: bytes):
    """(tag, simple_value, tensor_bytes, plugin_name, has_other) from a Summary.Value."""
    tag, simple, tensor, plugin, other = None, None, None, None, False
    for fno, wt, v in _fields(vbuf):
        if fno == 1 and wt == 2:
            tag = v.decode("utf-8", "replace")
        elif fno == 2 and wt == 5:
            simple = struct.unpack("<f", v)[0]
        elif fno == 8 and wt == 2:
            tensor = v
        elif fno == 9 and wt == 2:
            plugin = _plugin_name(v)
        elif fno in (3, 4, 5, 6):
            other = True
    return tag, simple, tensor, plugin, other


# ----------------------------------------------------------------------------- files


def _records(data: bytes):
    """Yield (record_bytes, truncated_flag) from TFRecord framing."""
    i, n = 0, len(data)
    while i + 12 <= n:
        (ln,) = struct.unpack_from("<Q", data, i)
        start = i + 12
        if start + ln + 4 > n:
            yield None, True
            return
        yield data[start:start + ln], False
        i = start + ln + 4
    if i != n:
        yield None, True


def read_event_bytes(data: bytes) -> EventLog:
    log = EventLog()
    plugins: dict[str, str | None] = {}  # metadata only appears on a tag's first value in a file
    for rec, trunc in _records(data):
        if trunc:
            log.truncated = True
            break
        log.n_records += 1
        wall, step, summary = 0.0, 0, None
        try:
            for fno, wt, v in _fields(rec):
                if fno == 1 and wt == 1:
                    wall = struct.unpack("<d", v)[0]
                elif fno == 2 and wt == 0:
                    step = _signed64(v)
                elif fno == 5 and wt == 2:
                    summary = v
        except ValueError:
            log.truncated = True
            break
        log.see_wall(wall)
        if summary is None:
            continue
        try:
            for vbuf in _summary_values(summary):
                tag, simple, tensor, plugin, other = _read_value(vbuf)
                if tag is None:
                    continue
                if plugin is not None:
                    plugins[tag] = plugin
                plugin = plugins.get(tag)
                if simple is not None:
                    log.add(tag, step, wall, float(simple))
                elif tensor is not None and plugin in (None, "scalars", "text"):
                    x, text = _tensor(tensor)
                    if text is not None:
                        if plugin == "text" or plugin is None:
                            log.texts.setdefault(tag, text)
                    elif x is not None and plugin != "text":
                        log.add(tag, step, wall, x)
        except (ValueError, struct.error):
            continue  # a malformed value: skip that summary, keep reading
    return log


def read_event_file(path: str | Path) -> EventLog:
    return read_event_bytes(Path(path).read_bytes())


def read_event_files(paths) -> EventLog:
    log = EventLog()
    for p in paths:
        log.merge(read_event_file(p))
    return log


def is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


# ----------------------------------------------------------------------------- writing (tests)


def _enc_varint(x: int) -> bytes:
    if x < 0:
        x += 1 << 64
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_field(fno: int, wt: int, payload) -> bytes:
    key = _enc_varint((fno << 3) | wt)
    if wt == 2:
        return key + _enc_varint(len(payload)) + payload
    if wt == 0:
        return key + _enc_varint(payload)
    return key + payload


def encode_event(wall: float, step: int, scalars: dict[str, float] | None = None,
                 texts: dict[str, str] | None = None, tensor_scalars: dict[str, float] | None = None) -> bytes:
    """One Event record (TFRecord framed, zero CRCs) with simple_value / tensor / text values."""
    values = b""
    for tag, v in (scalars or {}).items():
        values += _enc_field(1, 2, _enc_field(1, 2, tag.encode()) + _enc_field(2, 5, struct.pack("<f", v)))
    for tag, v in (tensor_scalars or {}).items():
        meta = _enc_field(1, 2, _enc_field(1, 2, b"scalars"))
        tensor = _enc_field(1, 0, _DT_FLOAT) + _enc_field(4, 2, struct.pack("<f", v))
        values += _enc_field(1, 2, _enc_field(1, 2, tag.encode()) + _enc_field(9, 2, meta) + _enc_field(8, 2, tensor))
    for tag, s in (texts or {}).items():
        meta = _enc_field(1, 2, _enc_field(1, 2, b"text"))
        tensor = _enc_field(1, 0, _DT_STRING) + _enc_field(8, 2, s.encode())
        values += _enc_field(1, 2, _enc_field(1, 2, tag.encode()) + _enc_field(9, 2, meta) + _enc_field(8, 2, tensor))
    ev = _enc_field(1, 1, struct.pack("<d", wall)) + _enc_field(2, 0, step)
    if values:
        ev += _enc_field(5, 2, values)
    return struct.pack("<Q", len(ev)) + b"\0\0\0\0" + ev + b"\0\0\0\0"
