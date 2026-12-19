"""Append-only session spools with immutable, bounded-memory export views."""

from __future__ import annotations

import tempfile
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from struct import Struct
from threading import Lock
from typing import BinaryIO, Generic, NamedTuple, TypeVar, overload
from weakref import finalize


class Event(NamedTuple):
    source: str
    timestamp_sample: int
    channel_index: int
    unit_or_spike_id: int
    template_channel_index: int | None
    u0_reason: str = ""


class PendingEvent(NamedTuple):
    clock_id: int | None
    timestamp_sample: int
    channel_index: int
    spike_id: int
    reason: str


_Row = TypeVar("_Row", Event, PendingEvent)
_CHUNK = 4096
# 类型、采样时刻、通道、标签、模板通道或时钟段。-1 表示未定。
_RECORD = Struct("<BqiiiB")
_REASONS = (
    "", "学习中", "置信度低", "模板不匹配", "未校准", "仅检峰", "距离过大",
    "无有效组", "特征维度不符", "算法未说明",
)
_KINDS = (
    "rhx", "local", "时钟归属不明", "已封存或早于本段", "结束时未匹配波形", "等待波形",
    "阈值写入过渡",
)


class _File:
    """Share the file, but never its cursor, between writes and independent exports."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._stream: BinaryIO | None = None
        self.error: Exception | None = None

    def write(self, rows: list[Event] | list[PendingEvent]) -> None:
        """Encode and persist one chunk on the sole writer thread."""
        if self.error is not None:
            raise self.error
        try:
            pack = _RECORD.pack
            data = bytearray()
            for row in rows:
                if isinstance(row, Event):
                    key, t, ch, uid, extra, reason = row
                else:
                    extra, t, ch, uid, key = row
                    reason = ""
                data.extend(pack(
                    _KINDS.index(key), t, ch, uid, -1 if extra is None else extra,
                    _REASONS.index(reason),
                ))
            with self._lock:
                if self._stream is None:
                    self._stream = tempfile.TemporaryFile()
                    finalize(self, self._stream.close)
                self._stream.seek(0, 2)
                if self._stream.write(data) != len(data):
                    raise OSError("事件历史文件写入不完整")
                self._stream.flush()
        except Exception as exc:
            self.error = exc
            raise

    def read(self, start: int, n: int) -> Iterator[Event | PendingEvent]:
        """Release the cursor before decoding rows or calling the CSV writer."""
        with self._lock:
            assert self._stream is not None
            self._stream.seek(start * _RECORD.size)
            data = self._stream.read(n * _RECORD.size)
        if len(data) != n * _RECORD.size:
            raise OSError("事件历史文件读取不完整")
        for code, t, ch, uid, value, reason in _RECORD.iter_unpack(data):
            extra = None if value < 0 else value
            if code < 2:
                yield Event(_KINDS[code], t, ch, uid, extra, _REASONS[reason])
            else:
                yield PendingEvent(extra, t, ch, uid, _KINDS[code])


@dataclass(frozen=True)
class HistoryView(Sequence[_Row]):
    """Read only the range committed at confirmation, even after reconnecting."""

    _file: _File
    _start: int
    _stop: int
    _ready: Future[None] | None
    _tail: tuple[_Row, ...]
    _extra: tuple[Sequence[_Row], ...]

    def __len__(self) -> int:
        return self._stop - self._start + len(self._tail) + sum(map(len, self._extra))

    def __iter__(self) -> Iterator[_Row]:
        if self._ready is not None:
            self._ready.result()
        for pos in range(self._start, self._stop, _CHUNK):
            yield from self._file.read(pos, min(_CHUNK, self._stop - pos))
        yield from self._tail
        for batch in self._extra:
            yield from batch

    @overload
    def __getitem__(self, index: int) -> _Row: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[_Row, ...]: ...

    def __getitem__(self, index: int | slice) -> _Row | tuple[_Row, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = self._start + index
        if pos >= self._stop:
            index = pos - self._stop
            for batch in (self._tail, *self._extra):
                if index < len(batch):
                    return batch[index]
                index -= len(batch)
            raise IndexError(index)
        if self._ready is not None:
            self._ready.result()
        return next(self._file.read(pos, 1))


class HistoryWriter:
    """Bound outstanding chunks across all histories in a session."""

    def __init__(self) -> None:
        self._pool: ThreadPoolExecutor | None = None
        self._writes: deque[Future[None]] = deque()
        self._error: Exception | None = None

    def check(self, *, submitting: bool = False) -> None:
        """Surface a failed write even if its epoch has since been sealed."""
        if self._error is not None:
            raise self._error
        while self._writes and (self._writes[0].done() or (submitting and len(self._writes) >= 3)):
            try:
                self._writes.popleft().result()
            except Exception as exc:
                self._error = exc
                if self._pool is not None:
                    self._pool.shutdown(wait=True, cancel_futures=True)
                    self._pool = None
                raise

    def submit(self, file: _File, rows: list[_Row]) -> Future[None]:
        """Backpressure the analysis worker only if the disk falls behind."""
        self.check(submitting=True)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="event-history")
        future = self._pool.submit(file.write, rows)
        self._writes.append(future)
        return future

    def finish(self) -> None:
        """Drain before shutdown. The immutable cuts still own their files."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.check()


class History(Generic[_Row]):
    """One logical stream, sharing a writer but independent of the other tables."""

    def __init__(self, writer: HistoryWriter) -> None:
        self._writer = writer
        self._file = _File()
        self._tail: list[_Row] = []
        self._start = self._stop = 0
        self._ready: Future[None] | None = None

    def __len__(self) -> int:
        return self._stop - self._start + len(self._tail)

    def append(self, row: _Row) -> None:
        """Transfer ownership of complete chunks without copying the prefix."""
        self._tail.append(row)
        if len(self._tail) >= _CHUNK:
            self.flush()

    def flush(self) -> None:
        """Queue a partial chunk when sealing an epoch."""
        if self._tail:
            self._ready = self._writer.submit(self._file, self._tail)
            self._stop += len(self._tail)
            self._tail = []

    def cut(self, seal: bool = False, extra: tuple[Sequence[_Row], ...] = ()) -> HistoryView[_Row]:
        """Take a stable prefix without waiting for disk on a refresh."""
        self._writer.check()
        if seal:
            self.flush()
        result = HistoryView(
            self._file, self._start, self._stop, self._ready, tuple(self._tail), extra
        )
        if seal:
            self._start = self._stop
        return result
