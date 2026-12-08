"""Thread-safe bounded ring buffer that drops oldest items on overflow."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedRingBuffer(Generic[T]):
    """Non-blocking bounded FIFO that evicts the oldest entry instead of blocking producers."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._buffer: deque[T] = deque(maxlen=capacity)
        self._lock = Lock()
        self._dropped_count = 0
        self._total_pushed = 0

    def push(self, item: T) -> bool:
        """Push an item; returns False if an older item was evicted due to full capacity."""
        with self._lock:
            evicted = len(self._buffer) == self._capacity
            self._buffer.append(item)
            self._total_pushed += 1
            if evicted:
                self._dropped_count += 1
            return not evicted

    def pop_all(self, max_items: int | None = None) -> list[T]:
        """Drain up to max_items (or all items if None) in FIFO order."""
        with self._lock:
            if max_items is None or max_items >= len(self._buffer):
                items = list(self._buffer)
                self._buffer.clear()
                return items
            if max_items <= 0:
                return []
            return [self._buffer.popleft() for _ in range(max_items)]

    def clear(self) -> None:
        """Remove all buffered items without resetting cumulative counters."""
        with self._lock:
            self._buffer.clear()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def total_pushed(self) -> int:
        with self._lock:
            return self._total_pushed
