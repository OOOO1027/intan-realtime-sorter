"""线程安全的有界环形缓冲区：写满时自动丢弃最旧帧，绝不阻塞上游采集线程。"""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedRingBuffer(Generic[T]):
    """非阻塞有界先进先出队列；缓冲区满时覆盖最旧元素。"""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity 必须为正整数，实际为 {capacity}")
        self._capacity = capacity
        self._buffer: deque[T] = deque(maxlen=capacity)
        self._lock = Lock()
        self._dropped_count = 0
        self._total_pushed = 0

    def push(self, item: T) -> bool:
        """写入一个元素；若因队列已满而覆盖了旧元素，返回 False。"""
        with self._lock:
            evicted = len(self._buffer) == self._capacity
            self._buffer.append(item)
            self._total_pushed += 1
            if evicted:
                self._dropped_count += 1
            return not evicted

    def push_many(self, items: list[T]) -> None:
        """Append a batch in FIFO order and count each eviction, including within the batch."""
        with self._lock:
            size = len(items)
            self._dropped_count += max(0, len(self._buffer) + size - self._capacity)
            self._buffer.extend(items)
            self._total_pushed += size

    def pop_all(self, max_items: int | None = None) -> list[T]:
        """按 FIFO 顺序一次性取出最多 max_items 个元素（None 表示全部取出）。"""
        with self._lock:
            if max_items is None or max_items >= len(self._buffer):
                items = list(self._buffer)
                self._buffer.clear()
                return items
            if max_items <= 0:
                return []
            return [self._buffer.popleft() for _ in range(max_items)]

    def clear(self) -> None:
        """清空当前队列内容（保留累计丢帧统计）。"""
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
