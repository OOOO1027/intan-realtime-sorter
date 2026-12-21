"""Serial writable RHX control, independent of the Qt and acquisition threads."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Literal

Action = Literal["channels", "threshold", "override", "clear", "rolling"]


class ControlQueue:
    """Coalesce each kind of edit until the operator stops changing it."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: dict[Action, tuple[float, Callable[[], None]]] = {}
        self._results: dict[Action, str] = {}
        self._running: Action | None = None
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="RHXControl", daemon=True)
        self._thread.start()

    def submit(self, action: Action, command: Callable[[], None]) -> None:
        """Keep at most one waiting command of each kind."""
        with self._condition:
            if not self._stopping:
                # 清除排在已经提交的手动编辑之后。自动估计不能覆盖正在执行的用户操作。
                if action == "rolling":
                    if self._pending.keys() - {"rolling"} or self._running not in (None, "rolling"):
                        return
                else:
                    self._pending.pop("rolling", None)
                self._results.pop(action, None)
                self._pending[action] = (time.monotonic() + 0.075, command)
                self._condition.notify_all()

    def wait_idle(self) -> dict[Action, str]:
        """Wait before starting a stream, leaving the UI's receipts intact."""
        with self._condition:
            self._condition.wait_for(lambda: not self._pending and self._running is None)
            return self._results.copy()

    def is_busy(self, action: Action) -> bool:
        """Include both coalescing and the interval spent waiting for RHX."""
        with self._condition:
            return action in self._pending or self._running == action

    def results(self) -> dict[Action, str]:
        """Collect confirmed changes or errors without waiting for a network call."""
        with self._condition:
            results, self._results = self._results, {}
            return results

    def close(self) -> None:
        """Cancel unissued edits and finish the current command before restoration."""
        with self._condition:
            self._stopping = True
            self._pending.clear()
            self._condition.notify_all()
        self._thread.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stopping or self._pending)
                if self._stopping:
                    return
                action = min(self._pending, key=lambda k: self._pending[k][0])
                deadline, command = self._pending[action]
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                del self._pending[action]
                self._running = action
            error = ""
            try:
                command()
            except Exception as exc:
                error = str(exc)
            with self._condition:
                self._running = None
                if action not in self._pending:
                    self._results[action] = error
                self._condition.notify_all()
