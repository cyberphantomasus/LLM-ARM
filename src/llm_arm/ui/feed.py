"""Hand items from the simulation thread to asyncio code on the web server's thread."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections import deque
from typing import Any


class Feed:
    """A numbered, bounded stream: publish from any thread, read from asyncio on any loop.

    Items are numbered 1, 2, ... in publishing order, and the last ``maxlen`` are kept. A
    reader remembers the number of the last item it saw and asks for what came after it.
    """

    def __init__(self, maxlen: int) -> None:
        self._items: deque[tuple[int, Any]] = deque(maxlen=maxlen)
        self._seq = 0
        self._lock = threading.Lock()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = set()
        self._closed = False

    def publish(self, item: Any) -> int:
        """Add ``item``; returns its number."""
        with self._lock:
            self._seq += 1
            self._items.append((self._seq, item))
            seq, waiters = self._seq, list(self._waiters)
        _wake_all(waiters)
        return seq

    def close(self) -> None:
        """Wake every reader for good: from now on wait() returns at once, and readers
        should check ``closed`` and stop. Publishing still works."""
        with self._lock:
            self._closed = True
            waiters = list(self._waiters)
        _wake_all(waiters)

    @property
    def closed(self) -> bool:
        return self._closed

    def since(self, seq: int) -> list[tuple[int, Any]]:
        """The kept items numbered above ``seq``, oldest first, as ``(number, item)``."""
        with self._lock:
            return [entry for entry in self._items if entry[0] > seq]

    def latest(self) -> tuple[int, Any] | None:
        with self._lock:
            return self._items[-1] if self._items else None

    async def wait(self, after: int, timeout: float) -> bool:
        """True once an item numbered above ``after`` exists; False after ``timeout`` seconds,
        or as soon as the feed is closed."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        waiter = (loop, future)
        with self._lock:  # the same lock as publish(), so a wake-up cannot slip in between
            if self._seq > after or self._closed:
                return self._seq > after
            self._waiters.add(waiter)
        try:
            await asyncio.wait_for(future, timeout)
            return self._seq > after
        except TimeoutError:
            return False
        finally:
            with self._lock:
                self._waiters.discard(waiter)


def _wake_all(waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]) -> None:
    for loop, future in waiters:
        # RuntimeError: that reader's loop has closed, so nobody is waiting there.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_wake, future)


def _wake(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)
