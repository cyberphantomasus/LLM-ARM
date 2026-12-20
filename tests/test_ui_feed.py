import asyncio
import threading
import time

import pytest

from llm_arm.ui.feed import Feed

pytestmark = pytest.mark.anyio


def test_items_are_numbered_and_bounded():
    feed = Feed(maxlen=3)
    assert feed.latest() is None and feed.since(0) == []
    assert [feed.publish(item) for item in "abcde"] == [1, 2, 3, 4, 5]
    assert feed.since(0) == [(3, "c"), (4, "d"), (5, "e")]
    assert feed.since(4) == [(5, "e")]
    assert feed.since(5) == []
    assert feed.latest() == (5, "e")


async def test_wait_wakes_on_publish_from_another_thread():
    feed = Feed(maxlen=10)
    publisher = threading.Timer(0.05, feed.publish, args=("hello",))
    start = time.perf_counter()
    publisher.start()
    assert await feed.wait(0, timeout=5)
    assert time.perf_counter() - start < 1
    assert feed.since(0) == [(1, "hello")]
    publisher.join()


async def test_every_waiter_wakes():
    feed = Feed(maxlen=10)
    waits = [asyncio.create_task(feed.wait(0, timeout=5)) for _ in range(3)]
    await asyncio.sleep(0.01)
    threading.Thread(target=feed.publish, args=("x",)).start()
    assert await asyncio.wait_for(asyncio.gather(*waits), 1) == [True, True, True]


async def test_wait_returns_at_once_when_newer_exists():
    feed = Feed(maxlen=10)
    feed.publish("x")
    start = time.perf_counter()
    assert await feed.wait(0, timeout=5)
    assert time.perf_counter() - start < 0.1


async def test_wait_times_out():
    feed = Feed(maxlen=10)
    feed.publish("x")
    assert not await feed.wait(1, timeout=0.05)


def test_publish_ignores_a_closed_loop():
    # A reader whose event loop has shut down must not break the publisher's thread.
    feed = Feed(maxlen=10)
    loop = asyncio.new_event_loop()
    feed._waiters.add((loop, loop.create_future()))
    loop.close()
    assert feed.publish("x") == 1


async def test_close_wakes_every_reader_for_good():
    feed = Feed(maxlen=10)
    waits = [asyncio.create_task(feed.wait(0, timeout=5)) for _ in range(3)]
    await asyncio.sleep(0.01)
    threading.Thread(target=feed.close).start()
    assert await asyncio.wait_for(asyncio.gather(*waits), 1) == [False, False, False]
    assert feed.closed
    start = time.perf_counter()
    assert not await feed.wait(0, timeout=5)  # returns at once from now on
    assert time.perf_counter() - start < 0.5
    feed.publish("late")  # publishing still works
    assert await feed.wait(0, timeout=5) and feed.since(0) == [(1, "late")]
