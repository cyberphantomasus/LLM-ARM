"""Films the web page while a model works, or photographs its results tab.

Start the page first with `llm-arm-ui --no-browser`. Needs Google Chrome and the websockets package.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import film
import numpy as np
import websockets
from PIL import Image

CHROMES = (
    "chrome",
    "google-chrome",
    "chromium",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
READY = """document.querySelectorAll('#model option').length > 1
    && document.getElementById('status').dataset.kind === 'idle'"""
CHOOSE_MODEL = """{ const list = document.getElementById('model');
    list.value = %s; list.dispatchEvent(new Event('change', {bubbles: true})); }"""
EPISODE = """[...document.querySelectorAll('#episode-list button')]
    .find(b => b.textContent.includes(%s))"""
# The page names the results folder in full; a picture for the README shouldn't.
HIDE_FOLDER = """{ const line = document.getElementById('results-source');
    line.textContent = line.textContent.replace(/in .*results,/, 'in results/,'); }"""


class Page:
    """A browser tab, driven over Chrome's debugging port."""

    def __init__(self, connection):
        self.connection, self.count, self.waiting = connection, 0, {}
        self.reader = asyncio.create_task(self.listen())

    async def listen(self):
        async for raw in self.connection:
            message = json.loads(raw)
            if message.get("id") in self.waiting:
                self.waiting.pop(message["id"]).set_result(message)

    async def call(self, method, **params):
        self.count += 1
        reply = self.waiting[self.count] = asyncio.get_running_loop().create_future()
        await self.connection.send(
            json.dumps({"id": self.count, "method": method, "params": params})
        )
        message = await asyncio.wait_for(reply, 30)
        if "error" in message:
            raise RuntimeError(f"{method}: {message['error']}")
        return message["result"]

    async def js(self, code):
        result = await self.call("Runtime.evaluate", expression=code, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(f"{result['exceptionDetails'].get('text')} in {code}")
        return result["result"].get("value")

    async def until(self, condition, seconds):
        for _ in range(int(seconds * 5)):
            if await self.js(f"!!({condition})"):
                return
            await asyncio.sleep(0.2)
        raise TimeoutError(condition)

    async def photo(self, **options):
        shot = await self.call("Page.captureScreenshot", **options)
        return Image.open(io.BytesIO(base64.b64decode(shot["data"]))).convert("RGB")


async def results_tab(page, episode):
    """A photo of the results tab with one episode open."""
    button = EPISODE % json.dumps(episode)
    await page.js("document.getElementById('tab-results').click()")
    await page.until(button, 20)
    await page.js(f"{button}.click()")
    await page.until("document.querySelector('#episode video')?.readyState > 1", 20)
    await page.js("document.querySelector('#episode video').currentTime = 26")
    await page.js(HIDE_FOLDER)
    await asyncio.sleep(2)
    return await page.photo(format="png")


async def live_run(page, model, instruction, every=0.2, limit=150):
    """Photos of a whole run, and the time each was taken."""
    await page.js(CHOOSE_MODEL % json.dumps(model))
    await page.js("document.getElementById('reset').click()")
    await asyncio.sleep(1.5)
    photos, times, start, running = [], [], time.perf_counter(), True

    async def shoot():
        while running:
            due = time.perf_counter() + every
            times.append(time.perf_counter() - start)
            photos.append(await page.photo(format="jpeg", quality=95, optimizeForSpeed=True))
            await asyncio.sleep(max(0, due - time.perf_counter()))

    shooting = asyncio.create_task(shoot())
    await asyncio.sleep(0.8)
    await page.js("document.getElementById('instruction').focus()")
    for letter in instruction:
        await page.call("Input.insertText", text=letter)
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.8)
    await page.js("document.getElementById('run').click()")
    for kind, seconds in (("running", 10), ("idle", limit)):
        await page.until(f"document.getElementById('status').dataset.kind === '{kind}'", seconds)
    await asyncio.sleep(2)
    running = False
    await shooting
    return photos, times


async def main(args):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    chrome_path = next(filter(None, map(shutil.which, CHROMES)))
    profile = tempfile.mkdtemp(prefix="readme-chrome-")
    options = ["--headless=new", "--hide-scrollbars", "--no-first-run", "--disable-extensions"]
    options += [f"--remote-debugging-port={port}", f"--user-data-dir={profile}", "about:blank"]
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    chrome = subprocess.Popen([chrome_path, *options], **quiet)
    try:
        address = None
        while address is None:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/json/list", timeout=2
                ) as tabs:
                    pages = [tab for tab in json.load(tabs) if tab["type"] == "page"]
                address = pages[0]["webSocketDebuggerUrl"] if pages else None
            except OSError:
                await asyncio.sleep(0.25)
        async with websockets.connect(address, max_size=None) as connection:
            page = Page(connection)
            width, height = (1180, 740) if args.results else (1024, 640)
            await page.call(
                "Emulation.setDeviceMetricsOverride",
                width=width,
                height=height,
                deviceScaleFactor=1.25,
                mobile=False,
            )
            dark = [{"name": "prefers-color-scheme", "value": "dark"}]
            await page.call("Emulation.setEmulatedMedia", features=dark)
            await page.call("Page.navigate", url=args.url)
            await page.until(READY, 30)
            if args.results:
                photo = await results_tab(page, args.results)
                photo.thumbnail((1280, 1280), Image.LANCZOS)
                photo.save(args.out, quality=86, method=6)
            else:
                photos, times = await live_run(page, args.model, args.say)
                wanted = np.arange(0, times[-1], args.speed / args.fps)
                picked = [photos[np.abs(np.array(times) - t).argmin()] for t in wanted]
                picked += [photos[-1]] * round(2.5 * args.fps)
                film.save(picked, args.out, args.fps, quality=72)
            await page.call("Browser.close")
    finally:
        try:
            chrome.wait(5)
        except subprocess.TimeoutExpired:
            chrome.kill()
            chrome.wait()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="the .webp to write")
    parser.add_argument("--results", metavar="EPISODE", help="photograph this episode instead")
    parser.add_argument("--url", default="http://127.0.0.1:8642/")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--say", default="Put the red cube in the bin.")
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--fps", type=float, default=10)
    asyncio.run(main(parser.parse_args()))
