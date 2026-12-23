"""Renders a looping scene frame by frame and packs the frames into one animated WebP."""

from __future__ import annotations

import argparse
import importlib
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def save(images: list[Image.Image], out: str | Path, fps: float, quality: int) -> None:
    out = Path(out)
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / fps),
        loop=0,
        quality=quality,
        method=4,
    )
    size = out.stat().st_size / 1e6
    print(f"{out.name}: {len(images)} frames, {len(images) / fps:.1f} s, {size:.2f} MB")


def _render(scene: str, numbers: list[int], frames: int, supersample: int, folder: str) -> None:
    module = importlib.import_module(scene)
    parts = module.build(supersample)
    for i in numbers:
        image = module.still(*parts, module.LOOP * i / frames)
        image.save(Path(folder) / f"{i:04d}.png")


def main(scene: str) -> None:
    """Command line of a scene module: something with LOOP, build(supersample) and still(..., t)."""
    parser = argparse.ArgumentParser(description=importlib.import_module(scene).__doc__)
    parser.add_argument("out", type=Path, help="the .webp to write, or a .png for one moment")
    parser.add_argument("--at", type=float, default=0.0, help="the moment for a .png, in seconds")
    parser.add_argument("--frames", type=int, default=160, help="frames in the loop")
    parser.add_argument("--supersample", type=int, default=2, help="1 is quick and rough")
    parser.add_argument("--jobs", type=int, default=3, help="processes; each takes about 2 GB")
    parser.add_argument("--quality", type=int, default=76)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        if args.out.suffix == ".png":
            module = importlib.import_module(scene)
            module.still(*module.build(args.supersample), args.at).save(args.out)
            return
        with ProcessPoolExecutor(args.jobs) as pool:
            shares = [list(range(args.frames))[i :: args.jobs] for i in range(args.jobs)]
            work = [
                pool.submit(_render, scene, share, args.frames, args.supersample, folder)
                for share in shares
            ]
            for job in work:
                job.result()
        images = [Image.open(f).convert("RGB") for f in sorted(Path(folder).glob("*.png"))]
        save(images, args.out, args.frames / importlib.import_module(scene).LOOP, args.quality)
