# How the pictures were made

Run these from the top folder of the project, after `pip install -e .`

| Picture | Command |
|---|---|
| `dragon.webp` | `python docs/media/make/flight.py docs/media/dragon.webp` |
| `hoard.webp` | `python docs/media/make/hoard.py docs/media/hoard.webp` |
| `demo.webp` | `python docs/media/make/clips.py demo docs/media/demo.webp` |
| `tasks.webp` | `python docs/media/make/clips.py tasks docs/media/tasks.webp` |
| `web-ui.webp` | `python docs/media/make/webpage.py docs/media/web-ui.webp` |
| `web-results.webp` | `python docs/media/make/webpage.py docs/media/web-results.webp --results clear_table` |
| `how-it-works.svg` | `python docs/media/make/diagram.py docs/media/how-it-works.svg` |

The two dragon scenes take several minutes each and about 6 GB of memory; `--jobs 1` needs 2 GB
but takes longer. For a quick look at one moment, ask for a PNG:

```bash
python docs/media/make/hoard.py dragon.png --at 4.55 --supersample 1
```

`clips.py demo` replays a run from `results/`, so run `llm-arm-bench --model qwen2.5:3b` first.
`webpage.py` films the page itself: it needs Google Chrome, and `llm-arm-ui --no-browser` running
in another terminal.

| Script | What it does |
|---|---|
| `meshes.py` | Shapes from formulas: tubes, blended blobs, scales |
| `dragon.py` | The dragon: its body, wings, head and pose |
| `stage.py` | The scene, the camera, and the light on every pixel |
| `fire.py` | Flames, smoke and sparks |
| `film.py` | Renders a scene frame by frame and packs the loop |
