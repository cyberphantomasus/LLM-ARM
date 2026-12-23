<p align="center">
  <img src="docs/media/dragon.webp" width="100%" alt="A moonlit lake at night. A red dragon circles a white robot arm that stands between 3D letters spelling LLM ARM, and breathes fire as it swoops past. The arm holds a red cube, watches the dragon go round and ducks.">
</p>

<h1 align="center">llm-arm</h1>

<p align="center">
  <b>Tell a robot arm what to do. A language model on your own computer works out how.</b>
</p>

<p align="center">
  <a href="https://github.com/cyberphantomasus/llm-arm/actions/workflows/ci.yml"><img src="https://github.com/cyberphantomasus/llm-arm/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/physics-MuJoCo-c0392b" alt="Physics: MuJoCo">
  <img src="https://img.shields.io/badge/tools-MCP-8e5bd9" alt="Tools: MCP">
  <img src="https://img.shields.io/badge/models-Ollama-24292f?logo=ollama&amp;logoColor=white" alt="Models: Ollama">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#the-web-interface">Web interface</a> ·
  <a href="#the-benchmark">Benchmark</a> ·
  <a href="#the-mcp-server">MCP server</a> ·
  <a href="#here-be-dragons">Here be dragons</a>
</p>

llm-arm puts a Franka Emika Panda robot arm in a MuJoCo simulation and gives a language model
six tools: one to look at the table, five to move the arm. The model runs locally in Ollama.
An MCP server checks and carries out every motion, a web page shows it live, and a 20-task
benchmark scores how well each model does.

## Watch it work

The instruction is “Put all three cubes in the bin.” The model is qwen2.5:3b, which is small
enough to run on a laptop:

<p align="center">
  <img src="docs/media/demo.webp" width="100%" alt="On the left, a log of the tool calls a model makes: get_scene, move_to, then pick and place for each of the three cubes. On the right, the robot arm carries them out and drops the cubes in the bin one by one.">
</p>

<sub>A real benchmark run, replayed at 4× speed without the pauses while the model thinks. The
model looked at the scene once, then sent all seven moves in a single reply. The amber line is
a move that ran into the bin.</sub>

## Quick start

You need Python 3.11 or newer and [Ollama](https://ollama.com).

```bash
git clone https://github.com/cyberphantomasus/llm-arm.git
cd llm-arm
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
ollama pull qwen2.5:3b
llm-arm-ui
```

The last command opens the web page. Type an instruction and press Run. Any Ollama model that
supports tool calling will do.

## How it works

<p align="center">
  <img src="docs/media/how-it-works.svg" width="100%" alt="An animated diagram. You give the agent a goal. The agent sends the conversation to a model in Ollama, which answers with a tool call. The MCP server checks the call and runs it on the arm in MuJoCo, and the result joins the conversation. This repeats until the model says it is done.">
</p>

1. You give the agent a goal in plain words. It passes the goal and the list of tools to the
   model.
2. The model answers with tool calls, such as `pick(red_cube)`.
3. The MCP server plans the whole motion before anything moves. If the arm can't make it, the
   server refuses and says why.
4. MuJoCo simulates the arm, the grip and the cubes, and the result goes back to the model.
5. This repeats until the model answers without calling a tool.

## The web interface

```bash
llm-arm-ui
```

This serves the page on http://127.0.0.1:8642 and opens it in your browser.

<p align="center">
  <img src="docs/media/web-ui.webp" width="100%" alt="The web page during a run: the live camera view of the arm on the left, and the instruction and the model's tool calls on the right. The arm picks up the red cube and drops it in the bin.">
</p>

<sub>A live run with qwen2.5:3b on a laptop, at 2× speed.</sub>

**Live:** pick a model (the list shows the Ollama models that can call tools), type an
instruction and press Run.
- The camera view shows the arm at real speed. The log beside it shows each tool call as it
  starts, its result, and the model's answer.
- Stop cancels the run. While the model is thinking it stops at once; while the arm is
  moving it stops after the current motion.
- The scene carries over from one instruction to the next until you press Reset.
- You can switch between the angled, front and top cameras.
- Other tabs on the same address show the same session, and reloading the page catches up
  with a run in progress.

**Benchmark results:** the table from `llm-arm-bench`, every episode with the check's
verdict and, for a selected episode, its video and the tool calls the model made. It reads
`results/` (or `--results DIR`), and Refresh picks up a benchmark that ran in the meantime.

<p align="center">
  <img src="docs/media/web-results.webp" width="100%" alt="The benchmark results page: qwen2.5:3b solved 5 of 20 tasks. A list of episodes on the left shows which were solved and why the others failed; the selected episode's video is on the right.">
</p>

Options: `--port N` (default 8642; 0 for any free port), `--host URL` (Ollama), `--results
DIR`, `--camera NAME`, `--no-browser`. The server listens on 127.0.0.1 only, so other
machines can't reach it. The live view renders 800x600 frames at up to 25 a second; on a
slow GPU it drops frames rather than slow the arm down.

## The benchmark

Twenty tasks, from putting one cube in the bin to building a tower and swapping two cubes.
Every episode starts in a fresh simulation, and code checks where the cubes ended up.

<p align="center">
  <img src="docs/media/tasks.webp" width="100%" alt="Twenty robot arms side by side, each solving a different benchmark task. Each tile gets a green tick when its task is solved.">
</p>

<sub>The scripted oracle solving all 20 tasks at 5× speed. The dots show the tier: blue is easy,
amber is medium, red is hard.</sub>

| Model | Easy | Medium | Hard | Solved | Tool errors |
|---|:---:|:---:|:---:|:---:|:---:|
| Scripted oracle | 8/8 | 7/7 | 5/5 | **20/20** | 0 |
| `qwen2.5:3b` | 3/8 | 1/7 | 1/5 | **5/20** | 20 |

The oracle is a scripted solution to each task. It reads `get_scene` as a model would and uses
the same six tools, so every task can be solved. qwen2.5:3b cleared the whole table but failed
to stack one cube on another. **Can your model do better?**

```bash
llm-arm-bench --model qwen2.5:3b --model llama3.1:8b   # all 20 tasks, with video
llm-arm-bench --model qwen2.5:3b --tasks bin_red tower --no-video
llm-arm-bench --model oracle                           # the scripted solutions
llm-arm-bench --list
```

<details>
<summary><b>All 20 tasks</b>, and which ones qwen2.5:3b solved</summary>

<br>

| Task | Tier | Instruction | Note | qwen2.5:3b |
|---|---|---|---|:---:|
| `bin_red` | easy | Put the red cube in the bin. |  | ✅ |
| `bin_green` | easy | Put the green cube in the bin. |  | ✅ |
| `bin_blue` | easy | Put the blue cube in the bin. | The cube is turned 35° | ✅ |
| `place_xy` | easy | Move the green cube to x = 0.62 m, y = 0.18 m on the table. |  |  |
| `shift_left` | easy | Move the red cube 10 cm to the robot's left. |  |  |
| `stack_blue_on_red` | easy | Stack the blue cube on top of the red cube. |  |  |
| `out_of_bin` | easy | Take the green cube out of the bin and put it on the table. | Green starts in the bin |  |
| `hold_above` | easy | Pick up the blue cube and hold it about 10 cm directly above the green cube. | Ends holding it |  |
| `bin_two` | medium | Put the red cube and the green cube in the bin. |  | ✅ |
| `closest_to_bin` | medium | Put the cube that is closest to the bin into the bin. | The closest cube does not have the smallest y |  |
| `farthest_from_robot` | medium | Put the cube that is farthest from the robot's base into the bin. | The farthest cube does not have the largest x |  |
| `conditional` | medium | If the blue cube is further to the robot's left than the red cube, put the blue cube in the bin. Otherwise put the red cube in the bin. | Blue starts to the right, so red goes in |  |
| `replace` | medium | Put the red cube in the bin, then put the green cube where the red cube was. |  |  |
| `unstack` | medium | Put the red cube in the bin. | Blue starts on top of red |  |
| `max_reach` | medium | Put the blue cube down as far in front of the robot as the arm can reach, on the line y = 0. | Passes at x ≥ 0.70 m |  |
| `clear_table` | hard | Put all three cubes in the bin. |  | ✅ |
| `tower` | hard | Build a tower: the green cube at the bottom, the red cube in the middle and the blue cube on top. |  |  |
| `row` | hard | Line the three cubes up in a straight row at x = 0.62 m: red, green and blue from the robot's right to its left, with their centres 10 cm apart. |  |  |
| `sort_left_right` | hard | Sort the cubes: the red cube must end up on the robot's left side of the table (y > 0.05 m) and the green and blue cubes on its right side (y < -0.05 m). Keep all three on the table, out of the bin. |  |  |
| `swap` | hard | Swap the positions of the red cube and the blue cube. | Needs a spare spot |  |

Tasks, layouts, checks and oracles live in
[src/llm_arm/benchmark/tasks.py](src/llm_arm/benchmark/tasks.py).

</details>

### What a run does

Each episode starts a fresh simulation with the task's layout and gives the model the
instruction. The agent loop runs until the model gives a final answer or 25 turns pass.
The physics then runs for one more second, so anything dropped lands, and the task's check
judges the final state. Checks also require that cubes the instruction does not mention
stay where they were (within 2 cm).

Output goes under `results/` (change it with `--out`):

- `<model>/<task>.mp4`: the recording (`--camera angled|front|top`)
- `<model>/<task>.json`: the whole conversation, every tool call, and the verdict with its
  reason
- `results.json`: one entry per episode and per-model totals by tier

Runs into the same folder add up. A model run again replaces only its own episodes, so you
can benchmark one model at a time.

Recording at 640x480 adds about 20 s per episode on a laptop. Without video, an episode takes
about half a second plus the model's time.

## The scene

```bash
python -m mujoco.viewer --mjcf src/llm_arm/assets/scene.xml
```

The Panda (from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)) stands
at the origin beside a table whose top is z = 0. On the table: three 4 cm cubes (red, green,
blue) and an open bin centred at (0.45, -0.32).

Conventions used everywhere:

- Metres, in the robot base frame: x forward, y to the robot's left, z up.
- The gripper always points straight down. Its position is the centre between the
  fingertips (the TCP, 0.1034 m below the flange).
- Yaw is in degrees about z at the MCP boundary. At yaw 0 the fingers close along y.

## The MCP server

| Tool | Arguments | What it does |
|---|---|---|
| `get_scene` | | Gripper position, yaw and opening; each cube's position, yaw and what it rests on; the bin; the workspace limits |
| `move_to` | `x, y, z, yaw?` | Straight-line move of the fingertip centre |
| `pick` | `object_name` | Grasp a cube from above and lift it to the safe height (0.20 m) |
| `place` | `x, y, yaw?` | Carry the held cube to (x, y), lower it onto whatever is below (table, bin floor or another cube) and let go |
| `open_gripper` | | Open, dropping anything held |
| `close_gripper` | | Close |

Every motion is planned in full before anything moves. A call is refused with a message
that names the limit, and the robot stays where it was, when the motion would:

- leave the workspace: x 0.25 to 0.75 m, y -0.45 to 0.45 m, z 0.015 to 0.55 m, and no
  farther than 0.75 m from the base horizontally (less above z = 0.35 m);
- need a joint outside its range.

`pick` also refuses a cube that has another cube on top of it.

Run it over stdio for any MCP client:

```bash
llm-arm-server                      # headless
llm-arm-server --viewer             # watch it in the MuJoCo viewer, in real time
llm-arm-server --record run.mp4 --camera front
```

In an MCP client's configuration, give the full path to the script in your virtual
environment (on Windows, `.venv\Scripts\llm-arm-server.exe`):

```json
{
  "mcpServers": {
    "llm-arm": {"command": "/path/to/llm-arm/.venv/bin/llm-arm-server", "args": ["--viewer"]}
  }
}
```

The server logs warnings only. Add `--log-level INFO` to log every refused call to stderr.

## The agent

```bash
llm-arm-agent "Put the red cube in the bin." --model qwen2.5:3b
```

```text
[1] get_scene()
      {"frame":"Metres, in the robot base frame: x forward from the base, ...
[2] move_to(x=0.45, y=-0.32, z=0.521, yaw=90)
      Moved the gripper to (0.45, -0.32, 0.521).
[2] pick(object_name='red_cube')
      Picked up red_cube; it is held at the safe height.
[2] place(x=0.45, y=-0.32)
      Placed red_cube; it is in the bin at (0.45, -0.321, 0.03).
[3] model: The red cube has been successfully placed in the bin.
```

The agent starts the server as a subprocess and sends the conversation and the tool list
to the model (temperature 0, 16k context). It runs the tool calls in each reply in order
and returns every result to the model, errors included. An unknown tool, or arguments that
are not a JSON object, get an error reply instead of ending the run. The run ends when the
model answers without calling a tool.

Options: `--viewer`, `--record PATH`, `--max-turns N` (default 30), `--host URL`. The exit
status is 0 when the model gave a final answer.

To use the agent from Python, see `OllamaAgent` in
[src/llm_arm/agent/agent.py](src/llm_arm/agent/agent.py). It takes any `mcp.Client`, and
optionally your own chat client.

## Kinematics

Inverse kinematics uses damped least squares on MuJoCo's Jacobian. It keeps joints inside
their limits and pulls toward a rest posture in the null space:

```python
import numpy as np
from llm_arm.kinematics import IKSolver
from llm_arm.kinematics.rotations import top_down_quat
from llm_arm.sim.env import ArmEnv

env = ArmEnv()
ik = IKSolver(env.model)  # keeps its own MjData; env is not touched
result = ik.solve(np.array([0.5, 0.1, 0.2]), top_down_quat(np.pi / 2), q_init=env.arm_qpos())
print(result.success, result.pos_error, result.q)
```

## Here be dragons

<p align="center">
  <img src="docs/media/hoard.webp" width="100%" alt="The dragon sleeps curled around a small tower made of the red, green and blue cubes. The robot arm creeps down to take the top cube. The dragon opens an eye, lifts its head and breathes fire, and the arm snatches its gripper away.">
</p>

One function is missing on purpose. `forward_kinematics(q, return_all=False)` in
[src/llm_arm/kinematics/fk.py](src/llm_arm/kinematics/fk.py) is a stub for you to write.
The module holds Franka's D-H table in Craig's (modified) convention (`FRANKA_DH`, `FLANGE`).
Its docstring gives the transform for each row and how the D-H frames line up with the
MuJoCo bodies.

[tests/test_fk.py](tests/test_fk.py) compares your function with MuJoCo: the flange pose
and all eight frames at 23 joint configurations, plus the zero configuration. Those 47
tests skip until the stub stops raising `NotImplementedError`. Nothing else in the project
uses the function, so everything works without it.

```bash
pytest tests/test_fk.py
```

## Tests

```bash
pip install -e ".[dev]"
pytest                         # everything, about a minute
pytest -m "not slow"           # skip the long simulations
LLM_ARM_OLLAMA_MODEL=qwen2.5:3b pytest tests/test_agent.py -k live   # against a real model
ruff check src tests && ruff format --check src tests
```

Recording and rendering tests need an OpenGL context and skip without one. On a headless
Linux machine, set `MUJOCO_GL=egl` (with a GPU), or `MUJOCO_GL=osmesa` and
`PYOPENGL_PLATFORM=osmesa` (on the CPU, after `apt install libosmesa6`).

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs ruff, then pytest on Ubuntu
24.04 with Python 3.11 to 3.14 (OSMesa; rendering tests must run there) and on Windows with
Python 3.13.

## Layout

```text
src/llm_arm/
  assets/        scene.xml and the vendored Menagerie Panda
  sim/           ArmEnv (the MuJoCo model), motion execution, the MP4 recorder
  kinematics/    DLS inverse kinematics, the D-H forward-kinematics stub, rotations
  server/        workspace and joint limits, the skills behind the tools, the MCP server
  agent/         the Ollama agent loop and llm-arm-agent
  benchmark/     tasks, checks, the oracle and llm-arm-bench
  ui/            the web interface: the simulation thread, the web app, the page (static/)
tests/           pytest suite (tests/fakes.py: a scripted stand-in for a model)
docs/            design.md and plan.md (the project), ui-design.md and ui-plan.md (the web page)
  media/         the pictures on this page, and the scripts that made them (make/)
```

## About the dragon

It isn't one of the benchmark tasks. It's there because it looks cool. The dragon is built
entirely from code, with no 3D model files: a script shapes it from formulas, down to each
scale, and poses it for every frame. It flies in this project's own scene, next to the same
robot arm. MuJoCo draws the shapes and the shadows, and numpy adds the moonlight, the water
and the fire. The scripts for every picture on this page are in
[docs/media/make](docs/media/make).

## Credits

The Franka Emika Panda model comes from MuJoCo Menagerie (Apache-2.0). It is vendored
unmodified in `src/llm_arm/assets/franka_emika_panda/`; `SOURCE.md` there gives the commit.
