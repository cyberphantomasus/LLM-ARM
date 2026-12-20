# llm-arm

An LLM agent that controls a simulated Franka Emika Panda robot arm. The arm runs in
MuJoCo, an MCP server gives it six tools, a tool-calling model served by Ollama decides
which tools to call, and a 20-task benchmark scores models with automatic success checks
and an MP4 of every episode. A local web page lets you drive the arm and watch it live,
and browse the benchmark results.

![The end of each of the 20 benchmark tasks, solved by the scripted oracle](docs/media/tasks.jpg)

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The agent and the benchmark need [Ollama](https://ollama.com) and a model that supports
tool calling, for example:

```bash
ollama pull qwen2.5:3b
```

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

## The benchmark

```bash
llm-arm-bench --model qwen2.5:3b --model llama3.1:8b   # all 20 tasks, with video
llm-arm-bench --model qwen2.5:3b --tasks bin_red tower --no-video
llm-arm-bench --model oracle                           # the scripted solutions
llm-arm-bench --list
```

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

```text
model        easy  medium  hard  total  tool errors
oracle        8/8     7/7   5/5  20/20            0
```

Every task has an oracle: a scripted solution that reads `get_scene` as a model would and
solves the task with the same six tools. `--model oracle` plays them, which shows that
every task can be solved. Recording at 640x480 adds about 20 s per episode on a laptop.
Without video, an episode takes about half a second plus the model's time.

| Task | Tier | Instruction | Note |
|---|---|---|---|
| `bin_red` | easy | Put the red cube in the bin. | |
| `bin_green` | easy | Put the green cube in the bin. | |
| `bin_blue` | easy | Put the blue cube in the bin. | The cube is turned 35° |
| `place_xy` | easy | Move the green cube to x = 0.62 m, y = 0.18 m on the table. | |
| `shift_left` | easy | Move the red cube 10 cm to the robot's left. | |
| `stack_blue_on_red` | easy | Stack the blue cube on top of the red cube. | |
| `out_of_bin` | easy | Take the green cube out of the bin and put it on the table. | Green starts in the bin |
| `hold_above` | easy | Pick up the blue cube and hold it about 10 cm directly above the green cube. | Ends holding it |
| `bin_two` | medium | Put the red cube and the green cube in the bin. | |
| `closest_to_bin` | medium | Put the cube that is closest to the bin into the bin. | The closest cube does not have the smallest y |
| `farthest_from_robot` | medium | Put the cube that is farthest from the robot's base into the bin. | The farthest cube does not have the largest x |
| `conditional` | medium | If the blue cube is further to the robot's left than the red cube, put the blue cube in the bin. Otherwise put the red cube in the bin. | Blue starts to the right, so red goes in |
| `replace` | medium | Put the red cube in the bin, then put the green cube where the red cube was. | |
| `unstack` | medium | Put the red cube in the bin. | Blue starts on top of red |
| `max_reach` | medium | Put the blue cube down as far in front of the robot as the arm can reach, on the line y = 0. | Passes at x ≥ 0.70 m |
| `clear_table` | hard | Put all three cubes in the bin. | |
| `tower` | hard | Build a tower: the green cube at the bottom, the red cube in the middle and the blue cube on top. | |
| `row` | hard | Line the three cubes up in a straight row at x = 0.62 m: red, green and blue from the robot's right to its left, with their centres 10 cm apart. | |
| `sort_left_right` | hard | Sort the cubes: the red cube must end up on the robot's left side of the table (y > 0.05 m) and the green and blue cubes on its right side (y < -0.05 m). Keep all three on the table, out of the bin. | |
| `swap` | hard | Swap the positions of the red cube and the blue cube. | Needs a spare spot |

Tasks, layouts, checks and oracles live in
[src/llm_arm/benchmark/tasks.py](src/llm_arm/benchmark/tasks.py).

## The web interface

```bash
llm-arm-ui
```

This serves the page on http://127.0.0.1:8642 and opens it in your browser.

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

Options: `--port N` (default 8642; 0 for any free port), `--host URL` (Ollama), `--results
DIR`, `--camera NAME`, `--no-browser`. The server listens on 127.0.0.1 only, so other
machines can't reach it. The live view renders 800x600 frames at up to 25 a second; on a
slow GPU it drops frames rather than slow the arm down.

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

### Writing the forward kinematics

`forward_kinematics(q, return_all=False)` in
[src/llm_arm/kinematics/fk.py](src/llm_arm/kinematics/fk.py) is a stub for you to write.
The module holds Franka's D-H table in Craig's (modified) convention (`FRANKA_DH`, `FLANGE`).
Its docstring gives the transform for each row and how the D-H frames line up with the
MuJoCo bodies.

[tests/test_fk.py](tests/test_fk.py) compares your function with MuJoCo: the flange pose
and all eight frames at 23 joint configurations, plus the zero configuration. Those 47
tests skip until the stub stops raising `NotImplementedError`.

```bash
pytest tests/test_fk.py
```

## Tests

```bash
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
```

## Credits

The Franka Emika Panda model comes from MuJoCo Menagerie (Apache-2.0). It is vendored
unmodified in `src/llm_arm/assets/franka_emika_panda/`; `SOURCE.md` there gives the commit.
