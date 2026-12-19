# llm-arm design

## Intent

An LLM agent drives a simulated Franka Panda through MCP tools, and a benchmark
compares how well different local (Ollama) models do it. Forward kinematics is
left as a stub for the owner to write; tests against MuJoCo tell them when it is
right.

## Goals

- MuJoCo scene: Menagerie Panda, a table, three coloured 4 cm cubes, an open bin.
- Kinematics: damped-least-squares IK on MuJoCo's Jacobian; a
  `forward_kinematics()` stub with Franka's Craig D-H table, tested frame by
  frame against MuJoCo.
- MCP server with six tools (`get_scene`, `move_to`, `pick`, `place`,
  `open_gripper`, `close_gripper`) that refuses moves outside joint and
  workspace limits, telling the model which limit it hit.
- Ollama agent that connects any tool-calling model to the server.
- 20-task benchmark with automatic success checks and one MP4 per episode,
  runnable per model.
- pytest suite and GitHub Actions CI.

## Non-goals

- Perception: `get_scene` returns ground-truth poses (the target models are text-only).
- Collision-aware motion planning: paths are straight lines in a convex
  workspace; contacts are resolved by the physics.
- Writing the FK (it stays a stub).

## Anti-goals

- Tests that pass while the robot misbehaves: skill tests assert on simulated
  physical state, not on return values alone.
- A benchmark whose tasks are unsolvable or pass at t=0: a scripted oracle must
  solve all 20 tasks, and every task must fail its own check before anything moves.
- CI that goes red because the FK is still a stub: FK tests skip until it is implemented.

## Constraints (verified 2026-12-19)

- Python >= 3.11 (`mujoco` 4.2 and `mcp` 2.4 require it). Local dev on 3.14.
- `mcp` 2.x renamed `FastMCP` to `mcp.server.mcpserver.MCPServer`; `mcp.Client`
  connects in-process (tests, benchmark) or over stdio (agent CLI).
- MCPServer runs *sync* tools in worker threads. Tools are `async def` so all
  simulation and OpenGL work stays on one thread.
- MuJoCo 4.2 resolves `meshdir` relative to the top-level file and pads short
  keyframes from `qpos0`, so `scene.xml` can `<include>` Menagerie's
  `panda.xml` unmodified.
- Menagerie Panda (commit `fb36886b`, Apache-2.0) is vendored: 35 MB of meshes,
  all referenced by `panda.xml`.
- CI runners have no GPU: Linux renders with OSMesa (pinned `ubuntu-24.04`,
  whose Mesa still ships it); Windows CI skips rendering tests when no usable
  OpenGL context exists.

## Approaches considered

| Choice | Picked | Rejected and why |
|---|---|---|
| Panda model source | vendor at pinned commit | fetch at install/CI time: network-fragile CI; git submodule: whole Menagerie is huge |
| Tool granularity | Cartesian top-down `move_to` + `pick`/`place` macros | joint-space tools: 3-8B models cannot reason in joint space |
| Server process | stdio subprocess for the agent; in-process `mcp.Client(server)` for benchmark/tests | always stdio: the benchmark could not set up tasks, check success or record frames without a side channel |
| Gravity handling | `qfrc_applied = qfrc_bias` on arm joints each step (the real Panda compensates gravity internally) | editing `panda.xml` to add `gravcomp`: modifies vendored files |

## Conventions

- World frame = robot base frame (`link0` at the origin, on the table top).
  +x forward, +y to the robot's left, +z up; table top at z = 0. Metres.
- TCP = `hand` body origin + 0.1034 m along hand z (Franka's flange-to-fingertip-centre).
- Gripper always points down. `yaw` (degrees at the MCP boundary, radians
  inside) rotates it about +z; yaw = 0 means the fingers close along world y.
  The hand is symmetric, so yaw and yaw + 180 deg are the same grasp; the
  planner tries both.
- D-H frames 1-7 coincide with Menagerie bodies `link1`..`link7`. The flange
  is `link7` + 0.107 m along z; Menagerie's `hand` body is the flange rotated
  -45 deg about z.

## Components

```
assets/scene.xml ──> sim/env.py (ArmEnv: model, state, stepping, gravity comp, contacts)
                       ├─ sim/recorder.py (offscreen render -> MP4)
                       └─ sim/motion.py   (time-parametrised joint paths, gripper settle)
kinematics/ik.py (IKSolver: DLS on mj_jac)    kinematics/fk.py (D-H table + stub)
server/limits.py (Workspace, joint limits) -> server/skills.py (RobotSkills: plan, validate, execute)
server/mcp_server.py (MCPServer with the six tools; `llm-arm-server`, stdio)
agent/agent.py (OllamaAgent: MCP tools -> Ollama tools loop); agent/cli.py (`llm-arm-agent`)
benchmark/tasks.py (20 tasks + checks + oracle scripts); benchmark/runner.py (`llm-arm-bench`)
```

### Motion and limits

- Workspace: x in [0.25, 0.75], y in [-0.45, 0.45], z in [0.015, 0.55],
  horizontal radius <= 0.75 m, shrinking above z = 0.35 m to follow the arm's
  reach: r <= 0.088 + sqrt(0.70^2 - (z - 0.1226)^2), 0.64 m at z = 0.55. (With
  the gripper pointing down, the wrist is 0.2104 m above the fingertips and
  0.088 m to the side, and shoulder-to-wrist is at most 0.7194 m; the IK reaches
  exactly that bound, and 0.70 keeps 2 cm away from full stretch. The first
  draft's radius of 0.80 m included poses the arm cannot reach.) The radius
  bound is concave in z, so the region is convex and a straight segment between
  two valid points stays valid. An IK test over a grid confirms the bounds.
- `move_to`: straight line from the current TCP, waypoints every 5 mm, IK
  warm-started along the path with joint limits enforced. Every waypoint must
  converge and consecutive solutions may differ by at most 0.2 rad, or the move
  is refused before anything moves. A refusal names the violated workspace
  bound, the joint that would leave its range, or the unreachable residual.
- Execution: min-jerk time scaling, Cartesian speed <= 0.3 m/s, joint speed
  <= 1 rad/s, position servos track the interpolated path, 0.2 s settle.
- `pick(object_name)`: up to safe height (0.20 m), over, open, down to the cube
  centre, close, lift; yaw chosen from the cube's yaw (mod 90 deg) nearest the
  current gripper yaw. Fails loudly if the fingers don't both touch the cube
  or it doesn't come up with the gripper.
- `place(x, y, yaw=None)`: raycasts down over the held cube's footprint
  (ignoring robot geoms and the held cube) to find the support surface (table,
  bin floor, another cube), descends to 5 mm above it, opens, retreats. Reports
  what the cube ended up on.
- All motion segments of a skill are planned and validated before the first one runs.

### Benchmark

- 20 tasks in three tiers (8 easy, 7 medium, 5 hard): single pick-and-place,
  relational and conditional instructions, stacking, unstacking, sorting,
  swapping, workspace-limit probing.
- Each task: initial cube poses, instruction, `check(env, initial) -> (success, reason)`,
  scripted oracle (a generator of tool calls) proving solvability.
- `llm-arm-bench --model M [--model M2 ...] [--tasks ids] [--no-video] [--out dir]`;
  `--model oracle` plays the scripted solutions through the same agent loop.
  Output: `<out>/<model>/<task>.mp4`, `<out>/<model>/<task>.json` (transcript),
  `<out>/results.json`, and a summary table.

## Testing and CI

- Fast unit tests for each part; skill and benchmark tests run the real physics.
- FK tests compare all 8 frames at ~23 configurations; they skip while the stub
  raises `NotImplementedError`.
- Optional live-Ollama test runs only when `LLM_ARM_OLLAMA_MODEL` is set.
- CI: ruff + pytest on ubuntu-24.04 (Python 3.11-3.14, OSMesa) and windows-latest (3.13).

## Left to the builder

Visual details (lighting, camera framing), exact tolerances inside the stated
behaviour, wording of tool descriptions and the system prompt.
