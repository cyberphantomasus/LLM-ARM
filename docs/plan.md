# llm-arm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A repo in which an Ollama model controls a simulated Franka Panda through six MCP tools, with a per-model 20-task benchmark that records MP4s.

**Architecture:** `ArmEnv` wraps the MuJoCo model; `IKSolver` (DLS on `mj_jac`) feeds `RobotSkills`, which plans and validates straight-line top-down motions before executing them; `MCPServer` exposes the skills; `OllamaAgent` loops model tool calls through an `mcp.Client`; the benchmark runs the server in-process to set up, check and record each episode.

**Tech Stack:** Python >= 3.11, mujoco 4.2, numpy 2, mcp 2.4 (`MCPServer`, `Client`), ollama 0.6, imageio + imageio-ffmpeg, pytest + anyio plugin, ruff, hatchling, GitHub Actions.

**Spec:** `docs/design.md`

## Global Constraints

- `requires-python = ">=3.11"`; deps: `mujoco>=4.2`, `numpy>=2.0`, `mcp>=2.4,<3`, `ollama>=0.6`, `imageio>=2.37`, `imageio-ffmpeg>=0.6`, `PyOpenGL>=3.1.7; sys_platform == 'linux'`; dev extra: `pytest>=8`, `ruff>=0.15`.
- Package `llm_arm` under `src/`; console scripts `llm-arm-server`, `llm-arm-agent`, `llm-arm-bench`.
- World frame = base frame, table top z = 0, +x forward, +y robot's left. TCP = `hand` + 0.1034 m on hand z.
- Workspace x [0.25, 0.75], y [-0.45, 0.45], z [0.015, 0.55], radius <= min(0.75, 0.088 + sqrt(0.70^2 - (z - 0.1226)^2)) (0.75 up to z 0.35, 0.64 at z 0.55); safe height 0.20 m.
- Tool names exactly `get_scene`, `move_to`, `pick`, `place`, `open_gripper`, `close_gripper`; yaw in degrees at the MCP boundary.
- MCP tools are `async def`; refusals raise `ToolError` with a message naming the limit.
- Vendored Menagerie files are not edited.
- One commit per part, ending with the `Co-Authored-By` trailer.

## Review Focus

1. A refused move must leave the robot exactly where it was (no partial execution) — test in Task 3 compares qpos before/after.
2. Picking a cube that is rotated (yaw 30-40 deg) must still grasp it — Task 3 test picks a rotated cube.
3. Placing onto an occupied spot (another cube, the bin with a cube in it) must stack, not drop from a wrong height — Task 3 stacking test checks the resulting z.
4. Models send malformed calls (unknown tool, arguments as a JSON string, wrong types) — Task 4 tests each; the loop must continue, not crash.
5. A task's check must not pass before anything moves — Task 5 parametrised t=0 test.

---

### Task 1: Scene, simulation wrapper, recorder (Part 1)

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md` (stub), `src/llm_arm/__init__.py`, `src/llm_arm/assets/scene.xml`, `src/llm_arm/assets/franka_emika_panda/SOURCE.md`, `src/llm_arm/sim/__init__.py`, `src/llm_arm/sim/env.py`, `src/llm_arm/sim/recorder.py`, `tests/conftest.py`
- Test: `tests/test_scene.py`

**Interfaces (produces):**
- `llm_arm.sim.env`: `SCENE_XML: Path`, `ARM_JOINTS: tuple[str, ...]` (joint1..7), `CUBE_NAMES = ("red_cube", "green_cube", "blue_cube")`, `CUBE_HALF = 0.02`, `HOME_QPOS: np.ndarray` (7,), `TCP_OFFSET = 0.1034`, `GRIPPER_OPEN_WIDTH = 0.08`
- `CubePose(x: float, y: float, z: float | None = None, yaw: float = 0.0)` (yaw radians; z None = resting on the table)
- `ObjectState(name: str, pos: np.ndarray, quat: np.ndarray, yaw: float, tilt: float)`
- `class ArmEnv(xml_path=SCENE_XML, gravity_compensation=True)` with `model`, `data`, `reset(cubes: Mapping[str, CubePose] | None = None, settle: float = 0.3)`, `step(n=1)`, `add_step_callback(fn)` / `remove_step_callback(fn)`, `time`, `arm_qpos() -> (7,)`, `set_arm_ctrl(q)`, `set_gripper(width)`, `gripper_width()`, `tcp_pose() -> (pos(3,), mat(3,3))`, `tcp_yaw()`, `object_state(name)`, `objects() -> dict[str, ObjectState]`, `held_object() -> str | None`, `resting_on(name) -> str | None`, `in_bin(name) -> bool`, `bin_info() -> dict`
- `llm_arm.sim.recorder.VideoRecorder(env, path, camera="angled", width=640, height=480, fps=30)` — step callback; `capture()`, `close() -> int` (frames written); context manager
- `tests/conftest.py`: fixtures `env` (fresh `ArmEnv`), `rendering` (skips when an OpenGL probe in a subprocess fails), `anyio_backend` = "asyncio"

- [ ] Write `tests/test_scene.py`: `test_scene_loads_standalone` (nq == 30, nu == 8, bodies link0..7/hand/fingers/table/bin/cubes present); `test_home_pose` (arm qpos == HOME_QPOS, TCP z axis . world z < -0.999, TCP at (0.5545, 0, 0.5211) +/- 2 mm); `test_cubes_rest_on_table` (after 1 s each cube z = 0.02 +/- 1 mm, xy drift < 1 mm); `test_arm_holds_home_with_gravity_compensation` (2 s, max |q - HOME| < 2e-3); `test_gripper_opens_and_closes` (closed < 2 mm, open > 79 mm); `test_reset_places_cubes` (pose and yaw as given, stacked cube z = 0.06); `test_resting_on_and_in_bin`; `test_recorder_writes_mp4` (rendering: 0.5 s at 30 fps -> 15 +/- 1 frames, file readable); `test_vendored_menagerie_is_pinned` (SOURCE.md names `fb36886b`, LICENSE present)
- [ ] Run `pytest tests/test_scene.py` -> fails (no module)
- [ ] Implement scene.xml (bin at (0.45, -0.32), inner 0.16 square, walls 0.07, floor top 0.01; cubes 0.05 kg, condim 4; cameras `angled`, `front`, `top`; offscreen 1280x720), env.py (gravity comp: `qfrc_applied[arm] = qfrc_bias[arm]` before each `mj_step`; queries call `mj_forward` first; held = both finger bodies in contact with the cube), recorder.py (capture when `time >= next_frame`; imageio libx264)
- [ ] Run `pytest tests/test_scene.py` -> all pass; render a still from each camera and look at it
- [ ] Commit "Part 1: MuJoCo tabletop scene with the Menagerie Panda"

### Task 2: Kinematics (Part 2)

**Files:**
- Create: `src/llm_arm/kinematics/__init__.py`, `rotations.py`, `ik.py`, `fk.py`
- Test: `tests/test_ik.py`, `tests/test_fk.py`

**Interfaces (produces):**
- `rotations.top_down_quat(yaw: float) -> (4,)` = (0, cos(yaw/2), sin(yaw/2), 0); `orientation_error(q_target, q_current) -> (3,)` world-frame axis*angle; `mat_to_quat`, `yaw_of(mat) -> float` (atan2(R[1,0], R[0,0])), `wrap_angle`
- `IKResult(q, success, pos_error, rot_error, iterations)`
- `IKSolver(model, body="hand", tcp_offset=(0,0,TCP_OFFSET), joints=ARM_JOINTS, damping=1e-2)`: `lower`, `upper`, `fk(q) -> (pos, mat)`, `jacobian(q) -> (6,7)`, `solve(target_pos, target_quat=None, q_init=None, *, enforce_limits=True, pos_tol=1e-4, rot_tol=1e-3, max_iters=300, rest=HOME_QPOS, rest_gain=0.05) -> IKResult`
- `fk.DHRow(a, d, alpha)`, `FRANKA_DH` (7 rows, Franka's Craig table), `FLANGE = DHRow(0, 0.107, 0)`, `forward_kinematics(q, *, return_all=False)` raises `NotImplementedError`

DLS step (per iteration): limit |e_pos| to 5 cm and |e_rot| to 0.5 rad; `dq = J^T (J J^T + l^2 I)^-1 e` plus `(I - J^+ J) rest_gain (rest - q)`; joints at a limit and pushing outward get their column zeroed and dq recomputed; clip to limits; cap max |dq| at 0.3 rad.

- [ ] Write `tests/test_ik.py`: `test_top_down_quat_axes` (yaw 0: hand z = -Z, hand y = -Y; yaw 90 deg: hand y = +X); `test_orientation_error_known_rotation`; `test_jacobian_matches_finite_differences` (atol 1e-5, 5 random q); `test_ik_reaches_fk_targets` (40 random q in limits, >= 90 % converge from HOME, all converged within tolerances); `test_ik_workspace_grid_reachable` (x {0.25,0.5,0.75} x y {-0.45,0,0.45} x z {0.015,0.2,0.55} within radius 0.8, yaw {0, 45, 90} deg: yaw or yaw+180 converges); `test_ik_respects_joint_limits`; `test_ik_unreachable_reports_failure` (target (2, 0, 0.5): success False, pos_error > 0.5); `test_ik_does_not_touch_env_state`
- [ ] Write `tests/test_fk.py`: `test_dh_table_matches_franka` (always runs); `test_flange_matches_mujoco[q]` and `test_all_frames_match_mujoco[q]` over zero, HOME, ready, 20 seeded random configs (atol 1e-6, frames vs link1..7 and link7 + 0.107 z, all relative to link0); `test_zero_configuration_flange` ((0.088, 0, 0.926)); FK tests skip on `NotImplementedError` with a message pointing at `fk.py`
- [ ] Run -> fail; implement; run -> IK tests pass, FK tests skip
- [ ] Verify the FK tests themselves with a throwaway reference FK in the scratchpad (not committed)
- [ ] Commit "Part 2: DLS inverse kinematics and Franka D-H forward-kinematics stub"

### Task 3: Motion, limits, skills, MCP server (Part 3)

**Files:**
- Create: `src/llm_arm/sim/motion.py`, `src/llm_arm/server/__init__.py`, `__main__.py`, `limits.py`, `skills.py`, `mcp_server.py`
- Test: `tests/test_limits.py`, `tests/test_skills.py`, `tests/test_server.py`

**Interfaces (produces):**
- `motion.min_jerk(s) -> float`; `execute_path(env, qs: (N,7), duration: float, settle=0.2)`; `path_duration(qs, cart_len, v_cart=0.3, qd_max=1.0, t_min=0.4) -> float`; `actuate_gripper(env, width, timeout=1.0) -> float`
- `limits.Workspace(x=(0.25,0.75), y=(-0.45,0.45), z=(0.015,0.55), max_radius=0.75, arm_reach=0.70)`: `max_radius_at(z) -> float`, `violations(p) -> list[str]`, `contains(p)`, `as_dict()`; `joint_violations(q, lower, upper) -> list[str]`
- `skills.SkillError(Exception)`; `RobotSkills(env, ik=None, workspace=Workspace(), safe_height=0.20)`: `move_to(x, y, z, yaw=None) -> dict`, `pick(name) -> dict`, `place(x, y, yaw=None) -> dict`, `open_gripper() -> dict`, `close_gripper() -> dict`, `scene() -> dict` (keys: `frame`, `gripper{position,yaw_deg,opening_m,holding}`, `objects[{name,color,position,yaw_deg,size_m,on,in_bin}]`, `bin{center,inner_size_m,wall_height_m}`, `workspace`, `safe_height_m`)
- `mcp_server.create_server(skills) -> MCPServer`; `main(argv=None)` with `--viewer`, `--record PATH`, `--camera`; `python -m llm_arm.server`

- [ ] Write `tests/test_limits.py` (inside/outside each bound, radius, messages name the axis and bound; joint violations name the joint)
- [ ] Write `tests/test_skills.py`: `test_move_to_reaches_target` (TCP within 3 mm, yaw within 2 deg); `test_move_outside_workspace_is_refused_without_moving` (qpos unchanged to 1e-9); `test_move_beyond_joint_limit_is_refused` (narrow joint1 range, y = 0.4 -> message contains "joint1"); `test_pick_each_cube` (held, lifted to safe height); `test_pick_rotated_cube` (yaw 35 deg); `test_place_in_bin`; `test_stack_blue_on_red` (blue z = red z + 0.04 +/- 5 mm, xy within 1 cm); `test_place_without_holding_is_refused`; `test_pick_unknown_object_is_refused`; `test_scene_reports_state`
- [ ] Write `tests/test_server.py` (anyio, in-process `Client(create_server(...))`): `test_lists_six_tools_with_schemas`; `test_get_scene_json`; `test_refusal_is_tool_error` (is_error, text names the bound, qpos unchanged); `test_pick_and_place_through_mcp`; `test_gripper_tools`; `test_stdio_server_starts` (subprocess via `StdioServerParameters`, list_tools)
- [ ] Run -> fail; implement; run -> pass
- [ ] Commit "Part 3: MCP server with workspace and joint-limit checks"

### Task 4: Ollama agent (Part 4)

**Files:**
- Create: `src/llm_arm/agent/__init__.py`, `agent.py`, `cli.py`, `tests/fakes.py`
- Test: `tests/test_agent.py`

**Interfaces (produces):**
- `ChatClient` protocol: `async chat(*, model, messages, tools, options=None) -> ollama.ChatResponse`
- `ToolCallRecord(name, arguments, result, is_error)`; `AgentResult(final_message, tool_calls, turns, stop_reason: "final_answer" | "max_turns" | "model_error", messages)`
- `mcp_tools_to_ollama(tools) -> list[dict]`; `SYSTEM_PROMPT: str`
- `OllamaAgent(mcp_client, *, model, chat_client=None, host=None, system_prompt=SYSTEM_PROMPT, max_turns=30, temperature=0.0, num_ctx=16384, on_event=None)`: `async run(instruction) -> AgentResult`
- `cli.main(argv=None)`: `llm-arm-agent "instruction" --model M [--host] [--viewer] [--record PATH] [--max-turns N]`
- `tests/fakes.py`: `ScriptedChat(steps)` (each step: list of (tool, args) or a final string); records received messages

- [ ] Write tests: `test_tool_schema_conversion`; `test_scripted_episode_puts_red_cube_in_bin` (real sim); `test_tool_errors_are_fed_back`; `test_unknown_tool_is_reported`; `test_string_arguments_are_parsed`; `test_max_turns_stops`; `test_model_error_stops_cleanly`; `test_cli_over_stdio` (slow); `test_live_ollama` (skipped unless `LLM_ARM_OLLAMA_MODEL`)
- [ ] Run -> fail; implement; run -> pass; smoke-test the CLI against local llama3.1:8b and qwen2.5:3b
- [ ] Commit "Part 4: Ollama tool-calling agent"

### Task 5: Benchmark (Part 5)

**Files:**
- Create: `src/llm_arm/benchmark/__init__.py`, `checks.py`, `tasks.py`, `oracle.py`, `runner.py`
- Test: `tests/test_benchmark.py`

**Interfaces (produces):**
- `CheckResult(success: bool, reason: str)`; checks: `on_table(env, name)`, `near_xy(env, name, xy, tol=0.03)`, `stacked(env, top, bottom)`, `moved(env, name, initial, tol)`
- `Task(id, tier, instruction, initial: dict[str, CubePose], check(env, initial_positions) -> CheckResult, oracle(scene) -> Generator[(tool, args), str, None], max_turns=25)`; `TASKS` (20), `get_task(id)`
- `OracleChatClient(task)` implements `ChatClient`
- `EpisodeResult(...)`; `async run_episode(task, *, model, chat_client=None, video_path=None, camera="angled", width=640, height=480, max_turns=None) -> EpisodeResult`; `run_benchmark(models, tasks, out_dir, *, record=True, host=None) -> list[EpisodeResult]`; `main(argv=None)`

Tasks: easy — bin_red, bin_green, bin_blue (rotated), place_xy, shift_left, stack_blue_on_red, out_of_bin, hold_above; medium — bin_two, closest_to_bin, farthest_from_robot, conditional, replace, unstack, max_reach; hard — clear_table, tower, row, sort_left_right, swap.

- [ ] Write tests: `test_twenty_unique_tasks`; `test_not_solved_at_start[task]`; `test_oracle_solves[task]`; `test_benchmark_writes_results_and_video` (rendering, one task, 320x240); `test_cli` (`--model oracle --tasks bin_red --no-video`)
- [ ] Run -> fail; implement; run -> pass; run one real model on a few tasks
- [ ] Commit "Part 5: 20-task benchmark with success checks and MP4 recordings"

### Task 6: CI and docs (Part 6)

**Files:**
- Create: `.github/workflows/ci.yml`; Modify: `README.md`, `pyproject.toml` (pytest markers)

- [ ] ci.yml: `lint` (ruff check + format check) and `test` matrix (ubuntu-24.04 x 3.11-3.14 with `libosmesa6`, `MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa`; windows-latest x 3.13); pip cache; `pytest`
- [ ] README: install, view the scene, run server/agent/benchmark, writing the FK, test commands
- [ ] Run `ruff check`, `ruff format --check`, full `pytest`; parse ci.yml
- [ ] Commit "Part 6: GitHub Actions CI and README"
