"""Draws the README's animated how-it-works diagram as one self-contained SVG."""

# ruff: noqa: E501 (the SVG markup reads better unbroken)

from __future__ import annotations

import math
import sys
from pathlib import Path

LOOP = 18.0  # seconds
SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, "Cascadia Mono", "SF Mono", Menlo, Consolas, monospace'
BLUE, GREEN, AMBER, VIOLET, WHITE, SOFT = (
    "#7aadff",
    "#4ad678",
    "#f5b84c",
    "#c39bff",
    "#ffffff",
    "#9aa7c9",
)
W, H = 1000, 338
YOU, MODEL = (20, 24, 170, 104), (20, 210, 170, 104)
AGENT, SERVER, SIM = (270, 24, 180, 290), (530, 24, 170, 290), (750, 24, 230, 290)

css: list[str] = []


def frames(name: str, steps: dict[float, str], ease: str = "linear") -> str:
    """A looping animation with one CSS declaration block per moment (seconds)."""
    body = "".join(f"{100 * t / LOOP:.2f}%{{{s}}}" for t, s in sorted(steps.items()))
    css.append(f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {LOOP:g}s {ease} infinite}}")
    return name


def shown(name: str, spans: list[tuple[float, float]], fade: float = 0.3) -> str:
    """Visible only during the given spans."""
    steps = {0.0: "opacity:0", LOOP: "opacity:0"}
    for on, off in spans:
        steps |= {
            on: "opacity:0",
            on + fade: "opacity:1",
            off: "opacity:1",
            min(off + fade, LOOP - 0.01): "opacity:0",
        }
    return frames(name, steps)


def text(
    x: float,
    y: float,
    s: str,
    size: float,
    fill: str = SOFT,
    cls: str = "s",
    weight: int = 400,
    anchor: str = "middle",
    extra: str = "",
) -> str:
    return f'<text x="{x:g}" y="{y:g}" class="{cls}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>'


def box(b: tuple, name: str, lit: list[tuple[float, float]], colour: str) -> str:
    """A node that lights up while it has something to do."""
    at = 'x="{}" y="{}" width="{}" height="{}" rx="14"'.format(*b)
    return (
        f'<rect {at} fill="#141b35" stroke="#2f3a61" stroke-width="1.5"/>'
        f'<rect {at} class="{shown(name, lit, 0.2)}" opacity="0" fill="{colour}" fill-opacity=".07" stroke="{colour}" stroke-width="2.2"/>'
    )


def packet(
    name: str, start: float, end: float, a: tuple, b: tuple, colour: str, label: str = ""
) -> str:
    """A message that travels from ``a`` to ``b`` between two moments."""
    here, there = (f"transform:translate({p[0]:g}px,{p[1]:g}px)" for p in (a, b))
    fade = min(0.2, (end - start) / 4)
    frames(
        name,
        {0: f"{here};opacity:0", start: f"{here};opacity:0", start + fade: f"{here};opacity:1",
         end - fade: f"{there};opacity:1", end: f"{there};opacity:0", LOOP: f"{there};opacity:0"},
        "ease-in-out",
    )  # fmt: skip
    if not label:
        return f'<g class="{name}" opacity="0"><circle r="11" fill="{colour}" fill-opacity=".25"/><circle r="5.5" fill="{colour}"/></g>'
    w = 7.6 * len(label) + 20
    return (
        f'<g class="{name}" opacity="0"><rect x="{-w / 2:.1f}" y="-13" width="{w:.1f}" height="26" rx="13" '
        f'fill="#0b1122" stroke="{colour}" stroke-width="1.6"/>'
        f'<text y="4.5" text-anchor="middle" class="m" font-size="12.5" fill="{colour}">{label}</text></g>'
    )


# --------------------------------------------------------------------------------- the arm

L1, L2, GRIP, SHOULDER = 82.0, 74.0, 30.0, 40.0


def joints(x: float, z: float) -> tuple[float, float, float]:
    """Joint angles (degrees, clockwise) that hold the fingertips at (x, z), pointing down."""
    dx, dz = x, z + GRIP - SHOULDER
    r = math.hypot(dx, dz)
    phi = math.atan2(dx, dz)
    a = phi - math.acos((L1**2 + r**2 - L2**2) / (2 * L1 * r))
    b = phi + math.acos((L2**2 + r**2 - L1**2) / (2 * L2 * r))
    return tuple(map(math.degrees, (a, b - a, math.pi - b)))


def arm(x0: float, y0: float, scale: float, pick: float, place: float) -> str:
    """The robot picks up the red cube at one moment and drops it in the bin at another."""
    cube, bin_x, up, home = 74.0, 130.0, 74.0, (60, 92)
    path = [(0, *home), (pick, *home), (pick + 0.5, cube, up), (pick + 0.9, cube, 9), (pick + 1.15, cube, 9), (pick + 1.6, cube, up),
            (place, cube, up), (place + 0.6, bin_x, up), (place + 0.95, bin_x, 24), (place + 1.15, bin_x, 24), (place + 1.5, bin_x, up),
            (place + 2.4, *home), (LOOP, *home)]  # fmt: skip
    turns = [(t, joints(x, z)) for t, x, z in path]
    for i in range(3):
        frames(
            f"q{i + 1}", {t: f"transform:rotate({q[i]:.2f}deg)" for t, q in turns}, "ease-in-out"
        )
    grab, drop, now = pick + 1.05, place + 1.05, 0.01
    frames(
        "held",
        {
            0: "opacity:0",
            grab: "opacity:0",
            grab + now: "opacity:1",
            drop: "opacity:1",
            drop + now: "opacity:0",
            LOOP: "opacity:0",
        },
    )
    frames(
        "left",
        {
            0: "opacity:1",
            grab: "opacity:1",
            grab + now: "opacity:0",
            LOOP - 0.4: "opacity:0",
            LOOP: "opacity:1",
        },
    )
    frames(
        "done",
        {
            0: "opacity:0",
            drop: "opacity:0",
            drop + now: "opacity:1",
            LOOP - 0.6: "opacity:1",
            LOOP - 0.3: "opacity:0",
            LOOP: "opacity:0",
        },
    )
    grip = {0: 9.5, pick + 0.9: 9.5, grab: 7.6, drop: 7.6, drop + 0.12: 10, LOOP: 9.5}
    for side, sign in (("fl", -1), ("fr", 1)):
        frames(side, {t: f"transform:translate({sign * v}px,0)" for t, v in grip.items()})
    q = joints(*home)
    square = 'width="13" height="13" rx="2" fill="#ff5f55"'

    def link(length: float) -> str:
        ends = f'<line y2="{-length:g}" stroke-linecap="round" '
        return (
            f'{ends}stroke="#93a2c9" stroke-width="17"/>{ends}stroke="#f3f6ff" stroke-width="13"/>'
        )

    joint = '<circle r="8.5" fill="#26304f"/><circle r="4" fill="#8fa3d8"/>'
    finger = '<rect x="-2" y="-31" width="4" height="15" rx="1.5" fill="#8fa3d8"/>'
    hand = (
        '<line y2="-10" stroke="#f3f6ff" stroke-width="9"/><rect x="-14" y="-17" width="28" height="8" rx="3" fill="#dfe6fa"/>'
        f'<g class="fl" transform="translate(-9.5,0)">{finger}</g><g class="fr" transform="translate(9.5,0)">{finger}</g>'
        f'<g class="held" opacity="0"><rect x="-6.5" y="-35" {square}/></g>'
    )
    return (
        f'<g transform="translate({x0:g},{y0:g}) scale({scale})">'
        '<rect x="-34" width="200" height="9" rx="3" fill="#8a6a4d"/><rect x="-34" y="7" width="200" height="3" fill="#5f4835"/>'
        f'<g class="left"><rect x="{cube - 6.5}" y="-13" {square}/></g><rect x="36" y="-13" width="13" height="13" rx="2" fill="#4f8dff"/>'
        f'<g class="done" opacity="0"><rect x="{bin_x - 6.5}" y="-16" {square}/></g>'
        f'<path d="M{bin_x - 21} -21V-1.5H{bin_x + 21}V-21" fill="none" stroke="#7583ad" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<path d="M-19 0L-13 -{SHOULDER - 6:g}H13L19 0Z" fill="#f3f6ff" stroke="#93a2c9" stroke-width="2"/>'
        f'<g transform="translate(0,-{SHOULDER:g})"><g class="q1" transform="rotate({q[0]:.1f})">{link(L1)}'
        f'<g transform="translate(0,-{L1:g})"><g class="q2" transform="rotate({q[1]:.1f})">{link(L2)}'
        f'<g transform="translate(0,-{L2:g})"><g class="q3" transform="rotate({q[2]:.1f})">{hand}</g>{joint}</g></g>{joint}</g></g>{joint}</g></g>'
    )


# ----------------------------------------------------------------------------- the picture


def build() -> str:
    end = LOOP - 0.9
    left, agent_l, agent_r, server_l, server_r, sim_l = (
        YOU[0] + YOU[2],
        AGENT[0],
        AGENT[0] + AGENT[2],
        SERVER[0],
        SERVER[0] + SERVER[2],
        SIM[0],
    )
    y_goal, y_ask, y_say, y_call, y_result = 76, 246, 278, 153, 185
    wires = [(left, agent_l, y_goal), (left, agent_l, y_ask), (left, agent_l, y_say), (agent_r, server_l, y_call), (agent_r, server_l, y_result),
             (server_r, sim_l, y_call), (server_r, sim_l, y_result)]  # fmt: skip
    css.append(
        "@keyframes there{to{stroke-dashoffset:-18}}@keyframes back{to{stroke-dashoffset:18}}"
    )
    css.append(
        ".there{animation:there 1.2s linear infinite}.back{animation:back 1.2s linear infinite}"
    )
    out = []
    for a, b, y in wires:
        way = "back" if y in (y_ask, y_result) else "there"
        out.append(
            f'<path d="M{a} {y}H{b}" class="{way}" stroke="#46548a" stroke-width="2" stroke-dasharray="3 6" stroke-linecap="round"/>'
        )

    cx = YOU[0] + YOU[2] / 2
    out += [
        box(YOU, "nyou", [(0.2, 0.9), (16.9, end)], WHITE),
        text(cx, 58, "You", 17, WHITE, weight=650),
    ]
    out += [
        text(cx, 84, "“Put the red cube", 14, "#c5d0ec"),
        text(cx, 103, "in the bin.”", 14, "#c5d0ec"),
    ]
    out += [
        box(MODEL, "nmodel", [(2.2, 3.3), (9.2, 10.0), (15.3, 15.7)], VIOLET),
        text(cx, 244, "Model in Ollama", 17, WHITE, weight=650),
    ]
    out += [text(cx, 266, "decides the next move", 13)]
    for i in range(3):
        beats = {0.0: "opacity:.25", LOOP: "opacity:.25"}
        for start in (2.3, 9.2):
            for k in range(2):
                t = start + 0.45 * k + 0.15 * i
                beats |= {t: "opacity:.25", t + 0.15: "opacity:1", t + 0.35: "opacity:.25"}
        out.append(
            f'<circle cx="{cx - 14 + 14 * i:g}" cy="290" r="3.6" fill="{VIOLET}" opacity=".25" class="{frames(f"dot{i}", beats)}"/>'
        )

    cx = AGENT[0] + AGENT[2] / 2
    out += [
        box(
            AGENT,
            "nagent",
            [(1.2, 1.5), (4.0, 4.3), (8.3, 8.6), (10.7, 11.0), (14.6, 14.9), (16.2, 16.5)],
            BLUE,
        ),
        text(cx, 58, "Agent", 17, WHITE, weight=650),
    ]
    out += [text(cx, 80, "keeps the conversation", 13)]
    x = AGENT[0] + 16
    log = [(1.2, 112, "Put the red cube", WHITE), (1.2, 130, "in the bin.", WHITE), (4.0, 162, "→ pick(red_cube)", VIOLET), (8.3, 184, "✓ held", GREEN),
           (10.7, 216, "→ place(0.45, …)", VIOLET), (14.6, 238, "✓ in the bin", GREEN), (16.2, 270, "“Done.”", WHITE)]  # fmt: skip
    for i, (t, y, line, colour) in enumerate(log):
        out.append(
            text(x, y, line, 13.5, colour, "m", anchor="start", extra=" ").replace(
                'class="m"', f'class="m {shown(f"l{i}", [(t, end)])}" opacity="0"'
            )
        )

    cx = SERVER[0] + SERVER[2] / 2
    out += [
        box(SERVER, "nserver", [(4.7, 5.2), (7.5, 7.8), (11.4, 11.9), (13.8, 14.1)], AMBER),
        text(cx, 58, "MCP server", 17, WHITE, weight=650),
        text(cx, 80, "six tools", 13),
    ]
    rows = ["get_scene", "move_to", "pick", "place", "open_gripper", "close_gripper"]
    for i, tool in enumerate(rows):
        y = 94 + 28 * i
        at = f'x="{SERVER[0] + 16}" y="{y}" width="{SERVER[2] - 32}" height="23" rx="6"'
        out.append(f'<rect {at} fill="#0f1630" stroke="#35416b"/>')
        out.append(text(cx, y + 16, tool, 12.5, "#c5d0ec", "m"))
        if tool in ("pick", "place"):
            on = [(4.7, 7.6)] if tool == "pick" else [(11.4, 13.9)]
            out.append(
                f'<g class="{shown("t" + tool, on, 0.2)}" opacity="0"><rect {at} fill="#3a2c12" stroke="{AMBER}" stroke-width="1.6"/>{text(cx, y + 16, tool, 12.5, AMBER, "m", 600)}</g>'
            )
    out += [text(cx, 282, "refuses moves the", 12.5), text(cx, 299, "arm can’t make", 12.5)]

    cx = SIM[0] + SIM[2] / 2
    out += [
        box(SIM, "nsim", [(5.3, 7.0), (12.0, 13.4)], GREEN),
        text(cx, 58, "MuJoCo", 17, WHITE, weight=650),
        text(cx, 80, "physics of a Franka Panda", 13),
    ]
    out += [arm(SIM[0] + 44, 288, 1.08, 5.4, 12.0)]

    def hop(a, b, y, back=False, d=22):
        ends = ((a + b) / 2 - d, y), ((a + b) / 2 + d, y)
        return ends[::-1] if back else ends

    out += [packet("p1", 0.4, 1.3, *hop(left, agent_l, y_goal), WHITE, "goal")]
    out += [packet("p2", 1.5, 2.3, *hop(left, agent_l, y_ask, True), BLUE, "history")]
    out += [packet("p3", 3.2, 4.1, *hop(left, agent_l, y_say), VIOLET, "pick")]
    out += [packet("p4", 4.1, 4.9, *hop(agent_r, server_l, y_call), VIOLET, "pick")]
    out += [packet("p5", 4.9, 5.5, *hop(server_r, sim_l, y_call, d=18), GREEN)]
    out += [packet("p6", 7.0, 7.6, *hop(server_r, sim_l, y_result, True, 18), GREEN)]
    out += [packet("p7", 7.6, 8.4, *hop(agent_r, server_l, y_result, True), GREEN, "held")]
    out += [packet("p8", 8.5, 9.3, *hop(left, agent_l, y_ask, True), BLUE, "history")]
    out += [packet("p9", 9.9, 10.8, *hop(left, agent_l, y_say), VIOLET, "place")]
    out += [packet("p10", 10.8, 11.6, *hop(agent_r, server_l, y_call), VIOLET, "place")]
    out += [packet("p11", 11.6, 12.2, *hop(server_r, sim_l, y_call, d=18), GREEN)]
    out += [packet("p12", 13.4, 14.0, *hop(server_r, sim_l, y_result, True, 18), GREEN)]
    out += [packet("p13", 14.0, 14.8, *hop(agent_r, server_l, y_result, True), GREEN, "in bin")]
    out += [packet("p14", 14.8, 15.5, *hop(left, agent_l, y_ask, True), BLUE, "history")]
    out += [packet("p15", 15.6, 16.3, *hop(left, agent_l, y_say), VIOLET, "done")]
    out += [packet("p16", 16.3, 17.1, *hop(left, agent_l, y_goal, True), WHITE, "done")]

    said = "How llm-arm works: you give the agent a goal. It sends the conversation to a model in Ollama, which answers with a tool call. The MCP server checks the call and runs it on the arm in MuJoCo, and the result joins the conversation. This repeats until the model says it is done."
    base = f".s{{font-family:{SANS}}}.m{{font-family:{MONO}}}"
    calm = "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{said}">'
        f"<style>{base}{''.join(css)}{calm}</style>"
        '<defs><linearGradient id="g" x2="0" y2="1"><stop stop-color="#0a0f22"/><stop offset="1" stop-color="#101a38"/></linearGradient></defs>'
        f'<rect width="{W}" height="{H}" rx="18" fill="url(#g)"/>{"".join(out)}</svg>\n'
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(build(), encoding="utf-8", newline="\n")
