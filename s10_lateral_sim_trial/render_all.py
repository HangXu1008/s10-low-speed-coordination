"""Render the three S10 single-axis tests on a common animation timeline."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from render import (
    BACKGROUND,
    BASELINE,
    COORDINATED,
    INK,
    LEG_NAMES,
    MODEL_PATH,
    MUTED,
    PANEL,
    PLOT,
    SECONDARY,
    TRIAL_DIR,
    UNLOADED,
    UNLOADED_BELOW,
    Fonts,
    Trial,
    load_trial,
    mark_heading,
    mark_unloaded_wheels,
    nearest_index,
    setup_camera,
)


WIDTH, HEIGHT = 1100, 930
PANEL_WIDTH = 521
VIEW_WIDTH, VIEW_HEIGHT = 343, 173
CASE_HEIGHT = 267


@dataclass
class Case:
    name: str
    command: float
    trials: tuple[Trial, Trial]
    traces: tuple[np.ndarray, np.ndarray]
    axes: tuple[float, float]
    camera: mujoco.MjvCamera
    velocity_samples: tuple[np.ndarray, np.ndarray]


def load_case(name, directory):
    with (directory / "summary.json").open(encoding="utf-8-sig") as source:
        summary = json.load(source)
    trial_names = ("baseline", "coordinated")
    trials = tuple(load_trial(directory, trial, summary[trial]) for trial in trial_names)
    axis = {"forward": 0, "lateral": 1, "yaw": 2}[name]
    command = np.asarray(trials[0].metrics["command"])
    if (
        not np.allclose(command, trials[1].metrics["command"])
        or command[axis] <= 0
        or np.count_nonzero(np.abs(command) > 1e-8) != 1
    ):
        raise ValueError(f"{directory}: expected matching positive {name} commands")
    traces = []
    samples = []
    field = {"forward": "body_vx_m_s", "lateral": "body_vy_m_s", "yaw": "body_yaw_rad_s"}[name]
    for trial, trial_name in zip(trials, trial_names):
        if name == "forward":
            heading = trial.heading[0]
            direction = np.array([math.cos(heading), math.sin(heading)])
            trace = (trial.positions[:, :2] - trial.positions[0, :2]) @ direction
        elif name == "lateral":
            trace = trial.lateral
        else:
            trace = np.degrees(trial.heading - trial.heading[0])
        traces.append(trace)
        csv_path = directory / f"{trial_name}.csv"
        with csv_path.open(encoding="utf-8-sig") as csv_file:
            columns = csv_file.readline().strip().split(",")
        samples.append(np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=columns.index(field)))
    camera = setup_camera(trials, name)
    if name == "forward":
        # Look from the side so longitudinal travel shows across the image.
        camera.azimuth = 70 + math.degrees(trials[0].heading[0])
    return Case(name, float(command[axis]), trials, tuple(traces), (0, 1), camera, tuple(samples))


def summarize_case(case, duration, measurement_start):
    rate = math.degrees(case.command) if case.name == "yaw" else case.command
    shown = [trace[trial.times <= duration + 1e-9] for trace, trial in zip(case.traces, case.trials)]
    low = min(0.0, rate * duration, *(trace.min() for trace in shown))
    high = max(0.0, rate * duration, *(trace.max() for trace in shown))
    padding = max(0.07 * (high - low), 0.8 if case.name == "yaw" else 0.02)
    case.axes = (low - padding, high + padding)
    means = []
    for trial, velocity in zip(case.trials, case.velocity_samples):
        mask = (trial.sample_times >= measurement_start) & (trial.sample_times <= duration + 1e-9)
        if not mask.any():
            raise ValueError("There are no samples in the common measurement window")
        means.append(float(velocity[mask].mean()))
    return means


def trace_chart(draw, box, case, side, index, duration, accent):
    x, y, w, h = box
    draw.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=PLOT)
    low, high = case.axes
    rate = math.degrees(case.command) if case.name == "yaw" else case.command
    trial = case.trials[side]

    def point(t, value):
        return x + t / duration * w, y + (high - value) / (high - low) * h

    draw.line((point(0, 0), point(duration, 0)), fill="#3b5064", width=1)
    ticks = np.linspace(0.0, duration, 17)
    for start, stop in zip(ticks[::2], ticks[1::2]):
        draw.line((point(start, rate * start), point(stop, rate * stop)), fill=MUTED, width=1)
    trace = case.traces[side]
    coords = [
        point(t, value) for t, value in zip(trial.times[:index + 1], trace[:index + 1]) if t <= duration + 1e-9
    ]
    if len(coords) > 1:
        draw.line(coords, fill=accent, width=2)
    cx, cy = coords[-1]
    draw.ellipse((cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5), fill=accent)


def wheel_load_strip(draw, fonts, x, y, loads, load_scale):
    draw.text((x, y + 2), fonts.label("轮载", "LOAD"), font=fonts(11), fill=MUTED)
    for index, (leg, load) in enumerate(zip(LEG_NAMES, loads)):
        left = x + 54 + index * 112
        color = UNLOADED if load < UNLOADED_BELOW else COORDINATED
        draw.text((left, y), leg.upper(), font=fonts(11, True), fill=SECONDARY)
        draw.text((left + 88, y), f"{load:.0f} N", font=fonts(11, True), fill=color, anchor="ra")
        draw.rounded_rectangle((left, y + 19, left + 88, y + 23), radius=2, fill="#27384a")
        fill = min(1.0, max(0.0, load / load_scale))
        if fill > 0.01:
            draw.rounded_rectangle((left, y + 19, left + 88 * fill, y + 23), radius=2, fill=color)


def render_panel(image, draw, renderer, model, state, wheel_body_ids, fonts,
                 case, side, x, y, t, duration, mean, load_scale):
    trial = case.trials[side]
    accent = BASELINE if side == 0 else COORDINATED
    frame_index = nearest_index(trial.times, t)
    sample_index = nearest_index(trial.sample_times, t)
    value = case.traces[side][frame_index]
    is_yaw = case.name == "yaw"

    draw.rounded_rectangle((x, y, x + PANEL_WIDTH, y + 229), radius=9, fill=PANEL, outline="#233547")
    state.qpos[:] = trial.positions[frame_index]
    state.qvel[:] = trial.velocities[frame_index]
    mujoco.mj_forward(model, state)
    renderer.update_scene(state, camera=case.camera)
    loads = trial.loads[sample_index]
    mark_unloaded_wheels(renderer.scene, state.xpos[wheel_body_ids], loads)
    if is_yaw:
        mark_heading(renderer.scene, state.qpos[:3], trial.heading[frame_index], trial.heading[0] + case.command * t, accent)
    image.paste(Image.fromarray(renderer.render()), (x + 9, y + 9))

    hints = {
        "forward": fonts.label("前进 +X", "FORWARD +X"),
        "lateral": fonts.label("左移 +Y", "LEFT +Y"),
        "yaw": fonts.label("灰色为目标航向", "GRAY: TARGET"),
    }
    hint = hints[case.name]
    hint_width = fonts(11).getlength(hint) + 13
    draw.rounded_rectangle((x + 15, y + 15, x + 15 + hint_width, y + 35), radius=4, fill="#152438")
    draw.text((x + 21, y + 18), hint, font=fonts(11), fill=INK)

    swing = trial.swing[sample_index]
    if 0 <= swing < 4:
        transferring = trial.swing_active is not None and not trial.swing_active[sample_index]
        phase = fonts.label("移重心", "TRANSFER") if transferring else fonts.label("摆动", "SWING")
        caption = f"{phase} · {LEG_NAMES[swing].upper()}"
        right = x + VIEW_WIDTH + 4
        caption_width = fonts(11).getlength(caption) + 12
        draw.rounded_rectangle((right - caption_width, y + 15, right, y + 35), radius=4, fill="#152438")
        draw.text((right - 6, y + 18), caption, font=fonts(11), fill=UNLOADED, anchor="ra")

    details = x + VIEW_WIDTH + 21
    unit = "rad/s" if is_yaw else "m/s"
    draw.text((details, y + 10), fonts.label("实测均值 / 目标", "MEAN / TARGET"), font=fonts(11), fill=SECONDARY)
    draw.text((details, y + 25), f"{mean:+.4f}", font=fonts(23, True), fill=accent)
    draw.text((details, y + 58), f"/ +{case.command:.2f} {unit}", font=fonts(12), fill=SECONDARY)
    names = {
        "forward": fonts.label("累计前进", "X TRAVEL"),
        "lateral": fonts.label("累计左移", "Y TRAVEL"),
        "yaw": fonts.label("累计左转", "YAW ANGLE"),
    }
    result = f"{value:+.2f}°" if is_yaw else f"{value:+.3f} m"
    draw.text((details, y + 83), f"{names[case.name]}  {result}", font=fonts(12, True), fill=INK)
    trace_chart(draw, (details, y + 104, 144, 54), case, side, frame_index, duration, accent)
    draw.text((details, y + 163), "0 s", font=fonts(9), fill=MUTED)
    draw.text((details + 144, y + 163), f"{duration:g} s", font=fonts(9), fill=MUTED, anchor="ra")
    wheel_load_strip(draw, fonts, x + 12, y + 191, loads, load_scale)


def render_frame(renderer, model, state, wheel_body_ids, cases, case_means, t, duration,
                 measurement_start, fonts, load_scale):
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((20, 14), fonts.label("S10 三轴低速对比", "S10 LOW-SPEED THREE-AXIS COMPARISON"),
              font=fonts(31, True), fill=INK)
    describe = fonts.label("MuJoCo 平地 · 各轴独立测试 · 实测均值", "MuJoCo flat ground · separate tests · mean over")
    draw.text((22, 58), f"{describe}  {measurement_start:g}–{duration:g} s", font=fonts(14), fill=SECONDARY)
    draw.text((WIDTH - 22, 23), f"{t:04.2f} / {duration:.2f} s", font=fonts(20, True), fill=INK, anchor="ra")
    legend = fonts.label("虚线目标 · 橙色轮载 <5 N", "Dashed: target · amber load <5 N")
    draw.text((WIDTH - 22, 59), legend, font=fonts(12), fill=SECONDARY, anchor="ra")

    x_positions = (20, WIDTH - 20 - PANEL_WIDTH)
    labels = (fonts.label("原始 PPO + PD", "ORIGINAL PPO + PD"), fonts.label("优化后", "OPTIMIZED"))
    for x, label, accent in zip(x_positions, labels, (BASELINE, COORDINATED)):
        draw.ellipse((x + 1, 91, x + 10, 100), fill=accent)
        draw.text((x + 18, 84), label, font=fonts(19, True), fill=INK)

    case_labels = (
        fonts.label("前进", "FORWARD"),
        fonts.label("左移", "LEFT"),
        fonts.label("原地左转", "TURN LEFT"),
    )
    axis_labels = ("v_x", "v_y", "ω_z")
    for row, (case, title, axis, means) in enumerate(zip(cases, case_labels, axis_labels, case_means)):
        y = 116 + row * CASE_HEIGHT
        unit = "rad/s" if case.name == "yaw" else "m/s"
        draw.text((20, y), f"{title}  {axis} = +{case.command:.2f} {unit}", font=fonts(15, True), fill=SECONDARY)
        for side, x in enumerate(x_positions):
            render_panel(image, draw, renderer, model, state, wheel_body_ids, fonts,
                         case, side, x, y + 23, t, duration, means[side], load_scale)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-dir", type=Path, default=TRIAL_DIR / "results_forward")
    parser.add_argument("--lateral-dir", type=Path, default=TRIAL_DIR / "results")
    parser.add_argument("--yaw-dir", type=Path, default=TRIAL_DIR / "results_yaw")
    parser.add_argument("--output", type=Path, default=TRIAL_DIR / "s10-all-low-speed-comparison.gif")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    if not math.isfinite(args.fps) or not 1.0 <= args.fps <= 30.0:
        parser.error("--fps must be between 1 and 30")

    cases = [
        load_case("forward", args.forward_dir),
        load_case("lateral", args.lateral_dir),
        load_case("yaw", args.yaw_dir),
    ]
    all_trials = [trial for case in cases for trial in case.trials]
    duration = float(min(trial.times[-1] for trial in all_trials))
    measurement_start = max(float(trial.metrics["measurement_start_s"]) for trial in all_trials)
    case_means = [summarize_case(case, duration, measurement_start) for case in cases]
    frame_times = np.append(np.arange(0.0, duration, 1.0 / args.fps), duration)
    all_loads = np.concatenate([trial.loads.ravel() for trial in all_trials])
    load_scale = max(1.0, float(np.percentile(all_loads, 98)))

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    wheel_body_ids = [model.body(f"{leg}_wheel").id for leg in LEG_NAMES]
    fonts = Fonts()
    frames = []
    palette = None
    with mujoco.Renderer(model, height=VIEW_HEIGHT, width=VIEW_WIDTH) as renderer:
        for t in frame_times:
            frame = render_frame(
                renderer, model, data, wheel_body_ids, cases, case_means, t, duration,
                measurement_start, fonts, load_scale
            )
            if palette is None:
                swatch = Image.new("RGB", (WIDTH, HEIGHT + 10), UNLOADED)
                swatch.paste(frame, (0, 0))
                palette = swatch.quantize(colors=192)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))

    milliseconds = max(10, round(100.0 / args.fps) * 10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:],
                   duration=[milliseconds] * (len(frames) - 1) + [700], loop=0, optimize=True)
    print(f"{args.output.resolve()} | {len(frames)} frames | {WIDTH}x{HEIGHT}")


if __name__ == "__main__":
    main()
