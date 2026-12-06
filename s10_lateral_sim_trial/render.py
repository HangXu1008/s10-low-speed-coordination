"""Render recorded S10 lateral or yaw trials side by side as a single GIF."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


TRIAL_DIR = Path(__file__).resolve().parent
MODEL_PATH = TRIAL_DIR.parent / "sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml"
LEG_NAMES = ("fl", "fr", "hl", "hr")
UNLOADED_BELOW = 5.0
WIDTH, HEIGHT = 1012, 608
PANEL_WIDTH, PANEL_HEIGHT = 476, 494
VIEW_WIDTH, VIEW_HEIGHT = PANEL_WIDTH - 20, 236

BACKGROUND = "#09131f"
PANEL = "#111e2e"
PLOT = "#0b1725"
INK = "#f1f5f9"
SECONDARY = "#b0c0d4"
MUTED = "#8295a8"
BASELINE = "#56c0f0"
COORDINATED = "#39dec0"
UNLOADED = "#ffb35b"


@dataclass
class Trial:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    sample_times: np.ndarray
    loads: np.ndarray
    wheel_targets: np.ndarray
    wheel_velocities: np.ndarray
    swing: np.ndarray
    swing_active: np.ndarray | None
    lateral: np.ndarray
    heading: np.ndarray
    metrics: dict


def load_trial(results_dir, name, metrics):
    with np.load(results_dir / f"{name}.npz") as capture:
        times = capture["time"]
        positions = capture["qpos"]
        velocities = capture["qvel"]
    csv_path = results_dir / f"{name}.csv"
    with csv_path.open(encoding="utf-8-sig") as csv_file:
        columns = csv_file.readline().strip().split(",")
    fields = ["time_s"]
    fields += [f"wheel_normal_load_n_{leg}" for leg in LEG_NAMES]
    fields += [f"applied_dq_{leg}_wheel" for leg in LEG_NAMES]
    fields += [f"actual_dq_{leg}_wheel" for leg in LEG_NAMES]
    swing_field = next(
        (field for field in ("planned_swing_index", "planned_swing_leg") if field in columns), None
    )
    if swing_field:
        fields.append(swing_field)
    has_swing_active = swing_field is not None and "planned_swing_active" in columns
    if has_swing_active:
        fields.append("planned_swing_active")
    samples = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=[columns.index(field) for field in fields])
    if len(times) < 2 or samples.ndim != 2 or np.any(np.diff(times) <= 0) or np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(f"Invalid timestamps in {name} capture")

    w, x, y, z = positions[:, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    start_yaw = heading[0]
    left = np.array([-math.sin(start_yaw), math.cos(start_yaw)])
    lateral = (positions[:, :2] - positions[0, :2]) @ left
    swing = samples[:, 13].astype(int) if swing_field else np.full(len(samples), -1)
    swing_active = samples[:, 14].astype(bool) if has_swing_active else None
    return Trial(
        times, positions, velocities, samples[:, 0], samples[:, 1:5], samples[:, 5:9],
        samples[:, 9:13], swing, swing_active, lateral, heading, metrics,
    )


def nearest_index(times, t):
    index = int(np.searchsorted(times, t))
    if index == len(times) or (index > 0 and t - times[index - 1] < times[index] - t):
        return index - 1
    return index


class Fonts:
    def __init__(self):
        candidates = (
            (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyhbd.ttc")),
            (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
             Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")),
        )
        self.regular, self.bold = next(
            ((regular, bold if bold.is_file() else regular) for regular, bold in candidates if regular.is_file()),
            (None, None),
        )
        self.cache = {}

    def __call__(self, size, bold=False):
        key = size, bold
        if key not in self.cache:
            path = self.bold if bold else self.regular
            self.cache[key] = ImageFont.truetype(str(path), size) if path else ImageFont.load_default(size=size)
        return self.cache[key]

    def label(self, chinese, english):
        return chinese if self.regular else english


def setup_camera(trials, motion):
    base_positions = np.concatenate([trial.positions[:, :3] for trial in trials])
    lower = base_positions.min(axis=0)
    upper = base_positions.max(axis=0)
    yaw = trials[0].heading[0]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lower + upper) * 0.5
    camera.lookat[2] = 0.205
    camera.azimuth = 24 + math.degrees(yaw)
    camera.elevation = -60 if motion == "yaw" else -23
    camera.distance = max(1.17, 0.94 + 0.70 * np.linalg.norm((upper - lower)[:2]))
    return camera


def mark_unloaded_wheels(scene, wheel_positions, loads):
    for position, load in zip(wheel_positions, loads):
        if load >= UNLOADED_BELOW or scene.ngeom >= scene.maxgeom:
            continue
        marker = position.copy()
        marker[2] += 0.080
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.019, 0.019, 0.019]),
            marker,
            np.eye(3).ravel(),
            np.array([1.0, 0.61, 0.23, 0.95], dtype=np.float32),
        )
        scene.ngeom += 1


def mark_heading(scene, body_position, heading, target, accent):
    arrows = ((target, 0.165, 0.35, SECONDARY), (heading, 0.185, 0.39, accent))
    for angle, height, length, color in arrows:
        if scene.ngeom >= scene.maxgeom:
            break
        start = body_position + [0.0, 0.0, height]
        finish = start + length * np.array([math.cos(angle), math.sin(angle), 0.0])
        geom = scene.geoms[scene.ngeom]
        rgba = np.array([*ImageColor.getrgb(color), 255], dtype=np.float32) / 255
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.ones(3), start, np.eye(3).ravel(), rgba)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, start, finish)
        geom.emission = 0.35
        scene.ngeom += 1


def draw_loads(draw, fonts, x, y, trial, sample_index, scale):
    draw.text((x, y), fonts.label("轮载 N  ·  橙色 <5 N", "NORMAL LOAD N  ·  AMBER <5 N"),
              font=fonts(12), fill=SECONDARY)
    draw.text((x + PANEL_WIDTH - 24, y), fonts.label("轮速  目标 / 实测 rad/s", "WHEEL SPEED  TARGET / ACTUAL rad/s"),
              font=fonts(12), fill=SECONDARY, anchor="ra")
    for index, leg in enumerate(LEG_NAMES):
        left = x + index * 112
        load = float(trial.loads[sample_index, index])
        is_unloaded = load < UNLOADED_BELOW
        is_planned = trial.swing[sample_index] == index
        color = UNLOADED if is_unloaded else COORDINATED
        draw.text((left, y + 24), leg.upper(), font=fonts(13, True),
                  fill=UNLOADED if is_planned else SECONDARY)
        draw.text((left + 94, y + 24), f"{load:.0f} N", font=fonts(13, True), fill=color, anchor="ra")
        draw.rounded_rectangle((left, y + 43, left + 94, y + 47), radius=2, fill="#253647")
        fraction = min(max(load / scale, 0.0), 1.0)
        if fraction > 0.01:
            draw.rounded_rectangle((left, y + 43, left + 94 * fraction, y + 47), radius=2, fill=color)
        target = trial.wheel_targets[sample_index, index]
        measured = trial.wheel_velocities[sample_index, index]
        draw.text((left, y + 53), f"{target:+.2f} / {measured:+.2f}", font=fonts(12), fill=INK)


def trace_and_target(trial, motion):
    if motion == "yaw":
        return np.degrees(trial.heading - trial.heading[0]), math.degrees(trial.metrics["command"][2])
    return trial.lateral, float(trial.metrics["command"][1])


def draw_trace(draw, fonts, x, y, trial, frame_index, accent, trace_range, motion):
    duration = trial.times[-1]
    trace, target = trace_and_target(trial, motion)
    if motion == "yaw":
        title = fonts.label("累计偏航", "CUMULATIVE YAW")
        value = f"{trace[frame_index]:+.2f}°"
        mean = f"{trial.metrics['mean_body_yaw_rad_s']:+.4f} rad/s"
        mean_label = fonts.label("稳态角速度", "MEAN YAW RATE")
    else:
        title = fonts.label("累计左移", "LEFT DISPLACEMENT")
        value = f"{trace[frame_index]:+.3f} m"
        mean = f"{trial.metrics['mean_body_velocity_m_s'][1]:+.4f} m/s"
        mean_label = fonts.label("稳态均速", "MEAN SPEED")
    draw.text((x, y), title, font=fonts(13, True), fill=SECONDARY)
    draw.text((x + fonts(13, True).getlength(title) + 12, y - 2), value, font=fonts(16, True), fill=accent)
    draw.text((x + PANEL_WIDTH - 24, y), mean_label + f"  {mean}",
              font=fonts(12), fill=SECONDARY, anchor="ra")

    x0, yp = x + 2, y + 24
    x1, yb = x + PANEL_WIDTH - 26, y + 92
    ymin, ymax = trace_range

    def point(x_value, y_value):
        return x0 + x_value / duration * (x1 - x0), yb - (y_value - ymin) / (ymax - ymin) * (yb - yp)

    draw.rounded_rectangle((x0, yp, x1, yb), radius=4, fill=PLOT)
    draw.line((point(0, 0), point(duration, 0)), fill="#405267", width=1)
    target_times = np.linspace(0.0, duration, 31)
    for start, finish in zip(target_times[::2], target_times[1::2]):
        draw.line((point(start, target * start), point(finish, target * finish)), fill=MUTED, width=1)
    coords = [point(tx, value) for tx, value in zip(trial.times[:frame_index + 1], trace[:frame_index + 1])]
    if len(coords) > 1:
        draw.line(coords, fill=accent, width=2)
    cursor_x, cursor_y = coords[-1]
    draw.line((cursor_x, yp, cursor_x, yb), fill="#52677c", width=1)
    draw.ellipse((cursor_x - 3, cursor_y - 3, cursor_x + 3, cursor_y + 3), fill=accent)
    draw.text((x0, yb + 3), "0 s", font=fonts(10), fill=MUTED)
    draw.text((x1, yb + 3), f"{duration:g} s", font=fonts(10), fill=MUTED, anchor="ra")


def render_frame(renderer, model, data, camera, wheel_body_ids, trials, t, duration, fonts, load_scale, trace_range, motion):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(frame)
    command = trials[0].metrics["command"]
    if motion == "yaw":
        title = fonts.label("S10 低速原地转向对比", "S10 LOW-SPEED YAW COMPARISON")
        command_value = f"  ω_z = {command[2]:+g} rad/s"
        legend = fonts.label("实线为实测 · 虚线为目标角度", "Solid: measured · dashed: target heading")
    else:
        title = fonts.label("S10 低速横移对比", "S10 LOW-SPEED LATERAL COMPARISON")
        command_value = f"  v_y = {command[1]:+g} m/s"
        legend = fonts.label("实线为实测 · 虚线为目标位移", "Solid: measured · dashed: target displacement")
    draw.text((22, 16), title, font=fonts(31, True), fill=INK)
    draw.text((24, 60), fonts.label("MuJoCo 平地 · 策略输入", "MuJoCo flat ground · command") + command_value,
              font=fonts(14), fill=SECONDARY)
    draw.text((WIDTH - 23, 26), f"{t:04.2f} / {duration:.2f} s", font=fonts(21, True), fill=INK, anchor="ra")
    draw.text((WIDTH - 24, 60), legend, font=fonts(12), fill=SECONDARY, anchor="ra")

    names = (
        fonts.label("原始 PPO + PD", "ORIGINAL PPO + PD"),
        fonts.label("轮腿协同", "COORDINATED"),
    )
    x_positions = (22, WIDTH - 22 - PANEL_WIDTH)
    for x, name, accent, trial in zip(x_positions, names, (BASELINE, COORDINATED), trials):
        y = 88
        draw.rounded_rectangle((x, y, x + PANEL_WIDTH, y + PANEL_HEIGHT + 8), radius=12, fill=PANEL,
                               outline="#223349", width=1)
        draw.ellipse((x + 12, y + 18, x + 21, y + 27), fill=accent)
        draw.text((x + 29, y + 9), name, font=fonts(20, True), fill=INK)

        state_index = nearest_index(trial.times, t)
        sample_index = nearest_index(trial.sample_times, t)
        data.qpos[:] = trial.positions[state_index]
        data.qvel[:] = trial.velocities[state_index]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        mark_unloaded_wheels(renderer.scene, data.xpos[wheel_body_ids], trial.loads[sample_index])
        if motion == "yaw":
            target_heading = trial.heading[0] + command[2] * t
            mark_heading(renderer.scene, data.qpos[:3], trial.heading[state_index], target_heading, accent)
        frame.paste(Image.fromarray(renderer.render()), (x + 10, y + 46))

        swing = trial.swing[sample_index]
        if 0 <= swing < 4:
            transferring = trial.swing_active is not None and not trial.swing_active[sample_index]
            phase = fonts.label("承重转移 · ", "TRANSFER · ") if transferring else fonts.label("计划摆动 · ", "SWING · ")
            draw.text((x + PANEL_WIDTH - 13, y + 14), phase + LEG_NAMES[swing].upper(),
                      font=fonts(13), fill=UNLOADED, anchor="ra")
        if motion == "yaw":
            draw.rounded_rectangle((x + 16, y + 52, x + 146, y + 77), radius=5, fill="#152438")
            draw.text((x + 22, y + 55), fonts.label("彩色 实测 · 灰色 目标", "COLOR actual · GRAY target"),
                      font=fonts(12), fill=INK)
            drift = np.linalg.norm(trial.positions[state_index, :2] - trial.positions[0, :2])
            draw.rounded_rectangle((x + PANEL_WIDTH - 150, y + 52, x + PANEL_WIDTH - 16, y + 77),
                                   radius=5, fill="#152438")
            draw.text((x + PANEL_WIDTH - 22, y + 55), fonts.label("XY 净漂移", "XY DRIFT") + f"  {drift:.3f} m",
                      font=fonts(12), fill=INK, anchor="ra")
        else:
            draw.rounded_rectangle((x + 16, y + 52, x + 109, y + 77), radius=5, fill="#152438")
            draw.text((x + 22, y + 55), fonts.label("← 左移 +Y", "< LEFT +Y"), font=fonts(12), fill=INK)
        draw_loads(draw, fonts, x + 12, y + 293, trial, sample_index, load_scale)
        draw_trace(draw, fonts, x + 12, y + 375, trial, state_index, accent, trace_range, motion)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--motion", choices=("auto", "lateral", "yaw"), default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=float, default=12.5)
    args = parser.parse_args()
    if not math.isfinite(args.fps) or not 1.0 <= args.fps <= 30.0:
        parser.error("--fps must be between 1 and 30")
    results_dir = args.results_dir or TRIAL_DIR / ("results_yaw" if args.motion == "yaw" else "results")
    with (results_dir / "summary.json").open(encoding="utf-8-sig") as source:
        summary = json.load(source)
    trials = [load_trial(results_dir, name, summary[name]) for name in ("baseline", "coordinated")]
    if not np.allclose(trials[0].metrics["command"], trials[1].metrics["command"]):
        raise ValueError("The recorded trial commands do not match")
    motion = args.motion
    if motion == "auto":
        motion = "yaw" if abs(trials[0].metrics["command"][2]) > 1e-8 else "lateral"
    duration = min(trial.times[-1] for trial in trials)
    times = np.append(np.arange(0.0, duration, 1.0 / args.fps), duration)
    output = args.output or results_dir / f"s10-{motion}-comparison.gif"
    output.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    wheel_body_ids = [model.body(f"{leg}_wheel").id for leg in LEG_NAMES]
    camera = setup_camera(trials, motion)
    fonts = Fonts()
    load_scale = max(1.0, float(np.percentile(np.concatenate([trial.loads.ravel() for trial in trials]), 98)))
    traces = [trace_and_target(trial, motion) for trial in trials]
    lower = min(0.0, *(min(values.min(), rate * duration) for values, rate in traces))
    upper = max(0.0, *(max(values.max(), rate * duration) for values, rate in traces))
    padding = max(1.0, 0.07 * (upper - lower)) if motion == "yaw" else 0.025
    trace_range = lower - padding, upper + padding
    frames = []
    palette = None
    with mujoco.Renderer(model, height=VIEW_HEIGHT, width=VIEW_WIDTH) as renderer:
        for t in times:
            frame = render_frame(
                renderer, model, data, camera, wheel_body_ids, trials, t, duration, fonts, load_scale, trace_range, motion
            )
            if palette is None:
                # The unloaded-wheel highlight may not be visible in the first frame.
                swatch = Image.new("RGB", (WIDTH, HEIGHT + 10), UNLOADED)
                swatch.paste(frame, (0, 0))
                palette = swatch.quantize(colors=192)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))

    milliseconds = max(10, round(100.0 / args.fps) * 10)
    frame_durations = [milliseconds] * (len(frames) - 1) + [700]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=frame_durations,
                   loop=0, optimize=True)
    print(f"{output.resolve()} | {len(frames)} frames | {WIDTH}x{HEIGHT}")


if __name__ == "__main__":
    main()
