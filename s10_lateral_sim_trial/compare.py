"""Replay the packaged S10 policy in MuJoCo and compare lateral controllers."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime
from scipy.spatial.transform import Rotation


TRIAL_DIR = Path(__file__).resolve().parent
SDK_DIR = TRIAL_DIR.parent / "sdk_deploy" / "src" / "S10_sdk_deploy"
MODEL_PATH = SDK_DIR / "S10_description" / "s10_mjcf" / "mjcf" / "S10.xml"
POLICY_PATH = SDK_DIR / "policy" / "policy.onnx"
PHYSICS_DT = 0.001
POLICY_STEPS = 20
WARMUP_STEPS = 4000
TRIAL_STEPS = 8000
RAMP_ACTIONS = 150
MEASUREMENT_START = 2.0

JOINT_NAMES = tuple(
    f"{leg}_{joint}" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee", "wheel")
)
WHEELS = np.array([3, 7, 11, 15])
ROBOT_TO_POLICY = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15])
POLICY_TO_ROBOT = np.argsort(ROBOT_TO_POLICY)
JOINT_REFERENCE = np.array(
    [0.05, -0.35, 0.65, 0, -0.05, -0.35, 0.65, 0, 0.05, 0.35, -0.65, 0, -0.05, 0.35, -0.65, 0]
)
ACTION_SCALE = np.tile([0.125, 0.25, 0.25, 5.0], 4)
KP = np.tile([80.0, 80.0, 80.0, 0.0], 4)
KD = np.tile([2.0, 2.0, 2.0, 0.8], 4)


def load_simulation(model_path=MODEL_PATH, policy_path=POLICY_PATH):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = PHYSICS_DT
    actuator_order = tuple(model.actuator(i).name for i in range(model.nu))
    if actuator_order != tuple(f"{joint}_joint" for joint in JOINT_NAMES):
        raise ValueError(f"Unexpected actuator order: {actuator_order}")

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(policy_path), options, providers=["CPUExecutionProvider"])
    return model, session


def initial_data(model):
    data = mujoco.MjData(model)
    # SDK stand height and two 0.18 m links, with the wheel touching flat ground.
    hip = -np.arccos(0.28 / (2 * 0.18))
    stand = np.tile([0.0, hip, -2 * hip, 0.0], 4)
    stand[[9, 10, 13, 14]] *= -1
    data.qpos[:7] = [0.0, 0.0, 0.361, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = stand
    mujoco.mj_forward(model, data)
    return data


def actor_observation(data, command, previous_action):
    sensor_rotation = Rotation.from_quat(data.sensordata[[1, 2, 3, 0]])
    gravity_body = sensor_rotation.apply([0.0, 0.0, -1.0], inverse=True)
    joint_position = data.qpos[7:][ROBOT_TO_POLICY].copy()
    joint_position[12:] = 0
    joint_position -= JOINT_REFERENCE[ROBOT_TO_POLICY]
    joint_velocity = data.qvel[6:][ROBOT_TO_POLICY] * 0.05
    return np.concatenate(
        (data.sensordata[7:10] * 0.25, gravity_body, command, joint_position, joint_velocity, previous_action)
    ).astype(np.float32)


def policy_targets(action, policy_step):
    ramp = min(policy_step / RAMP_ACTIONS, 1.0)
    target = action[POLICY_TO_ROBOT] * ramp * ACTION_SCALE
    q_des = JOINT_REFERENCE + target
    dq_des = np.zeros_like(target)
    q_des[WHEELS] = 0.0
    dq_des[WHEELS] = target[WHEELS]
    return q_des, dq_des, KP * (0.2 + 0.8 * ramp), KD * (1.5 if ramp < 1.0 else 1.0)


def wheel_normal_loads(model, data, wheel_body_ids):
    loads = np.zeros(len(wheel_body_ids))
    contact_force = np.zeros(6)
    for index, contact in enumerate(data.contact):
        body1 = model.geom_bodyid[contact.geom1]
        body2 = model.geom_bodyid[contact.geom2]
        for wheel_index, wheel_body in enumerate(wheel_body_ids):
            if (body1 == wheel_body and body2 == 0) or (body2 == wheel_body and body1 == 0):
                mujoco.mj_contactForce(model, data, index, contact_force)
                loads[wheel_index] += contact_force[0]
    return loads


def csv_columns():
    fields = [
        "time_s", "cmd_vx_m_s", "cmd_vy_m_s", "cmd_yaw_rad_s",
        "base_x_m", "base_y_m", "base_z_m", "roll_rad", "pitch_rad", "yaw_rad",
        "body_vx_m_s", "body_vy_m_s", "body_vz_m_s", "body_yaw_rad_s",
    ]
    for name in ("raw_q", "raw_dq", "raw_kp", "raw_kd", "applied_q", "applied_dq", "applied_kp", "applied_kd"):
        fields.extend(f"{name}_{joint}" for joint in JOINT_NAMES)
    for name in ("actual_q", "actual_dq", "actuator_torque_nm"):
        fields.extend(f"{name}_{joint}" for joint in JOINT_NAMES)
    fields.extend(("planned_swing_leg", "planned_swing_active"))
    fields.extend(f"wheel_normal_load_n_{leg}" for leg in ("fl", "fr", "hl", "hr"))
    return fields


def run_trial(model, session, command, name, capture_states, trial_steps=TRIAL_STEPS):
    data = initial_data(model)
    wheels = [model.body(f"{leg}_wheel").id for leg in ("fl", "fr", "hl", "hr")]
    previous_action = np.zeros(16, dtype=np.float32)
    zero_command = np.zeros(3)
    coordinator = None
    rows = []
    frame_times = []
    frame_positions = []
    frame_velocities = []

    for step in range(WARMUP_STEPS + trial_steps):
        elapsed = (step - WARMUP_STEPS) * PHYSICS_DT
        effective_command = command if step >= WARMUP_STEPS else zero_command
        if step == WARMUP_STEPS:
            start_position = data.qpos[:3].copy()
            start_rotation = Rotation.from_quat(data.qpos[[4, 5, 6, 3]])
            if name == "coordinated":
                from coordinator import LateralCoordinator, YawCoordinator

                coordinator_type = YawCoordinator if YawCoordinator.motion_command(command) else LateralCoordinator
                if coordinator_type is LateralCoordinator and command[0] != 0.0:
                    from coordinator import ForwardCoordinator

                    if ForwardCoordinator.motion_command(command):
                        coordinator_type = ForwardCoordinator
                coordinator = coordinator_type(model, data)

        policy_tick = step % POLICY_STEPS == 0
        if policy_tick:
            if capture_states and step >= WARMUP_STEPS:
                frame_times.append(elapsed)
                frame_positions.append(data.qpos.copy())
                frame_velocities.append(data.qvel.copy())
            observation = actor_observation(data, effective_command, previous_action)
            previous_action = session.run(["actions"], {"obs": observation[None, :]})[0][0]
            raw_targets = policy_targets(previous_action, step // POLICY_STEPS)
            applied_targets = raw_targets
            if coordinator is not None:
                applied_targets = coordinator.apply(
                    data, elapsed, effective_command, *(target.copy() for target in raw_targets)
                )

        q_des, dq_des, kp, kd = applied_targets
        data.ctrl[:] = kp * (q_des - data.qpos[7:]) + kd * (dq_des - data.qvel[6:])
        mujoco.mj_step(model, data)
        if not policy_tick or step < WARMUP_STEPS:
            continue

        pose_rotation = Rotation.from_quat(data.qpos[[4, 5, 6, 3]])
        body_rpy = pose_rotation.as_euler("xyz")
        body_velocity = pose_rotation.apply(data.qvel[:3], inverse=True)
        sample_time = elapsed + PHYSICS_DT
        swing_leg = getattr(coordinator, "swing_leg", None)
        swing_active = getattr(coordinator, "swing_active", False)
        rows.append(np.concatenate((
            [sample_time], effective_command, data.qpos[:3], body_rpy, body_velocity, data.sensordata[9:10],
            *raw_targets, *applied_targets, data.qpos[7:], data.qvel[6:], data.actuator_force,
            [-1 if swing_leg is None else swing_leg, swing_active],
            wheel_normal_loads(model, data, wheels),
        )))

    final_rotation = Rotation.from_quat(data.qpos[[4, 5, 6, 3]])
    start_yaw = start_rotation.as_euler("xyz")[2]
    final_yaw = final_rotation.as_euler("xyz")[2]
    displacement = Rotation.from_euler("z", start_yaw).apply(data.qpos[:3] - start_position, inverse=True)
    rows = np.asarray(rows)
    yaw_trace = np.unwrap(np.r_[start_yaw, rows[:, 9], final_yaw])
    net_drift = float(np.linalg.norm(displacement[:2]))
    sampled_excursion = float(np.linalg.norm(rows[:, 4:6] - start_position[:2], axis=1).max())
    window = rows[rows[:, 0] >= MEASUREMENT_START]
    wheel_loads = window[:, -4:]
    loaded_wheels = np.count_nonzero(wheel_loads > 1.0, axis=1)
    swing_rows = np.flatnonzero(window[:, -5] > 0.5)
    swing_legs = window[swing_rows, -6].astype(int)
    swing_loads = wheel_loads[swing_rows, swing_legs]
    trial_duration = round(trial_steps * PHYSICS_DT, 3)
    metrics = {
        "command": command.tolist(),
        "trial_duration_s": trial_duration,
        "measurement_start_s": MEASUREMENT_START,
        "measurement_samples": len(window),
        "mean_body_velocity_m_s": window[:, 10:13].mean(axis=0).tolist(),
        "body_velocity_std_m_s": window[:, 10:13].std(axis=0).tolist(),
        "mean_body_yaw_rad_s": float(window[:, 13].mean()),
        "body_yaw_rate_std_rad_s": float(window[:, 13].std()),
        "displacement_start_frame_m": displacement.tolist(),
        "net_planar_drift_m": net_drift,
        "peak_planar_excursion_m": max(net_drift, sampled_excursion),
        "yaw_change_rad": float(yaw_trace[-1] - yaw_trace[0]),
        "minimum_height_m": float(rows[:, 6].min()),
        "peak_abs_roll_pitch_rad": np.abs(rows[:, 7:9]).max(axis=0).tolist(),
        "mean_wheel_normal_load_n": wheel_loads.mean(axis=0).tolist(),
        "fraction_at_least_three_wheels_above_1n": float((loaded_wheels >= 3).mean()),
        "fraction_all_wheels_above_1n": float((loaded_wheels == 4).mean()),
        "fraction_planned_swing_below_8n": float((swing_loads < 8.0).mean()) if len(swing_loads) else None,
    }
    frames = {}
    if capture_states:
        frame_times.append(trial_duration)
        frame_positions.append(data.qpos.copy())
        frame_velocities.append(data.qvel.copy())
        frames = {"time": frame_times, "qpos": frame_positions, "qvel": frame_velocities}
    return rows, metrics, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("baseline", "coordinated", "both"), default="both")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "YAW"), default=(0.0, 0.05, 0.0))
    parser.add_argument("--duration", type=float, default=TRIAL_STEPS * PHYSICS_DT, help="Command duration in seconds.")
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to results_yaw for yaw, results_forward for forward, or results."
    )
    parser.add_argument("--capture-states", action="store_true", help="Save MuJoCo states for rendering without rerunning.")
    args = parser.parse_args()
    command = np.array(args.command)
    if not np.isfinite(command).all():
        parser.error("command values must be finite")
    if not np.isfinite(args.duration) or round(args.duration / PHYSICS_DT) * PHYSICS_DT <= MEASUREMENT_START:
        parser.error(f"duration must leave at least one sample after {MEASUREMENT_START} seconds")
    trial_steps = round(args.duration / PHYSICS_DT)

    if args.controller == "both":
        trial_names = ("baseline", "coordinated")
    else:
        trial_names = (args.controller,)
    output_dir = args.output_dir
    if output_dir is None:
        if command[2] != 0.0:
            output_dir = TRIAL_DIR / "results_yaw"
        elif command[0] != 0.0:
            output_dir = TRIAL_DIR / "results_forward"
        else:
            output_dir = TRIAL_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    model, session = load_simulation()

    summary = {}
    for name in trial_names:
        rows, metrics, frames = run_trial(model, session, command, name, args.capture_states, trial_steps)
        np.savetxt(
            output_dir / f"{name}.csv", rows, fmt="%.9g", delimiter=",", header=",".join(csv_columns()), comments=""
        )
        if args.capture_states:
            np.savez_compressed(output_dir / f"{name}.npz", **frames)
        summary[name] = metrics

    result_json = json.dumps(summary, indent=2)
    summary_name = "summary.json" if args.controller == "both" else f"{args.controller}_summary.json"
    (output_dir / summary_name).write_text(result_json + "\n", encoding="utf-8")
    print(result_json)


if __name__ == "__main__":
    main()
