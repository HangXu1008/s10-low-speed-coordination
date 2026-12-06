"""Compare fixed single-axis S10 commands on flat ground from 0.05 to 1.00 SI."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from compare import (
    MEASUREMENT_START, MODEL_PATH, POLICY_PATH, SDK_DIR, TRIAL_DIR, csv_columns,
    load_simulation, run_trial,
)
from coordinator import ForwardCoordinator, LateralCoordinator, YawCoordinator


AXES = ("linear_x", "linear_y", "angular_yaw")
SPEEDS = sorted({step / 20 for step in range(1, 21)} | {0.06, 0.07, 0.075, 0.076, 0.08})
COORDINATORS = (ForwardCoordinator, LateralCoordinator, YawCoordinator)
AXIS_COLUMNS = tuple(csv_columns().index(field) for field in ("body_vx_m_s", "body_vy_m_s", "body_yaw_rad_s"))

_model = None
_session = None


def initialize_worker(sdk_dir):
    global _model, _session
    model_path = sdk_dir / MODEL_PATH.relative_to(SDK_DIR)
    policy_path = sdk_dir / POLICY_PATH.relative_to(SDK_DIR)
    _model, _session = load_simulation(model_path, policy_path)


def evaluate_pair(task):
    axis, speed = task
    command = np.zeros(len(AXES))
    command[axis] = speed
    result = {
        "axis": AXES[axis],
        "target": speed,
        "unit": "rad/s" if axis == 2 else "m/s",
        "coordination_active": bool(COORDINATORS[axis].motion_command(command)),
    }
    recordings = []
    for controller in ("baseline", "coordinated"):
        rows, metrics, _ = run_trial(_model, _session, command, controller, capture_states=False)
        if not np.isfinite(rows).all():
            raise ValueError(f"Non-finite samples for {AXES[axis]} at {speed} with {controller}")
        recordings.append(rows)
        samples = rows[rows[:, 0] >= MEASUREMENT_START, AXIS_COLUMNS[axis]]
        mean = float(samples.mean())
        result[f"{controller}_mean"] = mean
        result[f"{controller}_relative_error_pct"] = 100 * (mean - speed) / speed
        result[f"{controller}_std"] = float(samples.std())
        result[f"{controller}_rmse"] = float(np.sqrt(np.mean((samples - speed)**2)))
        result[f"{controller}_body_vx_m_s"] = metrics["mean_body_velocity_m_s"][0]
        result[f"{controller}_body_vy_m_s"] = metrics["mean_body_velocity_m_s"][1]
        result[f"{controller}_body_yaw_rad_s"] = metrics["mean_body_yaw_rad_s"]
        result[f"{controller}_min_height_m"] = metrics["minimum_height_m"]
        result[f"{controller}_peak_roll_pitch_deg"] = float(np.rad2deg(max(metrics["peak_abs_roll_pitch_rad"])))
    result["identical_sampled_trace"] = bool(np.array_equal(*recordings))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-dir", type=Path, default=SDK_DIR, help="Directory containing the upstream S10 SDK assets.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of parallel workers.")
    parser.add_argument("--output", type=Path, default=TRIAL_DIR / "speed-sweep.csv")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    tasks = [(axis, speed) for speed in SPEEDS for axis in range(len(AXES))]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_worker, initargs=(args.sdk_dir,)) as workers:
        results = list(workers.map(evaluate_pair, tasks))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} paired cases to {args.output}")


if __name__ == "__main__":
    main()
