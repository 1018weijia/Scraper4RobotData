#!/usr/bin/env python3
"""Compare left-arm joint angles from ManipArena action.json vs parquet reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUM_JOINTS = 7
PARQUET_OBS_COL = "observation.state"
PARQUET_DIM_START = 14


def load_action_joints(action_path: Path) -> tuple[np.ndarray, list[np.ndarray], dict]:
    data = json.loads(action_path.read_text(encoding="utf-8"))
    series = data["series"]
    timestamps = np.asarray(series["timestamp"], dtype=np.float64)
    time_s = (timestamps - timestamps[0]) / 1e9

    joints: list[np.ndarray] = []
    for i in range(NUM_JOINTS):
        key = f"follow_left_joint_pos_{i}"
        if key not in series:
            raise KeyError(f"Missing key {key!r} in {action_path}")
        joints.append(np.asarray(series[key], dtype=np.float64))

    meta = {
        "analysis_url": data.get("analysis_url", ""),
        "task_name": data.get("task_name", ""),
        "task_id": data.get("task_id", ""),
        "num_steps": len(time_s),
        "duration_s": float(time_s[-1]) if len(time_s) else 0.0,
    }
    return time_s, joints, meta


def load_parquet_joints(
    parquet_path: Path,
    dim_start: int = PARQUET_DIM_START,
    num_joints: int = NUM_JOINTS,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    df = pd.read_parquet(parquet_path)
    if PARQUET_OBS_COL not in df.columns:
        raise KeyError(f"Missing column {PARQUET_OBS_COL!r} in {parquet_path}")
    if "timestamp" not in df.columns:
        raise KeyError(f"Missing column 'timestamp' in {parquet_path}")

    obs = np.vstack(df[PARQUET_OBS_COL].values)
    dim_end = dim_start + num_joints
    if obs.shape[1] < dim_end:
        raise ValueError(
            f"{parquet_path} observation.state has dim {obs.shape[1]}, need >= {dim_end}"
        )

    time_s = np.asarray(df["timestamp"].values, dtype=np.float64)
    joints = [obs[:, dim_start + i] for i in range(num_joints)]

    meta = {
        "num_steps": len(time_s),
        "duration_s": float(time_s[-1] - time_s[0]) if len(time_s) else 0.0,
        "obs_dim": obs.shape[1],
    }
    return time_s, joints, meta


def plot_joint_comparison(
    action_path: Path,
    parquet_path: Path,
    output_path: Path | None = Path("joint_comparison.png"),
    show: bool = False,
) -> Path | None:
    action_time, action_joints, action_meta = load_action_joints(action_path)
    parquet_time, parquet_joints, parquet_meta = load_parquet_joints(parquet_path)

    max_duration = max(action_meta["duration_s"], parquet_meta["duration_s"])

    fig, axes = plt.subplots(NUM_JOINTS, 1, figsize=(12, 16), sharex=True)
    if NUM_JOINTS == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        dim = PARQUET_DIM_START + i
        ax.plot(
            action_time,
            action_joints[i],
            color="#1f77b4",
            linewidth=1.2,
            label="ManipArena action",
        )
        ax.plot(
            parquet_time,
            parquet_joints[i],
            color="#ff7f0e",
            linewidth=1.2,
            linestyle="--",
            label=f"Parquet ref (dim {dim})",
        )
        ax.set_ylabel("rad")
        ax.set_title(f"follow_left_joint_pos_{i}  vs  observation.state[{dim}]")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max_duration)
        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    title_parts = [
        "Left arm joint comparison",
        action_meta.get("task_name") or action_meta.get("task_id") or "",
    ]
    fig.suptitle("\n".join(p for p in title_parts if p), fontsize=13)
    fig.tight_layout()

    saved: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        saved = output_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"action:  {action_meta['num_steps']} steps, {action_meta['duration_s']:.2f} s")
    print(f"parquet: {parquet_meta['num_steps']} steps, {parquet_meta['duration_s']:.2f} s")
    print(f"x-axis:  0 – {max_duration:.2f} s")
    if saved:
        print(f"saved:   {saved}")

    return saved


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare left-arm joint angles from two sources.")
    ap.add_argument("--action", type=Path, default=Path("test_action.json"))
    ap.add_argument("--parquet", type=Path, default=Path("episode_000001.parquet"))
    ap.add_argument("--output", type=Path, default=Path("joint_comparison.png"))
    ap.add_argument("--no-output", action="store_true", help="Do not save figure to file.")
    ap.add_argument("--show", action="store_true", help="Show interactive plot window.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    plot_joint_comparison(
        action_path=args.action,
        parquet_path=args.parquet,
        output_path=None if args.no_output else args.output,
        show=args.show,
    )


if __name__ == "__main__":
    main()
