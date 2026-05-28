#!/usr/bin/env python3
"""Convert ManipArena scraper videos/ action.json data to LeRobot v2.1 format."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FPS = 20
DT = 1.0 / FPS
NUM_LEFT_JOINTS = 7
NUM_RIGHT_JOINTS = 7
CHUNK_SIZE = 1000

# Default action.json series keys (order defines LeRobot vector layout).
DEFAULT_LEFT_JOINT_KEYS: tuple[str, ...] = tuple(f"follow_left_joint_pos_{i}" for i in range(NUM_LEFT_JOINTS))
DEFAULT_RIGHT_JOINT_KEYS: tuple[str, ...] = tuple(f"follow_right_joint_pos_{i}" for i in range(NUM_RIGHT_JOINTS))
DEFAULT_STATE_KEYS: tuple[str, ...] = DEFAULT_LEFT_JOINT_KEYS + DEFAULT_RIGHT_JOINT_KEYS

DEFAULT_VIDEO_KEYS: dict[str, str] = {
    "faceImg.mp4": "observation.images.faceImg",
    "leftImg.mp4": "observation.images.leftImg",
    "rightImg.mp4": "observation.images.rightImg",
}

# Backward-compatible alias.
VIDEO_KEYS = DEFAULT_VIDEO_KEYS

# UI task name -> output folder slug under output/
TASK_OUTPUT_SLUGS: dict[str, str] = {
    "arrange cups in an inverted triangle pattern": "arrange_cup_inverted_triangle",
    "place ring on rod": "put_ring_on_rod",
    "put spoon to bowl": "put_spoon_to_bowl",
    "place glasses on wooden shelf": "put_glasses_on_woodshelf",
    "pour water from bottle into cup": "pour_water_from_bottle",
}


def normalize_task_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def task_name_to_slug(task_name: str) -> str:
    key = normalize_task_text(task_name)
    if key in TASK_OUTPUT_SLUGS:
        return TASK_OUTPUT_SLUGS[key]
    return re.sub(r"[^a-z0-9]+", "_", key).strip("_") or "dataset"


@dataclass(frozen=True)
class LeRobotKeyConfig:
    """Key mapping for action.json -> LeRobot v2.1 parquet/meta.

    Attributes:
        state_keys: action.json `series` keys concatenated into state/action vectors.
        action_column: parquet column name for actions.
        observation_column: parquet column name for observations.
        video_keys: local mp4 filename -> LeRobot video feature key.
    """

    state_keys: tuple[str, ...] = DEFAULT_STATE_KEYS
    action_column: str = "action"
    observation_column: str = "observation.state"
    video_keys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_VIDEO_KEYS))

    @property
    def state_dim(self) -> int:
        return len(self.state_keys)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_keys": list(self.state_keys),
            "action_column": self.action_column,
            "observation_column": self.observation_column,
            "video_keys": dict(self.video_keys),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeRobotKeyConfig:
        state_keys = data.get("state_keys")
        if not state_keys:
            raise ValueError("key config must include non-empty 'state_keys'")
        video_keys = data.get("video_keys") or DEFAULT_VIDEO_KEYS
        return cls(
            state_keys=tuple(str(k) for k in state_keys),
            action_column=str(data.get("action_column", "action")),
            observation_column=str(data.get("observation_column", "observation.state")),
            video_keys={str(k): str(v) for k, v in video_keys.items()},
        )

    @classmethod
    def from_json_file(cls, path: Path) -> LeRobotKeyConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


DEFAULT_KEY_CONFIG = LeRobotKeyConfig()


def parse_state_keys_csv(text: str) -> tuple[str, ...]:
    keys = tuple(k.strip() for k in text.split(",") if k.strip())
    if not keys:
        raise ValueError("state keys list is empty")
    return keys


def resolve_key_config(
    key_config: LeRobotKeyConfig | None = None,
    key_config_path: Path | None = None,
    state_keys: tuple[str, ...] | None = None,
) -> LeRobotKeyConfig:
    if key_config is not None:
        return key_config
    if key_config_path is not None:
        return LeRobotKeyConfig.from_json_file(key_config_path)
    if state_keys is not None:
        return LeRobotKeyConfig(state_keys=state_keys)
    return DEFAULT_KEY_CONFIG


@dataclass(frozen=True)
class EpisodeSource:
    team: str
    task_name: str
    task_id: str
    episode_dir: Path
    episode_suffix: int

    @property
    def action_json(self) -> Path:
        return self.episode_dir / "action.json"


def episode_suffix_from_name(name: str) -> int:
    match = re.search(r"_(\d+)$", name)
    if not match:
        raise ValueError(f"Cannot parse episode suffix from {name!r}")
    return int(match.group(1))


def discover_episodes(videos_root: Path, task_name: str) -> list[EpisodeSource]:
    videos_root = videos_root.resolve()
    episodes: list[EpisodeSource] = []
    for action_path in videos_root.rglob("action.json"):
        try:
            rel = action_path.parent.relative_to(videos_root)
        except ValueError:
            continue
        if len(rel.parts) == 3:
            team, task_id, episode_name = rel.parts
            resolved_task_name = task_name
        elif len(rel.parts) == 4:
            team, folder_task_name, task_id, episode_name = rel.parts
            if folder_task_name != task_name:
                continue
            resolved_task_name = folder_task_name
        else:
            continue
        episodes.append(
            EpisodeSource(
                team=team,
                task_name=resolved_task_name,
                task_id=task_id,
                episode_dir=action_path.parent,
                episode_suffix=episode_suffix_from_name(episode_name),
            )
        )
    episodes.sort(key=lambda e: (e.team, e.task_id, e.episode_suffix))
    return episodes


def extract_observation_state(data: dict[str, Any], key_config: LeRobotKeyConfig) -> np.ndarray:
    series = data["series"]
    cols: list[np.ndarray] = []
    for key in key_config.state_keys:
        if key not in series:
            raise KeyError(f"Missing {key!r} in action.json (configured in state_keys)")
        cols.append(np.asarray(series[key], dtype=np.float32))
    obs = np.column_stack(cols)
    if obs.shape[1] != key_config.state_dim:
        raise ValueError(f"Expected observation dim {key_config.state_dim}, got {obs.shape[1]}")
    return obs


def build_actions_from_observations(obs: np.ndarray) -> np.ndarray:
    if len(obs) == 0:
        return obs.copy()
    actions = np.empty_like(obs)
    if len(obs) == 1:
        actions[0] = obs[0]
        return actions
    actions[:-1] = obs[1:]
    actions[-1] = actions[-2]
    return actions


def build_episode_dataframe(
    obs: np.ndarray,
    actions: np.ndarray,
    episode_index: int,
    global_index_start: int,
    key_config: LeRobotKeyConfig,
) -> pd.DataFrame:
    length = len(obs)
    frame_index = np.arange(length, dtype=np.int64)
    return pd.DataFrame(
        {
            key_config.action_column: [row for row in actions],
            key_config.observation_column: [row for row in obs],
            "timestamp": (frame_index * DT).astype(np.float32),
            "frame_index": frame_index,
            "episode_index": np.full(length, episode_index, dtype=np.int64),
            "index": np.arange(global_index_start, global_index_start + length, dtype=np.int64),
            "task_index": np.zeros(length, dtype=np.int64),
        }
    )


def compute_feature_stats(values: np.ndarray) -> dict[str, list[float] | list[int]]:
    if values.ndim == 1:
        values = values[:, None]
    return {
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "count": [int(values.shape[0])],
    }


def compute_episode_stats(df: pd.DataFrame, episode_index: int, key_config: LeRobotKeyConfig) -> dict[str, Any]:
    action_mat = np.vstack(df[key_config.action_column].values)
    obs_mat = np.vstack(df[key_config.observation_column].values)
    stats: dict[str, Any] = {
        key_config.action_column: compute_feature_stats(action_mat),
        key_config.observation_column: compute_feature_stats(obs_mat),
        "timestamp": compute_feature_stats(df["timestamp"].to_numpy(dtype=np.float32)),
        "frame_index": compute_feature_stats(df["frame_index"].to_numpy(dtype=np.int64)),
        "episode_index": compute_feature_stats(df["episode_index"].to_numpy(dtype=np.int64)),
        "index": compute_feature_stats(df["index"].to_numpy(dtype=np.int64)),
        "task_index": compute_feature_stats(df["task_index"].to_numpy(dtype=np.int64)),
    }
    return {"episode_index": episode_index, "stats": stats}


def build_info_json(total_episodes: int, total_frames: int, key_config: LeRobotKeyConfig) -> dict[str, Any]:
    scalar_feature = {"dtype": "float32", "shape": [1], "names": None}
    int_feature = {"dtype": "int64", "shape": [1], "names": None}
    video_feature = {"dtype": "video", "shape": [480, 640, 3], "names": None}
    vector_feature = {
        "dtype": "float32",
        "shape": [key_config.state_dim],
        "names": list(key_config.state_keys),
    }
    features: dict[str, Any] = {
        key_config.action_column: vector_feature,
        key_config.observation_column: vector_feature,
        "timestamp": scalar_feature,
        "frame_index": int_feature,
        "episode_index": int_feature,
        "index": int_feature,
        "task_index": int_feature,
    }
    for video_key in key_config.video_keys.values():
        features[video_key] = video_feature
    return {
        "codebase_version": "v2.1",
        "robot_type": None,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": total_episodes * len(key_config.video_keys),
        "total_chunks": 1,
        "chunks_size": CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def copy_episode_videos(source: EpisodeSource, output_root: Path, episode_index: int, key_config: LeRobotKeyConfig) -> None:
    chunk_dir = output_root / "videos" / "chunk-000"
    episode_name = f"episode_{episode_index:06d}.mp4"
    for src_name, video_key in key_config.video_keys.items():
        src = source.episode_dir / src_name
        if not src.exists():
            raise FileNotFoundError(f"Missing video {src}")
        dst_dir = chunk_dir / video_key
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / episode_name)


def convert_task(
    videos_root: Path,
    task_name: str,
    output_root: Path,
    copy_videos: bool = True,
    key_config: LeRobotKeyConfig | None = None,
    key_config_path: Path | None = None,
    state_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    cfg = resolve_key_config(key_config, key_config_path, state_keys)
    episodes = discover_episodes(videos_root, task_name)
    if not episodes:
        raise SystemExit(f"No episodes found for task {task_name!r} under {videos_root}")

    data_dir = output_root / "data" / "chunk-000"
    meta_dir = output_root / "meta"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    episodes_meta: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []
    global_index = 0
    total_frames = 0

    for episode_index, source in enumerate(episodes):
        data = json.loads(source.action_json.read_text(encoding="utf-8"))
        obs = extract_observation_state(data, cfg)
        actions = build_actions_from_observations(obs)
        df = build_episode_dataframe(obs, actions, episode_index, global_index, cfg)

        parquet_path = data_dir / f"episode_{episode_index:06d}.parquet"
        df.to_parquet(parquet_path, index=False)

        if copy_videos:
            copy_episode_videos(source, output_root, episode_index, cfg)

        length = len(df)
        episodes_meta.append(
            {
                "episode_index": episode_index,
                "tasks": [task_name],
                "length": length,
            }
        )
        episodes_stats.append(compute_episode_stats(df, episode_index, cfg))

        global_index += length
        total_frames += length
        print(
            f"[{episode_index:02d}] {source.team}/{source.episode_dir.name}: "
            f"{length} frames -> {parquet_path.name}"
        )

    info = build_info_json(len(episodes), total_frames, cfg)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")
    (meta_dir / "key_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_name}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in episodes_meta) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes_stats.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in episodes_stats) + "\n",
        encoding="utf-8",
    )

    summary = {
        "task_name": task_name,
        "output_root": str(output_root),
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "teams": sorted({e.team for e in episodes}),
        "state_keys": list(cfg.state_keys),
        "state_dim": cfg.state_dim,
    }
    print(
        f"done: {summary['total_episodes']} episodes, "
        f"{summary['total_frames']} frames -> {output_root}"
    )
    return summary


def default_task_data_dir(task_name: str, data_root: Path | None = None) -> Path:
    base = data_root or Path("data")
    return base / task_name_to_slug(task_name)


def default_videos_root(task_name: str, data_root: Path | None = None) -> Path:
    return default_task_data_dir(task_name, data_root) / "videos"


def default_output_root(task_name: str, output_dir: Path | None = None) -> Path:
    base = output_dir or Path("output")
    return base / task_name_to_slug(task_name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert scraper videos to LeRobot v2.1 format.")
    ap.add_argument("--data-root", type=Path, default=Path("data"), help="Base data directory for default videos path.")
    ap.add_argument("--videos-root", type=Path, help="Override videos directory. Default: <data-root>/<task_slug>/videos.")
    ap.add_argument(
        "--task-name",
        default="Arrange cups in an inverted triangle pattern",
        help="Exact task folder name under each team directory.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        help="Output LeRobot dataset root. Defaults to output/<task_slug>/.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Base output directory when --output is not set.",
    )
    ap.add_argument(
        "--no-videos",
        action="store_true",
        help="Skip copying mp4 files (parquet/meta only).",
    )
    ap.add_argument(
        "--key-config",
        type=Path,
        help="JSON file defining state_keys, column names, and video_keys mapping.",
    )
    ap.add_argument(
        "--state-keys",
        help="Comma-separated action.json series keys for state/action vectors (overrides default 14 joint keys).",
    )
    return ap.parse_args()


def build_key_config_from_args(args: argparse.Namespace) -> LeRobotKeyConfig:
    state_keys = parse_state_keys_csv(args.state_keys) if args.state_keys else None
    return resolve_key_config(key_config_path=args.key_config, state_keys=state_keys)


def main() -> None:
    args = parse_args()
    output_root = args.output or default_output_root(args.task_name, args.output_dir)
    videos_root = args.videos_root or default_videos_root(args.task_name, args.data_root)
    key_config = build_key_config_from_args(args)
    convert_task(
        videos_root=videos_root,
        task_name=args.task_name,
        output_root=output_root,
        copy_videos=not args.no_videos,
        key_config=key_config,
    )


if __name__ == "__main__":
    main()
