#!/usr/bin/env python3
"""One-click pipeline: scrape a ManipArena task and export LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from lerobot_convert import default_output_root, task_name_to_slug
from main import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_DIR, ensure_dirs, maybe_convert_to_lerobot, resolve_data_dir, run


def parse_pipeline_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Scrape all team trajectories for one ManipArena task and export LeRobot v2.1.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--task-name",
        default="Place ring on rod",
        help="ManipArena UI task name (exact folder name under each team).",
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Base data directory; scraped data goes to <data-root>/<task_slug>/.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        help="Override full task data directory (legacy layouts, e.g. data_put_rings).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base directory for LeRobot output datasets.",
    )
    ap.add_argument(
        "--lerobot-output",
        type=Path,
        help="Explicit LeRobot dataset path. Default: output/<task_slug>/.",
    )
    ap.add_argument("--model", help="Only scrape one team/model.")
    ap.add_argument("--evaluation-id", type=int, help="Override ManipArena evaluation id.")
    ap.add_argument("--limit-models", type=int, help="Smoke test: only first N teams.")
    ap.add_argument("--limit-analysis", type=int, help="Smoke test: only first N episodes per task id.")
    ap.add_argument("--dry-run", action="store_true", help="Scrape without downloading mp4 files.")
    ap.add_argument(
        "--download-videos",
        action="store_true",
        help="Download mp4 files during scraping (recommended for full pipeline).",
    )
    ap.add_argument("--lerobot-no-videos", action="store_true", help="LeRobot export without copying mp4.")
    ap.add_argument("--skip-scrape", action="store_true", help="Only convert existing scraped videos.")
    ap.add_argument("--headful", action="store_true", help="Show browser window while scraping.")
    ap.add_argument("--key-config", type=Path, help="LeRobot key mapping JSON (state_keys, column names, video_keys).")
    ap.add_argument("--state-keys", help="Comma-separated action.json series keys for LeRobot state/action vectors.")
    return ap.parse_args(argv)


def build_scrape_args(pargs: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        task_name=pargs.task_name,
        evaluation_id=pargs.evaluation_id,
        model=pargs.model,
        analysis_url=None,
        task_id=None,
        direct_task_id=None,
        task_library_url=None,
        download_videos=pargs.download_videos,
        dry_run=pargs.dry_run,
        limit_models=pargs.limit_models,
        limit_analysis=pargs.limit_analysis,
        headful=pargs.headful,
        data_root=pargs.data_root,
        data_dir=pargs.data_dir,
        to_lerobot=True,
        output_dir=pargs.output_dir,
        lerobot_output=pargs.lerobot_output,
        lerobot_no_videos=pargs.lerobot_no_videos,
        skip_scrape=pargs.skip_scrape,
        key_config=pargs.key_config,
        state_keys=pargs.state_keys,
    )


def main(argv: list[str] | None = None) -> None:
    pargs = parse_pipeline_args(argv)
    out = pargs.lerobot_output or default_output_root(pargs.task_name, pargs.output_dir)
    slug = task_name_to_slug(pargs.task_name)
    task_data_dir = resolve_data_dir(pargs.task_name, pargs.data_root, pargs.data_dir)

    print(f"task:        {pargs.task_name}")
    print(f"data root:   {pargs.data_root}")
    print(f"data dir:    {task_data_dir}")
    print(f"output slug: {slug}")
    print(f"lerobot out: {out}")

    scrape_args = build_scrape_args(pargs)

    if pargs.skip_scrape:
        ensure_dirs(pargs.task_name, pargs.data_root, pargs.data_dir)
        summary = maybe_convert_to_lerobot(scrape_args)
        if not summary:
            raise SystemExit("Conversion produced no output.")
        print(f"done: {summary['total_episodes']} episodes -> {summary['output_root']}")
        return

    if not pargs.download_videos and not pargs.dry_run:
        print("note: enabling --download-videos for full pipeline (action + mp4 + lerobot)")
        scrape_args.download_videos = True

    asyncio.run(run(scrape_args))
    summary = maybe_convert_to_lerobot(scrape_args)
    if summary:
        print(f"pipeline complete: {summary['total_episodes']} episodes -> {summary['output_root']}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
