from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse, parse_qs, unquote

import requests
import urllib3
from playwright.async_api import async_playwright, Page, Response
from tqdm import tqdm

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://maniparena.com"
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ROOT / "data"
DEFAULT_OUTPUT_DIR = ROOT / "output"


@dataclass
class ScraperPaths:
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    videos_dir: Path
    log_dir: Path

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> ScraperPaths:
        return cls(
            data_dir=data_dir,
            raw_dir=data_dir / "raw",
            processed_dir=data_dir / "processed",
            videos_dir=data_dir / "videos",
            log_dir=ROOT / "logs",
        )


PATHS = ScraperPaths.from_data_dir(DEFAULT_DATA_ROOT)

VIDEO_NAMES = ("leftImg.mp4", "faceImg.mp4", "rightImg.mp4")

# ManipArena evaluation id -> API alias (from /evaluation/info/{id}).
EVALUATION_ALIASES: dict[int, str] = {
    1: "arrange_cup_inverted_triangle",
    2: "sort_headphone",
    3: "put_spoon_to_bowl",
    4: "put_glasses_on_woodshelf",
    5: "put_ring_on_rod",
    6: "put_items_into_drawer",
    7: "pick_items_into_basket",
    8: "pour_water_from_bottle",
    9: "insert_wireline",
    10: "put_stationery_in_case",
}

# English UI task name -> evaluation id (authoritative when matched).
KNOWN_TASK_EVALUATIONS: dict[str, int] = {
    "place ring on rod": 5,
    "arrange cups in an inverted triangle pattern": 1,
    "put spoon to bowl": 3,
    "place glasses on wooden shelf": 4,
    "pour water from bottle into cup": 8,
}


def normalize_task_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def resolve_target_evaluation_id(target_task_name: str) -> int | None:
    key = normalize_task_text(target_task_name)
    if key in KNOWN_TASK_EVALUATIONS:
        return KNOWN_TASK_EVALUATIONS[key]
    # Lightweight keyword fallback for common tasks.
    if "ring" in key and "rod" in key:
        return 5
    if "cup" in key and "inverted" in key and "triangle" in key:
        return 1
    if "spoon" in key and "bowl" in key:
        return 3
    if "glasses" in key and "shelf" in key:
        return 4
    if "pour" in key and "water" in key:
        return 8
    return None


def task_files_blob(task: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in task.get("task_files") or []:
        if not isinstance(item, dict):
            continue
        parts.append(str(item.get("file_name", "")))
        parts.append(str(item.get("obs_key", "")))
    return normalize_task_text(" ".join(parts))


def task_record_matches_target(
    target_task_name: str,
    task: dict[str, Any],
    evaluation_id: int | None,
) -> bool:
    """Match API task rows to a ManipArena Task Name.

    Leaderboard model name is only used to open model-task pages. Internal API
    task_name values may differ (Hello vs Hello_test vs Hello_tabletop).
    """
    if evaluation_id is not None:
        if str(task.get("evaluation")) == str(evaluation_id):
            return True
        alias = EVALUATION_ALIASES.get(evaluation_id, "")
        if alias:
            blob = task_files_blob(task)
            if alias in blob or alias.replace("_", " ") in blob:
                return True
        # Many pending tasks reuse the same English description across evaluations;
        # when we know the evaluation id, do not fall back to loose text matching.
        return False

    target_norm = normalize_task_text(target_task_name)
    if not target_norm:
        return False

    text_blob = normalize_task_text(
        " ".join(str(task.get(k, "")) for k in ["task_name", "description", "robot_name", "model_type"])
    )
    if target_norm in text_blob:
        return True

    # Description wording differs from UI title, e.g. "into ... formation" vs "in ... pattern".
    target_tokens = [t for t in target_norm.split() if len(t) > 2]
    if target_tokens:
        overlap = sum(1 for token in target_tokens if token in text_blob)
        if overlap >= max(3, int(len(target_tokens) * 0.6)):
            return True

    return False


def table_task_name_matches(target_task_name: str, row_task_name: str) -> bool:
    target_norm = normalize_task_text(target_task_name)
    row_norm = normalize_task_text(row_task_name)
    if not target_norm or not row_norm:
        return False
    return target_norm == row_norm or target_norm in row_norm or row_norm in target_norm


def resolve_data_dir(task_name: str, data_root: Path | None = None, data_dir: Path | None = None) -> Path:
    """Resolve per-task data directory: data/<task_slug>/ by default."""
    if data_dir is not None:
        return data_dir
    from lerobot_convert import default_task_data_dir

    return default_task_data_dir(task_name, data_root)


def ensure_dirs(task_name: str, data_root: Path | None = None, data_dir: Path | None = None) -> ScraperPaths:
    global PATHS
    resolved = resolve_data_dir(task_name, data_root, data_dir)
    PATHS = ScraperPaths.from_data_dir(resolved)
    for p in [PATHS.raw_dir, PATHS.processed_dir, PATHS.videos_dir, PATHS.log_dir]:
        p.mkdir(parents=True, exist_ok=True)
    append_log(f"data directory: {PATHS.data_dir}")
    return PATHS


def safe_name(text: str) -> str:
    text = (text or "unknown").strip()
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text)
    text = re.sub(r"\s+", " ", text)
    return text[:180] or "unknown"


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append_log(msg: str) -> None:
    PATHS.log_dir.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    (PATHS.log_dir / "run.log").open("a", encoding="utf-8").write(line)
    print(line, end="")


def task_numeric_id(task_id: str) -> str:
    m = re.search(r"(\d+)$", task_id or "")
    return m.group(1) if m else task_id


def analysis_folder_name(task_id: str, analysis_url: str) -> str:
    parsed = urlparse(analysis_url)
    aid = parse_qs(parsed.query).get("id", [""])[0]
    if not aid:
        return safe_name(task_id)
    num = task_numeric_id(task_id)
    # Website IDs are usually 556_0 while user wants REAL-G556_0.
    if num and aid.startswith(f"{num}_"):
        return f"{task_id}_{aid.split('_', 1)[1]}"
    return aid


@dataclass
class MatchedTask:
    model_name: str
    task_id: str
    task_name: str
    type: str | None
    environment: str | None
    task_library_url: str


class NetworkCapture:
    def __init__(self) -> None:
        self.mp4_urls: list[str] = []
        self.json_payloads: list[dict[str, Any]] = []

    async def handle_response(self, response: Response) -> None:
        url = response.url
        if ".mp4" in url and url not in self.mp4_urls:
            self.mp4_urls.append(url)
        try:
            headers = response.headers
            ctype = headers.get("content-type", "")
            if "application/json" in ctype or url.endswith(".json") or "/api/" in url:
                payload = await response.json()
                self.json_payloads.append({"url": url, "payload": payload})
        except Exception:
            pass


async def goto(page: Page, url: str, timeout: int = 60000) -> None:
    append_log(f"open {url}")
    await page.goto(url, wait_until="domcontentloaded", timeout=timeout)
    try:
        await page.wait_for_load_state("networkidle", timeout=15000)
    except Exception:
        pass
    await page.wait_for_timeout(1200)


async def extract_table_rows(page: Page) -> list[dict[str, str]]:
    """Generic table extractor: maps header cells to row cells."""
    return await page.evaluate(
        """
        () => {
          const tables = Array.from(document.querySelectorAll('table'));
          const out = [];
          for (const table of tables) {
            const headerCells = Array.from(table.querySelectorAll('thead th')).map(x => x.innerText.trim());
            let headers = headerCells;
            const bodyRows = Array.from(table.querySelectorAll('tbody tr'));
            const rows = bodyRows.length ? bodyRows : Array.from(table.querySelectorAll('tr')).slice(headers.length ? 0 : 1);
            if (!headers.length) {
              const first = table.querySelector('tr');
              headers = first ? Array.from(first.querySelectorAll('th,td')).map(x => x.innerText.trim()) : [];
            }
            for (const tr of rows) {
              const cells = Array.from(tr.querySelectorAll('td'));
              if (!cells.length) continue;
              const row = {};
              cells.forEach((td, i) => {
                const key = headers[i] || `col_${i}`;
                row[key] = td.innerText.trim();
                const a = td.querySelector('a[href]');
                if (a) row[`${key}__href`] = a.href;
                const btn = td.querySelector('button');
                if (btn) row[`${key}__button`] = btn.innerText.trim();
              });
              out.push(row);
            }
          }
          return out;
        }
        """
    )


async def scrape_leaderboard_models(page: Page, limit: int | None = None) -> list[str]:
    await goto(page, BASE_URL)

    # Click through "View Full Leaderboard" first; homepage initially shows only top 8.
    try:
        full = page.get_by_text(re.compile(r"View Full Leaderboard", re.I))
        if await full.count() > 0:
            await full.first.click(timeout=5000)
            await page.wait_for_timeout(2500)
    except Exception:
        pass

    rows = await extract_table_rows(page)
    save_json(PATHS.raw_dir / "leaderboard_rows.json", rows)
    models: list[str] = []
    for row in rows:
        for k, v in row.items():
            if k.lower().strip() == "model" or "model" == k.lower().strip():
                if v and v not in models:
                    models.append(v)
        # fallback: any key containing model
        for k, v in row.items():
            if "model" in k.lower() and "href" not in k.lower() and v and v not in models:
                models.append(v)

    # The homepage leaderboard is rendered by divs, not <table>.
    # Its row text is usually: rank, model, team/person, institution, success rate, score.
    if not models:
        div_models = await page.evaluate(
            """
            () => {
              const root = document.querySelector('#leaderboard') || document.body;
              const items = Array.from(root.querySelectorAll('div[class*=leaderboardItem]'));
              const out = [];
              for (const item of items) {
                const lines = item.innerText.split('\\n').map(x => x.trim()).filter(Boolean);
                if (lines.length >= 2 && /^\\d+$/.test(lines[0])) out.push(lines[1]);
              }
              return Array.from(new Set(out));
            }
            """
        )
        models.extend([m for m in div_models if m and m not in models])

    if not models:
        text_models = await page.evaluate(
            """
            () => {
              const root = document.querySelector('#leaderboard');
              if (!root) return [];
              const lines = root.innerText.split('\\n').map(x => x.trim()).filter(Boolean);
              const out = [];
              for (let i = 0; i < lines.length - 1; i++) {
                if (/^\\d+$/.test(lines[i]) && !/%$/.test(lines[i + 1])) out.push(lines[i + 1]);
              }
              return Array.from(new Set(out));
            }
            """
        )
        models.extend([m for m in text_models if m and m not in models])

    if limit:
        models = models[:limit]
    save_json(PATHS.raw_dir / "leaderboard_models.json", models)
    append_log(f"leaderboard models: {len(models)}")
    return models


async def scrape_model_tasks(
    page: Page,
    model_name: str,
    target_task_name: str,
    target_evaluation_id: int | None = None,
) -> list[MatchedTask]:
    url = f"{BASE_URL}/model-task?name={quote(model_name, safe='')}"
    api_payloads: list[dict[str, Any]] = []

    async def capture_task_search(response: Response) -> None:
        if "/task/task_search" not in response.url:
            return
        try:
            api_payloads.append({"url": response.url, "payload": await response.json()})
        except Exception:
            pass

    page.on("response", capture_task_search)
    await goto(page, url)

    # Model task page is paginated in the UI, but the API response contains all tasks + total.
    # Keep clicking page numbers as a fallback in case the API changes.
    for page_no in range(2, 50):
        try:
            btn = page.get_by_text(str(page_no), exact=True)
            if await btn.count() == 0:
                break
            await btn.first.click(timeout=1500)
            await page.wait_for_timeout(800)
        except Exception:
            break
    page.remove_listener("response", capture_task_search)

    rows = await extract_table_rows(page)
    tasks_from_api: list[dict[str, Any]] = []
    for item in api_payloads:
        data = item.get("payload", {}).get("data", {})
        if isinstance(data, dict) and isinstance(data.get("tasks"), list):
            tasks_from_api.extend(data["tasks"])

    save_json(PATHS.raw_dir / "model_tasks" / f"{safe_name(model_name)}.json", {
        "api_payloads": api_payloads,
        "table_rows": rows,
    })

    matched: list[MatchedTask] = []
    seen_ids: set[str] = set()

    def add_match(task_id: str, task_name: str, task_type: str | None, environment: str | None, href: str | None = None) -> None:
        if not task_id or task_id in seen_ids:
            return
        seen_ids.add(task_id)
        num = task_numeric_id(task_id)
        matched.append(
            MatchedTask(
                model_name=model_name,
                task_id=task_id,
                task_name=target_task_name,
                type=task_type,
                environment=environment,
                task_library_url=href or f"{BASE_URL}/task-library?id={quote(num)}&type=path",
            )
        )

    # Preferred: API data. UI Task Name is the evaluation title; API task_name is the model variant.
    for t in tasks_from_api:
        tid = t.get("id")
        if tid is None:
            continue
        if not task_record_matches_target(target_task_name, t, target_evaluation_id):
            continue
        add_match(
                task_id=f"REAL-G{tid}",
                task_name=target_task_name,
                task_type=str(t.get("task_type")) if t.get("task_type") is not None else None,
                environment=str(t.get("env", "")).upper() or None,
            )

    # Fallback: rendered rows from current/all clicked pages.
    for row in rows:
        normalized = {k.strip().lower(): v for k, v in row.items()}
        task_name = normalized.get("task name") or normalized.get("task") or ""
        task_id = normalized.get("task id") or normalized.get("id") or ""
        if not table_task_name_matches(target_task_name, task_name):
            continue
        href = None
        for k, v in row.items():
            if k.endswith("__href") and v:
                href = urljoin(BASE_URL, v)
                break
        add_match(task_id, task_name, normalized.get("type"), normalized.get("environment"), href)

    append_log(f"{model_name}: matched {len(matched)} task(s) named {target_task_name}")
    return matched


async def scrape_task_library(page: Page, task: MatchedTask) -> list[str]:
    await goto(page, task.task_library_url)
    body_text = await page.locator("body").inner_text()
    if re.search(r"Showing\s+0\s+episodes", body_text, re.I):
        append_log(f"{task.model_name}/{task.task_id}: task-library shows 0 episodes; skip analysis URLs")
        save_json(PATHS.raw_dir / "task_libraries" / safe_name(task.model_name) / f"{safe_name(task.task_id)}.json", {
            "task": asdict(task),
            "analysis_urls": [],
            "note": "task-library shows 0 episodes",
        })
        return []

    links = await page.evaluate(
        """
        () => Array.from(document.querySelectorAll('a[href]'))
          .map(a => a.href)
          .filter(h => h.includes('/analysis') || h.includes('analysis?id='))
        """
    )
    # If links are not anchors, infer common ids from task numeric id.
    unique = []
    for h in links:
        full = h
        if full not in unique:
            unique.append(full)
    if not unique:
        num = task_numeric_id(task.task_id)
        unique = [f"{BASE_URL}/analysis?id={num}_{i}&type=model" for i in range(10)]
    save_json(PATHS.raw_dir / "task_libraries" / safe_name(task.model_name) / f"{safe_name(task.task_id)}.json", {
        "task": asdict(task),
        "analysis_urls": unique,
    })
    append_log(f"{task.model_name}/{task.task_id}: analysis urls {len(unique)}")
    return unique


def find_action_like(payload: Any, path: str = "") -> list[dict[str, Any]]:
    """Heuristic recursive search for action/actionList-like fields."""
    found: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            p = f"{path}.{k}" if path else k
            lk = k.lower()
            if "action" in lk and isinstance(v, (list, dict)):
                found.append({"path": p, "value": v})
            found.extend(find_action_like(v, p))
    elif isinstance(payload, list):
        for i, v in enumerate(payload):
            found.extend(find_action_like(v, f"{path}[{i}]"))
    return found


def flatten_action_frame(frame: dict[str, Any]) -> dict[str, Any]:
    """Flatten one time step. Vector values become key_0, key_1, ..."""
    flat: dict[str, Any] = {}
    for key, value in frame.items():
        if isinstance(value, list):
            for i, item in enumerate(value):
                flat[f"{key}_{i}"] = item
        elif isinstance(value, dict):
            for sub_key, sub_value in flatten_action_frame(value).items():
                flat[f"{key}_{sub_key}"] = sub_value
        else:
            flat[key] = value
    return flat


def analysis_episode_index(analysis_url: str) -> int | None:
    aid = parse_qs(urlparse(analysis_url).query).get("id", [""])[0]
    if "_" not in aid:
        return None
    try:
        return int(aid.split("_", 1)[1])
    except ValueError:
        return None


def find_evaluation_path(json_payloads: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in json_payloads:
        if "evaluation_path" not in item.get("url", ""):
            continue
        data = item.get("payload", {}).get("data")
        if isinstance(data, dict) and data.get("path") and isinstance(data.get("list"), list):
            return data
    return None


def build_action_json_url(base_path: str, episode_name: str) -> str:
    clean = base_path.strip("/")
    ts = int(time.time() * 1000)
    return f"{BASE_URL}/cvpr/data/{clean}/{episode_name}/{episode_name}.json?time={ts}"


def fetch_json_url(url: str, retries: int = 3) -> Any | None:
    for attempt in range(1, retries + 1):
        try:
            append_log(f"fetch json {url}")
            response = requests.get(url, timeout=120, verify=False)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            append_log(f"fetch json failed attempt {attempt}/{retries}: {e}")
            time.sleep(1.5 * attempt)
    return None


def is_evaluation_rule_frame(frame: dict[str, Any]) -> bool:
    return "ruleDescription" in frame or (
        "criteria" in frame and "timestamp" not in frame and "time" not in frame
    )


def is_action_trajectory_frame(frame: dict[str, Any]) -> bool:
    if not isinstance(frame, dict) or is_evaluation_rule_frame(frame):
        return False
    has_time = any(k in frame for k in ("timestamp", "time", "Time"))
    has_robot = any(
        "gripper" in k.lower() or "joint" in k.lower() or "wrench" in k.lower()
        for k in frame
    )
    return has_time and has_robot


def should_skip_action_path(path: str) -> bool:
    lowered = path.lower()
    return "evaluationrules" in lowered or lowered.endswith(".criteria")


def fetch_action_json_from_evaluation_path(
    json_payloads: list[dict[str, Any]],
    analysis_url: str,
) -> tuple[str | None, Any | None]:
    eval_path = find_evaluation_path(json_payloads)
    episode_idx = analysis_episode_index(analysis_url)
    if not eval_path or episode_idx is None:
        return None, None
    episodes = eval_path.get("list") or []
    if episode_idx < 0 or episode_idx >= len(episodes):
        append_log(f"episode index {episode_idx} out of range for evaluation_path list ({len(episodes)})")
        return None, None
    episode_name = episodes[episode_idx]
    url = build_action_json_url(str(eval_path["path"]), episode_name)
    payload = fetch_json_url(url)
    return url, payload


def columnize_action_frames(frames: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Convert row-wise action frames into {parameter: [time-ordered values]}.

    Input from ManipArena JSON is usually:
      [{timestamp: ..., follow_left_gripper: ..., follow_left_joint_pos: [...]}, ...]

    Output becomes:
      {timestamp: [...], follow_left_gripper: [...], follow_left_joint_pos_0: [...], ...}
    """
    if not frames:
        return {}
    sorted_frames = sorted(
        [x for x in frames if isinstance(x, dict)],
        key=lambda x: x.get("timestamp", x.get("time", 0)),
    )
    flattened = [flatten_action_frame(x) for x in sorted_frames]
    keys: list[str] = []
    for frame in flattened:
        for key in frame.keys():
            if key not in keys:
                keys.append(key)
    # Put timestamp/time first, keep the rest stable and readable.
    keys = [k for k in ["timestamp", "time", "Time"] if k in keys] + [
        k for k in keys if k not in {"timestamp", "time", "Time"}
    ]
    return {key: [frame.get(key) for frame in flattened] for key in keys}


def extract_best_action_data(json_payloads: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Find the real dense action trajectory and format it for clean visualization.

    Prefer payloads containing robot trajectory frames with timestamp/time fields.
    Skips evaluationRules and other non-trajectory list payloads.
    """
    best_source: dict[str, Any] | None = None
    best_frames: list[dict[str, Any]] = []
    best_score = -1

    def consider(source_url: str, obj: Any, path: str) -> None:
        nonlocal best_source, best_frames, best_score
        if should_skip_action_path(path):
            return
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            sample = [x for x in obj[:5] if isinstance(x, dict)]
            if not sample or any(is_evaluation_rule_frame(x) for x in sample):
                return
            if not any(is_action_trajectory_frame(x) for x in sample):
                return
            score = min(len(obj), 100000)
            if score > best_score:
                best_score = score
                best_frames = obj
                best_source = {"source_url": source_url, "path": path, "frame_count": len(obj)}
        elif isinstance(obj, dict):
            for k, v in obj.items():
                consider(source_url, v, f"{path}.{k}" if path else k)

    for item in json_payloads:
        consider(item.get("url", ""), item.get("payload"), "")

    columns = columnize_action_frames(best_frames)
    metadata = {
        "format": "columnar_time_series",
        "description": "Each key is one action/state parameter; each value is a time-ordered list. Vector fields are expanded as *_0, *_1, ...",
        "source": best_source,
        "num_steps": len(best_frames),
        "num_parameters": len(columns),
        "parameters": list(columns.keys()),
    }
    return {"metadata": metadata, "series": columns}, best_source


async def extract_video_urls_from_dom(page: Page) -> list[str]:
    return await page.evaluate(
        """
        () => {
          const urls = [];
          for (const v of document.querySelectorAll('video')) {
            if (v.currentSrc) urls.push(v.currentSrc);
            if (v.src) urls.push(v.src);
            for (const s of v.querySelectorAll('source[src]')) urls.push(s.src);
          }
          for (const s of document.querySelectorAll('source[src]')) urls.push(s.src);
          return Array.from(new Set(urls.filter(u => u && u.includes('.mp4'))));
        }
        """
    )


async def extract_action_text_from_dom(page: Page) -> list[str]:
    # Broad fallback: collect text blocks containing action-ish content.
    return await page.evaluate(
        """
        () => {
          const candidates = Array.from(document.querySelectorAll('table, [class*=action i], [id*=action i], pre, code'));
          return candidates.map(x => x.innerText.trim()).filter(t => t && /action|gripper|joint|pose|x|y|z/i.test(t));
        }
        """
    )


async def scrape_analysis_page(page: Page, analysis_url: str, task: MatchedTask, download: bool, dry_run: bool = False) -> dict[str, Any]:
    cap = NetworkCapture()
    page.on("response", cap.handle_response)
    await goto(page, analysis_url)

    # Nudge lazy loaded video/action widgets.
    try:
        await page.mouse.wheel(0, 1200)
        await page.wait_for_timeout(800)
        await page.mouse.wheel(0, -1200)
        await page.wait_for_timeout(800)
    except Exception:
        pass

    dom_mp4s = await extract_video_urls_from_dom(page)
    mp4s = []
    for u in [*dom_mp4s, *cap.mp4_urls]:
        if ".mp4" in u and u not in mp4s:
            mp4s.append(u)

    video_map: dict[str, str] = {}
    for u in mp4s:
        for needle in VIDEO_NAMES:
            if needle in u:
                video_map[needle] = u
    # keep any extra mp4s too
    for i, u in enumerate(mp4s):
        if u not in video_map.values():
            video_map[f"extra_{i}.mp4"] = u

    action_series, action_source = extract_best_action_data(cap.json_payloads)
    fetched_action_url: str | None = None
    action_payloads = list(cap.json_payloads)
    if not action_source:
        fetched_action_url, fetched_payload = fetch_action_json_from_evaluation_path(cap.json_payloads, analysis_url)
        if fetched_action_url and fetched_payload is not None:
            action_payloads.append({"url": fetched_action_url, "payload": fetched_payload})
            action_series, action_source = extract_best_action_data(action_payloads)

    action_candidates = []
    if not action_source:
        for item in action_payloads:
            action_candidates.extend([
                {"source_url": item["url"], **x} for x in find_action_like(item["payload"])
            ])
    dom_action_text = await extract_action_text_from_dom(page)

    analysis_dir = PATHS.videos_dir / safe_name(task.model_name) / safe_name(task.task_id) / safe_name(analysis_folder_name(task.task_id, analysis_url))
    analysis_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = PATHS.raw_dir / "analysis_pages" / safe_name(task.model_name) / safe_name(task.task_id) / safe_name(analysis_folder_name(task.task_id, analysis_url))
    save_json(raw_dir / "network_json.json", cap.json_payloads)
    save_json(raw_dir / "mp4_urls.json", mp4s)
    save_json(raw_dir / "dom_action_text.json", dom_action_text)
    if fetched_action_url and action_payloads[-1]["url"] == fetched_action_url:
        save_json(raw_dir / "action_trajectory_source.json", {"url": fetched_action_url})

    actions = {
        "analysis_url": analysis_url,
        "model_name": task.model_name,
        "task_name": task.task_name,
        "task_id": task.task_id,
        **action_series,
    }
    if not action_series.get("series"):
        actions["fallback_action_candidates_from_network"] = action_candidates
        actions["fallback_action_text_from_dom"] = dom_action_text
    save_json(analysis_dir / "action.json", actions)

    local_videos = {}
    planned_videos = {}
    for fname, url in video_map.items():
        out = analysis_dir / fname
        planned_videos[fname] = {"url": url, "local_path": str(out)}
        if dry_run:
            append_log(f"DRY-RUN would download {url} -> {out}")
        elif download:
            ok = download_file(url, out)
            local_videos[fname] = str(out) if ok else None

    result = {
        "model_name": task.model_name,
        "task_name": task.task_name,
        "task_id": task.task_id,
        "analysis_url": analysis_url,
        "analysis_dir": str(analysis_dir),
        "video_urls": video_map,
        "planned_videos": planned_videos,
        "local_videos": local_videos,
        "dry_run": dry_run,
        "action_path": str(analysis_dir / "action.json"),
        "action_json_url": fetched_action_url or (action_source or {}).get("source_url"),
        "action_candidate_count": len(action_candidates),
        "action_num_steps": action_series.get("metadata", {}).get("num_steps", 0),
        "action_num_parameters": action_series.get("metadata", {}).get("num_parameters", 0),
        "dom_action_text_count": len(dom_action_text),
    }
    save_json(analysis_dir / "manifest.json", result)
    page.remove_listener("response", cap.handle_response)
    return result


def download_file(url: str, out: Path, retries: int = 3) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        append_log(f"skip existing {out}")
        return True
    tmp = out.with_suffix(out.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            append_log(f"download {url} -> {out}")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with tmp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=out.name) as bar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))
            tmp.replace(out)
            return True
        except Exception as e:
            append_log(f"download failed attempt {attempt}/{retries}: {e}")
            time.sleep(1.5 * attempt)
    return False


def write_actions_csv(results: list[dict[str, Any]]) -> None:
    rows = []
    for r in results:
        p = Path(r.get("action_path", ""))
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        series = data.get("series", {})
        if series:
            timestamps = series.get("timestamp") or series.get("time") or []
            max_len = max((len(v) for v in series.values() if isinstance(v, list)), default=0)
            for i in range(max_len):
                row = {
                    "model_name": r.get("model_name"),
                    "task_name": r.get("task_name"),
                    "task_id": r.get("task_id"),
                    "analysis_url": r.get("analysis_url"),
                    "step": i,
                    "timestamp": timestamps[i] if i < len(timestamps) else None,
                }
                for key, values in series.items():
                    if key in {"timestamp", "time"}:
                        continue
                    row[key] = values[i] if isinstance(values, list) and i < len(values) else None
                rows.append(row)
        else:
            rows.append({
                "model_name": r.get("model_name"),
                "task_name": r.get("task_name"),
                "task_id": r.get("task_id"),
                "analysis_url": r.get("analysis_url"),
                "step": None,
                "timestamp": None,
                "fallback": json.dumps(data, ensure_ascii=False),
            })

    out = PATHS.processed_dir / "actions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    preferred = ["model_name", "task_name", "task_id", "analysis_url", "step", "timestamp"]
    fieldnames = [k for k in preferred if k in fieldnames] + [k for k in fieldnames if k not in preferred]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    ensure_dirs(args.task_name, args.data_root, args.data_dir)
    target_evaluation_id = args.evaluation_id or resolve_target_evaluation_id(args.task_name)
    if target_evaluation_id is not None:
        append_log(
            f"target task '{args.task_name}' -> evaluation id {target_evaluation_id} "
            f"({EVALUATION_ALIASES.get(target_evaluation_id, 'unknown')})"
        )
    else:
        append_log(f"target task '{args.task_name}' -> no evaluation id mapping; using text matching only")

    results: list[dict[str, Any]] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=not args.headful)
        context = await browser.new_context(
            viewport={"width": 1600, "height": 1000},
            ignore_https_errors=True,
        )
        page = await context.new_page()

        if args.analysis_url:
            if not args.model or not args.task_id:
                raise SystemExit("--analysis-url mode requires --model and --task-id")
            task = MatchedTask(
                model_name=args.model,
                task_id=args.task_id,
                task_name=args.task_name,
                type="model",
                environment=None,
                task_library_url="",
            )
            results.append(await scrape_analysis_page(page, args.analysis_url, task, args.download_videos, args.dry_run))
        elif args.direct_task_id:
            if not args.model:
                raise SystemExit("--direct-task-id mode requires --model, used as output directory team name")
            direct_task_id = args.direct_task_id
            num = task_numeric_id(direct_task_id)
            task = MatchedTask(
                model_name=args.model,
                task_id=direct_task_id,
                task_name=args.task_name,
                type="path",
                environment=None,
                task_library_url=args.task_library_url or f"{BASE_URL}/task-library?id={quote(num)}&type=path",
            )
            urls = await scrape_task_library(page, task)
            if args.limit_analysis:
                urls = urls[: args.limit_analysis]
            for au in urls:
                try:
                    results.append(await scrape_analysis_page(page, au, task, args.download_videos, args.dry_run))
                except Exception as e:
                    append_log(f"ERROR analysis {au}: {e}")
        else:
            models = [args.model] if args.model else await scrape_leaderboard_models(page, args.limit_models)
            all_tasks: list[MatchedTask] = []
            for model in models:
                try:
                    tasks = await scrape_model_tasks(page, model, args.task_name, target_evaluation_id)
                    all_tasks.extend(tasks)
                except Exception as e:
                    append_log(f"ERROR model-task {model}: {e}")
            save_json(PATHS.processed_dir / "matched_tasks.json", [asdict(t) for t in all_tasks])

            for task in all_tasks:
                try:
                    urls = await scrape_task_library(page, task)
                    if args.limit_analysis:
                        urls = urls[: args.limit_analysis]
                    for au in urls:
                        try:
                            results.append(await scrape_analysis_page(page, au, task, args.download_videos, args.dry_run))
                        except Exception as e:
                            append_log(f"ERROR analysis {au}: {e}")
                except Exception as e:
                    append_log(f"ERROR task-library {task.model_name}/{task.task_id}: {e}")

        await browser.close()

    save_json(PATHS.processed_dir / "manifest.json", results)
    save_json(PATHS.processed_dir / "actions.json", [json.loads(Path(r["action_path"]).read_text(encoding="utf-8")) for r in results if Path(r.get("action_path", "")).exists()])
    write_actions_csv(results)
    append_log(f"done: {len(results)} analysis page(s)")
    return results


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-name", default="Place ring on rod", help="Target Task Name. Task ID is not fixed.")
    ap.add_argument(
        "--evaluation-id",
        type=int,
        help="Optional ManipArena evaluation id override (e.g. 1=cups, 5=ring on rod).",
    )
    ap.add_argument("--model", help="Only scrape one model/team name.")
    ap.add_argument("--analysis-url", help="Debug: scrape one analysis URL directly.")
    ap.add_argument("--task-id", help="Required for --analysis-url debug mode, e.g. REAL-G556.")
    ap.add_argument("--direct-task-id", help="Directly scrape one task ID and its 10 analysis samples, e.g. REAL-G556 or 556.")
    ap.add_argument("--task-library-url", help="Optional explicit task-library URL for --direct-task-id mode.")
    ap.add_argument("--download-videos", action="store_true", help="Actually download mp4 files.")
    ap.add_argument("--dry-run", action="store_true", help="Run full discovery and print video URLs/target paths without downloading mp4 files.")
    ap.add_argument("--limit-models", type=int, help="Limit leaderboard models for smoke test.")
    ap.add_argument("--limit-analysis", type=int, help="Limit analysis pages per task for smoke test.")
    ap.add_argument("--headful", action="store_true", help="Show browser window for debugging.")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Base data directory; scraped data goes to <data-root>/<task_slug>/.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        help="Override full task data directory (skip <data-root>/<task_slug> resolution).",
    )
    ap.add_argument("--to-lerobot", action="store_true", help="After scraping, convert videos to LeRobot v2.1 under output/.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Base directory for LeRobot datasets.")
    ap.add_argument("--lerobot-output", type=Path, help="Explicit LeRobot dataset output path (overrides output-dir/slug).")
    ap.add_argument("--lerobot-no-videos", action="store_true", help="LeRobot conversion: skip copying mp4 files.")
    ap.add_argument("--skip-scrape", action="store_true", help="Skip scraping and only run LeRobot conversion.")
    ap.add_argument("--key-config", type=Path, help="LeRobot key mapping JSON (state_keys, column names, video_keys).")
    ap.add_argument("--state-keys", help="Comma-separated action.json series keys for LeRobot state/action vectors.")
    return ap.parse_args()


def maybe_convert_to_lerobot(args: argparse.Namespace) -> dict[str, Any] | None:
    from lerobot_convert import convert_task, default_output_root, parse_state_keys_csv, resolve_key_config

    output_root = args.lerobot_output or default_output_root(args.task_name, args.output_dir)
    append_log(f"converting to LeRobot -> {output_root}")
    state_keys = parse_state_keys_csv(args.state_keys) if getattr(args, "state_keys", None) else None
    key_config = resolve_key_config(
        key_config_path=getattr(args, "key_config", None),
        state_keys=state_keys,
    )
    return convert_task(
        videos_root=PATHS.videos_dir,
        task_name=args.task_name,
        output_root=output_root,
        copy_videos=not args.lerobot_no_videos,
        key_config=key_config,
    )


def main() -> None:
    args = parse_args()
    if args.skip_scrape:
        ensure_dirs(args.task_name, args.data_root, args.data_dir)
        maybe_convert_to_lerobot(args)
        return
    results = asyncio.run(run(args))
    if args.to_lerobot:
        summary = maybe_convert_to_lerobot(args)
        if summary:
            append_log(
                f"LeRobot dataset ready: {summary['total_episodes']} episodes, "
                f"{summary['total_frames']} frames at {summary['output_root']}"
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
