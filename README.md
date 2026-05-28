# ManipArena Scraper

从 [ManipArena](https://maniparena.com/) 批量爬取指定任务的多队伍评测轨迹（三视角视频 + 关节动作序列），并可选导出为 [LeRobot v2.1](https://github.com/huggingface/lerobot) 数据集格式。

## 功能

- 自动展开 Leaderboard，遍历全部队伍与同名 Task ID
- 下载 `leftImg` / `faceImg` / `rightImg` 三路视频与 `action.json` 动作序列
- 按任务分目录存储，避免多任务数据互相覆盖
- 一键 Pipeline：爬取 → LeRobot v2.1 转换（14 维双臂关节 state/action + 视频）

## 项目结构

```text
maniparena_scraper/
├── pipeline.py                  # 推荐入口：爬取 + LeRobot 转换
├── main.py                      # 爬取 CLI（Playwright）
├── lerobot_convert.py           # 已爬数据 → LeRobot v2.1
├── visualize_joint_comparison.py  # 可选：关节曲线对比可视化
├── configs/
│   └── lerobot_keys.default.json  # LeRobot 转换 key 映射模板
├── requirements.txt             # 核心依赖
├── requirements-viz.txt         # 可视化可选依赖
├── data/                        # 爬取原始数据（git 忽略，仅保留 .gitkeep）
├── output/                      # LeRobot 数据集输出（git 忽略）
└── logs/                        # 运行日志（git 忽略）
```

## 环境要求

- Python 3.10+
- 可访问 `maniparena.com` 与 `api.x2robot.com` 的网络环境
- Chromium（通过 Playwright 安装）

## 安装

```bash
git clone <your-repo-url>
cd maniparena_scraper

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

## 快速开始（推荐）

爬取 **Place ring on rod** 任务的全部队伍轨迹，下载视频，并输出 LeRobot 数据集：

```bash
source venv/bin/activate
python pipeline.py --task-name 'Place ring on rod'
```

输出位置：

| 类型 | 路径 |
|------|------|
| 原始爬取 | `data/put_ring_on_rod/videos/<队伍>/<REAL-Gxxx>/...` |
| LeRobot | `output/put_ring_on_rod/` |

## 爬取教程

### 1. 选择任务名

`--task-name` 必须与 ManipArena 网站 UI 上的 **Task Name** 完全一致（大小写、空格均敏感）。

常用任务与目录 slug 对应关系：

| Task Name（网站） | 数据目录 `data/` | LeRobot 输出 `output/` |
|-------------------|------------------|------------------------|
| Place ring on rod | `put_ring_on_rod` | `put_ring_on_rod` |
| Arrange cups in an inverted triangle pattern | `arrange_cup_inverted_triangle` | `arrange_cup_inverted_triangle` |
| Put spoon to bowl | `put_spoon_to_bowl` | `put_spoon_to_bowl` |
| Place glasses on wooden shelf | `put_glasses_on_woodshelf` | `put_glasses_on_woodshelf` |
| Pour water from bottle into cup | `pour_water_from_bottle` | `pour_water_from_bottle` |

### 2. 先小规模试跑（强烈建议）

不下载视频，只验证能匹配到多少队伍和 episode：

```bash
python pipeline.py \
  --task-name 'Place ring on rod' \
  --limit-models 3 \
  --limit-analysis 1 \
  --dry-run
```

确认日志正常后，再去掉 `--dry-run` 并加上 `--download-videos`（pipeline 默认会自动开启视频下载）。

### 3. 全量爬取某一任务

```bash
python pipeline.py --task-name 'Arrange cups in an inverted triangle pattern'
```

流程说明：

1. 打开 Leaderboard，获取全部队伍名
2. 对每个队伍访问 `model-task` 页，按 evaluation id / 任务名匹配相关 Task ID
3. 对每个 Task ID 访问 `task-library`，获取 10 条 analysis URL（`_0` … `_9`）
4. 逐条打开 analysis 页，抓取 `action.json` 与视频 URL，保存到本地

### 4. 只爬取某一个队伍

```bash
python main.py \
  --model Hello \
  --task-name 'Place ring on rod' \
  --download-videos
```

### 5. 已知 Task ID 时直接爬取

```bash
python main.py \
  --direct-task-id REAL-G556 \
  --model Hello \
  --task-name 'Place ring on rod' \
  --download-videos
```

### 6. 调试单个 analysis 页面

```bash
python main.py \
  --analysis-url 'https://maniparena.com/analysis?id=556_0&type=model' \
  --model Hello \
  --task-id REAL-G556 \
  --task-name 'Place ring on rod' \
  --download-videos
```

### 7. 原始数据目录结构

每个任务独立保存在 `data/<task_slug>/`：

```text
data/put_ring_on_rod/
├── videos/
│   └── Hello/
│       └── REAL-G556/
│           └── REAL-G556_0/
│               ├── leftImg.mp4
│               ├── faceImg.mp4
│               ├── rightImg.mp4
│               ├── action.json
│               └── manifest.json
├── raw/          # 页面网络抓包调试 JSON
└── processed/    # 汇总 manifest / CSV
```

## LeRobot 转换

### 爬取后自动转换（Pipeline 默认行为）

`pipeline.py` 在爬取完成后自动调用 `lerobot_convert.py`。

### 仅转换已有数据

```bash
python pipeline.py --task-name 'Place ring on rod' --skip-scrape
```

或：

```bash
python lerobot_convert.py --task-name 'Place ring on rod'
```

LeRobot 输出结构：

```text
output/put_ring_on_rod/
├── meta/                    info.json, tasks.jsonl, episodes.jsonl, ...
├── data/chunk-000/          episode_000000.parquet, ...
└── videos/chunk-000/
    ├── observation.images.faceImg/
    ├── observation.images.leftImg/
    └── observation.images.rightImg/
```

转换规则摘要：

- `observation.state` / `action`：默认 14 维（左臂 7 + 右臂 7 关节角），key 可配置
- `action[t] = observation[t+1]`，最后一帧 action 与前帧相同
- `timestamp = frame_index * 0.05`（20 Hz）
- 同一任务下所有队伍轨迹合并为一个数据集，`episode_index` 从 0 递增

### 自定义 state / action 使用的 key

默认从 `action.json` 的 `series` 中读取以下 key（顺序即向量维度顺序）：

```text
follow_left_joint_pos_0 … follow_left_joint_pos_6
follow_right_joint_pos_0 … follow_right_joint_pos_6
```

**方式 1：JSON 配置文件（推荐）**

模板见 [`configs/lerobot_keys.default.json`](configs/lerobot_keys.default.json)：

```json
{
  "state_keys": ["follow_left_joint_pos_0", "..."],
  "action_column": "action",
  "observation_column": "observation.state",
  "video_keys": {
    "faceImg.mp4": "observation.images.faceImg",
    "leftImg.mp4": "observation.images.leftImg",
    "rightImg.mp4": "observation.images.rightImg"
  }
}
```

```bash
python pipeline.py \
  --task-name 'Place ring on rod' \
  --skip-scrape \
  --key-config configs/lerobot_keys.default.json
```

**方式 2：命令行逗号分隔**

```bash
python lerobot_convert.py \
  --task-name 'Place ring on rod' \
  --state-keys follow_left_joint_pos_0,follow_left_joint_pos_1,follow_left_gripper
```

**Python API**

```python
from lerobot_convert import LeRobotKeyConfig, DEFAULT_STATE_KEYS, convert_task

cfg = LeRobotKeyConfig(
    state_keys=("follow_left_joint_pos_0", "follow_right_joint_pos_0"),
    action_column="action",
    observation_column="observation.state",
)
convert_task(..., key_config=cfg)
```

转换完成后会在 `output/<task_slug>/meta/key_config.json` 写入实际使用的 key 映射，便于复现。

公开常量与类型：

| 名称 | 说明 |
|------|------|
| `LeRobotKeyConfig` | 完整 key 配置 dataclass |
| `DEFAULT_STATE_KEYS` | 默认 14 个关节 key |
| `DEFAULT_LEFT_JOINT_KEYS` / `DEFAULT_RIGHT_JOINT_KEYS` | 左/右臂默认 key |
| `DEFAULT_VIDEO_KEYS` | 本地 mp4 → LeRobot 视频 feature |
| `DEFAULT_KEY_CONFIG` | 默认配置实例 |

## 常用参数

### pipeline.py

| 参数 | 说明 |
|------|------|
| `--task-name` | ManipArena 任务名（必填语义） |
| `--data-root` | 数据根目录，默认 `data/` |
| `--output-dir` | LeRobot 输出根目录，默认 `output/` |
| `--download-videos` | 爬取时下载 mp4 |
| `--dry-run` | 只打印 URL，不下载 |
| `--skip-scrape` | 跳过爬取，仅做 LeRobot 转换 |
| `--limit-models N` | 只处理前 N 个队伍（测试用） |
| `--limit-analysis N` | 每个 Task ID 只处理前 N 条轨迹 |
| `--headful` | 显示浏览器窗口（调试） |

### main.py 额外参数

| 参数 | 说明 |
|------|------|
| `--model` | 只爬指定队伍 |
| `--direct-task-id` | 直接爬指定 REAL-G 编号 |
| `--analysis-url` | 调试单页 |
| `--to-lerobot` | 爬取完成后转换 LeRobot |

完整参数：

```bash
python main.py --help
python pipeline.py --help
python lerobot_convert.py --help
```

## 日志与排错

日志文件：`logs/run.log`

| 日志 | 含义 |
|------|------|
| `leaderboard models: N` | 解析到 N 个队伍 |
| `Hello: matched 1 task(s) named ...` | 该队伍匹配到几个 Task ID |
| `analysis urls 10` | 该 Task ID 有 10 条 episode |
| `task-library shows 0 episodes` | 无数据，自动跳过 |
| `skip existing ...` | 视频已存在，不重复下载 |

常见问题：

- **Playwright 报错**：确认已执行 `playwright install chromium`
- **匹配不到任务**：检查 `--task-name` 是否与网站完全一致；可用 `--evaluation-id` 覆盖（如 cups=1, ring=5）
- **磁盘不足**：全量视频体积很大，先用 `--limit-models` / `--limit-analysis` 试跑
- **HTTPS 警告**：站点证书问题，脚本已禁用 verify 警告（仅用于该公开站点）

## 可视化（可选）

对比 ManipArena `action.json` 与 LeRobot parquet 中的关节角：

```bash
python visualize_joint_comparison.py \
  --action path/to/action.json \
  --parquet path/to/episode.parquet \
  --output joint_comparison.png
```

## 注意事项

- 请遵守 [ManipArena](https://maniparena.com/) 网站使用条款与 robots 规范
- 全量下载前务必先 `--dry-run` 或小规模 `--limit-models` 验证

## License

MIT
