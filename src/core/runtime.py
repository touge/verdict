"""服务运行时单例与配置加载（供 src/main.py 与各 API 路由模块共享，避免循环依赖）。"""

import os
import yaml

from src.core.queue_worker import InMemoryQueueWorker

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "config.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f) or {}

TASKS_DIR = os.path.join(ROOT, CFG.get("server", {}).get("tasks_dir", "tasks"))
DEFAULT_STAGES = CFG.get("server", {}).get("default_stages", ["prepare", "clean", "analyze", "review"])

# Bearer Token 鉴权：环境变量 VERDICT_API_TOKEN 优先于 config.yaml 的 api.token
_env_token = os.environ.get("VERDICT_API_TOKEN", "").strip()
_cfg_token = str((CFG.get("api") or {}).get("token") or "").strip()
API_TOKEN = _env_token or _cfg_token

CLEANUP_CFG = CFG.get("cleanup", {}) or {}
CLEANUP_ENABLED = bool(CLEANUP_CFG.get("enabled", True))
CLEANUP_RETENTION_HOURS = float(CLEANUP_CFG.get("retention_hours", 24))
CLEANUP_INTERVAL_MIN = float(CLEANUP_CFG.get("interval_minutes", 30))
CLEANUP_ON_STARTUP = bool(CLEANUP_CFG.get("clean_on_startup", True))

os.makedirs(TASKS_DIR, exist_ok=True)
worker = InMemoryQueueWorker(tasks_dir=TASKS_DIR, config_path=CONFIG_PATH)
