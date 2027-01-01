"""「评审（verdict）」FastAPI 应用入口（仅负责生命周期与挂载模块化路由）。"""

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import media, system
from src.api.v1 import reviews as reviews_v1
from src.core.runtime import (
    API_TOKEN,
    CLEANUP_ENABLED,
    CLEANUP_INTERVAL_MIN,
    CLEANUP_ON_STARTUP,
    CLEANUP_RETENTION_HOURS,
    worker,
)

_cleanup_stop = threading.Event()


def _cleanup_loop():
    interval_sec = max(60.0, CLEANUP_INTERVAL_MIN * 60.0)
    while not _cleanup_stop.wait(interval_sec):
        try:
            res = worker.cleanup_expired(CLEANUP_RETENTION_HOURS)
            if res["removed_dirs"] or res["removed_jobs"]:
                print(
                    f"[Cleanup] removed_dirs={res['removed_dirs']} removed_jobs={res['removed_jobs']} "
                    f"(retention={res['retention_hours']}h)",
                    flush=True,
                )
        except Exception as e:
            print(f"[Cleanup] error: {e}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if API_TOKEN:
        print("[Auth] Bearer Token authentication enabled", flush=True)
    else:
        print("[Auth] WARNING: api.token is empty, authentication disabled (local dev only!)", flush=True)
    cleanup_thread = None
    if CLEANUP_ENABLED:
        if CLEANUP_ON_STARTUP:
            try:
                res = worker.cleanup_expired(CLEANUP_RETENTION_HOURS)
                print(
                    f"[Cleanup] startup check: removed_dirs={res['removed_dirs']} "
                    f"(retention={res['retention_hours']}h, interval={CLEANUP_INTERVAL_MIN}m)",
                    flush=True,
                )
            except Exception as e:
                print(f"[Cleanup] startup error: {e}", flush=True)
        _cleanup_stop.clear()
        cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True)
        cleanup_thread.start()
    yield
    _cleanup_stop.set()
    if cleanup_thread is not None:
        cleanup_thread.join(timeout=2)


OPENAPI_TAGS = [
    {
        "name": "系统",
        "description": "服务健康检查与显存状态（兼容 KamlPro `free_api`）。",
    },
    {
        "name": "音频评审 v1",
        "description": (
            "纯音频本地质检异步任务接口（纯内存单卡 FIFO 队列 + 子进程用完即灭，空闲 0 显存）。\n\n"
            "`KamlPro` 只需每 2 秒轮询 `GET /status/{task_id}`，即可通过网关 WS 推送 `0~100` 实时进度。"
        ),
    },
    {
        "name": "试听与下载",
        "description": "在线试听疑点切片（支持 HTTP `Range` / `206` 拖拽）及下载清洗成品 WAV / 报告。",
    },
]

APP_DESCRIPTION = """
面向 **RTX 4090（24GB 显存）** 的纯音频本地质检后端服务（一期不含视频评审），对齐 **KamlPro / IndexTTS-API** 微服务契约。

### 路由结构（按版本组织，后续平滑扩展 `v2`）
- `src/api/system.py`：`/health`、`/free`
- `src/api/media.py`：`/preview/{task_id}/{clip_id}`、`/files/{task_id}/{subpath}`
- `src/api/v1/reviews.py`：`/v1/reviews/*`、`/status/{task_id}`、`/cancel/{task_id}`
"""

app = FastAPI(
    title="评审（verdict）音频质检服务",
    description=APP_DESCRIPTION,
    version="0.2.0",
    openapi_tags=OPENAPI_TAGS,
    lifespan=lifespan,
)

app.include_router(system.router)
app.include_router(reviews_v1.upload_router)
app.include_router(reviews_v1.router)
app.include_router(reviews_v1.kaml_router)
app.include_router(media.router)
