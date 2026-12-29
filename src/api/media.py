"""试听与产物下载路由（支持 HTTP Range / 206 在线拖拽播放）。"""

import os
from fastapi import APIRouter, Depends, HTTPException, Path
from fastapi.responses import FileResponse

from src.core.runtime import TASKS_DIR
from src.core.security import verify_media_token

router = APIRouter(tags=["试听与下载"])


@router.head("/preview/{task_id}/{clip_id}", include_in_schema=False)
@router.get(
    "/preview/{task_id}/{clip_id}",
    summary="在线试听疑点切片（支持 Range 拖拽，不触发下载）",
    description=(
        "专为前端 `<audio>` 标签设计的在线流式试听接口（`audio/wav`、`Content-Disposition: inline`、"
        "原生支持 HTTP `Range` / `206 Partial Content` 拖拽播放）。\n\n"
        "- `clip_id` 可传条目 ID（如 `asr_0002`、`poly_0029`）或文件名（如 `asr_0002.wav`），"
        "也支持传 `clean_master` 直接在线试听整条清洗成品音频。\n"
        "- 经 KamlPro 透明代理访问示例：`<audio controls src=\"/proxy/verdict/preview/{task_id}/asr_0002?token=...\"></audio>`"
    ),
)
def preview_clip(
    task_id: str = Path(..., description="任务 ID", examples=["test_master_v4"]),
    clip_id: str = Path(..., description="切片 ID（如 asr_0002、poly_0029 或 clean_master）", examples=["asr_0002"]),
    _token=Depends(verify_media_token),
):
    base = os.path.realpath(os.path.join(TASKS_DIR, task_id))
    if not os.path.isdir(base) or not base.startswith(os.path.realpath(TASKS_DIR) + os.sep):
        raise HTTPException(status_code=404, detail="task not found")
    name = clip_id if clip_id.lower().endswith(".wav") else f"{clip_id}.wav"
    candidates = [
        os.path.realpath(os.path.join(base, "clips", name)),
        os.path.realpath(os.path.join(base, name)),
    ]
    target = next((p for p in candidates if p.startswith(base + os.sep) and os.path.isfile(p)), None)
    if not target:
        raise HTTPException(status_code=404, detail="clip not found")
    return FileResponse(
        target,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'inline; filename="{os.path.basename(target)}"',
            "Cache-Control": "no-store",
            "Accept-Ranges": "bytes",
        },
    )


@router.head("/files/{task_id}/{subpath:path}", include_in_schema=False)
@router.get(
    "/files/{task_id}/{subpath:path}",
    summary="下载任务产物文件（WAV / report.md / result.json / 切片）",
    description=(
        "下载任务目录内的产物文件（已做路径穿越安全校验，同样支持 HTTP `Range`）。\n\n"
        "### 常用 `subpath`\n"
        "- `clean_master.wav`：零漂移清洗成品无损 WAV\n"
        "- `report.md`：Markdown 音频评审报告\n"
        "- `result.json`：完整 JSON 结果\n"
        "- `clips/asr_0002.wav`：单条疑点原始切片文件"
    ),
)
def download_task_file(
    task_id: str = Path(..., description="任务唯一 ID", examples=["test_master_v4"]),
    subpath: str = Path(..., description="任务目录内的文件相对路径", examples=["clean_master.wav"]),
    _token=Depends(verify_media_token),
):
    base = os.path.realpath(os.path.join(TASKS_DIR, task_id))
    target = os.path.realpath(os.path.join(base, subpath))
    if not target.startswith(base + os.sep) or not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target)
