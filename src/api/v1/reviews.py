"""API v1：纯音频质检任务路由（含预上传 /v1/upload 与 KamlPro 标准 /status、/cancel 根路径入口）。"""

import copy
import json
import os
import re
import shutil
import time
import uuid
from typing import Optional

import yaml
from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, UploadFile

from src.api.schemas import (
    KamlStatusResponse,
    ReviewResultResponse,
    ReviewStatusResponse,
    ReviewSubmitResponse,
    StandardEnvelope,
    UploadResponse,
)
from src.core.runtime import CFG, DEFAULT_STAGES, TASKS_DIR, worker
from src.core.security import verify_token

# 预上传路由：/v1/upload
upload_router = APIRouter(prefix="/v1", tags=["音频评审 v1"], dependencies=[Depends(verify_token)])

# 版本化业务路由：/v1/reviews/...
router = APIRouter(prefix="/v1/reviews", tags=["音频评审 v1"], dependencies=[Depends(verify_token)])

# 允许受理的音频后缀（非 16-bit PCM WAV 由 prepare 阶段调用 ffmpeg 自动转码）
ALLOWED_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma")
VALID_STAGES = {"prepare", "clean", "analyze", "review"}
_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# KamlPro / IndexTTS-API 标准调度路由：/status/{task_id}、/cancel/{task_id}
kaml_router = APIRouter(tags=["音频评审 v1"], dependencies=[Depends(verify_token)])


def _validate_task_id(task_id: str) -> str:
    tid = task_id.strip()
    if not _SAFE_TASK_ID_RE.match(tid):
        raise HTTPException(
            status_code=400,
            detail=f"非法的 task_id 格式：{task_id!r}（仅允许字母/数字/_/-，最长 64 位）",
        )
    return tid


def _ensure_not_running(task_id: str) -> None:
    existing = worker.get_job(task_id)
    if existing is not None and (existing["status"] == "queued" or str(existing["status"]).startswith("running_")):
        raise HTTPException(
            status_code=409,
            detail=f"任务 {task_id} 当前状态为 {existing['status']}，不可覆盖或重复提交",
        )


def _write_upload_atomic(target_path: str, upload: UploadFile, chunk_size: int = 8 * 1024 * 1024) -> None:
    parent = os.path.dirname(target_path)
    base = os.path.basename(target_path)
    tmp_path = os.path.join(parent, f".{base}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(upload.file, f, length=chunk_size)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _load_upload_meta(job_dir: str) -> dict:
    meta_path = os.path.join(job_dir, "upload_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _find_uploaded_audio(job_dir: str, meta: dict) -> Optional[str]:
    recorded = meta.get("wav_filename")
    if recorded:
        cand = os.path.join(job_dir, recorded)
        if os.path.isfile(cand):
            return cand
    for ext in ALLOWED_AUDIO_EXTS:
        cand = os.path.join(job_dir, f"input{ext}")
        if os.path.isfile(cand):
            return cand
    return None


def _attach_urls(task_id: str, data: dict) -> dict:
    data["clean_wav_url"] = f"/files/{task_id}/clean_master.wav"
    data["report_md_url"] = f"/files/{task_id}/report.md"
    data["result_json_url"] = f"/files/{task_id}/result.json"
    for it in data.get("issues", []):
        if it.get("clip_relpath"):
            it["clip_url"] = f"/files/{task_id}/{it['clip_relpath']}"
            it["preview_url"] = f"/preview/{task_id}/{it['id']}"
    return data


@upload_router.post(
    "/upload",
    summary="预上传质检音频与字幕（返回 task_id，零排队、零显存）",
    response_model=UploadResponse,
    description=(
        "支持一次上传 `wav`（或兼容字段 `audio`）+ 可选 `srt`，也支持携带同一个 `task_id` 分步补传。\n\n"
        "- 不传 `task_id` 时由本服务生成 12 位随机 ID；\n"
        "- 文件直接落盘到 `tasks/<task_id>/`，后续调用 `POST /v1/reviews/audio` 只需传同一个 `task_id`。"
    ),
)
def upload_review_files(
    task_id: Optional[str] = Form(default=None, description="可选自定义 task_id（不传则自动生成；可分步上传至同一目录）"),
    wav: Optional[UploadFile] = File(default=None, description="音频文件（wav/mp3/flac/m4a/ogg 等）"),
    audio: Optional[UploadFile] = File(default=None, description="兼容字段：同 wav"),
    srt: Optional[UploadFile] = File(default=None, description="可选配对 .srt 字幕文件"),
):
    audio_upload = wav or audio
    if audio_upload is None and srt is None:
        raise HTTPException(status_code=400, detail="请至少上传 wav（或 audio）或 srt 中的一项")

    if audio_upload is not None:
        upload_ext = os.path.splitext(audio_upload.filename or "")[1].lower()
        if upload_ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{upload_ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )

    resolved_tid = _validate_task_id(task_id) if (task_id and task_id.strip()) else uuid.uuid4().hex[:12]
    _ensure_not_running(resolved_tid)

    job_dir = os.path.join(TASKS_DIR, resolved_tid)
    os.makedirs(job_dir, exist_ok=True)
    meta = _load_upload_meta(job_dir)
    meta.setdefault("task_id", resolved_tid)
    meta.setdefault("created_at", time.time())
    files_meta = dict(meta.get("files") or {})

    if audio_upload is not None:
        ext = os.path.splitext(audio_upload.filename or "")[1].lower()
        audio_name = f"input{ext}"
        _write_upload_atomic(os.path.join(job_dir, audio_name), audio_upload, chunk_size=8 * 1024 * 1024)
        meta["wav_filename"] = audio_name
        meta["wav_original_name"] = audio_upload.filename or audio_name
        files_meta["wav"] = audio_name

    if srt is not None:
        _write_upload_atomic(os.path.join(job_dir, "input.srt"), srt, chunk_size=1024 * 1024)
        meta["srt_filename"] = "input.srt"
        meta["srt_original_name"] = srt.filename or "input.srt"
        files_meta["srt"] = "input.srt"

    meta["files"] = files_meta
    meta["updated_at"] = time.time()
    with open(os.path.join(job_dir, "upload_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)

    return {
        "status": "success",
        "code": 0,
        "message": "上传完成",
        "data": {
            "task_id": resolved_tid,
            "files": files_meta,
            "has_wav": _find_uploaded_audio(job_dir, meta) is not None,
            "has_srt": os.path.isfile(os.path.join(job_dir, "input.srt")),
        },
    }


@router.post(
    "/audio",
    summary="提交纯音频质检任务",
    response_model=ReviewSubmitResponse,
    description=(
        "支持两步式预上传（先调 `POST /v1/upload` 拿 `task_id`，此处仅传 `task_id` 与参数），"
        "同时兼容直接上传 `wav`/`srt` 或传同机绝对路径 `wav_path`/`srt_path`。"
    ),
)
def create_audio_review(
    task_id: Optional[str] = Form(default=None, description="可选：复用 POST /v1/upload 返回的 task_id"),
    wav: Optional[UploadFile] = File(
        default=None, description="上传的音频文件（wav/mp3/flac/m4a/ogg 等，未传 task_id 时与 wav_path 二选一）"
    ),
    srt: Optional[UploadFile] = File(
        default=None, description="上传的配对 .srt 字幕文件（可选，推荐提供）"
    ),
    wav_path: Optional[str] = Form(
        default=None, description="服务端本地音频绝对路径（兼容同机调试）"
    ),
    srt_path: Optional[str] = Form(
        default=None, description="服务端本地 .srt 绝对路径（可选）"
    ),
    stages: Optional[str] = Form(
        default=None, description="逗号分隔执行阶段，留空或纯空白默认 prepare,clean,analyze,review；传值时 clean 必含"
    ),
    min_algo_score_for_omni: Optional[float] = Form(
        default=None,
        ge=0.0,
        le=10.0,
        description="仅对算法风险分 >= 该值的条目送入 Omni 听审（默认 0.0 全量听审）",
    ),
    export_clips: Optional[bool] = Form(
        default=None, description="是否导出疑点试听切片（默认 true；跑 analyze/review 请保持 true）"
    ),
):
    reusing_task = bool(task_id and task_id.strip())
    if reusing_task:
        resolved_tid = _validate_task_id(task_id or "")
        _ensure_not_running(resolved_tid)
        job_dir = os.path.join(TASKS_DIR, resolved_tid)
        if not os.path.isdir(job_dir):
            raise HTTPException(status_code=404, detail=f"task_id 不存在或尚未上传文件：{resolved_tid}")
        meta = _load_upload_meta(job_dir)
    else:
        resolved_tid = uuid.uuid4().hex[:12]
        job_dir = os.path.join(TASKS_DIR, resolved_tid)
        meta = {}

    existing_wav = _find_uploaded_audio(job_dir, meta) if reusing_task else None

    # 先校验全部参数，避免校验失败时在 tasks/ 下残留空目录或浪费队列/显存
    if wav is None and not (wav_path and os.path.isfile(wav_path)) and existing_wav is None:
        raise HTTPException(status_code=400, detail="请先通过 /v1/upload 上传音频，或在此接口上传 wav / 提供有效 wav_path")
    if wav is not None:
        upload_ext = os.path.splitext(wav.filename or "")[1].lower()
        if upload_ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{upload_ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )
    elif wav_path:
        path_ext = os.path.splitext(wav_path or "")[1].lower()
        if path_ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{path_ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )
    if srt is None and srt_path and not os.path.isfile(srt_path):
        raise HTTPException(status_code=400, detail=f"指定的 srt_path 不存在：{srt_path}")

    parsed_stages = list(dict.fromkeys(s.strip() for s in (stages or "").split(",") if s.strip()))
    stage_list = parsed_stages if parsed_stages else list(DEFAULT_STAGES)
    invalid = [s for s in stage_list if s not in VALID_STAGES]
    if invalid:
        raise HTTPException(status_code=400, detail=f"不支持的阶段：{invalid}（可选 prepare,clean,analyze,review）")
    if "clean" not in stage_list:
        raise HTTPException(status_code=400, detail="stages 必须包含 clean")

    os.makedirs(job_dir, exist_ok=True)

    if wav is not None:
        ext = os.path.splitext(wav.filename or "")[1].lower()
        in_wav = os.path.join(job_dir, f"input{ext}")
        _write_upload_atomic(in_wav, wav, chunk_size=8 * 1024 * 1024)
        wav_source = "upload"
    elif wav_path:
        in_wav = os.path.abspath(wav_path)
        wav_source = "local_path"
    else:
        assert existing_wav is not None
        in_wav = os.path.abspath(existing_wav)
        wav_source = "pre_uploaded"

    in_srt = None
    if srt is not None:
        in_srt = os.path.join(job_dir, "input.srt")
        _write_upload_atomic(in_srt, srt, chunk_size=1024 * 1024)
    elif srt_path:
        in_srt = os.path.abspath(srt_path)
    elif reusing_task and os.path.isfile(os.path.join(job_dir, "input.srt")):
        in_srt = os.path.abspath(os.path.join(job_dir, "input.srt"))

    if min_algo_score_for_omni is not None or export_clips is not None:
        job_cfg = copy.deepcopy(CFG)
        if min_algo_score_for_omni is not None:
            job_cfg.setdefault("models", {}).setdefault("omni_reviewer", {})[
                "min_algo_score_for_omni"
            ] = float(min_algo_score_for_omni)
        if export_clips is not None:
            job_cfg.setdefault("dsp_clean", {})["export_clips"] = bool(export_clips)
        with open(os.path.join(job_dir, "config.yaml"), "w", encoding="utf-8") as cf:
            yaml.safe_dump(job_cfg, cf, allow_unicode=True, sort_keys=False)

    request_snapshot = {
        "task_id": resolved_tid,
        "wav_source": wav_source,
        "saved_wav": in_wav,
        "saved_srt": in_srt,
        "stages": stage_list,
        "min_algo_score_for_omni": min_algo_score_for_omni,
        "export_clips": export_clips,
    }
    with open(os.path.join(job_dir, "request.json"), "w", encoding="utf-8") as rf:
        json.dump(request_snapshot, rf, ensure_ascii=False, indent=2)

    worker.enqueue(resolved_tid, in_wav, in_srt, job_dir, stage_list)
    return {
        "status": "success",
        "code": 0,
        "message": "任务已入队",
        "data": {"task_id": resolved_tid},
        "stages": stage_list,
    }


@router.get(
    "/{task_id}",
    summary="查询任务状态（简洁版）",
    response_model=ReviewStatusResponse,
    description="返回简洁版状态与进度；KamlPro 轮询请直接使用 `GET /status/{task_id}`。",
)
def get_review_status(
    task_id: str = Path(..., description="任务唯一 ID", examples=["a1b2c3d4e5f6"]),
):
    job = worker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail="task not found")
    return {
        "task_id": job["task_id"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
    }


@router.get(
    "/{task_id}/result",
    summary="获取完整评审结果与试听/下载链接",
    response_model=ReviewResultResponse,
    description=(
        "任务完成后返回完整 JSON 报告、`report_markdown` 全文、`clean_wav_url`、`report_md_url`，"
        "以及每条疑点的在线试听链接 `preview_url`（`/preview/{task_id}/{id}`）和下载链接 `clip_url`（`/files/{task_id}/clips/...`）。"
    ),
)
def get_review_result(
    task_id: str = Path(..., description="任务唯一 ID", examples=["a1b2c3d4e5f6"]),
):
    job = worker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail="task not found")
    if job["status"] != "done":
        return {
            "task_id": task_id,
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
        }
    res_path = os.path.join(job["job_dir"], "result.json")
    if not os.path.isfile(res_path):
        raise HTTPException(status_code=404, detail="result file not found")
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["status"] = "done"
    data["progress"] = 100
    return _attach_urls(task_id, data)


@kaml_router.get(
    "/status/{task_id}",
    summary="查询任务实时进度（KamlPro / IndexTTS-API 标准契约）",
    response_model=KamlStatusResponse,
    description=(
        "供 **KamlPro** 执行器每 2 秒轮询，并通过网关 WebSocket 总线实时推送 `task_progress` 给前端。\n\n"
        "- 外层 `status` 取值：`pending` / `processing` / `completed` / `failed`\n"
        "- `progress` 为 **0~100 单调递增百分比**\n"
        "- 完成后 `data` 内所有产物链接均为**相对路径**（严禁内网 IP/端口）"
    ),
)
def get_kaml_status(
    task_id: str = Path(..., description="提交任务时返回的 task_id", examples=["a1b2c3d4e5f6"]),
):
    job = worker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail="task not found")
    done = job["kaml_status"] == "completed"
    return {
        "status": job["kaml_status"],
        "message": job["message"],
        "progress": job["progress"],
        "data": {
            "task_id": job["task_id"],
            "stage": job["stage"],
            "progress": job["progress"],
            "current_chunk": job["current_chunk"],
            "total_chunks": job["total_chunks"],
            "queue_position": job["queue_position"],
            "queue_size": job["queue_size"],
            "error": job["error"],
            "file_url": f"/files/{task_id}/clean_master.wav" if done else None,
            "download_url": f"/files/{task_id}/clean_master.wav" if done else None,
            "report_url": f"/files/{task_id}/report.md" if done else None,
            "result_json_url": f"/files/{task_id}/result.json" if done else None,
            "result_url": f"/v1/reviews/{task_id}/result" if done else None,
        },
    }


@kaml_router.post(
    "/cancel/{task_id}",
    summary="取消任务并立即释放显存（KamlPro 标准契约）",
    response_model=StandardEnvelope,
    description="排队中任务直接移出队列；执行中任务立即终止当前子进程树（`taskkill /T /F` / `SIGTERM`），100% 归还显存。",
)
def cancel_task(
    task_id: str = Path(..., description="待取消的 task_id", examples=["a1b2c3d4e5f6"]),
):
    res = worker.cancel_job(task_id)
    if res is None:
        raise HTTPException(status_code=404, detail="task not found")
    return {"status": "success", "code": 0, "message": res["message"], "data": res}
