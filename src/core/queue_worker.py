"""单卡串行内存调度器（无 SQLite，适配 KamlPro 轮询与自动定时清理）。

核心设计：
- 仅在内存中维护 FIFO 队列与当前周期任务状态（历史报告由前端自行保存）。
- 每跑完一个 Stage 子进程立即退出，100% 归还 RTX 4090 24G 显存，空闲常驻 0 显存。
- 通过逐行读取子进程 stdout 中的 `VERDICT_PROGRESS {...}` 事件实时更新 progress(0~100)。
- 支持 `cancel(task_id)` 立即终止运行中子进程并回收显存。
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Set
import yaml

from src.logic.reporter import render_markdown
from src.core.schemas import AudioSummary, ReviewIssue, ReviewResult

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROGRESS_PREFIX = "VERDICT_PROGRESS "

# 各阶段默认权重（按实际耗时估算，运行子集时会动态归一化到 0~100）
STAGE_WEIGHTS = {
    "s0": 5.0,
    "s1": 10.0,
    "s2": 35.0,
    "s3": 8.0,
    "s4": 42.0,
}


def _kill_process_tree(proc: subprocess.Popen):
    """安全终止子进程树（Windows 用 taskkill /T /F，确保 CUDA 子进程彻底退出）。"""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _stage_ranges(stages: List[str]) -> Dict[str, tuple]:
    valid = [s for s in stages if s in STAGE_WEIGHTS]
    total = sum(STAGE_WEIGHTS[s] for s in valid) or 1.0
    out = {}
    acc = 0.0
    for s in valid:
        w = STAGE_WEIGHTS[s] / total * 99.0
        out[s] = (acc, acc + w)
        acc += w
    return out


def run_pipeline_serial(
    task_id: str,
    wav_in: str,
    srt_in: Optional[str],
    job_dir: str,
    config_path: str,
    stages: List[str],
    on_status: Optional[Callable[..., None]] = None,
    on_proc: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ReviewResult:
    wav_in = os.path.abspath(wav_in)
    srt_in = os.path.abspath(srt_in) if srt_in else None
    job_dir = os.path.abspath(job_dir)
    config_path = os.path.abspath(config_path)
    os.makedirs(job_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    t_def = int(cfg.get("subprocess", {}).get("timeout_sec_default", 900))
    t_omni = int(cfg.get("subprocess", {}).get("timeout_sec_omni", 1800))
    ffmpeg_bin = cfg.get("paths", {}).get("ffmpeg_bin", "ffmpeg")

    stage_cmds = {
        "s0": ([sys.executable, "-u", os.path.join(ROOT, "src", "pipelines", "s0_prepare.py"), "--wav", wav_in, "--job-dir", job_dir, "--ffmpeg", ffmpeg_bin], t_def),
        "s1": ([sys.executable, "-u", os.path.join(ROOT, "src", "pipelines", "s1_clean_dsp.py"), "--wav", wav_in, "--srt", srt_in or "", "--job-dir", job_dir, "--config", config_path], t_def),
        "s2": ([sys.executable, "-u", os.path.join(ROOT, "src", "pipelines", "s2_align_events.py"), "--job-dir", job_dir, "--config", config_path], t_def),
        "s3": ([sys.executable, "-u", os.path.join(ROOT, "src", "pipelines", "s3_polyphone_gop.py"), "--job-dir", job_dir, "--config", config_path], t_def),
        "s4": ([sys.executable, "-u", os.path.join(ROOT, "src", "pipelines", "s4_omni_review.py"), "--job-dir", job_dir, "--config", config_path], t_omni),
    }

    ranges = _stage_ranges(stages)
    executed = []

    def _emit(status_code: str, msg: str, progress: Optional[int] = None, stage: Optional[str] = None, current_chunk: Optional[int] = None, total_chunks: Optional[int] = None):
        if not on_status:
            return
        try:
            on_status(
                status_code,
                msg,
                progress=progress,
                stage=stage,
                current_chunk=current_chunk,
                total_chunks=total_chunks,
            )
        except TypeError:
            # 兼容只接收 (st, msg) 两个参数的调用方（如 run_cli.py）
            on_status(status_code, msg)

    for st in stages:
        if st not in stage_cmds:
            continue
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("任务已被用户手动取消")

        r0, r1 = ranges.get(st, (0.0, 99.0))
        _emit(f"running_{st}", f"正在执行 {st}", progress=int(round(r0)), stage=st)

        cmd, timeout = stage_cmds[st]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"

        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        if on_proc:
            on_proc(proc)

        stdout_lines: List[str] = []
        stderr_chunks: List[str] = []

        def _drain_stderr():
            if proc.stderr is None:
                return
            try:
                stderr_chunks.append(proc.stderr.read())
            except Exception:
                pass

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()

        deadline = time.time() + timeout
        timed_out = False
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    stdout_lines.append(line)
                    if cancel_event and cancel_event.is_set():
                        _kill_process_tree(proc)
                        break
                    if time.time() > deadline:
                        timed_out = True
                        _kill_process_tree(proc)
                        break
                    stripped = line.strip()
                    if stripped.startswith(PROGRESS_PREFIX):
                        try:
                            ev = json.loads(stripped[len(PROGRESS_PREFIX):])
                            frac = max(0.0, min(1.0, float(ev.get("fraction", 0.0))))
                            pct = int(round(r0 + (r1 - r0) * frac))
                            _emit(
                                f"running_{st}",
                                str(ev.get("message", f"正在执行 {st}")),
                                progress=min(99, pct),
                                stage=st,
                                current_chunk=ev.get("current_chunk"),
                                total_chunks=ev.get("total_chunks"),
                            )
                        except Exception:
                            pass
            proc.wait(timeout=30)
        finally:
            if on_proc:
                on_proc(None)
            err_thread.join(timeout=5)

        stages_dir = os.path.join(job_dir, "stages")
        os.makedirs(stages_dir, exist_ok=True)
        log_path = os.path.join(stages_dir, f"{st}.log")
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("".join(stdout_lines))
            err_txt = "".join(stderr_chunks)
            if err_txt:
                lf.write("\n--- STDERR ---\n" + err_txt)

        if cancel_event and cancel_event.is_set():
            raise RuntimeError("任务已被用户手动取消")
        if timed_out:
            raise RuntimeError(f"Stage {st} 执行超时（>{timeout}s），详见 {log_path}")
        if proc.returncode != 0:
            raise RuntimeError(f"Stage {st} 失败 (code={proc.returncode})，详见 {log_path}")
        executed.append(st)

    # 汇总各阶段产物
    stages_dir = os.path.join(job_dir, "stages")
    with open(os.path.join(stages_dir, "s1_result.json"), "r", encoding="utf-8") as f:
        s1 = json.load(f)
    issues_raw = s1.get("issues", [])
    stage_notes: Dict[str, str] = {}
    utmos_mean = None

    for st_name in ("s2", "s3", "s4"):
        p = os.path.join(stages_dir, f"{st_name}_result.json")
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("issues"):
                issues_raw = data["issues"]
            for k, v in (data.get("notes") or {}).items():
                stage_notes[k] = v
            if data.get("utmos_mean") is not None:
                utmos_mean = data["utmos_mean"]

    summary_data = dict(s1["summary"])
    summary_data["stages_executed"] = executed
    summary_data["stage_notes"] = stage_notes
    summary_data["utmos_mean"] = utmos_mean

    result = ReviewResult(
        task_id=task_id,
        summary=AudioSummary(**summary_data),
        issues=[ReviewIssue(**it) for it in issues_raw],
    )
    md = render_markdown(result)
    result.report_markdown = md

    with open(os.path.join(job_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(job_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    _emit("done", "评审完成", progress=100, stage="done")
    return result


class InMemoryQueueWorker:
    """无数据库、单卡串行内存任务队列（支持实时进度、取消与过期目录清理）。"""

    def __init__(self, tasks_dir: str, config_path: str):
        self.tasks_dir = os.path.abspath(tasks_dir)
        self.config_path = os.path.abspath(config_path)
        self._lock = threading.Lock()
        self._jobs: Dict[str, dict] = {}
        self._pending_order: List[str] = []
        self._q: "queue.Queue[str]" = queue.Queue()
        self._active_task_id: Optional[str] = None
        self._active_proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        os.makedirs(self.tasks_dir, exist_ok=True)

    @staticmethod
    def _to_kaml_status(internal_status: str) -> str:
        if internal_status == "queued":
            return "pending"
        if internal_status.startswith("running_"):
            return "processing"
        if internal_status == "done":
            return "completed"
        return "failed"

    def enqueue(self, task_id: str, wav_path: str, srt_path: Optional[str], job_dir: str, stages: List[str]):
        now = time.time()
        with self._lock:
            self._jobs[task_id] = {
                "task_id": task_id,
                "status": "queued",
                "kaml_status": "pending",
                "stage": "queued",
                "progress": 0,
                "current_chunk": None,
                "total_chunks": None,
                "message": "排队等待中",
                "error": None,
                "wav_path": wav_path,
                "srt_path": srt_path,
                "job_dir": os.path.abspath(job_dir),
                "stages": list(stages),
                "cancel_event": threading.Event(),
                "created_at": now,
                "updated_at": now,
            }
            self._pending_order.append(task_id)
        self._q.put(task_id)
        self.ensure_started()

    def get_job(self, task_id: str) -> Optional[dict]:
        with self._lock:
            j = self._jobs.get(task_id)
            if not j:
                return None
            pos = None
            if j["status"] == "queued" and task_id in self._pending_order:
                pos = self._pending_order.index(task_id) + 1
            elif j["status"].startswith("running_"):
                pos = 0
            q_size = len(self._pending_order) + (1 if self._active_task_id else 0)
            return {
                "task_id": j["task_id"],
                "status": j["status"],
                "kaml_status": j["kaml_status"],
                "stage": j["stage"],
                "progress": j["progress"],
                "current_chunk": j["current_chunk"],
                "total_chunks": j["total_chunks"],
                "queue_position": pos,
                "queue_size": q_size,
                "message": j["message"],
                "error": j["error"],
                "job_dir": j["job_dir"],
                "created_at": j["created_at"],
                "updated_at": j["updated_at"],
            }

    def get_runtime_state(self) -> dict:
        with self._lock:
            return {
                "active_task_id": self._active_task_id,
                "queue_size": len(self._pending_order),
                "tracked_jobs": len(self._jobs),
                "vram_idle": (self._active_task_id is None),
            }

    def cancel_job(self, task_id: str) -> Optional[dict]:
        proc_to_kill = None
        with self._lock:
            j = self._jobs.get(task_id)
            if not j:
                return None
            if j["status"] in ("done", "failed"):
                return {"already_finished": True, "status": j["kaml_status"], "message": "任务已结束"}
            j["cancel_event"].set()
            if j["status"] == "queued":
                if task_id in self._pending_order:
                    self._pending_order.remove(task_id)
                j["status"] = "failed"
                j["kaml_status"] = "failed"
                j["error"] = "任务已被用户手动取消"
                j["message"] = "任务已被用户手动取消"
                j["updated_at"] = time.time()
                return {"already_finished": False, "status": "failed", "message": "已从队列取消"}
            # 执行中：立即终止当前子进程释放显存
            j["message"] = "正在中止任务并释放显存..."
            j["updated_at"] = time.time()
            if self._active_task_id == task_id and self._active_proc is not None:
                proc_to_kill = self._active_proc
        if proc_to_kill is not None:
            _kill_process_tree(proc_to_kill)
        return {"already_finished": False, "status": "cancelling", "message": "已发送中止信号，子进程退出即归还显存"}

    def cleanup_expired(self, retention_hours: float = 24.0) -> dict:
        """清理过期 tasks/ 子目录与过期内存状态（严禁删除当前执行中或排队中的任务）。"""
        now = time.time()
        cutoff = now - max(0.1, float(retention_hours)) * 3600.0
        removed_dirs = 0
        removed_jobs = 0

        with self._lock:
            protected_ids: Set[str] = set(self._pending_order)
            if self._active_task_id:
                protected_ids.add(self._active_task_id)
            protected_dirs = {
                os.path.realpath(self._jobs[jid]["job_dir"])
                for jid in protected_ids
                if jid in self._jobs
            }
            # 清理内存里已结束且过期的记录
            stale_ids = [
                jid
                for jid, j in self._jobs.items()
                if jid not in protected_ids
                and j["status"] in ("done", "failed")
                and j["updated_at"] < cutoff
            ]
            for jid in stale_ids:
                self._jobs.pop(jid, None)
                removed_jobs += 1

        if os.path.isdir(self.tasks_dir):
            for entry in os.scandir(self.tasks_dir):
                if not entry.is_dir():
                    continue
                if entry.name in protected_ids:
                    continue
                try:
                    real_p = os.path.realpath(entry.path)
                    if real_p in protected_dirs:
                        continue
                    if entry.stat().st_mtime < cutoff:
                        shutil.rmtree(entry.path, ignore_errors=True)
                        removed_dirs += 1
                except Exception:
                    pass
        return {"removed_dirs": removed_dirs, "removed_jobs": removed_jobs, "retention_hours": retention_hours}

    def _update(
        self,
        task_id: str,
        status: str,
        message: str,
        progress: Optional[int] = None,
        stage: Optional[str] = None,
        current_chunk: Optional[int] = None,
        total_chunks: Optional[int] = None,
        error: Optional[str] = None,
    ):
        with self._lock:
            j = self._jobs.get(task_id)
            if not j:
                return
            j["status"] = status
            j["kaml_status"] = self._to_kaml_status(status)
            j["message"] = message
            if progress is not None:
                # 执行期间保持单调递增，避免进度条回跳
                j["progress"] = max(j["progress"], int(progress)) if status != "failed" else int(progress)
            if stage is not None:
                j["stage"] = stage
            if current_chunk is not None:
                j["current_chunk"] = current_chunk
            if total_chunks is not None:
                j["total_chunks"] = total_chunks
            if error is not None:
                j["error"] = error
            j["updated_at"] = time.time()

    def _set_active_proc(self, proc: Optional[subprocess.Popen]):
        with self._lock:
            self._active_proc = proc

    def ensure_started(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        while not self._stop:
            try:
                task_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._lock:
                j = self._jobs.get(task_id)
                if not j or j["cancel_event"].is_set() or j["status"] != "queued":
                    if task_id in self._pending_order:
                        self._pending_order.remove(task_id)
                    continue
                if task_id in self._pending_order:
                    self._pending_order.remove(task_id)
                self._active_task_id = task_id
                wav_path = j["wav_path"]
                srt_path = j["srt_path"]
                job_dir = j["job_dir"]
                stages = list(j["stages"])
                cancel_ev = j["cancel_event"]

            try:
                job_cfg = os.path.join(job_dir, "config.yaml")
                run_cfg = job_cfg if os.path.isfile(job_cfg) else self.config_path
                run_pipeline_serial(
                    task_id=task_id,
                    wav_in=wav_path,
                    srt_in=srt_path,
                    job_dir=job_dir,
                    config_path=run_cfg,
                    stages=stages,
                    on_status=lambda st, msg, **kw: self._update(task_id, st, msg, **kw),
                    on_proc=self._set_active_proc,
                    cancel_event=cancel_ev,
                )
            except Exception as e:
                self._update(task_id, "failed", str(e), error=str(e), stage="failed")
            finally:
                with self._lock:
                    self._active_task_id = None
                    self._active_proc = None
