"""命令行单集直跑入口（无需启动 Web 服务，方便在 4090 上快速调试与跑基准集）。"""

import argparse
import os
import sys
import uuid

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.queue_worker import run_pipeline_serial


def main():
    ap = argparse.ArgumentParser(description="评审（verdict）一期纯音频 CLI")
    ap.add_argument("--wav", required=True, help="输入 16-bit PCM WAV 路径")
    ap.add_argument("--srt", default=None, help="配对 SRT 字幕路径")
    ap.add_argument("--stages", default="prepare,clean,analyze,review", help="逗号分隔阶段，如 prepare,clean")
    ap.add_argument("--task-id", default=None, help="自定义任务 ID（默认随机）")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args()

    task_id = args.task_id or uuid.uuid4().hex[:10]
    job_dir = os.path.join(ROOT, "tasks", task_id)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    res = run_pipeline_serial(
        task_id=task_id,
        wav_in=args.wav,
        srt_in=args.srt,
        job_dir=job_dir,
        config_path=args.config,
        stages=stages,
        on_status=lambda st, msg, **_kw: print(f"[{st}] {msg}"),
    )
    print(f"\nALL DONE | task_id={res.task_id}")
    print(f"  clean_wav : {res.summary.clean_wav} (zero_drift={res.summary.zero_drift})")
    print(f"  pops_muted: {res.summary.pops_muted}")
    print(f"  issues    : {len(res.issues)}")
    print(f"  report.md : {os.path.join(job_dir, 'report.md')}")
    print(f"  result.json: {os.path.join(job_dir, 'result.json')}")


if __name__ == "__main__":
    main()
