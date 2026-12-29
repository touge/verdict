"""Stage 0：音频格式校验 + 派生 16kHz mono 推理副轨（不改动原始无损主轨）。"""

import argparse
import json
import os
import shutil
import subprocess
import wave
import numpy as np


def _resample_linear(mono: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return mono
    n_out = int(round(len(mono) * sr_out / sr_in))
    x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def run_prepare(wav_in: str, job_dir: str, ffmpeg_bin: str = "ffmpeg") -> dict:
    os.makedirs(job_dir, exist_ok=True)
    infer_wav = os.path.join(job_dir, "infer_16k_mono.wav")

    with wave.open(wav_in, "rb") as w:
        p = w.getparams()
    if p.sampwidth != 2:
        raise ValueError(f"Stage 1 需要 16-bit PCM WAV，当前 sampwidth={p.sampwidth}，请先转码。")

    used_ffmpeg = False
    if shutil.which(ffmpeg_bin):
        cmd = [
            ffmpeg_bin, "-y", "-i", wav_in,
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            infer_wav,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        used_ffmpeg = (res.returncode == 0 and os.path.isfile(infer_wav))

    if not used_ffmpeg:
        with wave.open(wav_in, "rb") as w:
            raw = w.readframes(p.nframes)
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        mono = data.reshape(-1, p.nchannels).mean(axis=1) if p.nchannels > 1 else data
        mono_16k = _resample_linear(mono, p.framerate, 16000)
        pcm = np.clip(mono_16k * 32768.0, -32768, 32767).astype(np.int16)
        with wave.open(infer_wav, "wb") as wo:
            wo.setnchannels(1)
            wo.setsampwidth(2)
            wo.setframerate(16000)
            wo.writeframes(pcm.tobytes())

    meta = {
        "input_wav": os.path.abspath(wav_in),
        "infer_16k_wav": os.path.abspath(infer_wav),
        "sample_rate": p.framerate,
        "channels": p.nchannels,
        "sample_width": p.sampwidth,
        "frames": p.nframes,
        "duration_sec": round(p.nframes / p.framerate, 6),
        "resample_backend": "ffmpeg" if used_ffmpeg else "numpy_linear_fallback",
    }
    stages_dir = os.path.join(job_dir, "stages")
    os.makedirs(stages_dir, exist_ok=True)
    out_json = os.path.join(stages_dir, "s0_meta.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"S0 DONE | infer={infer_wav} | backend={meta['resample_backend']}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    run_prepare(args.wav, args.job_dir, args.ffmpeg)
