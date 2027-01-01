"""阶段 prepare：音频格式校验与自动转码（支持 mp3/flac/m4a/ogg/24-bit wav 等）+ 派生 16kHz mono 推理副轨。

- 已是 16-bit PCM WAV：零拷贝直通，不额外落盘转码文件。
- 其他格式（mp3 / flac / m4a / ogg / 24-bit 或 float wav 等）：调用 ffmpeg 自动转为
  ``stages/normalized_input.wav``（保留原采样率与原声道），供 ``clean`` 阶段无损处理。
"""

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


def _probe_pcm16_wav(path: str):
    """若 path 已是合法 16-bit PCM WAV，返回 wave params；否则返回 None。"""
    try:
        with wave.open(path, "rb") as w:
            p = w.getparams()
        if p.sampwidth == 2 and p.nframes > 0:
            return p
    except Exception:
        pass
    return None


def _transcode_to_pcm16_wav(src: str, dst: str, ffmpeg_bin: str) -> None:
    if not shutil.which(ffmpeg_bin):
        raise RuntimeError(
            f"输入不是 16-bit PCM WAV，且未检测到 ffmpeg（配置 ffmpeg_bin={ffmpeg_bin}）。"
        )
    cmd = [
        ffmpeg_bin, "-y", "-v", "error",
        "-i", src,
        "-vn",
        "-c:a", "pcm_s16le",
        dst,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not os.path.isfile(dst):
        err = (res.stderr or "").strip()[-400:]
        raise RuntimeError(f"ffmpeg 转码为 16-bit PCM WAV 失败 (code={res.returncode}): {err}")


def run_prepare(wav_in: str, job_dir: str, ffmpeg_bin: str = "ffmpeg") -> dict:
    stages_dir = os.path.join(job_dir, "stages")
    os.makedirs(stages_dir, exist_ok=True)
    infer_wav = os.path.join(stages_dir, "infer_16k_mono.wav")

    p = _probe_pcm16_wav(wav_in)
    transcoded = False
    clean_input_wav = os.path.abspath(wav_in)

    if p is None:
        normalized_wav = os.path.join(stages_dir, "normalized_input.wav")
        _transcode_to_pcm16_wav(wav_in, normalized_wav, ffmpeg_bin)
        p = _probe_pcm16_wav(normalized_wav)
        if p is None:
            raise RuntimeError(f"ffmpeg 转码产物异常（非有效 16-bit PCM WAV 或为空）：{normalized_wav}")
        clean_input_wav = os.path.abspath(normalized_wav)
        transcoded = True

    used_ffmpeg = False
    if shutil.which(ffmpeg_bin):
        cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-i", clean_input_wav,
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            infer_wav,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        used_ffmpeg = (res.returncode == 0 and os.path.isfile(infer_wav))

    if not used_ffmpeg:
        with wave.open(clean_input_wav, "rb") as w:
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
        "normalized_wav": clean_input_wav,
        "transcoded": transcoded,
        "infer_16k_wav": os.path.abspath(infer_wav),
        "sample_rate": p.framerate,
        "channels": p.nchannels,
        "sample_width": p.sampwidth,
        "frames": p.nframes,
        "duration_sec": round(p.nframes / p.framerate, 6),
        "resample_backend": "ffmpeg" if used_ffmpeg else "numpy_linear_fallback",
    }
    out_json = os.path.join(stages_dir, "prepare.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"PREPARE DONE | transcoded={transcoded} | infer={infer_wav} | backend={meta['resample_backend']}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    run_prepare(args.wav, args.job_dir, args.ffmpeg)
