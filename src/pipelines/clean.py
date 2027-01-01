"""阶段 clean：v3 零漂移波形清洗 + 软拐点限幅 + SRT 语感/扩展多音字粗筛 + 自动切片。"""

import argparse
import json
import math
import os
import re
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils.formatting import fmt_ts


def parse_srt(path: Optional[str]) -> List[Tuple[int, float, float, str]]:
    if not path or not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    cues = []
    for b in re.split(r"\n\s*\n", text.strip()):
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            m = re.match(
                r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
                lines[1],
            )
            if m:
                g = [int(v) for v in m.groups()]
                t0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
                t1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
                cues.append((int(lines[0]), t0, t1, " ".join(lines[2:])))
    return cues


def find_cue(cues, t: float) -> str:
    for idx, t0, t1, txt in cues:
        if t0 - 0.5 <= t <= t1 + 0.5:
            return f"#{idx} [{fmt_ts(t0)}-{fmt_ts(t1)}] {txt}"
    return "(silence gap)"


def pop_score(pk: float, p_min: float = 0.0055, p_max: float = 0.060) -> float:
    p = max(p_min, min(p_max, float(pk)))
    val = 1.0 + 9.0 * (math.log10(p) - math.log10(p_min)) / (math.log10(p_max) - math.log10(p_min))
    return round(min(10.0, max(1.0, val)), 1)


def pause_score(dur_ms: int) -> float:
    return round(min(10.0, max(1.0, 1.0 + 9.0 * (dur_ms - 300) / 300.0)), 1)


def rate_score(cps: float, median_cps: float) -> float:
    return round(min(10.0, max(1.0, 1.0 + 9.0 * (abs(cps - median_cps) - 0.5) / 1.7)), 1)


# 扩展后的中文高危多音字正则（补齐调转/调整/露/模/藏/传/量等常见盲区）
TRICKY_POLYPHONES = [
    ("壳", r"地壳|外壳|躯壳|贝壳"),
    ("没", r"[淹吞沉埋]没|没入"),
    ("给", r"[供补自]给"),
    ("重", r"重[新复建塑叠合启返]|重重"),
    ("露", r"暴露|裸露|露出|露出来|泄露|露面|露在"),
    ("塞", r"堵塞|阻塞|塞满|塞进|活塞"),
    ("载", r"过载|满载|负载|承载|千载|记载"),
    ("泊", r"湖泊|停泊|漂泊"),
    ("着", r"着陆|附着|着火|执着"),
    ("弹", r"反弹|弹性|弹出来|子弹|核弹"),
    ("调", r"精调|微调|调音台|失调|协调|调谐|调制|调转|调校|调整"),
    ("长", r"长出|生长|长成|滋长|疯长"),
    ("曲", r"曲率|弯曲|扭曲|翘曲|弯弯曲曲"),
    ("转", r"运转|旋转|自转|公转|打转"),
    ("模", r"模样|模型|模拟|模板"),
    ("藏", r"藏着|隐藏|埋藏|矿藏|宝藏"),
    ("传", r"传得|传说|传奇|传记|自传"),
    ("量", r"测量|量出来|衡量|估量"),
    ("差", r"相差|差池|参差|出差|差价|误差|偏差"),
]


def _save_clip(arr: np.ndarray, sr: int, nch: int, t0: float, t1: float, path: str):
    s0 = max(0, int(t0 * sr))
    s1 = min(arr.shape[0], int(t1 * sr))
    if s1 <= s0:
        return False
    seg = arr[s0:s1]
    pcm = np.clip(seg * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return True


def run_stage1(wav_in: str, srt_in: Optional[str], job_dir: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    dc = cfg.get("dsp_clean", {})
    os.makedirs(job_dir, exist_ok=True)
    clips_dir = os.path.join(job_dir, "clips")
    if dc.get("export_clips", True):
        os.makedirs(clips_dir, exist_ok=True)

    clean_wav = os.path.join(job_dir, "clean_master.wav")

    # 若 prepare 阶段已做多格式自动转码（如 mp3 / flac / 24-bit wav），优先读取转码后的无损 16-bit PCM WAV
    src_wav = wav_in
    prep_json = os.path.join(job_dir, "stages", "prepare.json")
    if os.path.isfile(prep_json):
        with open(prep_json, "r", encoding="utf-8") as pf:
            norm_wav = json.load(pf).get("normalized_wav")
        if norm_wav and os.path.isfile(norm_wav):
            src_wav = norm_wav

    with wave.open(src_wav, "rb") as w:
        params = w.getparams()
        sr, nch, sw = params.framerate, params.nchannels, params.sampwidth
        raw = w.readframes(params.nframes)
    if sw != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported (run prepare stage to auto-transcode), got sampwidth={sw}")

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        x = data.reshape(-1, nch)
        mono = x.mean(axis=1)
    else:
        x = data
        mono = data

    hop_ms = float(dc.get("hop_ms", 10))
    hop = int((hop_ms / 1000.0) * sr)
    nf = len(mono) // hop
    grid = mono[: nf * hop].reshape(nf, hop)
    pk = np.abs(grid).max(axis=1)
    rms = np.sqrt((grid ** 2).mean(axis=1))

    raw_act = pk >= 0.0040
    act = raw_act.copy()
    act[1:-1] |= raw_act[:-2] & raw_act[2:]

    max_pop_ms = dc.get("max_pop_ms", 85)
    min_pk = dc.get("min_pop_peak", 0.0055)
    max_pk = dc.get("max_pop_peak", 0.060)
    max_rms = dc.get("max_pop_rms", 0.018)
    l_bins = max(1, int(round(dc.get("left_silence_ms", 100) / hop_ms)))
    r_bins = max(1, int(round(dc.get("right_silence_ms", 80) / hop_ms)))

    pops = []
    i = 0
    while i < nf:
        if act[i]:
            j = i
            while j < nf and act[j]:
                j += 1
            dur_ms = int(round((j - i) * hop_ms))
            max_p = float(pk[i:j].max())
            max_r = float(rms[i:j].max())
            if dur_ms <= max_pop_ms and min_pk <= max_p <= max_pk and max_r <= max_rms:
                l_q = (i >= l_bins) and bool(np.all(rms[i - l_bins : i] < 0.0018))
                r_q = (j + r_bins <= nf) and bool(np.all(rms[j : j + r_bins] < 0.0018))
                near_dz = (j + 30 <= nf) and (int(np.sum(pk[j : j + 35] < 0.0006)) >= 25)
                if (l_q and r_q) or (l_q and near_dz):
                    pops.append((i * hop_ms / 1000.0, j * hop_ms / 1000.0, dur_ms, max_p, max_r))
            i = j
        else:
            i += 1

    # Zero-duration-drift mute
    y = x.copy()
    fade_len = int((dc.get("fade_ms", 12) / 1000.0) * sr)
    pad_len = int((dc.get("mute_pad_ms", 15) / 1000.0) * sr)
    for t0, t1, dms, mp, mr in pops:
        s0 = max(0, int(t0 * sr) - pad_len)
        s1 = min(len(mono), int(t1 * sr) + pad_len)
        f0 = max(0, s0 - fade_len)
        f1 = min(len(mono), s1 + fade_len)
        if s0 > f0:
            w_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, s0 - f0, dtype=np.float32)))
            y[f0:s0] *= w_out[:, None] if nch > 1 else w_out
        y[s0:s1] = 0.0
        if f1 > s1:
            w_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f1 - s1, dtype=np.float32)))
            y[s1:f1] *= w_in[:, None] if nch > 1 else w_in

    # Soft-knee limiter
    thresh = float(dc.get("limiter_thresh", 0.36))
    ceil = float(dc.get("limiter_ceil", 0.42))
    blk = int(0.010 * sr)
    abs_y = np.abs(y).max(axis=1) if nch > 1 else np.abs(y)
    nb = (len(mono) + blk - 1) // blk
    pad_y = np.pad(abs_y, (0, nb * blk - len(mono)))
    bmax = pad_y.reshape(nb, blk).max(axis=1)
    env = np.maximum.reduce([bmax, np.roll(bmax, -1), np.roll(bmax, 1)])
    env[0], env[-1] = bmax[0], bmax[-1]
    gain_b = np.ones(nb, dtype=np.float32)
    over = env > thresh
    if np.any(over):
        span = ceil - thresh
        gain_b[over] = (thresh + span * np.tanh((env[over] - thresh) / span)) / env[over]
    gain_s = np.interp(
        np.arange(len(mono), dtype=np.float32),
        np.arange(nb, dtype=np.float32) * blk + blk * 0.5,
        gain_b,
    ).astype(np.float32)
    y_fixed = y * (gain_s[:, None] if nch > 1 else gain_s)

    clipped = np.clip(y_fixed * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(clean_wav, "wb") as w:
        w.setparams(params)
        w.writeframes(clipped.tobytes())

    with wave.open(clean_wav, "rb") as wchk:
        out_frames = wchk.getnframes()

    cues = parse_srt(srt_in)
    mid_pauses, rates, poly_hits = [], [], []
    if cues:
        min_pause_bins = int(round(dc.get("min_pause_ms", 320) / hop_ms))
        rel_min, rel_max = dc.get("pause_rel_min", 0.20), dc.get("pause_rel_max", 0.82)
        for idx, t0, t1, txt in cues:
            if " " in txt.strip():
                continue
            s0, s1 = int((t0 + 0.12) * sr), int((t1 - 0.12) * sr)
            if s1 <= s0:
                continue
            seg = mono[s0:s1]
            snf = len(seg) // hop
            if snf < 30:
                continue
            srms = np.sqrt((seg[: snf * hop].reshape(snf, hop) ** 2).mean(axis=1))
            quiet = srms < 0.003
            sp = np.where(~quiet)[0]
            if len(sp) < 10:
                continue
            cur = best_len = best_pos = 0
            for k in range(sp[0], sp[-1] + 1):
                if quiet[k]:
                    cur += 1
                    if cur > best_len:
                        best_len = cur
                        best_pos = k - cur + 1
                else:
                    cur = 0
            rel_pos = (best_pos - sp[0]) / max(1, sp[-1] - sp[0])
            if best_len >= min_pause_bins and rel_min <= rel_pos <= rel_max:
                mid_pauses.append((int(round(best_len * hop_ms)), idx, t0, t1, rel_pos, txt))
        mid_pauses.sort(reverse=True)

        for idx, t0, t1, txt in cues:
            han = len(re.findall(r"[\u4e00-\u9fff]", txt))
            dur = t1 - t0
            if han >= 6 and dur > 0.3:
                rates.append((han / dur, idx, t0, t1, han, dur, txt))
        rates.sort()

        for char_label, pat in TRICKY_POLYPHONES:
            for idx, t0, t1, txt in cues:
                m = re.search(pat, txt)
                if m:
                    poly_hits.append((char_label, m.group(0), idx, t0, t1, txt))

    median_cps = float(np.median([r[0] for r in rates])) if rates else 4.0
    pad_pre = float(dc.get("clip_pad_pre_sec", 0.8))
    pad_post = float(dc.get("clip_pad_post_sec", 0.8))
    export_clips = bool(dc.get("export_clips", True))

    issues = []
    n_seq = 0

    pops_shown = sorted(pops, key=lambda r: r[3], reverse=True)[: int(dc.get("max_pops_listed", 25))]
    pops_shown.sort(key=lambda r: r[0])
    for t0, t1, dms, mp, mr in pops_shown:
        n_seq += 1
        iid = f"pop_{n_seq:04d}"
        rel_clip = None
        if export_clips:
            cpath = os.path.join(clips_dir, f"{iid}.wav")
            if _save_clip(y_fixed, sr, nch, t0 - 1.5, t1 + 0.8, cpath):
                rel_clip = f"clips/{iid}.wav"
        issues.append({
            "id": iid,
            "category": "pop",
            "start_sec": round(t0, 3),
            "end_sec": round(t1, 3),
            "subtitle": find_cue(cues, t0),
            "algo_score": pop_score(mp, min_pk, max_pk),
            "metrics": {"dur_ms": dms, "orig_peak": round(mp, 5), "orig_rms": round(mr, 5), "muted_to_zero": True},
            "verdict": "pending",
            "reason": "已压制归零，待复听确认字尾完整",
            "clip_relpath": rel_clip,
        })

    pauses_shown = sorted(mid_pauses[: int(dc.get("max_pauses_listed", 20))], key=lambda r: r[2])
    for dms, idx, t0, t1, rp, txt in pauses_shown:
        n_seq += 1
        iid = f"pause_{n_seq:04d}"
        rel_clip = None
        if export_clips:
            cpath = os.path.join(clips_dir, f"{iid}.wav")
            if _save_clip(y_fixed, sr, nch, t0 - 0.3, t1 + 0.3, cpath):
                rel_clip = f"clips/{iid}.wav"
        issues.append({
            "id": iid,
            "category": "pause",
            "start_sec": round(t0, 3),
            "end_sec": round(t1, 3),
            "subtitle": txt,
            "algo_score": pause_score(dms),
            "metrics": {"pause_ms": dms, "rel_pos": round(rp, 3), "cue_index": idx},
            "verdict": "pending",
            "reason": "待听审（区分自然强调与 AI 异常断句）",
            "clip_relpath": rel_clip,
        })

    k = int(dc.get("rate_top_k", 6))
    rate_outliers = rates[:k] + rates[-k:] if len(rates) >= 2 * k else rates[:]
    seen = set()
    rate_shown = []
    for r in rate_outliers:
        if r[1] not in seen:
            seen.add(r[1])
            rate_shown.append(r)
    rate_shown.sort(key=lambda r: r[2])
    for cps, idx, t0, t1, han, dur, txt in rate_shown:
        n_seq += 1
        iid = f"rate_{n_seq:04d}"
        rel_clip = None
        if export_clips:
            cpath = os.path.join(clips_dir, f"{iid}.wav")
            if _save_clip(y_fixed, sr, nch, t0 - pad_pre, t1 + pad_post, cpath):
                rel_clip = f"clips/{iid}.wav"
        issues.append({
            "id": iid,
            "category": "rate",
            "start_sec": round(t0, 3),
            "end_sec": round(t1, 3),
            "subtitle": txt,
            "algo_score": rate_score(cps, median_cps),
            "metrics": {
                "cps": round(cps, 3),
                "han_count": han,
                "dur_sec": round(dur, 3),
                "rate_kind": "偏慢拖拽" if cps < median_cps else "偏快抢拍",
                "cue_index": idx,
            },
            "verdict": "pending",
            "reason": "待听审（区分排比/情绪节奏与真抢拍/拖拽）",
            "clip_relpath": rel_clip,
        })

    poly_shown = sorted(poly_hits, key=lambda r: r[3])
    for ch, word, idx, t0, t1, txt in poly_shown:
        n_seq += 1
        iid = f"poly_{n_seq:04d}"
        rel_clip = None
        if export_clips:
            cpath = os.path.join(clips_dir, f"{iid}.wav")
            if _save_clip(y_fixed, sr, nch, t0 - 0.15, t1 + 0.15, cpath):
                rel_clip = f"clips/{iid}.wav"
        issues.append({
            "id": iid,
            "category": "polyphone",
            "start_sec": round(t0, 3),
            "end_sec": round(t1, 3),
            "subtitle": txt,
            "target_word": word,
            "algo_score": None,
            "metrics": {"char": ch, "matched_word": word, "cue_index": idx},
            "verdict": "pending",
            "reason": "待读音核验",
            "heard_pinyin": None,
            "clip_relpath": rel_clip,
        })

    payload = {
        "summary": {
            "input_wav": os.path.abspath(wav_in),
            "clean_wav": os.path.abspath(clean_wav),
            "sample_rate": sr,
            "channels": nch,
            "sample_width": sw,
            "frames_in": params.nframes,
            "frames_out": out_frames,
            "zero_drift": (params.nframes == out_frames),
            "duration_sec": round(params.nframes / sr, 3),
            "pops_muted": len(pops),
            "peak_before": round(float(np.abs(mono).max()), 5),
            "peak_after": round(float(np.abs(y_fixed).max()), 5),
            "median_cps": round(median_cps, 3),
            "valid_cue_count": len(rates),
        },
        "issues": issues,
        "srt_path": os.path.abspath(srt_in) if srt_in else None,
        "cues": [
            {"idx": idx, "start": round(t0, 3), "end": round(t1, 3), "text": txt}
            for idx, t0, t1, txt in cues
        ],
    }
    stages_dir = os.path.join(job_dir, "stages")
    os.makedirs(stages_dir, exist_ok=True)
    out_json = os.path.join(stages_dir, "clean.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"CLEAN DONE | POPS={len(pops)} | ISSUES={len(issues)} | MATCH={params.nframes == out_frames}")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--srt", default="")
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    run_stage1(args.wav, args.srt or None, args.job_dir, cfg)
