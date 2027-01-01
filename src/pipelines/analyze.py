"""阶段 analyze（独立子进程）：全片 SenseVoice 发音/吞字核对 + Qwen3-ForcedAligner-0.6B 字级对齐 + UTMOS 自然度评分。

退出进程即 100% 释放 CUDA 显存。若本地尚未下载权重，优雅跳过并在 stages/analyze.json 记录原因。
"""

import argparse
import difflib
import inspect
import json
import os
import re
import sys
import types
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve_model_dir(cfg: dict, sub_dir: str) -> str:
    if os.path.isabs(sub_dir):
        return sub_dir
    base = (cfg.get("paths") or {}).get("models_dir", "models")
    base_abs = base if os.path.isabs(base) else os.path.join(ROOT, base)
    return os.path.join(base_abs, sub_dir)


def _exists_dir(path: str) -> bool:
    return os.path.isdir(path) and any(
        not e.name.startswith(("._", ".")) for e in os.scandir(path)
    )


def _clean_subtitle(text: str) -> str:
    s = str(text or "").strip()
    if s in ("(silence gap)", ""):
        return ""
    s = re.sub(r"^#\d+\s+\[\d+:\d+\.\d+-\d+:\d+\.\d+\]\s*", "", s).strip()
    return s


def _emit_progress(fraction: float, message: str, current_chunk: int = 0, total_chunks: int = 0):
    payload = {
        "fraction": round(max(0.0, min(1.0, float(fraction))), 4),
        "message": message,
        "current_chunk": current_chunk or None,
        "total_chunks": total_chunks or None,
    }
    print(f"VERDICT_PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _strip_sv_tags(text: str) -> str:
    return re.sub(r"<\|[^|]*\|>", "", str(text or "")).strip()


def _to_han_and_py(text: str):
    """提取汉字及无调拼音列表（忽略标点空白，仅保留汉字与英文字母）。"""
    from pypinyin import Style, pinyin  # type: ignore

    # 仅保留汉字与 ASCII 字母（用于捕捉 ASR 把生僻字听成字母如 "C神星" / "dy"）
    chars = re.findall(r"[\u4e00-\u9fffA-Za-z]", text or "")
    out_chars, out_pys = [], []
    for ch in chars:
        if "\u4e00" <= ch <= "\u9fff":
            py = pinyin(ch, style=Style.NORMAL, heteronym=False)[0][0].lower()
            out_chars.append(ch)
            out_pys.append(py)
        else:
            out_chars.append(ch.lower())
            out_pys.append(f"@{ch.lower()}")
    return out_chars, out_pys


# 常见无害口语同音/多音/轻声等价组（减少全片扫描误报）
_EQ_PY = {
    "de": "de", "di": "de",
    "le": "le", "liao": "le",
    "na": "na", "nei": "na",
    "zhe": "zhe", "zhei": "zhe",
    "shui": "shui", "shei": "shui",
}


def _norm_py(py: str) -> str:
    if py.startswith("@"):
        return py
    return _EQ_PY.get(py, py)


def _py_close(a: str, b: str) -> bool:
    """判断两个拼音是否为同音或极易混淆的轻微 ASR 抖动（不掩盖真实错读）。"""
    if a == b:
        return True
    if a.startswith("@") or b.startswith("@"):
        return False
    na, nb = _norm_py(a), _norm_py(b)
    if na == nb:
        return True
    # 常见前后鼻音/平翘舌轻微识别抖动（可保留严格模式，这里只容忍最常见的 ASR 误听）
    pairs = {
        frozenset(("in", "ing")), frozenset(("en", "eng")), frozenset(("an", "ang")),
    }
    for x, y in pairs:
        if (na.endswith(x) and nb.endswith(y) and na[:-len(x)] == nb[:-len(y)]) or (
            na.endswith(y) and nb.endswith(x) and na[:-len(y)] == nb[:-len(x)]
        ):
            return True
    # 常见 ASR 同形/近音单字混淆（如 de/di、z/zh、c/ch、s/sh）
    for c1, c2 in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if na.replace(c1, c2, 1) == nb.replace(c1, c2, 1) and (na.startswith(c1) or nb.startswith(c1)):
            return True
    return False


def _compare_cue_asr(sub_text: str, asr_raw: str):
    """比对单句字幕与 SenseVoice 转写，返回 (is_suspicious, target_word, detail, score)。"""
    # 若原字幕含数字/英文字母，跳过易因读法展开造成的误报（如 2026 / AI / KM）
    if re.search(r"[A-Za-z0-9]", sub_text or ""):
        return False, "", "", 0.0
    asr_clean = _strip_sv_tags(asr_raw)
    if not asr_clean:
        return False, "", "", 0.0
    # 跳过带明显汉字数字/量词展开差异（如 "二零二六" vs "2026"）
    if re.search(r"\d", asr_clean):
        return False, "", "", 0.0

    sc, spy = _to_han_and_py(sub_text)
    ac, apy = _to_han_and_py(asr_clean)
    if len(sc) < 2 or not ac:
        return False, "", "", 0.0

    sm = difflib.SequenceMatcher(None, spy, apy)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        # 忽略句首/句尾因切片前后缓冲带进来的邻句纯插入（纯 insert）
        if tag == "insert" and (i1 == 0 or i1 == len(spy)):
            continue
        # 忽略单字句首/句尾被切半的纯 delete（留给其它声学质检处理）
        if tag == "delete" and (i1 == 0 or i2 == len(spy)) and (i2 - i1) <= 1:
            continue
        sub_seg = "".join(sc[i1:i2])
        asr_seg = "".join(ac[j1:j2])
        sub_py_seg = spy[i1:i2]
        asr_py_seg = apy[j1:j2]
        # 若只是等长且每个音节都属于极近 ASR 抖动，忽略
        if tag == "replace" and len(sub_py_seg) == len(asr_py_seg) and all(
            _py_close(x, y) for x, y in zip(sub_py_seg, asr_py_seg)
        ):
            continue
        # 若出现英文字母替代汉字（如 "C神星" / "dy"），必抓高危！
        has_latin = any(p.startswith("@") for p in asr_py_seg)
        diffs.append((tag, sub_seg, asr_seg, " ".join(sub_py_seg), " ".join(p.lstrip("@") for p in asr_py_seg), has_latin))

    if not diffs:
        return False, "", "", 0.0

    # 只挑最严重的一个片段作 target_word，并把所有差异拼进 detail
    diffs.sort(key=lambda d: (not d[5], -(len(d[1]) + len(d[2]))))
    primary = diffs[0]
    has_latin_any = any(d[5] for d in diffs)
    # 若仅有一个普通单字替换且没有字母异常、且两边拼音首字母完全相同（多为常见近音错字或 ASR 噪声），降权重
    total_sub = max(1, len(sc))
    mismatch_chars = sum(max(len(d[1]), len(d[2])) for d in diffs)
    ratio = mismatch_chars / total_sub
    if has_latin_any:
        score = 9.2
    else:
        score = round(min(9.5, max(5.5, 5.5 + ratio * 8.0)), 1)

    target_word = primary[1] or primary[2]
    detail_parts = []
    for tag, sseg, aseg, spy_s, apy_s, _ in diffs:
        if tag == "replace":
            detail_parts.append(f"「{sseg}」({spy_s}) -> 听成「{aseg}」({apy_s})")
        elif tag == "delete":
            detail_parts.append(f"疑似吞/漏字「{sseg}」({spy_s})")
        elif tag == "insert":
            detail_parts.append(f"疑似多字/杂音「{aseg}」({apy_s})")
    return True, target_word, "；".join(detail_parts), score


def _load_qwen3_forced_aligner(full_dir: str, device: str):
    """兼容 transformers 5.x 的 qwen-asr Qwen3ForcedAligner 加载器（不修改 site-packages）。"""
    import torch  # type: ignore
    import transformers.modeling_rope_utils as _ru  # type: ignore
    import transformers.models.auto.configuration_auto as _ca  # type: ignore
    import transformers.models.auto.modeling_auto as _ma  # type: ignore
    import transformers.models.auto.processing_auto as _pa  # type: ignore
    import transformers.utils.generic as _g  # type: ignore

    sys.modules.setdefault("nagisa", types.ModuleType("nagisa"))

    orig_cmi = _g.check_model_inputs
    if not getattr(_g, "_verdict_cmi_patched", False):
        _g.check_model_inputs = lambda f=None: orig_cmi(f) if callable(f) else orig_cmi
        _g._verdict_cmi_patched = True

    for cls in (_ca.AutoConfig, _ma.AutoModel, _pa.AutoProcessor):
        if not getattr(cls, "_verdict_reg_patched", False):
            orig_reg = cls.register
            cls.register = classmethod(
                lambda c, k, v, exist_ok=True, _r=orig_reg: _r(k, v, exist_ok=True)
            )
            cls._verdict_reg_patched = True

    def _default_rope(cfg, device=None, seq_len=None):
        theta = (
            cfg.rope_theta
            if hasattr(cfg, "rope_theta")
            else cfg.rope_parameters["rope_theta"]
        )
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, cfg.head_dim, 2, dtype=torch.int64, device=device).float()
                / cfg.head_dim
            )
        )
        return inv_freq, 1.0

    _ru.ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)

    import qwen_asr.core.transformers_backend.configuration_qwen3_asr as _qc  # type: ignore
    import qwen_asr.core.transformers_backend.modeling_qwen3_asr as _mq  # type: ignore

    if not getattr(_qc, "_verdict_cfg_patched", False):
        orig_gtc = _qc.Qwen3ASRConfig.get_text_config
        _qc.Qwen3ASRConfig.get_text_config = (
            lambda self, decoder=False: orig_gtc(self, decoder)
            if hasattr(self, "thinker_config")
            else self
        )
        _qc.Qwen3ASRThinkerConfig.pad_token_id = None
        _qc._verdict_cfg_patched = True

    if not getattr(_mq, "_verdict_cm_patched", False):
        orig_cm = _mq.create_causal_mask
        ok_keys = set(inspect.signature(orig_cm).parameters)
        _mq.create_causal_mask = lambda **kw: orig_cm(
            **{
                ("inputs_embeds" if k == "input_embeds" else k): v
                for k, v in kw.items()
                if ("inputs_embeds" if k == "input_embeds" else k) in ok_keys
            }
        )
        _mq._verdict_cm_patched = True

    from qwen_asr import Qwen3ForcedAligner  # type: ignore
    from qwen_asr.core.transformers_backend import Qwen3ASRProcessor as _QProc  # type: ignore

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    fa = Qwen3ForcedAligner.from_pretrained(
        full_dir,
        dtype=dtype,
        device_map=device,
        use_kernels=False,
    )
    fa.processor = _QProc.from_pretrained(full_dir)
    return fa


def _find_target_span(aligned_items, target_word: str):
    if not target_word or not aligned_items:
        return None
    full_txt = "".join(it.text for it in aligned_items)
    pos = full_txt.find(target_word)
    if pos < 0:
        return None
    end_pos = pos + len(target_word)
    cur = 0
    t0 = t1 = None
    for it in aligned_items:
        nxt = cur + len(it.text)
        if nxt > pos and cur < end_pos:
            if t0 is None:
                t0 = float(it.start_time)
            t1 = float(it.end_time)
        cur = nxt
    if t0 is not None and t1 is not None:
        return [round(t0, 3), round(t1, 3)]
    return None


def run_stage2(job_dir: str, cfg: dict):
    stages_dir = os.path.join(job_dir, "stages")
    s1_path = os.path.join(stages_dir, "clean.json")
    s0_path = os.path.join(stages_dir, "prepare.json")
    with open(s1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    infer_wav = None
    if os.path.isfile(s0_path):
        with open(s0_path, "r", encoding="utf-8") as f:
            infer_wav = json.load(f).get("infer_16k_wav")

    m_cfg = cfg.get("models", {})
    issues = s1.get("issues", [])
    cues = s1.get("cues", [])
    clean_wav = (s1.get("summary") or {}).get("clean_wav")
    clips_dir = os.path.join(job_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    notes = {}
    utmos_mean = None

    # 1. SenseVoiceSmall（先跑全片字幕听写扫描捕捉生僻字/错读/吞字，再核验既有候选切片）
    sv_dir = _resolve_model_dir(cfg, m_cfg.get("sensevoice", {}).get("local_dir", "sensevoice-small"))
    if not m_cfg.get("sensevoice", {}).get("enabled", True):
        notes["sensevoice"] = "已在配置中禁用"
    elif not _exists_dir(sv_dir):
        notes["sensevoice"] = f"未检测到本地权重 {sv_dir}，已跳过事件检测"
    else:
        try:
            import numpy as np  # type: ignore
            import soundfile as sf  # type: ignore
            import torch  # type: ignore
            from funasr import AutoModel  # type: ignore

            full_sv = sv_dir
            model = AutoModel(model=full_sv, device="cuda:0", disable_update=True)

            # 1a. 全片逐句 ASR 盲听核对（抓生僻字如“阋神星”、漏字、明显错读）
            asr_flagged = 0
            asr_checked = 0
            if cues and infer_wav and os.path.isfile(infer_wav):
                wav_16k, sr16 = sf.read(infer_wav, dtype="float32")
                if wav_16k.ndim > 1:
                    wav_16k = wav_16k.mean(axis=1)
                n16 = wav_16k.shape[0]
                src_hi = clean_wav if (clean_wav and os.path.isfile(clean_wav)) else infer_wav
                wav_hi, sr_hi = sf.read(src_hi, dtype="float32")
                n_hi = wav_hi.shape[0]
                asr_seq = 0
                sv_batch = max(1, int(m_cfg.get("sensevoice", {}).get("batch_size", 16)))
                valid_cues = []
                for cue in cues:
                    t0 = float(cue["start"])
                    t1 = float(cue["end"])
                    txt = str(cue.get("text") or "").strip()
                    if not txt or t1 - t0 < 0.25:
                        continue
                    s0 = max(0, int((t0 - 0.08) * sr16))
                    s1 = min(n16, int((t1 + 0.08) * sr16))
                    if s1 <= s0:
                        continue
                    valid_cues.append((cue, t0, t1, txt, wav_16k[s0:s1]))

                total_cues = len(valid_cues)
                for b0 in range(0, total_cues, sv_batch):
                    chunk = valid_cues[b0 : b0 + sv_batch]
                    batch_inputs = [x[4] for x in chunk]
                    try:
                        batch_res = model.generate(
                            input=batch_inputs,
                            language="zh",
                            use_itn=False,
                            batch_size_s=300,
                        )
                    except Exception as e:
                        print(f"[analyze] SenseVoice batch fallback to single ({type(e).__name__}: {e})", flush=True)
                        batch_res = []
                        for x in chunk:
                            r = model.generate(input=x[4], language="zh", use_itn=False)
                            batch_res.append(r[0] if r else {"text": ""})
                    for (cue, t0, t1, txt, _), r_item in zip(chunk, batch_res):
                        asr_text = str((r_item or {}).get("text", ""))
                        asr_checked += 1
                        bad, target_w, detail, score = _compare_cue_asr(txt, asr_text)
                        if bad:
                            asr_seq += 1
                            iid = f"asr_{asr_seq:04d}"
                            clip_path = os.path.join(clips_dir, f"{iid}.wav")
                            hs0 = max(0, int((t0 - 0.15) * sr_hi))
                            hs1 = min(n_hi, int((t1 + 0.15) * sr_hi))
                            sf.write(clip_path, wav_hi[hs0:hs1], sr_hi)
                            issues.append({
                                "id": iid,
                                "category": "pronunciation",
                                "start_sec": round(t0, 3),
                                "end_sec": round(t1, 3),
                                "subtitle": txt,
                                "target_word": target_w,
                                "algo_score": score,
                                "metrics": {
                                    "cue_index": cue.get("idx"),
                                    "sensevoice_text": _strip_sv_tags(asr_text),
                                    "mismatch_detail": detail,
                                },
                                "verdict": "pending",
                                "reason": detail,
                                "heard_pinyin": None,
                                "clip_relpath": f"clips/{iid}.wav",
                            })
                            asr_flagged += 1
                    _emit_progress(
                        0.45 * min(total_cues, b0 + len(chunk)) / max(1, total_cues),
                        f"SenseVoice 全片扫描 ({min(total_cues, b0 + len(chunk))}/{total_cues})",
                        min(total_cues, b0 + len(chunk)),
                        total_cues,
                    )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            notes["sensevoice"] = f"全片批量扫描 {asr_checked} 句检出 {asr_flagged} 处发音/吞字疑点"
        except Exception as e:
            notes["sensevoice"] = f"调用失败（已跳过）：{type(e).__name__}: {e}"

    # 2. Qwen3-ForcedAligner-0.6B（字级时间戳 + 去首尾静音真实语速）
    fa_dir = _resolve_model_dir(cfg, m_cfg.get("forced_aligner", {}).get("local_dir", "qwen3-forced-aligner-0.6b"))
    if not m_cfg.get("forced_aligner", {}).get("enabled", True):
        notes["forced_aligner"] = "已在配置中禁用"
    elif not _exists_dir(fa_dir):
        notes["forced_aligner"] = f"未检测到本地权重 {fa_dir}，暂沿用 SRT 粗时间戳"
    else:
        try:
            import torch  # type: ignore

            full_fa = fa_dir
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            fa = _load_qwen3_forced_aligner(full_fa, device)
            aligned_cnt = 0
            total_issues = len(issues)
            for idx_i, it in enumerate(issues, 1):
                clip_rel = it.get("clip_relpath")
                txt = _clean_subtitle(it.get("subtitle", ""))
                han_cnt = len(re.findall(r"[\u4e00-\u9fff]", txt))
                if not clip_rel or han_cnt == 0:
                    continue
                clip_path = os.path.join(job_dir, clip_rel)
                if not os.path.isfile(clip_path):
                    continue
                res = fa.align(audio=clip_path, text=txt, language="Chinese")
                items = res[0] if res else []
                if not items:
                    continue
                t_start = float(items[0].start_time)
                t_end = float(items[-1].end_time)
                span = max(0.0, t_end - t_start)
                m = it.setdefault("metrics", {})
                m["speech_start_sec"] = round(t_start, 3)
                m["speech_end_sec"] = round(t_end, 3)
                m["speech_span_sec"] = round(span, 3)
                m["aligned_char_count"] = len(items)
                if span >= 0.25 and han_cnt > 0:
                    m["true_cps"] = round(han_cnt / span, 2)
                if it.get("category") in ("polyphone", "pronunciation"):
                    t_span = _find_target_span(items, it.get("target_word") or "")
                    if t_span is not None:
                        m["target_span_sec"] = t_span
                aligned_cnt += 1
                if idx_i == 1 or idx_i % 5 == 0 or idx_i == total_issues:
                    _emit_progress(
                        0.50 + 0.35 * idx_i / max(1, total_issues),
                        f"Qwen3-ForcedAligner 字级对齐 ({idx_i}/{total_issues})",
                        idx_i,
                        total_issues,
                    )
            del fa
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            notes["forced_aligner"] = f"Qwen3-ForcedAligner 已完成 {aligned_cnt}/{len(issues)} 条切片字级对齐与真实语速测算"
        except Exception as e:
            notes["forced_aligner"] = f"调用失败（已跳过）：{type(e).__name__}: {e}"

    # 3. UTMOS-PyTorch（TorchScript，零额外依赖，按 README 建议 batch size=1）
    ut_dir = _resolve_model_dir(cfg, m_cfg.get("utmos", {}).get("local_dir", "utmos-pytorch"))
    if not m_cfg.get("utmos", {}).get("enabled", True):
        notes["utmos"] = "已在配置中禁用"
    elif not _exists_dir(ut_dir):
        notes["utmos"] = f"未检测到本地权重 {ut_dir}，已跳过自然度 MOS 评分"
    else:
        try:
            import soundfile as sf  # type: ignore
            import torch  # type: ignore
            import torchaudio  # type: ignore

            full_ut = ut_dir
            ckpt = os.path.join(full_ut, "utmos_scripted.pt")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"未找到 {ckpt}")
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            utmos_model = torch.jit.load(ckpt, map_location=device).eval()

            scores = []
            with torch.no_grad():
                for it in issues:
                    clip_rel = it.get("clip_relpath")
                    if not clip_rel:
                        continue
                    clip_path = os.path.join(job_dir, clip_rel)
                    if not os.path.isfile(clip_path):
                        continue
                    wav, sr = sf.read(clip_path, dtype="float32")
                    t = torch.from_numpy(wav)
                    if t.ndim > 1:
                        t = t.mean(dim=1)
                    if sr != 16000:
                        t = torchaudio.functional.resample(t, sr, 16000)
                    sc = float(utmos_model(t.unsqueeze(0).to(device)).item())
                    it.setdefault("metrics", {})["utmos"] = round(sc, 3)
                    scores.append(sc)
            del utmos_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if scores:
                utmos_mean = round(sum(scores) / len(scores), 3)
                notes["utmos"] = f"UTMOS 已评 {len(scores)} 条切片，自然度均值 {utmos_mean:.3f}（最低 {min(scores):.3f}）"
                _emit_progress(1.0, f"语音分析完成（UTMOS 均值 {utmos_mean:.3f}）", len(scores), len(scores))
            else:
                notes["utmos"] = f"未找到可评分切片（目录 {clips_dir}）"
        except Exception as e:
            notes["utmos"] = f"调用失败（已跳过）：{type(e).__name__}: {e}"

    out = {"utmos_mean": utmos_mean, "notes": notes, "issues": issues}
    os.makedirs(stages_dir, exist_ok=True)
    with open(os.path.join(stages_dir, "analyze.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"ANALYZE DONE | notes={json.dumps(notes, ensure_ascii=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    run_stage2(args.job_dir, cfg)
