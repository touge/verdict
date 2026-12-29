"""Stage 3（独立子进程）：中文多音字音素盲测（wav2vec2-xlsr-53-espeak-cv-ft / mandarin_mfa）。

目标：不给模型看字幕文本先验，直接从音频盲提 IPA 音素串并附着在 metrics.blind_ipa 中，
供 Stage 4 或人工比对预期拼音（expected_pinyin）。
"""

import argparse
import json
import os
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


def run_stage3(job_dir: str, cfg: dict):
    stages_dir = os.path.join(job_dir, "stages")
    prev_path = os.path.join(stages_dir, "s2_result.json")
    if not os.path.isfile(prev_path):
        prev_path = os.path.join(stages_dir, "s1_result.json")
    with open(prev_path, "r", encoding="utf-8") as f:
        prev = json.load(f)

    issues = prev.get("issues", [])
    poly_issues = [i for i in issues if i.get("category") == "polyphone"]
    m_cfg = cfg.get("models", {})
    w2v_dir = _resolve_model_dir(cfg, m_cfg.get("wav2vec2_ipa", {}).get("local_dir", "wav2vec2-espeak-ipa"))
    notes = {}

    if not m_cfg.get("wav2vec2_ipa", {}).get("enabled", True):
        notes["wav2vec2_ipa"] = "已在配置中禁用"
    elif not _exists_dir(w2v_dir):
        notes["wav2vec2_ipa"] = f"未检测到本地权重 {w2v_dir}，已跳过盲测 IPA 音素提取（候选 {len(poly_issues)} 处保留待审）"
    else:
        try:
            import torch  # type: ignore
            import soundfile as sf  # type: ignore
            import librosa  # type: ignore
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore

            full_dir = w2v_dir
            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = Wav2Vec2Processor.from_pretrained(full_dir)
            model = Wav2Vec2ForCTC.from_pretrained(full_dir).to(device).eval()

            done = 0
            for it in poly_issues:
                clip_rel = it.get("clip_relpath")
                if not clip_rel:
                    continue
                clip_path = os.path.join(job_dir, clip_rel)
                if not os.path.isfile(clip_path):
                    continue
                wav, sr = sf.read(clip_path, dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                inputs = processor(wav, sampling_rate=16000, return_tensors="pt", padding=True)
                with torch.no_grad():
                    logits = model(inputs.input_values.to(device)).logits
                pred_ids = torch.argmax(logits, dim=-1)
                ipa = processor.batch_decode(pred_ids)[0]
                it.setdefault("metrics", {})["blind_ipa"] = ipa
                done += 1
                print(
                    f"VERDICT_PROGRESS {json.dumps({'fraction': done / max(1, len(poly_issues)), 'message': f'wav2vec2 盲测 IPA ({done}/{len(poly_issues)})', 'current_chunk': done, 'total_chunks': len(poly_issues)}, ensure_ascii=False)}",
                    flush=True,
                )
            notes["wav2vec2_ipa"] = f"已为 {done}/{len(poly_issues)} 条多音字切片提取盲测 IPA"
        except Exception as e:
            notes["wav2vec2_ipa"] = f"调用失败（已跳过）：{type(e).__name__}: {e}"

    out = {"notes": notes, "issues": issues}
    os.makedirs(stages_dir, exist_ok=True)
    with open(os.path.join(stages_dir, "s3_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"S3 DONE | notes={json.dumps(notes, ensure_ascii=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    run_stage3(args.job_dir, cfg)
