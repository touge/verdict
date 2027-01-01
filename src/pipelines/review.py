"""阶段 review（独立子进程）：Qwen2.5-Omni-7B-AWQ（或 MiniCPM-o 4.5）疑难切片盲听终审。

设计要点：
- 只对疑难切片（或全部待审多音字）进行 3-10s 短音频听审，严禁喂整集 30 分钟长音频。
- 多音字先不给字幕文本盲听输出拼音，降低先验脑补误差。
- 跑完即退出子进程，100% 归还 RTX 4090 24G 显存。
"""

import argparse
import json
import os
import re
import shutil
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPT_TEMPLATES = {
    "pop": (
        "你是一位严谨的中文旁白后期音频质检员。请仔细听这段已做静音缝杂音压制的音频，"
        "判断句尾字音是否完整、有没有被误切吞字、是否仍有明显爆破音或杂音。"
        '请严格只输出 JSON：{"verdict":"green|yellow|red","reason":"简短中文结论"}'
    ),
    "pause": (
        "你是一位严谨的中文口播质检员。请听这段音频，判断句中停顿是自然的语义强调/气口，"
        "还是不自然的 AI 乱断句卡顿。"
        '请严格只输出 JSON：{"verdict":"green|yellow|red","reason":"简短中文结论"}'
    ),
    "rate": (
        "你是一位严谨的中文口播质检员。请仔细听这段音频，客观判断语速与吐字清晰度："
        "是否存在明显抢拍、含糊粘连、吞字或异常拖拽。若只是自然排比/强调停顿可判 green；"
        "轻微偏快或偏慢但不影响听感判 yellow；明显过快含糊或卡顿拖沓判 red。"
        '请严格只输出 JSON：{"verdict":"green|yellow|red","reason":"简短中文结论"}'
    ),
    "polyphone_blind": (
        "请仔细听这段中文音频，不要看语境脑补，只按你实际听到的发音，"
        "逐字输出带声调符号（如 ā á ǎ à）的汉语拼音，用空格分隔每个音节；再简要说明是否有吐字含糊或读音异常。"
        '请严格只输出 JSON：{"heard_sentence_pinyin":"带声调拼音，空格分隔","note":"简短说明"}'
    ),
}

# 播音书面语高危多音词参考读音覆盖（补充 pypinyin 词典边界；露面遵循 pypinyin 默认 lòu）
POLYPHONE_EXPECTED_OVERRIDE = {
    "地壳": {"壳": "qiào"},
    "外壳": {"壳": "ké"},
    "旋转": {"转": "zhuǎn"},
    "露出": {"露": "lù"},
    "露出来": {"露": "lù"},
    "露在": {"露": "lù"},
    "暴露": {"露": "lù"},
    "裸露": {"露": "lù"},
    "泄露": {"露": "lù"},
    "模样": {"模": "mú"},
    "模板": {"模": "mú"},
    "调转": {"调": "diào"},
}

# 现代口语与书面语并存的合法变读（如“露出”读 lòu/lù 均属常见规范读法，避免误报必改）
POLYPHONE_ACCEPTED_VARIANTS = {
    "露出": {"露": ("lù", "lòu")},
    "露出来": {"露": ("lù", "lòu")},
    "露在": {"露": ("lù", "lòu")},
}

_TONE_MARKS = set("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ")
_TONE_STRIP = str.maketrans(
    "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ",
    "aaaaeeeeiiiioooouuuuüüüü",
)


def _strip_tone(syl: str) -> str:
    return re.sub(r"[^a-züv]", "", str(syl or "").lower().translate(_TONE_STRIP)).replace("v", "ü")


def _expected_char_pinyin(subtitle: str, target_word: str, target_char: str) -> tuple:
    """返回 (目标字在汉字序列中的下标, 预期带声调拼音)。"""
    han_chars = re.findall(r"[\u4e00-\u9fff]", subtitle or "")
    han_str = "".join(han_chars)
    if not han_chars:
        return -1, ""
    idx = -1
    if target_word and target_word in han_str and target_char and target_char in target_word:
        idx = han_str.find(target_word) + target_word.find(target_char)
    elif target_char and target_char in han_str:
        idx = han_str.find(target_char)
    override = POLYPHONE_EXPECTED_OVERRIDE.get(target_word, {}).get(target_char)
    if override:
        return idx, override
    try:
        from pypinyin import Style, pinyin  # type: ignore

        pys = [p[0] for p in pinyin(han_str, style=Style.TONE, heteronym=False)]
        if 0 <= idx < len(pys):
            return idx, pys[idx]
    except Exception:
        pass
    return idx, ""


def _split_sticky_pinyin(tokens: list, han_len: int) -> list:
    """切分 Omni 偶尔粘连的拼音（如 xiànzài -> xiàn zài），仅在总音节数不足时尝试。"""
    if len(tokens) == han_len:
        return tokens
    out = []
    # 精准做法：以声调韵母边界优先切分（仅对长度>=5且含多个元音组的粘连token尝试）
    vowel_grp = re.compile(r"[aeiouüāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]+", flags=re.I)
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if len(t) >= 5 and len(vowel_grp.findall(t)) >= 2:
            # 用 pypinyin 风格切分：找到每个声调字符/元音组结尾
            parts = []
            cur = 0
            ms = list(vowel_grp.finditer(t))
            for k, m in enumerate(ms):
                end = m.end()
                if k + 1 < len(ms):
                    nxt_start = ms[k + 1].start()
                    cons = t[end:nxt_start]
                    # 尾鼻音 n/ng 归前一个音节，其余辅音归后一个音节
                    if cons.startswith("ng") and len(cons) > 2:
                        cut = end + 2
                    elif cons.startswith("n") and len(cons) > 1 and not cons.startswith("ng"):
                        cut = end + 1
                    elif cons == "r" and len(cons) == 1:
                        cut = end + 1
                    else:
                        cut = end
                else:
                    cut = len(t)
                parts.append(t[cur:cut])
                cur = cut
            if len(parts) > 1 and all(parts):
                out.extend(parts)
                continue
        out.append(t)
    return out


def _grade_polyphone(it: dict, heard_sentence_pinyin: str, note: str):
    """盲听拼音完成后，再与预期读音比对，避免先验脑补。"""
    metrics = it.setdefault("metrics", {})
    metrics["omni_blind_pinyin"] = heard_sentence_pinyin
    target_word = it.get("target_word") or ""
    target_char = metrics.get("char") or ""
    subtitle = it.get("subtitle") or ""
    han_chars = re.findall(r"[\u4e00-\u9fff]", subtitle)
    idx, expected = _expected_char_pinyin(subtitle, target_word, target_char)
    if expected:
        metrics["expected_pinyin"] = expected

    tokens = [t.strip() for t in re.split(r"[\s,.;，。；、/]+", heard_sentence_pinyin or "") if t.strip()]
    if len(tokens) < len(han_chars):
        tokens = _split_sticky_pinyin(tokens, len(han_chars))
    has_tone = any(ch in _TONE_MARKS for ch in (heard_sentence_pinyin or ""))

    if not expected or idx < 0 or len(tokens) != len(han_chars):
        it["verdict"] = "yellow"
        it["heard_pinyin"] = tokens[idx] if (0 <= idx < len(tokens)) else None
        it["reason"] = f"盲听音节数({len(tokens)})与字幕字数({len(han_chars)})未对齐，建议复听 | {note}"
        return

    heard = tokens[idx].lower()
    it["heard_pinyin"] = heard
    exp_l = expected.lower()
    variants = tuple(v.lower() for v in POLYPHONE_ACCEPTED_VARIANTS.get(target_word, {}).get(target_char, (exp_l,)))
    if exp_l not in variants:
        variants = (exp_l,) + variants
    heard_base = _strip_tone(heard)
    valid_bases = {_strip_tone(v) for v in variants}

    if heard_base not in valid_bases:
        it["verdict"] = "red"
        it["reason"] = f"实测疑似错读为 {heard}，预期 {' / '.join(variants)}（{note}）"
    elif not has_tone:
        it["verdict"] = "yellow"
        it["reason"] = f"声韵母吻合（{heard_base}），但盲听未标声调，建议复听确认（预期 {' / '.join(variants)}）"
    elif heard in variants:
        it["verdict"] = "green"
        it["reason"] = f"实测读音 {heard} 与预期一致（{note}）"
    else:
        it["verdict"] = "yellow"
        it["reason"] = f"声韵母一致但声调偏差：实测 {heard} / 预期 {' / '.join(variants)}（{note}）"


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


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def _trim_clip(src_path: str, dst_path: str, t0: float, t1: float, pad_pre: float = 0.08, pad_post: float = 0.08) -> str:
    """按 analyze 阶段 Qwen3-ForcedAligner 时间戳精切临时音频，避免前后邻句串字。"""
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(src_path, dtype="float32")
        n = wav.shape[0]
        s0 = max(0, int((t0 - pad_pre) * sr))
        s1 = min(n, int((t1 + pad_post) * sr))
        if s1 - s0 < int(0.18 * sr):
            return src_path
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        sf.write(dst_path, wav[s0:s1], sr)
        return dst_path
    except Exception:
        return src_path


def run_stage4(job_dir: str, cfg: dict):
    stages_dir = os.path.join(job_dir, "stages")
    prev_path = None
    for cand in ("analyze.json", "clean.json"):
        p = os.path.join(stages_dir, cand)
        if os.path.isfile(p):
            prev_path = p
            break
    with open(prev_path, "r", encoding="utf-8") as f:
        prev = json.load(f)

    issues = prev.get("issues", [])
    omni_cfg = cfg.get("models", {}).get("omni_reviewer", {})
    omni_dir = _resolve_model_dir(cfg, omni_cfg.get("local_dir", "qwen2.5-omni-7b-awq"))
    min_sc = float(omni_cfg.get("min_algo_score_for_omni", 5.0))
    notes = {}

    targets = [
        it for it in issues
        if it.get("category") == "polyphone" or (it.get("algo_score") or 0.0) >= min_sc
    ]

    if not omni_cfg.get("enabled", True):
        notes["omni_reviewer"] = "已在配置中禁用"
    elif not _exists_dir(omni_dir):
        notes["omni_reviewer"] = (
            f"未检测到本地权重 {omni_dir}，已跳过 Omni 听审（待复审目标 {len(targets)} 条已保留为 pending）"
        )
    else:
        # Windows + transformers 5.x 通过 gptqmodel 7.1.0 + triton-windows 3.6 加载 AWQ
        try:
            from transformers import (  # type: ignore
                AutoConfig,
                Qwen2_5OmniForConditionalGeneration,
                Qwen2_5OmniProcessor,
            )
            from qwen_omni_utils import process_mm_info  # type: ignore
            import torch  # type: ignore

            full_dir = omni_dir
            print(
                f"VERDICT_PROGRESS {json.dumps({'fraction': 0.05, 'message': '正在加载 Qwen2.5-Omni-7B-AWQ...'}, ensure_ascii=False)}",
                flush=True,
            )
            processor = Qwen2_5OmniProcessor.from_pretrained(full_dir)
            model_cfg = AutoConfig.from_pretrained(full_dir)
            q_cfg = getattr(model_cfg, "quantization_config", None)
            if isinstance(q_cfg, dict) and q_cfg.get("quant_method") == "awq":
                # 仅 thinker.model.layers 为 4-bit AWQ，其余模块跳过避免 in_features 校验报错
                q_cfg["modules_to_not_convert"] = [
                    ".*visual.*",
                    ".*audio_tower.*",
                    ".*lm_head.*",
                    ".*talker.*",
                    ".*token2wav.*",
                ]
            model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                full_dir,
                config=model_cfg,
                dtype=torch.float16,
                device_map="cuda:0" if torch.cuda.is_available() else "auto",
                use_kernels=False,
            ).eval()

            tmp_dir = os.path.join(job_dir, "tmp_omni")
            batch_size = max(1, int(omni_cfg.get("batch_size", 4)))
            max_new_tok = int(omni_cfg.get("max_new_tokens", 160))
            processor.tokenizer.padding_side = "left"

            def _ask_batch(pairs: list) -> list:
                """批量调用 thinker.generate（贪婪解码 + 左填充），显存不足时自动退回单条。"""
                convs = [
                    [{
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": audio_p},
                            {"type": "text", "text": pr},
                        ],
                    }]
                    for audio_p, pr in pairs
                ]
                texts = [
                    processor.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
                    for c in convs
                ]
                audios, images, videos = process_mm_info(convs, use_audio_in_video=False)
                inputs = processor(
                    text=texts,
                    audio=audios,
                    images=images or None,
                    videos=videos or None,
                    return_tensors="pt",
                    padding=True,
                ).to(model.device)
                with torch.no_grad():
                    out_ids = model.thinker.generate(
                        **inputs,
                        max_new_tokens=max_new_tok,
                    )
                gen = out_ids[:, inputs.input_ids.shape[1]:]
                return processor.batch_decode(gen, skip_special_tokens=True)

            def _ask(audio_p: str, pr: str) -> str:
                return _ask_batch([(audio_p, pr)])[0]

            def _recheck_polyphone_word(it: dict, clip_path: str, metrics: dict) -> bool:
                """对未对齐或疑似 -uan/-uang 拼写幻觉的多音字，用 target_span_sec 紧窗再盲听复核一次。"""
                t_span = metrics.get("target_span_sec")
                if not (isinstance(t_span, list) and len(t_span) == 2 and t_span[1] > t_span[0]):
                    return False
                tw = it.get("target_word") or ""
                tw_audio = _trim_clip(
                    clip_path,
                    os.path.join(tmp_dir, f"{it.get('id', 'poly')}_word.wav"),
                    float(t_span[0]),
                    float(t_span[1]),
                    pad_pre=0.12,
                    pad_post=0.12,
                )
                tw_prompt = (
                    "请只按你实际听到的发音，将这段短音频里的词语逐字写成**带声调符号**（ā á ǎ à ē é ě è ī í ǐ ì ō ó ǒ ò ū ú ǔ ù）的汉语拼音，用空格分隔，不要省略声调。"
                    '示例：{"heard_word_pinyin":"cè liáng","note":"无"}。请严格只输出 JSON：{"heard_word_pinyin":"带声调拼音","note":"无或简短异常"}'
                )
                tw_parsed = _extract_json(_ask(tw_audio, tw_prompt))
                tw_py = tw_parsed.get("heard_word_pinyin", "")
                metrics["omni_target_word_pinyin"] = tw_py
                tw_tokens = [t.strip() for t in re.split(r"[\s,.;，。；、/]+", tw_py) if t.strip()]
                tw_han = re.findall(r"[\u4e00-\u9fff]", tw)
                if len(tw_tokens) < len(tw_han):
                    tw_tokens = _split_sticky_pinyin(tw_tokens, len(tw_han))
                t_char = metrics.get("char") or ""
                heard_c = ""
                if len(tw_tokens) == len(tw_han) and t_char in tw_han:
                    heard_c = tw_tokens[tw_han.index(t_char)].lower()
                elif len(tw_tokens) > len(tw_han) and t_char in tw_han and len(tw_han) >= 2:
                    # 紧窗偶尔带进前后邻字（如 "chū xuán zhuǎn"），用同词另一字的拼音作锚点定位
                    from pypinyin import Style, pinyin as _py  # type: ignore

                    tw_bases = [_strip_tone(p[0]) for p in _py("".join(tw_han), style=Style.NORMAL)]
                    tok_bases = [_strip_tone(tk) for tk in tw_tokens]
                    c_idx = tw_han.index(t_char)
                    anchor_i = 0 if c_idx > 0 else 1
                    anchor_base = tw_bases[anchor_i]
                    cand_pos = [
                        p + (c_idx - anchor_i)
                        for p, tb in enumerate(tok_bases)
                        if tb == anchor_base and 0 <= p + (c_idx - anchor_i) < len(tw_tokens)
                    ]
                    if len(cand_pos) == 1:
                        heard_c = tw_tokens[cand_pos[0]].lower()
                if heard_c:
                    _, exp_py = _expected_char_pinyin(it.get("subtitle") or "", tw, t_char)
                    it["heard_pinyin"] = heard_c
                    has_t = any(ch in _TONE_MARKS for ch in tw_py)
                    variants = tuple(v.lower() for v in POLYPHONE_ACCEPTED_VARIANTS.get(tw, {}).get(t_char, ()))
                    if exp_py and exp_py.lower() not in variants:
                        variants = (exp_py.lower(),) + variants
                    valid_bases = {_strip_tone(v) for v in variants}
                    if not exp_py:
                        it["verdict"] = "yellow"
                        it["reason"] = f"目标词盲听为 {tw_py}，待人工复核"
                    elif _strip_tone(heard_c) not in valid_bases:
                        it["verdict"] = "red"
                        it["reason"] = f"目标词紧窗盲听为 {heard_c}（全词 {tw_py}），预期 {' / '.join(variants)}"
                    elif not has_t:
                        it["verdict"] = "yellow"
                        it["reason"] = f"目标词紧窗声韵母吻合（{tw_py}），盲听未标声调，预期 {' / '.join(variants)}"
                    elif heard_c in variants:
                        it["verdict"] = "green"
                        it["reason"] = f"目标词紧窗实测 {heard_c}（全词 {tw_py}），与预期一致"
                    else:
                        it["verdict"] = "yellow"
                        it["reason"] = f"目标词紧窗声调偏差：{heard_c} / 预期 {' / '.join(variants)}（全词 {tw_py}）"
                    return True
                return False

            # 先预处理所有待审项并按估算音频时长排序，减少批内 padding 浪费
            work_items = []
            for it in targets:
                clip_rel = it.get("clip_relpath")
                if not clip_rel:
                    continue
                clip_path = os.path.join(job_dir, clip_rel)
                if not os.path.isfile(clip_path):
                    continue
                cat = it.get("category", "pause")
                metrics = it.get("metrics") or {}
                infer_audio = clip_path

                # 多音字/发音疑点优先按 ForcedAligner 句界精切，剔除前后 0.8s 缓冲串音
                if cat in ("polyphone", "pronunciation"):
                    sp0 = metrics.get("speech_start_sec")
                    sp1 = metrics.get("speech_end_sec")
                    if sp0 is not None and sp1 is not None and sp1 > sp0:
                        infer_audio = _trim_clip(
                            clip_path,
                            os.path.join(tmp_dir, f"{it.get('id', 'poly')}_sent.wav"),
                            float(sp0),
                            float(sp1),
                            pad_pre=0.06,
                            pad_post=0.06,
                        )

                prompt = PROMPT_TEMPLATES["polyphone_blind"] if cat == "polyphone" else PROMPT_TEMPLATES.get(cat, PROMPT_TEMPLATES["pause"])
                if cat == "rate":
                    tcps = metrics.get("true_cps")
                    if tcps is not None:
                        prompt = f"（算法去静音实测语速约 {tcps} 字/秒）" + prompt
                elif cat == "pronunciation":
                    # 防先验带偏：不向 Omni 透漏 SenseVoice 的错写文本或原字幕，纯盲听转写后再双路交叉比对！
                    prompt = (
                        "请仔细听这段中文音频，只按你实际听到的发音，忠实逐字写出你听到的汉字内容"
                        "（若有读不准或怪异音节请用括号写出实际听到的拼音）。不要脑补润色。"
                        '请严格只输出 JSON：{"heard_text":"你实际听到的内容","note":"无或简短异常"}'
                    )

                try:
                    size_hint = os.path.getsize(infer_audio)
                except OSError:
                    size_hint = 0
                work_items.append((size_hint, it, clip_path, infer_audio, prompt, cat, metrics))

            # 按类别分组并按音频大小排序，避免不同 prompt 混批且减少 padding 浪费
            work_items.sort(key=lambda x: (x[5], x[0]))
            total_t = max(1, len(work_items))
            reviewed = 0

            for b0 in range(0, len(work_items), batch_size):
                batch = work_items[b0 : b0 + batch_size]
                pairs = [(x[3], x[4]) for x in batch]
                try:
                    replies = _ask_batch(pairs)
                except Exception as e:
                    print(f"[review] Omni batch fallback to single ({type(e).__name__}: {e})", flush=True)
                    replies = []
                    for ap_i, pr_i in pairs:
                        replies.append(_ask(ap_i, pr_i))

                for (_, it, clip_path, _, _, cat, metrics), reply in zip(batch, replies):
                    parsed = _extract_json(reply)
                    if cat == "polyphone":
                        heard_full = parsed.get("heard_sentence_pinyin", reply[:160])
                        note = parsed.get("note", "已完成盲听")
                        _grade_polyphone(it, heard_full, note)
                        # 未对齐 或 疑似 -uan/-uang 拼写幻觉（如 zhuan 误拼成 zhuang），用紧窗复核一次
                        exp_base = _strip_tone(metrics.get("expected_pinyin") or "")
                        heard_base = _strip_tone(it.get("heard_pinyin") or "")
                        suspect_nasal_typo = bool(
                            it.get("verdict") == "red"
                            and exp_base.endswith("uan")
                            and heard_base == exp_base + "g"
                        )
                        reason_now = it.get("reason") or ""
                        if "未对齐" in reason_now or "未标声调" in reason_now or suspect_nasal_typo:
                            _recheck_polyphone_word(it, clip_path, metrics)
                    elif cat == "pronunciation":
                        # 双路独立交叉比对：SenseVoice + Omni 纯盲听；两路都异常才标 red！
                        from pypinyin import Style, pinyin as _py  # type: ignore

                        heard_txt = str(parsed.get("heard_text", "") or "").strip()
                        note = str(parsed.get("note", "") or "").strip()
                        metrics["omni_blind_text"] = heard_txt
                        it["heard_pinyin"] = heard_txt[:40] if heard_txt else None
                        tw = str(it.get("target_word") or "")
                        sub_txt = str(it.get("subtitle") or "")
                        sv_txt = str(metrics.get("sensevoice_text") or "")
                        # 用目标词无调拼音序列精确子序列核对（绝不能拼成字符串做 in，否则 "xi" 会误命中 "xing"！）
                        tw_han = "".join(re.findall(r"[\u4e00-\u9fff]", tw))
                        heard_han = "".join(re.findall(r"[\u4e00-\u9fff]", heard_txt))
                        tw_list = [p[0].lower() for p in _py(tw_han, style=Style.NORMAL)] if tw_han else []
                        heard_list = [p[0].lower() for p in _py(heard_han, style=Style.NORMAL)] if heard_han else []
                        omni_has_target = bool(
                            tw_list
                            and len(heard_list) >= len(tw_list)
                            and any(
                                heard_list[k : k + len(tw_list)] == tw_list
                                for k in range(len(heard_list) - len(tw_list) + 1)
                            )
                        )
                        algo_sc = float(it.get("algo_score") or 0.0)
                        if omni_has_target and algo_sc < 7.5:
                            # SenseVoice 单路轻抖动，Omni 纯盲听能正确听到目标词 -> 降噪为 green
                            it["verdict"] = "green"
                            it["reason"] = f"Omni 盲听命中原词「{tw}」，判断为 ASR 单路抖动（{note or '可复听抽查'}）"
                        elif not omni_has_target:
                            # 两路独立模型都未听出目标词 -> 实锤高危 red！
                            it["verdict"] = "red"
                            it["reason"] = f"双路实锤：ASR 听成「{sv_txt}」，Omni 盲听「{heard_txt}」（预期「{sub_txt}」中「{tw}」读音）"
                        else:
                            # algo_sc >= 7.5（如 ASR 出现字母崩溃等重度异常），即便 Omni 脑补了也标 yellow 提醒复听
                            it["verdict"] = "yellow"
                            it["reason"] = f"ASR 重度异常但 Omni 疑似脑补还原「{tw}」，建议复听确认（ASR：「{sv_txt}」）"
                    else:
                        v = parsed.get("verdict")
                        if v in ("green", "yellow", "red"):
                            it["verdict"] = v
                        if parsed.get("reason"):
                            it["reason"] = parsed["reason"]
                    reviewed += 1

                print(
                    f"VERDICT_PROGRESS {json.dumps({'fraction': 0.15 + 0.85 * reviewed / total_t, 'message': f'Qwen2.5-Omni 听审中 ({reviewed}/{total_t})', 'current_chunk': reviewed, 'total_chunks': total_t}, ensure_ascii=False)}",
                    flush=True,
                )
            notes["omni_reviewer"] = f"Qwen2.5-Omni Thinker 已完成 {reviewed}/{len(targets)} 条切片终审（batch={batch_size}）"
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as e:
            notes["omni_reviewer"] = f"调用失败（已跳过）：{type(e).__name__}: {e}"

    out = {"notes": notes, "issues": issues}
    os.makedirs(stages_dir, exist_ok=True)
    with open(os.path.join(stages_dir, "review.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"REVIEW DONE | notes={json.dumps(notes, ensure_ascii=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    run_stage4(args.job_dir, cfg)
