"""统一 JSON -> Markdown 报告渲染器（无 | 吞列问题，算法风险分与听审结论严格分列）。"""

from typing import List
from src.core.schemas import ReviewIssue, ReviewResult
from src.utils.formatting import fmt_ts, safe_cell

VERDICT_ICON = {
    "red": "🔴",
    "yellow": "🟡",
    "green": "🟢",
    "pending": "⚪",
}


def _bold_target(subtitle: str, target: str) -> str:
    s = safe_cell(subtitle)
    if target and target in s:
        return s.replace(target, f"**{target}**", 1)
    return s


def _verdict_label(issue: ReviewIssue) -> str:
    icon = VERDICT_ICON.get(issue.verdict, "⚪")
    return f"{icon} {safe_cell(issue.reason)}"


def render_markdown(result: ReviewResult) -> str:
    s = result.summary
    issues = result.issues

    pops = sorted([i for i in issues if i.category == "pop"], key=lambda x: x.start_sec)
    pauses = sorted([i for i in issues if i.category == "pause"], key=lambda x: x.start_sec)
    rates = sorted([i for i in issues if i.category == "rate"], key=lambda x: x.start_sec)
    polys = sorted([i for i in issues if i.category == "polyphone"], key=lambda x: x.start_sec)
    prons = sorted([i for i in issues if i.category == "pronunciation"], key=lambda x: x.start_sec)
    high_risk = sorted(
        [i for i in issues if (i.algo_score or 0.0) >= 7.0],
        key=lambda x: x.start_sec,
    )

    lines: List[str] = [
        f"# 音频评审报告：{result.task_id}",
        "",
        f"- **原始音频**：`{safe_cell(s.input_wav)}`",
        f"- **清洗成品**：`{safe_cell(s.clean_wav)}`",
        f"- **采样校验**：`{s.frames_in}` 帧 -> `{s.frames_out}` 帧（零漂移：`{s.zero_drift}`，总长 `{fmt_ts(s.duration_sec)}`）",
        f"- **爆破音/杂音压制**：共静音压制 **{s.pops_muted}** 处（峰值 `{s.peak_before:.4f}` -> `{s.peak_after:.4f}`）",
        f"- **字幕中位数语速**：`{s.median_cps:.2f} 字/秒`（有效字幕 `{s.valid_cue_count}` 句）",
    ]
    if s.utmos_mean is not None:
        lines.append(f"- **UTMOS 整体自然度均值**：`{s.utmos_mean:.3f}`")
    if s.stages_executed:
        lines.append(f"- **已执行阶段**：`{' -> '.join(s.stages_executed)}`")
    for k, v in s.stage_notes.items():
        lines.append(f"  - `{k}`：{safe_cell(v)}")

    lines += [
        "- **图标标准**：`算法风险分` 仅用于排序优先复听；`终审结论` 使用 `🔴` 必改/实锤问题、`🟡` 轻微瑕疵可改可不改、`🟢` 正常/已修复无误、`⚪` 待复审。",
        "",
        "## 重点优先级速览（算法风险分 `>= 7.0`）",
        "",
    ]
    if high_risk:
        lines += [
            "| 时间点 | 算法风险分 | 类别 | 终审结论 | 说明与原文 |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for it in high_risk:
            cat_name = {
                "pop": "爆破音（已压制）",
                "pause": "句中停顿",
                "rate": "语速异常",
                "polyphone": "多音字",
                "pronunciation": "发音/生僻字核对",
            }.get(it.category, it.category)
            detail = _format_detail(it)
            lines.append(
                f"| `{fmt_ts(it.start_sec)}` | `{it.algo_score:.1f} / 10` | {cat_name} | {_verdict_label(it)} | {detail} |"
            )
    else:
        lines.append("- 本集无算法风险分 `>= 7.0` 的高危条目。")

    lines += [
        "",
        "## 一、已压制的重点爆破音清单（按时间顺序）",
        "",
        "| 时间点 | 算法风险分 | 时长 | 原始峰值 | 对应字幕 | 听审判断 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for it in pops:
        dms = it.metrics.get("dur_ms", "-")
        pk = it.metrics.get("orig_peak", 0.0)
        sc = f"`{it.algo_score:.1f} / 10`" if it.algo_score is not None else "-"
        lines.append(
            f"| `{fmt_ts(it.start_sec)}` | {sc} | {dms}ms | {pk:.4f} | {safe_cell(it.subtitle)} | {_verdict_label(it)} |"
        )

    lines += [
        "",
        "## 二、无标点句中意外停顿（按时间顺序）",
        "",
        "| 时间段 | 算法风险分 | 停顿时长 | 句中位置 | 字幕原文 | 听审判断 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for it in pauses:
        dms = it.metrics.get("pause_ms", "-")
        rp = it.metrics.get("rel_pos", 0.0)
        sc = f"`{it.algo_score:.1f} / 10`" if it.algo_score is not None else "-"
        lines.append(
            f"| `{fmt_ts(it.start_sec)}-{fmt_ts(it.end_sec)}` | {sc} | {dms}ms | {rp:.0%} | {safe_cell(it.subtitle)} | {_verdict_label(it)} |"
        )

    lines += [
        "",
        "## 三、语速异常点（按时间顺序）",
        "",
        "| 时间点 | 算法风险分 | 类型 | 语速 | 字幕原文 | 听审判断 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for it in rates:
        kind = safe_cell(it.metrics.get("rate_kind", ""))
        cps = it.metrics.get("cps", 0.0)
        sc = f"`{it.algo_score:.1f} / 10`" if it.algo_score is not None else "-"
        lines.append(
            f"| `{fmt_ts(it.start_sec)}` | {sc} | {kind} | {cps:.2f} 字/秒 | {safe_cell(it.subtitle)} | {_verdict_label(it)} |"
        )

    lines += [
        "",
        "## 四、高危多音字清单（按时间顺序）",
        "",
        "| 时间点 | 目标词 | 字幕原文 | 听审确认读音 / 结论 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for it in polys:
        tw = safe_cell(it.target_word or "")
        sub_md = _bold_target(it.subtitle, it.target_word or "")
        icon = VERDICT_ICON.get(it.verdict, "⚪")
        if it.heard_pinyin:
            verdict_str = f"{icon} `{safe_cell(it.heard_pinyin)}`（{safe_cell(it.reason)}）"
        else:
            verdict_str = f"{icon} {safe_cell(it.reason)}"
        lines.append(f"| `{fmt_ts(it.start_sec)}` | {tw} | {sub_md} | {verdict_str} |")

    if prons:
        lines += [
            "",
            "## 五、全片 ASR 核对疑似错读 / 生僻字 / 吞字清单（按时间顺序）",
            "",
            "| 时间点 | 算法风险分 | 疑点词 | ASR 听写 | 字幕原文 | 终审判断 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for it in prons:
            sc = f"`{it.algo_score:.1f} / 10`" if it.algo_score is not None else "-"
            tw = safe_cell(it.target_word or "")
            sv_txt = safe_cell(it.metrics.get("sensevoice_text", ""))
            sub_md = _bold_target(it.subtitle, it.target_word or "")
            icon = VERDICT_ICON.get(it.verdict, "⚪")
            if it.heard_pinyin:
                verdict_str = f"{icon} 实听 `{safe_cell(it.heard_pinyin)}` · {safe_cell(it.reason)}"
            else:
                verdict_str = f"{icon} {safe_cell(it.reason)}"
            lines.append(
                f"| `{fmt_ts(it.start_sec)}` | {sc} | {tw} | {sv_txt} | {sub_md} | {verdict_str} |"
            )

    return "\n".join(lines) + "\n"


def _format_detail(it: ReviewIssue) -> str:
    if it.category == "pop":
        dms = it.metrics.get("dur_ms", "-")
        pk = it.metrics.get("orig_peak", 0.0)
        return f"{dms}ms / 峰值 {pk:.4f} · {safe_cell(it.subtitle)}"
    if it.category == "rate":
        cps = it.metrics.get("cps", 0.0)
        return f"{cps:.2f} 字/秒 · {safe_cell(it.subtitle)}"
    if it.category == "pause":
        dms = it.metrics.get("pause_ms", "-")
        return f"{dms}ms · {safe_cell(it.subtitle)}"
    if it.category == "pronunciation":
        sv_txt = safe_cell(it.metrics.get("sensevoice_text", ""))
        return f"ASR「{sv_txt}」 · {safe_cell(it.subtitle)}"
    return safe_cell(it.subtitle)
