"""通用格式化工具函数（时间戳与 Markdown 单元格转义）。"""


def fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    return f"{m:02d}:{sec - m * 60:06.3f}"


def safe_cell(text: str) -> str:
    """防止单元格内容含竖线或换行破坏 Markdown 表格结构。"""
    return str(text or "").replace("|", "·").replace("\n", " ").strip()
