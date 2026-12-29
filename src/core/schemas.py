"""统一数据结构（纯标准库 dataclasses，确保 CLI 模式无需额外安装 pydantic 即可运行）。"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ReviewIssue:
    id: str
    category: str
    start_sec: float
    end_sec: float
    subtitle: str = ""
    algo_score: Optional[float] = None
    target_word: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    verdict: str = "pending"
    reason: str = "待复审"
    heard_pinyin: Optional[str] = None
    clip_relpath: Optional[str] = None


@dataclass
class AudioSummary:
    input_wav: str
    clean_wav: str
    sample_rate: int
    channels: int
    sample_width: int
    frames_in: int
    frames_out: int
    zero_drift: bool
    duration_sec: float
    pops_muted: int
    peak_before: float
    peak_after: float
    median_cps: float
    valid_cue_count: int
    utmos_mean: Optional[float] = None
    stages_executed: List[str] = field(default_factory=list)
    stage_notes: Dict[str, str] = field(default_factory=dict)


@dataclass
class ReviewResult:
    task_id: str
    summary: AudioSummary
    issues: List[ReviewIssue] = field(default_factory=list)
    report_markdown: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
