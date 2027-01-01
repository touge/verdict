"""对外 API Pydantic 响应模型（供 Swagger /docs 展示完整 Schema）。"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    ok: bool = Field(..., description="服务是否健康", examples=[True])
    service: str = Field(..., description="服务标识", examples=["verdict-audio"])
    default_stages: List[str] = Field(..., description="默认执行的阶段列表")
    vram_idle: bool = Field(..., description="当前是否空闲（0 显存待命）")
    active_task_id: Optional[str] = Field(None, description="当前执行中的任务 ID")
    queue_size: int = Field(..., description="排队等待中的任务数")


class StandardEnvelope(BaseModel):
    status: str = Field(..., description="success / error", examples=["success"])
    code: int = Field(..., description="业务状态码（0 为成功）", examples=[0])
    message: str = Field(..., description="描述信息", examples=["操作成功"])
    data: Optional[Dict[str, Any]] = Field(None, description="业务载荷")


class ReviewSubmitResponse(BaseModel):
    status: str = Field("success", description="固定为 success（对齐 KamlPro 信封）")
    code: int = Field(0, description="业务码（0 表示成功）")
    message: str = Field("任务已入队", description="说明信息")
    data: Dict[str, Any] = Field(..., description='含 {"task_id": "..."}（对齐 IndexTTS-API）')
    stages: List[str] = Field(..., description="本次任务实际排期的阶段列表")


class UploadResponse(BaseModel):
    status: str = Field("success", description="固定为 success")
    code: int = Field(0, description="业务码（0 表示成功）")
    message: str = Field("上传完成", description="说明信息")
    data: Dict[str, Any] = Field(..., description='含 {"task_id": "...", "files": {...}}')


class KamlStatusData(BaseModel):
    task_id: str = Field(..., description="任务 ID")
    stage: str = Field(..., description="当前阶段：queued / prepare / clean / analyze / review / done / failed")
    progress: int = Field(..., description="0~100 进度百分比")
    current_chunk: Optional[int] = Field(None, description="当前子步骤序号（如扫描句数/听审条数）")
    total_chunks: Optional[int] = Field(None, description="子步骤总数")
    queue_position: Optional[int] = Field(None, description="排队顺位（0=执行中，>=1=排队，null=已结束）")
    queue_size: int = Field(..., description="当前队列总任务数")
    error: Optional[str] = Field(None, description="失败原因（仅 failed 时有值）")
    file_url: Optional[str] = Field(None, description="清洗成品 WAV 相对路径（completed 时有值）")
    download_url: Optional[str] = Field(None, description="同 file_url（兼容 IndexTTS-API）")
    report_url: Optional[str] = Field(None, description="Markdown 报告相对路径（completed 时有值）")
    result_json_url: Optional[str] = Field(None, description="result.json 静态文件下载相对路径（completed 时有值）")
    result_url: Optional[str] = Field(None, description="完整 JSON 结果接口相对路径（completed 时有值）")


class KamlStatusResponse(BaseModel):
    status: str = Field(..., description="pending / processing / completed / failed", examples=["processing"])
    message: str = Field(..., description="当前阶段可读中文文案", examples=["Qwen2.5-Omni 听审中 (18/46)"])
    progress: int = Field(..., description="任务总进度百分比（0~100）", examples=[78])
    data: KamlStatusData


class ReviewStatusResponse(BaseModel):
    task_id: str = Field(..., description="任务唯一 ID")
    status: str = Field(..., description="queued / running_prepare..review / done / failed")
    progress: int = Field(..., description="0~100 进度百分比")
    message: str = Field(..., description="当前阶段说明或失败原因")


class ReviewIssueOut(BaseModel):
    id: str = Field(..., description="条目唯一 ID（前缀区分 pop / pause / rate / poly / asr）")
    category: str = Field(..., description="pop / pause / rate / polyphone / pronunciation")
    start_sec: float = Field(..., description="起始时间（秒）")
    end_sec: float = Field(..., description="结束时间（秒）")
    subtitle: str = Field("", description="对应字幕原文")
    algo_score: Optional[float] = Field(None, description="10 分制算法风险分")
    target_word: Optional[str] = Field(None, description="目标多音字或疑似错读词")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="各阶段测量指标")
    verdict: str = Field("pending", description="red / yellow / green / pending")
    reason: str = Field("待复审", description="简短中文裁决理由")
    heard_pinyin: Optional[str] = Field(None, description="盲听确认读音或实听文本")
    clip_relpath: Optional[str] = Field(None, description="任务目录内切片相对路径")
    clip_url: Optional[str] = Field(None, description="切片下载相对路径（/files/...）")
    preview_url: Optional[str] = Field(None, description="切片在线试听相对路径（/preview/...，支持 Range 播放）")


class AudioSummaryOut(BaseModel):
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
    stages_executed: List[str] = Field(default_factory=list)
    stage_notes: Dict[str, str] = Field(default_factory=dict)


class ReviewResultResponse(BaseModel):
    task_id: str
    status: Optional[str] = None
    message: Optional[str] = None
    progress: Optional[int] = None
    summary: Optional[AudioSummaryOut] = None
    issues: List[ReviewIssueOut] = Field(default_factory=list)
    report_markdown: Optional[str] = None
    clean_wav_url: Optional[str] = None
    report_md_url: Optional[str] = None
    result_json_url: Optional[str] = None
