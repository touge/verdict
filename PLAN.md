# 「评审（verdict）」项目一期落地方案（纯音频版 · RTX 4090 24G）

## 1. 一期目标与核心原则

将现有的音频清洗脚本与云端模型听审能力，收口为一台跑在 **RTX 4090（24GB 显存 + 64GB 内存）** 上的纯音频本地质检后端。跨平台客户端（Mac / Windows / Web）只负责提交 `.wav` + `.srt` 与查看结果，本期**只做音频评审**，不掺杂任何视频评审逻辑。

### 三条铁律
1. **串行“换弹夹”架构（零常驻显存）**：所有阶段采用 **子进程拉起 → 批量推理 → 进程退出彻底归还 24GB 显存**。相比同一 Python 进程内手动 `del model; torch.cuda.empty_cache()`，子进程退出能 100% 避免 PyTorch/CUDA 显存碎片残留。
2. **先确定性规则，后专用小模型，最后大模型终审**：大模型只审前序筛选出来的疑难切片，绝不盲灌 30 分钟整条音频。
3. **风险分与终审结论严格分列**：所有输出统一为三色状态，避免两套灯色打架：
   - `red`（`🔴` 必改/实锤问题）
   - `yellow`（`🟡` 轻微瑕疵/可改可不改）
   - `green`（`🟢` 正常/已修复无误无需改）

---

## 2. 音频评审流水线架构

```mermaid
flowchart TD
    Client["跨平台客户端 (Mac / Win / Web)"] -->|提交 .wav + .srt| API["FastAPI 网关 (verdict-server)"]
    API --> Q["SQLite 单卡串行任务队列"]

    Q --> S1["Stage 1 (CPU): 波形确定性清洗 + NISQA-TTS 评分"]
    S1 --> S2["Stage 2 (子进程): Qwen3-ForcedAligner-0.6B 字级对齐 + SenseVoiceSmall"]
    S2 --> S3["Stage 3 (子进程): 中文 wav2vec2 GOP 多音字硬核检测"]
    S3 --> S4["Stage 4 (子进程): Qwen2.5-Omni-7B 4-bit 疑难切片终审"]
    S4 --> Out["汇总器: 清洗后无损 WAV + 统一 JSON + Markdown 报告"]
```

> **双轨处理原则**：入队后先保留原采样率 `16-bit PCM` **无损主轨**供 Stage 1 修复（严格零漂移 `IN == OUT`）；另派生 `16kHz mono` **推理副轨**供 Stage 2–4 模型读取，绝不改动主轨时长。

---

## 3. 组件与模型选型（RTX 4090 24G 独享）

> 商用分发前请逐个复核模型仓库最新 LICENSE 文件。

| 阶段 | 组件 / 模型 | 运行位置 / 显存估算 | 具体职责 | 许可参考 |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1 | 现有 `audio_post_cleaner.py` (v3) | 纯 CPU | 零漂移压制静音缝爆破音、软拐点限幅（`IN == OUT`） | 自有脚本 |
| Stage 1 | `UTMOS-PyTorch`（推荐商用替代）/ `NISQA-TTS`（可选） | CPU / <1GB | 测自然度 MOS；`NISQA` 权重细测噪声/染色/断续/响度 | ⚠️ `NISQA` 权重为 **CC BY-NC-SA 4.0（非商用）** |
| Stage 2 | `Qwen3-ForcedAligner-0.6B` | ~2–4GB VRAM | 字级起止时间戳，**剔除句尾静音算真实语速** | Apache 2.0 |
| Stage 2 | `SenseVoiceSmall` | <2GB VRAM（CPU 可跑） | 快速转写核对吞字/漏字，标注喘气/噪音事件 | FunASR 许可（允许商用留署名） |
| Stage 3 | `wav2vec2-xlsr-53-espeak-cv-ft`（IPA）/ `mandarin_mfa` + `WeTextProcessing` | ~1–2GB VRAM | **盲测音素/强制对齐**，硬核抓多音字错读，补齐正则盲区 | 开源 |
| Stage 4 | **`Qwen2.5-Omni-7B`（4-bit AWQ/GPTQ 或 FP8）** / 备选 **`MiniCPM-o 4.5`** | 4-bit ~11GB / FP8 ~17GB | 仅听疑难切片（停顿/语速/字尾边缘/低置信度多音字），仅用理解端输出文字裁决 | Qwen / OpenBMB 协议 |
| 对照项 | `Qwen3-Omni-30B-A3B-Captioner`（4-bit） | ~19–25GB（贴顶） | 仅作短切片精度基准对比，**不作为一期主力**防 OOM | Apache 2.0 |

---

## 4. 项目目录结构（4090 主机）

```text
verdict/
├── app/
│   ├── main.py              # FastAPI 接口（提交、查进度、下载成品与试听切片）
│   ├── queue_worker.py      # SQLite 单卡串行调度器（保证同时只跑 1 个 GPU 子进程）
│   ├── schemas.py           # 统一 JSON 数据结构
│   └── reporter.py          # 生成 Markdown 报告（已修复 | 吞列问题）
├── pipelines/
│   ├── s0_prepare.py        # FFmpeg 校验 + 派生 16kHz mono 推理副轨
│   ├── s1_clean_dsp.py      # 迁入现有 audio_post_cleaner.py（v3 零漂移）
│   ├── s2_align_events.py   # Qwen3-ForcedAligner + SenseVoiceSmall + NISQA
│   ├── s3_polyphone_gop.py  # 中文 wav2vec2 GOP + 扩展多音字词典
│   └── s4_omni_review.py    # Qwen2.5-Omni-7B 4-bit 疑难切片盲听/终审
├── eval/
│   └── gold_audio_cases/    # 黄金测试集（真错读多音字/真爆破/真吞字/假抢拍排比）
├── models/                  # 本地权重目录（见 verdict_models_download.md 下载清单）
│   └── README.md            # 直接放 models/README.md，含仓库地址与一键下载命令
├── tasks/                   # 每个任务的输入、产物与可自动清理的 tmp/ 切片
├── config.yaml              # 阈值、模型路径、量化档位、超时配置
└── README.md
```

---

## 5. 接口与 JSON 输出契约

### 接口
- `POST /v1/reviews/audio`：提交 `.wav` + `.srt`（可选配置参数）→ 返回 `data.task_id`
- `GET /status/{task_id}` / `GET /v1/reviews/{task_id}`：查询状态（`pending / processing / completed / failed`）与实时进度（`0~100`）
- `GET /v1/reviews/{task_id}/result`：拉取统一 JSON 报告、`_clean.wav`、Markdown 报告与嫌疑切片试听链接

### 单条问题 JSON 示例
```json
{
  "id": "a_0042",
  "category": "polyphone",
  "start_sec": 164.62,
  "end_sec": 167.20,
  "subtitle": "古老的花岗岩直接露在地表",
  "algo_score": 6.8,
  "metrics": { "expected_pinyin": "lù", "gop_score": -2.41 },
  "verdict": "yellow",
  "reason": "实测偏口语读法 lòu，播音书面语多推荐 lù，建议视风格决定是否重配",
  "clip_url": "/files/job_123/clips/a_0042.wav"
}
```

---

## 6. 一期实施节奏（3 步走完闭环）

1. **Step 1：环境摸底 + 黄金测试集（1–2 天）**
   - 确认 4090 环境（CUDA、PyTorch、FFmpeg、磁盘）。
   - 从历史剧集里挑 20–30 句建黄金集，**故意混入**真错读多音字（如 `地壳 dì ké`、`重新 zhòng xīn`）、真爆破音、真吞字尾、假抢拍排比短句，用来客观标定后面每层的准确率与阈值。

2. **Step 2：MVP 闭环（1 周）**
   - 迁入 `audio_post_cleaner.py`，修好 Markdown `|` 吞列问题，接好 FastAPI + SQLite 单卡串行队列。
   - 接入 `Qwen3-ForcedAligner-0.6B`（剔除句尾静音重算真实语速）+ `SenseVoiceSmall` + `NISQA-TTS`。
   - 跑通 1 集 30 分钟真实音频，验证结束后 `nvidia-smi` 显存完全归零释放。

3. **Step 3：多音字 GOP + Omni 终审上线（1 周）**
   - 接入中文 `wav2vec2` GOP 并扩展高危多音字词典（补齐 `调转/调整/露/模样/藏/传/量` 等常见盲区）。
   - 实测对比 `Qwen2.5-Omni-7B`（4-bit）与 `MiniCPM-o 4.5` 在黄金集上的中文听审表现，**先不给字幕盲听一版再核对文本**，选误报最少、耗时更短的定为主力。

---

## 7. 一期避坑备忘
- **子进程隔离释放显存**：绝不在 FastAPI 主进程内反复加载/卸载大模型。
- **防止字幕先验“脑补”**：多音字终审先盲听输出实际读音，再跟预期拼音比对。
- **严控输入长度**：Omni 端每次只喂 3–10 秒目标切片 ± 上下文，把 `max-model-len` 锁在 `2048–4096`，既稳又快。

> *后续预留（不在一期范围）*：等一期音频评审在生产里稳定跑顺后，再单独开二期讨论视频评审。
