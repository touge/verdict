# 「评审（verdict）」一期纯音频本地质检后端

面向 **RTX 4090（24GB 显存 + 64GB 内存）** 主机的纯音频本地质检服务，采用**串行子进程“换弹夹”架构**：每个模型阶段独立拉起子进程，批量跑完后立即退出，100% 归还显存，零常驻残留。

## 快速开始（Windows RTX 4090 · Python 3.11 + CUDA）

### 0. 一键自动化安装（推荐）
- **Windows**：直接双击或运行 [install.bat](install.bat)
  ```powershell
  .\install.bat
  # 可选参数：--cpu-only / --cuda cu126 / --mirror https://mirrors.aliyun.com/pypi/simple/ / --proxy http://127.0.0.1:10077 / --skip-pynini / --no-pause
  ```
- **Linux**：运行 [install.sh](install.sh)
  ```bash
  chmod +x install.sh launcher.sh
  ./install.sh
  # 可选参数：--cpu-only / --cuda cu126 / --mirror https://mirrors.aliyun.com/pypi/simple/ / --proxy http://127.0.0.1:10077 / --skip-pynini
  ```
> 以下第 1–3 步为手动安装参考与踩坑记录；脚本已固化全部实测版本与避坑参数（自动保留已有 CUDA `torch`、`qwen-asr --no-deps`、Windows 自动设 `CMAKE_GENERATOR="Visual Studio 17 2022"` 并安装 `triton-windows`）。

### 1. 创建 Python 3.11 环境（首选最稳版本，避开 3.13）
```powershell
conda create -n verdict python=3.11 -y
conda activate verdict
```

### 2. 单独安装带 CUDA 的 PyTorch（千万别直接用默认 pip 拉成 CPU 版）
先敲 `nvidia-smi` 看右上角驱动支持的最高 CUDA 版本（RTX 4090 一般选 `cu124` / `cu126` / `cu128`）：
```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```
验证显卡是否识别成功（必须输出 `True` 和 `RTX 4090`）：
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. 安装 `pynini`（conda-forge）与全部依赖
> 注意区分：`pynini` 是 `WeTextProcessing` 的底层 C++ 依赖，没有官方 Windows PyPI 轮子，必须走 `conda-forge`；`pypinyin` 是纯 Python 包，直接 `pip` 装即可。

```powershell
conda install -c conda-forge pynini -y
pip install -r requirements.txt
pip install "transformers>=4.51.0" "accelerate>=0.34.0" "funasr>=1.1.0" "modelscope>=1.18.0" "soundfile>=0.12.1" "librosa>=0.10.2" "qwen-omni-utils>=0.0.8" "WeTextProcessing>=1.0.3" "pypinyin>=0.51.0"
```
> ⚠️ **命令行避坑**：带 `>=` 的版本约束**必须加双引号**，否则 CMD / PowerShell 会把 `>` 当成输出重定向，导致屏幕无任何输出并生成一个同名垃圾文件（如 `0.51.0`）。

#### Windows + `transformers 5.x` 加载 `Qwen2.5-Omni-7B-AWQ` 的实测方案（替代已废弃的 `autoawq`）
`transformers 5.x` 已移除 `autoawq` 后端，改为依赖 **`gptqmodel`**（在 Windows 上跳过 CUDA JIT 编译后自动走 **`triton-windows`** 的 `AwqGEMMTritonLinear` 核）。不要直接装最新版 `gptqmodel`（会要求 `torch>=2.15` 并覆盖掉你的 CUDA 版 `torch 2.11.0+cu128`），也不要漏锁 `tokenicer` 上限。

已在 `RTX 4090 + Python 3.11 + torch 2.11.0+cu128 + transformers 5.27.1` 上实测通过的精确命令如下（显存峰值约 **12.87 GB**）：
```powershell
# 1. 补装与 torch 2.11.0+cu128 匹配的 torchvision（gptqmodel 启动时会导入）
pip install torchvision --index-url https://download.pytorch.org/whl/cu128 --no-deps

# 2. 编译安装 pypcre（Windows 无预编译轮子，依赖 VS 2022 Build Tools 自带的 cmake）
#    中文 Windows 下 vswhere 输出为 GBK 会触发 UTF-8 解码错误，需显式指定 CMAKE_GENERATOR；
#    若 git clone GitHub 超时/重置，请先按本机实际代理端口设置 HTTP_PROXY / HTTPS_PROXY。
$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
pip install --no-build-isolation "pypcre>=0.3.2"

# 3. 安装兼容 torch 2.11 / transformers 5.x 的 gptqmodel 与 tokenicer，并保持 setuptools<82
pip install --no-build-isolation "gptqmodel==7.1.0"
pip install --no-build-isolation "tokenicer==0.0.13" "setuptools<82"

# 4. 安装与 PyTorch 2.11 匹配的 triton-windows（供 AwqGEMMTritonLinear 使用）
pip install "triton-windows>=3.6,<3.7"
```
> **加载要点**（已同步写入 `src/pipelines/s4_omni_review.py`）：
> - 模型原 `config.json` 中 `modules_to_not_convert: ["visual"]` 在 `transformers 5.x` 下无法正确匹配 `thinker.visual` / `audio_tower` / `talker` / `token2wav`，需在加载前通过 `AutoConfig` 改为正则跳过列表：`[".*visual.*", ".*audio_tower.*", ".*lm_head.*", ".*talker.*", ".*token2wav.*"]`（仅 `thinker.model.layers` 的 196 个线性层为 4-bit AWQ）；
> - 建议传 `use_kernels=False`，避免离线环境下联网拉取 `kernels-community/activation`；
> - 仅调用 `model.thinker.generate(...)` 做理解推理，避免触发 Talker/Code2Wav 发声链路。

### 4. 下载本地模型权重
- **统一模型仓库（ModelScope，国内推荐）**：[https://www.modelscope.cn/models/NickYuan/verdict](https://www.modelscope.cn/models/NickYuan/verdict)
  ```bash
  modelscope download --model NickYuan/verdict --local_dir models
  ```
- 完整模型清单、上游 HuggingFace 来源与避坑说明见下文「[模型清单与下载指南](#模型清单与下载指南)」。
- *注：`models/` 整个目录已被 `.gitignore` 忽略（服务器部署时通常为软链接），仓库不再追踪其中任何文件。*

### 5. 本地命令行快速实测（不启 Web 服务）
先验 MVP 波形清洗与报告生成（Stage 0/1）：
```powershell
python run_cli.py --wav D:\path\to\master_audio.wav --srt D:\path\to\master_subtitle.srt --stages s0,s1
```
拉齐模型后跑全流程：
```powershell
python run_cli.py --wav D:\path\to\master_audio.wav --srt D:\path\to\master_subtitle.srt --stages s0,s1,s2,s3,s4
```

| 编号 | 对应脚本 | 干什么活 | 需要 GPU / 模型吗？ | 产出文件（在 `tasks/<task_id>/` 下） |
| --- | --- | --- | --- | --- |
| `s0` | `src/pipelines/s0_prepare.py` | 校验原音频是否为 16-bit PCM，并派生一份 `16kHz` 单声道推理副轨（不改动原音频时长） | 不需要（纯 CPU） | `stages/infer_16k_mono.wav`、`stages/s0_meta.json`、`stages/s0.log` |
| `s1` | `src/pipelines/s1_clean_dsp.py` | 零漂移压制静音缝爆破音 + 软拐点限幅 + 按字幕粗筛停顿/语速/高危多音字 + 自动切好试听短切片 | 不需要（纯 CPU） | `clean_master.wav`、`clips/*.wav`、`stages/s1_result.json`、`stages/s1.log` |
| `s2` | `src/pipelines/s2_align_events.py` | 字级强制对齐（剔除句尾静音算真实语速）+ 转写与事件检测 + 自然度 MOS 评分 | 需要（`Qwen3-ForcedAligner-0.6B`、`SenseVoiceSmall`、`UTMOS-PyTorch`） | `stages/s2_result.json`、`stages/s2.log` |
| `s3` | `src/pipelines/s3_polyphone_gop.py` | 不给字幕先验，盲提多音字切片的 IPA 音素，供比对是否错读 | 需要（`wav2vec2-espeak-ipa`） | `stages/s3_result.json`、`stages/s3.log` |
| `s4` | `src/pipelines/s4_omni_review.py` | 用 Omni 大模型仅听前序筛出来的疑难切片（含多音字盲听），输出最终 `red/yellow/green` 裁决 | 需要（`Qwen2.5-Omni-7B-AWQ` 或 `MiniCPM-o-4_5`） | `stages/s4_result.json`、`stages/s4.log` |


常用组合示例（直接抄）:

只洗音频 + 出基础报告（零显卡、零模型）：--stages s0,s1
加事件核验/自然度，暂时不做多音字和大模型：--stages s0,s1,s2
绕过 s2/s3，直接拿清洗后的切片喂给 Omni 大模型听审：--stages s0,s1,s4
全流程满血跑完（默认不写 --stages 就是这个）：--stages s0,s1,s2,s3,s4
```注意：s1 是必须的（后面汇报汇总会读取 stages/s1_result.json）；如果某一步的模型权重还没下到 models/ 里，脚本会自动优雅跳过并在报告顶部备注原因，不会直接崩溃。```

### 6. 启动 FastAPI 后端（供多端软件调用）
```powershell
launcher.bat
```
*(或直接手动启动：`python -m uvicorn src.main:app --host 0.0.0.0 --port 8765`)*
- 鉴权：除 `GET /health` 外所有接口均需 Bearer Token（`config.yaml` 中 `api.token`，或环境变量 `VERDICT_API_TOKEN` 覆盖；留空则关闭鉴权仅限本机调试）
  - 业务/调度接口：请求头 `Authorization: Bearer <token>`
  - 试听/下载接口（`/preview/...`、`/files/...`）：支持请求头 `Authorization: Bearer <token>` 或查询参数 `?token=<token>`
- 提交任务：`POST /v1/reviews/audio`（表单上传 `wav` 与 `srt`，或传入服务端本地绝对路径）
- 查询实时进度（KamlPro 轮询）：`GET /status/{task_id}`（兼容 `GET /v1/reviews/{task_id}`）
- 取消任务：`POST /cancel/{task_id}`
- 显存状态：`POST /free`
- 获取结果：`GET /v1/reviews/{task_id}/result`
- 在线试听切片：`GET /preview/{task_id}/{clip_id}`（支持 `Range` 拖拽）
- 成品与切片下载：`GET /files/{task_id}/...`

## 目录说明
- `src/`：后端源码（对齐 `KamlPro` 目录规范）
  - `src/main.py`：FastAPI 入口、定时清理 lifespan、挂载路由
  - `src/api/`：对外 HTTP API（`system.py`、`media.py`、`schemas.py`、`v1/reviews.py`）
  - `src/core/`：配置单例（`runtime.py`）、Bearer Token 鉴权（`security.py`）、纯内存 FIFO 单卡调度器（`queue_worker.py`）、核心数据结构（`schemas.py`）
  - `src/logic/`：Markdown 报告渲染（`reporter.py`）
  - `src/utils/`：通用格式化工具（`formatting.py`）
  - `src/pipelines/`：`s0` 预处理 → `s1` 零漂移波形清洗与粗筛 → `s2` 全片 ASR 扫描/字级对齐/自然度分 → `s3` 多音字盲测 → `s4` Omni 疑难终审
- `models/`：本地权重目录（完整忽略，支持软链接；下载清单见下文）
- `eval/gold_audio_cases/`：黄金测试集说明与标注模板
- `config.yaml`：路径、阈值与模型档位配置
- `tasks/`：运行时自动创建的任务产物目录（可定时清理）
- `PLAN.md`：一期纯音频完整落地方案

## 模型清单与下载指南

> 照着下表建目录、复制命令即可把一期所需的本地权重全部拉齐到 **RTX 4090（24G 显存 + 64G 内存）** 主机上。
>
> **统一模型仓库（ModelScope，国内推荐一键拉取）**：[https://www.modelscope.cn/models/NickYuan/verdict](https://www.modelscope.cn/models/NickYuan/verdict)

### 1. `models/` 推荐目录结构

```text
verdict/models/
├── qwen3-forced-aligner-0.6b/         # [必下] 字级时间戳对齐（算真实去尾静音语速）
├── sensevoice-small/                  # [必下] 超快转写 + 情绪/事件检测（喘气/噪音）
├── qwen2.5-omni-7b-awq/               # [必下] 4-bit 主力听审模型（~12.9GB VRAM 峰值）
├── utmos-pytorch/                     # [推荐] 合成自然度 MOS 评分（商用替代 NISQA）
├── wav2vec2-espeak-ipa/               # [推荐] 多语 IPA 音素识别（盲测读音偏差）
├── nisqa/                             # [可选] 噪声/染色/断续/响度评分（注意非商用许可）
│   └── nisqa_tts.tar
├── mandarin-mfa/                      # [可选] 中文 MFA 声学/词典/G2P 模型
├── minicpm-o-4_5/                     # [可选] 备选听审模型（与 Qwen2.5-Omni-7B 对比）
└── qwen3-omni-30b-a3b-captioner/      # [可选对照] 仅作短切片精度基准（4-bit 贴顶 24G）
```

### 2. 完整模型清单与上游地址

| 本地子目录 | 模型仓库 ID | 下载地址 | 作用 | 许可与注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3-forced-aligner-0.6b/` | `Qwen/Qwen3-ForcedAligner-0.6B` | [HuggingFace](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | 字/词级强制对齐，剔除句尾静音算真实语速 | **Apache 2.0**；约 2–4GB VRAM |
| `sensevoice-small/` | `FunAudioLLM/SenseVoiceSmall` | [HuggingFace](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | 超快转写 + 情绪/音频事件标签 | **FunASR 协议（允许商用，须保留署名）**；`<2GB` VRAM |
| `qwen2.5-omni-7b-awq/` | `Qwen/Qwen2.5-Omni-7B-AWQ` | [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-Omni-7B-AWQ) | **主力听审大模型**（仅听疑难切片） | Qwen 开源协议；4-bit 实测峰值约 **12.87GB VRAM** |
| `utmos-pytorch/` | `Blinorot/UTMOS-PyTorch` | [HuggingFace](https://huggingface.co/Blinorot/UTMOS-PyTorch) | 预测 TTS 合成自然度 MOS 分 | 无 fairseq 依赖，推荐作轻量化音质分 |
| `wav2vec2-espeak-ipa/` | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | [HuggingFace](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | 多语种 **IPA 音素识别**（不输出汉字，适合盲测实际读音） | 避开输出汉字的 `chinese-zh-cn` CTC |
| `nisqa/` | `gabrielmittag/NISQA`（取 `weights/nisqa_tts.tar`） | [GitHub](https://github.com/gabrielmittag/NISQA) | 细粒度测噪声/音色染色/断续/响度 | **权重为 CC BY-NC-SA 4.0（非商用）** |
| `mandarin-mfa/` | `MontrealCorpusTools/mandarin_mfa` | [HuggingFace](https://huggingface.co/MontrealCorpusTools/mandarin_mfa) | 中文 MFA 声学、词典与 G2P | 预留扩展 |
| `minicpm-o-4_5/` | `openbmb/MiniCPM-o-4_5` | [HuggingFace](https://huggingface.co/openbmb/MiniCPM-o-4_5) · [ModelScope](https://modelscope.ai/models/OpenBMB/MiniCPM-o-4_5) | 9B 全模态备选听审 | 建议与 `Qwen2.5-Omni-7B-AWQ` 在黄金集上 A/B 对比 |
| `qwen3-omni-30b-a3b-captioner/` | `Qwen/Qwen3-Omni-30B-A3B-Captioner` | [HuggingFace](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner) | 对 ≤30s 音频做细粒度声学描述（基准对照） | **Apache 2.0**；4-bit 仍约 **19–25GB VRAM** |

### 3. 一键下载命令（在 `verdict/` 根目录执行）

先装下载工具：

```bash
pip install -U "huggingface_hub[cli]" modelscope
```

**方式一：从项目统一 ModelScope 仓库一次拉齐（国内推荐）**

```bash
modelscope download --model NickYuan/verdict --local_dir models
```

**方式二：按上游仓库分别下载（国内慢可加 `HF_ENDPOINT=https://hf-mirror.com`）**

```bash
# 必下三件套
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B --local-dir models/qwen3-forced-aligner-0.6b
huggingface-cli download FunAudioLLM/SenseVoiceSmall --local-dir models/sensevoice-small
huggingface-cli download Qwen/Qwen2.5-Omni-7B-AWQ --local-dir models/qwen2.5-omni-7b-awq

# 推荐组件（音质自然度 & 音素盲测）
huggingface-cli download Blinorot/UTMOS-PyTorch --local-dir models/utmos-pytorch
huggingface-cli download facebook/wav2vec2-xlsr-53-espeak-cv-ft --local-dir models/wav2vec2-espeak-ipa

# 可选对比模型
huggingface-cli download MontrealCorpusTools/mandarin_mfa --local-dir models/mandarin-mfa
huggingface-cli download openbmb/MiniCPM-o-4_5 --local-dir models/minicpm-o-4_5
```

*(若某仓库在 ModelScope 有同名镜像，也可用 `modelscope download --model <repo_id> --local_dir models/<subdir>` 拉取。)*

### 4. 模型下载避坑提醒

1. **磁盘空间预留**：一期 5 个已启用模型实测共约 **17.6 GB**，建议预留 **25–30GB**；如再拉 `MiniCPM-o-4_5` 或 `Qwen3-Omni-30B-A3B-Captioner` 做对照，建议预留 **120GB+**。
2. **多音字别下错 `wav2vec2` 权重**：
   - `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` 输出的是汉字而不是音素，不能直接拿来判多音字；
   - `TencentGameMate/chinese-wav2vec2-large` 是无 CTC 头的纯预训练底座，不能开箱直接识别。
