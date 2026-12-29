# 「评审（verdict）」一期纯音频模型清单与下载指南

> 本文件直接放到 `verdict/models/README.md`，照着建目录、复制命令即可把一期所需的本地权重全部拉齐到 **RTX 4090（24G 显存 + 64G 内存）** 主机上。
>
> **统一模型仓库（ModelScope，国内推荐一键拉取）**：[https://www.modelscope.cn/models/NickYuan/verdict](https://www.modelscope.cn/models/NickYuan/verdict)

---

## 1. `models/` 推荐目录结构

```text
verdict/models/
├── README.md                          # 就是本文件
├── qwen3-forced-aligner-0.6b/         # [必下] 字级时间戳对齐（算真实去尾静音语速）
├── sensevoice-small/                  # [必下] 超快转写 + 情绪/事件检测（喘气/噪音）
├── qwen2.5-omni-7b-awq/               # [必下] 4-bit 主力听审模型（~11GB VRAM）
├── utmos-pytorch/                     # [推荐] 合成自然度 MOS 评分（商用替代 NISQA）
├── nisqa/                             # [可选] 噪声/染色/断续/响度评分（注意非商用许可）
│   └── nisqa_tts.tar
├── wav2vec2-espeak-ipa/               # [可选] 多语 IPA 音素识别（做读音偏差/GOP 初筛）
├── mandarin-mfa/                      # [可选] 中文 MFA 声学/词典/G2P 模型（做音素对齐）
├── minicpm-o-4_5/                     # [可选] 备选听审模型（与 Qwen2.5-Omni-7B 对比）
└── qwen3-omni-30b-a3b-captioner/      # [可选对照] 仅作短切片精度基准（4-bit 贴顶 24G）
```

---

## 2. 完整模型清单与官方下载地址

### A. 一期必下（先跑通 MVP + 终审闭环）

| 本地子目录 | 模型仓库 ID | 下载地址 | 作用 | 许可与注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3-forced-aligner-0.6b/` | `Qwen/Qwen3-ForcedAligner-0.6B` | [HuggingFace](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | 字/词级强制对齐，剔除句尾静音算真实语速 | **Apache 2.0**；约 2–4GB VRAM |
| `sensevoice-small/` | `FunAudioLLM/SenseVoiceSmall` | [HuggingFace](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | 超快转写 + 情绪/音频事件标签 | **FunASR 协议（允许商用，须保留署名）**；`<2GB` VRAM，CPU 可跑 |
| `qwen2.5-omni-7b-awq/` | `Qwen/Qwen2.5-Omni-7B-AWQ` | [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-Omni-7B-AWQ) | **主力听审大模型**（仅听疑难切片） | Qwen 开源协议；4-bit 约 **11GB VRAM** |

### B. 音质评估 & 多音字检测组件（按需下载）

| 本地子目录 | 模型仓库 ID | 下载地址 | 作用 | 许可与注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| `utmos-pytorch/` | `Blinorot/UTMOS-PyTorch` | [HuggingFace](https://huggingface.co/Blinorot/UTMOS-PyTorch) | 预测 TTS 合成自然度 MOS 分 | 无 fairseq 依赖，推荐作轻量化音质分 |
| `nisqa/` | `gabrielmittag/NISQA`（取 `weights/nisqa_tts.tar`） | [GitHub](https://github.com/gabrielmittag/NISQA) | 细粒度测噪声/音色染色/断续/响度 | **⚠️ 权重为 CC BY-NC-SA 4.0（非商用！）**，内部自用可下，对外商用需替换 |
| `wav2vec2-espeak-ipa/` | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | [HuggingFace](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | 多语种 **IPA 音素识别**（不输出汉字，适合盲测实际读音） | **⚠️ 避坑**：别下 `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` 当拼音头，它输出的是汉字且 CER 约 19% |
| `mandarin-mfa/` | `MontrealCorpusTools/mandarin_mfa` | [HuggingFace](https://huggingface.co/MontrealCorpusTools/mandarin_mfa) | 中文 MFA 声学、词典与 G2P（`mandarin_china_mfa`） | 适合配合 Montreal Forced Aligner 做音素级强制对齐 |

### C. 可选对比项（黄金测试集 A/B 对比用）

| 本地子目录 | 模型仓库 ID | 下载地址 | 作用 | 许可与注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| `minicpm-o-4_5/` | `openbmb/MiniCPM-o-4_5` | [HuggingFace](https://huggingface.co/openbmb/MiniCPM-o-4_5) · [ModelScope](https://modelscope.ai/models/OpenBMB/MiniCPM-o-4_5) | 9B 全模态备选听审（vLLM ≥ 0.16.0 有 24G 单卡配置） | 建议与 `Qwen2.5-Omni-7B-AWQ` 在黄金集上对比中文语感 |
| `qwen3-omni-30b-a3b-captioner/` | `Qwen/Qwen3-Omni-30B-A3B-Captioner` | [HuggingFace](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner) | 对 ≤30s 音频做细粒度声学描述（基准对照） | **Apache 2.0**；原版 ~60GB，需量化版且 4-bit 仍约 **19–25GB VRAM**，慎作主力 |

---

## 3. 一键下载命令（在 `verdict/` 根目录执行）

先装下载工具：

```bash
pip install -U "huggingface_hub[cli]" modelscope
```

### 方式一：从项目统一 ModelScope 仓库一次拉齐（推荐）

仓库地址：[https://www.modelscope.cn/models/NickYuan/verdict](https://www.modelscope.cn/models/NickYuan/verdict)

```bash
modelscope download --model NickYuan/verdict --local_dir models
```

### 方式二：按上游仓库分别下载（推荐先用 HuggingFace；国内慢可在命令前加 `HF_ENDPOINT=https://hf-mirror.com`）

```bash
# 1. 字级强制对齐（Apache 2.0）
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B \
  --local-dir models/qwen3-forced-aligner-0.6b

# 2. SenseVoiceSmall（FunASR 允许商用留署名）
huggingface-cli download FunAudioLLM/SenseVoiceSmall \
  --local-dir models/sensevoice-small

# 3. 主力听审模型：Qwen2.5-Omni-7B 4-bit AWQ（4090 24G 甜点）
huggingface-cli download Qwen/Qwen2.5-Omni-7B-AWQ \
  --local-dir models/qwen2.5-omni-7b-awq
```

*(如果国内直连 HuggingFace 慢，直接用 ModelScope 镜像拉取同名仓库，例如：)*

```bash
modelscope download --model FunAudioLLM/SenseVoiceSmall --local_dir models/sensevoice-small
```

### 按需选下（音质 & 多音字 & 备选模型）

```bash
# UTMOS 音质自然度
huggingface-cli download Blinorot/UTMOS-PyTorch \
  --local-dir models/utmos-pytorch

# 多语 IPA 音素识别（盲测音素）
huggingface-cli download facebook/wav2vec2-xlsr-53-espeak-cv-ft \
  --local-dir models/wav2vec2-espeak-ipa

# 中文 MFA 声学 / 词典 / G2P
huggingface-cli download MontrealCorpusTools/mandarin_mfa \
  --local-dir models/mandarin-mfa

# 备选听审：MiniCPM-o 4.5
huggingface-cli download openbmb/MiniCPM-o-4_5 \
  --local-dir models/minicpm-o-4_5

# 可选：NISQA（内部自用，非商用 CC BY-NC-SA 4.0）
git clone https://github.com/gabrielmittag/NISQA.git models/nisqa
# 按仓库 README 把 nisqa_tts.tar 放到 models/nisqa/weights/nisqa_tts.tar
```

---

## 4. 两个必须提前知道的避坑提醒

1. **磁盘空间预留**：必下三件套建议预留 **20–30GB** 磁盘空间；如果连 `MiniCPM-o-4_5` 或 `Qwen3-Omni-30B-A3B-Captioner` 也拉下来做对照，建议至少预留 **120GB+**。
2. **多音字别下错 `wav2vec2` 权重**：
   - `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` 输出的是汉字而不是拼音，不能直接拿来判多音字；
   - `TencentGameMate/chinese-wav2vec2-large` 是无 CTC 头的纯预训练底座，不能开箱直接识别；
   - 真要直接看**音素**，先用 `facebook/wav2vec2-xlsr-53-espeak-cv-ft`（IPA）或 `MontrealCorpusTools/mandarin_mfa`（中文强制对齐），再拿你的黄金测试集实测效果！
