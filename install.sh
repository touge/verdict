#!/usr/bin/env bash
# =================================================================
# 「评审（verdict）」Linux 自动化环境安装脚本
#
# 已验证版本基线（与 Windows 版保持对齐）：
#   Python 3.11 + torch (CUDA) + transformers 5.x
#   gptqmodel==7.1.0 + tokenicer==0.0.13 + setuptools<82
#   qwen-asr (--no-deps，防止把 transformers 降回 4.57.6)
#
# 用法示例：
#   ./install.sh                                      # 完整 GPU 安装（默认 cu128）
#   ./install.sh --cpu-only                           # 仅装 Stage 0/1 CPU 依赖
#   ./install.sh --cuda cu126                         # 指定 PyTorch CUDA 版本
#   ./install.sh --mirror https://mirrors.aliyun.com/pypi/simple/
#   ./install.sh --proxy http://127.0.0.1:10077       # 代理（拉 GitHub 依赖时使用）
#   ./install.sh --env-dir ./python3.11               # 指定环境目录
#   ./install.sh --skip-pynini                        # 跳过 conda-forge pynini
# =================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_TAG="cu128"
CPU_ONLY="false"
SKIP_PYNINI="false"
ENV_DIR="$SCRIPT_DIR/python3.11"
PIP_MIRROR=""
PROXY_URL=""

show_help() {
    cat <<'EOF'
Usage: ./install.sh [options]
  --cpu-only                 仅安装 Stage 0/1 核心 CPU 依赖
  --cuda <cu124|cu126|cu128> PyTorch CUDA 源标签（默认: cu128）
  --env-dir <path>           环境目录（默认: ./python3.11）
  --mirror <url>             可选 PyPI 镜像源地址
  --proxy <url>              可选 HTTP/HTTPS 代理（用于 GitHub 源码构建）
  --skip-pynini              跳过 conda-forge pynini 安装
  -h, --help                 显示本帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        --cpu-only)
            CPU_ONLY="true"
            shift
            ;;
        --skip-pynini)
            SKIP_PYNINI="true"
            shift
            ;;
        --cuda)
            CUDA_TAG="${2:-cu128}"
            shift 2
            ;;
        --env-dir)
            ENV_DIR="$(realpath -m "${2}")"
            shift 2
            ;;
        --mirror)
            PIP_MIRROR="${2:-}"
            shift 2
            ;;
        --proxy)
            PROXY_URL="${2:-}"
            shift 2
            ;;
        *)
            echo "[WARN] 忽略未知参数: $1"
            shift
            ;;
    esac
done

echo "=========================================================="
echo "  verdict (Audio QC Backend) - Linux Installer"
echo "=========================================================="
echo "[INFO] Project dir : $SCRIPT_DIR"
echo "[INFO] Env dir     : $ENV_DIR"
echo "[INFO] Mode        : CPU_ONLY=$CPU_ONLY CUDA=$CUDA_TAG"

PIP_EXTRA=()
if [[ -n "$PIP_MIRROR" ]]; then
    PIP_EXTRA+=(-i "$PIP_MIRROR")
    echo "[INFO] PyPI mirror : $PIP_MIRROR"
fi

if [[ -n "$PROXY_URL" ]]; then
    export HTTP_PROXY="$PROXY_URL"
    export HTTPS_PROXY="$PROXY_URL"
    export NO_PROXY="mirrors.aliyun.com,pypi.tuna.tsinghua.edu.cn,127.0.0.1,localhost"
    echo "[INFO] Proxy       : $PROXY_URL"
fi

export PYTHONUTF8=1
export PYTHONUNBUFFERED=1

# --- Step 1: 探测或创建 Python 3.11 环境 ---
PYTHON_EXE=""
HAS_CONDA="false"
if command -v conda >/dev/null 2>&1; then
    HAS_CONDA="true"
fi

if [[ -x "$ENV_DIR/bin/python" ]]; then
    PYTHON_EXE="$ENV_DIR/bin/python"
    echo "[STEP 1/7] 复用已有环境: $ENV_DIR"
elif [[ "$HAS_CONDA" == "true" ]]; then
    echo "[STEP 1/7] 使用 conda 创建 Python 3.11 环境: $ENV_DIR"
    conda create -p "$ENV_DIR" python=3.11 -y
    PYTHON_EXE="$ENV_DIR/bin/python"
elif command -v python3.11 >/dev/null 2>&1; then
    echo "[STEP 1/7] 未检测到 conda，改用 python3.11 -m venv 创建环境: $ENV_DIR"
    python3.11 -m venv "$ENV_DIR"
    PYTHON_EXE="$ENV_DIR/bin/python"
else
    echo "[ERROR] 未检测到 conda 或 python3.11，也未找到现有环境 $ENV_DIR。"
    exit 1
fi

export PATH="$ENV_DIR/bin:$PATH"
echo "[INFO] $("$PYTHON_EXE" --version 2>&1)"

# --- Step 2: 核心 CPU 依赖 ---
echo ""
echo "[STEP 2/7] 安装核心 CPU 依赖 (requirements.txt)..."
"$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" -r requirements.txt

if [[ "$CPU_ONLY" == "true" ]]; then
    echo ""
    echo "[INFO] 已指定 --cpu-only，跳过 GPU 与模型依赖。"
    echo "[STEP 7/7] 校验核心依赖..."
    "$PYTHON_EXE" -c "import fastapi, uvicorn, yaml, numpy, pydantic; print('OK core:', fastapi.__version__, numpy.__version__)"
    echo ""
    echo "=========================================================="
    echo "  安装完成！启动服务：./launcher.sh"
    echo "=========================================================="
    exit 0
fi

# --- Step 3: pynini ---
echo ""
if [[ "$SKIP_PYNINI" == "true" ]]; then
    echo "[STEP 3/7] 跳过 pynini (--skip-pynini)。"
elif [[ "$HAS_CONDA" == "true" && -d "$ENV_DIR/conda-meta" ]]; then
    echo "[STEP 3/7] 从 conda-forge 安装 pynini..."
    conda install -p "$ENV_DIR" -c conda-forge pynini -y || \
        echo "[WARN] conda 安装 pynini 失败，WeTextProcessing 可能需手动处理。"
else
    echo "[STEP 3/7] 尝试通过 pip 安装 pynini..."
    "$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" pynini || \
        echo "[WARN] pip 安装 pynini 失败，建议改用 conda-forge 安装。"
fi

# --- Step 4: CUDA 版 PyTorch 与 torchvision ---
echo ""
echo "[STEP 4/7] 检查 / 安装 CUDA 版 PyTorch ($CUDA_TAG)..."
if "$PYTHON_EXE" -c "import torch, sys; sys.exit(0 if (torch.cuda.is_available() and getattr(torch.version, 'cuda', None)) else 1)" >/dev/null 2>&1; then
    echo "[INFO] 保留现有 CUDA PyTorch: $("$PYTHON_EXE" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))")"
else
    "$PYTHON_EXE" -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

if ! "$PYTHON_EXE" -c "import torchvision" >/dev/null 2>&1; then
    echo "[INFO] 补装匹配 CUDA 的 torchvision (--no-deps)..."
    "$PYTHON_EXE" -m pip install torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" --no-deps
fi

# --- Step 5: 常用音频/推理依赖 + qwen-asr (--no-deps) ---
echo ""
echo "[STEP 5/7] 安装 transformers / funasr / modelscope / 音频依赖..."
"$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" \
    "transformers>=4.51.0" \
    "accelerate>=0.34.0" \
    "funasr>=1.1.0" \
    "modelscope>=1.18.0" \
    "soundfile>=0.12.1" \
    "librosa>=0.10.2" \
    "qwen-omni-utils>=0.0.8" \
    "WeTextProcessing>=1.0.3" \
    "pypinyin>=0.51.0"

echo "[INFO] 安装 qwen-asr (--no-deps，避免把 transformers 5.x 降级回 4.57.6)..."
"$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" --no-deps "qwen-asr>=0.0.6"

# --- Step 6: AWQ 量化栈（Linux 自带官方 triton，无需 triton-windows） ---
echo ""
echo "[STEP 6/7] 安装 AWQ 栈 (pypcre, gptqmodel==7.1.0, tokenicer==0.0.13, setuptools<82)..."
if ! "$PYTHON_EXE" -c "import pypcre" >/dev/null 2>&1; then
    if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
        echo "[WARN] 未检测到 cmake/g++，如 pypcre 编译失败请先安装 build-essential cmake git。"
    fi
    "$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" --no-build-isolation "pypcre>=0.3.2"
fi

"$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" --no-build-isolation "gptqmodel==7.1.0"
"$PYTHON_EXE" -m pip install "${PIP_EXTRA[@]}" --no-build-isolation "tokenicer==0.0.13" "setuptools<82"

# --- Step 7: 自检 ---
echo ""
echo "[STEP 7/7] 校验安装结果..."
"$PYTHON_EXE" -c "
import fastapi, uvicorn, yaml, numpy, torch, torchvision, transformers, funasr, qwen_asr, gptqmodel, tokenicer, triton, pypinyin
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
print('transformers:', transformers.__version__, 'gptqmodel:', gptqmodel.__version__, 'triton:', triton.__version__)
assert torch.cuda.is_available(), 'CUDA 不可用（检查是否误装了 CPU 版 PyTorch 或缺少驱动）！'
"

echo ""
echo "=========================================================="
echo "  安装完成！下一步：按 models/README.md 下载权重，然后执行 ./launcher.sh"
echo "=========================================================="
