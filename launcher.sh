#!/usr/bin/env bash
# =================================================================
# 「评审（verdict）」Linux / macOS 启动脚本（对齐 KamlPro 规范）
#
# 用法示例:
#   ./launcher.sh                       # 默认 0.0.0.0:8765
#   ./launcher.sh 8766                  # 快捷指定端口 8766
#   ./launcher.sh --port 8766           # 指定端口
#   ./launcher.sh --host 127.0.0.1      # 指定监听地址（兼容 --listen / -ip）
#   ./launcher.sh --host 127.0.0.1 --port 8766
# =================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="0.0.0.0"
PORT="8765"
EXTRA_ARGS=()

# 1. 参数解析（兼容 KamlPro 的 --port、--host、--listen 及位置参数端口）
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port|-port|-p)
            PORT="${2:-8765}"
            shift 2
            ;;
        --host|-host|-ip)
            HOST="${2:-0.0.0.0}"
            shift 2
            ;;
        --listen|-listen)
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                HOST="$2"
                shift 2
            else
                HOST="0.0.0.0"
                shift
            fi
            ;;
        --no-pause)
            # 与 launcher.bat 参数保持兼容（Linux 本身不暂停）
            shift
            ;;
        -*)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        *)
            # 位置参数视为端口号
            if [[ "$1" =~ ^[0-9]+$ ]]; then
                PORT="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

echo "=========================================================="
echo "  verdict (Audio QC Backend) Startup Script"
echo "=========================================================="
echo "[INFO] Working directory: $SCRIPT_DIR"

# 2. Python 环境探测优先级：本地 python3.11 -> 本地 python3.* -> .venv -> venv -> conda -> 系统 python
PYTHON_EXE=""
CANDIDATE_DIRS=("python3.11")
for py_dir in "$SCRIPT_DIR"/python3.[0-9]*; do
    if [[ -d "$py_dir" ]]; then
        base="$(basename "$py_dir")"
        if [[ "$base" != "python3.11" ]]; then
            CANDIDATE_DIRS+=("$base")
        fi
    fi
done
CANDIDATE_DIRS+=(".venv" "venv")

for dir_name in "${CANDIDATE_DIRS[@]}"; do
    env_path="$SCRIPT_DIR/$dir_name"
    [[ -d "$env_path" ]] || continue
    for rel in "bin/python" "bin/python3" "Scripts/python.exe" "python.exe"; do
        cand="$env_path/$rel"
        if [[ -x "$cand" ]]; then
            PYTHON_EXE="$cand"
            export PATH="$env_path/bin:$env_path/Scripts:$PATH"
            echo "[INFO] Found local env: $env_path"
            break 2
        fi
    done
done

if [[ -z "$PYTHON_EXE" ]] && command -v conda >/dev/null 2>&1; then
    CONDA_SH="$(find "$HOME/.conda" "$HOME/anaconda3" "$HOME/miniconda3" /opt/conda /opt/anaconda3 -name "conda.sh" 2>/dev/null | head -1 || true)"
    if [[ -n "$CONDA_SH" ]]; then
        # shellcheck disable=SC1090
        source "$CONDA_SH" 2>/dev/null || true
    else
        eval "$(conda shell.bash hook)" 2>/dev/null || true
    fi
    for env_name in verdict kalm; do
        if conda env list 2>/dev/null | grep -q "^${env_name}[[:space:]]"; then
            if conda activate "$env_name" 2>/dev/null; then
                PYTHON_EXE="python"
                echo "[INFO] Activated conda env: $env_name"
                break
            fi
        fi
    done
fi

if [[ -z "$PYTHON_EXE" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_EXE="python3"
        echo "[INFO] Using system python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_EXE="python"
        echo "[INFO] Using system python"
    else
        echo "[ERROR] No usable Python environment found!"
        exit 1
    fi
fi

export PYTHONUNBUFFERED=1
export PYTHONUTF8=1

echo "[INFO] Python: $PYTHON_EXE"
echo "[INFO] $("$PYTHON_EXE" --version 2>&1)"

# 3. 基础依赖快检
if ! "$PYTHON_EXE" -c "import fastapi, uvicorn, yaml, numpy" >/dev/null 2>&1; then
    echo "[ERROR] Missing core packages [fastapi, uvicorn, pyyaml, numpy]."
    echo "[HINT] Run: $PYTHON_EXE -m pip install -r requirements.txt"
    exit 1
fi

echo ""
echo "[Launcher] Starting verdict-audio on ${HOST}:${PORT} ..."
echo "[Command] $PYTHON_EXE -m uvicorn src.main:app --host $HOST --port $PORT ${EXTRA_ARGS[*]:-}"
echo ""

# 4. 使用 exec 启动，确保 KamlPro 托管终止信号（SIGTERM/SIGINT）直达 uvicorn 进程
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    exec "$PYTHON_EXE" -m uvicorn src.main:app --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}"
else
    exec "$PYTHON_EXE" -m uvicorn src.main:app --host "$HOST" --port "$PORT"
fi
