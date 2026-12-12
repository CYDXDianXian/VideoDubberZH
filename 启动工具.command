#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:$PATH"
export PYTHONUTF8=1
export PYTHONIOENCODING="utf-8"
export ORT_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

pause_if_tty() {
    if [ -t 0 ]; then
        echo ""
        read -r -p "按回车键退出..." _
    fi
}

NEED_GUI=0
if [ "$#" -eq 0 ]; then
    NEED_GUI=1
else
    for arg in "$@"; do
        if [ "$arg" = "--gui" ] || [ "$arg" = "--self-check" ]; then
            NEED_GUI=1
            break
        fi
    done
fi

is_py310_plus() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

has_tk() {
    "$1" -c 'import importlib.util; raise SystemExit(0 if importlib.util.find_spec("_tkinter") is not None else 1)' >/dev/null 2>&1
}

has_core_deps() {
    "$1" -c 'import yt_dlp, edge_tts, imageio_ffmpeg' >/dev/null 2>&1
}

py_major_minor() {
    "$1" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "3.12"
}

PYTHON_BIN=""
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [ -x "$VENV_PYTHON" ] && is_py310_plus "$VENV_PYTHON"; then
    if [ "$NEED_GUI" -eq 0 ] || has_tk "$VENV_PYTHON"; then
        PYTHON_BIN="$VENV_PYTHON"
    fi
fi

if [ -z "$PYTHON_BIN" ]; then
    CANDIDATES=()
    for name in python3.12 python3.13 python3.11 python3.10 python3.14 python3; do
        for base in \
            "/opt/homebrew/bin" \
            "/usr/local/bin" \
            "/Library/Frameworks/Python.framework/Versions/3.12/bin" \
            "/Library/Frameworks/Python.framework/Versions/3.13/bin" \
            "/Library/Frameworks/Python.framework/Versions/3.11/bin" \
            "/Library/Frameworks/Python.framework/Versions/3.10/bin" \
            "/Library/Frameworks/Python.framework/Versions/Current/bin" \
            "$HOME/.pyenv/shims" \
            "$HOME/miniconda3/bin" \
            "$HOME/anaconda3/bin"; do
            cand="$base/$name"
            if [ -x "$cand" ]; then
                CANDIDATES+=("$cand")
            fi
        done
        resolved="$(command -v "$name" 2>/dev/null || true)"
        if [ -n "$resolved" ] && [ -x "$resolved" ]; then
            CANDIDATES+=("$resolved")
        fi
    done

    # Deduplicate candidates while preserving priority order
    UNIQUE_CANDIDATES=()
    for cand in "${CANDIDATES[@]}"; do
        [ -n "$cand" ] || continue
        seen=0
        for u in "${UNIQUE_CANDIDATES[@]+"${UNIQUE_CANDIDATES[@]}"}"; do
            if [ "$u" = "$cand" ]; then
                seen=1
                break
            fi
        done
        if [ "$seen" -eq 0 ]; then
            UNIQUE_CANDIDATES+=("$cand")
        fi
    done

    # Pass 1: prefer Python >= 3.10 with Tkinter support
    for cand in "${UNIQUE_CANDIDATES[@]+"${UNIQUE_CANDIDATES[@]}"}"; do
        if is_py310_plus "$cand" && has_tk "$cand"; then
            PYTHON_BIN="$cand"
            break
        fi
    done

    # Pass 2: fallback to first Python >= 3.10
    if [ -z "$PYTHON_BIN" ]; then
        for cand in "${UNIQUE_CANDIDATES[@]+"${UNIQUE_CANDIDATES[@]}"}"; do
            if is_py310_plus "$cand"; then
                PYTHON_BIN="$cand"
                break
            fi
        done
    fi
fi

if [ -z "$PYTHON_BIN" ]; then
    echo "============================================================"
    echo "未检测到可用的 Python 3.10+ 环境。"
    echo "请先执行以下命令安装 Python 3.12 与 Tkinter："
    echo "  brew install python@3.12 python-tk@3.12"
    echo "或前往官网安装 macOS 版 Python 3.12+："
    echo "  https://www.python.org/downloads/macos/"
    echo "============================================================"
    pause_if_tty
    exit 1
fi

if [ "$NEED_GUI" -eq 1 ] && ! has_tk "$PYTHON_BIN"; then
    PY_VER="$(py_major_minor "$PYTHON_BIN")"
    echo "============================================================"
    echo "检测到 Python ($PYTHON_BIN, v${PY_VER}) 缺少图形界面模块 Tkinter (_tkinter)。"
    echo "请执行以下命令补全 Tkinter 后重新双击本脚本："
    echo "  brew install python-tk@${PY_VER}"
    echo "或者前往官网安装自带 Tcl/Tk 的 Python 3.12+："
    echo "  https://www.python.org/downloads/macos/"
    if [ -d "$SCRIPT_DIR/.venv" ]; then
        echo ""
        echo "提示：若此前已生成不含 Tk 的 .venv 目录，可执行后先删除 .venv 再重新运行。"
    fi
    echo "============================================================"
    pause_if_tty
    exit 1
fi

if ! has_core_deps "$PYTHON_BIN"; then
    if [ "$PYTHON_BIN" != "$VENV_PYTHON" ]; then
        echo "[Setup] 检测到尚未安装运行依赖，正在创建本地虚拟环境 .venv ..."
        if ! "$PYTHON_BIN" -m venv "$SCRIPT_DIR/.venv"; then
            echo "[ERROR] 创建虚拟环境 .venv 失败。"
            pause_if_tty
            exit 1
        fi
        PYTHON_BIN="$VENV_PYTHON"
    fi

    echo "[Setup] 正在安装基础运行依赖 (requirements.txt) ..."
    "$PYTHON_BIN" -m pip install --upgrade pip >/dev/null 2>&1 || true
    if ! "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"; then
        echo "[ERROR] 基础依赖安装失败，请检查网络连接或 Python 环境。"
        pause_if_tty
        exit 1
    fi

    if [ -f "$SCRIPT_DIR/requirements-asr-cpu.txt" ]; then
        echo "[Setup] 正在安装可选本地 Whisper 组件 (requirements-asr-cpu.txt) ..."
        if ! "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements-asr-cpu.txt"; then
            echo "[WARN] 可选本地 Whisper 组件安装失败（不影响自带字幕视频与云端/手工字幕流程）。"
        fi
    fi
fi

if [ "$#" -eq 0 ]; then
    echo "正在启动 VideoDubberZH 桌面界面..."
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py" --gui
else
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py" "$@"
fi
EXIT_CODE=$?

if [ "$EXIT_CODE" -ne 0 ]; then
    echo ""
    echo "程序异常退出 (退出码: $EXIT_CODE)，请查看上方报错信息。"
    pause_if_tty
fi

exit "$EXIT_CODE"
