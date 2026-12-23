#!/usr/bin/env bash
# DL05 / SpeechLab 启动菜单（Windows 11 WSL2 版，对应原版 Start.bat）
# 用法：放到 DL05 目录下（与 dl05.py 同级），执行：
#   chmod +x start.sh && ./start.sh
# 可选指定设备：
#   ./start.sh --device cuda   或   ./start.sh --device cpu

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# 解析可选参数（--device auto|cuda|cpu）
DEVICE="${DL05_DEVICE:-auto}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      if [[ $# -lt 2 ]]; then
        echo "错误：--device 需要指定 auto、cuda 或 cpu" >&2
        exit 1
      fi
      DEVICE="$2"
      shift 2
      ;;
    -h|--help)
      echo "用法: ./start.sh [--device auto|cuda|cpu]"
      exit 0
      ;;
    *)
      echo "未知参数: $1（用法: ./start.sh [--device auto|cuda|cpu]）" >&2
      exit 1
      ;;
  esac
done

# 优先使用当前已激活虚拟环境（conda / venv）中的 python
if command -v python >/dev/null 2>&1; then
  PY="python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "未找到 python 或 python3，请先激活你的 Python 3.10+ 环境。" >&2
  exit 1
fi

if [[ ! -f "dl05.py" ]]; then
  echo "错误：当前目录（$SCRIPT_DIR）下未找到 dl05.py，请将 start.sh 放在 DL05 目录中运行。" >&2
  exit 1
fi

# 在 Win11 WSL2 中调用 Windows 宿主程序打开 PDF / HTML 等文件
open_file() {
  local target="$1"
  if [[ ! -e "$target" ]]; then
    echo "未找到文件：$target"
    return 1
  fi

  local abs_path
  abs_path="$(realpath "$target")"

  if command -v wslview >/dev/null 2>&1; then
    wslview "$abs_path" >/dev/null 2>&1 &
  elif command -v wslpath >/dev/null 2>&1 && command -v explorer.exe >/dev/null 2>&1; then
    local win_path
    win_path="$(wslpath -w "$abs_path")"
    explorer.exe "$win_path" >/dev/null 2>&1 &
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$abs_path" >/dev/null 2>&1 &
  else
    echo "请手动打开文件：$abs_path"
  fi
}

# 打开 notes.txt（优先终端/VS Code 编辑器，否则用 Windows 默认程序打开）
open_notes() {
  local target="notes.txt"
  if [[ ! -e "$target" ]]; then
    echo "未找到 $target"
    return 1
  fi

  if [[ -n "${VISUAL:-}" ]]; then
    "$VISUAL" "$target"
  elif [[ -n "${EDITOR:-}" ]]; then
    "$EDITOR" "$target"
  elif command -v code >/dev/null 2>&1; then
    code "$target"
  else
    open_file "$target"
  fi
}

run_dl05() {
  local action="$1"
  shift
  "$PY" dl05.py "$action" --device "$DEVICE" "$@"
}

while true; do
  echo ""
  echo "============================================================"
  echo " DL05  /  SpeechLab  /  CNN and residual connections (WSL2)"
  echo " Python: $("$PY" --version 2>&1)  |  Device: $DEVICE"
  echo "============================================================"
  echo "   1  Open lab guide           2  Environment and contexts"
  echo "   3  Check my residual        4  Run A/B with my residual"
  echo "   5  Open latest report       6  Check optional CTC exercise"
  echo "   7  Check reference A/B      8  Repeat A/B with 3 seeds"
  echo "   9  Open my notes            t  Trace words (phone night through)"
  echo "   d  Switch device            0  Exit"
  echo ""
  read -r -p "Select [0-9/t/d]: " choice

  case "$choice" in
    1)
      open_file "DL05_CNN.pdf"
      ;;
    2)
      run_dl05 intro
      ;;
    3)
      run_dl05 check
      ;;
    4)
      if run_dl05 run; then
        open_file "report.html"
      fi
      ;;
    5)
      if [[ -f "report.html" ]]; then
        open_file "report.html"
      else
        echo "请先运行选项 4 生成 report.html。"
      fi
      ;;
    6)
      run_dl05 ctc
      ;;
    7)
      open_file "example/report.html"
      ;;
    8)
      if run_dl05 repeat; then
        open_file "runs/leaderboard.html"
      fi
      ;;
    9)
      open_notes
      ;;
    t|T)
      read -r -p "输入要追踪的单词（直接回车默认 phone night through）: " words
      if [[ -z "$words" ]]; then
        run_dl05 trace phone night through
      else
        # shellcheck disable=SC2086
        run_dl05 trace $words
      fi
      ;;
    d|D)
      case "$DEVICE" in
        auto) DEVICE="cuda" ;;
        cuda) DEVICE="cpu" ;;
        *)    DEVICE="auto" ;;
      esac
      echo "已切换设备为：$DEVICE"
      ;;
    0|q|Q)
      echo "已退出。"
      break
      ;;
    *)
      echo "无效选项：$choice，请输入 0-9、t 或 d。"
      ;;
  esac
done