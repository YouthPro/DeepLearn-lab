#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

detect_python() {
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    echo "${VIRTUAL_ENV}/bin/python"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    echo "${CONDA_PREFIX}/bin/python"
  elif [[ -x ".venv/bin/python" ]]; then
    echo ".venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  else
    echo "Error: python3 not found. Please activate your Python/PyTorch environment." >&2
    exit 1
  fi
}

open_file() {
  local target="$1"
  if [[ ! -e "$target" ]]; then
    echo "File not found: $target"
    return 0
  fi
  if command -v wslview >/dev/null 2>&1; then
    wslview "$target" >/dev/null 2>&1 &
  elif command -v explorer.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
    explorer.exe "$(wslpath -w "$target")" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$target" >/dev/null 2>&1 &
  else
    echo "Open manually: $(realpath "$target")"
  fi
}

PY="$(detect_python)"

while true; do
  echo ""
  echo "  SpeechLab - CMUdict (WSL2 Ubuntu)  [Python: ${PY}]"
  echo "  1. Open study plan     2. DL04 lab       3. Doctor + checks"
  echo "  4. Train fast RNN      5. Local board    6. CPU demo board"
  echo "  7. Diagnostics         8. Train by day   0. Exit"
  read -rp "Select [0-8]: " choice
  case "${choice}" in
    1) open_file "DL_Benchmark_14D.pdf" ;;
    2) (cd "../DL04" && bash "./start.sh") ;;
    3)
      "$PY" lab.py doctor
      "$PY" lab.py check
      ;;
    4)
      "$PY" lab.py train rnn --profile fast
      "$PY" lab.py board
      [[ -f "runs/leaderboard.html" ]] && open_file "runs/leaderboard.html"
      ;;
    5)
      "$PY" lab.py board
      [[ -f "runs/leaderboard.html" ]] && open_file "runs/leaderboard.html"
      ;;
    6) open_file "examples/leaderboard.html" ;;
    7)
      "$PY" probes.py
      [[ -f "diagnostics/gradients.svg" ]] && open_file "diagnostics/gradients.svg"
      ;;
    8) "$PY" daily.py ;;
    0|q|Q) break ;;
    *) echo "Invalid selection: ${choice}" ;;
  esac
done
