#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

detect_python() {
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    echo "${VIRTUAL_ENV}/bin/python"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    echo "${CONDA_PREFIX}/bin/python"
  elif [[ -x "../.venv/bin/python" ]]; then
    echo "../.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  else
    echo "Error: python3 not found." >&2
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
  echo "   DL04   Receptive fields   /   2026-12-18 (WSL2 Ubuntu)"
  echo "   1. Open lecture PDF       2. Check Python and PyTorch"
  echo "   3. Span                   4. Trace"
  echo "   5. Probe                  6. Core tests"
  echo "   7. Create my maps         8. All tests"
  echo "   0. Exit"
  read -rp "Choose 1-8 or 0: " choice
  case "${choice}" in
    1) open_file "DL04_Receptive_Field.pdf" ;;
    2) "$PY" check.py env ;;
    3) "$PY" check.py span ;;
    4) "$PY" check.py trace ;;
    5) "$PY" check.py probe ;;
    6) "$PY" check.py core ;;
    7) "$PY" lab.py ;;
    8) "$PY" check.py all ;;
    0|q|Q) break ;;
    *) echo "Invalid selection: ${choice}" ;;
  esac
done
