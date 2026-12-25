#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && -x .venv/bin/python ]]; then
    py=.venv/bin/python
fi
if ! "$py" -c "import importlib.util as u; assert u.find_spec('torch') and u.find_spec('numpy')" 2>/dev/null; then
    echo "请先在 WSL Ubuntu 激活已安装 PyTorch 和 NumPy 的 Python 环境。详见 README.md。" >&2
    exit 1
fi
cmd="${1:-lesson}"
if (( $# )); then shift; fi
case "$cmd" in
    lesson|step) exec "$py" lesson/walk.py "$cmd" "$@" ;;
    check) exec "$py" lesson/check.py "$@" ;;
    doctor|train|trace) exec "$py" project/run.py "$cmd" "$@" ;;
    -h|--help|help)
        echo '今天  bash start.sh            看三个词的前向过程'
        echo '      bash start.sh step       看自动求导和参数更新'
        echo '      bash start.sh check      检查 lesson/practice.py'
        echo '以后  bash start.sh doctor     自检课设网络'
        echo '      bash start.sh train -h   训练选项'
        echo '      bash start.sh trace -h   读取训练权重'
        ;;
    *) echo "未知命令。请运行 bash start.sh help" >&2; exit 2 ;;
esac
