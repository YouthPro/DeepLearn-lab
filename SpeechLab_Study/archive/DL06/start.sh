#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then set -- intro; fi
exec "${PYTHON:-python3}" dl06.py "$@"
