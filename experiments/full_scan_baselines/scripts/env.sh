#!/bin/bash
# bash env.sh script.py [args]   (Linux or WSL). PYTHON selects the interpreter; add third-party packages to PYTHONPATH.
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
cd "$H/../../registration_evaluation"
exec "${PYTHON:-python}" -u "$H/$1" "${@:2}"
