#!/usr/bin/env bash
set -euo pipefail

# Resolve the directory where run.sh sits, without changing the current working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default to 'llm' unless a non-empty string is passed as the first argument
TARGET="${1:-llm}"
if [[ -z "${TARGET// }" ]]; then
    TARGET="llm"
fi

# 1. Install Python 3 and pip via apt if python3 is missing
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 not found. Installing via apt..."
    sudo apt-get update && sudo apt-get install -y python3 python3-pip
fi

# 2. Optional: Install Python packages if a requirements.txt sits next to run.sh
REQ_PATH="$SCRIPT_DIR/requirements.txt"
if [[ -f "$REQ_PATH" ]]; then
    if ! python3 -m pip --version >/dev/null 2>&1; then
        sudo apt-get update && sudo apt-get install -y python3-pip
    fi
    python3 -m pip install --quiet --break-system-packages -r "$REQ_PATH"
fi

# 3. Run shell.py keeping the current working directory
python3 "$SCRIPT_DIR/shell.py" "$TARGET"
