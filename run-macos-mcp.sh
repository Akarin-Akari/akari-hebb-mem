#!/usr/bin/env bash
set -euo pipefail

export HEBB_HOME="/Users/akari/.hebb"
export HF_HUB_CACHE="/Users/akari/Developer/AI-Tools-Windows-20261103/models"
export HF_HUB_OFFLINE="1"

exec "/Users/akari/Developer/AI-Tools-Windows-20261103/hebb-mind/.venv/bin/hebb-mcp" "$@"
