#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_CACHE="/Users/akari/Developer/AI-Tools-Windows-20261103/models"
export HF_HUB_OFFLINE="1"

exec "/Users/akari/Developer/AI-Tools-Windows-20261103/mlx-llm-venv/bin/mlx_lm.server" \
  --model "mlx-community/Qwen3.5-9B-MLX-4bit" \
  --host "127.0.0.1" \
  --port "18081" \
  --temp "0.05" \
  --max-tokens "2048" \
  --kv-bits "8" \
  --chat-template-args '{"enable_thinking":false}'
