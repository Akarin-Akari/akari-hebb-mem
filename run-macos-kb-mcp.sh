#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Respect caller overrides: AKARI_MEM_HOME > AHM_HOME/knowledge > ~/.akari-hebb-mem/knowledge
if [[ -z "${AKARI_MEM_HOME:-}" ]]; then
  if [[ -n "${AHM_HOME:-}" ]]; then
    export AKARI_MEM_HOME="${AHM_HOME%/}/knowledge"
  else
    export AKARI_MEM_HOME="${HOME}/.akari-hebb-mem/knowledge"
  fi
fi

if [[ -x "${SCRIPT_DIR}/.venv/bin/ahm-kb-mcp" ]]; then
  exec "${SCRIPT_DIR}/.venv/bin/ahm-kb-mcp" "$@"
elif [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
  exec "${SCRIPT_DIR}/.venv/bin/python" -m akari_mem.server "$@"
elif command -v ahm-kb-mcp >/dev/null 2>&1; then
  exec ahm-kb-mcp "$@"
else
  export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
  exec python3 -m akari_mem.server "$@"
fi
