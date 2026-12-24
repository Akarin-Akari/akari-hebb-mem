#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Respect caller overrides: HEBB_HOME > AHM_HOME/memory > ~/.akari-hebb-mem/memory
if [[ -z "${HEBB_HOME:-}" ]]; then
  if [[ -n "${AHM_HOME:-}" ]]; then
    export HEBB_HOME="${AHM_HOME%/}/memory"
  else
    export HEBB_HOME="${HOME}/.akari-hebb-mem/memory"
  fi
fi

if [[ -x "${SCRIPT_DIR}/.venv/bin/ahm-hebb-mcp" ]]; then
  exec "${SCRIPT_DIR}/.venv/bin/ahm-hebb-mcp" "$@"
elif [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
  exec "${SCRIPT_DIR}/.venv/bin/python" -m hebb.mcp.server "$@"
elif command -v ahm-hebb-mcp >/dev/null 2>&1; then
  exec ahm-hebb-mcp "$@"
else
  export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
  exec python3 -m hebb.mcp.server "$@"
fi
