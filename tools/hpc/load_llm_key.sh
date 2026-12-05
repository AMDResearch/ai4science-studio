#!/usr/bin/env bash
# Source this inside a stage script: it turns a key FILE (MATSIM_VLLM_KEY_FILE)
# into MATSIM_VLLM_API_KEY for the engine, without ever printing the key.
# Usage: source tools/hpc/load_llm_key.sh
if [ -z "${MATSIM_VLLM_API_KEY:-}" ] && [ -n "${MATSIM_VLLM_KEY_FILE:-}" ]; then
  if [ ! -r "${MATSIM_VLLM_KEY_FILE}" ]; then
    echo "MATSIM_VLLM_KEY_FILE is not readable" >&2
    return 1 2>/dev/null || exit 1
  fi
  MATSIM_VLLM_API_KEY="$(tr -d '\n' < "${MATSIM_VLLM_KEY_FILE}")"
  export MATSIM_VLLM_API_KEY
fi
# Safe under `set -u`: no key at all reports length 0 instead of aborting the stage.
_llm_key="${MATSIM_VLLM_API_KEY:-}"
echo "llm key length: ${#_llm_key}" >&2
unset _llm_key
