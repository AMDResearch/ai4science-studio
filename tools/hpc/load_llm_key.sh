#!/usr/bin/env bash
# Source this inside a stage script: it turns a key FILE into the key variable of the active LLM binding, without ever printing the key.
# The variables come from tools/hpc/campaign_launch.sh (derived from the campaign's active binding in sites/<site>.yaml):
#   AI4S_LLM_KEY_ENV       name of the key variable (IGNITE_TOKEN for muse-spark and ml4, AMSC_TOKEN for claude-*-amazon,
#                          MATSIM_VLLM_API_KEY for `custom`); default MATSIM_VLLM_API_KEY when sourced outside the launcher
#   AI4S_LLM_KEY_FILE_ENV  name of the variable that holds a key FILE path (default <KEY ENV>_FILE; MATSIM_VLLM_KEY_FILE for `custom`)
# Usage: source tools/hpc/load_llm_key.sh
_llm_key_env="${AI4S_LLM_KEY_ENV:-MATSIM_VLLM_API_KEY}"
_llm_file_env="${AI4S_LLM_KEY_FILE_ENV:-}"
if [ -z "${_llm_file_env}" ]; then
  if [ "${_llm_key_env}" = "MATSIM_VLLM_API_KEY" ]; then _llm_file_env="MATSIM_VLLM_KEY_FILE"; else _llm_file_env="${_llm_key_env}_FILE"; fi
fi
if [ -z "${!_llm_key_env:-}" ] && [ -n "${!_llm_file_env:-}" ]; then
  if [ ! -r "${!_llm_file_env}" ]; then
    echo "${_llm_file_env} is not readable" >&2
    unset _llm_key_env _llm_file_env
    return 1 2>/dev/null || exit 1
  fi
  printf -v "${_llm_key_env}" '%s' "$(tr -d '\n' < "${!_llm_file_env}")"
  export "${_llm_key_env?}"
fi
# The engine's single-endpoint env path (provider vllm) reads MATSIM_VLLM_API_KEY: alias the binding's key into it when it is unset (same process tree;
# never printed). The mag provider (claude-*-amazon) reads AMSC_TOKEN itself, so nothing is aliased for it.
if [ "${_llm_key_env}" != "MATSIM_VLLM_API_KEY" ] && [ "${MATSIM_LLM_PROVIDER:-vllm}" = "vllm" ] && [ -n "${!_llm_key_env:-}" ] && [ -z "${MATSIM_VLLM_API_KEY:-}" ]; then
  MATSIM_VLLM_API_KEY="${!_llm_key_env}"; export MATSIM_VLLM_API_KEY
fi
# Safe under `set -u`: no key at all reports length 0 instead of aborting the stage. Names and the length only, never the value.
_llm_key="${!_llm_key_env:-}"
echo "llm key (${_llm_key_env}) length: ${#_llm_key}" >&2
unset _llm_key _llm_key_env _llm_file_env
