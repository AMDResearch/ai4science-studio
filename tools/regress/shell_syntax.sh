#!/usr/bin/env bash
# S1 supplement: syntax-check every campaign/regress/launcher shell script. shellcheck when installed (CI installs it),
# otherwise `bash -n` (parse only; catches unbalanced quotes/braces, not logic errors).
set -uo pipefail
ROOT="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "${ROOT}"
mapfile -t files < <(find campaigns tools/hpc tools/regress -type f \( -name '*.sh' -o -name '*.sbatch' \) | sort)
tool="bash -n"; command -v shellcheck >/dev/null 2>&1 && tool="shellcheck -x -S warning"
bad=0
for f in "${files[@]}"; do
  if [ "${tool}" = "bash -n" ]; then bash -n "${f}" || { echo "syntax error: ${f}" >&2; bad=1; }
  else shellcheck -x -S warning "${f}" || bad=1; fi
done
[ "${bad}" -eq 0 ] && echo "shell_syntax (${tool}): OK (${#files[@]} files)" || echo "shell_syntax (${tool}): FAIL" >&2
exit "${bad}"
