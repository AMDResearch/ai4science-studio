#!/usr/bin/env bash
# Claim files or a worktree before an agent session edits them; other sessions check first.
#   session_claim.sh claim  OWNER PATH... [--hours N]   (refused while another owner's claim is live)
#   session_claim.sh check  PATH...                     (exit 1 and print the owner if claimed by someone else)
#   session_claim.sh release OWNER PATH...
# Claims live in DarioDemo/.session-claims/<sha1 of the absolute path>.json and expire.
set -euo pipefail
dir="${SESSION_CLAIMS_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)/.session-claims}"
mkdir -p "${dir}"
cmd="${1:?claim|check|release}"; shift
owner=""; [[ "${cmd}" == check ]] || { owner="${1:?owner}"; shift; }
hours=8; paths=()
while (($#)); do case "$1" in --hours) hours="$2"; shift 2 ;; *) paths+=("$(realpath -m "$1")"); shift ;; esac; done
now="$(date +%s)"; rc=0
for p in "${paths[@]}"; do
  f="${dir}/$(printf '%s' "${p}" | sha1sum | cut -c1-16).json"
  held=""
  if [[ -f "${f}" ]]; then
    exp="$(sed -n 's/.*"expires": *\([0-9]*\).*/\1/p' "${f}")"; who="$(sed -n 's/.*"owner": *"\([^"]*\)".*/\1/p' "${f}")"
    (( ${exp:-0} > now )) && held="${who}" || rm -f "${f}"  # an expired claim is removed
  fi
  case "${cmd}" in
    check) [[ -z "${held}" ]] || { echo "claimed by ${held}: ${p}"; rc=1; } ;;
    claim) [[ -z "${held}" || "${held}" == "${owner}" ]] || { echo "refused: ${p} claimed by ${held}" >&2; rc=1; continue; }
           printf '{"owner": "%s", "path": "%s", "expires": %d}\n' "${owner}" "${p}" "$((now + hours * 3600))" > "${f}.$$"
           mv -f "${f}.$$" "${f}" ;;
    release) [[ "${held}" != "${owner}" ]] || rm -f "${f}" ;;
  esac
done
exit "${rc}"
