#!/bin/bash
# Source me. Reads the rendered launch plan (`python -m ai4s_validate.campaign_render <campaign.yaml> launch-plan`) for the
# submit wrappers. OPT-IN and fail-soft: with no plan every PLAN_* variable stays empty and the wrapper keeps its literal defaults.
#
#   LAUNCH_PLAN=<launch-plan.json>   a rendered plan (campaign_launch.sh --submit exports one for wrapper stages), or
#   AI4S_PYTHON=<python with PyYAML+jsonschema>   render it here from campaigns/w-alloy-lux/campaign.yaml.
#
# lux_plan_load <n_atoms> [<n_kpoints>] sets PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION. Only a WORKLOAD row
# (n_atoms declared) supplies nodes/npool/walltime: the default row (n_atoms null) is not a size, so it never overrides a wrapper
# literal such as 8 nodes for 1,024 atoms. Match = exact (n_atoms, n_kpoints), else (n_atoms, no k-point key). The partition is
# site-wide and always read when a plan exists. Precedence in the wrappers: explicit env var > plan row > literal default.
lux_plan_load() {
  PLAN_NODES="" PLAN_NPOOL="" PLAN_WALLTIME="" PLAN_RANKS="" PLAN_PARTITION=""
  local n_atoms="${1:?n_atoms}" n_kpts="${2:-}" plan="${LAUNCH_PLAN:-}" tmp="" py="${AI4S_PYTHON:-python3}"
  if [[ -z "${plan}" && -n "${AI4S_PYTHON:-}" ]]; then
    local root; root="$(CDPATH= cd -P -- "${LUX_DIR}/../../.." 2>/dev/null && pwd -P)" || return 0
    tmp="$(mktemp "${TMPDIR:-/tmp}/launch-plan.XXXXXX")" || return 0
    if PYTHONPATH="${root}/tools${PYTHONPATH:+:${PYTHONPATH}}" "${AI4S_PYTHON}" -W ignore -m ai4s_validate.campaign_render \
         "${LUX_DIR}/../campaign.yaml" launch-plan --out "${tmp}" >/dev/null 2>&1; then plan="${tmp}"; fi
  fi
  if [[ -f "${plan}" ]]; then
    local out
    out="$("${py}" -I -c '
import json, re, sys
p = json.load(open(sys.argv[1]))
na, nk = int(sys.argv[2]), (int(sys.argv[3]) if sys.argv[3] else None)
row = {}
for want in ((na, nk), (na, None)):
    for r in p.get("workloads", []):
        if r.get("n_atoms") is not None and (r["n_atoms"], r.get("n_kpoints")) == want:
            row = r; break
    if row: break
def tok(v, pat):
    return str(v) if v is not None and re.fullmatch(pat, str(v)) else "-"
print(tok(row.get("nodes"), r"[0-9]+"), tok(row.get("npool"), r"[0-9]+"), tok(row.get("walltime"), r"[0-9:-]+"),
      tok(row.get("ranks"), r"[0-9]+"), tok(p.get("partition"), r"[A-Za-z0-9_.-]+"))
' "${plan}" "${n_atoms}" "${n_kpts}" 2>/dev/null)" || out=""
    if [[ -n "${out}" ]]; then
      read -r PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION <<<"${out}"
      local v; for v in PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION; do [[ "${!v}" != "-" ]] || printf -v "${v}" ''; done
    fi
  fi
  [[ -z "${tmp}" ]] || rm -f "${tmp}"
  return 0
}

# lux_site_values_render <file>: render the site launch facts (sites/lux.yaml via the campaign) as the tab-separated records that
# lux-qe-env.sh reads (LUX_SITE_VALUES). Needs AI4S_PYTHON; returns non-zero (file removed) when it cannot, and the job then keeps its
# built-in defaults. The file goes on a shared filesystem path because the job runs on a compute node.
lux_site_values_render() {
  local out="${1:?file}" root
  [[ -n "${AI4S_PYTHON:-}" ]] || return 1
  root="$(CDPATH= cd -P -- "${LUX_DIR}/../../.." 2>/dev/null && pwd -P)" || return 1
  PYTHONPATH="${root}/tools${PYTHONPATH:+:${PYTHONPATH}}" "${AI4S_PYTHON}" -W ignore -m ai4s_validate.campaign_render \
    "${LUX_DIR}/../campaign.yaml" site-launch --out "${out}" >/dev/null 2>&1 && [[ -s "${out}" ]] || { rm -f "${out}"; return 1; }
}
