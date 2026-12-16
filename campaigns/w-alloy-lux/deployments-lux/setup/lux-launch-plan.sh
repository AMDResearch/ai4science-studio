#!/bin/bash
# Source me. Reads the rendered launch plan (`python -m ai4s_validate.campaign_render <campaign.yaml> launch-plan`) for the
# submit wrappers. OPT-IN and fail-soft: with no plan every PLAN_* variable stays empty and the wrapper keeps its literal defaults.
#
#   LAUNCH_PLAN=<launch-plan.json>   a rendered plan (campaign_launch.sh --submit exports one for wrapper stages), or
#   AI4S_PYTHON=<python with PyYAML+jsonschema>   render it here from campaigns/w-alloy-lux/campaign.yaml.
#
# lux_plan_load <n_atoms> [<n_kpoints>] sets PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION PLAN_ROW_FOUND (1 when a workloads row matched) PLAN_FIXED_MAX. Only a WORKLOAD row
# (n_atoms declared) supplies nodes/npool/walltime: the default row (n_atoms null) is not a size, so it never overrides a wrapper
# literal such as 8 nodes for 1,024 atoms. Match = exact (n_atoms, n_kpoints), else (n_atoms, no k-point key). The partition is
# site-wide and always read when a plan exists. Precedence in the wrappers: explicit env var > plan row > literal default.
#
# SIZE GUARD (2026-12-15, campaign owner's measurements, Max): the fixed 1-node `-npool 8` shape (8 ranks per node) is validated only up to
# 128 atoms. Above that it breaks two ways: at 250 atoms the host runs out of memory (about 494 GB peak per rank with 8 ranks per node), and at 432
# atoms a 32-bit record overflows with 3 ranks per pool, so pw.x stops in open_buffer. lux_shape_guard refuses a cell above 128 atoms unless a
# validated workloads row (more than 1 node) exists for that size; sizes between rows never inherit the 1-node shape. matsim-agents' size-aware
# layout (engine #194) is the other way to run such a cell. The limit is campaign_render.FIXED_SHAPE_MAX_ATOMS (the plan carries it as
# `fixed_shape_max_atoms`; test_launch_plan.py keeps this literal equal to it).
LUX_FIXED_SHAPE_MAX_ATOMS=128

# lux_fixed_shape_message <n_atoms> <reason>: the refusal text (stderr). Names both limits and what to do.
lux_fixed_shape_message() {
  local n="$1" why="$2" max="${PLAN_FIXED_MAX:-${LUX_FIXED_SHAPE_MAX_ATOMS}}"
  echo "REFUSED: ${n}-atom cell: ${why}. The fixed 1-node npool-8 shape (8 ranks per node) is validated only up to ${max} atoms; above that it fails two ways" >&2
  echo "  (campaign owner's measurements, Max): at 250 atoms the host runs out of memory (8 ranks per node, about 494 GB peak per rank); at 432 atoms a 32-bit" >&2
  echo "  record overflows with 3 ranks per pool and pw.x stops in open_buffer. A validated launch-plan row (resources.dft.workloads: n_atoms, nodes > 1, npool," >&2
  echo "  walltime) is required for this size, or use matsim-agents' size-aware layout. Sizes between rows do not inherit the 1-node shape." >&2
}

# lux_shape_guard <n_atoms> <nodes> [<literal_ok_atoms>]: call after lux_plan_load and after NODES is final. Returns 7 (message on stderr) when
# n_atoms exceeds the limit and (nodes is 1, or no workloads row matched and n_atoms is not the wrapper's own validated literal size
# <literal_ok_atoms>, e.g. 1024 for submit-qe-1024-lux.sh). Returns 0 otherwise (<= 128 atoms always passes: 54 and 128 are unchanged).
lux_shape_guard() {
  local n="${1:?n_atoms}" nodes="${2:?nodes}" literal_ok="${3:-}" max="${PLAN_FIXED_MAX:-${LUX_FIXED_SHAPE_MAX_ATOMS}}"
  [[ "${n}" =~ ^[0-9]+$ && "${nodes}" =~ ^[0-9]+$ ]] || return 0
  (( n > max )) || return 0
  if (( nodes == 1 )); then
    lux_fixed_shape_message "${n}" "the launch would be the fixed 1-node shape"; return 7
  fi
  if [[ -z "${PLAN_ROW_FOUND:-}" && "${n}" != "${literal_ok}" ]]; then
    lux_fixed_shape_message "${n}" "no validated launch-plan row for this size"; return 7
  fi
  return 0
}

# lux_input_atoms <pw.in>: its `nat` (empty when absent or unreadable).
lux_input_atoms() {
  [[ -r "${1:-}" ]] || return 0
  sed -n -E 's/^[[:space:]]*nat[[:space:]]*=[[:space:]]*([0-9]+).*/\1/Ip' "$1" 2>/dev/null | head -n1
}

# lux_cell_atoms <dir>...: the largest `nat` found in <dir>/pw.in and <dir>/k*/pw.in (empty when none), so a size guard sees the real cell, not a default.
lux_cell_atoms() {
  local d f best="" v
  for d in "$@"; do
    for f in "${d}/pw.in" "${d}"/k*/pw.in; do
      v="$(lux_input_atoms "${f}")"
      [[ "${v}" =~ ^[0-9]+$ ]] || continue
      if [[ -z "${best}" || "${v}" -gt "${best}" ]]; then best="${v}"; fi
    done
  done
  printf '%s' "${best}"
}

lux_plan_load() {
  PLAN_NODES="" PLAN_NPOOL="" PLAN_WALLTIME="" PLAN_RANKS="" PLAN_PARTITION="" PLAN_ROW_FOUND="" PLAN_FIXED_MAX="" PLAN_RPN=""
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
      tok(row.get("ranks"), r"[0-9]+"), tok(p.get("partition"), r"[A-Za-z0-9_.-]+"), "1" if row else "-", tok(p.get("fixed_shape_max_atoms"), r"[0-9]+"),
      tok(row.get("ranks_per_node"), r"[0-9]+"))
' "${plan}" "${n_atoms}" "${n_kpts}" 2>/dev/null)" || out=""
    if [[ -n "${out}" ]]; then
      read -r PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION PLAN_ROW_FOUND PLAN_FIXED_MAX PLAN_RPN <<<"${out}"
      local v; for v in PLAN_NODES PLAN_NPOOL PLAN_WALLTIME PLAN_RANKS PLAN_PARTITION PLAN_ROW_FOUND PLAN_FIXED_MAX PLAN_RPN; do [[ "${!v}" != "-" ]] || printf -v "${v}" ''; done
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
