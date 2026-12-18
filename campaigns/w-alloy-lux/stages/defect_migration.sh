#!/usr/bin/env bash
# Stage defect_migration (guide step 6): build and validate vacancy-hop NEB workflows; DISPATCH=1 runs approved QE NEBs.
# Generates endpoints and QE inputs for a 16-atom W-Ta-Cr-V-Hf-Mo proxy cell, one path per magnetic state: nonmagnetic,
# ferromagnetic and two-sublattice antiferromagnetic (engine `neb prepare --magnetic-state`, same Cr survey as
# the engine campaign file at the pin plus the prepare overlay). Each state gives its own barrier; the lowest converged path is the reference, DFT decides the
# final moments. Relaxation/NEB energies need QE (resources.dft.enabled) and are dispatched separately after approval
# Needs MATSIM_PSEUDO_DIR. Compute dispatch is enabled only by the coordinator after a signed dft_1024_scf approval.
# Proxy seed 2: its two Cr atoms sit on different BCC sublattices; with seed 1 both share one sublattice and no AFM exists.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (pslibrary PBE PAW directory)}"
NEB_ROOT="${OUTPUT_DIR}/neb"
MAGNETIC_STATES=(nonmagnetic ferromagnetic antiferromagnetic)
mkdir -p "${OUTPUT_DIR}/logs"
# The branch composition on the 16-site cell; each element present keeps at least one site.
PARENT_COUNTS="$("${MATSIM_PY}" - <<'PY'
import json, os
from pathlib import Path
sites = 16
comp = json.loads(os.environ.get("ALLOY_COMPOSITION_JSON") or '{"W": 0.5, "Ta": 0.125, "Cr": 0.125, "V": 0.125, "Hf": 0.0625, "Mo": 0.0625}')
comp = {e: float(x) for e, x in comp.items() if float(x) > 0}
counts = {e: max(1, int(x * sites)) for e, x in comp.items()}
while sum(counts.values()) != sites:
    rest = {e: comp[e] * sites - counts[e] for e in comp}
    if sum(counts.values()) < sites:
        counts[max(rest, key=rest.get)] += 1
    else:
        counts[min((e for e in counts if counts[e] > 1), key=rest.get)] -= 1
realized = {element: count / sites for element, count in counts.items()}
audit = {"requested_atomic_fractions": comp, "parent_site_counts": counts,
     "realized_parent_atomic_fractions": realized, "parent_sites": sites,
     "max_absolute_fraction_error": max(abs(realized[element] - comp[element]) for element in comp),
     "limitation": "16-site proxy retains at least one site per element; dilute compositions are not exact; vacancy removal changes composition again"}
output = os.environ.get("OUTPUT_DIR")
if output:
  Path(output, "neb-composition-audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print("{" + ", ".join(f"{e}: {n}" for e, n in sorted(counts.items())) + "}")
PY
)"
SPECIES=($(printf '%s\n' "${PARENT_COUNTS}" | grep -oE '[A-Z][a-z]?' ))
# Only Cr carries a moment in this survey: a Cr-free cell has no FM or AFM path.
[[ " ${SPECIES[*]} " == *" Cr "* ]] || MAGNETIC_STATES=(nonmagnetic)
# A single Cr site sits on one sublattice: no two-sublattice AFM path exists.
CR_SITES="$(printf '%s\n' "${PARENT_COUNTS}" | grep -oE 'Cr: [0-9]+' | grep -oE '[0-9]+' || echo 0)"
(( CR_SITES >= 2 )) || MAGNETIC_STATES=("${MAGNETIC_STATES[@]/antiferromagnetic}")
read -ra MAGNETIC_STATES <<< "${MAGNETIC_STATES[*]}"
CFG="${OUTPUT_DIR}/neb-config.yaml"
suffix() { case "$1" in V) echo pbe-spnl-kjpaw_psl.1.0.0.UPF ;; *) echo pbe-spn-kjpaw_psl.1.0.0.UPF ;; esac; }
{
  echo "parent: {counts: ${PARENT_COUNTS}, repeats: [2, 2, 2], seed: 2}"
  echo "defect: {mechanism: vacancy_hop, site: 0}"
  echo "images: {min_distance: 1.0, max_step: 1.0}"
  echo "magnetism:"
  echo "  elements:"
  echo "    Cr: {moment_muB: 1.0, qe_starting_magnetization: 0.1}"
  echo "qe:"
  echo "  n_images: 5"
  echo "  species: [$(IFS=,; echo "${SPECIES[*]}" | sed 's/,/, /g')]"
  echo "  pseudo_dir: ${MATSIM_PSEUDO_DIR}"
  printf '  pseudopotentials: {'
  sep=""; for e in "${SPECIES[@]}"; do printf '%s%s: %s.%s' "${sep}" "${e}" "${e}" "$(suffix "${e}")"; sep=", "; done; echo "}"
  echo "  ecutwfc_ry: 180.0"
  echo "  ecutrho_ry: 2160.0"
  echo "  occupations: smearing"
  echo "  degauss_ry: 0.010"
  echo "  conv_thr_ry: 1.0e-9"
  echo "  kpts: [3, 3, 3]"
  echo "  nspin: 1"
  # nspin is replaced per path by --magnetic-state (1 for nonmagnetic, 2 for FM and AFM).
  echo "  magnetic_treatment: NM, FM and two-sublattice AFM paths (neb prepare --magnetic-state); lowest converged path is the reference"
} > "${CFG}"
for state in "${MAGNETIC_STATES[@]}"; do
  if [[ "${DISPATCH:-0}" == 1 ]]; then
      : "${ACCOUNT:?set ACCOUNT via campaign launcher}" "${BUDGET_NODE_HOURS:?missing approved node-hour cap}"
      : "${NEB_NODES:?set neb_nodes in the signed migration approval}" \
        "${NEB_WALLTIME:?set neb_walltime in the signed migration approval}" \
        "${RELAX_NODES:?set relax_nodes in the signed migration approval}" \
        "${RELAX_WALLTIME:?set relax_walltime in the signed migration approval}"
      hours() { echo $((10#${1:0:2} * 3600 + 10#${1:3:2} * 60 + 10#${1:6:2})); }
      # Per state: one NEB plus one relaxation job per endpoint.
      requested_hours=$(( (NEB_NODES * $(hours "${NEB_WALLTIME}") + 2 * RELAX_NODES * $(hours "${RELAX_WALLTIME}")) \
                          * ${#MAGNETIC_STATES[@]} / 3600 ))
      (( requested_hours <= BUDGET_NODE_HOURS )) || {
        echo "BLOCKED: ${#MAGNETIC_STATES[@]} states reserve ${requested_hours} node-hours, exceeding signed cap ${BUDGET_NODE_HOURS}" >&2
        exit 5
      }
    if [[ "${BUDGET_RESERVED:-0}" != 1 && "${state}" == "${MAGNETIC_STATES[0]}" ]]; then
      PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents reserve \
        "${STAGE_DIR}/../campaign.yaml" --output-dir "${OUTPUT_DIR}" --scope defect_migration \
        --outside-envelope --job "defect-migration-$(date -u +%Y%m%dT%H%M%S)" \
        --node-hours "${requested_hours}"
      BUDGET_RESERVED=1
    fi
    run_dir="${NEB_ROOT}/${state}"
    mkdir -p "${run_dir}"
    for step in relax-initial relax-final neb; do
      role_arg=""; [[ "${step}" == neb ]] || role_arg=" ${step#relax-}"
      printf '%s\n' "#!/usr/bin/env bash" "set -euo pipefail" \
        "export MATSIM_AGENTS_REPO=${MATSIM_AGENTS_REPO} MATSIM_PY=${MATSIM_PY}" "source ${STAGE_DIR}/_common.sh" \
        "source ${MATSIM_AGENTS_REPO}/deployments/lux/launchers/_lux-qe-env.sh" \
        "export PYTHONPATH=${MATSIM_AGENTS_REPO}/src  # _lux-qe-env.sh unsets it; the venv copy of matsim_agents is stale" \
        "export PW_BIN=${QE_BIN_DIR:?set QE_BIN_DIR}/pw.x NEB_BIN=${QE_BIN_DIR}/neb.x RELAX_NODES=${RELAX_NODES} NEB_NODES=${NEB_NODES}" \
        "exec \"${MATSIM_PY}\" ${STAGE_DIR}/defect_migration_qe.py ${step%%-*} ${CFG} ${state} ${run_dir}${role_arg}" \
        > "${run_dir}/submit-${step}.sh"
      chmod +x "${run_dir}/submit-${step}.sh"
    done
    ai4s_job_wrap defect_migration
    relax_jobs=()
    for role in initial final; do
      relax_jobs+=("$(sbatch --parsable -A "${ACCOUNT}" -p "${PARTITION:-batch}" -N "${RELAX_NODES}" --gpus-per-node="${GPUS_PER_NODE:-8}" \
        --exclusive -t "${RELAX_WALLTIME}" -J "${SLURM_JOB_PREFIX:-walloy}-neb-relax-${state}-${role}" -o "${run_dir}/relax-${role}-%j.out" \
        ${AI4S_JOB_WRAP[@]+"${AI4S_JOB_WRAP[@]}"} "${run_dir}/submit-relax-${role}.sh")")
    done
    # The coordinator submits NEB once both endpoint summaries are accepted; queued afterok jobs held submit slots.
    printf '%q ' sbatch --parsable ${SBATCH_RESERVATION:+--reservation="${SBATCH_RESERVATION}"} -A "${ACCOUNT}" \
      -p "${PARTITION:-batch}" -N "${NEB_NODES}" --gpus-per-node="${GPUS_PER_NODE:-8}" --exclusive -t "${NEB_WALLTIME}" \
      -J "${SLURM_JOB_PREFIX:-walloy}-neb-${state}" -o "${run_dir}/neb-%j.out" \
      ${AI4S_JOB_WRAP[@]+"${AI4S_JOB_WRAP[@]}"} "${run_dir}/submit-neb.sh" > "${run_dir}/submit-neb.cmd"
    env | grep -E '^AI4S_(REPO_ROOT|STAGE_ID|TELEMETRY_ROOT|TELEMETRY)=' > "${run_dir}/submit-neb.env" || true
    for job in "${relax_jobs[@]}"; do echo "submitted job ${job} for ${state}"; done
  else
    matsim_agents neb prepare "${CFG}" --out "${NEB_ROOT}/${state}" --magnetic-state "${state}" 2>&1 \
      | tee "${OUTPUT_DIR}/logs/neb-prepare-${state}.log"
    matsim_agents neb validate "${NEB_ROOT}/${state}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-validate-${state}.log"
  fi
done
if [[ "${DISPATCH:-0}" == 1 ]]; then
  echo "submitted defect-migration NEB workflows: ${MAGNETIC_STATES[*]} under ${NEB_ROOT}"
else
  echo "defect_migration prepared: ${MAGNETIC_STATES[*]} under ${NEB_ROOT}; DISPATCH=1 requires approval"
fi
