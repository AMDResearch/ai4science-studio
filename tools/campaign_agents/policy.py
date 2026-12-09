"""Exit-code policy of the stage scripts and the stage states the coordinator records."""
from __future__ import annotations

# Exit codes used by campaigns/w-alloy-lux/stages/*.sh and tools/hpc/campaign_launch.sh.
EXIT_STATES = {
    0: "done",
    1: "failed",
    2: "failed",              # input refused / overwrite refused
    3: "blocked_upstream",    # an upstream output does not exist yet
    4: "blocked_model",       # weights not configured / DFT-gated stage refused by the launcher
    5: "blocked_decision",    # open campaign decision or missing environment
    6: "blocked_engine",      # engine checkout lacks the subcommand
    7: "blocked_pin",         # engine (or HydraGNN) checkout not at the pin
    8: "blocked_qualification",
    9: "blocked_input",       # magnetic moment missing
    75: "awaiting_approval",  # QE checkpoint: another segment job is needed
}
# Re-tried on the next tick without anyone's action: the missing piece is produced by another stage.
RETRY_STATES = {"blocked_upstream", "blocked_qualification", "submitted", "running", "waiting_budget",
                "waiting_capacity", "waiting_shared", "waiting_operations"}
# Stop and report: a person has to act.
HALT_STATES = {"failed", "blocked_model", "blocked_decision", "blocked_engine", "blocked_pin", "blocked_input"}
TERMINAL_OK = {"done", "planned", "skipped"}


def state_for(exit_code: int, *, mode: str, optional: bool) -> str:
    state = EXIT_STATES.get(exit_code, "failed")
    if state == "done" and mode == "plan":
        return "planned"
    if optional and state in {"blocked_decision", "blocked_upstream"}:
        return "skipped"
    return state


# Keys an agent may never propose, in any stage. conv_thr is fixed at 1e-9 (owner, 2026-12-08); the AL threshold
# AL_MIN_UNC is fixed at 0.02 eV/A (owner, 2026-12-08).
FORBIDDEN_KEYS = frozenset(
    {
        "conv_thr", "conv_thr_ry", "ecutwfc", "ecutrho", "ecutwfc_ry", "ecutrho_ry", "kpts", "k_points",
        "degauss", "degauss_ry", "smearing", "occupations", "functional", "input_dft", "pseudopotentials",
        "starting_magnetization", "nspin", "hubbard_u_ev", "al_min_unc", "min_uncertainty_ev_per_a",
    }
)


def check_proposal_keys(keys, allowed) -> list[str]:
    """Return why a proposal is rejected (empty when it is acceptable)."""
    problems = []
    for key in keys:
        low = key.lower()
        if low in FORBIDDEN_KEYS:
            problems.append(f"{key} is a fixed physics or campaign setting")
        elif key not in allowed:
            problems.append(f"{key} is not in the allowed search space")
    return problems
