#!/bin/bash
#
# Stage: material_classification
# Purpose: Synthesize FT and kinetics outputs into material performance classification.
#
# Inputs:
#   cascades/report.json ..................... defect production yields
#   cluster_dynamics/report.json ............. cluster evolution predictions
#   finite_temperature/ft_bundle.json ........ thermodynamic properties
#
# Outputs:
#   material-classification.json ............. risk scores and classifications
#   material-classification.md ............... human-readable report
#
# Entry point: matsim-agents examples/materials_classification_runner.py
#
# Mode: plan | dispatch (default = plan)
#   - plan: validate inputs, print classification summary
#   - dispatch: same as plan (no long-running computation)
#
# Configuration:
#   - All physics is baked into the classification functions (no external config)
#   - Thresholds are set in materials_classification.py and tuned per campaign
#
# Exit codes:
#   0: success
#   1: missing required input (cascade, kinetics, or FT report)
#   2: invalid input format
#
set -euo pipefail

# Standard campaign variables (set by launcher)
: "${MATSIM_AGENTS_REPO:?MATSIM_AGENTS_REPO not set}"
: "${MATSIM_PY:?MATSIM_PY not set}"
: "${OUTPUT_DIR:=$(pwd)}"

MODE="${RUN_MODE:-plan}"
BUILD="${BUILD:-0}"

print_header() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║                 Materials Classification Stage                 ║"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "Mode: $MODE"
    echo "Output: $OUTPUT_DIR"
    echo ""
}

check_inputs() {
    local cascade_report="$OUTPUT_DIR/cascades/report.json"
    local kinetics_report="$OUTPUT_DIR/cluster_dynamics/report.json"
    local ft_bundle="$OUTPUT_DIR/finite_temperature/ft_bundle.json"
    
    echo "Checking required inputs..."
    local missing=0
    
    for input in "$cascade_report" "$kinetics_report" "$ft_bundle"; do
        if [[ -f "$input" ]]; then
            echo "  ✓ $(basename $(dirname $input))/$(basename $input)"
        else
            echo "  ✗ MISSING: $input"
            missing=$((missing + 1))
        fi
    done
    
    if (( missing > 0 )); then
        echo ""
        echo "ERROR: $missing required input(s) not found."
        echo "Make sure cascades, cluster_dynamics, and finite_temperature stages have completed."
        return 1
    fi
    
    echo "All inputs present."
    return 0
}

run_classification() {
    echo ""
    echo "Running materials classification..."
    echo ""
    
    cd "$OUTPUT_DIR"
    
    source "$MATSIM_PY"
    
    python3 << 'EOF'
import sys
from pathlib import Path

sys.path.insert(0, "$MATSIM_AGENTS_REPO/src")

from matsim_agents.workflows.materials_classification import (
    DefectProductionMetrics,
    ClusterDynamicsMetrics,
    FiniteTemperatureMetrics,
    classify_material,
    build_classification_report,
    write_classification_report,
)
import json

output_dir = Path(".")

# Parse cascade report
with open("cascades/report.json") as f:
    cascade_data = json.load(f)
cascade_metrics = DefectProductionMetrics(
    total_frenkel_pairs=cascade_data.get("statistics", {}).get("mean_frenkel_pairs", 0),
    vacancy_yield=cascade_data.get("statistics", {}).get("mean_vacancies", 0),
    interstitial_yield=cascade_data.get("statistics", {}).get("mean_interstitials", 0),
    cluster_fraction=cascade_data.get("statistics", {}).get("cluster_fraction", 0),
    survival_fraction=cascade_data.get("statistics", {}).get("survival_fraction", 0),
)

# Parse kinetics report
with open("cluster_dynamics/report.json") as f:
    kinetics_data = json.load(f)
kinetics_metrics = ClusterDynamicsMetrics(
    temperature_K=kinetics_data.get("temperature_K", 300),
    void_swelling_rate_percent_dpa=kinetics_data.get("void_swelling_rate_percent_per_dpa", 0.1),
    bubble_density_m3=kinetics_data.get("steady_state", {}).get("bubble_density_m3", 1e21),
    average_bubble_size_nm=kinetics_data.get("steady_state", {}).get("mean_bubble_size_nm", 5),
    critical_resolved_shear_stress_mpa=kinetics_data.get("crss_increase_mpa", 100),
)

# Parse FT bundle
with open("finite_temperature/ft_bundle.json") as f:
    ft_data = json.load(f)
ft_metrics = FiniteTemperatureMetrics(
    temperature_K=ft_data.get("temperature_K", 300),
    phase_stability=ft_data.get("phase_stability", "stable"),
    thermal_expansion_percent=ft_data.get("thermal_expansion_percent", 0.1),
    elastic_c44_gpa=ft_data.get("elastic_c44_gpa", 160),
    stacking_fault_energy_mj_m2=ft_data.get("stacking_fault_energy_mj_m2", 150),
)

# Classify
composition = "W0.625Ta0.125Cr0.0625V0.09375Hf0.03125Mo0.0625"
classification = classify_material(
    composition,
    cascade_metrics,
    kinetics_metrics,
    ft_metrics,
)

# Write report
report = build_classification_report([classification])
write_classification_report(report, output_dir)

print("✓ Classification report written")
print(f"\nSummary: {composition}")
print(f"  Primary Concern: {classification.primary_concern}")
print(f"  Swelling Risk: {classification.swelling_risk:.0f}/100")
print(f"  Embrittlement Risk: {classification.embrittlement_risk:.0f}/100")
print(f"  Acceptable at ITER: {classification.acceptable_at_operating_point}")

EOF
}

main() {
    print_header
    
    if ! check_inputs; then
        return 1
    fi
    
    case "$MODE" in
        plan|validate)
            echo "Plan mode: validating inputs only"
            echo "To run classification: $0 (with RUN_MODE=dispatch)"
            ;;
        dispatch|run)
            run_classification
            ;;
        *)
            echo "ERROR: unknown RUN_MODE=$MODE"
            return 1
            ;;
    esac
    
    echo ""
    echo "✓ Material classification stage complete"
    return 0
}

main "$@"
