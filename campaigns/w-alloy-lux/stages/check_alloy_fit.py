#!/usr/bin/env python3
"""Stage-side qualification of the alloy pair-model fit. Reads alloy.json (written by the engine alloy stage,
workflows/materials_properties/alloy_stage.py:140-150; fit = PairModelFit, science/alloy_thermo/hamiltonians.py:105-115).
The model is a two-shell PAIR cluster expansion (engine PairModel, ridge fit, leave-one-out): multi-body terms are absent.
If fit.loo_rms_meV_atom exceeds the threshold (max_loo_meV_atom), the MC is flagged UNQUALIFIED. Writes alloy-qualification.json.
Usage: check_alloy_fit.py <alloy.json> [threshold_meV_atom]  (exit 0 qualified, 1 unqualified, 2 unreadable)"""
import json, pathlib, sys

MODEL = ("two-shell pair cluster expansion (engine PairModel; ridge-fit; leave-one-out validated); "
         "multi-body (triplet and higher) terms are absent")
src = pathlib.Path(sys.argv[1])
try:
    r = json.loads(src.read_text())
    loo = float(r["fit"]["loo_rms_meV_atom"])
except (OSError, KeyError, TypeError, ValueError) as e:
    print(f"alloy fit check: cannot read fit.loo_rms_meV_atom from {src}: {e}"); sys.exit(2)
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
check = (r.get("final_configuration_check") or {}).get("difference_meV_atom")
reasons = []
if loo > thr:
    reasons.append(f"LOO RMS {loo:.2f} > {thr:g} meV/atom")
if not r["fit"].get("converged", False):
    reasons.append("engine fit not converged")
if r["fit"].get("problems"):
    reasons.append("engine fit problems: " + "; ".join(r["fit"]["problems"]))
if check is not None and abs(check) > 2 * thr:
    reasons.append(f"final MC configuration differs from the MLIP by {check:.1f} meV/atom")
rep = {"model": MODEL, "loo_rms_meV_atom": loo, "threshold_meV_atom": thr, "mc_qualified": not reasons, "reasons": reasons}
(src.parent / "alloy-qualification.json").write_text(json.dumps(rep, indent=1))
print(f"model: {MODEL}")
print(f"LOO RMS {loo:.2f} meV/atom vs threshold {thr:g}: MC {'qualified (for this model class only)' if not reasons else 'UNQUALIFIED: ' + '; '.join(reasons)}")
sys.exit(1 if reasons else 0)
