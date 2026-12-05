"""Write the cascade-ready PKA spectrum (DisplacementSpectrum, channel "elastic") from validated SPECTRA-PKA output.

Usage: python export_pka_spectrum.py <spectra-pka-campaign.yaml> <out.json>   (run with the engine on PYTHONPATH)
Env:   NEUTRON_SPECTRUM_FILE  the OpenMC neutron-spectrum JSON; its SHA-256 goes into the scenario identity.
Also writes <out stem>-full.json: the UNFILTERED PKASpectrum (rate_basis per_target_atom_per_s), including the H/He
(emitted_light_ion) and transmutation-daughter entries, as input for the engine's source builder (CascadeSourceSpec).

Selection (an APPROXIMATION, written to <out>.notes.json): the SPECTRA-PKA global isotope blocks sum every channel. Only recoils
whose element is a lattice element of the alloy are kept, with parent := species (an unchanged-isotope displacement, the only form
the elastic cascade channel accepts). Transmutation daughters of other elements (Yb, Zr, Nb, ...) and H/He emitted ions are DROPPED
here; they are not simulated as lattice recoils. Recoils of an alloy element that are in truth capture products are therefore
counted as displacements. The result remains NOT_VALIDATED.
"""

import hashlib
import json
import os
import sys
from pathlib import Path


def main(campaign_yaml: str, out: str) -> int:
    from matsim_agents.backends.external.spectra_pka import adapter
    from matsim_agents.cli.external import _load

    parsed = _load(Path(campaign_yaml))
    cfg = parsed.external_tools.spectra_pka
    result = adapter.collect(cfg, parsed.campaign, adapter.run_directory(cfg, parsed.campaign))
    if result.spectrum is None:
        print(f"FAIL: no spectrum ({result.status}: {result.message})", file=sys.stderr)
        return 1
    doc = json.loads(result.spectrum.model_dump_json())
    nfile = os.environ.get("NEUTRON_SPECTRUM_FILE")
    if nfile and Path(nfile).is_file():
        sha = hashlib.sha256(Path(nfile).read_bytes()).hexdigest()
        doc["scenario"]["neutron_spectrum_identity"] = (
            f"OpenMC 3D sector spectrum {Path(nfile).name} sha256:{sha}"
        )
    Path(out).with_name(Path(out).stem + "-full.json").write_text(json.dumps(doc))
    lattice = set(doc["scenario"]["composition"])
    kept, dropped = [], {}
    for entry in doc["spectra"]:
        element = entry["species"]["element"]
        if element in lattice and element not in {"H", "He"}:
            entry["parent"] = entry["species"]
            kept.append(entry)
        else:
            dropped[element] = dropped.get(element, 0) + 1
    doc["spectra"] = kept
    Path(out).write_text(json.dumps({"channel": "elastic", "spectrum": doc}))
    Path(out + ".notes.json").write_text(
        json.dumps(
            {
                "kept_entries": len(kept),
                "dropped_entries_by_element": dropped,
                "approximation": "capture-product recoils of alloy elements are counted as displacements",
                "numerical_validation": "NOT_VALIDATED",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"pka spectrum -> {out}: kept {len(kept)}, dropped {sum(dropped.values())} ({dropped})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
