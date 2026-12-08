"""Stage a user-supplied, reaction-labelled PKA spectrum as the pka_spectra outputs (no SPECTRA-PKA run).

Usage: python import_pka_spectrum.py <supplied.json> <radiation-dir>   (run with the engine on PYTHONPATH)
Accepts a bare engine PKASpectrum or the {"channel", "spectrum"} wrapper. Every entry needs a product_kind (the labels of
the engine select_products); the spectrum is validated with the engine models and must be for the campaign alloy.
Writes <radiation-dir>/pka-spectrum-reaction.json (kinetics_sources) and pka-spectrum-cascade.json (cascades, yield
identity identical to the reaction file), plus pka-spectrum-supplied.notes.json. No elastic pka-spectrum.json: the pin's
cascades use the labelled file. Exit 2: the file is not usable.
"""

import hashlib
import json
import sys
from pathlib import Path

from export_pka_spectrum import write_cascade_spectrum

CAMPAIGN_ELEMENTS = {"W", "Ta", "Cr", "V", "Hf", "Mo"}  # engine examples/fusion_bcc_1024/application.yaml


def main(supplied: str, outdir: str) -> int:
    from matsim_agents.science.irradiation.contracts import PKASpectrum
    from matsim_agents.workflows.radiation.build_sources import yield_spectrum_identity

    raw = Path(supplied).read_bytes()
    doc = json.loads(raw)
    doc = doc.get("spectrum", doc) if isinstance(doc, dict) else doc
    try:
        spectrum = PKASpectrum.model_validate(doc)
        identity = yield_spectrum_identity(spectrum)  # also refuses unlabelled entries
    except Exception as exc:
        print(f"FAIL: {supplied} is not a usable labelled PKA spectrum: {exc}", file=sys.stderr)
        return 2
    elements = set(spectrum.scenario.composition)
    if elements != CAMPAIGN_ELEMENTS:
        print(
            f"FAIL: spectrum composition {sorted(elements)} is not the campaign alloy {sorted(CAMPAIGN_ELEMENTS)}",
            file=sys.stderr,
        )
        return 2
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rdoc = json.loads(spectrum.model_dump_json())
    (out / "pka-spectrum-reaction.json").write_text(json.dumps(rdoc))
    write_cascade_spectrum(rdoc, out / "pka-spectrum-cascade.json")
    (out / "pka-spectrum-supplied.notes.json").write_text(
        json.dumps(
            {
                "source_file": str(Path(supplied).resolve()),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "yield_spectrum_identity": identity,
                "entries": len(spectrum.spectra),
                "numerical_validation": spectrum.provenance.numerical_validation.value,
                "provenance_source": spectrum.provenance.source,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"supplied PKA spectrum: {len(spectrum.spectra)} entries, yield identity {identity[:12]}, -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
