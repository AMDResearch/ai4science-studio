"""Write the cascade-ready PKA spectrum (DisplacementSpectrum, channel "elastic") from validated SPECTRA-PKA output.

Usage: python export_pka_spectrum.py <spectra-pka-campaign.yaml> <out.json>   (run with the engine on PYTHONPATH)
Env:   NEUTRON_SPECTRUM_FILE  overrides the campaign's flux.spectrum_file; that file's SHA-256 goes into the scenario identity.
Also writes <out stem>-full.json: the UNFILTERED global-block PKASpectrum (no reaction/product_kind labels), and
<out stem>-reaction.json: the LABELLED PKASpectrum from the engine's select_products (reaction, parent, product_kind:
displacement / transmutation_daughter / emitted_light_ion; marginal distributions, not correlated events). The labelled
file is the input for the engine's CascadeSourceSpec and build-sources. Re/Os are not in it: they arise from decay after
(n,gamma) on W (activation/depletion), not from PKA recoils. And <out stem>-cascade.json: the labelled spectrum as a
DisplacementSpectrum (reaction_products) with the non-yield rates zeroed (write_cascade_spectrum), the cascade input on
engines with `kinetics write-yields`.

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


def write_cascade_spectrum(rdoc: dict, path: Path) -> None:
    """The labelled spectrum as the cascades sample it: channel reaction_products, every entry kept in place (yield bins
    index positions), and the rates of the entries build-sources does not route to the yield lookup (emitted light ions,
    non-host transmutation daughters: one atom per event there, their recoil damage unused) set to zero, so they are
    never sampled and need no emission offset. Same rule as the engine build_sources._subset / is_yield_entry; the
    engine's yield_spectrum_identity is therefore the same for this file and for -reaction.json (engine
    #150; at older engines the zero-rate entries still demand an emission offset)."""
    doc = json.loads(json.dumps(rdoc))
    host = set(doc["scenario"]["composition"])
    zeroed: dict[str, int] = {}
    for entry in doc["spectra"]:
        kind, element = entry.get("product_kind"), entry["species"]["element"]
        if kind == "displacement" or (kind == "transmutation_daughter" and element in host):
            continue
        entry["rates"] = [0.0] * len(entry["rates"])
        zeroed[f"{kind}:{element}"] = zeroed.get(f"{kind}:{element}", 0) + 1
    path.write_text(json.dumps({"channel": "reaction_products", "spectrum": doc}))
    print(f"cascade spectrum -> {path}: {len(doc['spectra'])} entries, rates zeroed for {zeroed or 'none'}")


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
    nfile = os.environ.get("NEUTRON_SPECTRUM_FILE") or parsed.campaign.flux.spectrum_file
    if nfile and Path(nfile).is_file():
        sha = hashlib.sha256(Path(nfile).read_bytes()).hexdigest()
        kind = "3D sector" if "demo-sector" in str(nfile) else ("1D slab" if "openmc-spectrum" in str(nfile) else "supplied")
        doc["scenario"]["neutron_spectrum_identity"] = (
            f"OpenMC {kind} spectrum {Path(nfile).name} sha256:{sha}"
        )
    Path(out).with_name(Path(out).stem + "-full.json").write_text(json.dumps(doc))
    from matsim_agents.backends.external.spectra_pka.parser import parse_output_file
    from matsim_agents.backends.external.spectra_pka.reaction_channels import select_products

    run_dir = adapter.run_directory(cfg, parsed.campaign)
    stub = parsed.campaign.results_stub
    raw = parse_output_file(run_dir / f"{stub}.out", run_dir / f"{stub}.indexes")
    selection = select_products(raw, parsed.campaign)
    rdoc = json.loads(
        selection.to_spectrum(result.spectrum.scenario, result.spectrum.provenance).model_dump_json()
    )
    rdoc["scenario"]["neutron_spectrum_identity"] = doc["scenario"]["neutron_spectrum_identity"]
    Path(out).with_name(Path(out).stem + "-reaction.json").write_text(json.dumps(rdoc))
    print(f"reaction-labelled spectrum: {len(selection.selected)} blocks, {len(selection.excluded)} excluded")
    write_cascade_spectrum(rdoc, Path(out).with_name(Path(out).stem + "-cascade.json"))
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
