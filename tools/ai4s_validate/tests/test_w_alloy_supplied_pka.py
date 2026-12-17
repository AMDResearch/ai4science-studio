"""Supplied PKA spectrum (PKA_SPECTRUM_FILE): validated with the ENGINE models, staged as the pka_spectra outputs.
Skipped when matsim_agents is not importable. Plain unittest, like the other engine-model tests."""
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGES = ROOT / "campaigns" / "w-alloy-lux" / "stages"
IMPORTER = STAGES / "import_pka_spectrum.py"

try:
    importlib.import_module("matsim_agents.workflows.radiation.build_sources")
    ENGINE_OK = True
except ImportError:
    ENGINE_OK = False

COMPOSITION = {k: n / 1024 for k, n in {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}.items()}


def _entry(element, kind, rates):
    n = len(rates)
    return {
        "species": {"element": element},
        "parent": {"element": element},
        "reaction": "elastic" if kind == "displacement" else "(n,p)",
        "product_kind": kind,
        "bin_low_mev": [0.01 * i for i in range(n)],
        "bin_high_mev": [0.01 * (i + 1) for i in range(n)],
        "rates": rates,
    }


def _spectrum(composition=None, labelled=True):
    spectra = [_entry("W", "displacement", [1e-9, 2e-9]), _entry("H", "emitted_light_ion", [3e-9, 1e-9])]
    if not labelled:
        spectra[0]["product_kind"] = None
    return {
        "scenario": {
            "scenario_id": "supplied",
            "parent_alloy_id": "w-alloy",
            "composition": composition or COMPOSITION,
            "neutron_spectrum_identity": "user-supplied",
            "flux_normalization": "user",
        },
        "spectra": spectra,
        "rate_unit": "1/s",
        "rate_basis": "per_target_atom_per_s",
        "energy_unit": "MeV",
        "provenance": {"source": "user", "nuclear_data_identity": "user"},
    }


@unittest.skipUnless(ENGINE_OK, "matsim_agents not importable (set PYTHONPATH to the engine src)")
class SuppliedPkaSpectrum(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _run(self, doc):
        src, out = self.tmp / "supplied.json", self.tmp / "radiation"
        src.write_text(json.dumps(doc))
        r = subprocess.run([sys.executable, str(IMPORTER), str(src), str(out)], capture_output=True, text=True)
        return r, out

    def test_valid_spectrum_is_staged_with_matching_yield_identity(self):
        from matsim_agents.science.irradiation.contracts import PKASpectrum
        from matsim_agents.workflows.radiation.build_sources import yield_spectrum_identity

        r, out = self._run({"channel": "elastic", "spectrum": _spectrum()})  # the wrapper is accepted
        self.assertEqual(r.returncode, 0, r.stderr)
        reaction = PKASpectrum.model_validate(json.loads((out / "pka-spectrum-reaction.json").read_text()))
        cascade = json.loads((out / "pka-spectrum-cascade.json").read_text())
        self.assertEqual(cascade["channel"], "reaction_products")
        cspec = PKASpectrum.model_validate(cascade["spectrum"])
        self.assertEqual(yield_spectrum_identity(reaction), yield_spectrum_identity(cspec))
        self.assertEqual(cspec.spectra[1].rates, (0.0, 0.0))  # the emitted ion is never sampled
        notes = json.loads((out / "pka-spectrum-supplied.notes.json").read_text())
        self.assertEqual(notes["yield_spectrum_identity"], yield_spectrum_identity(reaction))

    def test_unlabelled_spectrum_is_refused(self):
        r, out = self._run(_spectrum(labelled=False))
        self.assertEqual(r.returncode, 2)
        self.assertFalse((out / "pka-spectrum-cascade.json").exists())

    def test_wrong_alloy_is_refused(self):
        r, _ = self._run(_spectrum(composition={"W": 0.5, "Fe": 0.5}))
        self.assertEqual(r.returncode, 2)
        self.assertIn("campaign alloy", r.stderr)


class SuppliedPkaWiring(unittest.TestCase):
    def test_both_stages_honour_pka_spectrum_file_before_any_binary_check(self):
        pka = (STAGES / "pka_spectra.sh").read_text()
        self.assertLess(pka.index('"${PKA_SPECTRUM_FILE:-}"'), pka.index("SPECTRA_PKA_EXECUTABLE_PATH"))
        self.assertIn("import_pka_spectrum.py", pka)
        rad = (STAGES / "radiation_inputs.sh").read_text()
        self.assertLess(rad.index('"${PKA_SPECTRUM_FILE:-}"'), rad.index('export SPECTRA_PKA_EXECUTABLE_PATH'))


if __name__ == "__main__":
    unittest.main()
