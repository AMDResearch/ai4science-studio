from __future__ import annotations

import copy
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()


class CampaignChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        shutil.copytree(REAL / "schemas", self.tmp / "schemas")
        shutil.copytree(REAL / "sites", self.tmp / "sites")
        shutil.copytree(REAL / "campaigns", self.tmp / "campaigns")
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns" / "w-alloy-lux" / "campaign.yaml"
        self.data = yaml.safe_load(self.path.read_text())

    def codes(self, mutate) -> set[str]:
        data = copy.deepcopy(self.data)
        mutate(data)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        return {f.code for f in check_campaigns(self.tmp).errors}

    def test_repo_is_clean(self) -> None:
        self.assertEqual(check_campaigns(REAL).errors, [])

    def test_short_pin_rejected(self) -> None:
        self.assertIn("campaign-pin", self.codes(lambda d: d["engine"].update(commit="501f117")))

    def test_physics_value_rejected(self) -> None:
        self.assertIn("campaign-schema", self.codes(lambda d: d.update(qe={"ecutwfc_ry": 100})))
        self.assertIn(
            "campaign-physics-value",
            self.codes(lambda d: d["resources"]["mlip"].update(ecutwfc=100)),
        )

    def test_hardcoded_account_rejected(self) -> None:
        self.assertIn("campaign-account-hardcoded", self.codes(lambda d: d.update(account="ven136")))

    def test_unknown_site_and_binding(self) -> None:
        self.assertIn("campaign-site", self.codes(lambda d: d.update(site="nowhere")))
        self.assertIn("campaign-binding", self.codes(lambda d: d["llm"].update(default="nope")))

    def test_max_concurrent_exceeds_groups(self) -> None:
        self.assertIn(
            "campaign-resources",
            self.codes(lambda d: d["resources"]["dft"].update(max_concurrent=99)),
        )


if __name__ == "__main__":
    unittest.main()
