"""Telemetry config: site block (default none), campaign default, stage opt-out needs a reason, `campaign_render ... telemetry`, helper defaults."""

from __future__ import annotations

import contextlib
import copy
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate import campaign_render as cr
from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()


class Telemetry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("schemas", "sites", "campaigns"):
            shutil.copytree(REAL / d, self.tmp / d)
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns" / "w-alloy-lux" / "campaign.yaml"
        self.site_path = self.tmp / "sites" / "lux.yaml"
        self.data = yaml.safe_load(self.path.read_text())

    def stage(self, d: dict, sid: str) -> dict:
        return next(s for s in d["stages"] if s["id"] == sid)

    def codes(self, mutate, site_mutate=None) -> set[str]:
        data = copy.deepcopy(self.data)
        mutate(data)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        if site_mutate:
            site = yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())
            site_mutate(site)
            self.site_path.write_text(yaml.safe_dump(site, sort_keys=False))
        return {f.code for f in check_campaigns(self.tmp).errors}

    def rows(self, mutate=None, site_mutate=None) -> dict[str, dict]:
        self.codes(mutate or (lambda d: None), site_mutate)
        site, camp = cr.load_layers(self.path, self.tmp)
        return {r["stage"]: r for r in cr.telemetry_listing(site, camp)}

    # --- shipped state
    def test_shipped_repo_is_clean_and_only_w_alloy_lux_turns_omnistat_on(self) -> None:
        self.assertEqual(check_campaigns(REAL).errors, [])
        site = yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())
        self.assertEqual(site["telemetry"]["default"], "none")
        for p in (REAL / "campaigns").glob("*/campaign.yaml"):
            d = yaml.safe_load(p.read_text())
            self.assertEqual(d.get("telemetry"), {"default": "omnistat", "interval_s": 5} if p.parent.name == "w-alloy-lux" else None, p)
            self.assertFalse([s["id"] for s in d["stages"] if "telemetry" in s], p)

    def test_shipped_listing_is_omnistat_for_stages_that_submit_jobs(self) -> None:
        rows = self.rows()
        self.assertTrue(rows)
        for r in rows.values():
            want = "none" if r["placement"] == "login" else "omnistat"
            self.assertEqual((r["requested"], r["effective"], r["source"]), ("omnistat", want, "campaign"), r["stage"])
        self.assertEqual({rows[s]["effective"] for s in ("finetune", "finetune_ensemble", "active_learning")}, {"omnistat"})

    def test_without_a_campaign_default_everything_is_none_from_the_site(self) -> None:
        for r in self.rows(lambda d: d.pop("telemetry")).values():
            self.assertEqual((r["requested"], r["effective"], r["source"]), ("none", "none", "site"))

    # --- schema
    def test_opt_out_requires_a_reason(self) -> None:
        sid = "defect_migration"
        self.assertIn("campaign-schema", self.codes(lambda d: self.stage(d, sid).update(telemetry={"omnistat": False})))
        self.assertIn("campaign-schema", self.codes(lambda d: self.stage(d, sid).update(telemetry={"omnistat": False, "reason": ""})))
        self.assertEqual(self.codes(lambda d: self.stage(d, sid).update(telemetry={"omnistat": False, "reason": "login-node python, 2 s"})), set())
        self.assertEqual(self.codes(lambda d: self.stage(d, sid).update(telemetry={"omnistat": True, "interval_s": 1})), set())

    def test_unknown_keys_and_values_are_rejected(self) -> None:
        sid = "defect_migration"
        self.assertIn("campaign-schema", self.codes(lambda d: self.stage(d, sid).update(telemetry={"omnistat": True, "port": 1})))
        self.assertIn("campaign-schema", self.codes(lambda d: d.update(telemetry={"default": "prometheus"})))
        self.assertIn("campaign-schema", self.codes(lambda d: d.update(telemetry={"default": "none", "account": "ven136"})))
        self.assertIn("site-schema", self.codes(lambda d: None, lambda s: s["telemetry"].update(default="maybe")))
        self.assertIn("site-schema", self.codes(lambda d: None, lambda s: s["telemetry"]["placements"].update(elsewhere={"supports": []})))

    def test_stage_field_sits_after_walltime_before_needs_approval(self) -> None:
        import json
        props = list(json.loads((REAL / "schemas" / "campaign.schema.json").read_text())["properties"]["stages"]["items"]["properties"])
        self.assertEqual(props.index("telemetry"), props.index("walltime") + 1)
        self.assertEqual(props.index("needs_approval"), props.index("telemetry") + 1)

    # --- resolution: stage > campaign > site > none
    def test_resolution_order(self) -> None:
        def m(d):
            d["telemetry"] = {"default": "omnistat", "interval_s": 5}
            self.stage(d, "defect_migration")["telemetry"] = {"omnistat": False, "reason": "smoke without Omnistat"}
            self.stage(d, "active_learning")["telemetry"] = {"omnistat": True, "interval_s": 1}
        rows = self.rows(m)
        self.assertEqual((rows["defect_migration"]["requested"], rows["defect_migration"]["effective"], rows["defect_migration"]["source"], rows["defect_migration"]["reason"]),
                         ("none", "none", "stage", "smoke without Omnistat"))
        self.assertEqual((rows["active_learning"]["effective"], rows["active_learning"]["source"], rows["active_learning"]["interval_s"]), ("omnistat", "stage", 1))
        other = next(r for r in rows.values() if r["source"] == "campaign" and r["placement"] == "lux_compute")
        self.assertEqual((other["effective"], other["interval_s"]), ("omnistat", 5))

    def test_site_default_omnistat_and_login_stages_are_downgraded_with_the_placement_reason(self) -> None:
        rows = self.rows(lambda d: d.pop("telemetry"), site_mutate=lambda s: s["telemetry"].update(default="omnistat"))
        login = [r for r in rows.values() if r["placement"] == "login"]
        compute = [r for r in rows.values() if r["placement"] == "lux_compute"]
        self.assertTrue(login and compute)
        for r in login:
            self.assertEqual((r["requested"], r["effective"], r["source"]), ("omnistat", "none", "site"))
            self.assertIn("login-node", r["reason"])
        for r in compute:
            self.assertEqual((r["effective"], r["interval_s"], r["reason"]), ("omnistat", 10, None))

    def test_k8s_placement_is_declared_but_unverified(self) -> None:
        site = yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())
        k8s = site["telemetry"]["placements"]["lux_k8s"]
        self.assertEqual((k8s["supports"], k8s["verified"]), ([], False))
        self.assertIn("unverified", k8s["reason"])

    def test_cli_lists_every_stage(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cr.main([str(REAL / "campaigns/w-alloy-lux/campaign.yaml"), "telemetry"])
        self.assertEqual(rc, 0)
        camp = yaml.safe_load((REAL / "campaigns/w-alloy-lux/campaign.yaml").read_text())
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), len(camp["stages"]))
        self.assertTrue(all("source=campaign" in line for line in lines))
        self.assertEqual(sum("effective=omnistat" in line for line in lines), sum("placement=lux_compute" in line for line in lines))

    def test_render_summary_is_unaffected(self) -> None:
        base = cr.summarize(REAL / "campaigns/w-alloy-lux/campaign.yaml", {}, REAL)
        self.codes(lambda d: d.update(telemetry={"default": "omnistat"}))
        new = cr.summarize(self.path, {}, self.tmp)
        for key in ("env", "resources_plan", "allocation_nodes", "bindings"):
            self.assertEqual(base[key], new[key], key)

    # --- the helper's built-in defaults equal the site block
    def test_helper_defaults_equal_the_site_block(self) -> None:
        out = subprocess.run(["bash", "-c", f'source "{REAL}/tools/hpc/telemetry.sh"; ai4s_telemetry_defaults'], capture_output=True, text=True, check=True,
                             env={"PATH": "/usr/bin:/bin"}).stdout
        rec = dict(line.split("\t") for line in out.splitlines())
        om = yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())["telemetry"]["omnistat"]
        self.assertEqual([m["default"] for m in om["modules"]], [rec["omnistat_module"]])
        self.assertEqual([m["env"] for m in om["modules"]], ["OMNISTAT_MODULE"])
        self.assertEqual(om["modulepath"]["default"], rec["modulepath"])
        self.assertEqual((str(om["interval_s"]), str(om["query_port"]), str(om["heartbeat_every_s"])), (rec["interval_s"], rec["port"], rec["heartbeat_every_s"]))


if __name__ == "__main__":
    unittest.main()
