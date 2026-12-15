"""AG: inert stage-level / campaign-level `agents:` hooks (declared in AI4Science Studio; no agent is implemented)."""

from __future__ import annotations

import contextlib
import copy
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate import campaign_render as cr
from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()


class Agents(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("schemas", "sites", "campaigns"):
            shutil.copytree(REAL / d, self.tmp / d)
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns" / "w-alloy-lux" / "campaign.yaml"
        self.data = yaml.safe_load(self.path.read_text())

    def stage(self, d: dict, sid: str) -> dict:
        return next(s for s in d["stages"] if s["id"] == sid)

    def codes(self, mutate) -> set[str]:
        data = copy.deepcopy(self.data)
        mutate(data)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        return {f.code for f in check_campaigns(self.tmp).errors}

    def test_shipped_declarations_are_inert_read_only_monitors(self) -> None:
        declared = {}
        for p in (REAL / "campaigns").glob("*/campaign.yaml"):
            d = yaml.safe_load(p.read_text())
            self.assertFalse([s for s in d["stages"] if "agents" in s], p)  # stage-level hooks stay out of the stage objects (Max edits those)
            declared[d["name"]] = d.get("agents") or []
        self.assertEqual({n for n, a in declared.items() if a}, {"w-alloy-lux"})
        for a in declared["w-alloy-lux"]:
            self.assertEqual((a["kind"], a["authority"], a.get("placement")), ("monitor", "read-only", "login"), a["name"])
            self.assertNotIn("settings", a)

    def test_valid_declarations(self) -> None:
        def m(d):
            self.stage(d, "defect_migration")["agents"] = [
                {"name": "kconv-watch", "kind": "monitor", "settings": {"poll_seconds": 300, "expect": ["JOB DONE"]}},
                {"name": "pair-opt", "kind": "optimizer", "scope": "group", "targets": ["active_learning"]},
            ]
            d["agents"] = [
                {"name": "env-guard", "kind": "infra"},
                {"name": "chain-watch", "kind": "monitor", "scope": "group", "targets": ["defect_migration", "active_learning"]},
            ]

        self.assertEqual(self.codes(m), set())

    def test_five_types_alias_and_descriptive_fields(self) -> None:
        def attach(agent):
            return lambda d: self.stage(d, "offline_checks").update(agents=[agent])

        for kind in ("monitor", "infra", "optimizer", "science", "helper"):
            self.assertEqual(self.codes(attach({"name": "a", "kind": kind, "intent": "do a thing", "authority": "read-only", "placement": "login"})), set(), kind)
        self.assertEqual(self.codes(attach({"name": "a", "kind": "optimize"})), set())  # deprecated alias still validates
        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "monitor", "authority": "root"})))
        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "monitor", "placement": "ignite"})))  # Ignite is a dependency, not a placement
        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "monitor", "intent": "two\nlines"})))
        _site, camp = cr.load_layers(self.path, self.tmp)
        self.codes(lambda d: self.stage(d, "offline_checks").update(agents=[{"name": "o", "kind": "optimize", "intent": "tune it", "authority": "may-submit"}]))
        _site, camp = cr.load_layers(self.path, self.tmp)
        row = next(r for r in cr.agents_listing(camp) if r["name"] == "o")
        self.assertEqual((row["kind"], row["intent"], row["authority"], row["placement"]), ("optimizer", "tune it", "may-submit", "login"))

    def test_unknown_kind_scope_and_extra_keys(self) -> None:
        def attach(agent):
            return lambda d: self.stage(d, "offline_checks").update(agents=[agent])

        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "llm"})))
        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "monitor", "scope": "galaxy"})))
        self.assertIn("campaign-schema", self.codes(attach({"name": "a", "kind": "monitor", "model": "x"})))
        self.assertIn("campaign-schema", self.codes(attach({"kind": "monitor"})))

    def test_targets_must_resolve_and_match_scope(self) -> None:
        def at(agent, level="stage"):
            def m(d):
                if level == "stage":
                    self.stage(d, "offline_checks")["agents"] = [agent]
                else:
                    d["agents"] = [agent]

            return m

        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "scope": "group", "targets": ["nope"]})))
        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "scope": "group"})))
        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "targets": ["generate_inputs"]})))
        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "scope": "campaign"})))
        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "scope": "stage"}, "campaign")))
        self.assertIn("campaign-agent", self.codes(at({"name": "a", "kind": "monitor", "scope": "group", "targets": ["x_y"]}, "campaign")))

    def test_old_object_form_of_agents_names_execution_policy(self) -> None:
        """Max's old layout (top-level `agents:` mapping of driver settings) fails loudly and points at `execution_policy`."""
        def m(d):
            d["agents"] = {"admission": {"max_jobs": 150}, "max_resubmits": 2}

        data = copy.deepcopy(self.data)
        m(data)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        msgs = [f.message for f in check_campaigns(self.tmp).errors if f.code == "campaign-schema"]
        self.assertTrue(any("execution_policy" in x and x.startswith("agents:") for x in msgs), msgs)
        from campaign_agents import graph
        with self.assertRaisesRegex(ValueError, "execution_policy"):
            graph.load(self.path)

    def test_duplicate_names_rejected(self) -> None:
        def m(d):
            self.stage(d, "offline_checks")["agents"] = [{"name": "a", "kind": "monitor"}, {"name": "a", "kind": "infra"}]

        self.assertIn("campaign-agent", self.codes(m))

    def test_physics_keys_rejected_inside_settings(self) -> None:
        def m(d):
            self.stage(d, "offline_checks")["agents"] = [{"name": "a", "kind": "optimizer", "settings": {"tune": {"ecutwfc_ry": 120}}}]

        got = self.codes(m)
        self.assertIn("campaign-agent-settings", got)
        self.assertIn("campaign-physics-value", got)  # the generic scan fires too

    def test_listing_resolves_scopes_and_nothing_else_consumes_it(self) -> None:
        def m(d):
            self.stage(d, "defect_migration")["agents"] = [{"name": "w", "kind": "monitor", "settings": {"b": 1, "a": 2}}]
            d["agents"] = [{"name": "all", "kind": "infra"}, {"name": "pair", "kind": "optimizer", "scope": "group", "targets": ["defect_migration", "active_learning"]}]

        self.codes(m)
        _site, camp = cr.load_layers(self.path, self.tmp)
        rows = {r["name"]: r for r in cr.agents_listing(camp)}
        self.assertEqual(rows["w"]["stages"], ["defect_migration"])
        self.assertEqual(rows["w"]["settings_keys"], ["a", "b"])
        self.assertEqual(rows["all"]["stages"], [s["id"] for s in camp["stages"]])
        self.assertEqual(rows["pair"]["stages"], ["defect_migration", "active_learning"])
        # renders and env are unaffected by the hooks
        base = cr.summarize(REAL / "campaigns/w-alloy-lux/campaign.yaml", {}, REAL)
        new = cr.summarize(self.path, {}, self.tmp)
        for key in ("env", "resources_plan", "allocation_nodes", "bindings"):
            self.assertEqual(base[key], new[key], key)

    def test_cli_lists_declared_agents_for_shipped_campaign(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cr.main([str(REAL / "campaigns/w-alloy-lux/campaign.yaml"), "agents"])
        self.assertEqual(rc, 0)
        self.assertIn("dft-watch", buf.getvalue())
        self.assertIn("kind=monitor", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
