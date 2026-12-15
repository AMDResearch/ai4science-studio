"""A1: optional resources.dft.{npool,walltime,mem,workloads} and the `launch-plan` render (nothing consumes it yet)."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate import campaign_render as cr
from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()


class LaunchPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("schemas", "sites", "campaigns"):
            shutil.copytree(REAL / d, self.tmp / d)
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns" / "w-alloy-lux" / "campaign.yaml"
        self.data = yaml.safe_load(self.path.read_text())

    def write(self, mutate) -> dict:
        data = copy.deepcopy(self.data)
        mutate(data)
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        return data

    def codes(self, mutate) -> set[str]:
        self.write(mutate)
        return {f.code for f in check_campaigns(self.tmp).errors}

    def plan(self, mutate) -> dict:
        self.write(mutate)
        site, camp = cr.load_layers(self.path, self.tmp)
        return cr.launch_plan(site, camp)

    def test_shipped_campaigns_still_clean_and_plan_is_all_null_defaults(self) -> None:
        self.assertEqual(check_campaigns(REAL).errors, [])
        site, camp = cr.load_layers(REAL / "campaigns/w-alloy-lux/campaign.yaml", REAL)
        plan = cr.launch_plan(site, camp)
        self.assertEqual(plan["schema"], cr.LAUNCH_PLAN_SCHEMA)
        self.assertEqual(plan["partition"], "batch")
        row, k4, big = plan["workloads"]   # default row + the declared 128-atom k4 row (1 node, npool 8; A7) + the 1,024-atom row (16 nodes, npool 4, 03:00:00; Max's owner rule)
        self.assertIsNone(row["n_atoms"])
        self.assertEqual((row["nodes"], row["ranks"], row["npool"], row["walltime"], row["mem"]), (1, 8, None, None, None))
        self.assertEqual((k4["n_atoms"], k4["n_kpoints"], k4["nodes"], k4["npool"], k4["walltime"]), (128, 4, 1, 8, None))
        self.assertEqual((big["n_atoms"], big["n_kpoints"], big["nodes"], big["ranks"], big["npool"], big["walltime"]), (1024, None, 16, 128, 4, "03:00:00"))

    def test_new_fields_validate_and_ladder_is_keyed_by_workload(self) -> None:
        def m(d):
            d["resources"]["dft"].update(
                npool=8, walltime="04:00:00", mem="0", threads_per_rank=16,
                workloads=[
                    {"n_atoms": 1024, "n_kpoints": 4, "nodes": 8, "npool": 4, "walltime": "12:00:00"},
                    {"n_atoms": 128, "n_kpoints": 4},
                    {"n_atoms": 128, "n_kpoints": 6, "nodes": 3, "npool": 6, "walltime": "03:00:00"},
                ],
            )

        self.assertEqual(self.codes(m), set())
        plan = self.plan(m)
        keys = [(r["n_atoms"], r["n_kpoints"]) for r in plan["workloads"]]
        self.assertEqual(keys, [(None, None), (128, 4), (128, 6), (1024, 4)])
        k4 = cr.lookup_workload(plan, 128, 4)
        self.assertEqual((k4["nodes"], k4["ranks"], k4["npool"], k4["walltime"], k4["omp"]), (1, 8, 8, "04:00:00", 16))
        k6 = cr.lookup_workload(plan, 128, 6)
        self.assertEqual((k6["nodes"], k6["ranks"], k6["npool"], k6["walltime"]), (3, 24, 6, "03:00:00"))
        big = cr.lookup_workload(plan, 1024, 4)
        self.assertEqual((big["nodes"], big["ranks"], big["npool"], big["walltime"], big["mem"]), (8, 64, 4, "12:00:00", "0"))
        # unknown size falls back to the default row
        self.assertIsNone(cr.lookup_workload(plan, 500)["n_atoms"])
        # n_atoms-only lookup of a row that has a k-point key does not match it
        self.assertIsNone(cr.lookup_workload(plan, 1024)["n_atoms"])

    def test_bad_values_rejected(self) -> None:
        self.assertIn("campaign-schema", self.codes(lambda d: d["resources"]["dft"].update(npool=0)))
        self.assertIn("campaign-schema", self.codes(lambda d: d["resources"]["dft"].update(walltime="4h")))
        self.assertIn("campaign-schema", self.codes(lambda d: d["resources"]["dft"].update(mem="lots")))
        self.assertIn("campaign-schema", self.codes(lambda d: d["resources"]["dft"].update(workloads=[{"nodes": 2}])))
        self.assertIn("campaign-schema", self.codes(lambda d: d["resources"]["dft"].update(workloads=[{"n_atoms": 8, "ecutwfc_ry": 1}])))

    def test_npool_must_divide_ranks_and_workloads_unique(self) -> None:
        self.assertIn("campaign-resources", self.codes(lambda d: d["resources"]["dft"].update(npool=3)))
        self.assertIn(
            "campaign-resources",
            self.codes(lambda d: d["resources"]["dft"].update(workloads=[{"n_atoms": 128, "nodes": 3, "npool": 16}])),
        )
        self.assertIn(
            "campaign-resources",
            self.codes(lambda d: d["resources"]["dft"].update(workloads=[{"n_atoms": 128, "n_kpoints": 4}, {"n_atoms": 128, "n_kpoints": 4}])),
        )

    def test_new_fields_do_not_change_existing_renders(self) -> None:
        base = cr.summarize(REAL / "campaigns/w-alloy-lux/campaign.yaml", {}, REAL)
        self.write(lambda d: d["resources"]["dft"].update(npool=8, walltime="04:00:00", mem="0", workloads=[{"n_atoms": 128}]))
        new = cr.summarize(self.path, {}, self.tmp)
        self.assertEqual(base["resources_plan"], new["resources_plan"])
        self.assertEqual(base["env"], new["env"])
        self.assertEqual(base["allocation_nodes"], new["allocation_nodes"])

    def test_cli_writes_artifact(self) -> None:
        out = self.tmp / "launch-plan.json"
        rc = cr.main([str(REAL / "campaigns/w-alloy-lux/campaign.yaml"), "launch-plan", "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.read_text())["campaign"], "w-alloy-lux")


if __name__ == "__main__":
    unittest.main()
