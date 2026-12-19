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
        row, k4, t250, t432, big = plan["workloads"]   # default row, the 128-atom k4 row (1 node, npool 8; A7), the measured 250/432-atom rows, the 1,024-atom row (Max's owner rule)
        self.assertIsNone(row["n_atoms"])
        self.assertEqual((row["nodes"], row["ranks"], row["npool"], row["walltime"], row["mem"]), (1, 8, None, None, None))
        self.assertEqual((k4["n_atoms"], k4["n_kpoints"], k4["nodes"], k4["npool"], k4["walltime"]), (128, 4, 1, 8, None))
        self.assertEqual((big["n_atoms"], big["n_kpoints"], big["nodes"], big["ranks"], big["npool"], big["walltime"]), (1024, None, 16, 128, 4, "03:00:00"))
        # 250/432 atoms: 2 nodes x 4 ranks (host RAM), the shapes of jobs 479495 and 479844
        self.assertEqual((t250["n_atoms"], t250["nodes"], t250["ranks_per_node"], t250["ranks"], t250["npool"]), (250, 2, 4, 8, 4))
        self.assertEqual((t432["n_atoms"], t432["nodes"], t432["ranks_per_node"], t432["ranks"], t432["npool"]), (432, 2, 4, 8, 2))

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
        # a size up to the fixed-shape limit without a row falls back to the default (1-node) row; above it nothing is inherited (Decision C, 2026-12-15)
        self.assertIsNone(cr.lookup_workload(plan, 54)["n_atoms"])
        with self.assertRaises(cr.UnvalidatedShapeError):
            cr.lookup_workload(plan, 500)
        # n_atoms-only lookup of a row that has a k-point key does not match it: 1,024 atoms without that k-point key is refused, not defaulted
        with self.assertRaises(cr.UnvalidatedShapeError):
            cr.lookup_workload(plan, 1024)

    def test_size_guard_refuses_the_fixed_one_node_shape_above_128_atoms(self) -> None:
        """54 and 128 atoms keep the 1-node shape; 250 and 432 are refused with both limits named; 1,024 atoms works through its row."""
        site, camp = cr.load_layers(REAL / "campaigns/w-alloy-lux/campaign.yaml", REAL)
        plan = cr.launch_plan(site, camp)
        self.assertEqual(plan["fixed_shape_max_atoms"], cr.FIXED_SHAPE_MAX_ATOMS)
        self.assertEqual(cr.FIXED_SHAPE_MAX_ATOMS, 128)
        self.assertEqual((cr.lookup_workload(plan, 54)["nodes"], cr.lookup_workload(plan, 54)["ranks"]), (1, 8))
        k4 = cr.lookup_workload(plan, 128, 4)
        self.assertEqual((k4["nodes"], k4["npool"]), (1, 8))
        self.assertEqual((cr.lookup_workload(plan, 128, 6)["nodes"], cr.lookup_workload(plan, 128)["n_atoms"]), (1, None))   # default row, size <= 128
        big = cr.lookup_workload(plan, 1024)
        self.assertEqual((big["nodes"], big["npool"], big["walltime"]), (16, 4, "03:00:00"))
        self.assertEqual(cr.lookup_workload(plan, 250)["npool"], 4)
        self.assertEqual(cr.lookup_workload(plan, 432)["npool"], 2)
        for n in (129, 200, 300, 500):
            with self.assertRaises(cr.UnvalidatedShapeError) as cm:
                cr.lookup_workload(plan, n)
            msg = str(cm.exception)
            for want in (f"{n}-atom", "250 atoms", "494 GB", "432 atoms", "32-bit record", "open_buffer", "validated launch-plan row", "size-aware layout"):
                self.assertIn(want, msg, (n, want))

    def test_a_validated_row_above_128_atoms_is_used_and_a_one_node_row_is_not(self) -> None:
        def m(d):
            d["resources"]["dft"]["workloads"] += [{"n_atoms": 300, "nodes": 4, "npool": 4, "walltime": "02:00:00"}]

        plan = self.plan(m)
        self.assertEqual(self.codes(m), set())
        self.assertEqual((cr.lookup_workload(plan, 300)["nodes"], cr.lookup_workload(plan, 300)["npool"]), (4, 4))
        with self.assertRaises(cr.UnvalidatedShapeError):
            cr.lookup_workload(plan, 350)   # between/above rows: still refused

        def one_node(d):
            d["resources"]["dft"]["workloads"] += [{"n_atoms": 300, "nodes": 1, "npool": 8}]

        self.assertIn("campaign-resources", self.codes(one_node))   # make check rejects a 1-node row above 128 atoms
        plan = self.plan(one_node)
        with self.assertRaises(cr.UnvalidatedShapeError):
            cr.lookup_workload(plan, 300)

        def too_many_ranks(d):
            d["resources"]["dft"]["workloads"][1]["ranks_per_node"] = 9

        self.assertIn("campaign-resources", self.codes(too_many_ranks))

    def test_shell_limit_equals_the_python_limit(self) -> None:
        text = (REAL / "campaigns/w-alloy-lux/deployments-lux/setup/lux-launch-plan.sh").read_text()
        self.assertIn(f"LUX_FIXED_SHAPE_MAX_ATOMS={cr.FIXED_SHAPE_MAX_ATOMS}\n", text)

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
