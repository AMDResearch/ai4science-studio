"""A7: the Lux submit wrappers take nodes/npool/walltime/partition from the launch plan, with today's literals as fallback,
and put the Slurm logs outside the repo worktree (dry runs only: nothing is submitted)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ai4s_validate import campaign_render as cr
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
LAUNCHERS = REAL / "campaigns" / "w-alloy-lux" / "deployments-lux" / "launchers"


class SubmitPlan(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        site, camp = cr.load_layers(REAL / "campaigns/w-alloy-lux/campaign.yaml", REAL)
        self.plan = cr.launch_plan(site, camp)

    def plan_file(self, *rows: dict) -> str:
        plan = json.loads(json.dumps(self.plan))
        keys = {(r["n_atoms"], r["n_kpoints"]) for r in rows}   # a test row replaces the shipped row of the same size (the 1,024-atom row is shipped)
        plan["workloads"] = [w for w in plan["workloads"] if (w["n_atoms"], w["n_kpoints"]) not in keys] + list(rows)
        f = self.tmp / "plan.json"
        f.write_text(json.dumps(plan))
        return str(f)

    def dry(self, wrapper: str, **env: str) -> str:
        e = {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp), "MATSIM_AGENTS_REPO": str(self.tmp), "KCONV_DIR": str(self.tmp / "kc"),
             "CALC_DIR": str(self.tmp / "calc")}
        e.update(env)
        r = subprocess.run([str(LAUNCHERS / wrapper)], env=e, capture_output=True, text=True, check=True)
        return " ".join(r.stdout.split())

    def row(self, **kw):
        base = {"n_atoms": 128, "n_kpoints": None, "nodes": 1, "ranks_per_node": 8, "ranks": 8, "npool": None, "walltime": None,
                "mem": None, "omp": None, "source": "test"}
        base.update(kw)
        return base

    def test_no_plan_keeps_literals_and_logs_leave_the_repo(self) -> None:
        k = self.dry("submit-qe-kconv-lux.sh")
        self.assertIn("-N 1 -t 04:00:00", k)
        self.assertNotIn(" -p ", k)
        self.assertIn(f"-o {self.tmp}/kc/slurm-logs/%x-%j.out", k)
        q = self.dry("submit-qe-1024-lux.sh")
        self.assertIn("-N 16 -t 03:00:00", q)   # the owner's 1,024-atom rule is the literal fallback too (campaign.yaml resources.dft.workloads has the row)
        self.assertIn(f"-e {self.tmp}/calc/slurm-logs/%x-%j.err", q)
        self.assertNotIn(str(REAL), re.sub(r"LUX_DIR=\S+|\S+\.sbatch", "", k + q))

    def test_log_dir_precedence(self) -> None:
        self.assertIn("-o /x/y/%x-%j.out", self.dry("submit-qe-kconv-lux.sh", LOG_DIR="/x/y", OUTPUT_DIR="/o"))
        self.assertIn("-o /o/logs/%x-%j.out", self.dry("submit-qe-kconv-lux.sh", OUTPUT_DIR="/o"))

    def test_k4_row_and_partition_from_plan(self) -> None:
        k = self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=self.plan_file(self.row(n_kpoints=4, npool=8)), MESHES="4")
        self.assertIn("-p batch -N 1 -t 04:00:00", k)
        self.assertNotIn("NPOOL=", k)   # npool == ranks is the job default

    def test_rendered_from_campaign_with_ai4s_python(self) -> None:
        k = self.dry("submit-qe-kconv-lux.sh", AI4S_PYTHON=sys.executable, PYTHONPATH=str(REAL / "tools"), MESHES="4")
        self.assertIn("-p batch -N 1", k)

    def test_row_overrides_literals_but_explicit_env_wins(self) -> None:
        plan = self.plan_file(self.row(n_kpoints=6, nodes=3, ranks=24, npool=12, walltime="02:00:00"))
        k = self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=plan, MESHES="6")
        self.assertIn("-N 3 -t 02:00:00", k)
        self.assertIn("NPOOL=12", k)
        k = self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=plan, MESHES="6", NODES="2", WALLTIME="01:00:00")
        self.assertIn("-N 2 -t 01:00:00", k)
        self.assertNotIn("NPOOL=", k)   # plan npool belongs to the plan's node count
        k = self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=plan, MESHES="6", NPOOL="6")
        self.assertNotIn("NPOOL=12", k)

    def test_no_matching_row_keeps_literals(self) -> None:
        plan = self.plan_file(self.row(n_kpoints=6, nodes=3))
        self.assertIn("-N 1 -t 04:00:00", self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=plan, MESHES="4"))
        self.assertIn("-N 1 -t 04:00:00", self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=plan))   # three meshes: no k-point key
        # the default row (n_atoms null, nodes 1) must never replace the 16 nodes of the 1,024-atom job
        self.assertIn("-p batch -N 16 -t 03:00:00", self.dry("submit-qe-1024-lux.sh", LAUNCH_PLAN=plan))

    def test_1024_row(self) -> None:
        plan = self.plan_file(self.row(n_atoms=1024, nodes=4, ranks=32, npool=4, walltime="06:00:00"))
        q = self.dry("submit-qe-1024-lux.sh", LAUNCH_PLAN=plan)
        self.assertIn("-N 4 -t 06:00:00", q)
        self.assertIn("NPOOL=4", q)

    def test_bad_plan_is_ignored(self) -> None:
        (self.tmp / "bad.json").write_text("{not json")
        self.assertIn("-N 1 -t 04:00:00", self.dry("submit-qe-kconv-lux.sh", LAUNCH_PLAN=str(self.tmp / "bad.json")))


if __name__ == "__main__":
    unittest.main()
