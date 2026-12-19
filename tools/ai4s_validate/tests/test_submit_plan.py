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


class _PlanBase(unittest.TestCase):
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


class SubmitPlan(_PlanBase):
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


class SizeGuard(_PlanBase):
    """Decision C (2026-12-15): the fixed 1-node npool-8 shape is refused above 128 atoms unless a validated plan row exists
    (campaign owner's measurements: 250 atoms host out of memory, ~494 GB per rank; 432 atoms 32-bit record overflow, pw.x stops in open_buffer)."""

    def cell(self, name: str, nat: int, meshes: tuple[int, ...] = ()) -> Path:
        d = self.tmp / name
        for m in meshes or (None,):
            sub = d / (f"k{m}" if m else "")
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "pw.in").write_text(f"&system\n nat = {nat}\n/\nK_POINTS automatic\n3 3 3 0 0 0\n")
        return d

    def attempt(self, wrapper: str, **env: str) -> subprocess.CompletedProcess:
        e = {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp), "MATSIM_AGENTS_REPO": str(self.tmp), "AI4S_PYTHON": sys.executable, "PYTHONPATH": str(REAL / "tools")}
        e.update(env)
        return subprocess.run([str(LAUNCHERS / wrapper)], env=e, capture_output=True, text=True)

    def refused(self, r: subprocess.CompletedProcess, n: int) -> None:
        self.assertEqual(r.returncode, 7, r.stderr)
        self.assertNotIn("sbatch", r.stdout)
        for want in (f"REFUSED: {n}-atom cell", "250 atoms", "494 GB", "432 atoms", "32-bit", "open_buffer", "validated launch-plan row", "size-aware layout"):
            self.assertIn(want, r.stderr, want)

    def test_kconv_54_and_128_atoms_work_unchanged(self) -> None:
        for nat in (54, 128):
            r = self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell(f"c{nat}", nat, (4,))), MESHES="4")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("-p batch -N 1 -t 04:00:00", " ".join(r.stdout.split()))

    def test_kconv_250_and_432_atoms_take_their_rows_and_other_big_cells_are_refused(self) -> None:
        # the campaign's measured rows (jobs 479495, 479844): 2 nodes x 4 ranks, npool 4 and 2
        for nat, npool in ((250, 4), (432, 2)):
            r = self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell(f"c{nat}", nat, (4,))), MESHES="4")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("-N 2 ", " ".join(r.stdout.split()))
            self.assertIn(f"NPOOL={npool},RANKS_PER_NODE=4", r.stdout.replace("\\,", ","))
        # the size can also be declared: KCONV_N_ATOMS, with no prepared inputs yet; and a size between rows
        self.refused(self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.tmp / "none"), MESHES="4", KCONV_N_ATOMS="300"), 300)
        self.refused(self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell("c200", 200, (4,))), MESHES="4"), 200)
        # no plan at all (no AI4S_PYTHON, no LAUNCH_PLAN) is not a way around it
        r = subprocess.run([str(LAUNCHERS / "submit-qe-kconv-lux.sh")], capture_output=True, text=True,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.tmp), "MATSIM_AGENTS_REPO": str(self.tmp), "KCONV_DIR": str(self.cell("c432b", 432, (4,))), "MESHES": "4"})
        self.refused(r, 432)

    def test_kconv_explicit_one_node_does_not_bypass_a_row_above_128(self) -> None:
        plan = self.plan_file(self.row(n_atoms=250, nodes=4, ranks=32, npool=4, walltime="02:00:00"))
        k = self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell("c250", 250, (4,))), MESHES="4", LAUNCH_PLAN=plan)
        self.assertEqual(k.returncode, 0, k.stderr)   # a validated multi-node row works
        self.assertIn("-N 4 -t 02:00:00", " ".join(k.stdout.split()))
        self.refused(self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell("c250", 250, (4,))), MESHES="4", LAUNCH_PLAN=plan, NODES="1"), 250)
        self.refused(self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell("c500", 500, (4,))), MESHES="4", LAUNCH_PLAN=plan), 500)   # 500 has no row
        self.refused(self.attempt("submit-qe-kconv-lux.sh", KCONV_DIR=str(self.cell("c250", 250, (4,))), MESHES="4", NODES="1"), 250)   # nor with the campaign's row

    def test_1024_atoms_work_through_its_row_and_other_big_cells_are_refused(self) -> None:
        for env in ({"AI4S_PYTHON": sys.executable}, {"AI4S_PYTHON": ""}):   # with the plan rendered, and with the wrapper literals alone
            r = self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.cell("p1024", 1024)), **env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("-N 16 -t 03:00:00", " ".join(r.stdout.split()))
        r = self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.tmp / "nodir"))   # no input yet: default size 1024
        self.assertEqual(r.returncode, 0, r.stderr)
        for nat in (300, 500):
            self.refused(self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.cell(f"p{nat}", nat))), nat)
        self.refused(self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.tmp / "nodir"), CALC_N_ATOMS="300"), 300)
        r = self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.cell("p432", 432)))   # the measured 432-atom row
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("NPOOL=2,RANKS_PER_NODE=4", r.stdout.replace("\\,", ","))
        self.refused(self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.cell("p432", 432)), AI4S_PYTHON=""), 432)   # no plan: no row
        self.refused(self.attempt("submit-qe-1024-lux.sh", CALC_DIR=str(self.cell("p1024", 1024)), NODES="1"), 1024)   # the 1-node shape at any size above 128


if __name__ == "__main__":
    unittest.main()
