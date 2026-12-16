"""LLM key names follow the active binding (user decision 2026-12-15: Ignite direct URL with IGNITE_TOKEN, AmSC gateway with AMSC_TOKEN).

The launcher and tools/hpc/load_llm_key.sh report the key variable NAME and its length, never a value; every campaign that selects a site binding
declares the matching key as an input."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
LAUNCH = REAL / "tools" / "hpc" / "campaign_launch.sh"
LOADER = REAL / "tools" / "hpc" / "load_llm_key.sh"
SENTINEL = "sekrit-sentinel-value-0123456789"


def bindings() -> dict:
    return yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())["llm"]["bindings"]


def campaign(name: str) -> dict:
    return yaml.safe_load((REAL / "campaigns" / name / "campaign.yaml").read_text())


class Bindings(unittest.TestCase):
    def test_ignite_direct_bindings_and_the_gateway_keep_their_key_names(self) -> None:
        b = bindings()
        self.assertEqual({k: b[k]["key"]["env"] for k in ("muse-spark", "ml4", "claude-haiku-amazon", "claude-opus-amazon")},
                         {"muse-spark": "IGNITE_TOKEN", "ml4": "IGNITE_TOKEN", "claude-haiku-amazon": "AMSC_TOKEN", "claude-opus-amazon": "AMSC_TOKEN"})
        self.assertEqual(b["custom"]["key"], {"env": "MATSIM_VLLM_API_KEY", "file_env": "MATSIM_VLLM_KEY_FILE"})
        self.assertTrue(b["muse-spark"]["verified"])   # the owner confirmed on 2026-12-15 that the Ignite direct URL is reachable from compute nodes
        self.assertIn("ignite.olcf.ornl.gov", b["muse-spark"]["base_url"]["default"])
        self.assertNotIn("login1", yaml.safe_dump(b))

    def test_every_campaign_declares_the_key_inputs_of_the_bindings_it_selects(self) -> None:
        b = bindings()
        for path in sorted((REAL / "campaigns").glob("*/campaign.yaml")):
            c = yaml.safe_load(path.read_text())
            llm = c.get("llm") or {}
            flat: list = [llm.get("default"), *(llm.get("roles") or {}).values(), *(llm.get("stages") or {}).values()]
            selected = {x for item in flat for x in (item if isinstance(item, list) else [item]) if x}
            keys = {b[n]["key"]["env"] for n in selected if n in b}
            self.assertTrue(keys, path)
            self.assertLessEqual(keys, set(c.get("inputs") or {}), f"{c['name']}: inputs lack {keys - set(c.get('inputs') or {})}")
            self.assertNotIn("MATSIM_VLLM_API_KEY", c.get("inputs") or {}, c["name"])   # only the custom binding reads it


class Launcher(unittest.TestCase):
    def dry(self, name: str, **extra: str) -> subprocess.CompletedProcess:
        td = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, td, True)
        pin = campaign(name)["engine"]["commit"]
        bindir = Path(td) / "bin"
        bindir.mkdir()
        git = bindir / "git"
        git.write_text(f'#!/usr/bin/env bash\ncase "$*" in *rev-parse*) echo {pin};; esac\nexit 0\n')
        git.chmod(git.stat().st_mode | stat.S_IXUSR)
        drop = ("IGNITE_TOKEN", "AMSC_TOKEN", "MATSIM_VLLM_API_KEY", "MATSIM_VLLM_KEY_FILE", "IGNITE_TOKEN_FILE", "AMSC_TOKEN_FILE", "MATSIM_LLM_BINDING",
                "AI4S_LLM_KEY_ENV", "AI4S_LLM_KEY_FILE_ENV")
        env = {k: v for k, v in os.environ.items() if k not in drop}
        # The running interpreter is guaranteed to have jsonschema/PyYAML (it just imported them); a bare
        # "python3" from PATH is not, e.g. under CI's uv-managed venv (see test_account_default.py).
        env.update(PATH=f"{bindir}:{env['PATH']}", MATSIM_AGENTS_REPO=td, AI4S_PYTHON=os.environ.get("AI4S_PYTHON") or sys.executable, **extra)
        return subprocess.run(["bash", str(LAUNCH), str(REAL / "campaigns" / name / "campaign.yaml")], env=env, capture_output=True, text=True)

    def test_ignite_binding_reports_ignite_token_by_name_and_length_only(self) -> None:
        r = self.dry("e3-mlip-lux", IGNITE_TOKEN=SENTINEL)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"llm key: env IGNITE_TOKEN; length {len(SENTINEL)}", r.stdout)
        self.assertNotIn(SENTINEL, r.stdout + r.stderr)

    def test_missing_key_names_the_binding_variable_not_the_old_proxy_key(self) -> None:
        for name in ("e3-mlip-lux", "nb2o5-discovery"):
            r = self.dry(name)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("llm key: unset (set IGNITE_TOKEN or IGNITE_TOKEN_FILE before a real run); length 0", r.stdout)

    def test_a_key_file_is_the_binding_file_variable(self) -> None:
        td = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, td, True)
        kf = td / "k"
        kf.write_text(SENTINEL + "\n")
        r = self.dry("e3-mlip-lux", IGNITE_TOKEN_FILE=str(kf))
        self.assertIn(f"llm key: file named by IGNITE_TOKEN_FILE (becomes IGNITE_TOKEN for the stage); length {len(SENTINEL)}", r.stdout)
        self.assertNotIn(SENTINEL, r.stdout + r.stderr)

    def test_old_proxy_key_alone_is_reported_as_not_used(self) -> None:
        r = self.dry("e3-mlip-lux", MATSIM_VLLM_API_KEY=SENTINEL)
        self.assertIn("length 0", r.stdout)
        self.assertIn("the active binding reads IGNITE_TOKEN", r.stdout)
        self.assertNotIn(SENTINEL, r.stdout + r.stderr)

    def test_gateway_and_custom_bindings(self) -> None:
        r = self.dry("w-alloy-lux", AMSC_TOKEN=SENTINEL)   # llm.default claude-opus-amazon
        self.assertIn(f"llm key: env AMSC_TOKEN; length {len(SENTINEL)}", r.stdout)
        r = self.dry("e3-mlip-lux", MATSIM_LLM_BINDING="custom", MATSIM_LLM_BASE_URL="http://x/v1", MATSIM_LLM_MODEL="m", MATSIM_VLLM_API_KEY=SENTINEL)
        self.assertIn(f"llm key: env MATSIM_VLLM_API_KEY; length {len(SENTINEL)}", r.stdout)


class Loader(unittest.TestCase):
    def load(self, **extra: str) -> subprocess.CompletedProcess:
        drop = ("IGNITE_TOKEN", "AMSC_TOKEN", "MATSIM_VLLM_API_KEY", "MATSIM_VLLM_KEY_FILE", "IGNITE_TOKEN_FILE", "AMSC_TOKEN_FILE", "AI4S_LLM_KEY_ENV",
                "AI4S_LLM_KEY_FILE_ENV", "MATSIM_LLM_PROVIDER")
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env.update(extra)
        return subprocess.run(["bash", "-c", f'set -u; source "{LOADER}" || exit 3; echo "key=${{IGNITE_TOKEN:-}}|alias=${{MATSIM_VLLM_API_KEY:-}}|amsc=${{AMSC_TOKEN:-}}" | wc -c; '
                               'echo "have_ignite=$([ -n "${IGNITE_TOKEN:-}" ] && echo y || echo n) have_alias=$([ -n "${MATSIM_VLLM_API_KEY:-}" ] && echo y || echo n)"'],
                              env=env, capture_output=True, text=True)

    def test_file_backed_key_fills_the_binding_variable_and_the_engine_alias(self) -> None:
        td = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, td, True)
        kf = td / "k"
        kf.write_text(SENTINEL + "\n")
        r = self.load(AI4S_LLM_KEY_ENV="IGNITE_TOKEN", AI4S_LLM_KEY_FILE_ENV="IGNITE_TOKEN_FILE", IGNITE_TOKEN_FILE=str(kf), MATSIM_LLM_PROVIDER="vllm")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"llm key (IGNITE_TOKEN) length: {len(SENTINEL)}", r.stderr)
        self.assertIn("have_ignite=y have_alias=y", r.stdout)
        self.assertNotIn(SENTINEL, r.stdout + r.stderr)

    def test_mag_provider_gets_no_alias_and_unset_is_length_zero_under_set_u(self) -> None:
        r = self.load(AI4S_LLM_KEY_ENV="AMSC_TOKEN", AMSC_TOKEN=SENTINEL, MATSIM_LLM_PROVIDER="mag")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("llm key (AMSC_TOKEN) length: %d" % len(SENTINEL), r.stderr)
        self.assertIn("have_alias=n", r.stdout)
        r = self.load(AI4S_LLM_KEY_ENV="IGNITE_TOKEN")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("llm key (IGNITE_TOKEN) length: 0", r.stderr)

    def test_unreadable_key_file_fails_without_printing(self) -> None:
        r = self.load(AI4S_LLM_KEY_ENV="IGNITE_TOKEN", AI4S_LLM_KEY_FILE_ENV="IGNITE_TOKEN_FILE", IGNITE_TOKEN_FILE="/nonexistent/key")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IGNITE_TOKEN_FILE is not readable", r.stderr)


if __name__ == "__main__":
    unittest.main()
