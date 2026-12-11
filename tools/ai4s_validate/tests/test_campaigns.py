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

    def test_mlip_stage_needs_gpus(self) -> None:
        def drop(d):
            d["resources"].pop("mlip")

        self.assertIn("campaign-uses", self.codes(drop))

    def test_dft_stage_must_be_gated(self) -> None:
        def m(d):
            for s in d["stages"]:
                if s["id"] == "defect_migration":
                    s.pop("requires_flag")

        self.assertIn("campaign-uses", self.codes(m))

    def test_sharing_must_be_explicit_when_dft_enabled(self) -> None:
        def m(d):
            d["resources"]["dft"]["enabled"] = True
            d["resources"]["mlip"].pop("shares_nodes_with")

        self.assertIn("campaign-resources", self.codes(m))

    def test_uses_required(self) -> None:
        self.assertIn("campaign-schema", self.codes(lambda d: d["stages"][0].pop("uses")))

    def test_train_stage_needs_train_pool(self) -> None:
        def m(d):
            d["resources"].pop("train")
            d["resources"]["mlip"]["shares_nodes_with"] = ["dft"]

        self.assertIn("campaign-uses", self.codes(m))

    def test_train_sharing_must_be_explicit_and_mutual(self) -> None:
        self.assertIn(
            "campaign-resources", self.codes(lambda d: d["resources"]["train"].pop("shares_nodes_with"))
        )
        self.assertIn(
            "campaign-resources",
            self.codes(lambda d: d["resources"]["mlip"].update(shares_nodes_with=["dft"])),
        )

    def test_shared_node_gpu_total(self) -> None:
        self.assertIn("campaign-resources", self.codes(lambda d: d["resources"]["mlip"].update(gpus=8)))

    def test_train_renders_to_training_pool(self) -> None:
        from ai4s_validate.campaign_render import summarize

        # With DFT off the training pool shares only with mlip (with DFT on it also shares with dft).
        self.codes(lambda d: d["resources"]["dft"].update(enabled=False))
        pools = summarize(self.path, {}, self.tmp)["resources_plan"]["resources"]["pools"]
        self.assertEqual(pools["training"], {"nodes": 1, "devices": 1, "share_with": ["mlip"]})
        self.assertEqual(pools["mlip"]["share_with"], ["training"])
        self.assertNotIn("dft", pools)

    def test_dft_on_renders_dft_pool_and_needs_mlip_overlay(self) -> None:
        from ai4s_validate.campaign_render import summarize

        self.codes(lambda d: None)  # shipped campaign: resources.dft.enabled is true (2026-12-04 decision)
        info = summarize(self.path, {"HOME": "/h"}, self.tmp)
        self.assertIn("dft", info["resources_plan"]["resources"]["pools"])
        # active_learning uses mlip once DFT is on, but declares mlip_backend: hydragnn, so the mace overlay is skipped
        self.assertFalse(info["container"]["overlays"]["mace"]["needed"])
        self.codes(lambda d: [st.pop("mlip_backend", None) for st in d["stages"]])
        info = summarize(self.path, {"HOME": "/h"}, self.tmp)
        self.assertTrue(info["container"]["overlays"]["mace"]["needed"])  # a stage without mlip_backend needs it

    def test_overlay_not_needed_without_mlip_stage(self) -> None:
        from ai4s_validate.campaign_render import summarize

        self.codes(lambda d: d["resources"]["dft"].update(enabled=False))
        info = summarize(self.path, {"HOME": "/h"}, self.tmp)["container"]
        self.assertFalse(info["overlays"]["mace"]["needed"])
        self.assertTrue(info["sif"].endswith("pytorch_rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0.sif"))

    def test_sif_default_prefers_site_root_then_home(self) -> None:
        from ai4s_validate.campaign_render import expand

        text = "${AI4S_IMAGE_CACHE:-${MATSIM_SITE_ROOT:-${HOME}/.cache/ai4s}/images}/x.sif"
        self.assertEqual(expand(text, {"HOME": "/h"})[0], "/h/.cache/ai4s/images/x.sif")
        self.assertEqual(expand(text, {"HOME": "/h", "MATSIM_SITE_ROOT": "/r"})[0], "/r/images/x.sif")
        self.assertEqual(expand(text, {"HOME": "/h", "AI4S_IMAGE_CACHE": "/c"})[0], "/c/x.sif")

    def _summary(self, env: dict[str, str]):
        from ai4s_validate.campaign_render import summarize

        self.codes(lambda d: None)
        return summarize(self.path, {"HOME": "/h", **env}, self.tmp)

    def test_default_binding_is_campaign_default(self) -> None:
        s = self._summary({})
        self.assertEqual(s["default_binding"], "claude-opus-amazon")
        self.assertEqual(s["env"]["MATSIM_LLM_PROVIDER"]["value"], "mag")
        self.assertEqual(s["env"]["MATSIM_LLM_MODEL"]["value"], "claude-opus-5-5@amazon")
        self.assertEqual(s["env"]["MATSIM_MAG_BASE_URL"]["value"], "https://mag.genesis.americansciencecloud.org/v1")

    def test_env_selects_custom_binding(self) -> None:
        s = self._summary(
            {"MATSIM_LLM_BINDING": "custom", "MATSIM_LLM_BASE_URL": "http://u.example:9/v1", "MATSIM_LLM_MODEL": "m1"}
        )
        self.assertEqual(s["default_binding"], "custom")
        self.assertEqual(s["default_binding_source"], "env MATSIM_LLM_BINDING")
        self.assertEqual(s["bindings"]["custom"]["host"], "u.example:9")
        self.assertEqual(s["env"]["MATSIM_VLLM_BASE_URL"]["value"], "http://u.example:9/v1")
        self.assertEqual(s["env"]["MATSIM_LLM_MODEL"]["value"], "m1")
        self.assertEqual(s["env"]["MATSIM_VLLM_MAX_TOKENS"]["value"], "8192")
        srv = s["resources_plan"]["resources"]["pools"]["llm"]["servers"][0]
        self.assertEqual((srv["name"], srv["served_name"]), ("custom", "m1"))

    def test_custom_requires_env_and_unknown_binding_fails(self) -> None:
        from ai4s_validate.campaign_render import BindingError

        with self.assertRaises(BindingError) as ctx:
            self._summary({"MATSIM_LLM_BINDING": "custom"})
        self.assertIn("MATSIM_LLM_BASE_URL", str(ctx.exception))
        with self.assertRaises(BindingError):
            self._summary({"MATSIM_LLM_BINDING": "nope"})

    def test_engine_native_env_wins_over_binding(self) -> None:
        s = self._summary({"MATSIM_LLM_BINDING": "muse-spark", "MATSIM_VLLM_BASE_URL": "http://other:1/v1",
                           "MATSIM_LLM_MODEL": "x", "MATSIM_VLLM_MAX_TOKENS": "99"})
        b = s["bindings"]["muse-spark"]
        self.assertEqual((b["host"], b["model"], b["max_tokens"]), ("other:1", "x", 99))
        srv = s["resources_plan"]["resources"]["pools"]["llm"]["servers"][0]
        self.assertEqual(srv["base_url"], "http://other:1/v1")

    def test_summary_never_contains_key(self) -> None:
        import json

        s = self._summary({"MATSIM_VLLM_API_KEY": "sekrit-value", "AMSC_TOKEN": "mag-sekrit"})
        self.assertNotIn("sekrit-value", json.dumps(s))
        self.assertNotIn("mag-sekrit", json.dumps(s))

    def test_shared_node_pools_share_transitively(self) -> None:
        from ai4s_validate.campaign_render import summarize

        self.codes(lambda d: d["resources"]["dft"].update(enabled=True))
        pools = summarize(self.path, {"HOME": "/h"}, self.tmp)["resources_plan"]["resources"]["pools"]
        self.assertEqual(pools["training"]["share_with"], ["dft", "mlip"])
        self.assertEqual(pools["dft"]["share_with"], ["mlip", "training"])

    # --- engine SCF profile: selected by name only, never a value ---------------------------------
    # w-alloy-lux is pinned to an ORNL main that has the named SCF profiles (PR #163) and selects
    # hard-metal-conservative. Without a profile the launcher falls back to apply_scf_overrides.py.
    # The schema rules for the key are tested by setting it on a copy.

    def test_w_alloy_selects_the_hard_metal_scf_profile(self) -> None:
        self.assertEqual(self.data["engine"]["scf_profile"], "hard-metal-conservative")

    def test_scf_profile_is_a_name_not_a_physics_override(self) -> None:
        self.assertEqual(self.codes(lambda d: d["engine"].update(scf_profile="default")), set())
        self.assertEqual(self.codes(lambda d: d["engine"].pop("scf_profile", None)), set())

    def test_scf_profile_rejects_values_and_bad_names(self) -> None:
        self.assertIn(
            "campaign-schema", self.codes(lambda d: d["engine"].update(scf_profile={"mixing_beta": 0.1}))
        )
        self.assertIn("campaign-schema", self.codes(lambda d: d["engine"].update(scf_profile="Hard Metal")))

    def test_solver_values_still_rejected_next_to_the_profile(self) -> None:
        # selecting by name does not relax the physics-key rule
        self.assertIn("campaign-physics-value", self.codes(lambda d: d["engine"].update(mixing_beta=0.1)))
        self.assertIn(
            "campaign-physics-value",
            self.codes(lambda d: d["resources"]["dft"].update(mixing_beta=0.1)),
        )

    def test_scf_profile_name_is_exported_to_stages(self) -> None:
        from ai4s_validate.campaign_render import summarize

        self.codes(lambda d: d["engine"].pop("scf_profile", None))
        self.assertNotIn("AI4S_SCF_PROFILE", summarize(self.path, {}, self.tmp)["env"])
        self.codes(lambda d: d["engine"].update(scf_profile="hard-metal-conservative"))
        env = summarize(self.path, {}, self.tmp)["env"]
        self.assertEqual(env["AI4S_SCF_PROFILE"]["value"], "hard-metal-conservative")
        self.assertEqual(env["AI4S_SCF_PROFILE"]["source"], "campaign.engine.scf_profile")

    def test_w_alloy_overrides_run_after_the_pseudo_path_rewrite(self) -> None:
        # The override record holds the patched sha256, so it must see the final pw.in text.
        sh = (REAL / "campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh").read_text()
        self.assertLess(sh.index('sed -i "s|${WORK}/pseudo|'), sh.index('"${PY}" "${OVR}" "${f}"'))
        self.assertIn("AI4S_SCF_PROFILE", sh)
        self.assertIn("with_scf_profile", sh)  # a named profile is applied by the engine, not refused

if __name__ == "__main__":
    unittest.main()
