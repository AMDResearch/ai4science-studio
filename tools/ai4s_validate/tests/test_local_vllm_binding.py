"""Local vLLM inference on Lux (engine #192) reaches every Studio agent through the `lux-local` binding.

A stub OpenAI-compatible server stands in for `vllm serve` (the engine's vllm-server-lux.sh): it answers
/v1/models and /v1/chat/completions on 127.0.0.1, so the whole client path runs (binding selection, the
engine's ChatVLLM, the campaign pillars, retry and fallback, JSON parsing, the llm_call event) with no GPU.
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
CAMP = ROOT / "campaigns" / "w-alloy-lux"

try:
    import yaml
    from matsim_agents.backends.llm.provider import get_chat_model  # noqa: F401
    ENGINE = True
except ImportError:
    ENGINE = False

MODEL = "Qwen2.5-72B-Instruct"  # the model of the engine's deployments/lux/resources/llm-check.yaml


class _Stub(http.server.BaseHTTPRequestHandler):
    requests: list = []
    reply = '{"choice": "a", "pillars": ["P1"]}'
    fail_first = 0

    def log_message(self, *args):
        pass

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._send(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if not self.path.rstrip("/").endswith("/v1/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        if type(self).fail_first > 0:
            type(self).fail_first -= 1
            self._send(503, {"error": {"message": "server starting"}})
            return
        self._send(200, {
            "id": "c1", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": type(self).reply}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        })


@unittest.skipUnless(ENGINE, "the engine (matsim_agents) is not importable: set PYTHONPATH to the pinned checkout")
class LocalVLLMBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _Stub.requests, _Stub.fail_first = [], 0
        _Stub.reply = '{"choice": "a", "pillars": ["P1"]}'
        # A local server needs no key: the shell's key settings must not reach it.
        # The shell's hosted-proxy key must not reach a local server: keep it set to prove it is ignored.
        self.env = {"MATSIM_LLM_BINDING": "lux-local", "MATSIM_LLM_LOCAL_URL": self.base_url,
                    "MATSIM_LLM_LOCAL_MODEL": MODEL, "MATSIM_VLLM_API_KEY": "hosted-proxy-key",
                    "MATSIM_LLM_NO_HISTORY": "1", "OUTPUT_DIR": "", "CAMPAIGN_ROOT": ""}
        self.campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
        self.campaign["_campaign_dir"] = str(CAMP)

    def _propose(self, role="hypothesis", **env):
        from campaign_agents import llm
        with mock.patch.dict(os.environ, {**self.env, **env}):
            return llm.propose_json(self.campaign, role, "Pick one option.", "Options: a, b.")

    def test_every_role_resolves_to_the_local_server(self):
        from campaign_agents import llm
        roles = set((self.campaign["llm"].get("roles") or {})) | {"default"}
        with mock.patch.dict(os.environ, self.env):
            for role in sorted(roles):
                b = llm.binding_for(self.campaign, role, key="shard-7")
                self.assertEqual((b["name"], b["provider"]), ("lux-local", "vllm"), role)
                self.assertEqual(llm._value(b["base_url"]), self.base_url, role)

    def test_proposal_round_trip_through_the_engine_client(self):
        out = self._propose()
        self.assertEqual(out["choice"], "a")
        self.assertTrue(out["_pillars_sha256"])
        (req,) = _Stub.requests
        self.assertEqual(req["body"]["model"], MODEL)
        self.assertEqual(req["body"]["temperature"], 0.0)
        system = req["body"]["messages"][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("PILLARS", system["content"])
        # Compare without printing: a failing assertEqual would echo the header (a key) into the log.
        self.assertTrue(req["auth"] in (None, "Bearer ", "Bearer EMPTY"), "a key was sent to the local server")

    def test_sharded_role_uses_the_local_server_for_every_shard(self):
        for shard in ("shard-0", "shard-1", "shard-2"):
            with self.subTest(shard=shard):
                from campaign_agents import llm
                with mock.patch.dict(os.environ, self.env):
                    self.assertEqual(llm.binding_name(self.campaign, "al_shard", shard), "lux-local")

    def test_server_still_starting_is_retried(self):
        from campaign_agents import llm
        _Stub.fail_first = 1
        with mock.patch.object(llm.time, "sleep"):
            out = self._propose()
        self.assertEqual(out["choice"], "a")
        self.assertEqual(len(_Stub.requests), 2)

    def test_reply_without_pillars_is_refused(self):
        _Stub.reply = '{"choice": "a"}'
        with self.assertRaisesRegex(ValueError, "cites no pillar"):
            self._propose()

    def test_llm_call_event_records_the_local_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._propose(CAMPAIGN_ROOT=d)
            rows = [json.loads(line) for p in Path(d).rglob("*.jsonl") for line in p.read_text().splitlines()]
        calls = [r for r in rows if r.get("kind") == "llm_call"]
        self.assertTrue(calls and calls[-1]["ok"] and calls[-1]["model"] == "lux-local")
        self.assertEqual((calls[-1]["input_tokens"], calls[-1]["output_tokens"]), (11, 7))

    def test_hypothesis_agent_runs_on_the_local_server(self):
        from campaign_agents import hypotheses
        comp = {"W": 0.6, "Ta": 0.15, "Cr": 0.05, "V": 0.1, "Hf": 0.04, "Mo": 0.06}
        _Stub.reply = json.dumps({"hypotheses": [{"composition": comp, "rationale": "baseline"}], "pillars": ["P1"]})
        with mock.patch.dict(os.environ, self.env):
            rows = hypotheses.propose(self.campaign, CAMP, 1, [])
        self.assertEqual(rows[0]["composition"], comp)
        self.assertTrue(rows[0]["pillars_sha256"])
        user = _Stub.requests[-1]["body"]["messages"][-1]["content"]
        self.assertIn('"allowed_elements"', user)

    def test_hypothesis_agent_rejects_an_out_of_bounds_local_reply(self):
        from campaign_agents import hypotheses
        comp = {"W": 0.95, "Ta": 0.01, "Cr": 0.01, "V": 0.01, "Hf": 0.01, "Mo": 0.01}
        _Stub.reply = json.dumps({"hypotheses": [{"composition": comp, "rationale": "x"}], "pillars": ["P1"]})
        with mock.patch.dict(os.environ, self.env), self.assertRaises(ValueError):
            hypotheses.propose(self.campaign, CAMP, 1, [])

    def test_default_endpoint_is_the_engine_launcher_port(self):
        from campaign_agents import llm
        env = {k: v for k, v in self.env.items() if k != "MATSIM_LLM_LOCAL_URL"}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("MATSIM_LLM_LOCAL_URL", None)
            b = llm.binding_for(self.campaign, "hypothesis")
            self.assertEqual(llm._value(b["base_url"]), "http://127.0.0.1:8000/v1")

    def test_hosted_bindings_still_use_their_keys(self):
        from campaign_agents import llm
        with mock.patch.dict(os.environ, {"MATSIM_LLM_BINDING": "custom", "MATSIM_LLM_BASE_URL": self.base_url,
                                          "MATSIM_LLM_MODEL": MODEL, "MATSIM_VLLM_API_KEY": "hosted-proxy-key",
                                          "MATSIM_VLLM_KEY_FILE": ""}):
            self.assertEqual(llm.chat_model(self.campaign, "hypothesis").api_key, "hosted-proxy-key")

    def test_resources_serve_exports_are_used_without_translation(self):
        from campaign_agents import llm
        with mock.patch.dict(os.environ, self.env):
            os.environ.pop("MATSIM_LLM_LOCAL_URL", None)
            os.environ.pop("MATSIM_LLM_LOCAL_MODEL", None)
            os.environ["MATSIM_VLLM_BASE_URL"] = self.base_url
            os.environ["MATSIM_LLM_MODEL"] = MODEL
            reply = llm.propose_json(self.campaign, "hypothesis", "Pick a.", "a or b")
        self.assertEqual(reply["choice"], "a")
        self.assertEqual(_Stub.requests[-1]["body"]["model"], MODEL)

    def test_explicit_local_endpoint_overrides_managed_exports(self):
        from campaign_agents import llm
        with mock.patch.dict(os.environ, {**self.env, "MATSIM_VLLM_BASE_URL": "http://wrong:1/v1"}):
            binding = llm.binding_for(self.campaign, "hypothesis")
            self.assertEqual(llm._value(binding["base_url"]), self.base_url)


if __name__ == "__main__":
    unittest.main()
