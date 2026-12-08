"""LLM proposer through the engine's provider layer (hosted API: MAG / OpenAI-compatible; or local vLLM).

The model is chosen per role from campaign.yaml llm.roles.<role> (else llm.default) and the site bindings
(sites/<site>.yaml llm.bindings). A binding may use provider vllm (local or proxied vLLM) or mag (AmSC MAG, key
AMSC_TOKEN). Keys are read from the environment and never logged. The reply is parsed as JSON; plain code validates it.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def binding_for(campaign_data: dict, role: str) -> dict:
    llm = campaign_data.get("llm") or {}
    name = os.environ.get("MATSIM_LLM_BINDING") or (llm.get("roles") or {}).get(role) or llm.get("default")
    if not name:
        raise RuntimeError(f"no LLM binding for role {role}: set llm.default or llm.roles.{role} in campaign.yaml")
    site = yaml.safe_load((REPO / "sites" / f"{campaign_data['site']}.yaml").read_text())
    bindings = (site.get("llm") or {}).get("bindings") or {}
    if name not in bindings:
        raise RuntimeError(f"LLM binding {name!r} is not declared in sites/{campaign_data['site']}.yaml")
    return {"name": name, **bindings[name]}


def _value(spec):
    if isinstance(spec, dict):
        return os.environ.get(spec.get("env", ""), spec.get("default"))
    return spec


def chat_model(campaign_data: dict, role: str):
    from matsim_agents.backends.llm.provider import get_chat_model  # the engine at the pin, via MATSIM_PY

    b = binding_for(campaign_data, role)
    provider = b.get("provider", "vllm")
    key = None
    kspec = b.get("key") or {}
    if kspec.get("env"):
        key = os.environ.get(kspec["env"])
    if not key and kspec.get("file_env") and os.environ.get(kspec["file_env"]):
        key = Path(os.environ[kspec["file_env"]]).read_text().strip()
    max_tokens = _value(b.get("max_tokens"))
    return get_chat_model(
        provider=provider,
        model=_value(b.get("model")),
        base_url=_value(b.get("base_url")),
        api_key=key,
        max_tokens=int(max_tokens) if max_tokens else None,
        temperature=0.0,
    )


def propose_json(campaign_data: dict, role: str, system: str, user: str) -> dict:
    """Ask the role's model for one JSON object. Raises ValueError if the reply holds none."""
    reply = chat_model(campaign_data, role).invoke([("system", system), ("user", user)])
    text = getattr(reply, "content", reply)
    if isinstance(text, list):
        text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"{role}: the model returned no JSON object")
    return json.loads(match.group(0))
