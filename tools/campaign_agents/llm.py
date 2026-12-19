"""LLM proposer through the engine's provider layer (hosted API: MAG / OpenAI-compatible; or local vLLM).

The model is chosen per role from campaign.yaml llm.roles.<role> (else llm.default) and the site bindings
(sites/<site>.yaml llm.bindings). A binding may use provider vllm (local or proxied vLLM) or mag (AmSC MAG, key
AMSC_TOKEN). Keys are read from the environment and never logged. The reply is parsed as JSON; plain code validates it.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _prefer_ipv4() -> None:
    """Lux login nodes have no IPv6 route: every IPv6 connect to the LLM endpoint hangs until it times out."""
    import socket
    if os.environ.get("MATSIM_LLM_IPV6") == "1" or getattr(socket.getaddrinfo, "_ipv4_only", False):
        return
    original = socket.getaddrinfo

    def getaddrinfo(host, port, family=0, *args, **kwargs):
        if family == 0:
            rows = original(host, port, socket.AF_INET, *args, **kwargs)
            if rows:
                return rows
        return original(host, port, family, *args, **kwargs)

    getaddrinfo._ipv4_only = True
    socket.getaddrinfo = getaddrinfo


_prefer_ipv4()


def binding_name(campaign_data: dict, role: str, key: str | None = None) -> str | None:
    """The role's binding; a list of bindings is split by a stable hash of key (e.g. the shard id)."""
    llm = campaign_data.get("llm") or {}
    name = os.environ.get("MATSIM_LLM_BINDING") or (llm.get("roles") or {}).get(role) or llm.get("default")
    if isinstance(name, list):
        name = name[int(hashlib.sha256((key or "").encode()).hexdigest()[:8], 16) % len(name)]
    return name


def binding_for(campaign_data: dict, role: str, key: str | None = None) -> dict:
    name = binding_name(campaign_data, role, key)
    if not name:
        raise RuntimeError(f"no LLM binding for role {role}: set llm.default or llm.roles.{role} in campaign.yaml")
    site = yaml.safe_load((REPO / "sites" / f"{campaign_data['site']}.yaml").read_text())
    bindings = (site.get("llm") or {}).get("bindings") or {}
    if name not in bindings:
        raise RuntimeError(f"LLM binding {name!r} is not declared in sites/{campaign_data['site']}.yaml")
    binding = {"name": name, **bindings[name]}
    if name == "lux-local":
        for field, explicit, managed in (
            ("base_url", "MATSIM_LLM_LOCAL_URL", "MATSIM_VLLM_BASE_URL"),
            ("model", "MATSIM_LLM_LOCAL_MODEL", "MATSIM_LLM_MODEL"),
        ):
            if not os.environ.get(explicit) and os.environ.get(managed):
                binding[field] = os.environ[managed]
    return binding


def _value(spec):
    if isinstance(spec, dict):
        return os.environ.get(spec.get("env", ""), spec.get("default"))
    return spec


def chat_model(campaign_data: dict, role: str, key: str | None = None):
    from matsim_agents.backends.llm.provider import get_chat_model  # the engine at the pin, via MATSIM_PY

    b = binding_for(campaign_data, role, key)
    provider = b.get("provider", "vllm")
    key = None
    kspec = b.get("key") or {}
    if kspec.get("env"):
        key = os.environ.get(kspec["env"])
    if not key and kspec.get("file_env") and os.environ.get(kspec["file_env"]):
        key = Path(os.environ[kspec["file_env"]]).read_text().strip()
    # A keyless local server (key: {}) gets the engine's own default ("EMPTY"), never a key from the shell.
    if not kspec:
        key = "EMPTY"
    max_tokens = _value(b.get("max_tokens"))
    return get_chat_model(
        provider=provider,
        model=_value(b.get("model")),
        base_url=_value(b.get("base_url")),
        api_key=key,
        max_tokens=int(max_tokens) if max_tokens else None,
        temperature=0.0,
    )


@contextlib.contextmanager
def _llm_slot(campaign_data: dict, model: str | None = None):
    """A flock slot shared by every process of the campaign: per model (admission.max_llm_calls_per_model) when the
    model has its own cap, else one of the shared admission.max_llm_calls slots."""
    admission = (campaign_data.get("execution_policy") or {}).get("admission") or {}
    per_model = admission.get("max_llm_calls_per_model") or {}
    if model and model in per_model:
        limit, pool = int(per_model[model]), f"llm-slots-{model}"
    else:
        limit, pool = int(admission.get("max_llm_calls") or 0), "llm-slots"
    root = os.environ.get("CAMPAIGN_ROOT") or os.environ.get("OUTPUT_DIR")
    if limit < 1 or not root:
        yield
        return
    slots = Path(root) / "agents" / pool
    slots.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(limit):
            fh = open(slots / f"{i}.lock", "a")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        time.sleep(2)


def _invoke_bounded(campaign_data: dict, role: str, messages, *, attempts: int = 4, key: str | None = None,
                    stats: dict | None = None):
    """Bounded concurrency, retries with exponential backoff, then llm.fallback (if declared) once."""
    delay, last = 5.0, None
    stats = stats if stats is not None else {}
    stats.update(attempts=0, waited_s=0.0)
    for i in range(attempts):
        stats["attempts"] = i + 1
        try:
            waited = time.monotonic()
            with _llm_slot(campaign_data, binding_name(campaign_data, role, key)):
                stats["waited_s"] += time.monotonic() - waited
                return chat_model(campaign_data, role, key).invoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider errors (rate limit, timeout) are retried
            last = exc
            stats["last_error"] = type(exc).__name__
            if i < attempts - 1:
                time.sleep(delay)
                delay *= 2
    fallback = (campaign_data.get("llm") or {}).get("fallback")
    if fallback:
        with _llm_slot(campaign_data, fallback):
            reply = chat_model({**campaign_data, "llm": {**campaign_data["llm"], "roles": {}, "default": fallback}},
                              role).invoke(messages)
            try:
                reply._fallback = True
            except AttributeError:
                pass
            return reply
    raise last


def _history(role: str) -> dict | None:
    out = os.environ.get("OUTPUT_DIR") or os.environ.get("CAMPAIGN_ROOT")
    if not out or os.environ.get("MATSIM_LLM_NO_HISTORY") == "1":
        return None
    from .lessons import context
    try:
        return context(Path(out), role)
    except Exception:  # noqa: BLE001 - history is advice; a request never fails for it
        return None


def _llm_event(role: str, started: float, **fields) -> None:
    root = os.environ.get("CAMPAIGN_ROOT") or os.environ.get("OUTPUT_DIR")
    if root:
        from .events import emit
        emit(Path(root), "llm_call", role=role, seconds=round(time.monotonic() - started, 2), **fields)


def pillars(campaign_dir: Path, role: str | None = None) -> tuple[str, str]:
    """The base prompt of the campaign for one role: goal, pillars P*, the scientific pillars S* for "all" and for
    the role, and the reply rule; plus the file's sha256. Missing file: no LLM call."""
    path = Path(campaign_dir) / "config" / "agent-pillars.yaml"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing: agents never call an LLM without the campaign pillars")
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    science = {k: v["text"] for k, v in (data.get("science") or {}).items()
               if "all" in v["roles"] or (role is not None and role in v["roles"])}
    text = (f"CAMPAIGN GOAL: {data['goal'].strip()}\n\nPILLARS (always hold; cite their ids):\n"
            + "".join(f"{k}: {v}\n" for k, v in data["pillars"].items())
            + ("\nSCIENTIFIC PILLARS (always hold; cite their ids):\n" + "".join(f"{k}: {v}\n" for k, v in science.items())
               if science else "")
            + f"\nREPLY RULE: {data['reply_rule']}\n")
    return text, hashlib.sha256(raw).hexdigest()


def propose_json(campaign_data: dict, role: str, system: str, user: str, *, campaign_dir: Path | None = None,
                 key: str | None = None) -> dict:
    """Ask the role's model for one JSON object, the campaign pillars always first in the system prompt.

    Raises ValueError if the reply holds no JSON object or cites no pillar."""
    base, digest = pillars(campaign_dir or Path(campaign_data["_campaign_dir"]), role)
    history = _history(role)
    if history is not None:
        system += ("\nHISTORY: the user message ends with this role's outcomes from earlier cycles and sibling "
                   "branches, and the campaign evidence. Learn from them; earlier cycles may have another composition.")
        user = f"{user}\n\nHISTORY:\n{json.dumps(history, sort_keys=True, default=str)}"
    messages = [("system", base + "\nTASK:\n" + system), ("user", user)]
    started = time.monotonic()
    try:
        stats: dict = {}
        model = binding_name(campaign_data, role, key)
        reply = _invoke_bounded(campaign_data, role, messages, key=key, stats=stats)
    except Exception as exc:
        _llm_event(role, started, ok=False, error=type(exc).__name__, model=locals().get("model"),
                   agent=key, attempts=stats.get("attempts"), queue_s=round(stats.get("waited_s", 0.0), 2))
        raise
    usage = getattr(reply, "usage_metadata", None) or {}
    _llm_event(role, started, ok=True, fallback=bool(getattr(reply, "_fallback", False)), model=model, agent=key,
               attempts=stats.get("attempts"), queue_s=round(stats.get("waited_s", 0.0), 2),
               input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
    text = getattr(reply, "content", reply)
    if isinstance(text, list):
        text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"{role}: the model returned no JSON object")
    out = json.loads(match.group(0))
    if not out.get("pillars"):
        raise ValueError(f"{role}: the reply cites no pillar (agent-pillars.yaml reply rule)")
    out["_pillars_sha256"] = digest
    if history is not None:
        out["_history_sha256"] = history["sha256"]
    return out
