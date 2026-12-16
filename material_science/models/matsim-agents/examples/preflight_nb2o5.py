#!/usr/bin/env python3
"""Preflight check for the matsim-agents Nb2O5 discovery recipe (CPU-only, no GPU).

Verifies:
  1. matsim-agents is importable from MATSIM_AGENTS_REPO/src
  2. The Nb2O5 discovery driver's third-party deps (mace, dscribe, pyxtal,
     langchain_core) are importable
  3. The LLM key of the active binding is set (AI4S_LLM_KEY_ENV, else IGNITE_TOKEN, else MATSIM_VLLM_API_KEY; only its name and length are printed)
  4. The configured Ignite endpoint (MATSIM_VLLM_BASE_URL) is reachable

Run before a full 3-round run:
  python preflight_nb2o5.py
"""

import os
import sys
import urllib.request

if "--dry-run" in sys.argv:
    print("dry-run: skipping import/network checks")
    raise SystemExit(0)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

errors = 0


def _secret_env_names():
    """Every env var name this script may read a key value from (the same candidates _key_name() checks,
    plus the fixed names, since AI4S_LLM_KEY_ENV can point anywhere)."""
    return [n for n in (os.environ.get("AI4S_LLM_KEY_ENV"), "IGNITE_TOKEN", "MATSIM_VLLM_API_KEY") if n]


def _redact(text: str) -> str:
    """Strip every currently-set secret value out of a message before it is printed. Applied to every check's
    result and exception text, not only the ones that read a key directly: a check's error text should never
    be trusted not to contain one (for example the Ignite-endpoint check embeds it in a request header)."""
    for name in _secret_env_names():
        value = os.environ.get(name)
        if value:
            text = text.replace(value, f"<{name}, redacted>")
    return text


def check(label, fn):
    global errors
    try:
        result = fn()
        print(f"[{PASS}] {label}" + (f": {_redact(result)}" if result else ""))
    except Exception as exc:
        print(f"[{FAIL}] {label}: {_redact(str(exc))}")
        errors += 1


def _matsim_agents():
    repo = os.environ.get("MATSIM_AGENTS_REPO")
    if not repo:
        raise RuntimeError("MATSIM_AGENTS_REPO is not set")
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import matsim_agents  # noqa: F401
    return repo


check("matsim_agents importable (MATSIM_AGENTS_REPO/src)", _matsim_agents)
check("import mace", lambda: __import__("mace").__file__)
check("import dscribe", lambda: __import__("dscribe").__file__)
check("import pyxtal", lambda: __import__("pyxtal").__file__)
check("import langchain_core", lambda: __import__("langchain_core").__file__)


def _key_name() -> str:
    names = [n for n in (os.environ.get("AI4S_LLM_KEY_ENV"), "IGNITE_TOKEN", "MATSIM_VLLM_API_KEY") if n]
    for name in names:
        if os.environ.get(name):
            return name
    raise RuntimeError("no LLM key: set " + " or ".join(dict.fromkeys(names)))


def _api_key():
    name = _key_name()
    return f"{name}: {len(os.environ[name])} chars"


check("LLM key set (name and length only)", _api_key)


def _endpoint():
    base_url = os.environ.get("MATSIM_VLLM_BASE_URL")
    if not base_url:
        raise RuntimeError("MATSIM_VLLM_BASE_URL is not set")
    models_url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(models_url, headers={
        "Authorization": f"Bearer {os.environ[_key_name()]}",
    })
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return f"{models_url} -> HTTP {resp.status}"
    except Exception as exc:
        # Re-raise without the request object or the original exception text: some urllib/http error
        # strings can echo the failed request (headers and all), which would put the bearer token into
        # check()'s printed failure message.
        raise RuntimeError(f"{models_url} -> {type(exc).__name__}") from None


check("Ignite endpoint reachable", _endpoint)

print()
if errors:
    print(f"{errors} check(s) failed — fix the issues above before running nb2o5_iterative_discovery.py.")
    sys.exit(1)
else:
    print("All checks passed. Ready to run the Nb2O5 discovery recipe.")
