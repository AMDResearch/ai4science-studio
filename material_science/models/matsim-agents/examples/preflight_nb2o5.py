#!/usr/bin/env python3
"""Preflight check for the matsim-agents Nb2O5 discovery recipe (CPU-only, no GPU).

Verifies:
  1. matsim-agents is importable from MATSIM_AGENTS_REPO/src
  2. The Nb2O5 discovery driver's third-party deps (mace, dscribe, pyxtal,
     langchain_core) are importable
  3. MATSIM_VLLM_API_KEY is set
  4. The configured Ignite vLLM endpoint (MATSIM_VLLM_BASE_URL) is reachable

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


def check(label, fn):
    global errors
    try:
        result = fn()
        print(f"[{PASS}] {label}" + (f": {result}" if result else ""))
    except Exception as exc:
        print(f"[{FAIL}] {label}: {exc}")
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


def _api_key():
    key = os.environ.get("MATSIM_VLLM_API_KEY")
    if not key:
        raise RuntimeError("MATSIM_VLLM_API_KEY is not set")
    return f"{len(key)} chars"


check("MATSIM_VLLM_API_KEY set", _api_key)


def _endpoint():
    base_url = os.environ.get("MATSIM_VLLM_BASE_URL")
    if not base_url:
        raise RuntimeError("MATSIM_VLLM_BASE_URL is not set")
    models_url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(models_url, headers={
        "Authorization": f"Bearer {os.environ.get('MATSIM_VLLM_API_KEY', '')}",
    })
    with urllib.request.urlopen(req, timeout=10) as resp:
        return f"{models_url} -> HTTP {resp.status}"


check("Ignite vLLM endpoint reachable", _endpoint)

print()
if errors:
    print(f"{errors} check(s) failed — fix the issues above before running nb2o5_iterative_discovery.py.")
    sys.exit(1)
else:
    print("All checks passed. Ready to run the Nb2O5 discovery recipe.")
