"""Load a layered campaign (site overlay + campaign) and render it for the engine.

Precedence, lowest to highest: site overlay < campaign.yaml < CLI environment.
Rendered environment lines therefore use ``export VAR="${VAR:-value}"``: a value
already set by the caller always wins. The engine pin and physics values are
never overridable from here.

CLI (used by tools/hpc/campaign_launch.sh)::

    python -m ai4s_validate.campaign_render <campaign.yaml> summary|json|env|resources
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import yaml

from ai4s_validate.discover import repo_root_from

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
SECRET_ENVS = ("MATSIM_VLLM_API_KEY",)


def load_yaml_file(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_layers(campaign_path: Path, root: Path | None = None) -> tuple[dict, dict]:
    root = root or repo_root_from()
    campaign = load_yaml_file(campaign_path)
    site = load_yaml_file(root / "sites" / f"{campaign.get('site')}.yaml")
    return site, campaign


def expand(value: str, environ: dict[str, str]) -> tuple[str, list[str]]:
    """Expand ``${NAME}`` from *environ*; return (text, unresolved names)."""
    missing: list[str] = []

    def sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if environ.get(name):
            return environ[name]
        missing.append(name)
        return ""

    return _VAR.sub(sub, value), missing


def _envdefault(spec: Any, environ: dict[str, str]) -> dict[str, Any]:
    """Resolve a literal or {env, default} spec to value/source/unresolved."""
    if isinstance(spec, str):
        return {"value": spec, "source": "site", "unresolved": []}
    name = spec["env"]
    if environ.get(name):
        return {"value": environ[name], "source": f"env:{name}", "unresolved": []}
    if "default" in spec:
        text, missing = expand(spec["default"], environ)
        return {"value": None if missing else text, "source": "site-default", "unresolved": missing}
    return {"value": None, "source": "unset", "unresolved": [name]}


def resolve_bindings(site: dict, campaign: dict, environ: dict[str, str]) -> dict[str, Any]:
    """Return {used: {name: resolved binding}, default: name|None, roles, stages}."""
    llm = campaign.get("llm") or {}
    known = site["llm"]["bindings"]
    wanted: list[str] = []
    if llm.get("default"):
        wanted.append(llm["default"])
    wanted += list((llm.get("roles") or {}).values())
    wanted += list((llm.get("stages") or {}).values())
    for stage in campaign.get("stages", []):
        if stage.get("llm"):
            wanted.append(stage["llm"])
    used: dict[str, Any] = {}
    for name in dict.fromkeys(wanted):
        b = known[name]
        used[name] = {
            "model": _envdefault(b["model"], environ),
            "base_url": _envdefault(b["base_url"], environ),
            "max_tokens": b["max_tokens"],
            "key": b["key"],
            "verified": b.get("verified"),
        }
    return {
        "used": used,
        "default": llm.get("default"),
        "roles": llm.get("roles") or {},
        "stages": llm.get("stages") or {},
    }


def allocation_nodes(campaign: dict) -> int:
    res = campaign.get("resources") or {}
    dft = res.get("dft") or {}
    mlip_nodes = 1
    if dft.get("enabled"):
        dft_nodes = int(dft.get("job_groups", 1)) * int(dft.get("nodes_per_job", 1))
        shared = "dft" in ((res.get("mlip") or {}).get("shares_nodes_with") or [])
        return dft_nodes if shared else dft_nodes + mlip_nodes
    return mlip_nodes


def render_resources(site: dict, campaign: dict, bindings: dict[str, Any]) -> dict[str, Any]:
    """Render the engine resources plan (matsim_agents.execution.placement.ResourcePlan)."""
    res = campaign.get("resources") or {}
    geo = site["node_geometry"]
    geometry = {
        k: geo[k]
        for k in ("vendor", "devices_per_node", "cores_per_node", "device_memory_gb", "device_unit")
        if k in geo
    }
    pools: dict[str, Any] = {}
    if bindings["used"]:
        pools["llm"] = {
            "servers": [
                {
                    "name": name,
                    "kind": "external",
                    "base_url": b["base_url"]["value"] or f"UNRESOLVED:{b['base_url']['unresolved']}",
                    "served_name": b["model"]["value"] or f"UNRESOLVED:{b['model']['unresolved']}",
                    "api_key_env": b["key"]["env"],
                }
                for name, b in bindings["used"].items()
            ]
        }
    mlip = res.get("mlip")
    dft = res.get("dft") or {}
    dft_on = bool(dft.get("enabled"))
    shares = (mlip or {}).get("shares_nodes_with") or []
    if mlip:
        pools["mlip"] = {
            "nodes": 1,
            "devices": int(mlip.get("gpus", geo["devices_per_node"])),
        }
        if mlip.get("max_concurrent"):
            pools["mlip"]["max_concurrent"] = int(mlip["max_concurrent"])
    if dft_on:
        pool: dict[str, Any] = {
            "nodes": "all" if "dft" in shares else int(dft.get("job_groups", 1)) * int(dft.get("nodes_per_job", 1)),
            "devices": "all",
            "nodes_per_job": int(dft.get("nodes_per_job", 1)),
        }
        for key in ("ranks_per_device", "threads_per_rank", "max_concurrent"):
            if dft.get(key):
                pool[key] = int(dft[key])
        pools["dft"] = pool
        if "dft" in shares and mlip:
            pools["dft"]["share_with"] = ["mlip"]
            pools["mlip"]["share_with"] = ["dft"]
    return {
        "preview": {"nodes": allocation_nodes(campaign)},
        "resources": {"launcher": geo["launcher"], "geometry": geometry, "pools": pools},
    }


def render_env(site: dict, campaign: dict, bindings: dict[str, Any], environ: dict[str, str]) -> dict[str, dict]:
    """Return {VAR: {value, source}} for everything the launcher exports (no secrets)."""
    out: dict[str, dict] = {}

    def put(name: str, value: str | None, source: str) -> None:
        if value is not None:
            out[name] = {"value": value, "source": source}

    cont = site.get("containers") or {}
    if cont.get("sif"):
        r = _envdefault(cont["sif"], environ)
        put(cont["sif"]["env"], r["value"], r["source"])
    for ov in (cont.get("overlays") or {}).values():
        r = _envdefault(ov, environ)
        put(ov["env"], r["value"], r["source"])
    for name, text in (cont.get("env") or {}).items():
        val, missing = expand(text, {**environ, "USER": environ.get("USER", "")})
        put(name, None if missing else val, "site")
    for name, text in (site.get("env") or {}).items():
        put(name, text, "site")

    default = bindings["default"]
    if default:
        b = bindings["used"][default]
        put("MATSIM_LLM_PROVIDER", "vllm", f"binding:{default}")
        put("MATSIM_LLM_MODEL", b["model"]["value"], f"binding:{default}")
        put("MATSIM_VLLM_BASE_URL", b["base_url"]["value"], f"binding:{default}")
        put("MATSIM_VLLM_MAX_TOKENS", str(b["max_tokens"]), f"binding:{default}")
    res = campaign.get("resources") or {}
    mlip = res.get("mlip") or {}
    for name in mlip.get("gpus_env") or []:
        put(name, str(mlip["gpus"]), "campaign.resources.mlip.gpus")
    return out


def to_shell(env: dict[str, dict]) -> str:
    """Shell exports where an already-set variable (CLI environment) wins."""
    lines = []
    for name, item in sorted(env.items()):
        lines.append(f'if [ -z "${{{name}:-}}" ]; then export {name}={shlex.quote(item["value"])}; fi')
    return "\n".join(lines)


def summarize(campaign_path: Path, environ: dict[str, str] | None = None, root: Path | None = None) -> dict[str, Any]:
    environ = dict(os.environ) if environ is None else environ
    site, campaign = load_layers(campaign_path, root)
    bindings = resolve_bindings(site, campaign, environ)
    return {
        "name": campaign["name"],
        "engine": campaign["engine"],
        "site": site["name"],
        "scheduler": site["scheduler"],
        "allocation_nodes": allocation_nodes(campaign),
        "dft_enabled": bool(((campaign.get("resources") or {}).get("dft") or {}).get("enabled")),
        "bindings": {
            n: {
                "model": b["model"]["value"],
                "base_url": b["base_url"]["value"],
                "max_tokens": b["max_tokens"],
                "key_env": b["key"]["env"],
                "key_file_env": b["key"].get("file_env"),
                "verified": b["verified"],
                "unresolved": b["model"]["unresolved"] + b["base_url"]["unresolved"],
            }
            for n, b in bindings["used"].items()
        },
        "default_binding": bindings["default"],
        "env": render_env(site, campaign, bindings, environ),
        "resources_plan": render_resources(site, campaign, bindings),
        "stages": campaign["stages"],
        "inputs": campaign.get("inputs") or {},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ai4s_validate.campaign_render")
    p.add_argument("campaign", type=Path)
    p.add_argument("what", choices=("summary", "json", "env", "resources", "get"))
    p.add_argument("key", nargs="?", help="for `get`: dotted path into the summary")
    a = p.parse_args(argv)
    s = summarize(a.campaign)
    if a.what == "json":
        json.dump(s, sys.stdout, indent=2)
        print()
    elif a.what == "env":
        print(to_shell(s["env"]))
    elif a.what == "resources":
        yaml.safe_dump(s["resources_plan"], sys.stdout, sort_keys=False)
    elif a.what == "get":
        cur: Any = s
        for part in (a.key or "").split("."):
            cur = cur[part]
        print(cur if not isinstance(cur, (dict, list)) else json.dumps(cur))
    else:
        print(f"campaign {s['name']} on site {s['site']}; engine pin {s['engine']['commit']}")
        print(f"allocation nodes: {s['allocation_nodes']}; dft enabled: {s['dft_enabled']}")
        for n, b in s["bindings"].items():
            flag = " (default)" if n == s["default_binding"] else ""
            print(f"binding {n}{flag}: model={b['model']} url={b['base_url']} cap={b['max_tokens']} verified={b['verified']} unresolved={b['unresolved']}")
        for name, item in s["env"].items():
            print(f"env {name}={item['value']}  [{item['source']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
