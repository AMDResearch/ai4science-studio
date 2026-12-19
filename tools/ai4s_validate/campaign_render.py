"""Load a layered campaign (site overlay + campaign) and render it for the engine.

Precedence, lowest to highest: site overlay < campaign.yaml < CLI environment.
Rendered environment lines therefore use ``export VAR="${VAR:-value}"``: a value
already set by the caller always wins. The engine pin and physics values are
never overridable from here.

CLI (used by tools/hpc/campaign_launch.sh)::

    python -m ai4s_validate.campaign_render <campaign.yaml> summary|json|env|resources
    python -m ai4s_validate.campaign_render <campaign.yaml> launch-plan [--out launch-plan.json]
    python -m ai4s_validate.campaign_render <campaign.yaml> agents
    python -m ai4s_validate.campaign_render <campaign.yaml> telemetry [STAGE]

`launch-plan`, `agents` and `telemetry` are separate subcommands on purpose: the existing renders do not read them. `telemetry STAGE` prints that
stage's effective source (omnistat or none) and sampling interval in seconds; the launcher exports them as AI4S_TELEMETRY and
AI4S_TELEMETRY_INTERVAL unless the caller set them.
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

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^${}]*))?\}")
SECRET_ENVS = ("MATSIM_VLLM_API_KEY", "IGNITE_TOKEN", "AMSC_TOKEN")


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
    """Expand ``${NAME}`` and ``${NAME:-literal}`` (nestable) from *environ*; return (text, unresolved)."""
    missing: list[str] = []

    def sub(match: re.Match[str]) -> str:
        name, fallback = match.group(1), match.group(2)
        if environ.get(name):
            return environ[name]
        if fallback is not None:
            return fallback
        missing.append(name)
        return ""

    for _ in range(8):  # innermost first
        new = _VAR.sub(sub, value)
        if new == value:
            break
        value = new
    return value, missing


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


class BindingError(ValueError):
    """The selected LLM binding is unknown or lacks required environment."""


def _cap(spec: Any, environ: dict[str, str]) -> dict[str, Any]:
    if isinstance(spec, int):
        return {"value": spec, "source": "site", "unresolved": []}
    r = _envdefault(spec, environ)
    if r["value"] is not None:
        try:
            r["value"] = int(r["value"])
        except ValueError:
            raise BindingError(f"{spec['env']} must be an integer token cap, got {r['value']!r}") from None
    return r


# Engine-native variables: when set in the CLI environment they win over the active binding.
ENGINE_OVERRIDES = {"model": "MATSIM_LLM_MODEL", "base_url": "MATSIM_VLLM_BASE_URL", "max_tokens": "MATSIM_VLLM_MAX_TOKENS"}


def resolve_bindings(site: dict, campaign: dict, environ: dict[str, str]) -> dict[str, Any]:
    """Return {used, default, default_source, roles, stages}.

    The default binding is `llm.default` unless env MATSIM_LLM_BINDING selects another declared binding.
    """
    llm = campaign.get("llm") or {}
    known = site["llm"]["bindings"]
    default = llm.get("default")
    source = "campaign llm.default" if default else None
    chosen = environ.get("MATSIM_LLM_BINDING")
    if chosen:
        if chosen not in known:
            raise BindingError(
                f"MATSIM_LLM_BINDING={chosen!r} is not a binding of site {site['name']!r}; declared: {', '.join(sorted(known))}"
            )
        default, source = chosen, "env MATSIM_LLM_BINDING"
    wanted: list[str] = []
    if default:
        wanted.append(default)
    for value in (llm.get("roles") or {}).values():
        wanted += value if isinstance(value, list) else [value]
    wanted += list((llm.get("stages") or {}).values())
    for stage in campaign.get("stages", []):
        if stage.get("llm"):
            wanted.append(stage["llm"])
    used: dict[str, Any] = {}
    for name in dict.fromkeys(wanted):
        b = known[name]
        used[name] = {
            "provider": b.get("provider", "vllm"),
            "model": _envdefault(b["model"], environ),
            "base_url": _envdefault(b["base_url"], environ),
            "max_tokens": _cap(b["max_tokens"], environ),
            "key": b["key"],
            "verified": b.get("verified"),
            "overrides": {},
        }
    if default:
        act = used[default]
        for field, var in ENGINE_OVERRIDES.items():
            if environ.get(var) and act[field]["source"] != f"env:{var}":
                if field == "max_tokens":
                    act[field] = {"value": int(environ[var]), "source": f"env:{var}", "unresolved": []}
                else:
                    act[field] = {"value": environ[var], "source": f"env:{var}", "unresolved": []}
                act["overrides"][field] = var
        missing = act["model"]["unresolved"] + act["base_url"]["unresolved"] + act["max_tokens"]["unresolved"]
        if missing:
            raise BindingError(
                f"LLM binding {default!r} ({source}) needs these environment variables set: {', '.join(sorted(set(missing)))}"
            )
    return {
        "used": used,
        "default": default,
        "default_source": source,
        "roles": llm.get("roles") or {},
        "stages": llm.get("stages") or {},
    }


def active_uses(campaign: dict) -> set[str]:
    """`uses` of stages that would actually run (DFT-gated stages drop out while DFT is off)."""
    dft_on = bool(((campaign.get("resources") or {}).get("dft") or {}).get("enabled"))
    return {
        u
        for st in campaign.get("stages", [])
        if dft_on or not st.get("requires_flag")
        for u in st.get("uses") or []
    }


def overlay_needed(ov: dict, campaign: dict) -> bool:
    """Is a container overlay needed by a stage that would run? An overlay with `backend` (e.g. mace) is skipped when every
    matching mlip stage declares a different `mlip_backend` (e.g. hydragnn); a stage without `mlip_backend` is assumed to need it."""
    needed_for = set(ov.get("needed_for") or [])
    if not needed_for:
        return True
    dft_on = bool(((campaign.get("resources") or {}).get("dft") or {}).get("enabled"))
    for st in campaign.get("stages", []):
        if not (dft_on or not st.get("requires_flag")) or not needed_for & set(st.get("uses") or []):
            continue
        backend = st.get("mlip_backend")
        if not ov.get("backend") or backend is None or backend == ov["backend"]:
            return True
    return False


def sharing_pairs(res: dict) -> set[frozenset[str]]:
    """Pairs of enabled pools that share nodes, from mlip/train `shares_nodes_with`."""
    enabled = {"mlip"} if res.get("mlip") else set()
    if (res.get("dft") or {}).get("enabled"):
        enabled.add("dft")
    if (res.get("train") or {}).get("enabled"):
        enabled.add("train")
    pairs: set[frozenset[str]] = set()
    for owner in ("mlip", "train"):
        for other in (res.get(owner) or {}).get("shares_nodes_with") or []:
            if owner in enabled and other in enabled:
                pairs.add(frozenset((owner, other)))
    return pairs


def allocation_nodes(campaign: dict) -> int:
    res = campaign.get("resources") or {}
    dft = res.get("dft") or {}
    pairs = sharing_pairs(res)
    nodes = 0
    if dft.get("enabled"):
        nodes += int(dft.get("job_groups", 1)) * int(dft.get("nodes_per_job", 1))
        # mlip/train on a dft node add nothing; otherwise they need their own node
        mlip_extra = 1 if frozenset(("mlip", "dft")) not in pairs else 0
    else:
        mlip_extra = 1
    if res.get("mlip"):
        nodes += mlip_extra
    train = res.get("train") or {}
    if train.get("enabled"):
        if not any("train" in p for p in pairs):
            nodes += int(train.get("nodes", 1))
    if not res.get("mlip") and not nodes:
        nodes = 1
    return max(nodes, 1)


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
                    "api_key_env": b["key"].get("env"),
                }
                for name, b in bindings["used"].items()
            ]
        }
    mlip = res.get("mlip")
    dft = res.get("dft") or {}
    dft_on = bool(dft.get("enabled"))
    train = res.get("train") or {}
    pairs = sharing_pairs(res)
    if mlip:
        pools["mlip"] = {
            "nodes": 1,
            "devices": int(mlip.get("gpus", geo["devices_per_node"])),
        }
        if mlip.get("max_concurrent"):
            pools["mlip"]["max_concurrent"] = int(mlip["max_concurrent"])
    if dft_on:
        shared_dft = any("dft" in p for p in pairs)
        pool: dict[str, Any] = {
            "nodes": "all" if shared_dft else int(dft.get("job_groups", 1)) * int(dft.get("nodes_per_job", 1)),
            "devices": "all",
            "nodes_per_job": int(dft.get("nodes_per_job", 1)),
        }
        for key in ("ranks_per_device", "threads_per_rank", "max_concurrent"):
            if dft.get(key):
                pool[key] = int(dft[key])
        pools["dft"] = pool
    if train.get("enabled"):
        # Engine pool `training`: one fine-tune process; devices = gpus (HydraGNN needs 1).
        shared_train = any("train" in p for p in pairs)
        pools["training"] = {"nodes": 1 if shared_train else int(train.get("nodes", 1)), "devices": int(train["gpus"])}
    pool_name = {"mlip": "mlip", "dft": "dft", "train": "training"}
    # Pools on the same node overlap (dft takes all devices), so sharing is transitive: the engine needs
    # share_with declared on every overlapping pair.
    groups: list[set[str]] = []
    for pair in pairs:
        merged = set(pair)
        for g in [g for g in groups if g & merged]:
            merged |= g
            groups.remove(g)
        groups.append(merged)
    pairs = {frozenset((a, b)) for g in groups for a in g for b in g if a != b}
    for pair in pairs:
        for name in pair:
            others = {pool_name[o] for o in pair if o != name}
            target = pools[pool_name[name]]
            target["share_with"] = sorted(set(target.get("share_with", [])) | others)
    return {
        "preview": {"nodes": allocation_nodes(campaign)},
        "resources": {"launcher": geo["launcher"], "geometry": geometry, "pools": pools},
    }


LAUNCH_PLAN_SCHEMA = "ai4s-launch-plan/1"
# The fixed 1-node `-npool 8` shape (8 ranks per node) is validated only up to this many atoms. Campaign owner's measurements (Max, reported 2026-12):
# at 250 atoms the host runs out of memory (8 ranks per node, about 494 GB peak per rank); at 432 atoms a 32-bit record overflows with 3 ranks per pool
# and pw.x stops in open_buffer. Above it a validated workloads row (more than 1 node) is required. Kept equal to LUX_FIXED_SHAPE_MAX_ATOMS in
# campaigns/w-alloy-lux/deployments-lux/setup/lux-launch-plan.sh (test_launch_plan.py).
FIXED_SHAPE_MAX_ATOMS = 128


class UnvalidatedShapeError(KeyError):
    """No validated launch-plan row for a cell above FIXED_SHAPE_MAX_ATOMS: the fixed 1-node shape is refused, never inherited."""

    def __str__(self) -> str:  # KeyError would repr() the message
        return str(self.args[0])


def refusal_message(n_atoms: int, why: str) -> str:
    return (f"REFUSED: {n_atoms}-atom cell: {why}. The fixed 1-node npool-8 shape (8 ranks per node) is validated only up to {FIXED_SHAPE_MAX_ATOMS} atoms; "
            "above that it fails two ways (campaign owner's measurements, Max): at 250 atoms the host runs out of memory (8 ranks per node, about 494 GB peak "
            "per rank); at 432 atoms a 32-bit record overflows with 3 ranks per pool and pw.x stops in open_buffer. A validated launch-plan row "
            "(resources.dft.workloads: n_atoms, nodes > 1, npool, walltime) is required for this size, or use matsim-agents' size-aware layout. "
            "Sizes between rows do not inherit the 1-node shape.")


def launch_plan(site: dict, campaign: dict) -> dict[str, Any]:
    """Per-workload launch settings for the DFT pool, keyed by (n_atoms, n_kpoints), not by stage name.

    One row per ``resources.dft.workloads`` entry plus a default row (``n_atoms`` null) built from the
    ``resources.dft`` defaults, so one plan serves a size ladder as well as a single large cell. Settings that the
    campaign does not declare are null (the consumer then keeps its own literal default). Nothing reads this artifact
    yet; it is a declaration, not a submission.
    """
    geo = site["node_geometry"]
    dft = (campaign.get("resources") or {}).get("dft") or {}
    devices = int(geo["devices_per_node"])
    rpd = int(dft.get("ranks_per_device", 1))

    def row(n_atoms: int | None, n_kpoints: int | None, over: dict, source: str) -> dict[str, Any]:
        nodes = int(over.get("nodes", dft.get("nodes_per_job", 1)))
        rpn = int(over.get("ranks_per_node", devices * rpd))
        pick = lambda key: over.get(key, dft.get(key))  # noqa: E731
        return {
            "n_atoms": n_atoms,
            "n_kpoints": n_kpoints,
            "nodes": nodes,
            "ranks_per_node": rpn,
            "ranks": nodes * rpn,
            "npool": pick("npool"),
            "walltime": pick("walltime"),
            "mem": pick("mem"),
            "omp": pick("threads_per_rank"),
            "source": source,
        }

    rows: list[dict[str, Any]] = []
    if dft:
        rows.append(row(None, None, {}, "resources.dft"))
        for w in sorted(dft.get("workloads") or [], key=lambda w: (w["n_atoms"], w.get("n_kpoints") or 0)):
            rows.append(row(w["n_atoms"], w.get("n_kpoints"), w, "resources.dft.workloads"))
    return {
        "schema": LAUNCH_PLAN_SCHEMA,
        "campaign": campaign["name"],
        "site": site["name"],
        "engine_commit": campaign["engine"]["commit"],
        "dft_enabled": bool(dft.get("enabled")),
        "devices_per_node": devices,
        "partition": (site.get("scheduler") or {}).get("partition"),
        "fixed_shape_max_atoms": FIXED_SHAPE_MAX_ATOMS,
        "workloads": rows,
    }


_SITE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SITE_VALUE = re.compile(r"^[A-Za-z0-9_./:=+,@%-]*$")


def site_launch_records(site: dict) -> list[str]:
    """Tab-separated records of the site launch facts (modules, launch env, unset, srun flags, memory) for lux-qe-env.sh.

    Plain text so the job script needs no Python on the compute node. Names must be identifiers and values simple
    characters; anything else is dropped (the script then keeps its literal for that item). Empty list = nothing declared.
    """
    out: list[str] = []
    ok = lambda name, val: bool(_SITE_NAME.match(name)) and bool(_SITE_VALUE.match(val))  # noqa: E731
    for m in site.get("modules") or []:
        if ok(m["env"], m["default"]) and m["default"]:
            out.append(f"module\t{m['env']}\t{m['default']}")
    launch = site.get("launch") or {}
    for k in ("ranks_per_node", "max_omp_threads"):
        if launch.get(k) is not None:
            out.append(f"scalar\t{k}\t{int(launch[k])}")
    for k, v in (launch.get("cpu_bind") or {}).items():
        if ok(k, str(v)):
            out.append(f"scalar\tcpu_bind_{k}\t{v}")
    for f in launch.get("srun_flags") or []:
        if ok("x", f):
            out.append(f"srun_flag\t{f}")
    for k, v in (launch.get("env") or {}).items():
        if ok(k, str(v)):
            out.append(f"env\t{k}\t{v}")
    for k in launch.get("unset") or []:
        if ok(k, ""):
            out.append(f"unset\t{k}")
    mem = (site.get("memory") or {}).get("srun_mem")
    if mem is not None and ok("x", str(mem)):
        out.append(f"scalar\tsrun_mem\t{mem}")
    return out


AGENT_KIND_ALIASES = {"optimize": "optimizer"}  # pre-2026-12-07 spelling; schema still accepts it


def agents_listing(campaign: dict) -> list[dict[str, Any]]:
    """Flat, read-only list of declared (inert) agent hooks: where, name, kind, scope, resolved stage ids, settings keys."""
    stage_ids = [s["id"] for s in campaign.get("stages", [])]
    rows: list[dict[str, Any]] = []
    places = [("campaign", "campaign", campaign.get("agents") or [])]
    places += [(f"stage:{s['id']}", "stage", s.get("agents") or []) for s in campaign.get("stages", [])]
    for where, level, agents in places:
        for a in agents:
            scope = a.get("scope", "stage" if level == "stage" else "campaign")
            if scope == "campaign":
                attached = list(stage_ids)
            elif scope == "group":
                attached = list(a.get("targets") or [])
                if level == "stage" and where.split(":", 1)[1] not in attached:
                    attached.insert(0, where.split(":", 1)[1])
            else:
                attached = [where.split(":", 1)[1]]
            rows.append({"declared_at": where, "name": a["name"], "kind": AGENT_KIND_ALIASES.get(a["kind"], a["kind"]), "scope": scope,
                         "stages": attached, "settings_keys": sorted(a.get("settings") or {}),
                         "intent": a.get("intent"), "authority": a.get("authority"), "placement": a.get("placement") or "login"})
    return rows


def telemetry_listing(site: dict, campaign: dict) -> list[dict[str, Any]]:
    """Per-stage telemetry resolution: stage > campaign > site > built-in none, then the placement check.

    placement: a login stage that submits no compute job -> `login`; sbatch/wrapper, or a login stage with `compute: true` (its script
    submits the job) -> `lux_compute` (lux_k8s is a placeholder no stage maps to yet).
    A placement whose `supports` lacks the requested source downgrades the effective value to none and records the placement reason.
    """
    site_t = site.get("telemetry") or {}
    om = site_t.get("omnistat") or {}
    camp_t = campaign.get("telemetry") or {}
    placements = site_t.get("placements") or {}
    rows: list[dict[str, Any]] = []
    for s in campaign.get("stages", []):
        st = s.get("telemetry")
        reason = None
        if st is not None:
            requested, source = ("omnistat" if st["omnistat"] else "none"), "stage"
            reason = st.get("reason")
        elif "default" in camp_t:
            requested, source = camp_t["default"], "campaign"
        elif "default" in site_t:
            requested, source = site_t["default"], "site"
        else:
            requested, source = "none", "builtin"
        interval = (st or {}).get("interval_s") or camp_t.get("interval_s") or om.get("interval_s") or 10
        mode = s.get("mode") or ("sbatch" if s.get("compute") else "login")
        placement = "login" if mode == "login" and not s.get("compute") else "lux_compute"
        place = placements.get(placement)
        supported = ("omnistat" in place.get("supports", [])) if place is not None else (placement != "login" and bool(om))
        effective = requested
        if requested != "none" and not supported:
            effective = "none"
            reason = (place or {}).get("reason") or f"placement {placement} does not support {requested}"
        rows.append({"stage": s["id"], "mode": mode, "placement": placement, "requested": requested, "effective": effective,
                     "source": source, "interval_s": int(interval), "reason": reason})
    return rows


def lookup_workload(plan: dict, n_atoms: int, n_kpoints: int | None = None) -> dict[str, Any]:
    """Best row for a workload: exact (n_atoms, n_kpoints), else n_atoms with no k-point key, else the default row.

    The default row is the fixed 1-node shape: it is returned only for cells up to FIXED_SHAPE_MAX_ATOMS. Above that a missing row raises
    UnvalidatedShapeError (a size between two rows never inherits the 1-node shape), and so does a row that is itself the 1-node shape."""
    rows = plan["workloads"]
    limit = int(plan.get("fixed_shape_max_atoms", FIXED_SHAPE_MAX_ATOMS))
    for want in ((n_atoms, n_kpoints), (n_atoms, None)):
        for r in rows:
            if r["n_atoms"] is not None and (r["n_atoms"], r["n_kpoints"]) == want:
                if n_atoms > limit and int(r["nodes"]) == 1:
                    raise UnvalidatedShapeError(refusal_message(n_atoms, f"the plan row is the fixed 1-node shape ({r.get('source')})"))
                return r
    if n_atoms > limit:
        raise UnvalidatedShapeError(refusal_message(n_atoms, "no validated launch-plan row for this size"))
    for r in rows:
        if r["n_atoms"] is None:
            return r
    raise KeyError(f"no launch-plan row for n_atoms={n_atoms}")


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
        if not overlay_needed(ov, campaign):
            continue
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
        put("MATSIM_LLM_PROVIDER", b["provider"], f"binding:{default}")
        put("MATSIM_LLM_MODEL", b["model"]["value"], f"binding:{default}")
        url_var = "MATSIM_MAG_BASE_URL" if b["provider"] == "mag" else "MATSIM_VLLM_BASE_URL"
        put(url_var, b["base_url"]["value"], f"binding:{default}")
        put("MATSIM_VLLM_MAX_TOKENS", str(b["max_tokens"]["value"]), f"binding:{default}")
    for name, spec in (campaign.get("inputs") or {}).items():
        if spec.get("default"):
            var = spec.get("env", name)
            if environ.get(var):  # the CLI environment wins (to_shell never overrides a set variable)
                put(var, environ[var], f"env:{var}")
                continue
            text, missing = expand(spec["default"], environ)
            put(var, None if missing else text, "campaign-default")
    scf_profile = (campaign.get("engine") or {}).get("scf_profile")
    if scf_profile:  # a NAME only; the engine owns the values (never rendered or applied here)
        put("AI4S_SCF_PROFILE", scf_profile, "campaign.engine.scf_profile")
    cap = campaign.get("node_hour_cap")
    if cap is not None:  # Studio's cap wins (see STUDIO_WINS): exported only when the campaign declares one
        put("MATSIM_MAX_NODE_HOURS", f"{cap:g}", "campaign.node_hour_cap")
        put("AI4S_NODE_HOUR_CAP", f"{cap:g}", "campaign.node_hour_cap")
    res = campaign.get("resources") or {}
    mlip = res.get("mlip") or {}
    for name in mlip.get("gpus_env") or []:
        put(name, str(mlip["gpus"]), "campaign.resources.mlip.gpus")
    return out


# Variables where the campaign declaration beats an inherited value (Studio's node-hour cap is authoritative).
STUDIO_WINS = frozenset({"MATSIM_MAX_NODE_HOURS", "AI4S_NODE_HOUR_CAP"})


def to_shell(env: dict[str, dict]) -> str:
    """Shell exports where an already-set variable (CLI environment) wins, except STUDIO_WINS (always exported; a different inherited value is reported)."""
    lines = []
    for name, item in sorted(env.items()):
        v = shlex.quote(item["value"])
        if name in STUDIO_WINS:
            lines.append(f'if [ -n "${{{name}:-}}" ] && [ "${{{name}}}" != {v} ]; then echo "note: {name}=${{{name}}} replaced by the campaign node_hour_cap {v}" >&2; fi; export {name}={v}')
        else:
            lines.append(f'if [ -z "${{{name}:-}}" ]; then export {name}={v}; fi')
    return "\n".join(lines)


def container_info(site: dict, campaign: dict, environ: dict[str, str]) -> dict[str, Any]:
    """Image/SIF/overlay facts for the launcher (paths only; nothing is pulled here)."""
    cont = site.get("containers") or {}
    if not cont.get("sif"):
        return {}
    sif = _envdefault(cont["sif"], environ)["value"]
    cache = _envdefault(cont["cache_dir"], environ)["value"] if cont.get("cache_dir") else None
    image = _envdefault(cont["image"], environ)["value"] if cont.get("image") else None
    fallback = _envdefault(cont["fallback_image"], environ)["value"] if cont.get("fallback_image") else None
    fb_sif = None
    if fallback and cache:
        fb_sif = f"{cache}/pytorch_{fallback.rsplit(':', 1)[-1]}.sif"
    overlays = {}
    for name, ov in (cont.get("overlays") or {}).items():
        needed = overlay_needed(ov, campaign)
        path = _envdefault(ov, environ)["value"]
        overlays[name] = {"env": ov["env"], "path": path, "needed": needed}
    return {"sif": sif, "image": image, "fallback_image": fallback, "fallback_sif": fb_sif, "cache_dir": cache, "overlays": overlays}


def _host(url: str | None) -> str | None:
    if not url:
        return None
    from urllib.parse import urlparse

    p = urlparse(url)
    return f"{p.hostname}:{p.port}" if p.port else p.hostname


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
                "max_tokens": b["max_tokens"]["value"],
                "overrides": b["overrides"],
                "key_env": b["key"].get("env"),
                "key_file_env": b["key"].get("file_env"),
                "verified": b["verified"],
                "unresolved": b["model"]["unresolved"] + b["base_url"]["unresolved"],
                "host": _host(b["base_url"]["value"]),
            }
            for n, b in bindings["used"].items()
        },
        "default_binding": bindings["default"],
        "default_binding_source": bindings["default_source"],
        "env": render_env(site, campaign, bindings, environ),
        "container": container_info(site, campaign, environ),
        "resources_plan": render_resources(site, campaign, bindings),
        "stages": campaign["stages"],
        "inputs": campaign.get("inputs") or {},
        **({"node_hour_cap": campaign["node_hour_cap"]} if campaign.get("node_hour_cap") is not None else {}),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ai4s_validate.campaign_render")
    p.add_argument("campaign", type=Path)
    p.add_argument("what", choices=("summary", "json", "env", "resources", "get", "launch-plan", "site-launch", "agents", "telemetry"))
    p.add_argument("key", nargs="?", help="for `get`: dotted path into the summary; for `telemetry`: a stage id")
    p.add_argument("--out", type=Path, help="for `launch-plan`/`site-launch`: write the output here instead of stdout")
    a = p.parse_args(argv)
    if a.what == "agents":
        _site, campaign = load_layers(a.campaign)
        rows = agents_listing(campaign)
        if not rows:
            print("no agents declared (agents: hooks are inert; nothing consumes them)")
        for r in rows:
            print(f"{r['declared_at']}: {r['name']} kind={r['kind']} scope={r['scope']} stages={','.join(r['stages'])} settings={','.join(r['settings_keys']) or '-'}"
                  + (f" authority={r['authority']}" if r["authority"] else "") + (f" intent={r['intent']!r}" if r["intent"] else ""))
        return 0
    if a.what == "telemetry":
        site, campaign = load_layers(a.campaign)
        rows = telemetry_listing(site, campaign)
        if a.key:
            match = [f"{r['effective']} {r['interval_s']}" for r in rows if r["stage"] == a.key]
            if not match:
                print(f"unknown stage: {a.key}", file=sys.stderr)
                return 2
            print(match[0])
            return 0
        for r in rows:
            why = f" reason={r['reason']}" if r["reason"] else ""
            print(f"{r['stage']}: placement={r['placement']} requested={r['requested']} effective={r['effective']} source={r['source']} interval_s={r['interval_s']}{why}")
        return 0
    if a.what == "site-launch":
        site, _campaign = load_layers(a.campaign)
        text = "".join(r + "\n" for r in site_launch_records(site))
        if a.out:
            a.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    if a.what == "launch-plan":
        site, campaign = load_layers(a.campaign)
        text = json.dumps(launch_plan(site, campaign), indent=2) + "\n"
        if a.out:
            a.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    try:
        s = summarize(a.campaign)
    except BindingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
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
        if s["default_binding"]:
            b = s["bindings"][s["default_binding"]]
            ov = f" engine-env overrides: {', '.join(sorted(b['overrides'].values()))}" if b["overrides"] else ""
            print(f"ACTIVE LLM binding: {s['default_binding']} ({s['default_binding_source']}) host={b['host']} model={b['model']} cap={b['max_tokens']} verified={b['verified']}{ov}")
        for n, b in s["bindings"].items():
            flag = " (default)" if n == s["default_binding"] else ""
            print(f"binding {n}{flag}: model={b['model']} url={b['base_url']} cap={b['max_tokens']} verified={b['verified']} unresolved={b['unresolved']}")
        for name, item in s["env"].items():
            print(f"env {name}={item['value']}  [{item['source']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
