"""Validate layered campaigns (campaigns/*/campaign.yaml) and site overlays (sites/*.yaml)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

from jsonschema import Draft202012Validator

from ai4s_validate.campaign_render import FIXED_SHAPE_MAX_ATOMS, allocation_nodes, load_yaml_file
from ai4s_validate.findings import Finding, Result

# Physics belongs to the engine (matsim-agents). Studio campaigns and sites must
# not carry any of these keys at any depth.
PHYSICS_KEYS = frozenset(
    {
        "ecutwfc", "ecutwfc_ry", "ecutrho", "ecutrho_ry", "kpts", "kpoints", "k_points",
        "k_spacing", "conv_thr", "conv_thr_ry", "degauss", "degauss_ry", "smearing",
        "mixing_beta", "mixing", "hubbard", "hubbard_u", "pseudopotentials", "pseudo_dir",
        "composition", "supercell", "lattice_parameter", "force_gate", "force_threshold",
        "fmax", "magnetism", "starting_magnetization", "protocol", "neb_images", "qe",
    }
)
ACCOUNT_KEYS = frozenset({"account", "accounts", "slurm_account"})
SBATCH_ACCOUNT_LITERAL = re.compile(r"(?:^|\s)(?:-A|--account)(?:=|\s+)(?!\$|\"\$)[A-Za-z0-9_]+")


def _schema(root: Path, name: str) -> Draft202012Validator:
    with (root / "schemas" / name).open(encoding="utf-8") as fh:
        return Draft202012Validator(json.load(fh))


def _walk(node: Any, path: str = "") -> Iterator[tuple[str, str, Any]]:
    """Yield (dotted path, key, value) for every mapping entry."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            yield here, str(key), value
            yield from _walk(value, here)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _walk(item, f"{path}[{i}]")


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _check_forbidden(data: dict, rel: str, result: Result, *, allow_account_block: bool) -> None:
    for path, key, _value in _walk(data):
        if key.lower() in PHYSICS_KEYS:
            result.add(Finding("error", "campaign-physics-value", f"{path}: physics values belong to the engine, not Studio", file=rel))
        if key.lower() in ACCOUNT_KEYS and not (allow_account_block and path == "scheduler.account"):
            result.add(Finding("error", "campaign-account-hardcoded", f"{path}: the Slurm account is a per-job parameter, not config", file=rel))
    for text in _strings(data):
        if SBATCH_ACCOUNT_LITERAL.search(text):
            result.add(Finding("error", "campaign-account-hardcoded", f"literal sbatch account in {text!r}", file=rel))


def check_site(root: Path, path: Path, result: Result) -> dict | None:
    rel = str(path.relative_to(root))
    try:
        data = load_yaml_file(path)
    except Exception as exc:  # noqa: BLE001
        result.add(Finding("error", "site-yaml", str(exc), file=rel))
        return None
    schema_ok = True
    for err in _schema(root, "site.schema.json").iter_errors(data):
        schema_ok = False
        loc = "/".join(str(p) for p in err.absolute_path) or "(root)"
        result.add(Finding("error", "site-schema", f"{loc}: {err.message}", file=rel))
    if not schema_ok:
        # Campaign checks index into the site (e.g. scheduler.gpus_per_node); an invalid site would
        # raise there instead of returning findings, so it is reported here and not handed on.
        return None
    if data.get("name") != path.stem:
        result.add(Finding("error", "site-name", f"name {data.get('name')!r} must equal file stem {path.stem!r}", file=rel))
    _check_forbidden(data, rel, result, allow_account_block=True)
    acct = (data.get("scheduler") or {}).get("account") or {}
    if acct.get("default") is not None and acct["default"] not in (acct.get("allowed") or []):
        result.add(Finding("error", "site-account-default", f"scheduler.account.default {acct['default']!r} is not in allowed {acct.get('allowed')}", file=rel))
    return data


def check_campaign(root: Path, path: Path, sites: dict[str, dict | None], result: Result) -> None:
    rel = str(path.relative_to(root))
    try:
        data = load_yaml_file(path)
    except Exception as exc:  # noqa: BLE001
        result.add(Finding("error", "campaign-yaml", str(exc), file=rel))
        return
    schema_ok = True
    for err in _schema(root, "campaign.schema.json").iter_errors(data):
        schema_ok = False
        loc = "/".join(str(p) for p in err.absolute_path) or "(root)"
        code = "campaign-pin" if loc == "engine/commit" else "campaign-schema"
        msg = err.message
        if loc == "agents" and isinstance(data.get("agents"), dict):
            msg = "top-level `agents` is now the list of declared agents; the campaign_agents driver settings (admission, cycle_shared_stages, resubmit_states, max_resubmits, mlip_stage_job, max_concurrent_per_task) moved into `execution_policy` (the old object layout is no longer accepted)"
        result.add(Finding("error", code, f"{loc}: {msg}", file=rel))
    _check_forbidden(data, rel, result, allow_account_block=False)
    if not schema_ok:
        return

    if data["name"] != path.parent.name:
        result.add(Finding("error", "campaign-name", f"name {data['name']!r} must equal directory {path.parent.name!r}", file=rel))

    site = sites.get(data["site"])
    if data["site"] not in sites:
        result.add(Finding("error", "campaign-site", f"site {data['site']!r}: no sites/{data['site']}.yaml", file=rel))
    bindings = set(((site or {}).get("llm") or {}).get("bindings") or {})

    ids = [s["id"] for s in data["stages"]]
    todo: list[str] = []
    blocked: list[str] = []
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        result.add(Finding("error", "campaign-stage-id", f"duplicate stage id {dup!r}", file=rel))
    llm = data.get("llm") or {}
    refs = [("llm.default", llm["default"])] if llm.get("default") else []
    refs += [(f"llm.roles.{k}", name) for k, v in (llm.get("roles") or {}).items()
             for name in (v if isinstance(v, list) else [v])]
    refs += [(f"llm.stages.{k}", v) for k, v in (llm.get("stages") or {}).items()]
    for k in llm.get("stages") or {}:
        if k not in ids:
            result.add(Finding("error", "campaign-stage-id", f"llm.stages.{k}: no such stage", file=rel))
    for s in data["stages"]:
        if s.get("llm"):
            refs.append((f"stages.{s['id']}.llm", s["llm"]))
        for nxt in s.get("required_for_next") or []:
            if nxt not in ids:
                result.add(Finding("error", "campaign-stage-id", f"stage {s['id']!r}: required_for_next {nxt!r} unknown", file=rel))
        script = s.get("script")
        if script and not (root / script).is_file():
            result.add(Finding("error", "campaign-script", f"stage {s['id']!r}: script {script!r} does not exist", file=rel))
        if script and not os.access(root / script, os.X_OK):
            result.add(Finding("error", "campaign-script", f"stage {s['id']!r}: script {script!r} is not executable", file=rel))
        if s.get("blocked"):
            blocked.append(f"{s['id']} ({s['blocked']})")
        if script is None and "script" in s:
            todo.append(s["id"])
    if blocked:
        result.add(Finding("info", "campaign-stage-blocked", "declared blocked: " + "; ".join(blocked), file=rel))
    if todo:
        result.add(Finding("info", "campaign-stage-todo", f"stage script declared TODO: {', '.join(todo)}", file=rel))
    if site is not None:
        for where, name in refs:
            if name not in bindings:
                result.add(Finding("error", "campaign-binding", f"{where}: binding {name!r} not in sites/{data['site']}.yaml", file=rel))

    res = data.get("resources") or {}
    dft = res.get("dft") or {}
    groups = int(dft.get("job_groups", 1))
    if dft.get("max_concurrent") and int(dft["max_concurrent"]) > groups:
        result.add(Finding("error", "campaign-resources", f"dft.max_concurrent {dft['max_concurrent']} exceeds job_groups {groups} (engine rejects this)", file=rel))
    _check_dft_plan(dft, site, rel, result)
    if site is not None:
        per_node = site["scheduler"]["gpus_per_node"]
        gpus = (res.get("mlip") or {}).get("gpus")
        if gpus and gpus > per_node:
            result.add(Finding("error", "campaign-resources", f"mlip.gpus {gpus} exceeds site gpus_per_node {per_node}", file=rel))
        mc = (res.get("mlip") or {}).get("max_concurrent")
        if mc and gpus and mc > gpus:
            result.add(Finding("error", "campaign-resources", f"mlip.max_concurrent {mc} exceeds mlip.gpus {gpus}", file=rel))
    if not dft.get("enabled"):
        gated_flags = [s["id"] for s in data["stages"] if s.get("requires_flag")]
        if gated_flags:
            result.add(Finding("info", "campaign-gated", f"dft.enabled is false; gated stages skipped: {', '.join(gated_flags)}", file=rel))
    _check_uses(data, site, rel, result)
    _check_agents(data, ids, rel, result)
    allocation_nodes(data)  # smoke: must not raise


def _check_dft_plan(dft: dict, site: dict | None, rel: str, result: Result) -> None:
    """Launch-plan consistency: npool must divide the rank count; workload keys must be unique."""
    seen: set[tuple[int, int | None]] = set()
    for w in dft.get("workloads") or []:
        key = (w["n_atoms"], w.get("n_kpoints"))
        if key in seen:
            result.add(Finding("error", "campaign-resources", f"resources.dft.workloads: duplicate (n_atoms, n_kpoints) {key}", file=rel))
        seen.add(key)
    for w in dft.get("workloads") or []:
        nodes = int(w.get("nodes", dft.get("nodes_per_job", 1)))
        if w["n_atoms"] > FIXED_SHAPE_MAX_ATOMS and nodes == 1:
            result.add(Finding("error", "campaign-resources", f"resources.dft.workloads[n_atoms={w['n_atoms']}]: the fixed 1-node npool-8 shape is validated only up to "
                               f"{FIXED_SHAPE_MAX_ATOMS} atoms (250 atoms: host out of memory, ~494 GB per rank; 432 atoms: 32-bit record overflow, pw.x stops in open_buffer; "
                               "campaign owner's measurements); a row above that needs more than 1 node", file=rel))
    if site is None:
        return
    devices = int(site["node_geometry"]["devices_per_node"])
    rpd = int(dft.get("ranks_per_device", 1))
    rows = [("resources.dft", int(dft.get("nodes_per_job", 1)), dft.get("npool"), devices * rpd)]
    for w in dft.get("workloads") or []:
        rows.append((f"resources.dft.workloads[n_atoms={w['n_atoms']}]", int(w.get("nodes", dft.get("nodes_per_job", 1))), w.get("npool", dft.get("npool")),
                     int(w.get("ranks_per_node", devices * rpd))))
    for where, nodes, npool, rpn in rows:
        ranks = nodes * rpn
        if rpn > devices * rpd:
            result.add(Finding("error", "campaign-resources", f"{where}: ranks_per_node {rpn} exceeds {devices} devices x {rpd} ranks/device", file=rel))
        if npool is not None and (int(npool) > ranks or ranks % int(npool)):
            result.add(Finding("error", "campaign-resources", f"{where}: npool {npool} must divide the rank count {ranks} ({nodes} node(s) x {rpn} ranks/node)", file=rel))


def _agents_key(where: str) -> str:
    """The key that holds the hooks declared at `where`: campaign level is the top-level `agents` list, a stage's is `stages.<id>.agents`."""
    return "agents" if where == "campaign" else f"{where}.agents"


def _check_agents(data: dict, ids: list[str], rel: str, result: Result) -> None:
    """Inert agent hooks (stage-level and campaign-level `agents:` lists; the campaign_agents driver settings live in `execution_policy`): ids/targets resolve, scope is consistent with where it is declared, no physics in settings."""
    places: list[tuple[str, str, list[dict]]] = [("campaign", "campaign", data.get("agents") or [])]
    places += [(f"stages.{s['id']}", "stage", s.get("agents") or []) for s in data["stages"]]
    for where, level, agents in places:
        names = [a["name"] for a in agents]
        for dup in sorted({n for n in names if names.count(n) > 1}):
            result.add(Finding("error", "campaign-agent", f"{_agents_key(where)}: duplicate agent name {dup!r}", file=rel))
        for a in agents:
            at = f"{_agents_key(where)}[{a['name']}]"
            scope = a.get("scope", "stage" if level == "stage" else "campaign")
            targets = a.get("targets")
            if level == "stage" and scope == "campaign":
                result.add(Finding("error", "campaign-agent", f"{at}: scope campaign belongs in the campaign-level agents list", file=rel))
            if level == "campaign" and scope == "stage":
                result.add(Finding("error", "campaign-agent", f"{at}: scope stage belongs on a stage; use group with targets or campaign", file=rel))
            if scope == "group" and not targets:
                result.add(Finding("error", "campaign-agent", f"{at}: scope group requires targets", file=rel))
            if scope != "group" and targets:
                result.add(Finding("error", "campaign-agent", f"{at}: targets only apply to scope group", file=rel))
            for t in targets or []:
                if t not in ids:
                    result.add(Finding("error", "campaign-agent", f"{at}: target {t!r} is not a stage id", file=rel))
            for path, key, _value in _walk(a.get("settings") or {}, f"{at}.settings"):
                if key.lower() in PHYSICS_KEYS:
                    result.add(Finding("error", "campaign-agent-settings", f"{path}: physics values belong to the engine, not agent settings", file=rel))


def _check_uses(data: dict, site: dict | None, rel: str, result: Result) -> None:
    res = data.get("resources") or {}
    mlip = res.get("mlip") or {}
    dft_on = bool((res.get("dft") or {}).get("enabled"))
    llm = data.get("llm") or {}
    for s in data["stages"]:
        uses = set(s.get("uses") or [])
        sid = s["id"]
        if "mlip" in uses and int(mlip.get("gpus", 0)) < 1:
            result.add(Finding("error", "campaign-uses", f"stage {sid!r} uses mlip but resources.mlip.gpus is not > 0", file=rel))
        if "dft" in uses and s.get("requires_flag") != "resources.dft.enabled":
            result.add(Finding("error", "campaign-uses", f"stage {sid!r} uses dft but is not gated by requires_flag: resources.dft.enabled", file=rel))
        if "llm" in uses and not (s.get("llm") or (llm.get("stages") or {}).get(sid) or llm.get("default")):
            result.add(Finding("error", "campaign-uses", f"stage {sid!r} uses llm but no binding is mapped (llm.default, llm.stages, stage.llm)", file=rel))
    any_mlip = any("mlip" in (s.get("uses") or []) for s in data["stages"])
    if any_mlip and site is not None:
        miopen = ((site.get("containers") or {}).get("env") or {}).get("MIOPEN_USER_DB_PATH", "")
        if not miopen.startswith("/tmp/"):
            result.add(Finding("error", "campaign-uses", "mlip stages need the site to put the MIOpen cache on node-local /tmp (containers.env.MIOPEN_USER_DB_PATH)", file=rel))
    train = res.get("train") or {}
    train_on = bool(train.get("enabled"))
    for s in data["stages"]:
        if "train" in (s.get("uses") or []) and not (train_on and int(train.get("gpus", 0)) >= 1):
            result.add(Finding("error", "campaign-uses", f"stage {s['id']!r} uses train but resources.train is not enabled with gpus > 0", file=rel))
    if train_on:
        if int(train.get("gpus", 0)) < 1:
            result.add(Finding("error", "campaign-resources", "resources.train.enabled requires gpus >= 1", file=rel))
        if "shares_nodes_with" not in train and (mlip or dft_on):
            result.add(Finding("error", "campaign-resources", "resources.train requires an explicit shares_nodes_with ([] for a dedicated node) when an mlip or dft pool exists", file=rel))
        if ("mlip" in (train.get("shares_nodes_with") or [])) != ("train" in (mlip.get("shares_nodes_with") or [])):
            result.add(Finding("error", "campaign-resources", "train/mlip node sharing must be declared on both resources.train and resources.mlip (engine requires both sides)", file=rel))
        if "dft" in (train.get("shares_nodes_with") or []) and not dft_on:
            result.add(Finding("error", "campaign-resources", "train shares nodes with dft but dft is not enabled", file=rel))
        if "mlip" in (train.get("shares_nodes_with") or []) and not mlip:
            result.add(Finding("error", "campaign-resources", "train shares nodes with mlip but resources.mlip is not declared", file=rel))
        if site is not None:
            per_node = site["scheduler"]["gpus_per_node"]
            if int(train.get("gpus", 0)) > per_node:
                result.add(Finding("error", "campaign-resources", f"train.gpus exceeds site gpus_per_node {per_node}", file=rel))
            elif "mlip" in (train.get("shares_nodes_with") or []):
                total = int(train.get("gpus", 0)) + int(mlip.get("gpus", 0))
                if total > per_node:
                    result.add(Finding("error", "campaign-resources", f"mlip.gpus + train.gpus = {total} on a shared node exceeds site gpus_per_node {per_node}", file=rel))
    elif "train" in (mlip.get("shares_nodes_with") or []):
        result.add(Finding("error", "campaign-resources", "mlip shares nodes with train but resources.train is not enabled", file=rel))
    if dft_on and mlip.get("gpus") and "shares_nodes_with" not in mlip:
        result.add(Finding("error", "campaign-resources", "dft.enabled with an mlip pool requires an explicit resources.mlip.shares_nodes_with ([dft] to share nodes, [] for separate nodes)", file=rel))


def check_campaigns(root: Path) -> Result:
    result = Result()
    sites: dict[str, dict | None] = {}
    sites_dir = root / "sites"
    if sites_dir.is_dir():
        for p in sorted(sites_dir.glob("*.yaml")):
            sites[p.stem] = check_site(root, p, result)
    camp_dir = root / "campaigns"
    if camp_dir.is_dir():
        for p in sorted(camp_dir.glob("*/campaign.yaml")):
            check_campaign(root, p, sites, result)
    return result
