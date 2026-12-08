"""AI4Science Studio / matsim-agents boundary rules (docs/architecture/studio-engine-boundary.md section 7.2) and the
reference-integrity linter (S10, S11 of the 2026-12-05 separation plan).

The rules start as WARNINGS with a RATCHETING BASELINE (tools/ai4s_validate/boundary_baseline.yaml = today's hits):
  - a hit that is not in the baseline      -> WARNING boundary-new-hit   (new leakage across the boundary)
  - a baseline entry with no matching hit  -> WARNING boundary-baseline-stale (a hit was removed: shrink the baseline,
                                              `python -m ai4s_validate boundary-baseline`, so it can never come back unnoticed)
  Both become ERRORS in strict mode (AI4S_BOUNDARY_STRICT=1, or `tools/regress/boundary_check.sh --strict`). Strict is off by
  default so that branches that add such a line do not go red; rules are promoted to errors step by step later.
  - a baseline hit that is still present   -> WARNING <rule code> (one line per rule and file)
Promote a rule to an error (drop it from the baseline and make it fail) in the commit of the migration step that removes
its last hit. The key of a hit is (rule, file, normalised match text); line numbers are shown but not part of the key, so
editing unrelated lines of a script does not churn the baseline. A hit's multiplicity is the baseline `count`.

Rules (code: what is flagged; where):
  boundary-physics-file          physics keys in YAML under campaigns/** or sites/** other than campaign.yaml/site files (those have errors already)
  boundary-scheduler-literal     #SBATCH -p/-q/-N/-t/-A (long forms too) in scripts under campaigns/** and material_science/**/examples
  boundary-account-literal-any   an allowed Slurm account name (from sites/*.yaml) anywhere in campaigns/** text files
  boundary-module-literal        `module load|use` in campaigns/** and material_science/**/examples scripts
  boundary-site-path-literal     /lustre/ /ccs/ /autofs/ paths in campaigns/** files
  boundary-science-arg           science flags/keys written by campaign scripts (--ecutwfc, &SYSTEM, mixing_beta=, ...)
  boundary-engine-import         `from|import matsim_agents` in campaigns/** scripts
  boundary-science-driver        science constants (fmax=, maxiter=, ROUNDS=) in material_science/models/matsim-agents/examples/*.py
  campaign-node-source           literal NODES default in a script of a stage that uses dft while the campaign declares resources.dft
  campaign-declared-config       campaign scripts reading config/*.yaml although engine.workflow_config/application are declared
  boundary-llm-literal           127.0.0.1:<port> or a fixed MATSIM_LLM_MODEL/--llm-model in campaign and example scripts
  reference-dead-path            (S11) a path mentioning deployments-lux, config/campaign-lux.yaml or config/application-lux.yaml in docs,
                                 recipes, tests, tools, scripts that does not resolve to an existing file or directory
Not enforceable from here: anything inside the upstream matsim-agents pin.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import yaml

from ai4s_validate.campaign_render import load_yaml_file
from ai4s_validate.campaigns import PHYSICS_KEYS, _walk
from ai4s_validate.findings import Finding, Result

BASELINE_REL = "tools/ai4s_validate/boundary_baseline.yaml"
SCRIPT_SUFFIXES = (".sh", ".sbatch")
TEXT_SUFFIXES = (".sh", ".sbatch", ".yaml", ".yml", ".py", ".md", ".txt", ".json")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}

SBATCH = re.compile(r"^\s*#SBATCH\s+(?:-p|--partition|-q|--qos|-N|--nodes|-t|--time|-A|--account)(?:[=\s]|$)")
MODULE = re.compile(r"^\s*module\s+(?:load|use)\b")
SITE_PATH = re.compile(r"""/(?:lustre|ccs|autofs)/[^\s'"`),;]*""")
SCIENCE_ARG = re.compile(
    r"--ecutwfc|--ecutrho|--kpts\b|--conv-thr|--set\s+mixing|--set\s+electron_maxstep|&SYSTEM|&ELECTRONS|\bmixing_beta\s*=|\belectron_maxstep\s*=")
ENGINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+matsim_agents\b")
SCIENCE_CONST = re.compile(r"^\s*(?:fmax|maxiter|ROUNDS)\s*=")
NODES_DEFAULT = re.compile(r"""\bNODES\s*=\s*["']?\$\{NODES:-\d+\}""")
CONFIG_YAML = re.compile(r"config/[\w.-]+\.ya?ml")
LLM_LITERAL = re.compile(r"""127\.0\.0\.1:\d+|(?:MATSIM_LLM_MODEL=|--llm-model[= ])["']?[A-Za-z][\w.:/-]*""")
LUX_REF = re.compile(r"""[\w./${}<>*~@-]*(?:deployments-lux|config/campaign-lux\.yaml|config/application-lux\.yaml)[\w./${}<>*-]*""")


def _norm(text: str) -> str:
    return " ".join(text.split())[:140]


def _files(root: Path, top: str, suffixes: tuple[str, ...]) -> list[Path]:
    base = root / top
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix in suffixes and not (set(p.relative_to(root).parts) & SKIP_DIRS):
            out.append(p)
    return out


def _lines(p: Path) -> list[str]:
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


Hit = tuple[str, str, str, int]  # rule, file, match, line


def _grep(hits: list[Hit], rule: str, root: Path, files: list[Path], rx: re.Pattern[str], token: bool = False) -> None:
    for p in files:
        rel = str(p.relative_to(root))
        for i, line in enumerate(_lines(p), 1):
            for m in (rx.finditer(line) if token else [rx.search(line)]):
                if m:
                    hits.append((rule, rel, m.group(0) if token else _norm(line), i))


def collect_hits(root: Path) -> list[Hit]:
    hits: list[Hit] = []
    camp_scripts = _files(root, "campaigns", SCRIPT_SUFFIXES)
    camp_py = _files(root, "campaigns", (".py",))
    camp_text = _files(root, "campaigns", TEXT_SUFFIXES)
    ex_scripts = [p for p in _files(root, "material_science", SCRIPT_SUFFIXES + (".py",)) if "/examples/" in str(p)]
    ex_sh = [p for p in ex_scripts if p.suffix in SCRIPT_SUFFIXES]

    # boundary-physics-file
    for top in ("campaigns", "sites"):
        for p in _files(root, top, (".yaml", ".yml")):
            if p.name == "campaign.yaml" or p.parent.name == "sites":
                continue  # covered by the existing campaign-physics-value / site checks (errors)
            try:
                data = load_yaml_file(p)
            except Exception:  # noqa: BLE001
                continue
            for path, key, _v in _walk(data):
                if key.lower() in PHYSICS_KEYS:
                    hits.append(("boundary-physics-file", str(p.relative_to(root)), path, 0))
    _grep(hits, "boundary-scheduler-literal", root, camp_scripts + ex_sh, SBATCH)
    # boundary-account-literal-any
    accounts: set[str] = set()
    for sp in sorted((root / "sites").glob("*.yaml")) if (root / "sites").is_dir() else []:
        try:
            accounts |= set(((load_yaml_file(sp).get("scheduler") or {}).get("account") or {}).get("allowed") or [])
        except Exception:  # noqa: BLE001
            pass
    if accounts:
        rx = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in sorted(accounts)) + r")\b", re.I)
        _grep(hits, "boundary-account-literal-any", root, camp_text, rx, token=True)
    _grep(hits, "boundary-module-literal", root, camp_scripts + ex_sh, MODULE)
    _grep(hits, "boundary-site-path-literal", root, camp_text, SITE_PATH, token=True)
    _grep(hits, "boundary-science-arg", root, camp_scripts + camp_py, SCIENCE_ARG, token=True)
    _grep(hits, "boundary-engine-import", root, camp_scripts + camp_py, ENGINE_IMPORT)
    _grep(hits, "boundary-science-driver", root,
          [p for p in ex_scripts if p.suffix == ".py" and "matsim-agents/examples" in str(p)], SCIENCE_CONST)
    _grep(hits, "boundary-llm-literal", root, camp_scripts + ex_scripts, LLM_LITERAL, token=True)

    # campaign-node-source / campaign-declared-config
    for cp in sorted((root / "campaigns").glob("*/campaign.yaml")) if (root / "campaigns").is_dir() else []:
        try:
            data = load_yaml_file(cp)
        except Exception:  # noqa: BLE001
            continue
        has_dft = bool(((data.get("resources") or {}).get("dft")))
        eng = data.get("engine") or {}
        declared = bool(eng.get("workflow_config") or eng.get("application"))
        for s in data.get("stages") or []:
            script = s.get("script")
            sp = root / script if script else None
            if sp and sp.is_file() and has_dft and "dft" in (s.get("uses") or []):
                _grep(hits, "campaign-node-source", root, [sp], NODES_DEFAULT)
        if declared:
            base = cp.parent
            for p in [q for q in camp_scripts + camp_py if base in q.parents]:
                _grep(hits, "campaign-declared-config", root, [p], CONFIG_YAML, token=True)
    return hits


def _lux_ref_hits(root: Path) -> list[Hit]:
    """S11: dead path references to deployments-lux / the config copies."""
    hits: list[Hit] = []
    tops = ["docs", "material_science", "campaigns", "tools", "tests", ".claude", ".cursor", "sites", "schemas", "evals"]
    files = [p for t in tops for p in _files(root, t, TEXT_SUFFIXES)]
    files += [root / n for n in ("README.md", "AGENTS.md", "CLAUDE.md", "Makefile") if (root / n).is_file()]
    for p in files:
        rel = str(p.relative_to(root))
        if rel.startswith(("tests/golden/", "tests/fixtures/")) or rel == BASELINE_REL or rel == "tools/ai4s_validate/boundary.py":
            continue
        for i, line in enumerate(_lines(p), 1):
            for m in LUX_REF.finditer(line):
                tok = m.group(0).rstrip(".,;:)]'\"`")
                tok = tok.lstrip("(['\"`")
                if not tok or any(c in tok for c in "${}<>*"):
                    continue  # placeholder or glob: cannot be resolved statically
                cands = [root / tok, p.parent / tok, root / "campaigns/w-alloy-lux" / tok]
                if tok.startswith("/"):
                    cands = [Path(tok)]
                    if "ai4science-studio" not in tok:
                        continue  # absolute path on some machine: not our business
                if not any(c.exists() for c in cands):
                    hits.append(("reference-dead-path", rel, tok, i))
    return hits


def load_baseline(root: Path) -> Counter:
    path = root / BASELINE_REL
    if not path.is_file():
        return Counter()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    c: Counter = Counter()
    for e in data.get("entries") or []:
        c[(e["rule"], e["file"], e["match"])] += int(e.get("count", 1))
    return c


def write_baseline(root: Path) -> Path:
    c = Counter((r, f, m) for r, f, m, _ in collect_hits(root) + _lux_ref_hits(root))
    entries = [{"rule": r, "file": f, "match": m, "count": n} for (r, f, m), n in sorted(c.items())]
    header = (
        "# Ratcheting baseline for the boundary rules (tools/ai4s_validate/boundary.py): TODAY's hits, one entry per\n"
        "# (rule, file, match) with a count. A hit not listed here fails `make check` (boundary-new-hit); an entry listed here\n"
        "# whose hit is gone also fails (boundary-baseline-stale) so the list can only shrink. Regenerate after REMOVING hits with\n"
        "#   PYTHONPATH=tools python -m ai4s_validate boundary-baseline      (review the git diff: it must only delete lines)\n"
    )
    path = root / BASELINE_REL
    path.write_text(header + yaml.safe_dump({"version": 1, "entries": entries}, sort_keys=False, width=200), encoding="utf-8")
    return path


def check_boundary(root: Path, strict: bool | None = None) -> Result:
    if strict is None:
        strict = os.environ.get("AI4S_BOUNDARY_STRICT") == "1"
    new_level = "error" if strict else "warning"
    result = Result()
    hits = collect_hits(root) + _lux_ref_hits(root)
    base = load_baseline(root)
    if not hits and not base:
        return result
    have = Counter((r, f, m) for r, f, m, _ in hits)
    line_of: dict[tuple[str, str, str], int] = {}
    for r, f, m, ln in hits:
        line_of.setdefault((r, f, m), ln)
    per_rule_file: dict[tuple[str, str], int] = Counter()
    for key, n in have.items():
        allowed = base.get(key, 0)
        if n > allowed:
            result.add(Finding(new_level, "boundary-new-hit",
                               f"{key[0]}: new hit not in the ratchet baseline ({BASELINE_REL}): {key[2]!r}"
                               f"{' (x%d, baseline allows %d)' % (n, allowed) if allowed else ''}. "
                               "Fix it, or (only if it is an accepted, announced exception) add it to the baseline",
                               file=key[1], line=line_of.get(key) or None))
        if allowed:
            per_rule_file[(key[0], key[1])] += min(n, allowed)
    for key, allowed in sorted(base.items()):
        if have.get(key, 0) < allowed:
            result.add(Finding(new_level, "boundary-baseline-stale",
                               f"{key[0]}: baseline lists {allowed} hit(s) of {key[2]!r} but {have.get(key, 0)} exist: the hit was "
                               "removed, shrink the baseline (python -m ai4s_validate boundary-baseline)", file=key[1]))
    for (rule, f), n in sorted(per_rule_file.items()):
        result.add(Finding("warning", rule, f"{n} known boundary hit(s) (ratchet baseline; see docs/architecture/studio-engine-boundary.md 7.2)", file=f))
    return result
