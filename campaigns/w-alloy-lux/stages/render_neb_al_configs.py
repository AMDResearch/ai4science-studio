#!/usr/bin/env python3
"""Write one NEB active-learning config per defect_neb_mlip transition.

Usage: render_neb_al_configs.py AL_PRODUCTION.yaml NEB_MLIP_SUMMARY.json OUT_DIR

Each config is the production AL config (same 10-member ensemble, acquisition and QE settings) with its `md:`
block replaced by an engine NEB strategy on that transition's endpoints (initial.extxyz, final.extxyz, as
relaxed by `neb mlip`). The ensemble's barrier disagreement is checked every NEB_UNC_INTERVAL steps.
Escalation stays mlip_only: full DFT NEB is defect_migration's job, with its own approval.
The edit is textual: the engine substitutes ${VAR} in the raw YAML, so a YAML round trip would break it.
One config per transition keeps each run independent, so they can be dispatched concurrently.
Only transitions whose MLIP NEB converged are rendered; the others are listed, never silently dropped.
"""
import json
import os
import pathlib
import re
import sys

SAMPLED_STATES = {"converged_unqualified", "qualified"}
OUT_DIR_LINE = re.compile(r"^(  out_dir: \$\{AL_OUT:\?[^}]*\})$", re.M)


def replace_md_block(text: str, block: str) -> str:
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("md:"))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"[a-z_]+:", lines[i]))
    return "".join(lines[:start]) + block + "\n" + "".join(lines[end:])


def main(al_path: str, summary_path: str, out: str) -> int:
    al_text = pathlib.Path(al_path).read_text()
    if not re.search(r"^md:", al_text, re.M) or len(OUT_DIR_LINE.findall(al_text)) != 1:
        print(f"{al_path}: expected one md: block and one loop.out_dir ${{AL_OUT...}} line", file=sys.stderr)
        return 2
    summary_file = pathlib.Path(summary_path)
    summary = json.loads(summary_file.read_text())
    out_dir = pathlib.Path(out)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refusing to overwrite {out_dir}", file=sys.stderr)
        return 2
    n_images = int(os.environ.get("NEB_N_IMAGES", "7"))  # same as config/defect-neb-mlip-lux.yaml
    interval = int(os.environ.get("NEB_UNC_INTERVAL", "20"))
    max_unc = float(os.environ.get("NEB_MAX_PATHWAY_UNC_EV", "0.1"))
    rendered, skipped = [], []
    for t in summary.get("transitions", []):
        label, state = t.get("label"), t.get("state")
        if state not in SAMPLED_STATES:
            skipped.append((label, state))
            continue
        tdir = summary_file.parent / pathlib.Path(t["record"]).parent
        initial, final = tdir / "initial.extxyz", tdir / "final.extxyz"
        if not (initial.is_file() and final.is_file()):
            skipped.append((label, "endpoints missing"))
            continue
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        block = (
            "sampling:\n"
            "  strategies:\n"
            "    - method: neb\n"
            "      parameters:\n"
            f"        initial_path: {json.dumps(str(initial))}\n"
            f"        final_path: {json.dumps(str(final))}\n"
            f"        transition_id: {json.dumps(t['transition_id'])}\n"
            f"        n_images: {n_images}\n"
            "        interpolation: idpp\n"
            "        climbing_image: true\n"
            f"        uncertainty_interval_steps: {interval}\n"
            f"        max_pathway_uncertainty_eV: {max_unc}\n"
            "escalation:\n"
            "  policy: mlip_only\n"
            f"  max_pathway_uncertainty_eV: {max_unc}\n"
        )
        text = replace_md_block(al_text, block)
        text = OUT_DIR_LINE.sub(lambda m: m.group(1)[:-1] + "}" + f"/neb-{safe}", text)
        # k per axis = ceil(18 / r) for the r x r x r conventional cell of 2 r^3 sites (al.yaml header).
        n_atoms = int(initial.read_text().split(None, 1)[0])
        r = round((n_atoms / 2) ** (1 / 3))
        k = -(-18 // r)
        text, n_k = re.subn(r'^(  AL_KPTS: )"\[[0-9, ]+\]"', rf'\1"[{k}, {k}, {k}]"', text, count=1, flags=re.M)
        if n_k != 1:
            print(f"{al_path}: no AL_KPTS default to set", file=sys.stderr)
            return 2
        header = (
            f"# NEB active learning for {label} ({t['transition_id']}), rendered by render_neb_al_configs.py.\n"
            f"# {n_atoms} atoms (tier {2 * r**3} sites): AL_KPTS default set to [{k}, {k}, {k}].\n"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"al-neb-{safe}.yaml").write_text(header + text)
        rendered.append(label)
    print(f"NEB active learning: {len(rendered)} configs in {out_dir}; {len(skipped)} transitions not sampled")
    for label, why in skipped:
        print(f"  not sampled: {label} ({why})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
