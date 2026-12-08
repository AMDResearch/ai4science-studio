#!/usr/bin/env python3
"""Normalise the campaign_manifest.json written by matsim-agents (a JSON list of prepared calculations) for golden comparison.

Dropped or replaced because they are not reproducible between runs or machines (found 2026-12-06 at matsim-agents b87b4ff):
  output_dir      node-local generation directory (random mktemp name)
  input_sha256    hash of pw.in AS GENERATED, i.e. including the random node-local pseudo path; it changes on every run
                  under PREP_LOCAL=1. The golden records sha256 of the FINAL pw.in (pseudo_dir normalised) instead
                  (sha256.txt), which is deterministic.
  git_revision    replaced by <ENGINE_REV> (a pin bump changes it everywhere; the pin line itself is in the S3 goldens)
  pseudo_dir      replaced by <PSEUDO_DIR>
  magnetic_config reduced to config_id plus a sha256 of its canonical JSON (it is ~25 kB of atom lists per entry)
usage: normalise_manifest.py campaign_manifest.json
"""
import hashlib
import json
import sys

for_drop = {"output_dir", "input_sha256"}
d = json.load(open(sys.argv[1]))
out = []
for e in d:
    e = {k: v for k, v in e.items() if k not in for_drop}
    e["git_revision"] = "<ENGINE_REV>"
    if "pseudo_dir" in e:
        e["pseudo_dir"] = "<PSEUDO_DIR>"
    mc = e.get("magnetic_config")
    if isinstance(mc, dict):
        canon = json.dumps(mc, sort_keys=True, separators=(",", ":"))
        e["magnetic_config"] = {"config_id": mc.get("config_id"), "sha256_of_canonical_json": hashlib.sha256(canon.encode()).hexdigest()}
    out.append(e)
print(json.dumps(out, indent=1, sort_keys=True))
