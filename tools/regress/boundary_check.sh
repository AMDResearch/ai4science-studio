#!/usr/bin/env bash
# S10 + S11 for `make regress`: the boundary ratchet and the reference linter (tools/ai4s_validate/boundary.py), without the rest
# of `make check`. New hits and stale baseline entries are WARNINGS (printed, exit 0) unless --strict or AI4S_BOUNDARY_STRICT=1 (then exit 1). `--root TREE` checks another tree (pin_bump_check.sh, demos).
set -uo pipefail
HERE="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(CDPATH= cd -P -- "${HERE}/../.." && pwd -P)"
[ "${1:-}" != "--strict" ] || { export AI4S_BOUNDARY_STRICT=1; shift; }
[ "${1:-}" != "--root" ] || ROOT="$(CDPATH= cd -P -- "${2:?--root needs a dir}" && pwd -P)"
PY="${AI4S_PYTHON:-${ROOT}/.venv/bin/python}"; [ -x "${PY}" ] || PY="${HERE}/../../.venv/bin/python"; [ -x "${PY}" ] || PY=python3
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${HERE}/.." "${PY}" - "${ROOT}" <<'PY'
import sys
from pathlib import Path
from ai4s_validate.boundary import check_boundary
res = check_boundary(Path(sys.argv[1]))
for f in res.findings:
    if f.code in ("boundary-new-hit", "boundary-baseline-stale"):
        print(f"{f.level.upper()} {f.code}: {f.file}{':%d' % f.line if f.line else ''}: {f.message}", file=sys.stderr)
if res.errors:
    print(f"S10/S11 boundary: FAIL ({len(res.errors)} error(s))", file=sys.stderr)
    sys.exit(1)
print(f"S10/S11 boundary ratchet + reference linter: OK ({len([f for f in res.findings if f.code in ('boundary-new-hit','boundary-baseline-stale')])} new/stale; {len(res.warnings)} warnings incl. known rule/file groups in the baseline)")
PY
