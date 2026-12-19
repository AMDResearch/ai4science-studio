#!/usr/bin/env bash
# Stage offline_checks (guide step 2): validate, plan, offline pytest subset. CPU only, login node. Submits nothing.
# Writes nothing outside OUTPUT_DIR logs. Run via tools/hpc/campaign_launch.sh (sets the env).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
APP="${PROJECT_ROOT}/examples/fusion_bcc_1024/application.yaml"
mkdir -p "${OUTPUT_DIR}/logs"
matsim_agents validate "${APP}" 2>&1 | tee "${OUTPUT_DIR}/logs/validate.log"
matsim_agents plan "${APP}" 2>&1 | tee "${OUTPUT_DIR}/logs/plan.log"
"${MATSIM_PY}" - <<'PY' 2>&1 | tee "${OUTPUT_DIR}/logs/pytest.log"
import sys
import types
from pathlib import Path

import pytest

package = types.ModuleType("tests")
package.__path__ = [str(Path.cwd() / "tests")]
sys.modules["tests"] = package
raise SystemExit(pytest.main([
    "tests/test_applications.py", "tests/test_full_supercell_campaign.py",
    "tests/test_radiation_e2e_synthetic.py", "-q", "-p", "no:cacheprovider",
]))
PY
echo "offline_checks done: logs in ${OUTPUT_DIR}/logs"
