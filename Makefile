# Validate model manifests, generated index, example scripts, and preflight --dry-run.
# Uses uv when available; otherwise a local .venv (gitignored).

export PYTHONPATH := tools
VENV ?= .venv
REQ := tools/ai4s_validate/requirements.txt

.PHONY: check check-fast fix test test-fast regress regress-engine no-inflight

ifeq ($(shell command -v uv 2>/dev/null),)
PY := $(VENV)/bin/python
RUN = $(PY)
# run a shell script with a python that has the validator deps (tools/regress/* read AI4S_PYTHON)
RUNSH = AI4S_PYTHON=$(abspath $(PY))
ensure-py:
	@if [ ! -x $(PY) ]; then python3 -m venv $(VENV) && $(VENV)/bin/pip install -q -r $(REQ); fi
else
PY := uv
RUN = uv run --with-requirements $(REQ) python
RUNSH = uv run --with-requirements $(REQ) env AI4S_PYTHON=$$(uv run --with-requirements $(REQ) python -c 'import sys; print(sys.executable)')
ensure-py:
	@true
endif

check: ensure-py
	$(RUN) -m ai4s_validate check

check-fast: ensure-py
	$(RUN) -m ai4s_validate check-fast

fix: ensure-py
	$(RUN) -m ai4s_validate fix

test: ensure-py
	$(RUN) -m unittest discover -s tools/ai4s_validate/tests -v

# Fast subset (~3 s): everything except the launcher subprocess tests (test_account_default, test_lux_qe_launch).
# `make test` is ~25 s since 2026-12-06 (was ~135-155 s: BASH_ENV on the Lux login shell sources Lmod, whose real `module`
# function shadowed the tests' fake `module`, so each lux job-script test ran real `module load` x6; the tests now drop
# BASH_ENV and BASH_FUNC_*). Wall time still varies 20-60 s with login-node load: the CPU time is ~14 s.
# the tests' fake `module`, so each lux job-script test ran real `module load` x6; the tests now drop BASH_FUNC_* from env).
FAST_TESTS := test_campaigns test_images test_site_leaks test_stage_scripts test_validate
test-fast: ensure-py
	$(RUN) -m unittest $(addprefix tools.ai4s_validate.tests.,$(FAST_TESTS))

# No-compute regression net: golden launch/wrapper/pw.out-verdict snapshots (no matsim-agents needed). Update with
# `tools/regress/run.sh --update` and review the git diff: the diff of the golden files IS the review.
regress: ensure-py
	$(RUNSH) tools/regress/run.sh

# Needs a matsim-agents checkout at the campaign pin and a python with its deps; skips with a message otherwise.
#   MATSIM_AGENTS_REPO=... MATSIM_PY=... make regress-engine        (--update via tools/regress/run_engine.sh --update)
regress-engine: ensure-py
	$(RUNSH) tools/regress/run_engine.sh

# Run-state guard: fails while walloy-*/qe-* jobs are queued/running (job scripts are sourced at run time).
no-inflight:
	tools/regress/no_inflight.sh
