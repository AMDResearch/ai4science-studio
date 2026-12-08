Fixtures for the X3 cross-check of lux_converged against matsim-agents outcome.json (pw.out and outcome.json side by side, as in a real calculation directory).
agree-*: pw.out excerpts from tests/fixtures/pwout with the outcome.json written by `matsim-agents dft write-outcome --return-code 134` at engine 966ea41b.
mismatch-*: the same files with the scf_converged field edited by hand so the two verdicts disagree. no-scf-field: scf_converged removed.
Cases without outcome.json are the flat files in tests/fixtures/pwout.
