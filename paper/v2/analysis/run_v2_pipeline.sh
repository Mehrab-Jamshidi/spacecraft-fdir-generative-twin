#!/usr/bin/env bash
# Revised (v2) analysis, end to end. Protocol: notes/protocol_v2_2026-10-02.md and
# notes/protocol_v2_amendments.md.
#
#   export SMAP_MSL_ROOT=/path/to/SMAP_MSL/data/data     # folder with train/ and test/
#   bash analysis/run_v2_pipeline.sh            # analysis only (campaign outputs present)
#   bash analysis/run_v2_pipeline.sh --campaign # also the GPU steps (several hours)
#
# GPU steps: v2_generator.py (retrains the fault generator, ~45 min), v2_campaign.py
# (all channels, ~2-3 h on an RTX 3050 Ti), v2_echo_lookback.py (~45 min).
# Run them one at a time: two GPU jobs at once overflow 4 GB of GPU memory.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTHONIOENCODING=utf-8

if [[ "${1:-}" == "--campaign" ]]; then
  $PY v2_generator.py
  $PY v2_campaign.py
  $PY v2_echo_lookback.py
fi
$PY v2_generator_compare.py          # generator fidelity and saturation, old vs retrained
$PY v2_metrics.py                    # thresholds, per-fault detection, F1 counts
$PY v2_envelope.py                   # P_L envelopes, contours, axis effects
$PY v2_secondary.py                  # F1 conventions, reconciliation, VAE diagnostics
$PY v2_echo.py                       # post-fault alarm profiles
$PY v2_validation.py --scope all     # real-fault validation (exploratory H, confirmatory I)
$PY v2_motivation.py                 # real anomalies: LSTM vs limit check
$PY v2_tables.py                     # LaTeX tables of the paper
$PY v2_figures.py                    # report figures (results/v2/figures)
$PY v2_paper_figures.py              # paper figures (figures/)
$PY v2_claims_audit.py               # every number in the text against the results
