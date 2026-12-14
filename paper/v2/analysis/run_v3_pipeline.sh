#!/usr/bin/env bash
# Analyses added for the third version of the manuscript (November 2026), on top of the
# October campaign and analysis (run_v2_pipeline.sh). Every output is committed in
# results/v3/, so the default run only rebuilds the tables, the figures and the audit.
#
#   export SMAP_MSL_ROOT=/path/to/SMAP_MSL/data/data     # folder with train/ and test/
#   bash analysis/run_v3_pipeline.sh          # tables, figures and the claims audit
#   bash analysis/run_v3_pipeline.sh --raw    # also the analyses of the campaign's raw outputs
#   bash analysis/run_v3_pipeline.sh --gpu    # also the GPU steps (includes --raw)
#
# --raw needs results/v2/raw/ (per-channel stored scores, about 1 GB, not committed),
# which v2_campaign.py regenerates deterministically (run_v2_pipeline.sh --campaign).
# --gpu adds v3_ddpm.py (about 35 min on an RTX 3050 Ti), v3_generator_compare.py and
# v3_echo_lookback_paired.py (minutes each), v3_tstr.py and v3_tstr_controls.py (which
# retrains the classifiers of v3_tstr.py to check what they respond to). Run one GPU job at a
# time: two at once overflow 4 GB of GPU memory. Without --gpu, v3_tstr_controls.py --stored
# summarises the stored per-seed scores (results/v3/tstr_control_scores.npz).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTHONIOENCODING=utf-8
mode=${1:-}

if [[ "$mode" == "--gpu" ]]; then
  $PY v3_ddpm.py                     # diffusion fault generator (DDPM), one model per class
  $PY v3_generator_compare.py        # WGAN-GP and DDPM against the real anomaly windows
  $PY v3_echo_lookback_paired.py     # look-back experiment, paired with the clean stream
fi
if [[ "$mode" == "--raw" || "$mode" == "--gpu" ]]; then
  $PY v3_threshold_cal.py            # thresholds set on separate nominal data
  $PY v3_construction_limits.py      # spike-train ceiling, ramp amplitude, common population
  $PY v3_contours.py                 # contours on the common population; reference vs operational
  $PY v3_echo_paired.py              # post-fault alarms compared at the same timestamps
  $PY v3_echo_setH.py                # the campaign's LSTM on set H, for the look-back comparison
  $PY v3_validation_checks.py        # exact tests, reliability, base-rate and amplitude baselines
fi
if [[ "$mode" == "--gpu" ]]; then
  $PY v3_tstr.py                     # train on synthetic, test on real
  $PY v3_tstr_controls.py            # within-channel and split-only controls (retrains)
else
  $PY v3_tstr_controls.py --stored   # the same controls from the stored per-seed scores
fi
$PY v3_tables.py                     # tables/tab3_*.tex
$PY v3_paper_figures.py              # figures/fig_v3_*.pdf and .png
$PY v3_claims_audit.py               # every number of the third version against the results
