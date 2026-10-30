# Revised analysis (v2, October 2026)

This folder holds the analysis of the **revised** manuscript. It replaces the first
version in `../analysis/`, which is kept unchanged as a record. The revision answers the
supervisor's review of 28 September and 2 October 2026.

## What changed, and why

| change | reason |
|---|---|
| **Channel eligibility rule** (E1–E3), fixed before any detection result. 60 of 81 channels are eligible. | Channels with constant training data, a constant evaluation stream, or a stream outside the training range cannot support a detectability statement. |
| **Fault generator retrained** without the 13 ineligible channels. The earlier generator is kept for comparison. | Those channels contributed 644 of the 2,000 point windows the generator was trained on. |
| **Chronological splits**: fit 70 %, early stopping 10 %, calibration 20 %. | Training, model selection, threshold calibration and evaluation must use disjoint data. |
| **Primary metric**: probability of detection within a deadline, at a controlled false-call probability. | It is a per-fault measure, independent of the prevalence that drives F1. |
| **Additive injection** x + α·w as primary; the blend of the first version is kept for comparison. | Replacing the signal inserts a jump at onset. |
| **Causal VAE score** (the window ending at t), plus a VAE trained with the standard ELBO. | The earlier score used future steps. The thesis loss collapses the posterior. |
| **Post-fault alarm analysis** and a look-back experiment. | Detectors with an input window keep alarming after a fault ends. |
| **Confirmatory real-fault validation** on 48 independent channels, with hypotheses fixed in advance. | The first version's validation was exploratory. |

## What changed in the findings

| first version (September 2026) | revised analysis |
|---|---|
| Minimum detectable fault for F1 ≥ 0.5 at 64 steps: severity 0.33 on the mean surface, 1.47 on the conservative bound. | Contours are built on the probability of detection within a deadline at a fixed false-call probability. The LSTM detects a bias of three nominal standard deviations (α ≈ 1) within 20 steps with probability 0.9 at every duration; the 95 % lower confidence contour needs α between 1.1 and 1.4. |
| For the learned fault model, detection within a deadline depends on severity, not on duration. | Holds, also for steps and noise bursts. Ramps and spike trains lose detection with duration, through their waveform. |
| 90 % detection within five steps is not reached. | Still not reached for the learned fault model, but reached for steps (α ≈ 0.95) and noise bursts (α ≈ 0.6). |
| About half of the duration benefit under point-adjust is a protocol artefact. | For steps and noise bursts, all of it comes from the faulty fraction of the evaluated stream: it vanishes at a fixed prevalence. |
| The VAE misses every fault shorter than 128 steps. | An artefact of a score that used future data and of a training loss that collapses the posterior. With a causal score and a controlled false-call probability, the VAE detects a 16-step bias before it ends with probability 0.9 at α ≈ 1.33 (LSTM: 1.00). |
| The envelope ranks real-fault detection better with a predictive severity statistic (ρ = 0.80 against 0.47; exploratory). | Not confirmed by the test fixed in advance on 48 channels: AUC 0.60 (0.42 to 0.77), Holm-adjusted p = 0.26; Brier gain 0.024 (−0.054 to 0.101), p = 0.27. Supported only for the 14 anomalies that can be placed without extrapolation (AUC 0.97). |
| A spike train is at least as good a stimulus as the generator. | Consistent with the revised analysis: on the held-out channels, neither the thesis generator nor the one retrained on the eligible channels predicted real-fault detection better than the spike train. |
| The generator under-produces the saturated excursions that make up 47 % of real point-fault windows. | The 47 % is inflated by the channels that fail the data-quality rule; on the eligible channels it is 28.5 %, against 4.4 % for the thesis generator and 12.5 % for the retrained one. |

## Protocol and integrity

- `protocol/protocol_v2_2026-10-02.md` is the analysis protocol, written before any v2
  data. Its SHA-256 (`27e7f6e1…afae4c`) was recorded on 2 October 2026.
- `protocol/protocol_v2_amendments.md` lists the amendments A1–A8 and their reasons.
- `protocol/v2_validation_code_freeze.sha256` holds the hashes of the validation code,
  recorded before any confirmatory (set I) result was computed. It also records the one
  later amendment, whose diff (`v2_validation_A8.diff`) touches only exploratory lines.

## Reproducing

```bash
export SMAP_MSL_ROOT="/path/to/archive/data/data"
bash paper/v2/analysis/run_v2_pipeline.sh --campaign   # GPU steps + analysis (~4 h)
bash paper/v2/analysis/run_v2_pipeline.sh              # analysis only, from campaign outputs
```

The campaign's raw outputs (about 700 MB of per-channel score arrays) are not committed.
`v2_campaign.py` regenerates them deterministically: same seeds and deterministic GPU
kernels. The derived results that every table and figure uses are in `results/v2/`, the
retrained generators (weights and synthetic pools) in `results/v2/generator/`, and each
channel's training diagnostics in `results/v2/channels/`. The pipeline writes the paper's
tables to `tables/` and its figures to `figures/`.

The manuscript sources are not in this repository. Without them, `v2_claims_audit.py`
checks every registered number against the result files but cannot scan the text for
unregistered numbers.

| script | role |
|---|---|
| `v2_common.py` | shared definitions: data, eligibility, splits, detectors, scores, thresholds, waveforms, injection |
| `v2_generator.py`, `v2_generator_compare.py` | retrain the fault generator (eligible channels); fidelity and saturation, old vs retrained |
| `v2_campaign.py` | per channel: train the LSTM and two VAEs, inject faults, store scores and realised fault amplitudes |
| `v2_metrics.py` | thresholds, detection within deadlines, F1 counts, detection against realised amplitude |
| `v2_envelope.py`, `v2_stats.py` | channel-mean envelopes, bootstrap, minimum-detectable-fault contours |
| `v2_secondary.py` | F1 conventions, reconciliation with the first version, VAE and detector diagnostics |
| `v2_echo.py`, `v2_echo_lookback.py` | post-fault alarm profiles; look-back experiment |
| `v2_validation.py` | real-fault validation: exploratory (held-out set H), confirmatory (set I) |
| `v2_motivation.py` | real anomalies: learned detectors against an amplitude limit check |
| `v2_tables.py`, `v2_figures.py`, `v2_paper_figures.py` | the paper's tables and figures; report figures |
| `v2_claims_audit.py`, `v2_claims_registry.py` | recompute every number quoted in the manuscript |
| `v2_vae_check.py` | the diagnostic behind amendment A3 (VAE loss weighting) |
| `checks/v2_check_pl.py`, `checks/v2_test_metrics.py` | independent brute-force recomputation of detection within a deadline and of the F1 counts for one channel |
| `checks/v2_check_pools.py` | recomputes every stored learned fault from the generator pools on disk, confirming that the campaign used the final pools |
