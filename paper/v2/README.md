# Analysis of the journal manuscript

This folder holds the analysis of the current manuscript, *Generating and validating
synthetic fault datasets for AI-based spacecraft fault detection* (M. Jamshidi,
A. Colagrossi; in preparation; working title). It has two layers, run in this order:

- **the October 2026 campaign and analysis** (`v2_*` scripts, under the protocol in
  `protocol/`), described in the second part of this file;
- **the analyses added for the third version** (November 2026, `v3_*` scripts),
  described first.

The first version's analysis in `../analysis/` is kept unchanged as a record. Fixed
snapshots: tag `v2.0-paper-revision` (October version) and `v3.0-paper-revision` (third
version).

## Third version (November 2026)

The third version presents the work as the generation and validation of synthetic fault
datasets for AI-based fault detection: faults from four hand-specified families and from
two generative models trained on the same real anomaly windows, a WGAN-GP and a
denoising diffusion model (DDPM), are validated as a test instrument, against real
anomalies and as training data. It reuses the October campaign without rerunning it and
adds the analyses below. Their outputs are in `results/v3/`, the tables they write in
`tables/tab3_*.tex` and the figures in `figures/fig_v3_*`.

| analysis | script | result |
|---|---|---|
| Thresholds set on separate nominal data (the same quantile rule on the calibration block, and on the other unlabelled steps of the test split) | `v3_threshold_cal.py` | The channel-mean envelope barely moves (a step is detected with probability 0.9 at α = 0.95, against 0.93 to 0.94 with the reference threshold, on the same 50 channels), but the false-call probability is no longer controlled channel by channel: median 0.034, above 0.05 on 40 % of 53 channels. |
| Post-fault alarms compared with the clean stream at the same time steps | `v3_echo_paired.py`, `v3_echo_setH.py`, `v3_echo_lookback_paired.py` | No score changes once a fault has left the detector's input window (lag 63 for the LSTM, 62 for the VAE), on every channel. The long tails on constant channels are floating-point threshold flips. Alarm duration depends on the fault and the threshold and is not a memory length. |
| Limits set by the fault construction; contours on one channel population | `v3_construction_limits.py`, `v3_contours.py` | A spike train caps detection within 20 steps at 0.76 to 0.89 for faults of 32 steps or more, whatever the detector. On the 54 channels that hold every duration, the LSTM detects a step at α 0.93 to 0.95 (about 2.8 nominal standard deviations) within 20 steps with probability 0.9; the pointwise 95 % lower bound needs α 1.10 to 1.17. |
| Real-fault validation checks | `v3_validation_checks.py` | Exact permutation tests (grade-A subset: p = 0.005, 0.011 after Holm's correction, three detections), predicted against observed detection, a base-rate predictor and an amplitude-only baseline (AUC 0.86 against 0.60 for the envelope). |
| A diffusion-model fault generator | `v3_ddpm.py` | Standard DDPM (cosine schedule, 1,000 steps, one-dimensional U-Net, EMA weights) trained on the same 1,356 point and 791 contextual windows as the curated GAN, with the same exposure to real data. Weights and 2,000 windows per class in `results/v3/generator/`. |
| Generators compared | `v3_generator_compare.py` | Fréchet distance to the training windows 0.04 (DDPM) against 0.62 (curated GAN) for point windows, recall 0.96 against 0.38, but lower precision for point windows (0.60 against 0.78), 32 % near copies of the smaller contextual set, and about 5,000 times the sampling cost. Neither covers unseen anomalies well. |
| Synthetic faults as training data | `v3_tstr.py` | A window classifier trained on DDPM windows detects the real anomalies of the held-out channels as well as one trained on real anomalies (AUC 0.82 for both); curated GAN 0.75, uncurated GAN 0.68, hand-specified faults 0.71. Intervals: 10,000 channel-bootstrap resamples (`--resummarise` recomputes them from the stored scores). |
| Tables, figures and the audit | `v3_tables.py`, `v3_paper_figures.py`, `v3_claims_registry.py`, `v3_claims_audit.py` | Rebuild the third version's tables and figures and recompute every number it quotes (274 registered numbers). |

Statements of the October version that the third version revises: the LSTM's contour is
now read on one channel population (about 2.8 rather than three nominal standard
deviations, lower bound α 1.10 to 1.17 rather than 1.1 to 1.4); post-fault alarms are
bounded by the input window and are not read as the detector's memory; and the grade-A
subset (AUC 0.97) rests on three detections, with the anomalies' amplitude alone
separating the same faults, so it is not taken as support for the envelope.

### Reproducing the third version

```bash
export SMAP_MSL_ROOT="/path/to/archive/data/data"
bash paper/v2/analysis/run_v3_pipeline.sh          # tables, figures and the audit, from results/v3
bash paper/v2/analysis/run_v3_pipeline.sh --raw    # also the analyses of the campaign's raw outputs
bash paper/v2/analysis/run_v3_pipeline.sh --gpu    # also the DDPM, the look-back and training experiments
```

`--raw` needs the campaign's per-channel stored scores (`results/v2/raw/`, about 1 GB, not
committed), which `run_v2_pipeline.sh --campaign` regenerates. The claims audit runs
without them: the two registered quantities that are computed from those scores are also
stored in `results/v2/clean_stream_q99.csv` and `results/v2/onset_amplitude_setH.csv`.

---

# Revised analysis (v2, October 2026)

The October campaign and analysis replace the first version in `../analysis/`, which is
kept unchanged as a record. The revision answers the supervisor's review of 28 September
and 2 October 2026.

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
