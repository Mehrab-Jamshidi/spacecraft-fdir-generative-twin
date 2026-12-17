# Generative Digital Twin Methods for Spacecraft Telemetry Anomaly Detection

### Toward Data-Driven FDIR Design and Testing

Synthetic fault data from a class-conditional WGAN-GP, evaluated as a substitute for real
labelled faults **and** as a controllable fault source for FDIR design, on the **NASA SMAP/MSL**
telemetry benchmark — under a **leak-free, channel-level held-out protocol**.

> MSc thesis in Aeronautical Engineering — Ingegneria Aeronautica.
> Candidate: **Mehrab Jamshidi** (10976258) — Advisor: **Prof. Andrea Colagrossi**.
> Politecnico di Milano, Department of Aerospace Science and Technology, Academic Year 2025–26.
>
> 📄 Full thesis: [`docs/Mehrab_Jamshidi_thesis.pdf`](docs/Mehrab_Jamshidi_thesis.pdf) ·
> 📄 Defence slides: [`docs/Mehrab_Jamshidi_thesis_defence_slides.pdf`](docs/Mehrab_Jamshidi_thesis_defence_slides.pdf) ·
> 📄 One-page summary: [`docs/Mehrab_Jamshidi_Thesis_OnePager.pdf`](docs/Mehrab_Jamshidi_Thesis_OnePager.pdf)

> **Follow-up journal article.** The thesis's controllable-fault sensitivity analysis is
> developed into a journal article, *Generating and Validating Synthetic Fault Datasets
> for AI-Based Spacecraft Fault Detection* (M. Jamshidi, A. Colagrossi; submitted to
> *Aerospace*, MDPI, December 2026). Its analysis is in [`paper/v2/`](paper/v2/): the
> campaign of October 2026, run under a protocol fixed before it, and the analyses added
> for the third version in November 2026, including a diffusion-model fault generator
> compared with the GAN and a train-on-synthetic, test-on-real experiment with its
> controls. The analysis of the first version is kept unchanged in [`paper/`](paper/).
> Each comes with a scripted audit of every number the article quotes.
> **The version submitted to *Aerospace* is release `v4.0-aerospace-submission`**;
> earlier manuscript versions have the tags `v2.0-paper-revision` and
> `v3.0-paper-revision`. The article corrects several statements made in the thesis —
> see [Corrections since the thesis](#corrections-since-the-thesis).

---

## What this repository is

Classical model-based FDIR (running-variance / 3σ thresholding) has difficulty with
**contextual** anomalies — faults that stay within normal amplitude bounds but change the
signal's temporal pattern, such as a slow gyro drift. They are not an edge case: **43 of the
104** labelled anomalies in this benchmark are contextual (the other 61 are point anomalies).
Across the 81 unique channels a 3σ amplitude detector reaches a **mean F1 of 0.183 and a median
of 0.019** — 35 channels score exactly zero — collapsing to **0.052** on contextual channels.

This project asks whether a **generative model** trained on real telemetry can

1. **substitute** for scarce real fault labels when training detectors, and
2. act as a **controllable fault generator** that maps a detector's response across the
   fault-parameter space — something a fixed set of real labels can never do.

The second turns out to be the answer that matters.

### The methodological correction at the centre of this work

An earlier version of this pipeline trained the GAN on anomaly windows drawn from the **test**
split and then evaluated synthetic-to-real detection on that same split, so the synthetic
distribution was shaped by the very anomalies used for evaluation. **Everything here is re-run
under a clean channel-level hold-out:** the 81 channels are split into 61 training and 20
held-out (stratified by anomaly class, seed 42); the generator never sees the held-out
channels, and every reported number is measured only on those 20 unseen channels.

A per-channel anomaly holdout is impossible — 63 of the 81 channels have only **one** labelled
anomaly sequence — so the channel is the only clean unit. The reasoning is written up in
[`docs/CLEAN_RERUN_PROTOCOL.md`](docs/CLEAN_RERUN_PROTOCOL.md).

---

## Key results (20 held-out channels)

| Experiment | Result |
|---|---|
| **Synthetic-vs-real substitution (SVM)** | synthetic **0.474** vs real **0.631** — paired Wilcoxon **p = 0.13** (no detectable difference) |
| **VAE deployable threshold** | classical k3 **0.397** (within-run oracle 0.486); no synthetic rule beats k3 (best vs k3 p = 0.29) |
| **LSTM deployable threshold** | classical k3 **0.543** (within-run oracle 0.614); the synthetic "win" is a grid artefact (p = 0.69) |
| **GAN fidelity** | TSTR **0.474** on held-out (0.57 point / 0.24 contextual); Fréchet — contextual 0.141, point 0.403; ACF \|Δ\| — contextual 0.026, point 0.015 |
| **Data-efficiency** | flat (0.474 → 0.465) — cross-channel real labels do not transfer; equivalent-windows claim withdrawn |
| **Augmentation** | synthetic *substitutes for* cross-channel real (both ≈ 0.47) but does *not* augment it |
| **Sensitivity (the design contribution)** | F1 surface **0.255 → 0.845** over fault severity α × duration d; latency < 1 → ~30 steps; duration appears to dominate severity — *a property of the scoring, not of the detector, see [Corrections](#corrections-since-the-thesis)* |
| **Showcase channel P-1** (contextual, unseen) | classical 0.011 → nominal-trained k3 LSTM **0.718** (real-data best 0.814) |

Every comparison against real data is tested with a paired Wilcoxon signed-rank test (n = 20).
The central message is preserved but properly hedged: synthetic faults substitute for real ones
with no detectable loss, the parameter-free k3 rule remains the recommended deployable
threshold, and the **decisive, uncontaminated** value of the generator is the controllable-fault
sensitivity sheet that the real dataset cannot produce.

### The headline figure — detector response as a function of fault severity and duration

![F1 sensitivity surface over fault severity and duration](figures/phase4sens_heatmap.png)

This is the deliverable a real FDIR designer wants and that labelled flight data cannot give
you: *how big must a fault be, and how long must it last, before the detector catches it — and
how quickly?* Detection quality rises monotonically in both parameters, from F1 = 0.255 in the
faint/short corner to 0.845 in the large/long corner.

The thesis read this surface as showing that **duration dominates severity**: sweeping
duration at fixed α = 0.1 moves F1 by 0.44, sweeping severity at fixed d = 16 only by 0.19.
The follow-up article shows that most of that duration effect comes from the point-adjust
scoring rather than from detection, and that the probability of flagging a fault within a
deadline depends on severity alone ([Corrections](#corrections-since-the-thesis)). The α = 0 control row measures the
false-positive rate of the k3 threshold on untouched nominal data — **median 0.011**, which is
what makes the rest of the surface interpretable; the mean is far higher at 0.123, inflated by
two channels (D-5, R-1) that flag their entire clean stream. Both are reported so the floor is
not understated.

### P-1: a contextual fault the classical detector cannot see

![P-1 case study across all four phases](figures/phase4_P1_case_study.png)

P-1 is the thesis's showcase contextual channel, and the clean split happens to place it in the
**held-out** set — so this is a genuine unseen-generalisation result. The 3σ amplitude detector
scores 0.011: effectively blind. An LSTM trained only on *nominal* data and thresholded with
the parameter-free k3 rule reaches **0.718**, against 0.814 for the best real-data-trained
detector — no real fault labels required.

### Cross-phase overview

![Phase 4 overview across detectors](figures/phase4_overview.png)

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── AI_use_declaration.md
├── LICENSE
├── paper/                                      # the follow-up journal article — see paper/README.md
│   ├── analysis/                               # first version: campaign, analyses, claims audit
│   ├── results/                                # first version: campaign outputs and derived results
│   └── v2/                                     # current manuscript — see paper/v2/README.md
│       ├── analysis/                           # October campaign (v2_*) and third-version analyses (v3_*)
│       ├── results/                            # results/v2 (campaign, generators), results/v3 (DDPM, new analyses)
│       ├── tables/                             # the manuscript's tables, generated
│       ├── figures/                            # the manuscript's figures, generated
│       └── protocol/                           # analysis protocol, amendments, hashes
├── docs/
│   ├── Mehrab_Jamshidi_thesis.pdf              # the full thesis
│   ├── Mehrab_Jamshidi_thesis_defence_slides.pdf  # defence presentation
│   ├── Mehrab_Jamshidi_Thesis_OnePager.pdf     # one-page summary
│   ├── CleanReRun_Report_Revised_FINAL.pdf     # the corrective report in full
│   └── CLEAN_RERUN_PROTOCOL.md                 # protocol design notes
├── src/
│   ├── config.py                               # ALL paths — set SMAP_MSL_ROOT and nothing else
│   ├── holdout_split.py                        # SHARED 61/20 split — imported by Phase 3 & 4
│   ├── phase1_baseline/
│   │   ├── smap_visualization_v2.py            # z-score 3σ threshold baseline + telemetry viz
│   │   ├── svm_ann_classification.py           # supervised SVM / ANN baselines
│   │   └── simulink/                           # drift-fault detection-gap demo
│   │       ├── spacecraft_fdir.slx
│   │       └── spacecraft_fdir_m.m
│   ├── phase2_detectors/
│   │   ├── vae_anomaly_detection.py
│   │   ├── vae_point_adjust.py                 # point-adjust protocol (Xu et al., 2018)
│   │   └── lstm_regression.py
│   ├── phase3_gan/
│   │   └── wgan_gp_clean.py                    # class-conditional WGAN-GP, 61 train channels only
│   └── phase4_synthetic_to_real/
│       ├── phase4_synthetic_training.py        # SVM/VAE/LSTM substitution + thresholds + data-efficiency
│       ├── phase4_extensions.py                # augmentation grid
│       └── phase4_sensitivity.py               # controllable-fault α × d sweep (F1 + latency)
├── data/
│   ├── README.md                               # how to obtain the NASA dataset (not committed)
│   ├── clean_split_assignment.csv              # the 61/20 channel assignment
│   └── synthetic/                              # GAN output consumed by Phase 4
│       ├── gan_v4_clean_synth_point.npy
│       └── gan_v4_clean_synth_contextual.npy
├── models/                                     # trained GAN weights (exact reproduction)
├── results/                                    # all result tables (CSV)
└── figures/                                    # all figures (PNG)
```

Each script carries a long header docstring explaining what it does, why it is designed that
way, and what it found — start there rather than with the code.

---

## Dataset

The NASA SMAP/MSL benchmark (Hundman et al., 2018) is **not** committed. Download it and point
the code at it with one environment variable:

```bash
export SMAP_MSL_ROOT="/path/to/archive/data/data"        # bash / zsh
$env:SMAP_MSL_ROOT = "D:\...\archive\data\data"          # PowerShell
```

See [`data/README.md`](data/README.md) for the download link, the expected folder layout, and
the windowing/normalisation conventions used identically across all four phases. Every script
validates the dataset at startup and fails with the exact path it looked for.

---

## Installation

```bash
git clone https://github.com/Mehrab-Jamshidi/spacecraft-fdir-generative-twin.git
cd spacecraft-fdir-generative-twin
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires **Python 3.12**. A CUDA GPU is recommended — the reference environment was
torch 2.5.1+cu121 on an RTX 3050 — but the scripts fall back to CPU.

---

## Reproducing the results

All scripts import the single `holdout_split.py`, so the 61/20 partition is identical at every
stage and cannot drift. Run from the repository root; outputs land in `results/` and `figures/`
regardless of where you invoke them from.

First, confirm the split — this takes a second and validates your whole setup:

```bash
python src/holdout_split.py
```

It must print 61 training channels, 20 held out, and this held-out set:

```
A-8, B-1, C-1, D-14, D-4, D-5, D-9, E-10, E-8, F-3, G-1, G-2,
G-3, G-4, M-2, P-1, P-2, R-1, T-2, T-5
```

**Option A — reuse the committed synthetic data (no GAN training):**
Phase 4 reads `data/synthetic/gan_v4_clean_synth_*.npy` directly.

```bash
python src/phase4_synthetic_to_real/phase4_synthetic_training.py
python src/phase4_synthetic_to_real/phase4_extensions.py
python src/phase4_synthetic_to_real/phase4_sensitivity.py
```

**Option B — full pipeline from scratch (retrains the GAN):**

```bash
# 1. Baselines (optional; establishes the classical detection floor)
python src/phase1_baseline/smap_visualization_v2.py
python src/phase1_baseline/svm_ann_classification.py
# 2. Unsupervised detectors (optional)
python src/phase2_detectors/vae_anomaly_detection.py
python src/phase2_detectors/vae_point_adjust.py
python src/phase2_detectors/lstm_regression.py
# 3. Clean GAN — trains on the 61 training channels only, writes gan_v4_clean_synth_*.npy
python src/phase3_gan/wgan_gp_clean.py
# 4. Synthetic-to-real evaluation on the 20 held-out channels
python src/phase4_synthetic_to_real/phase4_synthetic_training.py
python src/phase4_synthetic_to_real/phase4_extensions.py
python src/phase4_synthetic_to_real/phase4_sensitivity.py
```

Full run ≈ 90 min on a single RTX 3050; the GAN is the only long, GPU-heavy step. Every model
is seeded, but the Phase-4 detectors are trained on the GPU without deterministic kernels, so a
re-run reproduces the **aggregate** F1 surface closely (within 0.05 at every cell in a full
re-execution) but not individual channel-cells, which moved by up to 0.70. The journal
article's campaign in [`paper/`](paper/) uses deterministic kernels and re-executes bit for bit.

---

## Method, in one paragraph each

- **Phase 1 — baselines.** A z-score 3σ threshold detector (mean F1 0.183, median 0.019 across
  the 81 channels; 0.052 on contextual channels) plus supervised SVM/ANN classifiers,
  establishing the classical detection floor. A Simulink drift-fault simulation shows the same
  gap in a controlled spacecraft-attitude setting: a gyroscope drift injected at t = 300 s
  drives the estimation error to ~14 deg/s while the running-variance monitor never trips.
- **Phase 2 — unsupervised detectors.** A VAE (reconstruction error, 0.590 mean / 0.638
  contextual at the oracle threshold) and an LSTM (one-step-ahead prediction error, 0.743 mean
  / **0.836 contextual**), both trained on nominal data only. The thesis stated that the LSTM
  reproduces the Hundman et al. (2018) SMAP benchmark to within 0.006; that comparison was not
  like-for-like and is corrected [below](#corrections-since-the-thesis). These are the
  detectors whose thresholds Phase 4 tries to set with synthetic data.
- **Phase 3 — clean generator.** A class-conditional WGAN-GP trained **only** on anomaly
  windows from the 61 training channels, with four architectural contributions over a standard
  conditional WGAN-GP: a 1-D convolutional generator and critic, an explicit
  autocorrelation-matching loss, per-class specialised generators, and a spectrally normalised
  critic compatible with the gradient penalty.
- **Phase 4 — synthetic-to-real.** Three questions on the 20 held-out channels: can synthetic
  faults *substitute* for real labels (SVM); can they *set a deployable threshold* better than
  3σ (VAE, LSTM); and — the core contribution — what does the detector's F1-and-latency
  response look like as a **continuous function of fault severity and duration**, using the GAN
  as a controllable fault source.

---

## Notes on rigour

- **This is not a Digital Twin.** There is no synchronised virtual replica of a specific
  spacecraft, no automated physical-to-digital or digital-to-physical data flow, and no
  closed-loop reconfiguration. What is developed here are the generative *methods* that would
  form the learning and fault-management layer of a Cognitive (Level 5) Digital Twin in the
  maturity framework of Wei et al. The phrase "generative Digital Twin methods" should be read
  in exactly that sense — methods directed *toward* such a twin, not a twin delivered.
- **Point-adjust inflates absolute F1.** As Kim et al. (2022) show, crediting a whole
  ground-truth segment when any single step inside it is flagged raises scores substantially on
  datasets with long anomaly segments. The thesis used it as the protocol most results on this
  benchmark are reported under. It was introduced by Xu et al. (2018) and adopted for SMAP/MSL
  by Su et al. (2019); Hundman et al. (2018) themselves score anomalous events, not
  point-adjusted steps. It is applied identically to every method, so the *relative* ordering
  of methods, on which the argument rests, is unaffected; absolute values are comparable with
  other point-adjusted scores, not with point-wise ones.
- Results are reported on a **single** stratified 61/20 split (n = 20). Significance is
  therefore reported as the *absence of a detectable difference* (paired Wilcoxon), not as
  proof of equality. The SVM substitution gap is 0.157, 95% CI [−0.04, +0.35] — wide, and
  spanning zero.
- The synthetic **point**-class fidelity (Fréchet 0.403) is weaker than the contextual class
  (0.141): synthetic point windows are slightly smoother than the sharpest real spikes. This is
  disclosed and does not undermine downstream detection (the amplitude-sensitive SVM reaches
  0.651 on point channels in Phase 2).
- The four architectural contributions were adopted together and motivated qualitatively; their
  individual marginal effect was **not** isolated in a controlled ablation. The thesis ran no
  nearest-neighbour memorisation check; one was added for the journal article
  ([`paper/analysis/wp3_memorisation.py`](paper/analysis/wp3_memorisation.py)) and finds none:
  synthetic windows lie 1.24× (point) and 4.24× (contextual) further from the nearest training
  window than genuinely unseen real windows do.
- The sensitivity surface characterises detectability of **generator-produced** faults
  parameterised by the injection model, not of arbitrary physical faults. The thesis left its
  transfer to real faults unvalidated. The journal article tests it: on the held-out channels
  the envelopes ranked real-fault detection well, an exploratory result (the first version, in
  [`paper/`](paper/), reported Spearman ρ = 0.80 with a predictive severity statistic against
  0.47 with a distributional one), but a test fixed in advance on 48 independent channels did
  not confirm that the envelope predicts which real faults are detected, and the faults'
  amplitude alone discriminates better ([`paper/v2/`](paper/v2/); see
  [Corrections](#corrections-since-the-thesis)).
- "Oracle" appears in two distinct senses: the **within-run** oracle (best threshold for the
  Phase-4 detector, bounding the threshold-rule study) and the **real-data** oracle (best
  real-trained detector, shown for reference). They are labelled separately wherever they appear.
- Per-cell standard deviation on the sensitivity surface is large (0.22–0.35), because channels
  differ a lot in how detectable their dynamics are. The **shape** of the surface is the robust
  finding, not any individual cell.
- **One reference column is not on the clean footing.** The `p3_tstr_f1` column of
  `results/phase4_master_comparison.csv` — and the corresponding "P3 TSTR" bar in the P-1
  figure — is read from the *pre-held-out* generator's TSTR table
  (`results/gan_v3_tstr_results.csv`), which was trained on all channels including these 20, so
  it is optimistic on exactly them: **0.487**, against **0.450** for the clean generator scored
  on the same channels. This column is what appears as the `TSTR` column of the thesis's
  Table B.2 (mean 0.487), whereas the thesis text in §4.6 reports the held-out transfer as
  **0.474** — the clean synthetic-trained SVM (`svm_p4_f1`; 0.57 point / 0.24 contextual, which
  matches §4.6 exactly). Two different quantities travel under one name. The column is kept
  as-is here so the code reproduces the committed tables and figures exactly; no headline
  result, significance test, or other figure depends on it. The comment in `build_master()` in
  `phase4_synthetic_training.py` explains how to switch it to the clean table.

---

## Corrections since the thesis

The journal article re-examined the Phase-4 results, first with a deterministic
re-execution and the same trained detector for prediction and observation
([`paper/`](paper/)), then, in the revised manuscript, under a protocol fixed in advance
with a channel-eligibility rule, separate calibration data, additive fault injection, a
causal VAE score and a pre-specified real-fault test ([`paper/v2/`](paper/v2/)). The
following statements, made in the thesis and repeated in the summary and slides in
`docs/`, do not hold as stated there. The thesis documents are left unchanged.

| thesis statement | corrected account |
|---|---|
| Results averaged over the **20 held-out channels**. | Eight of them cannot support a detectability statement: seven flat lines, on which any injected change is detected, and D-5, whose test data lie outside its training range, so the LSTM alarms on every step. A step of 0.3 nominal standard deviations is flagged within 20 steps 88 % of the time on these eight channels and 23 % on the twelve others, so averages over all 20 overstate detection. The revised article uses the 60 channels of the benchmark that pass a data-quality rule fixed before any detection result. |
| **Fault duration dominates severity** for detectability. | A property of the scoring, not of the detector. F1 depends on the fraction of faulty steps, which the design makes grow with duration (median 1 % of the stream at d = 16, 17 % at d = 256). For a step at α = 1, F1 changes by +0.31 (point-adjusted) and +0.20 (point-wise) from d = 16 to d = 256 as designed, but by −0.004 and −0.04 when recomputed at a fixed prevalence; noise bursts behave the same way. The probability of detecting a fault within a fixed deadline, at a controlled false-call probability, changes by less than 0.05 from d = 16 to d = 256 for steps, noise bursts and generated faults. Under point-adjust, false alarms that fall inside a long fault also count as detections. |
| The **latency surface** shows detection slowing with duration. | Mean latency averages only the faults that were flagged and cannot exceed the fault's duration, so it rises with duration whatever the detector does. The article uses the probability of detection within a deadline instead. |
| The LSTM **reproduces Hundman et al. (2018) to within 0.006** (0.746 vs 0.752). | Not like-for-like: Hundman et al. report F0.5 at corpus level with a dynamic threshold (0.71 SMAP, 0.69 MSL), whereas 0.746 is a mean of per-channel F1 at the best (oracle) threshold per channel. Under the deployable k = 3 rule this implementation gives F1 0.637 (SMAP) and 0.709 (MSL), F0.5 0.595 and 0.662 — agreement in kind only. |
| The generator's decisive value is as the **controllable fault source** for the sensitivity sheet. | The sheet depends on which fault model is injected. On the held-out channels, a generator trained on the real fault record did not predict real-fault detection better than a spike train, and a generator retrained without the 13 training channels that fail the data-quality rule did not predict it better than the thesis generator. In a test fixed in advance on 48 channels not used before, the envelope did not significantly predict which real faults the LSTM detects; the one positive subset, the 14 faults that can be placed on its severity axis without extrapolation, rests on three detections, and the faults' amplitude alone separates them as well. A denoising diffusion model trained on the same windows reproduces them far more closely than the GAN, but neither covers unseen anomalies well. Of the generator's 2,000 real point-fault training windows, 47 % are saturated, but 554 of these 941 come from those 13 channels, most of them with constant data; on the 48 eligible channels the share is 28.5 %. |
| Classical threshold FDIR is **structurally blind** to contextual anomalies, and learned detectors close the gap: on contextual channels the LSTM reaches F1 0.836 (oracle threshold, point-adjust) against 0.052 for the threshold baseline. | Not established as a detection advantage. At the same false-call probability, the LSTM detects 14 % of the 42 contextual anomalies of the 60 eligible channels within 20 steps of the labelled onset, against 12 % for an amplitude limit check, and 43 % against 26 % when an alarm anywhere inside the anomaly counts; neither difference is established. The F1 comparison mixes the scoring convention and the threshold with detection. |
| The benchmark has **105 labelled anomalies**, 62 of them point anomalies. | 104 (61 point, 43 contextual): the label file lists channel P-2 twice, with slightly different boundaries. |
| The surfaces **reproduce to four decimals** (this README, before this update). | See *Reproducing the results* above: the aggregate surface reproduces closely, single channel-cells do not. |

---

## AI-use disclosure

Large-language-model assistants were used as an aid, disclosed in full in
[`AI_use_declaration.md`](AI_use_declaration.md). For the thesis (ChatGPT, Claude), they
supported writing, coding and sanity-checking; the research objectives, experimental
design, execution and scientific conclusions are the author's own. For the journal article,
as its own declaration states, the first author used the AI assistant Claude (Anthropic;
models Claude Opus 5.5 and Claude Haiku 5.5, through Claude Code) to write and debug the
code, to support the analysis, to check the references, and to draft and edit the text; the authors reviewed and edited the content as needed and take full
responsibility for it, and every number the article reports is checked against the result files by the
scripted audits in `paper/`.

## Citation

```bibtex
@mastersthesis{jamshidi2026generative,
  title  = {Generative Digital Twin Methods for Spacecraft Telemetry Anomaly
            Detection: Toward Data-Driven {FDIR} Design and Testing},
  author = {Jamshidi, Mehrab},
  school = {Politecnico di Milano, Department of Aerospace Science and Technology},
  type   = {MSc thesis in Aeronautical Engineering},
  year   = {2026}
}
```

## Contact

**Mehrab Jamshidi** — MSc Aeronautical Engineering, Politecnico di Milano (2026)
[mehrab.jamshidi@mail.polimi.it](mailto:mehrab.jamshidi@mail.polimi.it) ·
[LinkedIn](https://www.linkedin.com/in/mehrab-jamshidi-861a71258/)

Questions about the method, the evaluation protocol, or reproducing the results are welcome.
I am currently looking for doctoral and research positions in data-driven fault detection,
condition monitoring, and learning for safety-critical systems.

## License

Released under the [MIT License](LICENSE). The NASA SMAP/MSL dataset is the property of its
original authors and is not redistributed here.
