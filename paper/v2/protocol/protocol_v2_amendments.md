# Amendments to the v2 protocol

*The protocol `protocol_v2_2026-10-02.md` (SHA-256 `27e7f6e1…afae4c`) was fixed on
2 October 2026, before any v2 data existed. Prof. Colagrossi answered the e-mail of
2 October with inline comments (received by 11 October). The amendments below follow those
comments or problems found in pilot runs. They were made before the final campaign was run.
No confirmatory (set I) result had been computed when they were made: the pilot runs covered
held-out channels only, and the validation code was frozen on 2 October (hashes in
`v2_validation_code_freeze.sha256`).*

| # | Change | Reason | Affects |
|---|---|---|---|
| A1 | The fault generator is retrained on the real anomaly windows of the 48 **eligible** non-held-out channels (`v2_generator.py`, same architecture, hyper-parameters and seed as the thesis). This generator is the "learned" fault model. The thesis generator is kept as "learned_old". The thesis configuration is also retrained with the same code ("v5_all"), so that the effect of the data can be told apart from training randomness. | Prof. Colagrossi: exclude the ineligible channels "from the new runs and training datasets, and compare the results between the 2 analyses". 644 of the 2000 point-generator training windows came from 12 ineligible channels, mostly flat lines. | Learned model (set H only); generator-fidelity comparison |
| A2 | Additive injection of the learned model: when d > 64, the 64-step generator windows are joined continuously, each starting at the previous window's last value. The blend injection keeps the paper's rule. | Prof. Colagrossi: the injection must not create artificial discontinuities. Under the paper's rule, independent windows are concatenated with level jumps at every junction. | Learned model, additive, d ≥ 128 |
| A3 | A second VAE, with the same architecture, is trained with the standard evidence lower bound ("vaee"). It is reported next to the thesis-loss VAE ("vaec"). | The thesis loss (per-element mean squared error plus per-dimension mean KL) equals β = 4 against the standard ELBO. Pilot runs showed posterior collapse: the reconstruction is no better than outputting the window mean (`v2_vae_check.py`). | All VAE results |
| A4 | The realised fault component (injected minus clean signal) is stored for every fault: peak in the 21-step deadline window, peak, RMS, value at onset, and the step into the fault. Detection is also reported as a function of the realised amplitude. | Severity α means different things under blend and additive injection, and for parametric and learned waveforms. A common physical axis is needed to compare them, as Prof. Colagrossi asked. | Comparison of injection types and fault models |
| A5 | Post-fault alarms ("echo") are analysed in depth on eligible channels: alarm probability against the lag after the fault ends, compared with the nominal rate, for each detector. A controlled experiment varies the LSTM look-back (16, 32, 64, 128) and compares it with memory-free and short-memory residuals (the limit check, AR(8)). | Prof. Colagrossi: do not generalise from constant channels; deepen the analysis, "since it can be critical for AI-based methods". | New analysis |
| A6 | Detection before the fault ends, at T-op(d − 1, P0), is reported as an exploratory quantity. | Under P_L with L < d, the fault duration can matter only through the waveform's shape. A deadline equal to the fault's own length gives duration a meaning at a matched false-call probability. | New quantity, exploratory |
| A7 | T-dep (deployable threshold) summaries exclude channels whose calibration block has a standard deviation below 0.01 training standard deviations (A-8, A-9, D-16). They are reported with and without these channels. Two further channels (D-4, T-8) have a constant early-stopping block, which makes early stopping uninformative; they are flagged. | k = 3 on a (nearly) constant block gives a degenerate threshold. Membership of sets H and I is unchanged (rule E1–E3 as registered). | T-dep results only |
| A8 | The validation uses the retrained generator for the learned model (exploratory, set H) and also reports "learned_old". The confirmatory analysis (set I, parametric spike train) is unchanged. | Consequence of A1. | Exploratory validation only |

**What did not change.** Eligibility rule E1–E3 and sets H and I, data splits, detector
architectures, thresholds T-op, T-step, T-dep and T-fit, the additive and blend injection
equations for the parametric models, the severity and duration grids, replicates and common
random numbers, the primary metric P_L, the minimum-detectable-fault definitions, and the
confirmatory hypotheses H1 and H2 with their tests.
