"""
Registry of every number stated in the third version of the manuscript: the
entries of v2_claims_registry.py whose statements are still in the text, and the
numbers of the v3 analyses, each recomputed from results/v2 or results/v3.
Used by v3_claims_audit.py. One reg() line per printed number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_claims_registry import fill as fill_v2
from v2_common import OUT

OUT3 = OUT.parent / "v3"
# v2 statements no longer in the text (thesis-specific, or superseded by the
# common-population contours and the paired post-fault analysis)
DROP_V2: set[str] = {
    "LSTM step P20>=0.9 contour, about 1.0", "LSTM step lcb min", "LSTM step lcb max",
    "intro: lcb in standard deviations, min", "intro: lcb in standard deviations, max",
    "LSTM step P20>=0.9 contour at P0 = 0.01, max", "learned P20>=0.5 contour min",
    "learned P20>=0.5 contour max", "VAE step P5>=0.9 contour, about 1.8",
    "thesis-loss VAE step P20>=0.9 contour, max", "ELBO VAE step P20>=0.9 contour, min",
    "lookback excess lstm16", "lookback excess lstm128", "grade A AUC lower",
}


def rd(f):
    p = OUT3 / f
    return pd.read_csv(p) if p.exists() else None


def fill(reg):
    def reg2(tok, val, what, kind="eq"):
        if what not in DROP_V2:
            reg(tok, val, what, kind)
    fill_v2(reg2)

    # ---- training data of the generative models
    gq = pd.read_csv(OUT / "generator" / "generator_quality.csv")
    reg("1356", gq[(gq.pool == "v5_eligible") & (gq.cls == "point") & (gq.reference == "eligible")]
        .n_real.iloc[0], "curated point windows (set I)")
    reg("2000", 2000 * gq[(gq.pool == "REAL_all") & (gq.cls == "point")].n_real.iloc[0] / 2000,
        "uncurated point windows (all 61 non-held-out channels); also windows per class")
    # training experiment (Appendix A): anomalous windows per source = the curated real
    # windows of both classes; nominal windows = 60 per training split of set I
    cur = gq[(gq.pool == "v5_eligible") & (gq.reference == "eligible")]
    reg("2147", cur[cur.cls == "point"].n_real.iloc[0] + cur[cur.cls == "contextual"].n_real.iloc[0],
        "training experiment: anomalous windows per source (1356 point + 791 contextual)")
    reg("2880", 60 * 48, "training experiment: nominal windows, 60 per training split of the 48 channels of set I")

    # ---- contours on the common channel population (v3_contours.py)
    c = rd("contours_common.csv")
    q = lambda det, m, L, p0, preq: c[(c.detector == det) & (c.model == m) & (c.L == L)  # noqa: E731
                                      & (c.p0 == p0) & (c.preq == preq)]
    s = q("lstm", "step", 20, 0.05, 0.9)
    reg("0.93", s.alpha_mean.min(), "v3 LSTM step contour, common population, min over d")
    reg("0.95", s.alpha_mean.max(), "v3 LSTM step contour, common population, max over d")
    reg("1.10", s.alpha_lcb95.min(), "v3 LSTM step lower-bound contour, min over d")
    reg("1.17", s.alpha_lcb95.max(), "v3 LSTM step lower-bound contour, max over d")
    reg("2.8", 3 * s.alpha_mean.median(), "v3 LSTM step contour in nominal sd (3 x alpha)")
    reg("54", s.n_channels.max(), "[int] common population, parametric models")
    n = q("lstm", "noise", 20, 0.05, 0.9)
    reg("0.44", n.alpha_mean.min(), "v3 LSTM noise contour min")
    reg("0.48", n.alpha_mean.max(), "v3 LSTM noise contour max")
    reg("1.27", q("lstm", "step", 20, 0.01, 0.9).alpha_mean.max(), "v3 LSTM step contour at P0 0.01")
    s5 = q("lstm", "step", 5, 0.05, 0.9)
    reg("0.9", s5.alpha_mean.median(), "v3 LSTM step contour within five steps (approx.)")
    v5 = q("vaee", "step", 5, 0.05, 0.9)
    reg("1.71", v5.alpha_mean.min(), "v3 VAE step contour within five steps, min")
    reg("1.76", v5.alpha_mean.max(), "v3 VAE step contour within five steps, max")
    le = q("lstm", "learned", 20, 0.05, 0.5)
    reg("0.99", le.alpha_mean.min(), "v3 learned model, P=0.5 contour, min")
    reg("1.44", le.alpha_mean.max(), "v3 learned model, P=0.5 contour, max")
    vc, ve = q("vaec", "step", 20, 0.05, 0.9), q("vaee", "step", 20, 0.05, 0.9)
    reg("1.19", vc.alpha_mean.min(), "v3 VAE averaged loss step contour min")
    reg("1.28", vc.alpha_mean.max(), "v3 VAE averaged loss step contour max")
    reg("1.15", ve.alpha_mean.min(), "v3 VAE ELBO step contour min")
    reg("1.26", ve.alpha_mean.max(), "v3 VAE ELBO step contour max")

    # ---- the step on the 12 channels of set H, where the learned model is evaluated
    env = pd.read_csv(OUT / "envelope_PL.csv")
    eh = env[(env.detector == "lstm") & (env.inj == "add") & (env.model == "step") & (env.set == "H")
             & (env.L.astype(str) == "20") & (env.thr == "op0.05") & (env.d == 64)
             & np.isclose(env.alpha, 1.0)].iloc[0]
    reg("0.92", eh["mean"], "LSTM step P20 at alpha 1, d 64, set H")
    reg("0.76", eh.lo95, "LSTM step P20 at alpha 1, d 64, set H, lower")
    reg("1.00", eh.hi95, "LSTM step P20 at alpha 1, d 64, set H, upper")

    # ---- construction limits (v3_construction_limits.py)
    sp = rd("limits_spike.csv")
    w20 = sp[sp.L == 20].set_index("d")
    for d, tok in ((32, "0.89"), (64, "0.81"), (128, "0.77"), (256, "0.76")):
        reg(tok, w20.loc[d, "p_spike_in_window"], f"v3 spike train: P(spike in 21-step window), d={d}")
    w5 = sp[sp.L == 5]
    reg("0.32", w5.p_spike_in_window.min(), "v3 spike train window probability, five steps, min")
    reg("0.38", w5.p_spike_in_window.max(), "v3 spike train window probability, five steps, max")
    for d, tok in ((32, "0.89"), (64, "0.80"), (128, "0.76"), (256, "0.76")):
        reg(tok, w20.loc[d, "observed_P_alpha3"], f"v3 LSTM P20 spike train at alpha 3, d={d}")
    ra = rd("limits_ramp_amplitude.csv")
    ra = ra[ra.kind == "P20_by_realised_amplitude"]
    reg("0.64", ra[(ra.model == "ramp") & (ra.amp_lo == 3.0)].P20.iloc[0], "v3 ramp P20 at amplitude 3-4")
    reg("0.91", ra[(ra.model == "step") & (ra.amp_lo == 3.0)].P20.iloc[0], "v3 step P20 at amplitude 3-4")

    # ---- post-fault alarms at the same timestamps (v3_echo_paired.py)
    e = rd("echo_paired_summary.csv")
    pe = lambda g, det, a, qn: float(e[(e.group == g) & (e.detector == det) & (e.model == "step")  # noqa: E731
                                       & (e.d == 64) & (e.alpha == a) & (e.quantity == qn)]["mean"].iloc[0])
    reg("30", pe("eligible", "lstm", 1.0, "pooled_paired_tail"), "[int] LSTM paired tail, step a=1 d=64")
    reg("4.3", pe("eligible", "lstm", 1.0, "pooled_paired_excess"), "v3 LSTM paired excess alarms per fault")
    reg("63", pe("eligible", "vaee", 1.0, "pooled_paired_tail"), "[int] VAE paired tail")
    reg("49", pe("eligible", "vaee", 1.0, "pooled_paired_excess"), "[int] VAE paired excess (about)")
    reg("19", pe("eligible", "lstm", 0.1, "pooled_paired_tail"), "[int] LSTM paired tail at a=0.1")
    reg("33", pe("eligible", "lstm", 3.0, "pooled_paired_tail"), "[int] LSTM paired tail at a=3")
    reg("29%", 100 * pe("ineligible: constant clean stream", "lstm", 1.0,
                        "share_alarm_changes_without_score_change"), "v3 constant channels: flips without score change")
    reg("0.1%", 100 * pe("eligible", "lstm", 1.0, "share_alarm_changes_without_score_change"),
        "v3 eligible channels: flips without score change")

    # ---- reference and operational thresholds (v3_threshold_cal.py, v3_contours.py)
    ch = rd("thrcal_channels.csv")
    x = ch[(ch.detector == "lstm") & (ch.L == 20) & (ch.p0 == 0.05)]
    op, cal, rest = (x[x.src == k].fcp_clean.dropna() for k in ("op", "cal", "rest"))
    reg("0.047", op.median(), "v3 reference threshold: achieved false-call probability, median")
    reg("0.034", cal.median(), "v3 operational threshold: achieved false-call probability, median")
    reg("0.08", cal.quantile(0.75), "v3 operational threshold: upper quartile")
    reg("40%", 100 * (cal > 0.05).mean(), "v3 operational threshold: share above 0.05")
    reg("23%", 100 * (cal > 0.10).mean(), "v3 operational threshold: share above 0.10")
    reg("53", len(cal), "[int] channels with an operational threshold")
    reg("0.048", rest.median(), "v3 same-period threshold: median")
    reg("0.011", rest.quantile(0.25), "v3 same-period threshold: lower quartile")
    reg("0.093", rest.quantile(0.75), "v3 same-period threshold: upper quartile")
    reg("44", len(rest), "[int] channels with a same-period threshold")
    tc = rd("contours_thr_compare.csv")
    t = tc[(tc.detector == "lstm") & (tc.model == "step") & (tc.preq == 0.9)]
    reg("0.95", t[t.src == "cal"].alpha_mean.median(), "v3 operational-threshold step contour")
    reg("0.93", t[t.src == "op"].alpha_mean.min(), "v3 reference-threshold step contour min (same channels)")
    reg("0.94", t[t.src == "op"].alpha_mean.max(), "v3 reference-threshold step contour max (same channels)")
    reg("1.04", t[t.src == "cal"].alpha_lcb95.min(), "v3 operational lower bound min")
    reg("1.13", t[t.src == "cal"].alpha_lcb95.max(), "v3 operational lower bound max")
    reg("1.05", t[t.src == "op"].alpha_lcb95.min(), "v3 reference lower bound min (same channels)")
    reg("1.14", t[t.src == "op"].alpha_lcb95.max(), "v3 reference lower bound max (same channels)")
    reg("50", t.n_channels.max(), "[int] channels in the threshold comparison")

    # ---- validation checks (v3_validation_checks.py)
    v = rd("validation_checks.csv")
    vi = v[(v.model == "spike") & (v.subset == "I_all") & (v.placement == "pred")].iloc[0]
    reg("0.211", vi.brier_base_rate, "v3 base-rate Brier score, set I")
    reg("0.86", vi.auc_amplitude, "v3 amplitude baseline AUC, set I")
    reg("0.14", vi.brier_amplitude_loo, "v3 amplitude baseline Brier (leave-one-out), set I")
    r = rd("validation_reliability.csv")
    rr = r[(r.model == "spike") & (r.subset == "I_all") & (r.placement == "pred")].set_index("bin_lo")
    reg("17%", 100 * rr.loc[0.5, "observed_rate"], "v3 reliability: observed rate, predictions 0.5-0.8")
    reg("27%", 100 * rr.loc[0.0, "observed_rate"], "v3 reliability: observed rate, predictions below 0.2")
    ga = v[(v.model == "spike") & (v.subset == "I_gradeA_both") & (v.placement == "pred")].iloc[0]
    reg("0.005", ga.p_perm, "v3 grade-A exact permutation p")
    # Holm over the family {H1, H2} of the grade-A subset: the exact p is the smaller
    reg("0.011", min(1.0, 2 * ga.p_perm), "v3 grade-A exact permutation p, Holm-adjusted")
    reg("0.53", ga.mean_predicted, "v3 grade-A mean predicted probability")
    reg("0.21", ga.observed_rate, "v3 grade-A observed detection rate")
    reg("0.22", ga.brier, "v3 grade-A Brier score")
    reg("0.17", ga.brier_base_rate, "v3 grade-A base-rate Brier score")
    vh = v[(v.model == "spike") & (v.subset == "H_all") & (v.placement == "pred")].iloc[0]
    reg("0.91", vh.auc, "v3 set H spike envelope AUC")
    reg("0.75", vh.auc_amplitude, "v3 set H amplitude baseline AUC")

    fill_generators(reg)


def fill_generators(reg):
    """Generator comparison, training experiment and look-back numbers."""
    g = rd("generator_compare.csv").set_index(["pool", "cls"])
    dc, gc = ("DDPM curated", "WGAN-GP curated")
    reg("0.04", g.loc[(dc, "point"), "frechet_train"], "v3 DDPM FD to training windows, point")
    reg("0.05", g.loc[(dc, "contextual"), "frechet_train"], "v3 DDPM FD to training windows, contextual")
    reg("0.62", g.loc[(gc, "point"), "frechet_train"], "v3 curated GAN FD, point")
    reg("0.13", g.loc[(gc, "contextual"), "frechet_train"], "v3 curated GAN FD, contextual")
    reg("0.04", g.loc[(dc, "point"), "disc_score"], "v3 DDPM discriminative score, point")
    reg("0.05", g.loc[(dc, "contextual"), "disc_score"], "v3 DDPM discriminative score, contextual")
    reg("0.37", g.loc[(gc, "point"), "disc_score"], "v3 curated GAN discriminative score, point")
    reg("0.27", g.loc[(gc, "contextual"), "disc_score"], "v3 curated GAN discriminative score, contextual")
    reg("0.96", g.loc[(dc, "point"), "recall_train"], "v3 DDPM recall")
    reg("0.60", g.loc[(dc, "point"), "precision_train"], "v3 DDPM precision, point")
    reg("0.72", g.loc[("WGAN-GP uncurated", "point"), "precision_train"], "v3 uncurated GAN precision, point")
    reg("0.78", g.loc[(gc, "point"), "precision_train"], "v3 curated GAN precision, point")
    gans = g.loc[[(p, c) for p in ("WGAN-GP curated", "WGAN-GP uncurated") for c in ("point", "contextual")]]
    reg("0.33", gans.recall_train.min(), "v3 GAN recall, min")
    reg("0.38", gans.recall_train.max(), "v3 GAN recall, max")
    reg("32%", 100 * g.loc[(dc, "contextual"), "share_near_copies"], "v3 DDPM near copies, contextual")
    reg("0.52", g.loc[(dc, "point"), "frechet_heldout"], "v3 DDPM FD to held-out point windows")
    reg("0.55", g.loc[("REAL training", "point"), "frechet_heldout"], "v3 FD between real training and held-out")
    reg("71%", 100 * g.loc[("REAL training", "point"), "coverage_heldout"], "v3 coverage of held-out by real training, point")
    reg("16%", 100 * g.loc[(dc, "point"), "coverage_heldout"], "v3 DDPM coverage of held-out, point")
    reg("24%", 100 * g.loc[(gc, "point"), "coverage_heldout"], "v3 curated GAN coverage of held-out, point")
    reg("15%", 100 * g.loc[("REAL training", "contextual"), "coverage_heldout"], "v3 real training coverage, contextual")
    reg("24%", 100 * g.loc[(dc, "contextual"), "coverage_heldout"], "v3 DDPM coverage of held-out, contextual")
    reg("8%", 100 * g.loc[(gc, "contextual"), "coverage_heldout"], "v3 curated GAN coverage of held-out, contextual")
    reg("0.41", g.loc[(dc, "point"), "amp_peak_median"], "v3 DDPM shape amplitude (median peak of g - g0)")
    gs = pd.read_csv(OUT / "generator" / "generator_saturation.csv").set_index(["source", "cls"])
    reg("0.56", gs.loc[("real: 48 eligible non-held-out", "point"), "peak_shape_median"], "real shape amplitude, point")
    reg("0.53", gs.loc[("real: 48 eligible non-held-out", "contextual"), "peak_shape_median"],
        "real shape amplitude, contextual")
    reg("2.17", g.loc[(gc, "point"), "amp_peak_median"], "v3 curated GAN shape amplitude, point")
    reg("1.17", g.loc[(gc, "contextual"), "amp_peak_median"], "v3 curated GAN shape amplitude, contextual")
    reg("0.08", g.loc[("WGAN-GP uncurated, repeat run", "point"), "frechet_train"]
        - g.loc[("WGAN-GP uncurated", "point"), "frechet_train"], "v3 FD difference between two uncurated GAN runs")
    comp = rd("generator/compute.csv")
    dd, gg = comp[comp.model == "DDPM"], comp[comp.model == "WGAN-GP"]
    reg("43", 1000 * dd.sample_seconds.sum() / dd.n_sampled.sum(), "[int] DDPM ms per window")
    reg("32", dd.train_seconds.sum() / 60, "[int] DDPM training minutes")
    reg("18", gg.train_seconds.sum() / 60, "[int] GAN training minutes")
    # look-back experiment, paired (v3_echo_lookback_paired.py, v3_echo_setH.py)
    lb = rd("echo_lookback_paired_summary.csv")
    lb = lb[(lb.alpha == 1.0) & (lb.d == 64)].set_index(["detector", "model"])
    reg("8", lb.loc[("ar8", "step"), "paired_tail"], "[int] AR(8) paired tail")
    for det, toks in (("lstm16", ("15", "15")), ("lstm32", ("19", "21")), ("lstm64", ("16", "21")),
                      ("lstm128", ("17", "24"))):
        tails = sorted(lb.loc[[(det, "noise"), (det, "step")], "paired_tail"])
        reg(toks[0], tails[0], f"[int] {det} paired tail, min over step/noise")
        reg(toks[1], tails[1], f"[int] {det} paired tail, max over step/noise")
    reg("4.2", lb.loc[("lstm16", "step"), "paired_excess"], "v3 look-back 16 extra alarms per step fault")
    reg("6.3", lb.loc[("lstm128", "step"), "paired_excess"], "v3 look-back 128 extra alarms per step fault")
    reg("6.1", lb.loc[("lstm64", "step"), "paired_excess"], "v3 look-back 64 extra alarms per step fault")
    sh = rd("echo_paired_setH.csv").iloc[0]
    reg("6.1", sh.paired_excess, "v3 campaign LSTM extra alarms on set H")
    reg("30", sh.paired_tail, "[int] campaign LSTM paired tail on set H")
    reg("12", sh.n_channels, "[int] set H channels")

    # training experiment
    t = rd("tstr_summary.csv").set_index("source")
    reg("0.82", t.loc["real", "auc_seed_mean"], "v3 TSTR AUC, real")
    reg("0.82", t.loc["DDPM", "auc_seed_mean"], "v3 TSTR AUC, DDPM")
    reg("0.84", t.loc["real + DDPM", "auc_seed_mean"], "v3 TSTR AUC, real + DDPM")
    reg("0.75", t.loc["WGAN-GP curated", "auc_seed_mean"], "v3 TSTR AUC, curated GAN")
    reg("0.68", t.loc["WGAN-GP uncurated", "auc_seed_mean"], "v3 TSTR AUC, uncurated GAN")
    reg("0.71", t.loc["parametric", "auc_seed_mean"], "v3 TSTR AUC, parametric")
    p = rd("tstr_pairs.csv").set_index(["a", "b"])
    for (a, b), (d_, lo, hi) in (((("DDPM", "real")), ("-0.001", "-0.031", "0.018")),
                                 ((("real + DDPM", "real")), ("0.015", "0.002", "0.027")),
                                 ((("WGAN-GP uncurated", "real")), ("-0.14", "-0.33", "-0.02")),
                                 ((("real + WGAN-GP curated", "real")), ("-0.04", "-0.13", "0.01"))):
        r = p.loc[(a, b)]
        reg(d_, r["diff"], f"v3 TSTR paired difference {a} - {b}")
        reg(lo, r.lo95, f"v3 TSTR paired difference {a} - {b}, lower")
        reg(hi, r.hi95, f"v3 TSTR paired difference {a} - {b}, upper")

    # training experiment: composition of the test set (Section 4.6)
    z = np.load(OUT3 / "tstr_scores.npz")
    y, owner = z["y"], z["owner"]
    n_anom = pd.Series(owner[y == 1]).value_counts()
    reg("786", int(y.sum()), "[int] training experiment: real anomaly windows of set H (test)")
    reg("1200", int((y == 0).sum()), "training experiment: nominal test windows, 100 per clean stream of set H")
    reg("541", int(n_anom.iloc[:3].sum()), "[int] anomalous test windows of the three largest test channels")
    reg("300", int(sum((owner[y == 0] == ch).sum() for ch in n_anom.index[:3])),
        "[int] nominal test windows of those three channels")

    # training experiment: controls (v3_tstr_controls.py)
    k = rd("tstr_controls.csv")
    kv = lambda src, m: k[(k.source == src) & (k.metric == m)].iloc[0]  # noqa: E731
    reg("0.85", kv("real", "within-channel AUC").value, "v3 TSTR within-channel AUC, real")
    reg("0.85", kv("DDPM", "within-channel AUC").value, "v3 TSTR within-channel AUC, DDPM")
    reg("0.83", kv("parametric", "within-channel AUC").value, "v3 TSTR within-channel AUC, parametric")
    sp = k[k.metric.str.startswith("split-only")]
    reg("0.45", sp.value.min(), "v3 TSTR split-only AUC, min over sources")
    reg("0.52", sp.value.max(), "v3 TSTR split-only AUC, max over sources")
    # "every interval containing 0.5": every lower bound below 0.5 and every upper above
    reg("0.5", sp.lo95.max(), "v3 TSTR split-only AUC intervals: largest lower bound < 0.5", kind="lt")
    reg("0.5", 1.0 - sp.hi95.min(), "v3 TSTR split-only AUC intervals: 1 - smallest upper bound < 0.5",
        kind="lt")
    pc = rd("tstr_controls_pairs.csv").set_index(["a", "b"])
    for (a, b), (d_, lo, hi) in ((("DDPM", "real"), ("0.001", "-0.010", "0.013")),
                                 (("real + DDPM", "real"), ("0.008", "-0.001", "0.027"))):
        r = pc.loc[(a, b)]
        reg(d_, r["diff"], f"v3 TSTR within-channel paired difference {a} - {b}")
        reg(lo, r.lo95, f"v3 TSTR within-channel paired difference {a} - {b}, lower")
        reg(hi, r.hi95, f"v3 TSTR within-channel paired difference {a} - {b}, upper")
