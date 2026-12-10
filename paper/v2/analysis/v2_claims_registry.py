"""
Registry of every number stated in the revised manuscript (v2 analysis), with the
computation that reproduces it from results/v2. Used by v2_claims_audit.py.
One reg() line per printed number; the token is the number exactly as printed.
Numbers quoted from other documents (the thesis, cited papers) are in the
audit's allow-list instead, with their source.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v2_common import OUT, RAW, load_channel

# Two registered quantities are computed from the campaign's raw per-channel outputs
# (results/v2/raw/, about 1 GB, not committed). Where those outputs are present the
# registry recomputes them and writes the few values it needs to these two files, which
# are committed, so that the audit also runs in the public repository without them.
DERIVED_Q99 = OUT / "clean_stream_q99.csv"
DERIVED_ONSET = OUT / "onset_amplitude_setH.csv"


def _have_raw(chans):
    return all((RAW / f"{c}.npz").exists() for c in chans)


def clean_stream_q99(chans):
    """Per channel, the 99th percentile of |x[t+1] - x[t]| on the clean stream."""
    if _have_raw(chans):
        q = {}
        for chan in chans:
            _, test = load_channel(chan)
            a0, b0 = (int(v) for v in np.load(RAW / f"{chan}.npz")["clean_bounds"])
            q[chan] = np.percentile(np.abs(np.diff(test[a0:b0].astype(np.float64))), 99)
        pd.DataFrame({"chan_id": list(q), "q99": list(q.values())}).to_csv(DERIVED_Q99, index=False)
        return pd.Series(q)
    return pd.read_csv(DERIVED_Q99).set_index("chan_id").q99.reindex(chans)


def onset_amplitude_medians(chans):
    """Per channel, the median realised amplitude in the first 21 steps (peak |injected -
    clean|) of the additive 64-step faults at alpha = 1, for the learned model (code 4)
    and the step (code 0); returned as {code: [one median per channel]}."""
    if _have_raw(chans):
        rows = []
        for chan in chans:
            z = np.load(RAW / f"{chan}.npz")
            meta, amp = z["meta"], z["amp"]
            for code in (4, 0):
                s_ = (meta[:, 0] == 0) & (meta[:, 1] == code) & (meta[:, 2] == 4) & (meta[:, 3] == 64)
                rows.append(dict(chan_id=chan, model_code=code, median_amplitude=float(np.median(amp[s_, 0]))))
        d = pd.DataFrame(rows)
        d.to_csv(DERIVED_ONSET, index=False)
    else:
        d = pd.read_csv(DERIVED_ONSET)
    return {code: d[d.model_code == code].median_amplitude.tolist() for code in (4, 0)}


def load():
    R = {}
    rd = lambda f: pd.read_csv(OUT / f) if (OUT / f).exists() else None  # noqa: E731
    for k, f in (("ch", "channels.csv"), ("con", "contours_PL.csv"), ("env", "envelope_PL.csv"),
                 ("eff", "axis_effects_PL.csv"), ("f1e", "f1_effects.csv"), ("rec", "reconciliation.csv"),
                 ("dep", "deployable.csv"), ("echo", "echo_summary.csv"), ("echoc", "echo_cells.csv"),
                 ("lb", "echo_lookback_summary.csv"), ("vconf", "validation_confirmatory.csv"),
                 ("vexp", "validation_exploratory.csv"), ("vanom", "validation_anomalies.csv"),
                 ("vcmp", "validation_model_comparison.csv"), ("mot", "motivation_summary.csv"),
                 ("dd", "detector_diag.csv"), ("vd", "vae_diag.csv"), ("facts", "dataset_facts.csv")):
        R[k] = rd(f)
    for k in ("con", "env", "eff"):
        R[k]["L"] = R[k].L.astype(str)
    R["gq"] = pd.read_csv(OUT / "generator" / "generator_quality.csv")
    R["gs"] = pd.read_csv(OUT / "generator" / "generator_saturation.csv")
    R["cells"] = pd.read_csv(OUT / "cells.csv.gz", usecols=[
        "chan_id", "detector", "inj", "model", "alpha", "d", "det_L20_op0.05", "n_faults",
        "amp_step_into_fault_mean"])
    R["amp"] = pd.read_csv(OUT / "amp_detection.csv.gz")
    return R


def contour(con, det, model, s, L, preq, d, col="mean", thr="op0.05"):
    r = con[(con.detector == det) & (con.inj == "add") & (con.model == model) & (con.set == s)
             & (con.L == L) & (con.thr == thr) & (con.preq == preq) & (con.d == d)]
    return float(r[f"alpha_{col}"].iloc[0])


def fill(reg):
    R = load()
    ch = R["ch"]
    elig = set(ch[ch.eligible].chan_id)
    held = ch[ch.heldout]
    H, inel = set(held[held.eligible].chan_id), set(held[~held.eligible].chan_id)
    gs, gq = R["gs"].set_index(["source", "cls"]), R["gq"]

    # ---------------------------------------------------------------- method
    fa = R["facts"]
    reg("4582", fa[fa.elig].n_clean.median(), "median clean-stream length, eligible channels")

    # ---------------------------------------------------------------- 5.1 data
    c = R["cells"]
    for a, tok_e, tok_i in ((0.1, "23%", "88%"),):
        s = c[(c.detector == "lstm") & (c.inj == "add") & (c.model == "step") & np.isclose(c.alpha, a) & (c.d == 64)]
        p = s["det_L20_op0.05"] / s.n_faults
        reg(tok_e, 100 * p[s.chan_id.isin(H)].mean(), "P20 step a=0.1 eligible held-out")
        reg(tok_i, 100 * p[s.chan_id.isin(inel)].mean(), "P20 step a=0.1 ineligible held-out")
    rec = R["rec"].set_index(R["rec"].step.str.split(" ").str[0] + "_" + R["rec"].metric)
    reg("0.82", float(rec.loc["R1_PA-F1 >= 0.50", "contour_d64"]), "R1 contour at 64 steps")
    e = R["echoc"]
    e = e[(e.detector == "lstm") & (e.thr == "step01") & (e.inj == "add") & (e.model == "step")
          & np.isclose(e.alpha, 1.0) & (e.d == 64)]
    reg("22", e[e.chan_id.isin(inel)].excess_alarms_per_fault.mean(), "[int] post-fault alarms, ineligible held-out")
    reg("6", e[e.chan_id.isin(H)].excess_alarms_per_fault.mean(), "[int] post-fault alarms, eligible held-out")
    dep = R["dep"]
    x = dep[(dep.detector == "lstm") & dep.chan_id.isin(elig) & ~dep.degenerate_calibration]
    reg("57", len(x), "[int] channels with non-degenerate calibration block")
    reg("2.1%", 100 * x.fa_dep.median(), "LSTM T-dep per-step false-alarm rate, median")
    reg("29%", 100 * x.p0_L20_dep.median(), "LSTM T-dep false-call probability, 21-step windows, median")
    reg("79%", 100 * (x.p0_L20_dep > 0.05).mean(), "share of channels with T-dep false-call > 0.05")

    # generator
    reg("86%", 100 * gs.loc[("real: 13 ineligible non-held-out", "point"), "saturated"], "saturated, ineligible")
    reg("28.5%", 100 * gs.loc[("real: 48 eligible non-held-out", "point"), "saturated"], "saturated, eligible")
    reg("47%", 100 * gs.loc[("real: all 61 non-held-out", "point"), "saturated"], "saturated, thesis pool")
    reg("4.4%", 100 * gs.loc[("synthetic: thesis generator (v4)", "point"), "saturated"], "saturated, thesis gen")
    reg("12.5%", 100 * gs.loc[("synthetic: retrained v5_eligible", "point"), "saturated"], "saturated, retrained")
    reg("554", gs.loc[("real: 13 ineligible non-held-out", "point"), "saturated"] * 644, "saturated windows, ineligible")
    reg("941", gs.loc[("real: all 61 non-held-out", "point"), "saturated"] * 2000, "saturated windows, thesis pool")
    q = gq[gq.reference == "eligible"].set_index(["pool", "cls"])
    reg("0.37", q.loc[("v4_thesis", "point"), "frechet"], "Frechet thesis point")
    reg("0.45", q.loc[("v5_all", "point"), "frechet"], "Frechet v5_all point")
    reg("0.62", q.loc[("v5_eligible", "point"), "frechet"], "Frechet v5_eligible point")
    fr_ctx = [q.loc[(t, "contextual"), "frechet"] for t in ("v4_thesis", "v5_all", "v5_eligible")]
    reg("0.12", min(fr_ctx), "Frechet contextual, min")
    reg("0.14", max(fr_ctx), "Frechet contextual, max")

    # ---------------------------------------------------------------- 5.2 envelope
    env = R["env"]
    def p20(det, model, s, col="mean"):
        r = env[(env.detector == det) & (env.inj == "add") & (env.model == model) & (env.set == s)
                & (env.L == "20") & (env.thr == "op0.05") & (env.d == 64) & np.isclose(env.alpha, 1.0)]
        return float(r[col].iloc[0])
    reg("0.91", p20("lstm", "step", "HI"), "P20 step")
    reg("0.84", p20("lstm", "step", "HI", "lo95"), "P20 step lower")
    reg("0.96", p20("lstm", "step", "HI", "hi95"), "P20 step upper")
    reg("0.97", p20("lstm", "noise", "HI"), "P20 noise")
    reg("0.70", p20("lstm", "spike", "HI"), "P20 spike")
    reg("0.26", p20("lstm", "ramp", "HI"), "P20 ramp")
    reg("0.44", p20("lstm", "learned", "H"), "P20 learned")
    reg("0.29", p20("lstm", "learned", "H", "lo95"), "P20 learned lower")
    reg("0.61", p20("lstm", "learned", "H", "hi95"), "P20 learned upper")
    reg("0.84", p20("vaee", "step", "HI"), "P20 VAE-ELBO step")
    reg("0.90", p20("vaee", "noise", "HI"), "P20 VAE-ELBO noise")
    reg("0.28", p20("vaee", "spike", "HI"), "P20 VAE-ELBO spike")
    con = R["con"]
    st = [contour(con, "lstm", "step", "HI", "20", 0.9, d) for d in (16, 32, 64, 128, 256)]
    reg("1.0", np.mean(st), "LSTM step P20>=0.9 contour, about 1.0")
    lcb = [contour(con, "lstm", "step", "HI", "20", 0.9, d, "lcb95") for d in (16, 32, 64, 128, 256)]
    reg("1.1", min(lcb), "LSTM step lcb min")
    reg("1.4", max(lcb), "LSTM step lcb max")
    reg("3.4", 3 * min(lcb), "intro: lcb in standard deviations, min")
    reg("4.2", 3 * max(lcb), "intro: lcb in standard deviations, max")
    st01 = [contour(con, "lstm", "step", "HI", "20", 0.9, d, thr="op0.01") for d in (16, 32, 64, 128, 256)]
    reg("1.26", min(st01), "LSTM step P20>=0.9 contour at P0 = 0.01, min")
    reg("1.38", max(st01), "LSTM step P20>=0.9 contour at P0 = 0.01, max")
    nz = [contour(con, "lstm", "noise", "HI", "20", 0.9, d) for d in (16, 32, 64, 128, 256)]
    reg("0.5", np.mean(nz), "LSTM noise P20>=0.9 contour, about 0.5")
    lr = [contour(con, "lstm", "learned", "H", "20", 0.5, d) for d in (16, 32, 64, 128, 256)]
    reg("1.0", min(lr), "learned P20>=0.5 contour min")
    reg("1.7", max(lr), "learned P20>=0.5 contour max")
    p5 = [contour(con, "lstm", "step", "HI", "5", 0.9, d) for d in (16, 32, 64, 128)]
    reg("0.95", np.mean(p5), "LSTM step P5>=0.9 contour, about 0.95")
    v5 = [contour(con, det, "step", "HI", "5", 0.9, d) for det in ("vaee", "vaec") for d in (16, 32, 64, 128, 256)]
    reg("1.8", np.mean(v5), "VAE step P5>=0.9 contour, about 1.8")

    # ---------------------------------------------------------------- 5.3 duration
    eff = R["eff"]
    def deff(det, model, s, L):
        r = eff[(eff.detector == det) & (eff.inj == "add") & (eff.model == model) & (eff.set == s) & (eff.L == L)
                & (eff.effect == "duration_256_minus_16") & (eff["at"] == "alpha=1.0")]
        return float(r["mean"].iloc[0])
    small = max(abs(deff("lstm", m, s, L)) for m, s in (("step", "HI"), ("noise", "HI"), ("learned", "H"))
                for L in ("5", "10", "20"))
    reg("0.05", small, "max |duration effect| within deadline", "lt")
    reg("0.45", -deff("lstm", "ramp", "HI", "20"), "ramp loses 0.45")
    reg("0.17", -deff("lstm", "spike", "HI", "20"), "spike loses 0.17")
    reg("0.15", deff("vaee", "step", "HI", "full"), "VAE before-end step gain")
    reg("0.12", deff("vaee", "noise", "HI", "full"), "VAE before-end noise gain")
    reg("-0.07", deff("lstm", "step", "HI", "full"), "LSTM before-end step")
    reg("0.40", deff("lstm", "learned", "H", "full"), "LSTM before-end learned")
    reg("1.05%", 100 * np.median(48 / fa[fa.elig].n_clean), "faulty fraction d=16")
    reg("16.76%", 100 * np.median(768 / fa[fa.elig].n_clean), "faulty fraction d=256")
    f1 = R["f1e"]
    def f1e(model, s, conv, col="mean"):
        r = f1[(f1.detector == "lstm") & (f1.inj == "add") & (f1.model == model) & (f1.set == s) & (f1.thr == "step01")
               & (f1.conv == conv) & (f1.effect == "duration_256_minus_16") & (f1["at"] == "alpha=1.0")]
        return float(r[col].iloc[0])
    reg("0.31", f1e("step", "HI", "F1pa_raw"), "PA-F1 duration effect step")
    reg("0.28", f1e("step", "HI", "F1pa_raw", "lo95"), "PA-F1 effect lower")
    reg("0.33", f1e("step", "HI", "F1pa_raw", "hi95"), "PA-F1 effect upper")
    reg("0.20", f1e("step", "HI", "F1pw_raw"), "PW-F1 duration effect step")
    reg("-0.004", f1e("step", "HI", "F1pa_std"), "PA-F1 std effect step")
    reg("-0.04", f1e("step", "HI", "F1pw_std"), "PW-F1 std effect step")
    reg("0.30", f1e("learned", "H", "F1pa_std"), "learned PA-F1 std effect")
    reg("0.08", f1e("learned", "H", "F1pw_std"), "learned PW-F1 std effect")

    # ---------------------------------------------------------------- 5.4 injection
    s = c[(c.detector == "lstm") & np.isclose(c.alpha, 1.0) & c.chan_id.isin(elig)]
    med = s.groupby(["inj", "model"]).amp_step_into_fault_mean.median()
    reg("0.77", med[("blend", "ramp")], "blend ramp onset step")
    reg("0.89", med[("blend", "spike")], "blend spike onset step")
    reg("1.52", med[("blend", "learned")], "blend learned onset step")
    reg("0.17", med[("add", "ramp")], "additive ramp onset step")
    reg("0.30", med[("add", "spike")], "additive spike onset step")
    reg("0.05", med[("add", "learned")], "additive learned onset step")
    q99 = clean_stream_q99(sorted(elig))
    for inj, m, tok in (("blend", "ramp", "40%"), ("blend", "spike", "45%"), ("blend", "learned", "58%"),
                        ("add", "ramp", "23%"), ("add", "spike", "28%"), ("add", "learned", "8%")):
        x = s[(s.inj == inj) & (s.model == m)].groupby("chan_id").amp_step_into_fault_mean.mean()
        reg(tok, 100 * (x > q99.reindex(x.index)).mean(), f"share above nominal 99th pct, {inj} {m}")
    a = R["amp"]
    a = a[(a.detector == "lstm") & a.chan_id.isin(elig) & a.model.isin(["step", "ramp", "spike", "noise"])]
    g = a.groupby(["inj", "amp_lo"]).agg(n=("n", "sum"), det=("det20", "sum")).reset_index()
    g = g[g.n >= 200]
    g["p"] = g.det / g.n
    pv = g.pivot_table(index="amp_lo", columns="inj", values="p").dropna()
    reg("0.09", (pv["add"] - pv["blend"]).abs().max(), "add vs blend, largest difference", "lt")

    # ---------------------------------------------------------------- 5.5 VAE
    vd = R["vd"]
    v_old = vd[(vd.detector == "vaeold") & (vd.inj == "add")]
    reg("16", v_old.pre_excess.min(), "[int] old VAE pre-onset alarms min")
    reg("18", v_old.pre_excess.max(), "[int] old VAE pre-onset alarms max")
    reg("69%", 100 * v_old.P5_over_hit.min(), "old VAE P5/hit at T-dep, min")
    reg("99%", 100 * v_old.P5_over_hit.max(), "old VAE P5/hit at T-dep, max")
    v_c = vd[vd.detector.isin(["vaec", "vaee"]) & (vd.inj == "add")]
    reg("33%", 100 * v_c.P5_over_hit.min(), "causal VAE P5/hit at T-dep, min")
    reg("64%", 100 * v_c.P5_over_hit.max(), "causal VAE P5/hit at T-dep, max")
    vc20 = [contour(con, "vaec", "step", "HI", "20", 0.9, d) for d in (16, 32, 64, 128, 256)]
    ve20 = [contour(con, "vaee", "step", "HI", "20", 0.9, d) for d in (16, 32, 64, 128, 256)]
    reg("1.19", min(vc20), "thesis-loss VAE step P20>=0.9 contour, min")
    reg("1.35", max(vc20), "thesis-loss VAE step P20>=0.9 contour, max")
    reg("1.16", min(ve20), "ELBO VAE step P20>=0.9 contour, min")
    reg("1.33", max(ve20), "ELBO VAE step P20>=0.9 contour, max")
    reg("1.33", contour(con, "vaee", "step", "HI", "full", 0.9, 16), "VAE before-end d16 step P>=0.9")
    reg("1.00", contour(con, "lstm", "step", "HI", "full", 0.9, 16), "LSTM before-end d16 step P>=0.9")

    # ---------------------------------------------------------------- 5.6 echo
    es = R["echo"]
    def pooled(det, q, grp="eligible", model="step", a=1.0, d=64):
        r = es[(es.group == grp) & (es.detector == det) & (es.thr == "step01") & (es.inj == "add")
               & (es.model == model) & np.isclose(es.alpha, a) & (es.d == d) & (es.quantity == q)]
        return float(r["mean"].iloc[0])
    reg("32", pooled("lstm", "pooled_echo_length"), "[int] LSTM echo length")
    reg("4.3", pooled("lstm", "pooled_excess_alarms_per_fault"), "LSTM excess alarms")
    reg("63", pooled("vaee", "pooled_echo_length"), "[int] VAE echo length")
    reg("49", np.mean([pooled(v, "pooled_excess_alarms_per_fault") for v in ("vaec", "vaee")]), "[int] VAE excess")
    reg("25", pooled("lstm", "pooled_excess_alarms_per_fault", "ineligible: constant clean stream"),
        "[int] constant channels excess")
    lb = R["lb"]
    lbs = lb[np.isclose(lb.alpha, 1.0) & (lb.d == 64)].set_index(["detector", "model"])
    reg("3.7", lbs.loc[("lstm16", "step"), "excess_alarms"], "lookback excess lstm16")
    reg("6.4", lbs.loc[("lstm128", "step"), "excess_alarms"], "lookback excess lstm128")

    # ---------------------------------------------------------------- 5.7 validation
    vc = R["vconf"].set_index("family")
    p = vc.loc["primary"]
    reg("0.60", p.auc_pred, "confirmatory AUC predictive")
    reg("0.42", p.auc_pred_lo95, "confirmatory AUC lower")
    reg("0.77", p.auc_pred_hi95, "confirmatory AUC upper")
    reg("0.26", p.p_H1_holm, "H1 Holm p")
    reg("0.296", p.brier_pred, "Brier predictive")
    reg("0.320", p.brier_dist, "Brier distributional")
    reg("0.024", p.brier_gain, "Brier gain")
    reg("-0.054", p.brier_gain_lo95, "Brier gain lower")
    reg("0.101", p.brier_gain_hi95, "Brier gain upper")
    reg("0.27", p.p_H2_holm, "H2 Holm p")
    reg("0.42", p.mean_p_pred, "mean predicted probability, predictive")
    reg("0.53", p.mean_p_dist, "mean predicted probability, distributional")
    reg("0.30", p.mean_y, "observed detection rate, set I")
    reg("0.37", vc.loc["contextual-class channels"].auc_pred, "contextual AUC")
    ga = vc.loc["grade A under both"]
    reg("0.97", ga.auc_pred, "grade A AUC")
    reg("0.83", ga.auc_pred_lo95, "grade A AUC lower")
    reg("1.00", ga.auc_pred_hi95, "grade A AUC upper")
    va = R["vanom"]
    vI = va[(va.set == "I") & (va.inj == "add") & (va.model == "spike")]
    reg("63", int(vI.monotone_pred.sum()), "[int] set I: increasing predictive calibrations")
    reg("57", int(vI.monotone_dist.sum()), "[int] set I: increasing distributional calibrations")
    reg("21", int((vI.status_pred == "left").sum()), "[int] set I: placed below the grid")
    reg("14", int(((vI.status_pred == "left") & (vI.cls_anomaly == "contextual")).sum()),
        "[int] set I: contextual anomalies placed below the grid")
    reg("10", int((vI.status_pred == "right").sum()), "[int] set I: placed above the grid")
    reg("22", int((vI.d > 256).sum()), "[int] set I: longer than 256 steps")
    reg("14", int(((vI.grade_pred == "A") & (vI.grade_dist == "A")).sum()), "[int] set I: grade A under both")
    vH = va[(va.set == "H") & (va.inj == "add")]
    vHs = vH[vH.model == "spike"]
    ctxH = vHs[vHs.cls_anomaly == "contextual"]
    reg("7", int((ctxH.status_pred == "left").sum()), "[int] set H: contextual placed at the floor (seven)")
    reg("10", len(ctxH), "[int] set H: contextual anomalies (ten)")
    top = vH.groupby(["chan_id", "anomaly"]).alpha_pred.min()
    reg("2", int((top >= 3.0).sum()), "[int] set H: anomalies every model places at the top (two)")
    ve = R["vexp"]
    ee = ve[(ve.inj == "add") & (ve.subset == "all")]
    reg("0.73", ee.auc_pred.min(), "set H additive AUC min")
    reg("0.93", ee.auc_pred.max(), "set H additive AUC max")
    mc = R["vcmp"]
    b = mc[(mc.set == "I") & (mc.inj == "add") & mc.brier.notna()].set_index("comparison").brier
    reg("0.43", b["step"], "Brier step set I")
    reg("0.35", b["noise"], "Brier noise set I")
    reg("0.30", b["spike"], "Brier spike set I")
    reg("0.22", b["ramp"], "Brier ramp set I")
    mo = R["mot"]
    mo = mo[mo.subset == "all anomalies"].set_index("cls_anomaly")
    reg("49%", 100 * mo.loc["point", "det_lstm"], "LSTM point within 20")
    reg("14%", 100 * mo.loc["contextual", "det_lstm"], "LSTM contextual within 20")
    reg("41%", 100 * mo.loc["point", "det_limit"], "limit point within 20")
    reg("12%", 100 * mo.loc["contextual", "det_limit"], "limit contextual within 20")
    reg("97%", 100 * mo.loc["point", "detfull_lstm"], "LSTM point anywhere")
    reg("43%", 100 * mo.loc["contextual", "detfull_lstm"], "LSTM contextual anywhere")
    reg("81%", 100 * mo.loc["point", "detfull_limit"], "limit point anywhere")
    reg("26%", 100 * mo.loc["contextual", "detfull_limit"], "limit contextual anywhere")
    reg("0.16", mo.loc["point", "difffull_lstm_limit"], "point difference anywhere")
    reg("0.05", mo.loc["point", "difffull_lstm_limit_lo95"], "point difference lower")
    reg("0.30", mo.loc["point", "difffull_lstm_limit_hi95"], "point difference upper")
    reg("0.17", mo.loc["contextual", "difffull_lstm_limit"], "contextual difference anywhere")
    reg("-0.04", mo.loc["contextual", "difffull_lstm_limit_lo95"], "contextual difference lower")
    reg("0.39", mo.loc["contextual", "difffull_lstm_limit_hi95"], "contextual difference upper")
    ma = pd.read_csv(OUT / "motivation_anomalies.csv")
    reg("12", int(ma.full_window_capped.sum()), "[int] anomalies longer than half the clean stream")

    # ---------------------------------------------------------------- 6.3 generated faults
    # realised amplitude in the first 21 steps (peak |injected - clean|), alpha = 1,
    # d = 64, additive; median over channels of each channel's median
    med = onset_amplitude_medians(sorted(H))
    reg("0.8", np.median(med[4]), "retrained generator, realised amplitude near onset")
    reg("3", np.median(med[0]), "[int] step, realised amplitude near onset")

    # ---------------------------------------------------------------- 5.8 reconciliation
    r5 = R["rec"][R["rec"].metric == "P20 >= 0.50"].iloc[0]
    vals = [float(r5[f"contour_d{d}"]) for d in (16, 32, 64, 128, 256)]
    reg("1.02", min(vals), "R5 P20 contour min")
    reg("1.70", max(vals), "R5 P20 contour max")
