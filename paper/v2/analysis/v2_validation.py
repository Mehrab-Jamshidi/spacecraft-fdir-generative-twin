"""
v2 real-fault validation (protocol sections 10 and 11).

For every labelled anomaly (length >= 8) of the eligible channels:
  outcome   y = 1 if the LSTM raises at least one alarm in
              [s, s + min(20, d - 1)] at T-op(20, P0 = 0.05)
  prediction p = the channel's own envelope P_20(alpha_hat, d) (same detector,
              same threshold), bilinear in (alpha, d); clamps are flagged
  alpha_hat inverts a calibration curve T(alpha) built with the SAME fault
              model and injection type as the envelope (400 injected 64-step
              windows per alpha, the same windows for both statistics), by
              first upcrossing; two statistics:
                predictive     T_ar: AR(8) one-step residual RMS / clean RMS
                distributional six-feature diagonal Mahalanobis displacement
  grade     A: calibration strictly increasing, alpha_hat inside the grid,
              d <= 256; B: one condition fails; C: more.

Exploratory: set H (held-out), all fault models, both injections, by grade.
Confirmatory (fixed in notes/protocol_v2_2026-10-02.md before any v2 data):
  set I, LSTM, additive spike-train envelope, T-op(20, 0.05), all anomalies;
  H1 AUC(pred) > 0.5;  H2 Brier(dist) - Brier(pred) > 0;
  one-sided channel-cluster bootstrap (10^4), Holm over {H1, H2}.
  Secondary families, Holm within each: {H1, H2} x {step, ramp, noise};
  {H1, H2} on contextual-class channels; {H1, H2} on anomalies graded A
  under both statistics.
Fault-model comparison (section 11): Brier score of each model's predictions
  (predictive placement), pairwise paired differences with channel-cluster
  bootstrap intervals; H: all models, I: parametric models.
Exploratory, not tests: channel-level Spearman rho; the paper's F1-based channel
  comparison with prevalence matched (predicted point-adjust F1 at T-dep from
  the envelope's hit probabilities, the channel's own anomaly lengths and its
  nominal false-positive rate, against the observed point-adjust F1).

Implementation details fixed before the confirmatory data were examined:
  * windows of a real anomaly: its 64-step windows (stride 16) if d >= 64,
    otherwise one 64-step window centred on it (as the paper);
  * a missing envelope duration (infeasible cell) clamps d to the nearest
    available duration of that channel, flagged;
  * steps of the outcome window where the LSTM score is undefined (t < 64)
    count as no alarm, flagged;
  * AUC by average ranks (Mann-Whitney); bootstrap resamples lacking one
    outcome class give no AUC, are skipped and counted; p = fraction of the
    remaining resamples at or beyond the null value; all statistics of one
    analysis use the same resamples.
USAGE   python analysis/v2_validation.py [--scope exploratory|all]
Outputs results/v2/validation_*.csv
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from v2_common import (ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, INJ_CODE, MODEL_CODE,
                       OUT, RAW, SEED, apply_fault, k3, blocks, labels_table,
                       learned_pool, load_channel, parse_windows, t_op, waveform)
from v2_stats import B, BOOT_SEED
from wp2_severity_metric import ar_severity, fit_ar
from wp2_validity import features, standardised_distance, windowise
from _paths import REPO

N_CAL = 400
WIN = 64
L_VAL, P0_VAL = 20, 0.05
MODELS_ALL = ("step", "ramp", "spike", "noise", "learned", "learned_old")
# amendment A8 (notes/protocol_v2_amendments.md): 'learned' is the generator retrained
# on the eligible channels, 'learned_old' the thesis generator; both exploratory (set H)
POOL_NEW = OUT / "generator" / "gan_v5_eligible_synth_{}.npy"
POOL_OLD = REPO / "data" / "synthetic" / "gan_v4_clean_synth_{}.npy"


def calib_rng(chan_num, model, inj):
    return np.random.default_rng([SEED, chan_num, MODEL_CODE[model], INJ_CODE[inj], 3])


def statistics(wins, coef, base_rms, mu, sd):
    return (ar_severity(wins, coef, base_rms),
            standardised_distance(features(wins), mu, sd))


def first_upcross(curve, t, alphas):
    """alpha at which the calibration curve first reaches t (linear interpolation);
    status left (below the curve's first value) / right (never reached)."""
    if t <= curve[0]:
        return alphas[0], "left"
    for i in range(1, len(alphas)):
        if t <= curve[i]:
            y0, y1 = curve[i - 1], curve[i]
            if y1 == y0:
                return alphas[i], "ok"
            return alphas[i - 1] + (t - y0) * (alphas[i] - alphas[i - 1]) / (y1 - y0), "ok"
    return alphas[-1], "right"


def bilinear(surf: pd.DataFrame, a, d, alphas):
    """surf: alpha x d table of one channel's envelope. Returns (value, flag)."""
    D = [x for x in DURATIONS if x in surf.columns and surf[x].notna().all()]
    if not D:
        return np.nan, "no_envelope"
    flags = []
    dc = min(max(d, D[0]), D[-1])
    if dc != d:
        flags.append("d_clamped_high" if d > D[-1] else "d_clamped_low")

    def br(v, g):
        if v <= g[0]:
            return 0, 0, 0.0
        if v >= g[-1]:
            return len(g) - 1, len(g) - 1, 0.0
        i = int(np.searchsorted(g, v)) - 1
        return i, i + 1, (v - g[i]) / (g[i + 1] - g[i])

    i0, i1, ta = br(a, alphas)
    j0, j1, td = br(dc, D)
    S = surf.loc[alphas, D].to_numpy(float)
    v = (S[i0, j0] * (1 - ta) * (1 - td) + S[i1, j0] * ta * (1 - td)
         + S[i0, j1] * (1 - ta) * td + S[i1, j1] * ta * td)
    return float(v), "+".join(flags) if flags else "ok"


def auc(p, y):
    y = np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def cluster_boot(chan, arrays, fn, seed=BOOT_SEED, b=B):
    """Channel-cluster bootstrap of fn(*arrays[idx]). The same seed gives the
    same resamples for every statistic (paired)."""
    chans, inv = np.unique(np.asarray(chan), return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(chans))]
    rng = np.random.default_rng(seed)
    out = np.full(b, np.nan)
    for i in range(b):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(chans), size=len(chans))])
        out[i] = fn(*(a[idx] for a in arrays))
    return out


def one_sided_p(boot, null):
    v = boot[np.isfinite(boot)]
    return float(np.mean(v <= null)) if len(v) else np.nan


# ---------------------------------------------------------------- records
def build_records(scope):
    ch = pd.read_csv(OUT / "channels.csv").set_index("chan_id")
    cells = pd.read_csv(OUT / "cells.csv.gz")
    cells = cells[cells.detector == "lstm"].copy()
    cells["P20"] = cells[f"det_L{L_VAL}_op{P0_VAL}"] / cells.n_faults
    cells["Phit_dep"] = cells.hit_dep / cells.n_faults
    lab = labels_table().set_index("chan_id")
    load = lambda p: (np.load(str(p).format("point")).astype(np.float32),  # noqa: E731
                      np.load(str(p).format("contextual")).astype(np.float32))
    pools = {"learned": load(POOL_NEW), "learned_old": load(POOL_OLD)}
    recs, curves, chan_rows = [], [], []
    for chan, crow in ch.iterrows():
        if not crow.eligible:
            continue
        vset = "H" if crow.heldout else "I"
        if scope == "exploratory" and vset != "H":
            continue
        info = json.loads((RAW / f"{chan}.json").read_text())
        z = np.load(RAW / f"{chan}.npz")
        chan_num = info["label_row"]
        train, test = load_channel(chan)
        a0, b0 = (int(v) for v in z["clean_bounds"])
        clean = test[a0:b0]
        cs = z["lstm_clean"].astype(np.float64)
        thr = t_op(cs, L_VAL, P0_VAL)
        st = z["lstm_test"].astype(np.float64)
        seqs = parse_windows(lab.loc[chan, "anomaly_sequences"])
        cls_list = [c.strip() for c in str(lab.loc[chan, "class"]).strip("[]").split(",")]
        coef, base_rms = fit_ar(clean.astype(np.float64))
        F_nom = features(windowise(clean.astype(np.float64)))
        mu, sd = F_nom.mean(axis=0), F_nom.std(axis=0)
        sd[sd < 1e-9] = 1.0
        models = ["step", "ramp", "spike", "noise"] + (["learned", "learned_old"] if vset == "H" else [])
        pool_of = ({m: learned_pool(lab.loc[chan, "class"], *pools[m]) for m in pools}
                   if vset == "H" else {})

        # ---- observed point-adjust F1 on the real test split at T-dep (for the
        #      exploratory prevalence-matched channel comparison)
        _, b_blk = blocks(info["n_train"])
        thr_dep = k3(z["lstm_train"].astype(np.float64)[b_blk:])
        a_dep = np.where(np.isfinite(st), st > thr_dep, False)
        ylab = np.zeros(len(test), bool)
        for s, e in seqs:
            ylab[max(0, s):min(len(test), e)] = True
        tp_pa = sum(min(len(test), e) - max(0, s) for s, e in seqs
                    if a_dep[max(0, s):min(len(test), e)].any())
        fp_obs = int((a_dep & ~ylab).sum())
        fn_pa = int(ylab.sum()) - tp_pa
        f1_obs = 2 * tp_pa / (2 * tp_pa + fp_obs + fn_pa) if (2 * tp_pa + fp_obs + fn_pa) else 0.0
        fpr_clean_dep = float((cs[np.isfinite(cs)] > thr_dep).mean())

        # ---- real anomalies: outcome and the two statistics
        reals = []
        for k, (s, e) in enumerate(seqs):
            s, e = max(0, s), min(len(test), e)
            d = e - s
            if d < 8:
                continue
            w = st[s:s + min(L_VAL, d - 1) + 1]
            y = int(np.any(w[np.isfinite(w)] > thr))
            seg = test[s:e].astype(np.float64)
            if d >= WIN:
                wins = windowise(seg)
            else:
                c = (s + e) // 2
                lo = max(0, min(len(test) - WIN, c - WIN // 2))
                wins = test[lo:lo + WIN].astype(np.float64)[None, :]
            t_ar, t_ds = statistics(wins, coef, base_rms, mu, sd)
            prev = any((e2 > s - 64) and (s2 < s) for j, (s2, e2) in enumerate(seqs) if j != k)
            reals.append(dict(k=k, s=s, d=d, y=y, cls_anom=cls_list[k] if k < len(cls_list) else "",
                              T_ar=float(np.median(t_ar)), T_dist=float(np.median(t_ds)),
                              undefined_steps=int((~np.isfinite(w)).sum()),
                              prev_anomaly_in_lookback=bool(prev)))

        for inj in ("add", "blend"):
            alphas = ALPHAS_ADD if inj == "add" else ALPHAS_BLEND
            akeys = [round(v, 6) for v in alphas]
            for model in models:
                base_model = "learned" if model.startswith("learned") else model
                rng = calib_rng(chan_num, base_model, inj)          # same draws for both pools
                starts = rng.integers(0, len(clean) - WIN, size=N_CAL)
                gs = [waveform(base_model, WIN, rng, pool_of.get(model)) for _ in range(N_CAL)]
                cur_ar, cur_ds = [], []
                for a in alphas:
                    W = np.empty((N_CAL, WIN))
                    for j, s0 in enumerate(starts):
                        x = clean[s0:s0 + WIN].astype(np.float32).copy()
                        apply_fault(x, 0, gs[j], a, inj, base_model)
                        W[j] = x
                    t1, t2 = statistics(W, coef, base_rms, mu, sd)
                    cur_ar.append(float(np.median(t1)))
                    cur_ds.append(float(np.median(t2)))
                cur_ar, cur_ds = np.array(cur_ar), np.array(cur_ds)
                mono_ar, mono_ds = bool(np.all(np.diff(cur_ar) > 0)), bool(np.all(np.diff(cur_ds) > 0))
                curves.append(dict(chan_id=chan, set=vset, inj=inj, model=model,
                                   monotone_pred=mono_ar, monotone_dist=mono_ds,
                                   curve_pred=json.dumps([round(v, 4) for v in cur_ar]),
                                   curve_dist=json.dumps([round(v, 4) for v in cur_ds])))
                env = cells[(cells.chan_id == chan) & (cells.inj == inj) & (cells.model == model)]
                surf = env.pivot_table(index="alpha", columns="d", values="P20")
                surf.index = [round(v, 6) for v in surf.index]
                surf = surf.reindex(akeys)
                hit = env.pivot_table(index="alpha", columns="d", values="Phit_dep")
                hit.index = [round(v, 6) for v in hit.index]
                hit = hit.reindex(akeys)
                for r in reals:
                    row = dict(chan_id=chan, set=vset, cls=crow.cls, inj=inj, model=model,
                               anomaly=r["k"], s=r["s"], d=r["d"], y=r["y"], cls_anomaly=r["cls_anom"],
                               undefined_steps=r["undefined_steps"],
                               prev_anomaly_in_lookback=r["prev_anomaly_in_lookback"])
                    for stat, cur, mono, t in (("pred", cur_ar, mono_ar, r["T_ar"]),
                                               ("dist", cur_ds, mono_ds, r["T_dist"])):
                        a_hat, a_st = first_upcross(cur, t, alphas)
                        p, flag = bilinear(surf, a_hat, r["d"], akeys)
                        ph, _ = bilinear(hit, a_hat, r["d"], akeys)
                        bad = int(not mono) + int(a_st != "ok") + int(r["d"] > 256)
                        row.update({f"T_{stat}": t, f"alpha_{stat}": a_hat, f"status_{stat}": a_st,
                                    f"monotone_{stat}": mono, f"p_{stat}": p, f"flag_{stat}": flag,
                                    f"phit_dep_{stat}": ph, f"grade_{stat}": "ABC"[min(bad, 2)]})
                    recs.append(row)
        chan_rows.append(dict(chan_id=chan, set=vset, cls=crow.cls, n_test=len(test),
                              n_anomalous=int(ylab.sum()), n_anomalies=len(seqs),
                              n_validated=len(reals), thr_dep=thr_dep,
                              fpr_clean_dep=fpr_clean_dep, f1pa_obs_dep=f1_obs))
        print(f"  {chan:<5} set {vset}  anomalies {len(reals)}  thr {thr:.3g}", flush=True)
    return pd.DataFrame(recs), pd.DataFrame(curves), pd.DataFrame(chan_rows)


# ---------------------------------------------------------------- analyses
def evaluate(df, label):
    """AUC and Brier for both statistics, channel-cluster bootstrap intervals,
    one-sided bootstrap p for H1 (AUC_pred > 0.5) and H2 (Brier gain > 0)."""
    out = dict(analysis=label, n_anomalies=len(df), n_channels=df.chan_id.nunique(),
               n_detected=int(df.y.sum()) if len(df) else 0)
    if len(df) < 4 or df.y.nunique() < 2:
        out["note"] = "fewer than 4 anomalies or a single outcome class"
        return out
    pp, pd_, y, c = (df.p_pred.to_numpy(float), df.p_dist.to_numpy(float),
                     df.y.to_numpy(int), df.chan_id.to_numpy())
    out.update(auc_pred=auc(pp, y), auc_dist=auc(pd_, y), brier_pred=brier(pp, y),
               brier_dist=brier(pd_, y), mean_p_pred=float(pp.mean()),
               mean_p_dist=float(pd_.mean()), mean_y=float(y.mean()))
    out["brier_gain"] = out["brier_dist"] - out["brier_pred"]
    ba = cluster_boot(c, (pp, y), auc)
    bd = cluster_boot(c, (pd_, y), auc)
    bg = cluster_boot(c, (pp, pd_, y), lambda a_, b_, y_: brier(b_, y_) - brier(a_, y_))
    out.update(auc_pred_lo95=np.nanpercentile(ba, 2.5), auc_pred_hi95=np.nanpercentile(ba, 97.5),
               auc_dist_lo95=np.nanpercentile(bd, 2.5), auc_dist_hi95=np.nanpercentile(bd, 97.5),
               brier_gain_lo95=np.nanpercentile(bg, 2.5), brier_gain_hi95=np.nanpercentile(bg, 97.5),
               p_H1=one_sided_p(ba, 0.5), p_H2=one_sided_p(bg, 0.0),
               boot_skipped_auc=int(np.isnan(ba).sum()))
    g = df.groupby("chan_id").agg(p_pred=("p_pred", "mean"), p_dist=("p_dist", "mean"), y=("y", "mean"))
    out["n_channels_both_outcomes"] = int(((g.y > 0) & (g.y < 1)).sum())
    if len(g) >= 4 and g.y.nunique() > 1:
        out["rho_channel_pred"] = float(spearmanr(g.p_pred, g.y).statistic)
        out["rho_channel_dist"] = float(spearmanr(g.p_dist, g.y).statistic)
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    running, m = 0.0, len(ok)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def model_comparison(recs, vset, inj, models):
    """Section 11: Brier of each model's (predictive-placement) predictions and
    pairwise paired differences, channel-cluster bootstrap."""
    d = recs[(recs.set == vset) & (recs.inj == inj) & recs.model.isin(models)]
    if d.empty:
        return []
    wide = d.pivot_table(index=["chan_id", "anomaly"], columns="model", values="p_pred")
    yy = d.drop_duplicates(["chan_id", "anomaly"]).set_index(["chan_id", "anomaly"]).y
    wide = wide.join(yy).dropna()
    if wide.empty:
        return []
    c = wide.index.get_level_values(0).to_numpy()
    y = wide.y.to_numpy(int)
    rows = []
    for m in models:
        if m not in wide:
            continue
        p = wide[m].to_numpy(float)
        bb = cluster_boot(c, (p, y), brier)
        ba = cluster_boot(c, (p, y), auc)
        bc = cluster_boot(c, (p, y), lambda p_, y_: float(np.mean(p_) - np.mean(y_)))
        rows.append(dict(set=vset, inj=inj, comparison=m, n_anomalies=len(y),
                         n_channels=len(np.unique(c)), brier=brier(p, y),
                         brier_lo95=np.nanpercentile(bb, 2.5), brier_hi95=np.nanpercentile(bb, 97.5),
                         auc=auc(p, y), auc_lo95=np.nanpercentile(ba, 2.5),
                         auc_hi95=np.nanpercentile(ba, 97.5),
                         calib_bias=float(p.mean() - y.mean()),
                         calib_bias_lo95=np.nanpercentile(bc, 2.5),
                         calib_bias_hi95=np.nanpercentile(bc, 97.5)))
    for m1, m2 in combinations([m for m in models if m in wide], 2):
        p1, p2 = wide[m1].to_numpy(float), wide[m2].to_numpy(float)
        bd = cluster_boot(c, (p1, p2, y), lambda a_, b_, y_: brier(a_, y_) - brier(b_, y_))
        lo, hi = np.nanpercentile(bd, [2.5, 97.5])
        rows.append(dict(set=vset, inj=inj, comparison=f"{m1} - {m2}", n_anomalies=len(y),
                         n_channels=len(np.unique(c)), brier_diff=brier(p1, y) - brier(p2, y),
                         brier_diff_lo95=lo, brier_diff_hi95=hi,
                         interval_excludes_zero=bool(lo > 0 or hi < 0)))
    return rows


def f1_channel_comparison(recs, chans, vset, inj, model, stat="pred"):
    """Exploratory: predicted point-adjust F1 at T-dep, prevalence-matched to the
    channel (its anomalies' lengths and its test length), against the observed."""
    d = recs[(recs.set == vset) & (recs.inj == inj) & (recs.model == model)]
    rows = []
    ci = chans.set_index("chan_id")
    for chan, g in d.groupby("chan_id"):
        cr = ci.loc[chan]
        tp = float((g.d * g[f"phit_dep_{stat}"]).sum())
        pos = float(g.d.sum())
        fp = cr.fpr_clean_dep * (cr.n_test - cr.n_anomalous)
        den = 2 * tp + fp + (pos - tp)
        rows.append(dict(chan_id=chan, set=vset, inj=inj, model=model,
                         f1pa_pred=2 * tp / den if den > 0 else 0.0,
                         f1pa_obs=cr.f1pa_obs_dep, n_validated=len(g),
                         share_of_anomalous_steps_validated=pos / max(cr.n_anomalous, 1)))
    out = pd.DataFrame(rows)
    if len(out) >= 4:
        out["rho_set"] = float(spearmanr(out.f1pa_pred, out.f1pa_obs).statistic)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("exploratory", "all"), default="all")
    args = ap.parse_args()
    recs, curves, chans = build_records(args.scope)
    sfx = "" if args.scope == "all" else "_exploratory_only"
    recs.to_csv(OUT / f"validation_anomalies{sfx}.csv", index=False)
    curves.to_csv(OUT / f"validation_curves{sfx}.csv", index=False)
    chans.to_csv(OUT / f"validation_channels{sfx}.csv", index=False)

    # ---------------- exploratory: held-out set H, every model, both injections, by grade
    rows = []
    for inj in ("add", "blend"):
        for model in MODELS_ALL:
            d_ = recs[(recs.set == "H") & (recs.inj == inj) & (recs.model == model)]
            if d_.empty:
                continue
            for subset, grades in (("all", "ABC"), ("grades A-B under both", "AB"),
                                   ("grade A under both", "A")):
                sel = d_.grade_pred.isin(list(grades)) & d_.grade_dist.isin(list(grades))
                rows.append(dict(scope="exploratory H", inj=inj, model=model, subset=subset,
                                 **evaluate(d_[sel], f"H {inj} {model} {subset}")))
    pd.DataFrame(rows).to_csv(OUT / f"validation_exploratory{sfx}.csv", index=False)

    cmp_rows = model_comparison(recs, "H", "add", list(MODELS_ALL))
    cmp_rows += model_comparison(recs, "H", "blend", list(MODELS_ALL))
    f1c = [f1_channel_comparison(recs, chans, "H", inj, m)
           for inj in ("add", "blend") for m in ("learned", "learned_old")]
    if args.scope == "all":
        # ---------------- confirmatory: independent set I (pre-registered)
        conf = []
        I = recs[(recs.set == "I") & (recs.inj == "add")]
        prim = evaluate(I[I.model == "spike"], "I add spike PRIMARY")
        adj = holm([prim.get("p_H1", np.nan), prim.get("p_H2", np.nan)])
        prim.update(p_H1_holm=adj[0], p_H2_holm=adj[1])
        conf.append(dict(scope="confirmatory I PRIMARY", family="primary", model="spike",
                         subset="all anomalies", **prim))
        # secondary family 1: {H1, H2} x {step, ramp, noise}
        sec = {m: evaluate(I[I.model == m], f"I add {m}") for m in ("step", "ramp", "noise")}
        adj = holm([sec[m].get(h, np.nan) for m in sec for h in ("p_H1", "p_H2")])
        for i, m in enumerate(sec):
            sec[m].update(p_H1_holm=adj[2 * i], p_H2_holm=adj[2 * i + 1])
            conf.append(dict(scope="confirmatory I secondary", family="other parametric models",
                             model=m, subset="all anomalies", **sec[m]))
        spk = I[I.model == "spike"]
        for fam, sub in (("contextual-class channels", spk[spk.cls == "contextual"]),
                         ("grade A under both", spk[(spk.grade_pred == "A") & (spk.grade_dist == "A")])):
            r = evaluate(sub, f"I add spike {fam}")
            adj = holm([r.get("p_H1", np.nan), r.get("p_H2", np.nan)])
            r.update(p_H1_holm=adj[0], p_H2_holm=adj[1])
            conf.append(dict(scope="confirmatory I secondary", family=fam, model="spike",
                             subset=fam, **r))
        pd.DataFrame(conf).to_csv(OUT / "validation_confirmatory.csv", index=False)
        cmp_rows += model_comparison(recs, "I", "add", ["step", "ramp", "spike", "noise"])
        cmp_rows += model_comparison(recs, "I", "blend", ["step", "ramp", "spike", "noise"])
        f1c += [f1_channel_comparison(recs, chans, "I", "add", "spike"),
                f1_channel_comparison(recs, chans, "I", "blend", "spike")]
    pd.DataFrame(cmp_rows).to_csv(OUT / f"validation_model_comparison{sfx}.csv", index=False)
    pd.concat(f1c).to_csv(OUT / f"validation_f1_channels{sfx}.csv", index=False)
    print("wrote validation outputs", sfx or "(all)")


if __name__ == "__main__":
    main()
