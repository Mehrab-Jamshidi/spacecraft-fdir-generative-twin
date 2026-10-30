"""
v2 secondary analyses (protocol sections 3, 4, 9, 12):
  A  F1 under three conventions: as designed (mean per-stream F1, as the paper),
     prevalence-standardised (pi = 0.059), post-fault-excluded; duration and
     severity effects with paired channel-bootstrap intervals
  B  F1-based contours (continuity with the paper)
  C  reconciliation R0-R5 on the held-out channels (learned model, LSTM)
  D  deployable thresholds: T-fit (in-sample, the paper) vs T-dep (held-out)
  E  post-fault alarms of the LSTM
  F  VAE: causal vs the paper's max-pooled score; detector training diagnostics
Outputs results/v2/f1_effects.csv, f1_contours.csv, reconciliation.csv,
        deployable.csv, postfault.csv, vae_diag.csv, detector_diag.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, OUT, PI_REF
from v2_envelope import channel_sets, load
from v2_stats import boot_means, contour_summary, surface


def f1_from_r_fpr(r, fpr, pi):
    p = np.where(pi * r + (1 - pi) * fpr > 0, pi * r / (pi * r + (1 - pi) * fpr + 1e-300), 0.0)
    return np.where(p + r > 0, 2 * p * r / (p + r + 1e-300), 0.0)


def add_f1_columns(cells):
    """F1 under the three conventions of protocol section 9.
    raw      : the mean per-stream F1, as the paper computed it (faulty fraction 3d/N)
    std      : recomputed from recall and the nominal false-positive rate at the
               reference prevalence PI_REF
    noecho   : alarms in the 64 post-fault steps are not counted as false positives
               (those steps are dropped from the negatives as well)"""
    new = {}
    for k in ("dep", "fit", "step01"):
        tp, fn, fp, tn = (cells[f"{k}_{x}"] for x in ("tp", "fn", "fp", "tn"))
        tpa, fna, fpE, nE = (cells[f"{k}_{x}"] for x in ("tp_pa", "fn_pa", "fpE", "nE"))
        r_pw, r_pa = tp / (tp + fn), tpa / (tpa + fna)
        fpr = fp / (fp + tn)
        fpr_ne = (fp - fpE) / ((fp - fpE) + (tn - (nE - fpE)))
        new[f"{k}_F1pa_raw"] = cells[f"{k}_f1pa_mean"]
        new[f"{k}_F1pw_raw"] = cells[f"{k}_f1pw_mean"]
        new[f"{k}_F1pa_std"] = f1_from_r_fpr(r_pa, fpr, PI_REF)
        new[f"{k}_F1pw_std"] = f1_from_r_fpr(r_pw, fpr, PI_REF)
        new[f"{k}_F1pa_noecho"] = cells[f"{k}_f1pa_noecho_mean"]
        new[f"{k}_F1pw_noecho"] = cells[f"{k}_f1pw_noecho_mean"]
        new[f"{k}_F1pa_std_noecho"] = f1_from_r_fpr(r_pa, fpr_ne, PI_REF)
        new[f"{k}_F1pw_std_noecho"] = f1_from_r_fpr(r_pw, fpr_ne, PI_REF)
        new[f"{k}_recall_pa"], new[f"{k}_recall_pw"], new[f"{k}_fpr"] = r_pa, r_pw, fpr
    return pd.concat([cells, pd.DataFrame(new, index=cells.index)], axis=1)


def paired_effect(arr, i0, j0, i1, j1):
    dd = arr[:, i1, j1] - arr[:, i0, j0]
    dd = dd[np.isfinite(dd)]
    if len(dd) < 2:
        return np.nan, np.nan, np.nan, len(dd)
    b = boot_means(dd[:, None, None])[:, 0, 0]
    return float(dd.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(dd)


def main():
    ch, cells = load()
    cells = add_f1_columns(cells)
    sets = channel_sets(ch)

    # ---------------- A, B: F1 conventions and F1 contours
    eff, cons = [], []
    dets = [d for d in ("lstm", "vaec", "vaee") if d in set(cells.detector)]
    conv = ["F1pa_raw", "F1pw_raw", "F1pa_std", "F1pw_std", "F1pa_noecho", "F1pw_noecho",
            "F1pa_std_noecho", "F1pw_std_noecho"]
    for det in dets:
        for inj in ("add", "blend"):
            alphas = ALPHAS_ADD if inj == "add" else ALPHAS_BLEND
            for model, s in ([(m, "HI") for m in ("step", "ramp", "spike", "noise")]
                             + [("learned", "H"), ("learned_old", "H")]):
                sub = cells[(cells.detector == det) & (cells.inj == inj) & (cells.model == model)
                            & cells.chan_id.isin(sets[s])]
                for k in ("dep", "step01"):
                    use = sub[~sub.chan_id.isin(sets["DEGEN"])] if k == "dep" else sub     # A7
                    for c in conv:
                        _, arr = surface(use, f"{k}_{c}", alphas, DURATIONS)
                        for i, a in enumerate(alphas):
                            m_, lo, hi, n = paired_effect(arr, i, 0, i, len(DURATIONS) - 1)
                            eff.append(dict(detector=det, inj=inj, model=model, set=s, thr=k,
                                            conv=c, effect="duration_256_minus_16",
                                            at=f"alpha={a}", mean=m_, lo95=lo, hi95=hi, n=n))
                        for j, d in enumerate(DURATIONS):
                            m_, lo, hi, n = paired_effect(arr, alphas.index(0.1), j,
                                                          alphas.index(1.0), j)
                            eff.append(dict(detector=det, inj=inj, model=model, set=s, thr=k,
                                            conv=c, effect="severity_1.0_minus_0.1",
                                            at=f"d={d}", mean=m_, lo95=lo, hi95=hi, n=n))
                        if c in ("F1pa_raw", "F1pa_std"):
                            boots = boot_means(arr)
                            cs = contour_summary(arr, boots, alphas, DURATIONS, 0.5)
                            for key, v in (("conv", c), ("thr", k), ("set", s), ("model", model),
                                           ("inj", inj), ("detector", det)):
                                cs.insert(0, key, v)
                            cons.append(cs)
    pd.DataFrame(eff).to_csv(OUT / "f1_effects.csv", index=False)
    pd.concat(cons).to_csv(OUT / "f1_contours.csv", index=False)

    # ---------------- C: reconciliation (learned model, LSTM)
    steps = [("R0 paper pipeline (blend, in-sample threshold, all 20 held-out, thesis generator)",
              "OLD20", "blend", "fit", "F1pa_raw", "learned_old"),
             ("R1 + eligible channels only", "H", "blend", "fit", "F1pa_raw", "learned_old"),
             ("R2 + held-out calibration threshold", "H", "blend", "dep", "F1pa_raw", "learned_old"),
             ("R3 + additive injection", "H", "add", "dep", "F1pa_raw", "learned_old"),
             ("R4 + generator retrained on eligible channels", "H", "add", "dep", "F1pa_raw", "learned")]
    rec = []
    for name, s, inj, k, c, lm in steps:
        alphas = ALPHAS_ADD if inj == "add" else ALPHAS_BLEND
        sub = cells[(cells.detector == "lstm") & (cells.inj == inj) & (cells.model == lm)
                    & cells.chan_id.isin(sets[s])]
        if k == "dep":                                     # A7: degenerate calibration block
            sub = sub[~sub.chan_id.isin(sets["DEGEN"])]
        _, arr = surface(sub, f"{k}_{c}", alphas, DURATIONS)
        boots = boot_means(arr)
        cs = contour_summary(arr, boots, alphas, DURATIONS, 0.5).set_index("d")
        _, p5 = surface(sub, f"P5_{k}", alphas, DURATIONS)
        r = dict(step=name, n_channels=sub.chan_id.nunique(), metric="PA-F1 >= 0.50",
                 **{f"contour_d{d}": cs.loc[d, "txt_mean"] for d in DURATIONS})
        for a in (0.1, 1.0):
            i = alphas.index(a)
            r[f"F1_duration_effect_a{a}"] = paired_effect(arr, i, 0, i, len(DURATIONS) - 1)[0]
            r[f"P5_duration_effect_a{a}"] = paired_effect(p5, i, 0, i, len(DURATIONS) - 1)[0]
        r["P5_severity_effect_d16"] = paired_effect(p5, alphas.index(0.1), 0, alphas.index(1.0), 0)[0]
        rec.append(r)
    for L in (5, 20):
        sub = cells[(cells.detector == "lstm") & (cells.inj == "add") & (cells.model == "learned")
                    & cells.chan_id.isin(sets["H"])]
        _, arr = surface(sub, f"P{L}_op0.05", ALPHAS_ADD, DURATIONS)
        cs = contour_summary(arr, boot_means(arr), ALPHAS_ADD, DURATIONS, 0.5).set_index("d")
        r = dict(step=f"R5 + P{L} at controlled false-call 0.05 instead of F1",
                 n_channels=sub.chan_id.nunique(), metric=f"P{L} >= 0.50",
                 **{f"contour_d{d}": cs.loc[d, "txt_mean"] for d in DURATIONS})
        for a in (0.1, 1.0):
            i = ALPHAS_ADD.index(a)
            r[f"P{L}_duration_effect_a{a}"] = paired_effect(arr, i, 0, i, len(DURATIONS) - 1)[0]
        rec.append(r)
    pd.DataFrame(rec).to_csv(OUT / "reconciliation.csv", index=False)

    # ---------------- D: deployable thresholds
    dep = []
    for det in dets:
        for r in ch.to_dict("records"):          # column names contain dots
            dep.append(dict(chan_id=r["chan_id"], detector=det, heldout=r["heldout"],
                            eligible=r["eligible"], cls=r["cls"],
                            degenerate_calibration=r["chan_id"] in sets["DEGEN"],
                            thr_fit=r[f"{det}_thr_fit"], thr_dep=r[f"{det}_thr_dep"],
                            fa_fit=r[f"{det}_fa_step_fit"], fa_dep=r[f"{det}_fa_step_dep"],
                            p0_L5_fit=r[f"{det}_p0_L5_fit"], p0_L5_dep=r[f"{det}_p0_L5_dep"],
                            p0_L20_dep=r[f"{det}_p0_L20_dep"],
                            p0_L20_op=r[f"{det}_p0_L20_op20_0.05"],
                            p0_L5_op=r[f"{det}_p0_L5_op5_0.05"]))
    pd.DataFrame(dep).to_csv(OUT / "deployable.csv", index=False)

    # ---------------- E: post-fault alarms (LSTM, deployable threshold)
    pf = cells[(cells.detector == "lstm") & cells.chan_id.isin(sets["HI"])].copy()
    pf["post_share_of_fp"] = pf.dep_fpE / pf.dep_fp.replace(0, np.nan)
    g = (pf.groupby(["inj", "model", "alpha", "d"])
         .agg(post_alarms_per_fault=("post_dep_mean", "mean"),
              post_share_of_fp=("post_share_of_fp", "mean"),
              n_channels=("chan_id", "nunique")).reset_index())
    g.to_csv(OUT / "postfault.csv", index=False)

    # ---------------- F: VAE causal vs paper score, and training diagnostics
    vd = []
    for det in ("vaec", "vaeold", "vaee", "lstm"):
        if det not in set(cells.detector):
            continue
        sub = cells[(cells.detector == det) & cells.chan_id.isin(sets["HI"])
                    & cells.model.isin(["step", "ramp", "spike", "noise"])]
        g = (sub.groupby(["inj", "d"])
             .agg(hit_dep=("hit_dep", "sum"), det5_dep=("det_L5_dep", "sum"),
                  n=("n_faults", "sum"), pre_excess=("preexcess_dep_first_mean", "mean"),
                  f1pa=("dep_F1pa_raw", "mean"), f1pw=("dep_F1pw_raw", "mean"))
             .reset_index())
        g["hit_rate"], g["P5_dep"] = g.hit_dep / g.n, g.det5_dep / g.n
        g["P5_over_hit"] = g.P5_dep / g.hit_rate
        g.insert(0, "detector", det)
        vd.append(g)
    pd.concat(vd).to_csv(OUT / "vae_diag.csv", index=False)
    dd = ch[["chan_id", "heldout", "eligible", "cls", "lstm_es_mse", "lstm_es_var",
             "lstm_es_persist", "lstm_best_epoch", "vae_es_recon", "vae_es_zero",
             "vae_es_winmean", "vae_active_dims", "vae_best_epoch"]].copy()
    dd["lstm_r2"] = 1 - dd.lstm_es_mse / dd.lstm_es_var
    dd["lstm_skill_vs_persistence"] = 1 - dd.lstm_es_mse / dd.lstm_es_persist
    dd["vae_recon_over_zero"] = dd.vae_es_recon / dd.vae_es_zero
    dd["vae_recon_over_winmean"] = dd.vae_es_recon / dd.vae_es_winmean
    if "vaee_es_recon" in ch:
        dd = dd.join(ch[["vaee_es_recon", "vaee_active_dims", "vaee_best_epoch"]])
        dd["vaee_recon_over_winmean"] = dd.vaee_es_recon / dd.vae_es_winmean
    dd.to_csv(OUT / "detector_diag.csv", index=False)
    print("wrote f1_effects, f1_contours, reconciliation, deployable, postfault, vae_diag, detector_diag")


if __name__ == "__main__":
    main()
