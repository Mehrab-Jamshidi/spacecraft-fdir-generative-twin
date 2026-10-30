"""Print the key numbers of the revised analysis, grouped as the results section is
(for writing the text and the report; every printed number traces to results/v2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import OUT

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)


def sec(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


ch = pd.read_csv(OUT / "channels.csv")
held = ch[ch.heldout]
G = {"all20": set(held.chan_id), "H": set(held[held.eligible].chan_id),
     "inel8": set(held[~held.eligible].chan_id), "I": set(ch[~ch.heldout].chan_id),
     "HI": set(ch[ch.eligible].chan_id)}
print({k: len(v) for k, v in G.items()})

# ------------------------------------------------------------------ A data / two analyses
sec("A. two analyses (held-out channels)")
dep = pd.read_csv(OUT / "deployable.csv")
for det in ("lstm", "vaec", "vaee"):
    d = dep[dep.detector == det]
    for col in ("fa_fit", "fa_dep", "p0_L20_dep"):
        print(det, col, {g: (round(d[d.chan_id.isin(s)][col].mean(), 3), round(d[d.chan_id.isin(s)][col].median(), 3))
                         for g, s in G.items() if g in ("all20", "H", "inel8", "I")})
    x = d[d.chan_id.isin(G["all20"])].sort_values("fa_fit", ascending=False)[["chan_id", "eligible", "fa_fit", "fa_dep"]]
    print(x.head(8).round(3).to_string(index=False))
cells = pd.read_csv(OUT / "cells.csv.gz")
cells["P20"] = cells["det_L20_op0.05"] / cells.n_faults
cells["P5"] = cells["det_L5_op0.05"] / cells.n_faults
for a in (0.1, 1.0):
    s = cells[(cells.detector == "lstm") & (cells.inj == "add") & (cells.model == "step") & np.isclose(cells.alpha, a) & (cells.d == 64)]
    print("P20 step a=", a, {g: round(s[s.chan_id.isin(v)].P20.mean(), 3) for g, v in G.items()})
rec = pd.read_csv(OUT / "reconciliation.csv")
print(rec.drop(columns=[c for c in rec.columns if c.startswith("P20_") or c.startswith("P5_")], errors="ignore").to_string())

# ------------------------------------------------------------------ B envelope / contours
sec("B. contours (P_L >= preq, op0.05, additive)")
con = pd.read_csv(OUT / "contours_PL.csv")
con["L"] = con.L.astype(str)
for preq in (0.5, 0.9):
    for L in ("5", "20", "full"):
        s = con[(con.inj == "add") & (con.thr == "op0.05") & (con.preq == preq) & (con.L == L)
                & (((con.set == "HI") & con.model.isin(["step", "ramp", "spike", "noise"]))
                   | ((con.set == "H") & con.model.isin(["learned", "learned_old"])))]
        t = s.pivot_table(index=["detector", "model"], columns="d", values="txt_mean", aggfunc="first")
        u = s.pivot_table(index=["detector", "model"], columns="d", values="txt_lcb95", aggfunc="first")
        print(f"\n-- preq {preq}, L {L}: mean")
        print(t.to_string())
        print(f"-- preq {preq}, L {L}: lcb95")
        print(u.to_string())
env = pd.read_csv(OUT / "envelope_PL.csv")
env["L"] = env.L.astype(str)
x = env[(env.inj == "add") & (env.thr == "op0.05") & (env.L == "20") & (env.d == 64) & np.isclose(env.alpha, 1.0)
        & (((env.set == "HI") & env.model.isin(["step", "ramp", "spike", "noise"]))
           | ((env.set == "H") & env.model.isin(["learned", "learned_old"])))]
print("\nP20 at alpha=1, d=64:")
print(x[["detector", "model", "set", "mean", "lo95", "hi95", "n"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ C duration
sec("C. duration effects (d256 - d16, alpha = 1)")
ae = pd.read_csv(OUT / "axis_effects_PL.csv")
ae["L"] = ae.L.astype(str)
s = ae[(ae.inj == "add") & (ae.effect == "duration_256_minus_16") & (ae["at"] == "alpha=1.0")
       & (((ae.set == "HI") & ae.model.isin(["step", "ramp", "spike", "noise"])) | ((ae.set == "H") & ae.model.isin(["learned"])))]
print(s.pivot_table(index=["detector", "model"], columns="L", values="mean").round(3))
f1e = pd.read_csv(OUT / "f1_effects.csv")
s = f1e[(f1e.inj == "add") & (f1e.effect == "duration_256_minus_16") & (f1e["at"] == "alpha=1.0") & (f1e.detector == "lstm")
        & (((f1e.set == "HI") & f1e.model.isin(["step", "noise"])) | ((f1e.set == "H") & (f1e.model == "learned")))]
print(s.pivot_table(index=["model", "thr"], columns="conv", values="mean").round(3).to_string())
print(s[s.thr == "step01"][["model", "conv", "mean", "lo95", "hi95", "n"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ D injection
sec("D. injection: step into the fault at alpha = 1, and detection against realised amplitude")
c1 = cells[(cells.detector == "lstm") & np.isclose(cells.alpha, 1.0) & cells.chan_id.isin(G["HI"])]
print(c1.groupby(["inj", "model"]).amp_step_into_fault_mean.median().unstack(0).round(3))
amp = pd.read_csv(OUT / "amp_detection.csv.gz")
a = amp[(amp.detector == "lstm") & amp.chan_id.isin(G["HI"]) & amp.model.isin(["step", "ramp", "spike", "noise"])]
g = a.groupby(["inj", "amp_lo"]).agg(n=("n", "sum"), det=("det20", "sum")).reset_index()
g["p"] = g.det / g.n
print(g.pivot_table(index="amp_lo", columns="inj", values="p").round(3))
print(g.pivot_table(index="amp_lo", columns="inj", values="n"))

# ------------------------------------------------------------------ E VAE
sec("E. VAE: future data, collapse, detection")
vd = pd.read_csv(OUT / "vae_diag.csv")
print(vd[vd.inj == "add"].round(3).to_string(index=False))
dd = pd.read_csv(OUT / "detector_diag.csv")
e = dd[dd.eligible & (dd.vae_es_winmean > 1e-2)]
print("eligible channels with non-degenerate ES block:", len(e))
print("thesis loss: recon >= winmean:", int((e.vae_recon_over_winmean >= 1).sum()), " active dims 0:", int((e.vae_active_dims == 0).sum()))
print("ELBO:        recon >= winmean:", int((e.vaee_recon_over_winmean >= 1).sum()), " active dims 0:", int((e.vaee_active_dims == 0).sum()))
print("medians recon/winmean thesis, ELBO:", round(e.vae_recon_over_winmean.median(), 3), round(e.vaee_recon_over_winmean.median(), 3))
print("LSTM skill vs persistence (median, eligible, non-degenerate):", round(e.lstm_skill_vs_persistence.median(), 3))

# ------------------------------------------------------------------ F echo
sec("F. post-fault alarms (T-step 0.01)")
es = pd.read_csv(OUT / "echo_summary.csv")
s = es[(es.thr == "step01") & (es.inj == "add") & np.isclose(es.alpha, 1.0) & (es.d == 64)
       & es.quantity.isin(["pooled_echo_length", "pooled_excess_alarms_per_fault"])]
print(s.pivot_table(index=["group", "detector", "model"], columns="quantity", values="mean").round(2).to_string())
s = es[(es.thr == "step01") & (es.inj == "add") & (es.model == "step") & (es.group == "eligible")
       & (es.quantity == "pooled_echo_length") & (es.detector == "lstm")]
print(s.pivot_table(index="alpha", columns="d", values="mean"))
f = OUT / "echo_lookback_summary.csv"
if f.exists():
    lb = pd.read_csv(f)
    print(lb[np.isclose(lb.alpha, 1.0) & (lb.d == 64)][["detector", "model", "echo_length", "excess_alarms", "in_fault_rate", "n_channels"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ G validation
sec("G. validation")
for fn in ("validation_confirmatory.csv", "validation_exploratory.csv"):
    p = OUT / fn
    if p.exists():
        v = pd.read_csv(p)
        cols = [c for c in ("scope", "family", "inj", "model", "subset", "n_anomalies", "n_channels", "n_detected", "auc_pred",
                            "auc_pred_lo95", "auc_pred_hi95", "auc_dist", "brier_pred", "brier_dist", "brier_gain",
                            "brier_gain_lo95", "brier_gain_hi95", "p_H1", "p_H2", "p_H1_holm", "p_H2_holm",
                            "rho_channel_pred", "rho_channel_dist", "note") if c in v.columns]
        print(fn)
        print(v[cols].round(3).to_string(index=False))
p = OUT / "validation_anomalies.csv"
if p.exists():
    va = pd.read_csv(p)
    for sset in ("H", "I"):
        x = va[(va.set == sset) & (va.inj == "add") & (va.model == "spike")]
        print(sset, "spike add: grades pred", x.grade_pred.value_counts().to_dict(), " dist", x.grade_dist.value_counts().to_dict(),
              " both A:", int(((x.grade_pred == "A") & (x.grade_dist == "A")).sum()), " d>256:", int((x.d > 256).sum()),
              " status_pred", x.status_pred.value_counts().to_dict(), " detected", int(x.y.sum()), "/", len(x))
p = OUT / "validation_model_comparison.csv"
if p.exists():
    print(pd.read_csv(p).round(3).to_string(index=False))

# ------------------------------------------------------------------ H motivation
sec("H. real anomalies detected within 20 steps")
p = OUT / "motivation_summary.csv"
if p.exists():
    print(pd.read_csv(p).round(3).to_string(index=False))
