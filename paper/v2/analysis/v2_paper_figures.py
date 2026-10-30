"""
Figures of the revised paper, drawn at their printed width (6.5 in, the text width
of the manuscript) so that every font is legible in print. Data: results/v2.

  fig_v2_envelope    P_20 against severity at d = 64, LSTM and VAE (ELBO), per fault model
  fig_v2_contours    minimum detectable severity for P >= 0.9: within 20 steps and before
                     the fault ends (LSTM), channel mean and one-sided 95 % lower bound
  fig_v2_duration    effect of duration (d = 256 minus d = 16, alpha = 1) under each metric
  fig_v2_injection   onset discontinuity of the two injections; detection vs realised amplitude
  fig_v2_echo        post-fault alarm profiles; look-back experiment
  fig_v2_validation  confirmatory validation on set I: ROC and calibration
Output manuscript/figures/<name>.pdf (+ .png for checking)
"""
from __future__ import annotations

import json
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import v2_figures as F                       # palette and rcParams
from v2_common import ALPHAS_ADD, DURATIONS, OUT, RAW, load_channel
from fig_qa import check as _layout_check

FIGDIR = OUT.parents[1] / "figures"
W = 6.5
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
MODELS = ("step", "ramp", "spike", "noise", "learned")
PROBLEMS = {}


def save(fig, name):
    p = _layout_check(fig, name)
    if p:
        PROBLEMS[name] = p
    fig.savefig(FIGDIR / f"{name}.pdf")
    fig.savefig(FIGDIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print("  wrote", name)


def model_set(m):
    return "H" if m.startswith("learned") else "HI"


def fig_envelope():
    env = pd.read_csv(OUT / "envelope_PL.csv")
    env["L"] = env.L.astype(str)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    for ax, det in zip(axs, ("lstm", "vaee")):
        for m in MODELS:
            s = env[(env.detector == det) & (env.inj == "add") & (env.model == m) & (env.set == model_set(m))
                    & (env.L == "20") & (env.thr == "op0.05") & (env.d == 64)].sort_values("alpha")
            if s.empty:
                continue
            ax.fill_between(s.alpha, s.lo95, s.hi95, color=F.MODEL_COL[m], alpha=0.12, lw=0)
            ax.plot(s.alpha, s["mean"], "-o", color=F.MODEL_COL[m], ms=2.5, lw=1.2,
                    label=f"{m} ({int(s.n.max())})")
        ax.axhline(0.9, color=F.GREY, lw=0.7, ls="--")
        ax.axhline(0.05, color=F.GREY, lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(ALPHAS_ADD, [f"{a:g}" for a in ALPHAS_ADD])
        ax.minorticks_off()
        ax.set_xlabel(r"severity $\alpha$ (additive)")
        ax.set_title({"lstm": "LSTM (prediction error)", "vaee": "VAE (standard ELBO)"}[det])
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel(r"$\mathcal{P}_{20}$, fault of 64 steps")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03),
               title="fault model (number of channels)", title_fontsize=7, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_v2_envelope")


def fig_contours():
    c = pd.read_csv(OUT / "contours_PL.csv")
    c["L"] = c.L.astype(str)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, L, title in ((axs[0], "20", "within 20 steps"), (axs[1], "full", "before the fault ends")):
        for m in MODELS:
            sub = c[(c.detector == "lstm") & (c.inj == "add") & (c.model == m) & (c.set == model_set(m))
                    & (c.L == L) & (c.thr == "op0.05") & (c.preq == 0.9)].sort_values("d")
            if sub.empty:
                continue
            for col, ls in (("mean", "-"), ("lcb95", "--")):
                a = sub[f"alpha_{col}"].to_numpy(float)
                st = sub[f"status_{col}"].to_numpy(str)
                y = np.where(st == "right", np.nan, np.where(st == "left", 0.1, a))
                ax.plot(sub.d, y, ls, color=F.MODEL_COL[m], lw=1.1, marker="o", ms=2.5)
                cens = st == "right"
                if cens.any():                         # offset per model so markers do not overlap
                    xo = sub.d[cens].to_numpy() * 2 ** (0.09 * (MODELS.index(m) - 2))
                    ax.plot(xo, np.full(cens.sum(), 3.3 if col == "mean" else 3.45), "^",
                            color=F.MODEL_COL[m], ms=3.5, alpha=1.0 if col == "mean" else 0.45)
        ax.set_xscale("log", base=2)
        ax.set_xlim(13, 310)
        ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
        ax.minorticks_off()
        ax.set_ylim(0, 3.6)
        ax.axhline(3.0, color=F.GREY, lw=0.5, ls=":")
        ax.set_title(rf"$\mathcal{{P}} \geq 0.9$ {title}")
        ax.set_xlabel(r"fault duration $d$ (steps)")
    axs[0].set_ylabel(r"minimum detectable severity $\alpha^\star$")
    h = [Line2D([], [], color=F.MODEL_COL[m], marker="o", ms=2.5, lw=1.1, label=m) for m in MODELS]
    h += [Line2D([], [], color=F.GREY, lw=1.1, ls="-", label="channel mean"),
          Line2D([], [], color=F.GREY, lw=1.1, ls="--", label="lower 95% bound"),
          Line2D([], [], color=F.GREY, lw=0, marker="^", ms=3.5, label=r"not reached by $\alpha=3$")]
    fig.legend(handles=h, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.04), fontsize=6.5,
               handlelength=1.6, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_v2_contours")


def fig_duration():
    f1 = pd.read_csv(OUT / "f1_effects.csv")
    ax_ = pd.read_csv(OUT / "axis_effects_PL.csv")
    ax_["L"] = ax_.L.astype(str)
    metrics = [("F1pa_raw", "point-adjust $F_1$, as designed"), ("F1pa_std", "point-adjust $F_1$, fixed prevalence"),
               ("F1pw_raw", "point-wise $F_1$, as designed"), ("F1pw_std", "point-wise $F_1$, fixed prevalence"),
               ("5", r"$\mathcal{P}_{5}$"), ("20", r"$\mathcal{P}_{20}$"),
               ("full", r"$\mathcal{P}$ before the fault ends")]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    for k, (model, s, col) in enumerate((("step", "HI", F.BLUE), ("learned", "H", F.INK))):
        for i, (key, lab) in enumerate(metrics):
            if key.startswith("F1"):
                r = f1[(f1.detector == "lstm") & (f1.inj == "add") & (f1.model == model) & (f1.set == s)
                       & (f1.thr == "step01") & (f1.conv == key) & (f1.effect == "duration_256_minus_16")
                       & (f1["at"] == "alpha=1.0")]
            else:
                r = ax_[(ax_.detector == "lstm") & (ax_.inj == "add") & (ax_.model == model) & (ax_.set == s)
                        & (ax_.L == key) & (ax_.effect == "duration_256_minus_16") & (ax_["at"] == "alpha=1.0")]
            if r.empty:
                continue
            m, lo, hi = r[["mean", "lo95", "hi95"]].iloc[0]
            y = len(metrics) - 1 - i + (0.15 if k == 0 else -0.15)
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3, capsize=2, lw=1,
                        label=(f"{model}" if i == 0 else None))
    ax.set_yticks(range(len(metrics))[::-1], [lab for _, lab in metrics])
    ax.axvline(0, color=F.GREY, lw=0.8)
    ax.set_xlabel(r"value at $d = 256$ minus value at $d = 16$ ($\alpha = 1$, LSTM, additive)")
    ax.legend(loc="lower right", title="fault model", title_fontsize=7)
    fig.tight_layout()
    save(fig, "fig_v2_duration")


def fig_injection():
    cells = pd.read_csv(OUT / "cells.csv.gz", usecols=["chan_id", "detector", "inj", "model", "alpha", "d",
                                                        "amp_step_into_fault_mean"])
    amp = pd.read_csv(OUT / "amp_detection.csv.gz")
    ch = pd.read_csv(OUT / "channels.csv")
    elig = set(ch[ch.eligible].chan_id)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5))
    ax = axs[0]
    c = cells[(cells.detector == "lstm") & np.isclose(cells.alpha, 1.0) & cells.chan_id.isin(elig)]
    for j, inj in enumerate(("add", "blend")):
        vals = [c[(c.inj == inj) & (c.model == m)].groupby("chan_id").amp_step_into_fault_mean.mean().to_numpy()
                for m in MODELS]
        pos = np.arange(len(MODELS)) + (j - 0.5) * 0.36
        bp = ax.boxplot([v if len(v) else [np.nan] for v in vals], positions=pos, widths=0.3,
                        patch_artist=True, showfliers=False, medianprops=dict(color=F.INK, lw=1))
        for b in bp["boxes"]:
            b.set_facecolor(F.BLUE if inj == "add" else F.ORANGE)
            b.set_alpha(0.75)
        ax.plot([], [], "s", color=F.BLUE if inj == "add" else F.ORANGE,
                label="additive" if inj == "add" else "blend")
    q99 = []
    for chan in sorted(elig):
        _, test = load_channel(chan)
        a0, b0 = (int(v) for v in np.load(RAW / f"{chan}.npz")["clean_bounds"])
        q99.append(np.percentile(np.abs(np.diff(test[a0:b0].astype(np.float64))), 99))
    ax.axhline(np.median(q99), color=F.INK, lw=0.7, ls="--")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylabel("step into the fault (nominal s.d.)")
    ax.set_title(r"(a) onset discontinuity, $\alpha = 1$")
    ax.legend(loc="upper right")
    ax = axs[1]
    a = amp[(amp.detector == "lstm") & amp.chan_id.isin(elig) & amp.model.isin(["step", "ramp", "spike", "noise"])]
    for inj, col in (("add", F.BLUE), ("blend", F.ORANGE)):
        g = a[a.inj == inj].groupby("amp_lo").agg(n=("n", "sum"), det=("det20", "sum"),
                                                    amp=("amp_mean", "mean")).reset_index()
        g = g[g.n >= 200]
        ax.plot(g.amp, g.det / g.n, "-o", color=col, ms=2.5, lw=1.1,
                label="additive" if inj == "add" else "blend")
    ax.set_xscale("log")
    ax.set_xlabel("realised fault amplitude, first 21 steps (nominal s.d.)")
    ax.set_ylabel(r"fraction detected within 20 steps")
    ax.set_title("(b) LSTM, parametric fault models pooled")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_v2_injection")


def fig_echo():
    P = np.load(OUT / "echo_profiles.npz")
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    ax = axs[0]
    for det, col, lab in (("lstm", F.BLUE, "LSTM"), ("vaec", F.ORANGE, "VAE, thesis loss"),
                          ("vaee", F.AQUA, "VAE, ELBO")):
        k = f"{det}|step01|add|step|1.0|64"
        if k in P.files:
            ax.plot(np.nanmean(P[k], axis=0), color=col, lw=1.2, label=lab)
    ax.axhline(0.01, color=F.INK, lw=0.6, ls="--")
    ax.set_xlabel("steps after the fault has ended")
    ax.set_ylabel("alarm probability")
    ax.set_title(r"(a) step, $\alpha = 1$, $d = 64$, per-step threshold")
    ax.legend(loc="upper right")
    ax = axs[1]
    f = OUT / "echo_lookback_profiles.csv"
    if f.exists():
        df = pd.read_csv(f)
        lag = [c for c in df.columns if c.startswith("l") and c[1:].isdigit()]
        sub = df[(df.model == "step") & np.isclose(df.alpha, 1.0) & (df.d == 64)]
        for det, col, lab in (("limit", F.INK, "limit check (no memory)"), ("ar8", F.GREY, "AR(8) residual"),
                              ("lstm16", F.AQUA, "LSTM, look-back 16"), ("lstm32", F.PURPLE, "LSTM, 32"),
                              ("lstm64", F.BLUE, "LSTM, 64"), ("lstm128", F.ORANGE, "LSTM, 128")):
            g = sub[sub.detector == det]
            if not g.empty:
                ax.plot(g.groupby("chan_id")[lag].mean().mean(0).to_numpy(), color=col, lw=1.1, label=lab)
        ax.axhline(0.01, color=F.INK, lw=0.6, ls="--")
        ax.set_title("(b) same faults, detectors with different memory")
        ax.set_xlabel("steps after the fault has ended")
        ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_v2_echo")


def fig_validation():
    a = pd.read_csv(OUT / "validation_anomalies.csv")
    I = a[(a.set == "I") & (a.inj == "add") & (a.model == "spike")]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
    ax = axs[0]
    for stat, col, lab in (("pred", F.BLUE, "predictive placement"), ("dist", F.ORANGE, "distributional placement")):
        p, y = I[f"p_{stat}"].to_numpy(float), I.y.to_numpy(int)
        o = np.argsort(-p, kind="stable")
        tpr = np.concatenate([[0], np.cumsum(y[o]) / max(y.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(1 - y[o]) / max((1 - y).sum(), 1)])
        ax.plot(fpr, tpr, color=col, lw=1.2, label=lab)
    ax.plot([0, 1], [0, 1], ":", color=F.GREY)
    ax.set_xlabel("missed anomalies predicted as detected (fraction)")
    ax.set_ylabel("detected anomalies predicted\nas detected (fraction)")
    ax.set_title(f"(a) set I, {len(I)} anomalies, {I.chan_id.nunique()} channels")
    ax.legend(loc="lower right")
    ax = axs[1]
    bins = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001])
    for stat, col in (("pred", F.BLUE), ("dist", F.ORANGE)):
        p, y = I[f"p_{stat}"].to_numpy(float), I.y.to_numpy(int)
        k = np.digitize(p, bins) - 1
        xs, ys, ns = [], [], []
        for b in range(len(bins) - 1):
            sel = k == b
            if sel.sum():
                xs.append(p[sel].mean())
                ys.append(y[sel].mean())
                ns.append(sel.sum())
        ax.scatter(xs, ys, s=[8 + 4 * n for n in ns], color=col, alpha=0.7, zorder=3)
        ax.plot(xs, ys, color=col, lw=0.8)
    ax.plot([0, 1], [0, 1], ":", color=F.GREY)
    ax.set_xlabel(r"predicted $\mathcal{P}_{20}$")
    ax.set_ylabel("observed fraction detected")
    ax.set_title("(b) calibration (marker area: anomalies)")
    fig.tight_layout()
    save(fig, "fig_v2_validation")


def main():
    for fn in (fig_envelope, fig_contours, fig_duration, fig_injection, fig_echo, fig_validation):
        try:
            fn()
        except Exception:
            print("  FAILED", fn.__name__)
            traceback.print_exc()
    print("layout problems:", json.dumps(PROBLEMS, indent=1) if PROBLEMS else "none")


if __name__ == "__main__":
    main()
