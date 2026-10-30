"""
Figures of the v2 analysis (for the revision report; not yet paper figures).

  v2_envelope_P20       channel-mean P_20 at T-op(20, 0.05), additive injection,
                        detector x fault model
  v2_mdf_contours       minimum detectable severity alpha*(d) for P_20 >= 0.5 / 0.9,
                        channel mean and one-sided 95 % lower bound (LSTM)
  v2_duration_effects   duration effect (d = 256 minus d = 16, alpha = 1) under each
                        metric, learned model, LSTM, set H
  v2_reconciliation     R0-R4: from the paper's pipeline to the v2 primary metric
  v2_vae                VAE diagnostics: collapse under the thesis loss; future
                        information in the paper's score
  v2_validation         confirmatory analysis on set I (if available)
  v2_motivation         real anomalies detected within 20 steps, by class
Output results/v2/figures/<name>.pdf / .png
"""
from __future__ import annotations

import json
import traceback

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")

from v2_common import ALPHAS_ADD, DURATIONS, OUT  # noqa: E402
from fig_qa import check as _layout_check  # noqa: E402

FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, PURPLE, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2", "#8c8c86"
INK, MUTED, GRID = "#1a1a19", "#5c5c58", "#d8d8d4"
MODEL_COL = {"step": BLUE, "ramp": ORANGE, "spike": AQUA, "noise": PURPLE, "learned": INK}
DET_NAME = {"lstm": "LSTM", "vaec": "VAE (thesis loss)", "vaee": "VAE (standard ELBO)"}
mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "mathtext.fontset": "dejavuserif",
})
PROBLEMS: dict[str, list[str]] = {}


def save(fig, name):
    p = _layout_check(fig, name)
    if p:
        PROBLEMS[name] = p
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  wrote {name}")


def envelope_heatmaps(dets=("lstm", "vaec", "vaee"), name="v2_envelope_P20"):
    env = pd.read_csv(OUT / "envelope_PL.csv")
    env["L"] = env.L.astype(str)
    dets = [d for d in dets if d in set(env.detector)]
    models = ["step", "ramp", "spike", "noise", "learned"]
    fig, axs = plt.subplots(len(dets), len(models), figsize=(12, 2.6 * len(dets)), squeeze=False)
    for i, det in enumerate(dets):
        for j, m in enumerate(models):
            ax = axs[i, j]
            s = "H" if m == "learned" else "HI"
            sub = env[(env.detector == det) & (env.inj == "add") & (env.model == m) & (env.set == s)
                      & (env.L == "20") & (env.thr == "op0.05")]
            M = sub.pivot_table(index="alpha", columns="d", values="mean").reindex(ALPHAS_ADD)
            ax.imshow(M.to_numpy(), origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    v = M.to_numpy()[a, b]
                    if np.isfinite(v):
                        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if v > 0.6 else INK)
            ax.set_xticks(range(len(DURATIONS)), [str(d) for d in DURATIONS])
            ax.set_yticks(range(len(ALPHAS_ADD)), [f"{a:g}" for a in ALPHAS_ADD])
            ax.grid(False)
            n = int(sub.n.max()) if len(sub) else 0
            ax.set_title(f"{DET_NAME[det]}: {m} ({s}, n={n})", fontsize=7.5)
            if j == 0:
                ax.set_ylabel("severity α (additive)")
            if i == len(dets) - 1:
                ax.set_xlabel("fault duration d (steps)")
    fig.suptitle("Probability of detection within 20 steps, at false-call probability 0.05 "
                 "per nominal 21-step window (channel mean)", fontsize=9)
    fig.tight_layout()
    save(fig, name)


def envelope_paper():
    envelope_heatmaps(("lstm", "vaee"), "v2_envelope_P20_paper")


def mdf_contours():
    from matplotlib.lines import Line2D
    c = pd.read_csv(OUT / "contours_PL.csv")
    c["L"] = c.L.astype(str)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, (L, preq) in zip(axs, (("20", 0.5), ("20", 0.9), ("full", 0.9))):
        drawn = False
        for m in ("step", "ramp", "spike", "noise", "learned"):
            s = "H" if m == "learned" else "HI"
            sub = c[(c.detector == "lstm") & (c.inj == "add") & (c.model == m) & (c.set == s)
                    & (c.L == L) & (c.thr == "op0.05") & (c.preq == preq)].sort_values("d")
            if sub.empty:
                continue
            drawn = True
            for col, ls in (("mean", "-"), ("lcb95", "--")):
                a = sub[f"alpha_{col}"].to_numpy(float)
                st = sub[f"status_{col}"].to_numpy(str)
                y = np.where(st == "right", np.nan, np.where(st == "left", 0.1, a))
                ax.plot(sub.d, y, ls, color=MODEL_COL[m], lw=1.3, marker="o", ms=3)
                cens = st == "right"
                ax.plot(sub.d[cens], np.full(cens.sum(), 3.25), "^", color=MODEL_COL[m], ms=4,
                        alpha=0.8 if col == "mean" else 0.4)
        ax.set_xscale("log", base=2)
        ax.set_xlim(13, 310)
        ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
        ax.minorticks_off()
        ax.set_ylim(0, 3.4)
        ax.axhline(3.0, color=GREY, lw=0.6, ls=":")
        what = "within 20 steps" if L == "20" else "before the fault ends"
        ax.set_title(f"P(detect {what}) ≥ {preq}", fontsize=8.5)
        ax.set_xlabel("fault duration d (steps)")
        if not drawn:
            ax.text(0.5, 0.5, "not available", ha="center", transform=ax.transAxes, color=MUTED)
    axs[0].set_ylabel("minimum detectable severity α*")
    handles = [Line2D([], [], color=MODEL_COL[m], marker="o", ms=3, lw=1.3, label=m)
               for m in ("step", "ramp", "spike", "noise", "learned")]
    handles += [Line2D([], [], color=GREY, lw=1.3, ls="-", label="channel mean"),
                Line2D([], [], color=GREY, lw=1.3, ls="--", label="95 % lower bound")]
    axs[0].legend(handles=handles, loc="upper left", fontsize=6.5, ncol=2)
    fig.suptitle("LSTM, additive injection, T-op at P0 = 0.05. Solid: channel mean; dashed: "
                 "one-sided 95 % lower bound (α90/95 analogue at 0.9); ▲ not reached by α = 3",
                 fontsize=8)
    fig.tight_layout()
    save(fig, "v2_mdf_contours")


def duration_effects():
    f1 = pd.read_csv(OUT / "f1_effects.csv")
    ax_ = pd.read_csv(OUT / "axis_effects_PL.csv")
    ax_["L"] = ax_.L.astype(str)
    rows = []
    base = dict(detector="lstm", inj="add", model="learned", set="H")
    for conv, lab in (("F1pa_raw", "PA-F1, as designed"), ("F1pa_std", "PA-F1, prevalence-std."),
                      ("F1pw_raw", "PW-F1, as designed"), ("F1pw_std", "PW-F1, prevalence-std.")):
        r = f1[(f1.detector == "lstm") & (f1.inj == "add") & (f1.model == "learned") & (f1.set == "H")
               & (f1.thr == "dep") & (f1.conv == conv) & (f1.effect == "duration_256_minus_16")
               & (f1["at"] == "alpha=1.0")]
        if len(r):
            rows.append((lab, *r[["mean", "lo95", "hi95"]].iloc[0]))
    for L, lab in (("5", "P5 at T-op"), ("20", "P20 at T-op"), ("full", "P(before end) at T-op(d-1)")):
        r = ax_[(ax_.detector == base["detector"]) & (ax_.inj == "add") & (ax_.model == "learned")
                & (ax_.set == "H") & (ax_.L == L) & (ax_.effect == "duration_256_minus_16")
                & (ax_["at"] == "alpha=1.0")]
        if len(r):
            rows.append((lab, *r[["mean", "lo95", "hi95"]].iloc[0]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m, lo, hi) in zip(y, rows):
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=BLUE if "F1" in lab else ORANGE,
                    capsize=3, ms=4)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("effect of duration: value at d = 256 minus value at d = 16 (α = 1)")
    ax.set_title("Learned fault model, LSTM, additive, set H; 95 % channel-bootstrap intervals",
                 fontsize=8.5)
    fig.tight_layout()
    save(fig, "v2_duration_effects")


def reconciliation():
    r = pd.read_csv(OUT / "reconciliation.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    cols = [BLUE, AQUA, PURPLE, ORANGE, INK, GREY]
    for k, row in enumerate(r.itertuples()):
        ys, cens = [], []
        for d in DURATIONS:
            t = str(getattr(row, f"contour_d{d}"))
            ys.append(0.1 if t.startswith("<=") else (np.nan if t.startswith(">") else float(t)))
            if t.startswith(">"):
                cens.append(d)
        col = cols[k % len(cols)]
        ax.plot(DURATIONS, ys, "-o", color=col, ms=3, lw=1.2,
                label=f"{row.step} [{row.metric}, n={row.n_channels}]")
        ax.plot(cens, [3.15 + 0.07 * k] * len(cens), "^", color=col, ms=4)
    ax.set_xscale("log", base=2)
    ax.set_xlim(13, 310)
    ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
    ax.minorticks_off()
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("fault duration d (steps)")
    ax.set_ylabel("severity α at which the metric reaches 0.5")
    ax.set_title("Learned fault model, LSTM. ▲: not reached on the grid. R0-R2 use the blend\n"
                 "severity scale (α ≤ 1.5), R3-R5 the additive one (α ≤ 3): compare shapes, not levels",
                 fontsize=8)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    save(fig, "v2_reconciliation")


def vae_figure():
    dd = pd.read_csv(OUT / "detector_diag.csv")
    vd = pd.read_csv(OUT / "vae_diag.csv")
    dd = dd[dd.eligible]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axs[0]
    ok = dd.vae_es_winmean > 1e-6                     # a constant block has no window-mean baseline
    th = dd.vae_recon_over_winmean[ok].clip(0.01, 10)
    if "vaee_recon_over_winmean" in dd:
        el = dd.vaee_recon_over_winmean[ok].clip(0.01, 10)
        ax.scatter(th, el, s=14, color=BLUE, alpha=0.8)
        ax.plot([0.01, 10], [0.01, 10], ":", color=GREY, lw=0.8)
        ax.axhline(1, color=INK, lw=0.7, ls="--")
        ax.axvline(1, color=INK, lw=0.7, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("thesis loss")
        ax.set_ylabel("standard ELBO")
        ax.text(0.02, 0.97, f"ratio ≥ 1: thesis {int((th >= 1).sum())}/{len(th)}, "
                f"ELBO {int((el >= 1).sum())}/{len(el)} channels",
                transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.hist(th, bins=20, color=ORANGE)
        ax.axvline(1, color=INK, lw=0.7, ls="--")
        ax.set_xlabel("thesis loss")
    ax.set_title("Reconstruction MSE / MSE of outputting each window's mean\n"
                 "(early-stopping block; ≥ 1 means no better than a constant)", fontsize=8)
    ax = axs[1]
    for det, col, lab in (("vaeold", ORANGE, "paper's score (non-causal)"),
                          ("vaec", BLUE, "causal score, thesis loss"),
                          ("vaee", AQUA, "causal score, ELBO")):
        s = vd[(vd.detector == det) & (vd.inj == "add")].sort_values("d")
        if len(s):
            ax.plot(s.d, s.pre_excess, "-o", color=col, ms=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
    ax.set_xlabel("fault duration d (steps)")
    ax.set_ylabel("extra alarms in the 48 steps\nBEFORE fault onset (per fault)")
    ax.set_title("Alarms raised before the fault exists = use of future data", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "v2_vae")


def validation_figure():
    f = OUT / "validation_anomalies.csv"
    if not f.exists():
        return
    a = pd.read_csv(f)
    I = a[(a.set == "I") & (a.inj == "add") & (a.model == "spike")]
    if I.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axs[0]
    for stat, col, lab in (("pred", BLUE, "predictive placement"), ("dist", ORANGE, "distributional")):
        p, y = I[f"p_{stat}"].to_numpy(float), I.y.to_numpy(int)
        o = np.argsort(-p, kind="stable")
        tpr = np.concatenate([[0], np.cumsum(y[o]) / max(y.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(1 - y[o]) / max((1 - y).sum(), 1)])
        ax.plot(fpr, tpr, color=col, lw=1.3, label=lab)
    ax.plot([0, 1], [0, 1], ":", color=GREY)
    ax.set_xlabel("false-positive fraction")
    ax.set_ylabel("true-positive fraction")
    ax.set_title(f"ROC of the predictions (set I, spike envelope, {len(I)} anomalies)", fontsize=8)
    ax.legend(fontsize=7)
    ax = axs[1]
    bins = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001])
    for stat, col in (("pred", BLUE), ("dist", ORANGE)):
        p, y = I[f"p_{stat}"].to_numpy(float), I.y.to_numpy(int)
        k = np.digitize(p, bins) - 1
        xs, ys, ns = [], [], []
        for b in range(len(bins) - 1):
            sel = k == b
            if sel.sum():
                xs.append(p[sel].mean()); ys.append(y[sel].mean()); ns.append(sel.sum())
        ax.scatter(xs, ys, s=[10 + 3 * n for n in ns], color=col, alpha=0.7)
        ax.plot(xs, ys, color=col, lw=0.8)
    ax.plot([0, 1], [0, 1], ":", color=GREY)
    ax.set_xlabel("predicted probability of detection within 20 steps")
    ax.set_ylabel("observed fraction detected")
    ax.set_title("Calibration (marker area ~ number of anomalies)", fontsize=8)
    fig.tight_layout()
    save(fig, "v2_validation")


def motivation_figure():
    f = OUT / "motivation_summary.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    s = s[s.subset == "all anomalies"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    dets = (("det_lstm", "LSTM", BLUE), ("det_vaec", "VAE (thesis loss)", ORANGE),
            ("det_vaee", "VAE (ELBO)", AQUA), ("det_limit", "limit check |z|", INK))
    for i, cls in enumerate(("point", "contextual")):
        r = s[s.cls_anomaly == cls]
        if r.empty:
            continue
        r = r.iloc[0]
        for j, (c, lab, col) in enumerate(dets):
            x = i + (j - 1.5) * 0.2
            ax.bar(x, r[c], 0.18, color=col, label=lab if i == 0 else None)
            ax.errorbar(x, r[c], yerr=[[r[c] - r[c + "_lo95"]], [r[c + "_hi95"] - r[c]]],
                        color=GREY, capsize=2, lw=0.8)
        ax.text(i, -0.16, f"{cls} (n={int(r.n_anomalies)} anomalies, {int(r.n_channels)} channels)",
                ha="center", fontsize=7.5, transform=ax.get_xaxis_transform())
    ax.set_xticks([])
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction detected within 20 steps")
    ax.set_title("Real anomalies, all eligible channels, each score at T-op(20, 0.05)", fontsize=8.5)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "v2_motivation")


def injection_figure():
    """Blend against additive injection: (a) the step into the fault, relative to the
    channel's nominal step-to-step changes, for each fault model at alpha = 1;
    (b) LSTM detection within 20 steps against the realised fault amplitude."""
    cells = pd.read_csv(OUT / "cells.csv.gz", usecols=["chan_id", "detector", "inj", "model", "alpha",
                                                        "d", "amp_step_into_fault_mean"])
    amp = pd.read_csv(OUT / "amp_detection.csv.gz")
    ch = pd.read_csv(OUT / "channels.csv")
    elig = set(ch[ch.eligible].chan_id)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axs[0]
    c = cells[(cells.detector == "lstm") & (cells.alpha == 1.0) & cells.chan_id.isin(elig)]
    models = ["step", "ramp", "spike", "noise", "learned"]
    for j, inj in enumerate(("add", "blend")):
        vals = [c[(c.inj == inj) & (c.model == m)].groupby("chan_id").amp_step_into_fault_mean.mean().to_numpy()
                for m in models]
        pos = np.arange(len(models)) + (j - 0.5) * 0.36
        bp = ax.boxplot(vals, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2))
        for b in bp["boxes"]:
            b.set_facecolor(BLUE if inj == "add" else ORANGE)
            b.set_alpha(0.75)
        ax.plot([], [], "s", color=BLUE if inj == "add" else ORANGE,
                label="additive" if inj == "add" else "blend (earlier analysis)")
    # reference: 99th percentile of the nominal step-to-step change, median over channels
    from v2_common import RAW, load_channel
    q99 = []
    for chan in sorted(elig):
        _, test = load_channel(chan)
        a0, b0 = (int(v) for v in np.load(RAW / f"{chan}.npz")["clean_bounds"])
        q99.append(np.percentile(np.abs(np.diff(test[a0:b0].astype(np.float64))), 99))
    ax.axhline(np.median(q99), color=INK, lw=0.8, ls="--")
    ax.text(len(models) - 0.5, np.median(q99), "nominal 99th pct.", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("step into the fault at onset\n(nominal standard deviations)")
    ax.set_title("Onset discontinuity at α = 1 (channel means, eligible channels)", fontsize=8)
    ax.legend(fontsize=7)
    ax = axs[1]
    a = amp[(amp.detector == "lstm") & amp.chan_id.isin(elig) & amp.model.isin(["step", "ramp", "spike", "noise"])]
    for inj, col in (("add", BLUE), ("blend", ORANGE)):
        g = a[a.inj == inj].groupby("amp_lo").agg(n=("n", "sum"), det=("det20", "sum"),
                                                    amp=("amp_mean", "mean")).reset_index()
        g = g[g.n >= 200]
        ax.plot(g.amp, g.det / g.n, "-o", color=col, ms=3,
                label="additive" if inj == "add" else "blend")
    ax.set_xscale("log")
    ax.set_xlabel("realised fault amplitude in the first 21 steps (nominal sd)")
    ax.set_ylabel("fraction detected within 20 steps")
    ax.set_title("LSTM, parametric models pooled, T-op(20, 0.05)", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "v2_injection")


def echo_figure():
    """(a) Alarm probability after the fault ends, per detector (eligible channels);
    (b) look-back experiment: the alarm tail scales with the detector's memory."""
    f1, f2 = OUT / "echo_profiles.npz", OUT / "echo_lookback_profiles.csv"
    if not f1.exists():
        return
    P = np.load(f1)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axs[0]
    for det, col, lab in (("lstm", BLUE, "LSTM (look-back 64)"), ("vaec", ORANGE, "VAE, thesis loss"),
                          ("vaee", AQUA, "VAE, ELBO")):
        k = f"{det}|step01|add|step|1.0|64"
        if k in P.files:
            prof = np.nanmean(P[k], axis=0)
            ax.plot(np.arange(len(prof)), prof, color=col, lw=1.3, label=f"{lab}, {P[k].shape[0]} channels")
    ax.axhline(0.01, color=INK, lw=0.7, ls="--")
    ax.axvline(64, color=GREY, lw=0.7, ls=":")
    ax.set_xlabel("steps after the fault has ended")
    ax.set_ylabel("alarm probability")
    ax.set_title("Additive step, α = 1, d = 64; per-step threshold (nominal rate 0.01)", fontsize=8)
    ax.legend(fontsize=7)
    ax = axs[1]
    if f2.exists():
        df = pd.read_csv(f2)
        lag = [c for c in df.columns if c.startswith("l") and c[1:].isdigit()]
        sub = df[(df.model == "step") & (df.alpha == 1.0) & (df.d == 64)]
        cols = {"limit": INK, "ar8": GREY, "lstm16": AQUA, "lstm32": PURPLE, "lstm64": BLUE, "lstm128": ORANGE}
        for det, col in cols.items():
            g = sub[sub.detector == det]
            if g.empty:
                continue
            prof = g.groupby("chan_id")[lag].mean().mean(0).to_numpy()
            ax.plot(np.arange(len(prof)), prof, color=col, lw=1.3, label=det)
        for lb in (16, 32, 64, 128):
            ax.axvline(lb, color=GREY, lw=0.5, ls=":")
        ax.axhline(0.01, color=INK, lw=0.7, ls="--")
        ax.set_xlabel("steps after the fault has ended")
        ax.set_title("Same faults, detectors with different memory (set H)", fontsize=8)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "v2_echo")


def main():
    for fn in (envelope_heatmaps, envelope_paper, mdf_contours, duration_effects, reconciliation, vae_figure,
               validation_figure, motivation_figure, injection_figure, echo_figure):
        try:
            fn()
        except Exception:                      # one broken figure must not hide the others
            print(f"  FAILED {fn.__name__}")
            traceback.print_exc()
    if PROBLEMS:
        print("layout problems:", json.dumps(PROBLEMS, indent=1))
    else:
        print("layout check: no problems")


if __name__ == "__main__":
    main()
