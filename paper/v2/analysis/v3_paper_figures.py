"""
Figures added or redrawn for the third version of the paper, in the style of
v2_paper_figures.py (printed width 6.5 in).

  fig_v3_envelope    P_20 against severity at d = 64 (as fig_v2_envelope), with the
                     spike train's construction ceiling marked
  fig_v3_echo        post-fault alarms compared with the clean stream at the same
                     timestamps; |score difference| by lag; look-back experiment
  fig_v3_generators  real, WGAN-GP and DDPM fault windows; six-feature projection
  fig_v3_validation  set I: ROC of the envelope and of the amplitude baseline;
                     predicted against observed detection
Output manuscript/figures/<name>.pdf (+ .png for checking)
"""
from __future__ import annotations

import sys
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import v2_figures as F
from v2_common import ALPHAS_ADD, OUT
from v2_paper_figures import MODELS, W, model_set, save
from v3_construction_limits import spike_window_prob

OUT3 = OUT.parent / "v3"


def fig_envelope():
    env = pd.read_csv(OUT / "envelope_PL.csv")
    env["L"] = env.L.astype(str)
    ceil = spike_window_prob(64, 20)
    ceil = ceil + (1 - ceil) * 0.05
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
        ax.axhline(ceil, color=F.MODEL_COL["spike"], lw=0.8, ls="-.")
        ax.text(0.105, ceil + 0.015, "spike-train ceiling", color=F.MODEL_COL["spike"], fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xticks(ALPHAS_ADD, [f"{a:g}" for a in ALPHAS_ADD])
        ax.minorticks_off()
        ax.set_xlabel(r"severity $\alpha$ (additive)")
        ax.set_title({"lstm": "LSTM (prediction error)", "vaee": "VAE (evidence lower bound)"}[det])
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel(r"$\mathcal{P}_{20}$, fault of 64 steps")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03),
               title="fault model (number of channels)", title_fontsize=7, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_v3_envelope")


def fig_echo():
    P = np.load(OUT3 / "echo_paired_profiles.npz")
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45))
    dets = (("lstm", F.BLUE, "LSTM"), ("vaee", F.AQUA, "VAE (ELBO)"),
            ("vaec", F.ORANGE, "VAE (averaged loss)"))
    for det, col, lab in dets:
        k = f"eligible|{det}|add|step|1.0|64"
        axs[0].plot(np.nanmean(P[f"{k}|dalarm"], axis=0), color=col, lw=1.1, label=lab)
        ds = np.nanmean(P[f"{k}|dscore"], axis=0)
        axs[1].semilogy(np.maximum(ds, 1e-7), color=col, lw=1.1, label=lab)
    for ax in axs[:2]:
        ax.axvline(63, color=F.GREY, lw=0.6, ls=":")
        ax.set_xlabel("steps after the fault has ended")
    axs[0].axhline(0, color=F.INK, lw=0.5)
    axs[0].set_ylabel("excess alarm probability\n(faulted minus clean)")
    axs[0].set_title("(a) eligible channels")
    # compact legend: its text must end well before the drop of the curves at lag 63
    axs[1].legend(loc="lower left", fontsize=5.6, handlelength=1.2, handletextpad=0.4,
                  borderaxespad=0.3, frameon=False)
    axs[1].set_ylabel(r"mean $|s_{\mathrm{inj}}-s_{\mathrm{clean}}|$ / q99")
    axs[1].set_title("(b) score change, same steps")
    axs[1].set_ylim(1e-7, 3)
    axs[1].set_yticks([1e-6, 1e-4, 1e-2, 1])
    axs[1].minorticks_off()
    ax = axs[2]
    f = OUT3 / "echo_lookback_paired.csv"
    if f.exists():
        df = pd.read_csv(f)
        lag = [c for c in df.columns if c.startswith("l") and c[1:].isdigit()]
        sub = df[(df.model == "step") & np.isclose(df.alpha, 1.0) & (df.d == 64)]
        for det, col, lab in (("limit", F.INK, "limit check"), ("ar8", F.GREY, "AR(8) residual"),
                              ("lstm16", F.AQUA, "LSTM, look-back 16"), ("lstm32", F.PURPLE, "32"),
                              ("lstm64", F.BLUE, "64"), ("lstm128", F.ORANGE, "128")):
            g = sub[sub.detector == det]
            if not g.empty:
                ax.plot(g.groupby("chan_id")[lag].mean().mean(0).to_numpy(), color=col, lw=1.0, label=lab)
        ax.axhline(0, color=F.INK, lw=0.5)
        ax.set_title("(c) look-back, set H")
        ax.set_xlabel("steps after the fault has ended")
        ax.legend(loc="upper right", fontsize=6, ncol=1)
    fig.tight_layout()
    save(fig, "fig_v3_echo")


def fig_generators():
    import v2_generator as gan
    from v3_generator_compare import channel_lists
    tr_el, _ = channel_lists()
    real = gan.real_windows(set(tr_el))
    pools = {"WGAN-GP": (np.load(OUT / "generator" / "gan_v5_eligible_synth_point.npy"),
                         np.load(OUT / "generator" / "gan_v5_eligible_synth_contextual.npy")),
             "DDPM": (np.load(OUT3 / "generator" / "ddpm_synth_point.npy"),
                      np.load(OUT3 / "generator" / "ddpm_synth_contextual.npy"))}
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(2, 4, figsize=(W, 3.5))
    for r, cls in enumerate(("point", "contextual")):
        sets = [("real (training)", real[r], F.MUTED)] + [(k, v[r], c) for (k, v), c in
                                                         zip(pools.items(), (F.BLUE, F.ORANGE))]
        for c_, (name, X, col) in enumerate(sets):
            ax = axs[r, c_]
            for i in rng.choice(len(X), 8, replace=False):
                ax.plot(3 * X[i], color=col, lw=0.7, alpha=0.75)
            ax.set_ylim(-3.3, 3.3)
            ax.set_title(f"{name}, {cls}", fontsize=7)
            if c_ == 0:
                ax.set_ylabel("z-units")
            if r == 1:
                ax.set_xlabel("step")
        ax = axs[r, 3]
        sc = StandardScaler().fit(gan.feats(real[r]))
        pca = PCA(2).fit(sc.transform(gan.feats(real[r])))
        # generated windows first, the real ones on top in a darker grey so that they
        # are not hidden; the legend keeps the order real, WGAN-GP, DDPM
        Zs = {name: pca.transform(sc.transform(gan.feats(X[rng.choice(len(X), min(400, len(X)), replace=False)])))
              for name, X, _ in sets}
        for name, _, col in sets[1:] + sets[:1]:
            real_ = name.startswith("real")
            ax.scatter(Zs[name][:, 0], Zs[name][:, 1], s=3 if real_ else 2, color=col,
                       alpha=0.55 if real_ else 0.45, lw=0, label=name, zorder=3 if real_ else 2)
        ax.set_title(f"six-feature projection, {cls}", fontsize=7)
        if r == 0:
            h, lab = ax.get_legend_handles_labels()
            order = [lab.index(n) for n, _, _ in sets]
            ax.legend([h[i] for i in order], [lab[i] for i in order], fontsize=5.5, markerscale=3,
                      loc="upper left", frameon=True, facecolor="white", edgecolor="none",
                      framealpha=0.9, borderpad=0.3, handletextpad=0.2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "fig_v3_generators")


def fig_validation():
    a = pd.read_csv(OUT / "validation_anomalies.csv")
    I = a[(a.set == "I") & (a.inj == "add") & (a.model == "spike")].copy()
    b = pd.read_csv(OUT3 / "validation_baseline_anomalies.csv").set_index(["chan_id", "anomaly"]).amp_ratio
    I["amp"] = b.loc[list(zip(I.chan_id, I.anomaly))].to_numpy()
    y = I.y.to_numpy(int)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
    ax = axs[0]
    for col_, colr, lab in (("p_pred", F.BLUE, "envelope, predictive placement"),
                            ("p_dist", F.ORANGE, "envelope, distributional placement"),
                            ("amp", F.INK, "amplitude only (baseline)")):
        p = I[col_].to_numpy(float)
        o = np.argsort(-p, kind="stable")
        tpr = np.concatenate([[0], np.cumsum(y[o]) / max(y.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(1 - y[o]) / max((1 - y).sum(), 1)])
        ax.plot(fpr, tpr, color=colr, lw=1.2, label=lab)
    ax.plot([0, 1], [0, 1], ":", color=F.GREY)
    ax.set_xlabel("missed anomalies predicted as detected (fraction)")
    ax.set_ylabel("detected anomalies predicted\nas detected (fraction)")
    ax.set_title(f"(a) set I, {len(I)} anomalies, {I.chan_id.nunique()} channels")
    ax.legend(loc="lower right", fontsize=6.5)
    ax = axs[1]
    rel = pd.read_csv(OUT3 / "validation_reliability.csv")
    for stat, colr, lab in (("pred", F.BLUE, "predictive"), ("dist", F.ORANGE, "distributional")):
        r = rel[(rel.model == "spike") & (rel.subset == "I_all") & (rel.placement == stat) & (rel.n > 0)]
        ax.scatter(r.mean_predicted, r.observed_rate, s=8 + 3 * r.n, color=colr, alpha=0.7, zorder=3, label=lab)
        ax.plot(r.mean_predicted, r.observed_rate, color=colr, lw=0.8)
    # the observed rate is named in the legend: a label on the plot would cross the lines
    ax.axhline(y.mean(), color=F.INK, lw=0.7, ls="--", label="observed rate")
    ax.plot([0, 1], [0, 1], ":", color=F.GREY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"predicted $\mathcal{P}_{20}$ (bin mean)")
    ax.set_ylabel("observed fraction detected")
    ax.set_title("(b) predicted against observed (marker area: anomalies)")
    ax.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_v3_validation")


def main():
    which = sys.argv[1:] or ["envelope", "echo", "generators", "validation"]
    for name in which:
        try:
            globals()[f"fig_{name}"]()
        except Exception:
            print("  FAILED", name)
            traceback.print_exc()


if __name__ == "__main__":
    main()
