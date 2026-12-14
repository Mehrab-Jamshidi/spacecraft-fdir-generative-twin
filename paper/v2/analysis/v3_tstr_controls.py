"""
Controls for the training experiment (v3_tstr.py): does the window classifier separate
anomalous from nominal windows by the faults, or by other systematic differences between
the window sets?

Two differences between the classes exist by construction:
  * channel mix: the 12 test channels contribute anomalous windows unequally (three of
    them supply 541 of the 786) but 100 nominal windows each, so the pooled AUC also
    compares windows of different channels;
  * split: the nominal training windows come from the channels' training splits, the
    anomalous ones from labelled anomalies in their test splits (or from generators
    trained on these).
The classifiers of v3_tstr.py are retrained exactly (same seeds, data and order of the
random draws; the test scores are checked against the stored ones) and also score 100
nominal windows from the TRAINING split of each held-out channel. Controls:
  (1) within-channel AUC: the fraction of (anomalous, nominal) pairs of the SAME test
      channel that a score orders correctly (ties count one half), i.e. the pooled AUC
      with every between-channel comparison removed;
  (2) split-only AUC: clean-stream nominal windows (test split) against training-split
      nominal windows of the same channels, 100 each, so the channel mix is balanced.
      Both classes of the test set come from the test split, so a response to the
      split cannot raise the test AUC;
  (3) channel identity alone: the AUC when every test window gets its channel's median
      nominal score (descriptive).
As in v3_tstr.py, point estimates are the mean of the five seeds' AUCs, and intervals
and paired differences come from 10^4 bootstrap resamples of the 12 test channels (the
same resamples as v3_tstr.py) applied to the seed-mean score.
  python v3_tstr_controls.py             retrain (35 small classifiers) and summarise
  python v3_tstr_controls.py --stored    summarise tstr_control_scores.npz, no retraining
Outputs results/v3/tstr_controls.csv, tstr_controls_pairs.csv, tstr_control_scores.npz
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import v2_generator as gan
from v3_generator_compare import channel_lists
from v3_tstr import (GEN2, N_BOOT, N_NOM_TEST, N_NOM_TRAIN, OUT3, PAIRS, REPO, SEEDS,
                     auc_rank, fit_predict, nominal_windows, parametric)

N_SPLIT = 100          # training-split nominal windows per held-out channel, control (2)
SPLIT_SEED = 456
SCORES = OUT3 / "tstr_control_scores.npz"


def retrain():
    """v3_tstr.main, with the training-split windows of the held-out channels appended to
    the windows scored. Saves the per-seed scores."""
    torch.backends.cudnn.deterministic = True
    tr_el, ho_el = channel_lists()
    rp, rc = gan.real_windows(set(tr_el))
    pools = {"WGAN-GP curated": ("gan_v5_eligible", GEN2),
             "WGAN-GP uncurated": ("gan_v4_clean", REPO / "data" / "synthetic"),
             "DDPM": ("ddpm", OUT3 / "generator")}
    Xa, oa = [], []
    for c in ho_el:
        p, x = gan.real_windows({c})
        for arr in (p, x):
            if len(arr):
                Xa.append(arr)
                oa += [c] * len(arr)
    Xa, oa = np.vstack(Xa), np.array(oa)
    Xn, on = nominal_windows(ho_el, N_NOM_TEST, "clean", seed=123)
    Xs, os_ = nominal_windows(ho_el, N_SPLIT, "train", seed=SPLIT_SEED)
    Xall = np.vstack([Xa, Xn, Xs])
    kind = np.r_[np.full(len(Xa), "anomalous"), np.full(len(Xn), "clean"), np.full(len(Xs), "train")]
    owner = np.r_[oa, on, os_]
    scores = {}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        nom, _ = nominal_windows(tr_el, N_NOM_TRAIN, "train", seed=seed)
        sources = {"real": np.vstack([rp, rc]), "parametric": parametric(nom, len(rp) + len(rc), rng)}
        for name, (tag, folder) in pools.items():
            sp_, sc_ = np.load(folder / f"{tag}_synth_point.npy"), np.load(folder / f"{tag}_synth_contextual.npy")
            sources[name] = np.vstack([sp_[rng.choice(len(sp_), len(rp), replace=False)],
                                       sc_[rng.choice(len(sc_), len(rc), replace=False)]])
        sources["real + DDPM"] = np.vstack([sources["real"], sources["DDPM"]])
        sources["real + WGAN-GP curated"] = np.vstack([sources["real"], sources["WGAN-GP curated"]])
        for name, anom in sources.items():
            Xtr = np.vstack([anom, nom])
            ytr = np.r_[np.ones(len(anom)), np.zeros(len(nom))].astype(np.float32)
            scores.setdefault(name, []).append(fit_predict(Xtr, ytr, Xall, seed))
            print(f"  seed {seed}  {name}", flush=True)
    np.savez_compressed(SCORES, kind=kind, owner=owner,
                        **{k: np.array(v, np.float32) for k, v in scores.items()})


def within_parts(s, y, owner, chans):
    """Per channel: Mann-Whitney U of the positives over the negatives (ties 1/2) and
    the number of pairs; the within-channel AUC of a multiset of channels is
    sum U / sum pairs."""
    u, n = {}, {}
    for c in chans:
        i = owner == c
        yy, ss = y[i], s[i]
        n1 = int(yy.sum())
        n0 = len(yy) - n1
        if n1 == 0 or n0 == 0:
            u[c], n[c] = 0.0, 0
            continue
        r = rankdata(ss)
        u[c] = float(r[yy == 1].sum() - n1 * (n1 + 1) / 2)
        n[c] = n1 * n0
    return u, n


def within_auc(s, y, owner, chans):
    u, n = within_parts(s, y, owner, chans)
    return sum(u.values()) / sum(n.values())


def channel_only_auc(s, y, owner, chans):
    t = np.empty_like(s)
    for c in chans:
        i = owner == c
        t[i] = np.median(s[i][y[i] == 0])
    return auc_rank(t, y)


def summarise():
    z = np.load(SCORES)
    kind, owner_all = z["kind"], z["owner"]
    names = [k for k in z.files if k not in ("kind", "owner")]
    stored = np.load(OUT3 / "tstr_scores.npz")
    te = kind != "train"                                        # the test windows of v3_tstr
    y, owner = (kind[te] == "anomalous").astype(int), owner_all[te]
    sp = kind != "anomalous"                                    # clean stream vs training split
    ys, owner_s = (kind[sp] == "clean").astype(int), owner_all[sp]
    chans = np.array(sorted(set(owner)))
    assert (stored["y"] == y).all() and (stored["owner"] == owner).all()
    # the resamples of v3_tstr.summarise: seed 42, one draw of the 12 channels each
    rng = np.random.default_rng(42)
    picks = [rng.choice(chans, len(chans), replace=True) for _ in range(N_BOOT)]
    rows_s = {c: np.where(owner_s == c)[0] for c in chans}
    rows, boot_w = [], {}
    for k in names:
        per_seed = z[k]                                         # (seeds, windows)
        sbar = per_seed.mean(axis=0)
        dev = float(np.max(np.abs(sbar[te] - stored[k])))
        pooled = [auc_rank(s[te], y) for s in per_seed]
        within = [within_auc(s[te], y, owner, chans) for s in per_seed]
        split = [auc_rank(s[sp], ys) for s in per_seed]
        u, n = within_parts(sbar[te], y, owner, chans)
        U = np.array([sum(u[c] for c in p) for p in picks])
        N = np.array([sum(n[c] for c in p) for p in picks], float)
        boot_w[k] = np.where(N > 0, U / np.where(N > 0, N, 1), np.nan)
        ss = sbar[sp]
        boot_s = np.array([auc_rank(ss[i], ys[i]) for i in
                           (np.concatenate([rows_s[c] for c in p]) for p in picks)])
        rows += [dict(source=k, metric="pooled AUC", value=float(np.mean(pooled)),
                      lo95=np.nan, hi95=np.nan, max_dev_from_stored=dev),
                 dict(source=k, metric="within-channel AUC", value=float(np.mean(within)),
                      lo95=float(np.nanpercentile(boot_w[k], 2.5)),
                      hi95=float(np.nanpercentile(boot_w[k], 97.5)), max_dev_from_stored=dev),
                 dict(source=k, metric="split-only AUC (clean stream vs training split)",
                      value=float(np.mean(split)), lo95=float(np.nanpercentile(boot_s, 2.5)),
                      hi95=float(np.nanpercentile(boot_s, 97.5)), max_dev_from_stored=dev),
                 dict(source=k, metric="channel-identity-only AUC (seed-mean score)",
                      value=channel_only_auc(sbar[te], y, owner, chans),
                      lo95=np.nan, hi95=np.nan, max_dev_from_stored=dev)]
    prow = []
    for a, b in PAIRS:
        d = boot_w[a] - boot_w[b]
        sa, sb = z[a].mean(axis=0)[te], z[b].mean(axis=0)[te]
        prow.append(dict(a=a, b=b, diff=within_auc(sa, y, owner, chans) - within_auc(sb, y, owner, chans),
                         lo95=float(np.nanpercentile(d, 2.5)), hi95=float(np.nanpercentile(d, 97.5)),
                         p_one_sided=float(np.nanmean(d <= 0))))
    df, pdf = pd.DataFrame(rows), pd.DataFrame(prow)
    df.to_csv(OUT3 / "tstr_controls.csv", index=False)
    pdf.to_csv(OUT3 / "tstr_controls_pairs.csv", index=False)
    print("anomalous test windows per channel:", {c: int(y[owner == c].sum()) for c in chans})
    print(df.round(3).to_string(index=False))
    print(pdf.round(3).to_string(index=False))


if __name__ == "__main__":
    if "--stored" not in sys.argv:
        retrain()
    summarise()
