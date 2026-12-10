"""
Usefulness of synthetic fault windows for training a detector: train on synthetic,
test on real (TSTR; Esteban et al. 2017), against training on real windows (TRTR).

A small 1-D CNN classifies 64-step windows (clipped at 3 sd, divided by 3, as the
generators' data) as anomalous or nominal.
Training: 2,880 nominal windows (60 random windows of each training split of the 48
eligible non-held-out channels) and 2,147 anomalous windows (1,356 point, 791
contextual) from one source:
  real        the real anomaly windows of those channels (the generators' training data)
  WGAN-GP curated / uncurated, DDPM   generated windows, same class counts
  parametric  hand-specified faults (step, ramp, spike train or noise burst, random
              sign, severity uniform in [0.25, 3]) added to random nominal windows
Test: the real anomaly windows of the 12 eligible held-out channels (set H, seen by no
generator) and 100 random windows of each of their clean streams.
Five seeds per source; AUC on the test windows (mean over seeds), with a bootstrap over
the 12 test channels (10,000 resamples, common to all sources) of the AUC of the
seed-mean score, and paired differences between sources over the same resamples.
  python v3_tstr.py                 train and evaluate
  python v3_tstr.py --resummarise   recompute the intervals from tstr_scores.npz
Outputs results/v3/tstr.csv, tstr_summary.csv, tstr_scores.npz, tstr_pairs.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata

import v2_generator as gan
from v2_common import OUT, RAW, REPO, load_channel
from v3_generator_compare import Disc, channel_lists
from v3_validation_checks import auc

OUT3 = OUT.parent / "v3"
GEN2 = OUT / "generator"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS, N_NOM_TRAIN, N_NOM_TEST, EPOCHS = (0, 1, 2, 3, 4), 60, 100, 30
N_BOOT = 10_000
PAIRS = [("DDPM", "real"), ("WGAN-GP curated", "real"), ("WGAN-GP uncurated", "real"),
         ("parametric", "real"), ("DDPM", "WGAN-GP curated"), ("DDPM", "parametric"),
         ("real + DDPM", "real"), ("real + WGAN-GP curated", "real")]


def nominal_windows(chans, n, source, seed):
    out, owner = [], []
    rng = np.random.default_rng(seed)
    for c in chans:
        train, test = load_channel(c)
        if source == "train":
            x = train
        else:
            a0, b0 = (int(v) for v in np.load(RAW / f"{c}.npz")["clean_bounds"])
            x = test[a0:b0]
        starts = rng.integers(0, len(x) - 64, size=n)
        out += [gan.scale_to_tanh(x[s:s + 64]) for s in starts]
        owner += [c] * n
    return np.array(out, np.float32), np.array(owner)


def parametric(nominal, n, rng):
    out = []
    t = np.arange(64)
    for _ in range(n):
        w = nominal[rng.integers(len(nominal))].copy()
        kind, sign, a = rng.integers(4), rng.choice([-1.0, 1.0]), rng.uniform(0.25, 3.0)
        g = (np.full(64, 1.0) if kind == 0 else (t + 1) / 64 if kind == 1 else
             np.isin(t, rng.choice(64, 4, replace=False)).astype(float) if kind == 2 else rng.standard_normal(64))
        out.append(np.clip(w + sign * a * g, -1, 1).astype(np.float32))     # 3 sd x alpha in tanh units
    return np.array(out, np.float32)


def fit_predict(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed)
    m = Disc().to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    w = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], device=DEVICE, dtype=torch.float32)
    Xt, yt = torch.tensor(Xtr, device=DEVICE), torch.tensor(ytr, device=DEVICE, dtype=torch.float32)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[b]), yt[b], pos_weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(Xte, device=DEVICE))).cpu().numpy()


def main():
    torch.backends.cudnn.deterministic = True
    tr_el, ho_el = channel_lists()
    rp, rc = gan.real_windows(set(tr_el))
    pools = {"WGAN-GP curated": ("gan_v5_eligible", GEN2),
             "WGAN-GP uncurated": ("gan_v4_clean", REPO / "data" / "synthetic"),
             "DDPM": ("ddpm", OUT3 / "generator")}
    # test set: held-out anomalies with their channel, and held-out nominal windows
    Xa, oa = [], []
    for c in ho_el:
        p, x = gan.real_windows({c})
        for arr in (p, x):
            if len(arr):
                Xa.append(arr)
                oa += [c] * len(arr)
    Xa, oa = np.vstack(Xa), np.array(oa)
    Xn, on = nominal_windows(ho_el, N_NOM_TEST, "clean", seed=123)
    Xte = np.vstack([Xa, Xn])
    yte = np.r_[np.ones(len(Xa)), np.zeros(len(Xn))].astype(int)
    owner = np.r_[oa, on]
    print(f"test: {len(Xa)} anomalous windows ({len(set(oa))} channels), {len(Xn)} nominal", flush=True)
    rows, scores = [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        nom, _ = nominal_windows(tr_el, N_NOM_TRAIN, "train", seed=seed)
        sources = {"real": np.vstack([rp, rc]), "parametric": parametric(nom, len(rp) + len(rc), rng)}
        for name, (tag, folder) in pools.items():
            sp_, sc_ = np.load(folder / f"{tag}_synth_point.npy"), np.load(folder / f"{tag}_synth_contextual.npy")
            sources[name] = np.vstack([sp_[rng.choice(len(sp_), len(rp), replace=False)],
                                       sc_[rng.choice(len(sc_), len(rc), replace=False)]])
        # augmentation: the real windows plus as many generated ones
        sources["real + DDPM"] = np.vstack([sources["real"], sources["DDPM"]])
        sources["real + WGAN-GP curated"] = np.vstack([sources["real"], sources["WGAN-GP curated"]])
        for name, anom in sources.items():
            Xtr = np.vstack([anom, nom])
            ytr = np.r_[np.ones(len(anom)), np.zeros(len(nom))].astype(np.float32)
            s = fit_predict(Xtr, ytr, Xte, seed)
            scores.setdefault(name, []).append(s)
            rows.append(dict(source=name, seed=seed, auc=auc(s, yte)))
            print(f"  seed {seed}  {name:<18} AUC {rows[-1]['auc']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    OUT3.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT3 / "tstr.csv", index=False)
    sbar = {k: np.mean(v, axis=0) for k, v in scores.items()}
    np.savez_compressed(OUT3 / "tstr_scores.npz", y=yte, owner=owner, **sbar)
    summarise(df, sbar, yte, owner)


def auc_rank(p, y):
    """AUC from the Mann-Whitney statistic with average ranks (a tie counts one half):
    the same value as v3_validation_checks.auc, fast enough for the bootstrap."""
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarise(df, sbar, yte, owner):
    """Bootstrap over the 12 test channels, N_BOOT resamples common to all sources: the
    interval of the AUC of each source's seed-mean score, and paired differences."""
    chans = np.array(sorted(set(owner)))
    rows_of = {c: np.where(owner == c)[0] for c in chans}
    rng = np.random.default_rng(42)
    picks = [np.concatenate([rows_of[c] for c in rng.choice(chans, len(chans), replace=True)])
             for _ in range(N_BOOT)]
    boot = {k: np.array([auc_rank(s[i], yte[i]) for i in picks]) for k, s in sbar.items()}
    summ = [dict(source=k, auc_seed_mean=float(df[df.source == k].auc.mean()),
                 auc_seed_sd=float(df[df.source == k].auc.std()), auc_of_mean_score=auc(s, yte),
                 lo95=float(np.nanpercentile(boot[k], 2.5)), hi95=float(np.nanpercentile(boot[k], 97.5)))
            for k, s in sbar.items()]
    pd.DataFrame(summ).to_csv(OUT3 / "tstr_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    prow = []
    for a, b in PAIRS:
        diffs = boot[a] - boot[b]
        prow.append(dict(a=a, b=b, diff=auc(sbar[a], yte) - auc(sbar[b], yte),
                         lo95=float(np.nanpercentile(diffs, 2.5)), hi95=float(np.nanpercentile(diffs, 97.5)),
                         p_one_sided=float(np.nanmean(diffs <= 0))))
    pd.DataFrame(prow).to_csv(OUT3 / "tstr_pairs.csv", index=False)
    print(pd.DataFrame(prow).round(3).to_string(index=False))


def resummarise():
    """Recompute the intervals from the stored seed-mean scores, without retraining."""
    z = np.load(OUT3 / "tstr_scores.npz")
    sbar = {k: z[k] for k in z.files if k not in ("y", "owner")}
    summarise(pd.read_csv(OUT3 / "tstr.csv"), sbar, z["y"], z["owner"])


if __name__ == "__main__":
    resummarise() if "--resummarise" in sys.argv else main()
