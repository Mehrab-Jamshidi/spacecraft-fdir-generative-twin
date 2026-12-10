"""
Generative fault models compared on the same data and metrics: the WGAN-GP trained
on the curated windows (v2 'v5_eligible', the learned fault model of the envelopes),
the same WGAN-GP trained on all windows ('v4', the uncurated model of the envelopes;
'v5_all' is a repeat run with identical settings, a measure of training variability)
and the DDPM (v3_ddpm.py, curated windows). Reference sets of real anomaly windows, extracted as for training:
  train     the 48 eligible non-held-out channels (the generators' training data);
  held-out  the 12 eligible held-out channels (set H), seen by no generator.
Metrics per pool and anomaly class:
  fidelity    Frechet distance and MMD in the six-feature space (as v2_generator);
              discriminative score |accuracy - 0.5| of a small 1-D CNN trained to
              tell real from generated windows (balanced, 70/30 split, 5 seeds);
  diversity   precision and recall (Kynkaenniemi et al. 2019) and coverage (Naeem
              et al. 2020), k = 5, in the standardised six-feature space, against the
              training windows and against the held-out windows; generated windows
              subsampled to the size of the real set (5 draws);
  novelty     distance of each generated window to its nearest training window
              (raw 64-step shape), relative to the same distance for held-out real
              windows; share of generated windows closer than the 5th percentile of
              the held-out distances ("near copies");
  amplitude   saturated share and median shape amplitude (as v2_generator);
  cost        training and sampling time on the same GPU, parameters (compute.csv).
Outputs results/v3/generator_compare.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import v2_generator as gan
from v2_common import (OUT, REPO, clean_stream, eligibility, labels_table, load_channel, parse_windows,
                       split_table)
from v2_generator_compare import sat          # the paper's "saturated" (constant) windows

OUT3 = OUT.parent / "v3"
GEN2 = OUT / "generator"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K, SEEDS = 5, (0, 1, 2, 3, 4)


def channel_lists():
    lab, sp = labels_table(), split_table().set_index("chan_id")
    tr_el, ho_el = [], []
    for _, r in lab.iterrows():
        tr, te = load_channel(r.chan_id)
        a0, b0 = clean_stream(te, parse_windows(r.anomaly_sequences))
        if not eligibility(tr, te[a0:b0])["eligible"]:
            continue
        (ho_el if sp.loc[r.chan_id, "split"] == "holdout" else tr_el).append(r.chan_id)
    return tr_el, ho_el


def prc(real, syn, k=K):
    """Precision, recall (k-NN manifolds) and coverage, on standardised features."""
    nr = NearestNeighbors(n_neighbors=k + 1).fit(real)
    rr = nr.kneighbors(real)[0][:, -1]                      # radius of each real point
    ns = NearestNeighbors(n_neighbors=k + 1).fit(syn)
    rs = ns.kneighbors(syn)[0][:, -1]
    d_sr = np.linalg.norm(syn[:, None] - real[None], axis=2)  # (n_syn, n_real)
    precision = float((d_sr <= rr[None]).any(1).mean())
    recall = float((d_sr.T <= rs[None]).any(1).mean())
    coverage = float((d_sr <= rr[None]).any(0).mean())
    return precision, recall, coverage


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x[:, None]).squeeze(1)


def disc_score(real, syn, seed, epochs=30):
    rng = np.random.default_rng(seed)
    n = min(len(real), len(syn))
    X = np.vstack([real[rng.choice(len(real), n, replace=False)], syn[rng.choice(len(syn), n, replace=False)]])
    y = np.r_[np.ones(n), np.zeros(n)].astype(np.float32)
    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    torch.manual_seed(seed)
    m = Disc().to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(X[tr], device=DEVICE), torch.tensor(y[tr], device=DEVICE)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float(((m(torch.tensor(X[te], device=DEVICE)) > 0).float().cpu().numpy() == y[te]).mean())
    return abs(acc - 0.5)


def main():
    torch.backends.cudnn.deterministic = True
    tr_el, ho_el = channel_lists()
    real = {"train": gan.real_windows(set(tr_el)), "held-out": gan.real_windows(set(ho_el))}
    print({k: (len(v[0]), len(v[1])) for k, v in real.items()}, flush=True)
    syn_dir = REPO / "data" / "synthetic"
    pools = {"WGAN-GP curated": (np.load(GEN2 / "gan_v5_eligible_synth_point.npy"),
                                 np.load(GEN2 / "gan_v5_eligible_synth_contextual.npy")),
             "WGAN-GP uncurated": (np.load(syn_dir / "gan_v4_clean_synth_point.npy"),
                                   np.load(syn_dir / "gan_v4_clean_synth_contextual.npy")),
             "WGAN-GP uncurated, repeat run": (np.load(GEN2 / "gan_v5_all_synth_point.npy"),
                                               np.load(GEN2 / "gan_v5_all_synth_contextual.npy")),
             "DDPM curated": (np.load(OUT3 / "generator" / "ddpm_synth_point.npy"),
                              np.load(OUT3 / "generator" / "ddpm_synth_contextual.npy"))}
    rows = []
    for ci, cls in enumerate(("point", "contextual")):
        rt, rh = real["train"][ci], real["held-out"][ci]
        scaler = StandardScaler().fit(gan.feats(rt))
        ft, fh = scaler.transform(gan.feats(rt)), scaler.transform(gan.feats(rh))
        nn_tr = NearestNeighbors(n_neighbors=1).fit(rt)
        d_ho = nn_tr.kneighbors(rh)[0][:, 0]
        d_ho5 = float(np.percentile(d_ho, 5))
        for name, (pp, pc) in list(pools.items()) + [("REAL held-out", (real["held-out"][0], real["held-out"][1]))]:
            syn = pp if cls == "point" else pc
            fs = scaler.transform(gan.feats(syn))
            row = dict(pool=name, cls=cls, n=len(syn), n_train_real=len(rt), n_heldout_real=len(rh),
                       frechet_train=gan.frechet(gan.feats(rt), gan.feats(syn)),
                       frechet_heldout=gan.frechet(gan.feats(rh), gan.feats(syn)),
                       mmd_train=gan.mmd(ft, fs), mmd_heldout=gan.mmd(fh, fs),
                       acf_abs_diff_train=float(np.abs(gan.acf_np(rt) - gan.acf_np(syn))[1:].mean()),
                       saturated=sat(syn), **gan.amplitude(syn))
            for ref, fr in (("train", ft), ("heldout", fh)):
                vals = []
                for s in SEEDS:
                    rng = np.random.default_rng(s)
                    sub = fs[rng.choice(len(fs), min(len(fs), len(fr)), replace=False)]
                    vals.append(prc(fr, sub))
                v = np.mean(vals, axis=0)
                row.update({f"precision_{ref}": v[0], f"recall_{ref}": v[1], f"coverage_{ref}": v[2]})
            d_syn = nn_tr.kneighbors(syn)[0][:, 0]
            row.update(nn_dist_median=float(np.median(d_syn)), nn_dist_heldout_median=float(np.median(d_ho)),
                       nn_ratio=float(np.median(d_syn) / np.median(d_ho)),
                       share_near_copies=float((d_syn < d_ho5).mean()))
            if name != "REAL held-out":
                row["disc_score"] = float(np.mean([disc_score(rt, syn, s) for s in SEEDS]))
            rows.append(row)
            if name == "REAL held-out":
                # reference: how well the real training windows themselves cover the
                # held-out windows (what a perfect copy of the training data achieves)
                cov = np.mean([prc(fh, ft[np.random.default_rng(s).choice(len(ft), min(len(ft), len(fh)),
                                                                            replace=False)])[2] for s in SEEDS])
                rows.append(dict(pool="REAL training", cls=cls, n=len(rt), n_train_real=len(rt),
                                 n_heldout_real=len(rh), frechet_heldout=gan.frechet(gan.feats(rh), gan.feats(rt)),
                                 mmd_heldout=gan.mmd(fh, ft), coverage_heldout=float(cov), saturated=sat(rt)))
            print(f"  {cls:<10} {name:<18} FD {row['frechet_train']:.3f}/{row['frechet_heldout']:.3f}  "
                  f"P/R/C(train) {row['precision_train']:.2f}/{row['recall_train']:.2f}/{row['coverage_train']:.2f}  "
                  f"C(held-out) {row['coverage_heldout']:.2f}  nn-ratio {row['nn_ratio']:.2f}  "
                  f"copies {row['share_near_copies']:.3f}  disc {row.get('disc_score', np.nan):.3f}", flush=True)
    df = pd.DataFrame(rows)
    comp = pd.read_csv(OUT3 / "generator" / "compute.csv")
    df.to_csv(OUT3 / "generator_compare.csv", index=False)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
