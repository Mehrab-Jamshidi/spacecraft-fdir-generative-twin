"""
Diagnostic (not in the protocol): is the VAE's posterior collapse caused by the
loss weighting of the thesis implementation?

The thesis loss is  mean_t (x - x_hat)^2  +  mean_j KL_j  (per-element MSE over the
64 window steps, KL averaged over the 8 latent dimensions). Multiplying by 32
gives 0.5 * sum_t (x - x_hat)^2 + 4 * sum_j KL_j, i.e. a beta-VAE with beta = 4
relative to the standard ELBO with a unit-variance Gaussian decoder.

Three variants, same architecture, same fit / early-stopping blocks, same seed,
best-validation weights restored (CPU, so the campaign's GPU run is not disturbed):
  thesis : the loss above (the paper and the v2 campaign)
  elbo   : 0.5 * sum (x - x_hat)^2 + sum KL   (beta = 1, unit-variance decoder)
  ae     : the same network used deterministically (latent mean, no KL);
           the capacity reference
On the early-stopping windows: reconstruction MSE from the latent mean, against
outputting 0 (the training mean) and outputting each window's own mean; number
of active latent dimensions (mean KL > 0.01 nats).
Output results/v2/vae_check.csv
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from v2_common import (BATCH, EPOCHS, LR, OUT, PATIENCE, SEED, VAE, VAE_TRAIN_STEP, WINDOW,
                       blocks, load_channel)

torch.set_num_threads(4)
CPU = torch.device("cpu")


def loss_fn(variant, m, xb):
    if variant == "ae":
        mu, _ = m.encode(xb)
        return nn.functional.mse_loss(m.decode(mu), xb)
    xh, mu, lv = m(xb)
    kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp())                      # (n, 8)
    if variant == "thesis":
        return nn.functional.mse_loss(xh, xb) + kl.mean()
    return (0.5 * ((xh - xb) ** 2).sum(1) + kl.sum(1)).mean()       # elbo


def fit(train, variant, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    a, b = blocks(len(train))
    starts = np.arange(0, a - WINDOW + 1, VAE_TRAIN_STEP)
    Wf = np.stack([train[s:s + WINDOW] for s in starts]).astype(np.float32)
    ends = np.arange(WINDOW - 1, len(train))
    Wv = sliding_window_view(train, WINDOW)[(ends >= a) & (ends < b)].astype(np.float32)
    xv = torch.from_numpy(np.ascontiguousarray(Wv))
    trl = DataLoader(TensorDataset(torch.from_numpy(Wf)), batch_size=BATCH, shuffle=True)
    m = VAE().to(CPU)
    opt = optim.Adam(m.parameters(), lr=LR)
    best, pc, best_state, best_ep, ep = float("inf"), 0, None, -1, 0
    for ep in range(EPOCHS):
        m.train()
        for (xb,) in trl:
            opt.zero_grad()
            loss_fn(variant, m, xb).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = loss_fn(variant, m, xv).item()
        if vl < best - 1e-6:
            best, pc, best_ep = vl, 0, ep
            best_state = copy.deepcopy(m.state_dict())
        else:
            pc += 1
            if pc >= PATIENCE:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        mu, lv = m.encode(xv)
        rec = float(((m.decode(mu) - xv) ** 2).mean())
        kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).mean(0).numpy()
    W64 = Wv.astype(np.float64)
    return dict(best_epoch=best_ep + 1, epochs_run=ep + 1, es_recon=rec,
                es_zero=float(np.mean(W64 ** 2)),
                es_winmean=float(np.mean((W64 - W64.mean(1, keepdims=True)) ** 2)),
                active_dims=int((kl > 0.01).sum()) if variant != "ae" else np.nan)


def main():
    ch = pd.read_csv(OUT / "channels.csv")
    ch = ch[ch.eligible]
    rows = []
    for i, r in enumerate(ch.itertuples()):
        train, _ = load_channel(r.chan_id)
        for variant in ("thesis", "elbo", "ae"):
            res = fit(train, variant, SEED + i)
            rows.append(dict(chan_id=r.chan_id, heldout=r.heldout, cls=r.cls, variant=variant, **res))
        last = rows[-3:]
        print(f"  {r.chan_id:<5} " + "  ".join(
            f"{x['variant']}: rec/winmean {x['es_recon'] / max(x['es_winmean'], 1e-12):.2f} "
            f"act {x['active_dims']}" for x in last), flush=True)
    df = pd.DataFrame(rows)
    df["recon_over_zero"] = df.es_recon / df.es_zero
    df["recon_over_winmean"] = df.es_recon / df.es_winmean.where(df.es_winmean > 1e-9)
    df.to_csv(OUT / "vae_check.csv", index=False)
    print(df.groupby("variant")[["recon_over_zero", "recon_over_winmean", "active_dims"]].median())


if __name__ == "__main__":
    main()
