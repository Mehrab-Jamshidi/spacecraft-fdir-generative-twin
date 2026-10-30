"""
Retrain the fault generator WITHOUT the ineligible channels (revision request of
Prof. Colagrossi, 2 Oct 2026: exclude these channels "from the new runs and
training datasets, and compare the results between the 2 analyses").

The thesis generator (src/phase3_gan/wgan_gp_clean.py, 'gan_v4_clean') was
trained on the real anomaly windows of the 61 non-held-out channels. 13 of them
fail the v2 eligibility rule (constant training split, constant clean stream, or
clean stream outside the training range; notes/protocol_v2_2026-10-02.md, sec. 1)
and contribute 644 of the 2000 point windows and 1 of the 792 contextual windows.

Everything else is identical to the thesis script: window extraction (64 steps,
stride 16, short anomalies padded with context), tanh scaling (clip at 3 sd,
divide by 3), the 1-D convolutional WGAN-GP with spectral-normalised critic and
autocorrelation loss, hyper-parameters, seed 42, 2000 synthetic windows per class.

Two generators are trained with this same code, so that the effect of the data
can be separated from training randomness:
  v5_all       all 61 non-held-out channels (the thesis pool, retrained here)
  v5_eligible  the 48 eligible non-held-out channels  -> used by v2 as 'learned'
The committed thesis pool ('v4', used by the paper) is kept as 'learned_old'.

Fidelity of each pool against the real windows of the ELIGIBLE channels (the
target distribution of the revised analysis): Frechet distance and MMD on the six
window features, mean |ACF difference| over lags 1-20 (thesis metrics), and the
amplitude of the fault component an additive injection would use
(peak and RMS of g - g(0), z-units at alpha = 1).
Outputs results/v2/generator/*.npy, *.pt, generator_quality.csv
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm
import torch.optim as optim
from scipy.linalg import sqrtm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from v2_common import (OUT, REPO, clean_stream, eligibility, labels_table, load_channel,
                       parse_windows, split_table)

GEN = OUT / "generator"
GEN.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- thesis constants (wgan_gp_clean.py), unchanged
WINDOW_SIZE, STEP_SIZE, CLIP_SIGMA = 64, 16, 3.0
LATENT_DIM, BASE_CHANNELS = 100, 32
N_CRITIC, LAMBDA_GP, LAMBDA_ACF, ACF_MAX_LAG = 5, 10.0, 5.0, 20
LR_G, LR_D, BETA1, BETA2 = 1e-4, 4e-4, 0.0, 0.9
BATCH_SIZE, GAN_STEPS, N_SYNTH_PER_CLASS, SEED = 64, 3000, 2000, 42


def scale_to_tanh(w):
    return (np.clip(w, -CLIP_SIGMA, CLIP_SIGMA) / CLIP_SIGMA).astype(np.float32)


def real_windows(channels):
    """Real anomaly windows of the given channels, exactly as the thesis extracts them."""
    lab = labels_table()
    pt, cx = [], []
    for _, row in lab.iterrows():
        if row.chan_id not in channels:
            continue
        seqs = parse_windows(row.anomaly_sequences)
        cls = re.findall(r"contextual|point", str(row["class"]))
        _, test = load_channel(row.chan_id)
        test = test.astype(np.float64)
        for (start, end), c in zip(seqs, cls):
            start, end = max(0, start), min(len(test), end)
            L = end - start
            if L < WINDOW_SIZE:
                pad = WINDOW_SIZE - L
                s = max(0, start - pad // 2)
                e = min(len(test), end + (pad - pad // 2))
                w = test[s:e]
                if len(w) < WINDOW_SIZE:
                    continue
                wins = [w[:WINDOW_SIZE]]
            else:
                seq = test[start:end]
                wins = [seq[i:i + WINDOW_SIZE] for i in range(0, L - WINDOW_SIZE + 1, STEP_SIZE)]
            for w in wins:
                (pt if c == "point" else cx).append(scale_to_tanh(w))
    return np.array(pt, np.float32), np.array(cx, np.float32)


def acf_np(windows, max_lag=ACF_MAX_LAG):
    out = []
    for w in windows:
        wc = w - w.mean()
        v = float(np.var(w))
        if v < 1e-9:
            continue
        out.append([1.0] + [float(np.mean(wc[:-k] * wc[k:]) / v) for k in range(1, max_lag + 1)])
    return np.array(out).mean(axis=0) if out else np.zeros(max_lag + 1)


def acf_torch(x, max_lag=ACF_MAX_LAG):
    xc = x - x.mean(dim=1, keepdim=True)
    var = (xc ** 2).mean(dim=1, keepdim=True) + 1e-8
    acf = [torch.ones(x.shape[0], device=x.device)]
    for k in range(1, max_lag + 1):
        acf.append((xc[:, :-k] * xc[:, k:]).mean(dim=1) / var.squeeze())
    return torch.stack(acf, dim=1)


class Generator1D(nn.Module):
    def __init__(self):
        super().__init__()
        b = BASE_CHANNELS
        self.net = nn.Sequential(
            nn.ConvTranspose1d(LATENT_DIM, b * 4, 8, 4, 2, bias=False), nn.BatchNorm1d(b * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(b * 4, b * 2, 8, 4, 2, bias=False), nn.BatchNorm1d(b * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(b * 2, b, 8, 4, 2, bias=False), nn.BatchNorm1d(b),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(b, 1, 3, padding=1), nn.Tanh())

    def forward(self, z):
        return self.net(z.unsqueeze(-1)).squeeze(1)


class Critic1D(nn.Module):
    def __init__(self):
        super().__init__()
        b = BASE_CHANNELS
        sn = lambda i, o: spectral_norm(nn.Conv1d(i, o, 4, 2, 1))  # noqa: E731
        self.conv_net = nn.Sequential(sn(1, b), nn.LeakyReLU(0.2, inplace=True),
                                      sn(b, b * 2), nn.LeakyReLU(0.2, inplace=True),
                                      sn(b * 2, b * 4), nn.LeakyReLU(0.2, inplace=True))
        self.fc = spectral_norm(nn.Linear(b * 4 * 8, 1))

    def forward(self, x):
        h = self.conv_net(x.unsqueeze(1))
        return self.fc(h.view(h.size(0), -1))


def gradient_penalty(critic, real, fake):
    a = torch.rand(real.size(0), 1, device=DEVICE).expand_as(real)
    it = (a * real + (1 - a) * fake).requires_grad_(True)
    g = torch.autograd.grad(critic(it), it, grad_outputs=torch.ones(real.size(0), 1, device=DEVICE),
                            create_graph=True, retain_graph=True, only_inputs=True)[0]
    return LAMBDA_GP * ((g.view(real.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()


def init_weights(m):
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.zeros_(m.bias.data)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def train_class(real, name):
    acf_target = torch.FloatTensor(acf_np(real)).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.FloatTensor(real)), batch_size=BATCH_SIZE,
                        shuffle=True, drop_last=True)
    G, D = Generator1D().to(DEVICE), Critic1D().to(DEVICE)
    G.apply(init_weights)
    D.apply(init_weights)
    oG = optim.Adam(G.parameters(), lr=LR_G, betas=(BETA1, BETA2))
    oD = optim.Adam(D.parameters(), lr=LR_D, betas=(BETA1, BETA2))
    it, t0 = iter(loader), time.time()
    for step in range(GAN_STEPS):
        for _ in range(N_CRITIC):
            try:
                (rx,) = next(it)
            except StopIteration:
                it = iter(loader)
                (rx,) = next(it)
            rx = rx.to(DEVICE)
            fx = G(torch.randn(rx.size(0), LATENT_DIM, device=DEVICE)).detach()
            lossD = -D(rx).mean() + D(fx).mean() + gradient_penalty(D, rx, fx)
            oD.zero_grad()
            lossD.backward()
            oD.step()
        fx = G(torch.randn(BATCH_SIZE, LATENT_DIM, device=DEVICE))
        lossG = -D(fx).mean() + LAMBDA_ACF * ((acf_torch(fx).mean(0) - acf_target) ** 2).mean()
        oG.zero_grad()
        lossG.backward()
        oG.step()
        if (step + 1) % 500 == 0:
            print(f"    {name} step {step + 1}/{GAN_STEPS}  L_D {lossD.item():+.3f}  "
                  f"L_G {lossG.item():+.3f}  {time.time() - t0:.0f}s", flush=True)
    G.eval()
    D.eval()
    return G, D


def generate(G, n=N_SYNTH_PER_CLASS, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            out.append(G(torch.randn(min(bs, n - i), LATENT_DIM, device=DEVICE)).cpu().numpy())
    return np.vstack(out).astype(np.float32)


# ---- thesis fidelity metrics
def feats(W):
    m, s, lo, hi = W.mean(1), W.std(1), W.min(1), W.max(1)
    a, b = W[:, :-1] - m[:, None], W[:, 1:] - m[:, None]
    den = (a * a).sum(1)
    ac = np.divide((a * b).sum(1), den, out=np.zeros_like(den), where=den > 1e-12)
    ac[s < 1e-9] = 0.0
    return np.column_stack([m, s, lo, hi, hi - lo, ac])


def frechet(fr, fs):
    mr, ms = fr.mean(0), fs.mean(0)
    cr, cs = np.cov(fr.T) + np.eye(6) * 1e-6, np.cov(fs.T) + np.eye(6) * 1e-6
    cm = sqrtm(cr @ cs)
    cm = cm.real if np.iscomplexobj(cm) else cm
    return float((mr - ms) @ (mr - ms) + np.trace(cr + cs - 2 * cm))


def mmd(X, Y, n=500):
    X, Y = X[:n], Y[:n]
    P = np.vstack([X, Y])
    d = np.sum((P[:, None] - P[None, :]) ** 2, axis=2)
    sig = np.sqrt(np.median(d[d > 0]) / 2) if (d > 0).any() else 1.0
    k = lambda A, B: np.exp(-np.sum((A[:, None] - B[None, :]) ** 2, axis=2) / (2 * sig ** 2))  # noqa: E731
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(max(0, kxx.sum() / (len(X) * (len(X) - 1)) + kyy.sum() / (len(Y) * (len(Y) - 1))
                     - 2 * kxy.mean()))


def amplitude(pool):
    g = pool * CLIP_SIGMA
    w = g - g[:, :1]
    peak, rms = np.abs(w).max(1), np.sqrt((w ** 2).mean(1))
    return dict(amp_peak_median=float(np.median(peak)), amp_peak_p10=float(np.percentile(peak, 10)),
                amp_peak_p90=float(np.percentile(peak, 90)), frac_peak_below_0p5=float((peak < 0.5).mean()),
                amp_rms_median=float(np.median(rms)),
                frac_flat_windows=float((pool.std(1) * CLIP_SIGMA < 0.05).mean()))


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    lab = labels_table()
    sp = split_table().set_index("chan_id")
    train_ch, elig_ch = [], []
    for _, r in lab.iterrows():
        if sp.loc[r.chan_id, "split"] == "holdout":
            continue
        train_ch.append(r.chan_id)
        tr, te = load_channel(r.chan_id)
        a0, b0 = clean_stream(te, parse_windows(r.anomaly_sequences))
        if eligibility(tr, te[a0:b0])["eligible"]:
            elig_ch.append(r.chan_id)
    print(f"non-held-out channels {len(train_ch)}, eligible {len(elig_ch)}", flush=True)
    real_all = real_windows(set(train_ch))
    real_el = real_windows(set(elig_ch))
    print(f"real windows  all: point {len(real_all[0])} ctx {len(real_all[1])}   "
          f"eligible: point {len(real_el[0])} ctx {len(real_el[1])}", flush=True)
    pools = {"v4_thesis": (np.load(REPO / "data" / "synthetic" / "gan_v4_clean_synth_point.npy"),
                           np.load(REPO / "data" / "synthetic" / "gan_v4_clean_synth_contextual.npy"))}
    for tag, (rp, rc) in (("v5_all", real_all), ("v5_eligible", real_el)):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        Gp, Dp = train_class(rp, f"{tag} point")
        Gc, Dc = train_class(rc, f"{tag} contextual")
        sp_, sc_ = generate(Gp), generate(Gc)
        np.save(GEN / f"gan_{tag}_synth_point.npy", sp_)
        np.save(GEN / f"gan_{tag}_synth_contextual.npy", sc_)
        for nm, m in (("generator_point", Gp), ("generator_contextual", Gc),
                      ("critic_point", Dp), ("critic_contextual", Dc)):
            torch.save(m.state_dict(), GEN / f"gan_{tag}_{nm}.pt")
        pools[tag] = (sp_, sc_)
    rows = []
    for ref_name, (rp, rc) in (("eligible", real_el), ("all", real_all)):
        scaler = StandardScaler().fit(np.vstack([feats(rp), feats(rc)]))
        for tag, (pp, pc) in pools.items():
            for cls, real, syn in (("point", rp, pp), ("contextual", rc, pc)):
                fr, fs = feats(real), feats(syn)
                rows.append(dict(pool=tag, cls=cls, reference=ref_name, n_real=len(real),
                                 frechet=frechet(fr, fs),
                                 mmd=mmd(scaler.transform(fr), scaler.transform(fs)),
                                 acf_abs_diff=float(np.abs(acf_np(real) - acf_np(syn))[1:].mean()),
                                 **amplitude(syn)))
    for ref_name, (rp, rc) in (("eligible", real_el), ("all", real_all)):
        for cls, real in (("point", rp), ("contextual", rc)):
            rows.append(dict(pool=f"REAL_{ref_name}", cls=cls, reference=ref_name, n_real=len(real),
                             **amplitude(real)))
    q = pd.DataFrame(rows)
    q.to_csv(GEN / "generator_quality.csv", index=False)
    pd.set_option("display.width", 220)
    print(q.round(3).to_string())


if __name__ == "__main__":
    main()
