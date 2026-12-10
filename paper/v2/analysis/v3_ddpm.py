"""
Denoising diffusion probabilistic model (DDPM; Ho et al. 2020) for the fault
windows, trained on exactly the data of the curated WGAN-GP generator
(v2_generator.py, 'v5_eligible'): the real anomaly windows of the 48 eligible
non-held-out channels, 64 steps, clipped at 3 sd and divided by 3, one model per
anomaly class, 2000 synthetic windows per class.

Standard choices, nothing tuned on the evaluation: cosine noise schedule (Nichol and
Dhariwal 2021) with T = 1000, noise-prediction objective, a one-dimensional
convolutional U-Net (three resolutions 64/32/16, widths 32/64/128, two residual
blocks per resolution, sinusoidal time embedding), Adam (lr 1e-4, betas 0.9/0.99),
batch 64, exponential moving average of the weights (0.995 every 10 steps), and
ancestral sampling over all 1000 steps with the predicted clean window clipped to
[-1, 1]. Training length matches the GAN's exposure to real data: the GAN critic
sees 3000 x 5 x 64 = 960,000 real windows, i.e. 15,000 batches of 64 here.

The GAN is retrained once with its own code, only to time it on the same GPU; its
committed pools are not replaced.
Outputs results/v3/generator/: ddpm_synth_<class>.npy, ddpm_<class>_ema.pt,
ddpm_train_loss.csv, compute.csv
    python v3_ddpm.py            (full run)
    python v3_ddpm.py --smoke    (a few steps, to test the code)
"""
from __future__ import annotations

import copy
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import v2_generator as gan
from v2_common import OUT, clean_stream, eligibility, labels_table, load_channel, parse_windows, split_table

OUT3 = OUT.parent / "v3" / "generator"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED, T_STEPS, BATCH, LR = 42, 1000, 64, 1e-4
TRAIN_STEPS = 3000 * 5 * 64 // BATCH        # same real-data exposure as the GAN critic
EMA_DECAY, EMA_EVERY, N_SYNTH = 0.995, 10, 2000


# ---------------------------------------------------------------- denoiser
class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None]
        return self.c2(self.drop(F.silu(self.n2(h)))) + self.skip(x)


class UNet1D(nn.Module):
    """Down path stores the input convolution, every residual block and every
    downsampling; the up path has three residual blocks per resolution, each taking
    one stored activation (the layout of the original DDPM U-Net)."""

    def __init__(self, base=32, mults=(1, 2, 4), tdim=128, dropout=0.1):
        super().__init__()
        self.temb = nn.Sequential(SinusoidalEmb(base), nn.Linear(base, tdim), nn.SiLU(),
                                  nn.Linear(tdim, tdim))
        self.inc = nn.Conv1d(1, base, 7, padding=3)
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        hs, c = [base], base
        for i, m in enumerate(mults):
            for _ in range(2):
                self.downs.append(ResBlock(c, base * m, tdim, dropout))
                c = base * m
                hs.append(c)
            if i < len(mults) - 1:
                self.downs.append(nn.Conv1d(c, c, 3, stride=2, padding=1))
                hs.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, tdim, dropout), ResBlock(c, c, tdim, dropout)])
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(3):
                self.ups.append(ResBlock(c + hs.pop(), base * m, tdim, dropout))
                c = base * m
            if i > 0:
                self.ups.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv1d(c, c, 3, padding=1)))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(t)
        h = [self.inc(x)]
        for mod in self.downs:
            h.append(mod(h[-1], te) if isinstance(mod, ResBlock) else mod(h[-1]))
        z = h[-1]
        for mod in self.mid:
            z = mod(z, te)
        for mod in self.ups:
            z = mod(torch.cat([z, h.pop()], 1), te) if isinstance(mod, ResBlock) else mod(z)
        return self.out(z)


# ---------------------------------------------------------------- diffusion
class Diffusion:
    def __init__(self, T=T_STEPS, s=0.008):
        x = torch.arange(T + 1, dtype=torch.float64) / T
        ac = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
        betas = torch.clip(1 - ac[1:] / ac[:-1], 0, 0.999)
        alphas = 1 - betas
        acp = torch.cumprod(alphas, 0)
        acp_prev = torch.cat([torch.ones(1, dtype=torch.float64), acp[:-1]])
        post_var = betas * (1 - acp_prev) / (1 - acp)
        f = lambda v: v.float().to(DEVICE)  # noqa: E731
        self.T = T
        self.sqrt_acp, self.sqrt_1macp = f(acp.sqrt()), f((1 - acp).sqrt())
        self.coef_x0 = f(betas * acp_prev.sqrt() / (1 - acp))
        self.coef_xt = f((1 - acp_prev) * alphas.sqrt() / (1 - acp))
        self.post_sd = f(torch.cat([post_var[1:2], post_var[1:]]).sqrt())

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=DEVICE)
        eps = torch.randn_like(x0)
        xt = self.sqrt_acp[t][:, None, None] * x0 + self.sqrt_1macp[t][:, None, None] * eps
        return F.mse_loss(model(xt, t), eps)

    @torch.no_grad()
    def sample(self, model, n, length=64):
        x = torch.randn(n, 1, length, device=DEVICE)
        for t in reversed(range(self.T)):
            tt = torch.full((n,), t, device=DEVICE, dtype=torch.long)
            eps = model(x, tt)
            x0 = ((x - self.sqrt_1macp[t] * eps) / self.sqrt_acp[t]).clamp(-1, 1)
            mean = self.coef_x0[t] * x0 + self.coef_xt[t] * x
            x = mean + self.post_sd[t] * torch.randn_like(x) if t > 0 else mean
        return x[:, 0].cpu().numpy().astype(np.float32)


def train_ddpm(real, steps):
    model = UNet1D().to(DEVICE)
    ema = copy.deepcopy(model).eval()
    diff = Diffusion()
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.99))
    data = torch.from_numpy(real).float()[:, None].to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    log, run = [], []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, len(data), (BATCH,), generator=g)
        loss = diff.loss(model, data[idx.to(DEVICE)])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if (step + 1) % EMA_EVERY == 0:
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)
        if (step + 1) % 500 == 0 or step + 1 == steps:
            log.append((step + 1, float(np.mean(run))))
            run = []
    if steps < EMA_EVERY:
        ema.load_state_dict(model.state_dict())
    return ema, diff, time.time() - t0, log


def eligible_train_channels():
    """The 48 eligible non-held-out channels, as in v2_generator.main()."""
    lab, sp = labels_table(), split_table().set_index("chan_id")
    out = []
    for _, r in lab.iterrows():
        if sp.loc[r.chan_id, "split"] == "holdout":
            continue
        tr, te = load_channel(r.chan_id)
        a0, b0 = clean_stream(te, parse_windows(r.anomaly_sequences))
        if eligibility(tr, te[a0:b0])["eligible"]:
            out.append(r.chan_id)
    return out


def main():
    smoke = "--smoke" in sys.argv
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    OUT3.mkdir(parents=True, exist_ok=True)
    real_pt, real_cx = gan.real_windows(set(eligible_train_channels()))
    print(f"real windows: point {len(real_pt)}  contextual {len(real_cx)}", flush=True)
    steps = 20 if smoke else TRAIN_STEPS
    n_synth = 16 if smoke else N_SYNTH
    rows, losses = [], []
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for cls, real in (("point", real_pt), ("contextual", real_cx)):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        ema, diff, t_train, log = train_ddpm(real, steps)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.time()
        torch.manual_seed(SEED + 1)
        syn = np.vstack([diff.sample(ema, min(500, n_synth - i)) for i in range(0, n_synth, 500)])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_sample = time.time() - t0
        losses += [dict(cls=cls, step=s, loss=v) for s, v in log]
        rows.append(dict(model="DDPM", cls=cls, n_real=len(real), train_steps=steps,
                         train_seconds=round(t_train, 1), n_sampled=n_synth,
                         sample_seconds=round(t_sample, 2),
                         params=sum(p.numel() for p in ema.parameters()), device=gpu))
        print(f"  DDPM {cls}: train {t_train:.0f}s  sample {n_synth} in {t_sample:.1f}s  "
              f"final loss {log[-1][1]:.4f}", flush=True)
        if not smoke:
            np.save(OUT3 / f"ddpm_synth_{cls}.npy", syn)
            torch.save(ema.state_dict(), OUT3 / f"ddpm_{cls}_ema.pt")
        # the GAN, timed on the same GPU with its own code and seed
        torch.manual_seed(gan.SEED)
        np.random.seed(gan.SEED)
        gsteps = gan.GAN_STEPS
        if smoke:
            gan.GAN_STEPS = 5
        t0 = time.time()
        G, D = gan.train_class(real, f"timing {cls}")
        t_gan = time.time() - t0
        gan.GAN_STEPS = gsteps
        t0 = time.time()
        gsyn = gan.generate(G, n=n_synth)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_gsample = time.time() - t0
        rows.append(dict(model="WGAN-GP", cls=cls, n_real=len(real),
                         train_steps=(5 if smoke else gsteps), train_seconds=round(t_gan, 1),
                         n_sampled=len(gsyn), sample_seconds=round(t_gsample, 3),
                         params=sum(p.numel() for p in G.parameters()), device=gpu))
        print(f"  GAN  {cls}: train {t_gan:.0f}s  sample {len(gsyn)} in {t_gsample:.2f}s", flush=True)
    if not smoke:
        pd.DataFrame(rows).to_csv(OUT3 / "compute.csv", index=False)
        pd.DataFrame(losses).to_csv(OUT3 / "ddpm_train_loss.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
