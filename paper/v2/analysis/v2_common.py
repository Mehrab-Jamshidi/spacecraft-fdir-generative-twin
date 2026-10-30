"""
Shared definitions for the v2 analysis (notes/protocol_v2_2026-10-02.md).

Everything that the campaign, the metric computation and the validation must agree
on lives here: data loading, the channel-eligibility rule, the chronological
fit / early-stopping / calibration split, the two detectors and their scores, the
thresholds, and the fault waveforms for both injection types.

Detector ARCHITECTURES are imported unchanged from the paper's code
(wp3_envelope_extended.LSTMPredictor and .VAE). What changes relative to the paper:
  * data are split into fit 70 % / early stopping 10 % / calibration 20 %
    (the paper fitted on 90 %, early-stopped on 10 % and set the threshold
    in-sample on the fitted data);
  * early stopping restores the weights of the best validation epoch (the paper
    kept the model of the epoch at which patience ran out, 20 epochs later);
  * the VAE score at step t is the reconstruction error of the window ending at
    t (causal, stride 1); the paper max-pooled stride-16 window errors onto all
    covered steps, so every score used 48-63 future steps;
  * injection is additive (primary) as well as the paper's blend (secondary).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from _paths import DATA_ROOT, LABELS, REPO  # noqa: F401
from wp3_envelope_extended import (VAE, LSTMPredictor, longest_nominal_segment,
                                   parse_windows)

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "v2"
RAW = OUT / "raw"

# ---------------------------------------------------------------- constants
SEED = 42
LOOKBACK = 64                       # LSTM input length
WINDOW = 64                         # VAE window
VAE_TRAIN_STEP = 16                 # stride of VAE training windows
BATCH, EPOCHS, LR, PATIENCE = 64, 100, 1e-3, 20
FIT_FRAC, ES_FRAC = 0.70, 0.10      # calibration = last 20 %

ALPHAS_ADD = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
ALPHAS_BLEND = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
DURATIONS = [16, 32, 64, 128, 256]
N_INJ, N_REP = 3, 10
BUFFER, MIN_GAP = 80, 64            # onset buffer to stream ends; extra gap between onsets
MARGIN = 80                         # stored score margin before onset and after fault end
POSTFAULT = 64                      # post-fault window inside the LSTM look-back
PARAMETRIC = ("step", "ramp", "spike", "noise")
MODEL_CODE = {"step": 0, "ramp": 1, "spike": 2, "noise": 3, "learned": 4}
INJ_CODE = {"add": 0, "blend": 1}
DETECTORS = ("lstm", "vaec", "vaeold")   # vaeold = paper's non-causal VAE score (diagnostic)
SCALE = 3.0
PI_REF = 0.059                      # benchmark median anomalous fraction (prevalence reference)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def labels_table() -> pd.DataFrame:
    """Label file with P-2 de-duplicated (first occurrence kept), plus the stable
    row index used for seeding (identical to the paper's `idx`)."""
    lab = pd.read_csv(LABELS)
    lab = lab.drop_duplicates("chan_id", keep="first")
    return lab


def split_table() -> pd.DataFrame:
    return pd.read_csv(REPO / "data" / "clean_split_assignment.csv")


def load_channel(chan: str):
    """(train, test) column 0, z-scored with the training split's mean/sd
    (sd < 1e-9 -> 1, as in the paper)."""
    tr = np.load(DATA_ROOT / "train" / f"{chan}.npy")[:, 0].astype(np.float64)
    te = np.load(DATA_ROOT / "test" / f"{chan}.npy")[:, 0].astype(np.float64)
    mu, sd = tr.mean(), tr.std()
    if sd < 1e-9:
        sd = 1.0
    return ((tr - mu) / sd).astype(np.float32), ((te - mu) / sd).astype(np.float32)


def clean_stream(test: np.ndarray, seqs) -> tuple[int, int]:
    """Longest contiguous nominal segment of the test split (paper's rule)."""
    return longest_nominal_segment(test, seqs)


def eligibility(train: np.ndarray, clean: np.ndarray) -> dict:
    """Protocol rules E1-E3. Uses nominal data only."""
    n_train_unique = int(len(np.unique(train)))
    n_clean_unique = int(len(np.unique(np.round(clean, 9))))
    outside = float(((clean < train.min() - 1e-9) | (clean > train.max() + 1e-9)).mean())
    e1, e2, e3 = n_train_unique >= 2, n_clean_unique >= 2, outside < 0.5
    reasons = [r for r, ok in (("E1 constant training split", e1),
                               ("E2 constant clean stream", e2),
                               ("E3 clean stream outside training range", e3)) if not ok]
    return dict(train_unique=n_train_unique, clean_unique=n_clean_unique,
                outside_train_range=outside, eligible=e1 and e2 and e3,
                reasons="; ".join(reasons))


def blocks(n_train: int) -> tuple[int, int]:
    """Chronological block boundaries of the training split:
    fit [0, a), early stop [a, b), calibration [b, n)."""
    a = int(round(FIT_FRAC * n_train))
    b = int(round((FIT_FRAC + ES_FRAC) * n_train))
    return a, b


# ---------------------------------------------------------------- LSTM
def lstm_xy(sig: np.ndarray):
    """X[i] = sig[i:i+64], y[i] = sig[i+64]; the target step of row i is i+64."""
    W = sliding_window_view(sig, LOOKBACK + 1)
    return W[:, :LOOKBACK], W[:, LOOKBACK:LOOKBACK + 1]


def _predict_lstm(m, X: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk], dtype=np.float32))
            out.append(m(xb.unsqueeze(-1).to(DEVICE)).squeeze(-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


def train_lstm(train: np.ndarray):
    """Fit on targets in the fit block, early-stop on targets in the early-stopping
    block, restore the best-validation weights. Returns (model, info)."""
    a, b = blocks(len(train))
    X, y = lstm_xy(train)                      # row i predicts step i + 64
    tgt = np.arange(LOOKBACK, len(train))
    fit, es = tgt < a, (tgt >= a) & (tgt < b)
    Xf, yf = torch.from_numpy(X[fit].copy()), torch.from_numpy(y[fit].copy())
    Xv, yv = torch.from_numpy(X[es].copy()), torch.from_numpy(y[es].copy())
    trl = DataLoader(TensorDataset(Xf, yf), batch_size=BATCH, shuffle=True)
    m = LSTMPredictor().to(DEVICE)
    opt = optim.Adam(m.parameters(), lr=LR)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    best, pc, best_state, best_ep, ep = float("inf"), 0, None, -1, 0
    for ep in range(EPOCHS):
        m.train()
        for Xb, yb in trl:
            Xb, yb = Xb.unsqueeze(-1).to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            nn.functional.mse_loss(m(Xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            pv = _predict_lstm(m, Xv.numpy())
        vl = float(np.mean((pv - yv.numpy()[:, 0]) ** 2))
        sch.step(vl)
        if vl < best - 1e-6:
            best, pc, best_ep = vl, 0, ep
            best_state = copy.deepcopy(m.state_dict())
        else:
            pc += 1
            if pc >= PATIENCE:
                break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    # skill diagnostics on the early-stopping block: model MSE against the
    # variance of the target and against a persistence predictor (x_t = x_{t-1})
    yv_np = yv.numpy()[:, 0]
    pv = _predict_lstm(m, Xv.numpy())
    persist = Xv.numpy()[:, -1]
    return m, dict(epochs_run=ep + 1, best_epoch=best_ep + 1, best_es_loss=best,
                   n_fit=int(fit.sum()), n_es=int(es.sum()),
                   es_mse=float(np.mean((pv - yv_np) ** 2)),
                   es_var=float(np.var(yv_np)),
                   es_persistence_mse=float(np.mean((persist - yv_np) ** 2)))


def lstm_scores(m, sig: np.ndarray) -> np.ndarray:
    """Squared one-step prediction error at every step t >= 64 (NaN before)."""
    s = np.full(len(sig), np.nan, np.float32)
    if len(sig) > LOOKBACK:
        X, y = lstm_xy(sig)
        s[LOOKBACK:] = (_predict_lstm(m, X) - y[:, 0]) ** 2
    return s


def lstm_scores_at(m, sig: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    """Scores only at the requested steps (t >= 64), from one stream."""
    W = sliding_window_view(sig, LOOKBACK + 1)
    rows = W[t_idx - LOOKBACK]
    return (_predict_lstm(m, rows[:, :LOOKBACK]) - rows[:, LOOKBACK]) ** 2


# ---------------------------------------------------------------- VAE
def _vae_err(m, W: np.ndarray, chunk: int = 16384) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(W), chunk):
            x = torch.from_numpy(np.ascontiguousarray(W[i:i + chunk], dtype=np.float32)).to(DEVICE)
            mu, _ = m.encode(x)
            out.append(((m.decode(mu) - x) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


def train_vae(train: np.ndarray):
    """Training windows (stride 16) lie entirely in the fit block; the
    early-stopping loss uses the windows ENDING in the early-stopping block
    (stride 1). Best-validation weights are restored."""
    a, b = blocks(len(train))
    starts = np.arange(0, a - WINDOW + 1, VAE_TRAIN_STEP)
    Wf = np.stack([train[s:s + WINDOW] for s in starts]).astype(np.float32)
    Wall = sliding_window_view(train, WINDOW)          # window j ends at j + 63
    ends = np.arange(WINDOW - 1, len(train))
    Wv = Wall[(ends >= a) & (ends < b)].astype(np.float32)
    trl = DataLoader(TensorDataset(torch.from_numpy(Wf)), batch_size=BATCH, shuffle=True)
    m = VAE().to(DEVICE)
    opt = optim.Adam(m.parameters(), lr=LR)
    xv = torch.from_numpy(np.ascontiguousarray(Wv)).to(DEVICE)
    best, pc, best_state, best_ep, ep = float("inf"), 0, None, -1, 0
    for ep in range(EPOCHS):
        m.train()
        for (xb,) in trl:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            xh, mu, lv = m(xb)
            loss = (nn.functional.mse_loss(xh, xb)
                    - 0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp()))
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            xh, mu, lv = m(xv)
            vl = (nn.functional.mse_loss(xh, xv)
                  - 0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())).item()
        if vl < best - 1e-6:
            best, pc, best_ep = vl, 0, ep
            best_state = copy.deepcopy(m.state_dict())
        else:
            pc += 1
            if pc >= PATIENCE:
                break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    # collapse diagnostics on the early-stopping windows: reconstruction error of
    # the latent mean against (i) predicting the training mean (0 in z-units) and
    # (ii) predicting each window's own mean; and the KL term per latent dimension
    with torch.no_grad():
        mu, lv = m.encode(xv)
        rec = float(((m.decode(mu) - xv) ** 2).mean().item())
        kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).mean(0).cpu().numpy()
    Wv64 = Wv.astype(np.float64)
    return m, dict(epochs_run=ep + 1, best_epoch=best_ep + 1, best_es_loss=best,
                   n_fit=len(Wf), n_es=len(Wv), es_recon_mse=rec,
                   es_mse_zero=float(np.mean(Wv64 ** 2)),
                   es_mse_window_mean=float(np.mean((Wv64 - Wv64.mean(1, keepdims=True)) ** 2)),
                   kl_per_dim=[round(float(k), 5) for k in kl],
                   active_dims=int((kl > 0.01).sum()))


def vae_scores_causal(m, sig: np.ndarray) -> np.ndarray:
    """Reconstruction error of the window ENDING at t, for t >= 63 (NaN before)."""
    s = np.full(len(sig), np.nan, np.float32)
    if len(sig) >= WINDOW:
        s[WINDOW - 1:] = _vae_err(m, sliding_window_view(sig, WINDOW))
    return s


def vae_scores_causal_at(m, sig: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    W = sliding_window_view(sig, WINDOW)
    return _vae_err(m, W[t_idx - (WINDOW - 1)])


def vae_scores_old(m, sig: np.ndarray) -> np.ndarray:
    """The paper's score (wp3_envelope_extended.vae_scores), kept ONLY as a
    diagnostic: stride-16 windows from the stream start, error max-pooled onto
    every covered step; uncovered tail steps get 0."""
    out = np.zeros(len(sig), np.float32)
    if len(sig) < WINDOW:
        return out
    starts = np.arange(0, len(sig) - WINDOW + 1, VAE_TRAIN_STEP)
    e = _vae_err(m, np.stack([sig[s:s + WINDOW] for s in starts]))
    for s, v in zip(starts, e):
        np.maximum(out[s:s + WINDOW], v, out=out[s:s + WINDOW])
    return out


# ---------------------------------------------------------------- thresholds
def k3(scores: np.ndarray) -> float:
    v = scores[np.isfinite(scores)]
    return float(v.mean() + 3.0 * v.std())


def window_max(scores: np.ndarray, w: int) -> np.ndarray:
    """Maximum of every sliding w-step window over the defined part of the scores."""
    v = scores[np.isfinite(scores)]
    if len(v) < w:
        return np.empty(0, np.float32)
    return sliding_window_view(v, w).max(axis=1)


def t_op(clean_scores: np.ndarray, L: int, p0: float) -> float:
    """Threshold at which a nominal (L+1)-step window contains an alarm
    (score > threshold) with probability p0."""
    wm = window_max(clean_scores, L + 1)
    return float(np.quantile(wm, 1.0 - p0, method="higher"))


def t_step(clean_scores: np.ndarray, p: float) -> float:
    v = clean_scores[np.isfinite(clean_scores)]
    return float(np.quantile(v, 1.0 - p, method="higher"))


# ---------------------------------------------------------------- injection
def sample_onsets(n: int, d: int, rng) -> list[int] | None:
    """Three onsets in [80, n - d - 80), successive onsets >= d + 64 apart, so
    fault + post-fault regions never overlap and every stored region
    [tau - 80, tau + d + 80) lies inside the stream."""
    lo, hi = BUFFER, n - d - BUFFER
    if hi - lo <= 2 * (d + MIN_GAP):
        return None
    for _ in range(5000):
        p = np.sort(rng.integers(lo, hi, size=N_INJ))
        if np.all(np.diff(p) >= d + MIN_GAP):
            return [int(v) for v in p]
    return None


def generator_segment(pool: np.ndarray, d: int, rng) -> np.ndarray:
    """As the paper's build_synth_segment: tanh-space window x3, concatenated
    from several windows when d > 64."""
    scaled = pool * SCALE
    if d <= scaled.shape[1]:
        return scaled[rng.integers(len(scaled)), :d].astype(np.float32).copy()
    k = (d + scaled.shape[1] - 1) // scaled.shape[1]
    idx = rng.integers(0, len(scaled), size=k)
    return np.concatenate([scaled[i] for i in idx])[:d].astype(np.float32)


def waveform(model: str, d: int, rng, pool: np.ndarray | None = None) -> np.ndarray:
    """The fault waveform g of one fault, at unit severity, in z-units.
    Parametric waveforms are identical to the paper's parametric_segment()."""
    if model == "learned":
        return generator_segment(pool, d, rng)
    t = np.arange(d, dtype=np.float32)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if model == "step":
        return np.full(d, sign * SCALE, dtype=np.float32)
    if model == "ramp":
        return (sign * SCALE * (t + 1) / d).astype(np.float32)
    if model == "spike":
        g = np.zeros(d, dtype=np.float32)
        for p in rng.choice(d, size=max(1, d // 16), replace=False):
            g[p] = sign * SCALE
        return g
    if model == "noise":
        return (rng.standard_normal(d) * SCALE).astype(np.float32)
    raise ValueError(model)


def apply_fault(x: np.ndarray, tau: int, g: np.ndarray, alpha: float, inj: str,
                model: str) -> None:
    """In place. Additive: x + alpha * w with w = g for parametric models and
    w = g - g[0] for the learned model (its absolute level belongs to another
    channel). Blend (the paper's model): (1 - alpha) x + alpha g."""
    d = len(g)
    seg = x[tau:tau + d]
    if inj == "add":
        w = g - g[0] if model == "learned" else g
        x[tau:tau + d] = seg + alpha * w
    elif inj == "blend":
        x[tau:tau + d] = seg * (1.0 - alpha) + alpha * g
    else:
        raise ValueError(inj)


def onset_rng(chan_num: int, d: int, rep: int):
    return np.random.default_rng([SEED, chan_num, d, rep, 1])


def waveform_rng(chan_num: int, model: str, d: int, rep: int, k: int):
    return np.random.default_rng([SEED, chan_num, MODEL_CODE[model], d, rep, k, 2])


def channel_class(label_class: str) -> str:
    s = str(label_class)
    return "contextual" if ("contextual" in s and "point" not in s) else "point"


def learned_pool(label_class: str, pool_pt: np.ndarray, pool_cx: np.ndarray) -> np.ndarray:
    """Same rule as the paper: contextual pool for contextual channels, point pool
    for point channels, both for mixed."""
    s = str(label_class)
    has_cx, has_pt = "contextual" in s, "point" in s
    if has_cx and has_pt:
        return np.vstack([pool_pt, pool_cx])
    return pool_cx if has_cx else pool_pt
