"""
Mechanism of the post-fault echo (amendment A5): does the length of the alarm
tail after a fault scale with the detector's memory?

On the eligible held-out channels (set H), the same additive faults as the main
campaign (same onsets and waveforms: v2_common.onset_rng / waveform_rng) are
scored by detectors that differ only in how far back they look:
  lstm16, lstm32, lstm64, lstm128   the paper's LSTM (2 x 64 units) with look-back
                                    16 / 32 / 64 / 128, trained exactly as in v2
                                    (fit / early-stop blocks, best weights restored)
  ar8      one-step residual of an AR(8) model fitted on the fit block (memory 8)
  limit    |z_t|, the amplitude limit check (no memory)
Each score is thresholded at T-step(0.01) of its own clean-stream values. For
every fault the alarm indicator at lags 0-159 after the fault's last step is
recorded (only the last fault of each stream, so no later fault interferes).
Faults: step and noise; alpha in {0.5, 1, 2} at d = 64, and alpha = 1 at
d = 16 and 256; 10 replicates x 1 fault (the last of three).
Outputs results/v2/echo_lookback_profiles.csv, echo_lookback_summary.csv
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

from v2_campaign import campaign_channels
from v2_echo import echo_end
from v2_common import (BATCH, DEVICE, EPOCHS, LR, N_REP, OUT, PATIENCE, SEED, LSTMPredictor,
                       apply_fault, blocks, clean_stream, eligibility, load_channel,
                       onset_rng, parse_windows, sample_onsets, t_step, waveform, waveform_rng)

LOOKBACKS = (16, 32, 64, 128)
POST = 160
CELLS = [("step", 0.5, 64), ("step", 1.0, 64), ("step", 2.0, 64), ("step", 1.0, 16),
         ("step", 1.0, 256), ("noise", 0.5, 64), ("noise", 1.0, 64), ("noise", 2.0, 64),
         ("noise", 1.0, 16), ("noise", 1.0, 256)]


def predict(m, X, chunk=8192):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk], dtype=np.float32))
            out.append(m(xb.unsqueeze(-1).to(DEVICE)).squeeze(-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


def train_lstm_lb(train, lb):
    """v2_common.train_lstm with look-back lb."""
    a, b = blocks(len(train))
    W = sliding_window_view(train, lb + 1)
    X, y = W[:, :lb], W[:, lb:lb + 1]
    tgt = np.arange(lb, len(train))
    fit, es = tgt < a, (tgt >= a) & (tgt < b)
    trl = DataLoader(TensorDataset(torch.from_numpy(X[fit].copy()), torch.from_numpy(y[fit].copy())),
                     batch_size=BATCH, shuffle=True)
    Xv, yv = X[es].copy(), y[es][:, 0].copy()
    m = LSTMPredictor().to(DEVICE)
    opt = optim.Adam(m.parameters(), lr=LR)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    best, pc, best_state = float("inf"), 0, None
    for _ in range(EPOCHS):
        m.train()
        for Xb, yb in trl:
            opt.zero_grad()
            nn.functional.mse_loss(m(Xb.unsqueeze(-1).to(DEVICE)), yb.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        vl = float(np.mean((predict(m, Xv) - yv) ** 2))
        sch.step(vl)
        if vl < best - 1e-6:
            best, pc, best_state = vl, 0, copy.deepcopy(m.state_dict())
        else:
            pc += 1
            if pc >= PATIENCE:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m


def lstm_score(m, sig, lb):
    s = np.full(len(sig), np.nan)
    W = sliding_window_view(sig, lb + 1)
    s[lb:] = (predict(m, W[:, :lb]) - W[:, lb]) ** 2
    return s


def fit_ar(sig, p=8):
    X = np.stack([sig[i:len(sig) - p + i] for i in range(p)], axis=1)
    coef, *_ = np.linalg.lstsq(X, sig[p:], rcond=None)
    return coef


def ar_score(coef, sig, p=8):
    s = np.full(len(sig), np.nan)
    W = sliding_window_view(sig.astype(np.float64), p + 1)
    s[p:] = (W[:, p] - W[:, :p] @ coef) ** 2
    return s


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    todo = [t for t in campaign_channels() if t[2]]           # held-out channels
    rows = []
    for idx, row, _ in todo:
        train, test = load_channel(row.chan_id)
        a0, b0 = clean_stream(test, parse_windows(row.anomaly_sequences))
        clean = test[a0:b0].copy()
        if not eligibility(train, clean)["eligible"]:
            continue
        a, _ = blocks(len(train))
        dets = {}
        for lb in LOOKBACKS:
            torch.manual_seed(SEED + idx)
            np.random.seed(SEED + idx)
            m = train_lstm_lb(train, lb)
            dets[f"lstm{lb}"] = (lambda s, m=m, lb=lb: lstm_score(m, s, lb))
        coef = fit_ar(train[:a].astype(np.float64))
        dets["ar8"] = lambda s: ar_score(coef, s)
        dets["limit"] = lambda s: np.abs(s.astype(np.float64))
        thr = {k: t_step(f(clean), 0.01) for k, f in dets.items()}
        for model, alpha, d in CELLS:
            for r in range(N_REP):
                taus = sample_onsets(len(clean), d, onset_rng(idx, d, r))
                if taus is None or taus[-1] + d + POST > len(clean):
                    continue
                x = clean.copy()
                for k, tau in enumerate(taus):
                    g = waveform(model, d, waveform_rng(idx, model, d, r, k), None)
                    apply_fault(x, tau, g, alpha, "add", model)
                end = taus[-1] + d
                for det, f in dets.items():
                    s = f(x)
                    alarm = s[end:end + POST] > thr[det]
                    infault = s[taus[-1]:end] > thr[det]
                    rows.append(dict(chan_id=row.chan_id, detector=det, model=model, alpha=alpha, d=d,
                                     rep=r, in_fault_rate=float(np.nanmean(infault)),
                                     **{f"l{l_}": int(alarm[l_]) for l_ in range(POST)}))
        print(f"  {row.chan_id:<5} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "echo_lookback_profiles.csv", index=False)
    summarise(df)


def summarise(df):
    """Channel-mean alarm profile after the fault, the lag at which it returns to the
    nominal level (v2_echo.echo_end) and the excess alarms per fault."""
    lag_cols = [f"l{l_}" for l_ in range(POST)]
    summ = []
    for (det, model, alpha, d), g in df.groupby(["detector", "model", "alpha", "d"]):
        per_ch = g.groupby("chan_id")[lag_cols].mean()          # channel profiles
        prof = per_ch.mean(0).to_numpy()                        # channel-mean profile
        bar = 0.01 + max(0.01, 3 * np.sqrt(0.01 * 0.99 / len(g)))
        e_end = echo_end(prof, bar)
        summ.append(dict(detector=det, model=model, alpha=alpha, d=d, n_channels=len(per_ch),
                         echo_length=int(e_end), n_faults=len(g),
                         excess_alarms=float(np.sum(prof[:POST] - 0.01)),
                         in_fault_rate=float(g.in_fault_rate.mean()),
                         **{f"p_l{l_}": float(prof[l_]) for l_ in (0, 4, 8, 12, 16, 24, 32, 48, 63, 64,
                                                                    80, 96, 112, 127, 128, 144)}))
    pd.DataFrame(summ).to_csv(OUT / "echo_lookback_summary.csv", index=False)
    pd.set_option("display.width", 250)
    s = pd.DataFrame(summ)
    print(s[(s.alpha == 1.0) & (s.d == 64)][["detector", "model", "echo_length", "excess_alarms",
                                              "in_fault_rate", "p_l0", "p_l16", "p_l48", "p_l63",
                                              "p_l64", "p_l96", "p_l127", "p_l128"]].round(3).to_string())


if __name__ == "__main__":
    import sys
    if "--summary-only" in sys.argv:              # recompute the summary from the stored profiles
        summarise(pd.read_csv(OUT / "echo_lookback_profiles.csv"))
    else:
        main()
