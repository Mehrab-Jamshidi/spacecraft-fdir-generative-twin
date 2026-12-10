"""
The look-back experiment of v2_echo_lookback.py with post-fault alarms compared at
the same timestamps: for every detector (LSTM with look-back 16 / 32 / 64 / 128,
AR(8) residual, limit check |x|) the scores of the faulted stream after the last
fault's end are compared with the same detector's scores on the clean stream at the
same steps (paired alarm difference and |score difference| / q99 of the clean scores).
Same channels (set H), faults, onsets, waveforms, seeds and training as v2.
The input window bounds the lag up to which the fault can change the score: look-back
for the LSTM (b - 1 after the last faulty input), 8 for AR(8), 0 for the limit check.
Outputs results/v3/echo_lookback_paired.csv, echo_lookback_paired_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from v2_campaign import campaign_channels
from v2_common import (N_REP, OUT, SEED, apply_fault, blocks, clean_stream, eligibility, load_channel,
                       onset_rng, parse_windows, sample_onsets, t_step, waveform, waveform_rng)
from v2_echo import echo_end
from v2_echo_lookback import CELLS, LOOKBACKS, POST, ar_score, fit_ar, lstm_score, train_lstm_lb

OUT3 = OUT.parent / "v3"
TOL = 1e-4


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rows = []
    for idx, row, _ in [t for t in campaign_channels() if t[2]]:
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
        base = {k: np.asarray(f(clean), np.float64) for k, f in dets.items()}
        thr = {k: t_step(v, 0.01) for k, v in base.items()}
        scale = {k: float(np.nanpercentile(v, 99)) + 1e-12 for k, v in base.items()}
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
                    s = np.asarray(f(x), np.float64)[end:end + POST]
                    s0 = base[det][end:end + POST]
                    da = (s > thr[det]).astype(int) - (s0 > thr[det]).astype(int)
                    ds = np.abs(s - s0) / scale[det]
                    big = np.where(ds > TOL)[0]
                    rows.append(dict(chan_id=row.chan_id, detector=det, model=model, alpha=alpha, d=d, rep=r,
                                     horizon=int(big.max()) if len(big) else -1,
                                     **{f"l{l_}": int(da[l_]) for l_ in range(POST)}))
        print(f"  {row.chan_id:<5} done", flush=True)
    df = pd.DataFrame(rows)
    OUT3.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT3 / "echo_lookback_paired.csv", index=False)
    lag_cols = [f"l{l_}" for l_ in range(POST)]
    summ = []
    for (det, model, alpha, d), g in df.groupby(["detector", "model", "alpha", "d"]):
        prof = g.groupby("chan_id")[lag_cols].mean().mean(0).to_numpy()
        sd = g[lag_cols].to_numpy(float).std(0)
        bar = np.maximum(0.01, 3 * sd / np.sqrt(len(g)))
        summ.append(dict(detector=det, model=model, alpha=alpha, d=d, n_channels=g.chan_id.nunique(),
                         n_faults=len(g), paired_tail=int(echo_end(prof, bar)),
                         paired_excess=float(prof.sum()), max_horizon=int(g.horizon.max()),
                         **{f"p_l{l_}": float(prof[l_]) for l_ in (0, 8, 16, 32, 48, 63, 64, 96, 127, 128)}))
    s = pd.DataFrame(summ)
    s.to_csv(OUT3 / "echo_lookback_paired_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s[(s.alpha == 1.0) & (s.d == 64)][["detector", "model", "paired_tail", "paired_excess",
                                              "max_horizon", "p_l0", "p_l16", "p_l32", "p_l63", "p_l64"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
