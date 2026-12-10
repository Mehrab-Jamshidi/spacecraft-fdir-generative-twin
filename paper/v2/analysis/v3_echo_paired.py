"""
Post-fault alarms compared with the nominal scores at the same timestamps.

v2_echo.py compared the post-fault alarm rate with the clean stream's overall
alarm rate. Where nominal alarms cluster in time, as on the flat channels, that
counts alarms the fault did not cause. Here every stored injected-stream score at
lag l = 0..79 after a fault's last step is compared with the clean-stream score at
the same step:
  dscore(l) = (s_inj - s_clean) / q99(clean scores)
  dalarm(l) = 1[s_inj > thr] - 1[s_clean > thr],   thr = T-step(0.01) of the clean stream.
The LSTM score at t uses x_{t-64..t-1} and x_t, the causal VAE score x_{t-63..t}, so
the last faulty step tau + d - 1 can change the score only up to lag 63 (LSTM) or
62 (VAE): beyond, dscore must be zero up to floating-point noise, which is checked.

Per channel x detector x cell: the paired excess alarms per fault (sum over lags of
the mean dalarm), the paired tail (first lag from which the mean dalarm stays at or
below max(0.01, 3 standard errors) for 16 lags, as v2_echo.echo_end), the influence
horizon (last lag at which any fault's |dscore| exceeds 1e-4), and, for comparison,
the unpaired excess of v2_echo (alarm rate minus the clean stream's overall rate).
Outputs results/v3/echo_paired_cells.csv, echo_paired_profiles.npz, echo_paired_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, MARGIN, OUT, RAW, t_step
from v2_echo import echo_end
from v2_metrics import INJ_NAME, MODEL_NAME
from v2_stats import boot_means

OUT3 = OUT.parent / "v3"
LAGS, DETS, TOL = MARGIN, ("lstm", "vaec", "vaee"), 1e-4
KEEP = {("add", m, a, d) for m in ("step", "noise", "spike") for a in (0.5, 1.0, 2.0)
        for d in (16, 64, 256)}
POOL_MODELS = ("step", "ramp", "spike", "noise")


def free_lags(meta):
    """Number of lags after each fault that precede the next fault of its stream."""
    nxt = np.full(len(meta), 10 ** 9)
    groups = {}
    for i, k in enumerate(map(tuple, meta[:, :5])):
        groups.setdefault(k, []).append(i)
    for rows in groups.values():
        rows = sorted(rows, key=lambda i: meta[i, 6])
        for a, b in zip(rows[:-1], rows[1:]):
            nxt[a] = meta[b, 6]
    return np.minimum(LAGS, nxt - (meta[:, 6] + meta[:, 3]))


def channel(chan):
    z = np.load(RAW / f"{chan}.npz")
    meta = z["meta"]
    ok_lags = free_lags(meta)
    rows, prof, pool = [], {}, {}
    for det in DETS:
        cs = z[f"{det}_clean"].astype(np.float64)
        thr = t_step(cs, 0.01)
        p0 = float((cs[np.isfinite(cs)] > thr).mean())
        scale = float(np.nanpercentile(cs, 99)) + 1e-12
        reg = z[f"reg_{det}"]
        for d in DURATIONS:
            sel = np.where(meta[:, 3] == d)[0]
            if len(sel) == 0:
                continue
            end = meta[sel, 6] + d
            post = np.stack([reg[o + MARGIN + d:o + MARGIN + d + LAGS] for o in meta[sel, 9]]).astype(np.float64)
            ref = np.stack([cs[e:e + LAGS] for e in end])
            valid = (np.arange(LAGS)[None, :] < ok_lags[sel][:, None]) & np.isfinite(post) & np.isfinite(ref)
            da = np.where(valid, (post > thr).astype(int) - (ref > thr).astype(int), 0)
            ai_inj = np.where(valid, post > thr, False)
            ds = np.where(valid, np.abs(post - ref) / scale, 0.0)
            for ck in sorted({tuple(r) for r in meta[sel][:, [0, 1, 2]]}):
                inj, mc, ai = (int(x) for x in ck)
                f = (meta[sel, 0] == inj) & (meta[sel, 1] == mc) & (meta[sel, 2] == ai)
                n = valid[f].sum(0)
                mean_da = np.where(n > 0, da[f].sum(0) / np.maximum(n, 1), np.nan)
                sd = np.sqrt(np.maximum(np.where(n > 1, (da[f] ** 2).sum(0) / np.maximum(n, 1)
                                                 - mean_da ** 2, 0), 0))
                bar = np.maximum(0.01, 3 * sd / np.sqrt(np.maximum(n, 1)))
                big = (ds[f] > TOL).any(0)
                horizon = int(np.max(np.where(big)[0])) if big.any() else -1
                unpaired = float(np.nansum(np.where(n > 0, ai_inj[f].sum(0) / np.maximum(n, 1), np.nan)[:64] - p0))
                alphas = ALPHAS_ADD if inj == 0 else ALPHAS_BLEND
                rows.append(dict(chan_id=chan, detector=det, inj=INJ_NAME[inj], model=MODEL_NAME[mc],
                                 alpha=alphas[ai], d=d, n_faults=int(f.sum()), p0=p0,
                                 paired_excess=float(np.nansum(mean_da)),
                                 paired_tail=int(echo_end(mean_da, bar)),
                                 influence_horizon=horizon,
                                 max_dscore_after_window=float(ds[f][:, 64:].max()) if LAGS > 64 else np.nan,
                                 unpaired_excess=unpaired))
                k = (INJ_NAME[inj], MODEL_NAME[mc], alphas[ai], d)
                if k in KEEP:
                    prof[(det,) + k] = (mean_da, np.where(n > 0, ds[f].sum(0) / np.maximum(n, 1), np.nan))
                if inj == 0 and MODEL_NAME[mc] in POOL_MODELS:
                    # sums for profiles pooled over channels; flips = alarm changes
                    # while the score itself is unchanged (|dscore| <= TOL)
                    flips = (da[f] != 0) & (ds[f] <= TOL)
                    pool[(det,) + k] = (da[f].sum(0), (da[f] ** 2).sum(0), n,
                                        ai_inj[f].sum(0), p0 * n,
                                        int(flips.sum()), int((da[f] != 0).sum()))
    return rows, prof, pool


def main():
    ch = pd.read_csv(OUT / "channels.csv").set_index("chan_id")
    grp = pd.Series(np.where(ch.eligible, "eligible",
                             np.where(ch.reasons.fillna("").str.contains("E2"),
                                      "ineligible: constant clean stream", "ineligible: other")),
                    index=ch.index)
    rows, prof, pooled = [], {}, {}
    for c in ch.index:
        r, p, pl = channel(c)
        rows += r
        for k, v in p.items():
            prof[(grp[c],) + k + (c,)] = v
        for k, v in pl.items():
            acc = pooled.setdefault((grp[c],) + k, [0] * 7)
            for i_, x in enumerate(v):
                acc[i_] = acc[i_] + x
    df = pd.DataFrame(rows)
    df["group"] = df.chan_id.map(grp)
    OUT3.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT3 / "echo_paired_cells.csv", index=False)
    keep = {}
    for key in {k[:6] for k in prof}:
        P = [v for k, v in prof.items() if k[:6] == key]
        tag = "|".join(str(x) for x in key)
        keep[f"{tag}|dalarm"] = np.vstack([p[0] for p in P])
        keep[f"{tag}|dscore"] = np.vstack([p[1] for p in P])
    np.savez_compressed(OUT3 / "echo_paired_profiles.npz", **keep)
    summ = []
    for (g, det, inj, model, a, d), s in df.groupby(["group", "detector", "inj", "model", "alpha", "d"]):
        for col in ("paired_excess", "paired_tail", "unpaired_excess", "influence_horizon"):
            x = s[col].to_numpy(float)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                continue
            b = boot_means(x[:, None, None])[:, 0, 0] if len(x) > 1 else np.array([x[0]])
            summ.append(dict(group=g, detector=det, inj=inj, model=model, alpha=a, d=d, quantity=col,
                             mean=float(x.mean()), median=float(np.median(x)), max=float(x.max()),
                             lo95=float(np.percentile(b, 2.5)), hi95=float(np.percentile(b, 97.5)),
                             n_channels=len(x)))
    # profiles pooled over the channels of a group (as the published tail lengths):
    # paired, and unpaired against the clean stream's overall alarm rate
    for (g, det, inj, model, a, d), (sda, sda2, n, sinj, sp0, nflip, nchg) in pooled.items():
        m = np.where(n > 0, sda / np.maximum(n, 1), np.nan)
        sd = np.sqrt(np.maximum(np.where(n > 0, sda2 / np.maximum(n, 1), 0) - m ** 2, 0))
        bar = np.maximum(0.01, 3 * sd / np.sqrt(np.maximum(n, 1)))
        pr = np.where(n > 0, sinj / np.maximum(n, 1), np.nan)
        p0 = np.where(n > 0, sp0 / np.maximum(n, 1), np.nan)
        se0 = np.sqrt(p0 * (1 - p0) / np.maximum(n, 1))
        for q, v in (("pooled_paired_tail", echo_end(m, bar)),
                     ("pooled_paired_excess", float(np.nansum(m))),
                     ("pooled_paired_excess_beyond_lag63", float(np.nansum(m[64:]))),
                     ("pooled_unpaired_tail", echo_end(pr, p0 + np.maximum(0.01, 3 * se0))),
                     ("pooled_unpaired_excess", float(np.nansum((pr - p0)[:64]))),
                     ("share_alarm_changes_without_score_change", nflip / max(nchg, 1))):
            summ.append(dict(group=g, detector=det, inj=inj, model=model, alpha=a, d=d, quantity=q,
                             mean=float(v), median=np.nan, max=np.nan, lo95=np.nan, hi95=np.nan,
                             n_channels=np.nan))
    pd.DataFrame(summ).to_csv(OUT3 / "echo_paired_summary.csv", index=False)
    s = pd.DataFrame(summ)
    pd.set_option("display.width", 220)
    q = s[(s.inj == "add") & (s.model == "step") & (s.alpha == 1.0) & (s.d == 64)]
    print(q[["group", "detector", "quantity", "mean", "median", "max", "lo95", "hi95", "n_channels"]]
          .round(3).to_string(index=False))
    print(s[(s.quantity.str.startswith("pooled") | s.quantity.str.startswith("share"))
            & (s.model == "step") & (s.d == 64) & s.alpha.isin([0.1, 1.0, 3.0])]
          [["group", "detector", "alpha", "quantity", "mean"]].round(3).to_string(index=False))
    print("largest |dscore| beyond lag 63, any channel/detector/cell:",
          f"{df.max_dscore_after_window.max():.2e}")
    print("largest influence horizon by detector:", df.groupby("detector").influence_horizon.max().to_dict())


if __name__ == "__main__":
    main()
