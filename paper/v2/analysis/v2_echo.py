"""
Post-fault alarms ("echo") on the eligible channels (amendment A5).

A detector whose score at step t depends on a window of past inputs keeps
seeing a fault after it has ended: the LSTM predicts x_t from x_{t-64..t-1}, the
causal VAE reconstructs x_{t-63..t}. Its alarms may therefore continue for up to
64 steps after the fault, when the signal is nominal again.

For every fault, the alarm indicator at lag l = 0, 1, ..., 79 after the fault's
last step is read from the stored scores. Lags at or beyond the next fault's onset
in the same stream are discarded (onsets are at least d + 64 apart, so lags 0-63
are always free of the next fault). Thresholds:
  T-step(0.01)  per-step false-alarm probability 0.01 on the clean stream;
  T-dep         k = 3 on the held-out calibration block (deployable).
Main results use the eligible channels only. The ineligible held-out channels
(flat lines, D-5) are processed for comparison, as Prof. Colagrossi asked, and
summarised separately; they are never pooled with the eligible ones.
Per cell: the alarm-probability profile p(l); the nominal rate p0 of the same
threshold on the clean stream; the expected excess alarms per fault
E = sum_{l<64} (p(l) - p0); the echo length = the first lag from which p(l)
stays within three binomial standard errors of p0 (and within 0.01 of it) for 16
consecutive lags, per channel and on the profile pooled over the channels of a
group.
Outputs results/v2/echo_cells.csv (one row per channel x detector x cell),
        results/v2/echo_profiles.npz (channel-mean profiles of selected cells),
        results/v2/echo_summary.csv (channel means with channel-bootstrap intervals)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v2_common import ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, MARGIN, OUT, RAW, blocks, k3, t_step
from v2_metrics import INJ_NAME, MODEL_NAME
from v2_stats import boot_means

LAGS = MARGIN                     # 80 lags stored after each fault
DETS = ("lstm", "vaec", "vaee")


def echo_bar(p0, den):
    """Alarm probability above which a lag counts as part of the echo: the nominal
    rate plus three binomial standard errors of the estimate at that lag, and at
    least 0.01 above nominal (a single alarm among 30 faults must not count)."""
    se = np.sqrt(p0 * (1 - p0) / np.maximum(den, 1))
    return p0 + np.maximum(0.01, 3 * se)


def echo_end(p, bar, k=16):
    """First lag from which the alarm probability stays at or below `bar` for k
    consecutive lags. A last-exceedance rule is not used: over 80 lags a few
    chance exceedances of a 3-standard-error bar are expected even without an
    echo."""
    p = np.asarray(p, float)
    bar = np.broadcast_to(np.asarray(bar, float), p.shape)
    ok = np.nan_to_num(p, nan=0.0) <= bar
    for l_ in range(len(p) - k + 1):
        if ok[l_:l_ + k].all():
            return l_
    return len(p)


def channel_echo(chan):
    z = np.load(RAW / f"{chan}.npz")
    info = json.loads((RAW / f"{chan}.json").read_text())
    meta = z["meta"]
    _, b_blk = blocks(info["n_train"])
    # next onset in the same stream (or none) -> number of uncontaminated lags
    key = [tuple(r) for r in meta[:, [0, 1, 2, 3, 4]]]
    nxt = np.full(len(meta), 10 ** 9)
    groups = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)
    for rows in groups.values():
        rows = sorted(rows, key=lambda i: meta[i, 6])
        for a, b in zip(rows[:-1], rows[1:]):
            nxt[a] = meta[b, 6]
    end = meta[:, 6] + meta[:, 3]                        # first step after the fault
    ok_lags = np.minimum(LAGS, nxt - end)                # lags < ok_lags are free
    out, prof = [], {}
    for det in DETS:
        cs = z[f"{det}_clean"].astype(np.float64)
        v = cs[np.isfinite(cs)]
        thr = {"step01": t_step(cs, 0.01), "dep": k3(z[f"{det}_train"].astype(np.float64)[b_blk:])}
        p0 = {k: float((v > t).mean()) for k, t in thr.items()}
        reg = z[f"reg_{det}"]
        for d in DURATIONS:
            sel = np.where(meta[:, 3] == d)[0]
            if len(sel) == 0:
                continue
            post = np.stack([reg[o + MARGIN + d:o + MARGIN + d + LAGS] for o in meta[sel, 9]]).astype(np.float64)
            infault = np.stack([reg[o + MARGIN:o + MARGIN + d] for o in meta[sel, 9]]).astype(np.float64)
            mask = np.arange(LAGS)[None, :] < ok_lags[sel][:, None]
            for tk, t in thr.items():
                A = np.where(np.isfinite(post), post > t, False)
                last = np.where(np.isfinite(infault[:, -8:]), infault[:, -8:] > t, False).mean(1)
                for ck in sorted({tuple(r) for r in meta[sel][:, [0, 1, 2]]}):
                    inj, mc, ai = (int(x) for x in ck)
                    f = (meta[sel, 0] == inj) & (meta[sel, 1] == mc) & (meta[sel, 2] == ai)
                    num = (A[f] & mask[f]).sum(0)
                    den = mask[f].sum(0)
                    p = np.where(den > 0, num / np.maximum(den, 1), np.nan)
                    ex = p[:64] - p0[tk]
                    e_end = echo_end(p, echo_bar(p0[tk], den))
                    alphas = ALPHAS_ADD if inj == 0 else ALPHAS_BLEND
                    out.append(dict(chan_id=chan, detector=det, thr=tk, p0=p0[tk],
                                    inj=INJ_NAME[inj], model=MODEL_NAME[mc], alpha=alphas[ai], d=d,
                                    n_faults=int(f.sum()), p_last8_in_fault=float(last[f].mean()),
                                    excess_alarms_per_fault=float(np.nansum(ex)),
                                    echo_length=int(e_end),
                                    p_lag0=p[0], p_lag16=p[16], p_lag32=p[32], p_lag48=p[48],
                                    p_lag63=p[63], p_lag70=p[70]))
                    prof[(det, tk, INJ_NAME[inj], MODEL_NAME[mc], alphas[ai], d, chan)] = (num, den, p0[tk])
    return out, prof


def main():
    ch = pd.read_csv(OUT / "channels.csv").set_index("chan_id")
    rows, prof = [], {}
    pooled = {}                           # (group, det, thr, inj, model, alpha, d) -> sums
    for c in ch.index:                    # eligible channels, and the ineligible held-out
        r, p = channel_echo(c)            # ones for comparison only (never generalised)
        rows += r
        grp = ("eligible" if ch.loc[c, "eligible"] else
               "ineligible: constant clean stream" if "E2" in str(ch.loc[c, "reasons"])
               else "ineligible: other")
        for k, (num, den, p0) in p.items():
            acc = pooled.setdefault((grp,) + k[:6], [0, 0, 0.0, 0])
            acc[0] = acc[0] + num
            acc[1] = acc[1] + den
            acc[2] += p0
            acc[3] += 1
        if ch.loc[c, "eligible"]:
            prof.update(p)
        print(f"  {c:<5} rows {len(r)}", flush=True)
    df = pd.DataFrame(rows)
    df["eligible"] = df.chan_id.map(ch.eligible)
    df["constant_clean"] = df.chan_id.map(ch.reasons.fillna("").str.contains("E2"))
    df.to_csv(OUT / "echo_cells.csv", index=False)

    # channel-mean profiles of the cells used in the figures
    keep = {}
    for det in DETS:
        for tk in ("step01", "dep"):
            for inj in ("add", "blend"):
                for model in ("step", "ramp", "spike", "noise", "learned", "learned_old"):
                    for a in ((0.5, 1.0, 2.0) if inj == "add" else (0.5, 1.0)):
                        for d in (16, 64, 256):
                            P = [v[0] / np.maximum(v[1], 1) for k, v in prof.items()
                                 if k[:6] == (det, tk, inj, model, a, d)]
                            if P:
                                keep[f"{det}|{tk}|{inj}|{model}|{a}|{d}"] = np.vstack(P)
    np.savez_compressed(OUT / "echo_profiles.npz", **keep)

    # summary: channel means and channel-bootstrap intervals of the excess alarms
    # per fault and of the echo length, per detector / injection / model / alpha / d
    summ = []
    df["group"] = np.where(df.eligible, "eligible",
                           np.where(df.constant_clean, "ineligible: constant clean stream",
                                    "ineligible: other"))
    for (grp, det, tk, inj, model, a, d), g in df.groupby(["group", "detector", "thr", "inj", "model",
                                                           "alpha", "d"]):
        for col in ("excess_alarms_per_fault", "echo_length", "p_lag0", "p_lag32", "p_lag63"):
            x = g[col].to_numpy(float)
            x = x[np.isfinite(x)]
            if len(x) < 2:
                continue
            b = boot_means(x[:, None, None])[:, 0, 0]
            summ.append(dict(group=grp, detector=det, thr=tk, inj=inj, model=model, alpha=a, d=d,
                             quantity=col,
                             mean=float(x.mean()), median=float(np.median(x)),
                             lo95=float(np.percentile(b, 2.5)), hi95=float(np.percentile(b, 97.5)),
                             n_channels=len(x), p0_mean=float(g.p0.mean())))
    # pooled over the channels of a group: the profile from all faults together
    for k, (num, den, p0s, nch) in pooled.items():
        p0 = p0s / nch
        prof_p = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        e_end = echo_end(prof_p, echo_bar(p0, den))
        grp, det, tk, inj, model, a, d = k
        for q, v in (("pooled_echo_length", int(e_end)),
                     ("pooled_excess_alarms_per_fault", float(np.nansum(prof_p[:64] - p0)))):
            summ.append(dict(group=grp, detector=det, thr=tk, inj=inj, model=model, alpha=a, d=d,
                             quantity=q, mean=v, median=np.nan, lo95=np.nan, hi95=np.nan,
                             n_channels=nch, p0_mean=p0))
    pd.DataFrame(summ).to_csv(OUT / "echo_summary.csv", index=False)
    print("wrote echo_cells.csv, echo_profiles.npz, echo_summary.csv")


if __name__ == "__main__":
    main()
