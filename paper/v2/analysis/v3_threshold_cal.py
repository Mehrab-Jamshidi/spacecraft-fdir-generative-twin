"""
Operating-point threshold set on separate nominal data.

The main results read the probability of detection at T-op(L, P0), the (1 - P0)
quantile of the maximum score over all (L + 1)-step windows of the clean stream,
the nominal stream into which the faults are injected. That fixes the false-call
probability of the evaluation exactly, but uses the evaluation stream's nominal
scores. An operational threshold has to be set beforehand. Here the same quantile
rule is applied to two nominal sets that are not evaluated:
  cal   the calibration block (last 20 % of the training split), held out from
        fitting and early stopping, recorded before the test period;
  rest  the other unlabelled steps of the test split: the clean stream and the 64
        steps after every labelled anomaly (still inside the detector's input
        window) excluded, windows taken within contiguous runs only.
For each eligible channel and causal detector: the threshold, its achieved
false-call probability on the clean stream, and the detection within L steps of
every stored additive fault at that threshold; then the channel-mean envelope and
contours exactly as v2_envelope. Channels whose calibration block is nearly
constant (amendment A7) are left out of 'cal'; a source needs at least 200
windows for P0 = 0.05 and 500 for P0 = 0.01.
Outputs results/v3/thrcal_channels.csv, thrcal_cells.csv.gz, thrcal_contours.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from v2_common import ALPHAS_ADD, DURATIONS, MARGIN, OUT, RAW, blocks, t_op
from v2_envelope import channel_sets
from v2_metrics import MODEL_NAME, window_hit_rate
from v2_stats import boot_means, contour_summary, surface

OUT3 = OUT.parent / "v3"
DETS, LS, P0S, SRCS = ("lstm", "vaec", "vaee"), (5, 10, 20), (0.05, 0.01), ("op", "cal", "rest")
GUARD, MIN_WIN = 64, {0.05: 200, 0.01: 500}


def runs_window_max(scores, ok, w):
    """Maxima of all w-step windows lying inside contiguous runs of `ok` steps."""
    out, i, n = [], 0, len(scores)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        if j - i >= w:
            out.append(sliding_window_view(scores[i:j], w).max(axis=1))
        i = j
    return np.concatenate(out) if out else np.empty(0)


def quantile_thr(wmax, p0):
    if len(wmax) < MIN_WIN[p0]:
        return np.nan
    return float(np.quantile(wmax, 1.0 - p0, method="higher"))


def channel(chan, degen):
    z = np.load(RAW / f"{chan}.npz")
    info = json.loads((RAW / f"{chan}.json").read_text())
    meta = z["meta"]
    _, b_blk = blocks(info["n_train"])
    a0, b0 = (int(v) for v in z["clean_bounds"])
    ch_rows, cell_rows = [], []
    for det in DETS:
        cs = z[f"{det}_clean"].astype(np.float64)
        tr = z[f"{det}_train"].astype(np.float64)
        te = z[f"{det}_test"].astype(np.float64)
        ok_rest = np.isfinite(te)
        ok_rest[a0:b0] = False
        for s, e in z["seqs"]:
            ok_rest[max(0, int(s)):min(len(te), int(e) + 1 + GUARD)] = False
        cal = tr[b_blk:]
        thr = {}
        for L in LS:
            w = L + 1
            wm = {"cal": runs_window_max(cal, np.isfinite(cal), w),
                  "rest": runs_window_max(te, ok_rest, w)}
            for p0 in P0S:
                thr[("op", L, p0)] = t_op(cs, L, p0)
                thr[("cal", L, p0)] = np.nan if chan in degen else quantile_thr(wm["cal"], p0)
                thr[("rest", L, p0)] = quantile_thr(wm["rest"], p0)
                for src in SRCS:
                    t = thr[(src, L, p0)]
                    ch_rows.append(dict(chan_id=chan, detector=det, src=src, L=L, p0=p0, thr=t,
                                        n_windows=(len(wm[src]) if src != "op" else
                                                   int(np.isfinite(cs).sum()) - L),
                                        fcp_clean=(window_hit_rate(cs, w, t) if np.isfinite(t) else np.nan)))
        reg = z[f"reg_{det}"]
        for d in DURATIONS:
            sel = np.where((meta[:, 3] == d) & (meta[:, 0] == 0))[0]          # additive faults
            if len(sel) == 0:
                continue
            R = np.stack([reg[o + MARGIN:o + MARGIN + d] for o in meta[sel, 9]]).astype(np.float64)
            R = np.where(np.isnan(R), -np.inf, R)
            fmax = {L: R[:, :min(L, d - 1) + 1].max(axis=1) for L in LS}
            for mc in np.unique(meta[sel, 1]):
                for ai in np.unique(meta[sel, 2]):
                    f = (meta[sel, 1] == mc) & (meta[sel, 2] == ai)
                    row = dict(chan_id=chan, detector=det, inj="add", model=MODEL_NAME[int(mc)],
                               alpha=ALPHAS_ADD[int(ai)], d=d, n_faults=int(f.sum()))
                    for (src, L, p0), t in thr.items():
                        row[f"P{L}_{src}{p0}"] = (float((fmax[L][f] > t).mean()) if np.isfinite(t) else np.nan)
                    cell_rows.append(row)
    return ch_rows, cell_rows


def main():
    ch = pd.read_csv(OUT / "channels.csv")
    sets = channel_sets(ch)
    elig = sorted(sets["HI"])
    chr_, cells = [], []
    for c in elig:
        a, b = channel(c, sets["DEGEN"])
        chr_ += a
        cells += b
        print(f"  {c:<5}", end="", flush=True)
    print()
    OUT3.mkdir(parents=True, exist_ok=True)
    chdf, cdf = pd.DataFrame(chr_), pd.DataFrame(cells)
    chdf.to_csv(OUT3 / "thrcal_channels.csv", index=False)
    cdf.to_csv(OUT3 / "thrcal_cells.csv.gz", index=False)
    con = []
    for det in DETS:
        for model, s in (("step", "HI"), ("ramp", "HI"), ("spike", "HI"), ("noise", "HI"), ("learned", "H")):
            sub = cdf[(cdf.detector == det) & (cdf.model == model) & cdf.chan_id.isin(sets[s])]
            if sub.empty:
                continue
            for L in LS:
                for p0 in P0S:
                    for src in SRCS:
                        col = f"P{L}_{src}{p0}"
                        use = sub[sub[col].notna()]
                        if use.empty:
                            continue
                        _, arr = surface(use, col, ALPHAS_ADD, DURATIONS)
                        boots = boot_means(arr)
                        for preq in (0.5, 0.9):
                            cs = contour_summary(arr, boots, ALPHAS_ADD, DURATIONS, preq)
                            for k, v in (("preq", preq), ("src", src), ("p0", p0), ("L", L),
                                         ("set", s), ("model", model), ("detector", det)):
                                cs.insert(0, k, v)
                            con.append(cs)
    pd.concat(con).to_csv(OUT3 / "thrcal_contours.csv", index=False)
    # summary of achieved false-call probabilities
    pd.set_option("display.width", 200)
    g = chdf[chdf.thr.notna()].groupby(["detector", "src", "L", "p0"]).fcp_clean
    summ = pd.DataFrame({"n": g.count(), "median": g.median(), "q25": g.quantile(0.25),
                         "q75": g.quantile(0.75),
                         "frac_gt_target": chdf[chdf.thr.notna()].assign(
                             x=lambda d: d.fcp_clean > d.p0).groupby(["detector", "src", "L", "p0"]).x.mean(),
                         "frac_gt_2target": chdf[chdf.thr.notna()].assign(
                             x=lambda d: d.fcp_clean > 2 * d.p0).groupby(["detector", "src", "L", "p0"]).x.mean()})
    summ.to_csv(OUT3 / "thrcal_fcp_summary.csv")
    print(summ.round(3).to_string())
    c = pd.concat(con)
    q = c[(c.detector == "lstm") & (c.L == 20) & (c.p0 == 0.05) & (c.preq == 0.9)]
    print(q[["model", "src", "d", "txt_mean", "txt_lcb95", "n_channels"]].to_string(index=False))


if __name__ == "__main__":
    main()
