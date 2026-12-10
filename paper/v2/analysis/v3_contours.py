"""
Minimum-detectable-severity contours on a consistent channel population.

d = 256 cannot be run on six channels (their clean stream cannot hold three such
faults), so channel means taken per duration mix 60 channels (d <= 128) with 54
(d = 256). Here every contour is computed on the channels that hold every duration:
54 eligible channels (H u I) for the parametric models, 11 of set H for the learned
model. The comparison of the evaluation-stream threshold (op) with the threshold set
on the calibration block (cal, v3_threshold_cal.py) also uses identical channels:
those that hold every duration and have a non-degenerate calibration block.
Spike-train cells whose construction ceiling (v3_construction_limits.py) lies below
the requirement are flagged.
Outputs results/v3/contours_common.csv, contours_thr_compare.csv
"""
from __future__ import annotations

import pandas as pd

from v2_common import ALPHAS_ADD, DURATIONS, OUT
from v2_envelope import channel_sets
from v2_stats import boot_means, contour_summary, surface
from v3_construction_limits import spike_window_prob

OUT3 = OUT.parent / "v3"


def common_channels(cells, chans):
    n = cells[cells.chan_id.isin(chans)].groupby("chan_id").d.nunique()
    return set(n[n == len(DURATIONS)].index)


def contours(sub, col, tags):
    _, arr = surface(sub, col, ALPHAS_ADD, DURATIONS)
    boots = boot_means(arr)
    out = []
    for preq in (0.5, 0.9):
        cs = contour_summary(arr, boots, ALPHAS_ADD, DURATIONS, preq)
        cs.insert(0, "preq", preq)
        for k, v in reversed(list(tags.items())):
            cs.insert(0, k, v)
        out.append(cs)
    return out


def main():
    ch = pd.read_csv(OUT / "channels.csv")
    sets = channel_sets(ch)
    cells = pd.read_csv(OUT / "cells.csv.gz")
    cells = cells[(cells.inj == "add") & cells.chan_id.isin(sets["HI"])].copy()
    for L in (5, 10, 20):
        for p0 in (0.05, 0.01):
            cells[f"P{L}_op{p0}"] = cells[f"det_L{L}_op{p0}"] / cells.n_faults
    pop = {"HI": common_channels(cells, sets["HI"]), "H": common_channels(cells, sets["H"])}
    rows = []
    for det in ("lstm", "vaee", "vaec"):
        for model, s in (("step", "HI"), ("ramp", "HI"), ("spike", "HI"), ("noise", "HI"), ("learned", "H")):
            sub = cells[(cells.detector == det) & (cells.model == model) & cells.chan_id.isin(pop[s])]
            for L in (5, 10, 20):
                for p0 in (0.05, 0.01):
                    rows += contours(sub, f"P{L}_op{p0}", dict(detector=det, model=model, set=s, L=L, p0=p0))
    con = pd.concat(rows)
    con["construction_ceiling"] = [spike_window_prob(d, L) + (1 - spike_window_prob(d, L)) * p0
                                   if m == "spike" else 1.0
                                   for m, d, L, p0 in zip(con.model, con.d, con.L, con.p0)]
    con["unreachable_by_construction"] = con.construction_ceiling < con.preq
    OUT3.mkdir(parents=True, exist_ok=True)
    con.to_csv(OUT3 / "contours_common.csv", index=False)
    # op against cal on identical channels
    tc = pd.read_csv(OUT3 / "thrcal_cells.csv.gz")
    cal_ok = set(tc.loc[tc["P20_cal0.05"].notna(), "chan_id"])
    same = common_channels(cells, sets["HI"] & cal_ok)
    cmp_rows = []
    for det in ("lstm", "vaee"):
        for model in ("step", "noise", "ramp", "spike"):
            sub = tc[(tc.detector == det) & (tc.model == model) & tc.chan_id.isin(same)]
            for src in ("op", "cal"):
                cmp_rows += contours(sub, f"P20_{src}0.05", dict(detector=det, model=model, src=src,
                                                                  n_pop=len(same)))
    cmp_ = pd.concat(cmp_rows)
    cmp_.to_csv(OUT3 / "contours_thr_compare.csv", index=False)
    pd.set_option("display.width", 200)
    q = con[(con.L == 20) & (con.p0 == 0.05) & (con.preq == 0.9)]
    print(q[["detector", "model", "d", "txt_mean", "txt_lcb95", "n_channels", "unreachable_by_construction"]]
          .to_string(index=False))
    q = con[(con.L == 20) & (con.p0 == 0.01) & (con.preq == 0.9) & (con.model == "step") & (con.detector == "lstm")]
    print(q[["d", "txt_mean", "txt_lcb95"]].to_string(index=False))
    q = cmp_[cmp_.preq == 0.9]
    print(q[["detector", "model", "src", "d", "txt_mean", "txt_lcb95", "n_channels"]].to_string(index=False))


if __name__ == "__main__":
    main()
