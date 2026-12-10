"""
Where the detection limits come from the synthetic fault construction, and whether
the comparisons use consistent channel populations.

1. Spike trains: k = max(1, floor(d/16)) spikes are placed at k distinct random
   steps of the d-step fault (v2_common.waveform). Within a deadline of L steps the
   first w = min(L, d - 1) + 1 steps are examined, so the probability that the
   window holds any spike is c = 1 - C(d - w, k) / C(d, k), whatever the severity
   or the detector. Without a spike the window is nominal and alarms with the
   false-call probability P0, so P_L cannot exceed c + (1 - c) P0. The analytic
   c is checked against the stored faults (a window holds a spike iff its realised
   peak amplitude is non-zero) and compared with the observed P_L at alpha = 3.
2. Ramps: the severity sets the final amplitude 3 alpha, reached at the fault's end;
   by the deadline the ramp has reached 3 alpha min(21, d) / d. Detection of steps
   and ramps is compared at equal realised amplitude in the deadline window, which
   separates the construction from the detector's response.
3. Populations: d = 256 cannot be run on six channels, so channel means at d = 256
   cover 54 channels and the others 60. The LSTM contours are recomputed on the 54
   channels that hold every duration.
Outputs results/v3/limits_spike.csv, limits_ramp_amplitude.csv, limits_population_contours.csv
"""
from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

from v2_common import ALPHAS_ADD, DURATIONS, OUT, RAW
from v2_envelope import channel_sets
from v2_stats import boot_means, contour_summary, surface

OUT3 = OUT.parent / "v3"


def spike_window_prob(d, L):
    w, k = min(L, d - 1) + 1, max(1, d // 16)
    return 1.0 if d - w < k else 1.0 - comb(d - w, k) / comb(d, k)


def main():
    ch = pd.read_csv(OUT / "channels.csv")
    sets = channel_sets(ch)
    elig = sorted(sets["HI"])
    env = pd.read_csv(OUT / "envelope_PL.csv")
    env["L"] = env.L.astype(str)
    # ---- 1. spike trains
    emp = {d: [0, 0] for d in DURATIONS}
    for c in elig:
        z = np.load(RAW / f"{c}.npz")
        meta, amp = z["meta"], z["amp"]
        m = (meta[:, 1] == 2) & (meta[:, 0] == 0)
        for d in DURATIONS:
            md = m & (meta[:, 3] == d)
            emp[d][0] += int((amp[md, 0] > 0).sum())
            emp[d][1] += int(md.sum())
    rows = []
    for L in (5, 10, 20):
        for d in DURATIONS:
            c_ = spike_window_prob(d, L)
            obs = env[(env.detector == "lstm") & (env.inj == "add") & (env.model == "spike") & (env.set == "HI")
                      & (env.L == str(L)) & (env.thr == "op0.05") & (env.alpha == 3.0) & (env.d == d)]
            rows.append(dict(L=L, d=d, spikes=max(1, d // 16), window=min(L, d - 1) + 1,
                             p_spike_in_window=c_, ceiling_P0_0p05=c_ + (1 - c_) * 0.05,
                             empirical_p_spike_in_window=(emp[d][0] / emp[d][1] if L == 20 and emp[d][1] else np.nan),
                             observed_P_alpha3=float(obs["mean"].iloc[0]) if len(obs) else np.nan))
    sp = pd.DataFrame(rows)
    # ---- 2. ramps: amplitude reached by the deadline, and detection at equal realised amplitude
    amp = pd.read_csv(OUT / "amp_detection.csv.gz")
    a = amp[(amp.detector == "lstm") & (amp.inj == "add") & amp.model.isin(["step", "ramp"])
            & amp.chan_id.isin(elig)]
    g = a.groupby(["model", "amp_lo", "amp_hi"])[["n", "det20"]].sum().reset_index()
    g["P20"] = g.det20 / g.n
    ramp_rows = [dict(kind="reached_fraction_by_deadline", d=d, value=min(21, d) / d) for d in DURATIONS]
    rp = pd.concat([pd.DataFrame(ramp_rows), g.assign(kind="P20_by_realised_amplitude")], ignore_index=True)
    # ---- 3. common channel population for the LSTM contours
    cells = pd.read_csv(OUT / "cells.csv.gz")
    cells = cells[(cells.detector == "lstm") & (cells.inj == "add") & cells.chan_id.isin(elig)].copy()
    cells["P20"] = cells["det_L20_op0.05"] / cells.n_faults
    full = cells.groupby("chan_id").d.nunique()
    common = set(full[full == len(DURATIONS)].index)
    pop = []
    for model in ("step", "ramp", "spike", "noise"):
        for pname, chans in (("all eligible", set(elig)), ("common (all durations)", common)):
            sub = cells[(cells.model == model) & cells.chan_id.isin(chans)]
            _, arr = surface(sub, "P20", ALPHAS_ADD, DURATIONS)
            boots = boot_means(arr)
            for preq in (0.5, 0.9):
                cs = contour_summary(arr, boots, ALPHAS_ADD, DURATIONS, preq)
                cs.insert(0, "preq", preq)
                cs.insert(0, "population", pname)
                cs.insert(0, "model", model)
                pop.append(cs)
    pop = pd.concat(pop)
    OUT3.mkdir(parents=True, exist_ok=True)
    sp.to_csv(OUT3 / "limits_spike.csv", index=False)
    rp.to_csv(OUT3 / "limits_ramp_amplitude.csv", index=False)
    pop.to_csv(OUT3 / "limits_population_contours.csv", index=False)
    pd.set_option("display.width", 200)
    print(sp.round(3).to_string(index=False))
    print(g[g.amp_lo.between(0.5, 4.0)].round(3).to_string(index=False))
    print("common channels:", len(common))
    print(pop[pop.preq == 0.9][["model", "population", "d", "txt_mean", "txt_lcb95", "n_channels"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
