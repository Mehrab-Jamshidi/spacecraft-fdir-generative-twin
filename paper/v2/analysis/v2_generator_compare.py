"""
Compare the generator pools (thesis 'v4', retrained on the same 61 channels
'v5_all', retrained on the 48 eligible channels 'v5_eligible') with the real
anomaly windows, and re-check the earlier claim that the generator
under-produces saturated windows.

Saturated window (definition of the earlier analysis, wp3_memorisation.py): a
64-step window in tanh space (clip at 3 sd, divide by 3) with standard deviation
below 1e-3, i.e. a constant window. A real window can be constant either because
the excursion lies entirely beyond 3 sd (a genuinely saturated fault) or because
the channel itself is a flat line; the two are separated here by the channel's
eligibility.
Outputs results/v2/generator/generator_saturation.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import OUT, REPO, clean_stream, eligibility, labels_table, load_channel, parse_windows, split_table
from v2_generator import real_windows

GEN = OUT / "generator"


def sat(W):
    return float((W.std(axis=1) < 1e-3).mean()) if len(W) else np.nan


def main():
    lab = labels_table()
    sp = split_table().set_index("chan_id")
    tr_all, tr_el, tr_inel, ho_el = [], [], [], []
    for _, r in lab.iterrows():
        train, test = load_channel(r.chan_id)
        a0, b0 = clean_stream(test, parse_windows(r.anomaly_sequences))
        el = eligibility(train, test[a0:b0])["eligible"]
        if sp.loc[r.chan_id, "split"] == "holdout":
            if el:
                ho_el.append(r.chan_id)
            continue
        tr_all.append(r.chan_id)
        (tr_el if el else tr_inel).append(r.chan_id)
    real = {"real: all 61 non-held-out": real_windows(set(tr_all)),
            "real: 48 eligible non-held-out": real_windows(set(tr_el)),
            "real: 13 ineligible non-held-out": real_windows(set(tr_inel)),
            "real: 12 eligible held-out (set H)": real_windows(set(ho_el))}
    pools = {"synthetic: thesis generator (v4)":
             (np.load(REPO / "data" / "synthetic" / "gan_v4_clean_synth_point.npy"),
              np.load(REPO / "data" / "synthetic" / "gan_v4_clean_synth_contextual.npy"))}
    for tag in ("v5_all", "v5_eligible"):
        pools[f"synthetic: retrained {tag}"] = (np.load(GEN / f"gan_{tag}_synth_point.npy"),
                                                np.load(GEN / f"gan_{tag}_synth_contextual.npy"))
    rows = []
    for name, (p, c) in {**real, **pools}.items():
        for cls, W in (("point", p), ("contextual", c)):
            W = np.asarray(W, np.float64)
            w = W * 3 - W[:, :1] * 3
            rows.append(dict(source=name, cls=cls, n=len(W), saturated=sat(W),
                             near_constant_0p05sd=float((W.std(1) * 3 < 0.05).mean()) if len(W) else np.nan,
                             mean_abs_level=float(np.abs(W * 3).mean()) if len(W) else np.nan,
                             peak_shape_median=float(np.median(np.abs(w).max(1))) if len(W) else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(GEN / "generator_saturation.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
