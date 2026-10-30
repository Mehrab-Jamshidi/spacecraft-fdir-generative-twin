"""
v2 motivating comparison (protocol section 13): how often are REAL anomalies
detected within 20 steps of onset by the learned detector, and by the simplest
model-free check, an amplitude limit on |z_t|, when both run at the same
controlled false-call probability, T-op(20, 0.05) read from each score's own
clean-stream values?

Replaces the paper's point-adjust F1 comparison (0.052 against 0.717).
Scores: LSTM (protocol), limit check |z_t| (protocol), causal VAEs with the thesis
loss and with the standard ELBO (additions, reported separately). All eligible channels (H and I).
Outcome per anomaly: an alarm in [s, s + min(20, d - 1)]; steps where a score is
undefined (t < 64 for the LSTM) count as no alarm and are flagged.
Statistics: anomaly-level detection rates by anomaly class, channel-cluster
bootstrap (10^4) for the rates and for the paired difference LSTM - limit.
Outputs results/v2/motivation_anomalies.csv, motivation_summary.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v2_common import OUT, RAW, labels_table, load_channel, parse_windows, t_op
from v2_stats import B, BOOT_SEED

L_M, P0_M = 20, 0.05


def anomaly_classes(label_class: str, n: int):
    c = [x.strip() for x in str(label_class).strip("[]").split(",")]
    return c if len(c) == n else ["" for _ in range(n)]


def records():
    ch = pd.read_csv(OUT / "channels.csv")
    ch = ch[ch.eligible]
    lab = labels_table().set_index("chan_id")
    recs = []
    for chan in ch.chan_id:
        z = np.load(RAW / f"{chan}.npz")
        info = json.loads((RAW / f"{chan}.json").read_text())
        _, test = load_channel(chan)
        a0, b0 = (int(v) for v in z["clean_bounds"])
        scores = {"lstm": (z["lstm_test"].astype(np.float64), z["lstm_clean"].astype(np.float64)),
                  "vaec": (z["vaec_test"].astype(np.float64), z["vaec_clean"].astype(np.float64)),
                  "vaee": (z["vaee_test"].astype(np.float64), z["vaee_clean"].astype(np.float64)),
                  "limit": (np.abs(test.astype(np.float64)), np.abs(test[a0:b0].astype(np.float64)))}
        thr = {k: t_op(v[1], L_M, P0_M) for k, v in scores.items()}
        seqs = parse_windows(lab.loc[chan, "anomaly_sequences"])
        cls = anomaly_classes(lab.loc[chan, "class"], len(seqs))
        for k, (s, e) in enumerate(seqs):
            s, e = max(0, s), min(len(test), e)
            d = e - s
            if d < 1:
                continue
            row = dict(chan_id=chan, set="H" if info["heldout"] else "I", anomaly=k, s=s, d=d,
                       cls_anomaly=cls[k])
            for det, (st, cl) in scores.items():
                w = st[s:s + min(L_M, d - 1) + 1]
                row[f"det_{det}"] = int(np.any(w[np.isfinite(w)] > thr[det]))
                row[f"undef_{det}"] = int((~np.isfinite(w)).sum())
                # exploratory addition: an alarm anywhere inside the anomaly, at the
                # threshold where a nominal window of the anomaly's length holds an
                # alarm with probability 0.05 (window capped at half the clean stream,
                # flagged, when the anomaly is longer)
                n_def = int(np.isfinite(cl).sum())
                wlen = min(d, n_def // 2)
                thr_full = t_op(cl, wlen - 1, P0_M)
                wa = st[s:e]
                row[f"detfull_{det}"] = int(np.any(wa[np.isfinite(wa)] > thr_full))
            row["full_window_capped"] = int(d > n_def // 2)
            recs.append(row)
    return pd.DataFrame(recs)


def cluster_boot_rate(df, cols, seed=BOOT_SEED, b=B):
    rng = np.random.default_rng(seed)
    chans = df.chan_id.unique()
    g = df.groupby("chan_id")
    sums = g[cols].sum().reindex(chans).to_numpy(float)          # (C, k)
    cnt = g.size().reindex(chans).to_numpy(float)                 # (C,)
    idx = rng.integers(0, len(chans), size=(b, len(chans)))
    return sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)[:, None]  # (b, k)


def main():
    df = records()
    df.to_csv(OUT / "motivation_anomalies.csv", index=False)
    rows = []
    for subset, sel in (("all anomalies", df.d >= 1), ("length >= 8", df.d >= 8)):
        for cls in ("point", "contextual"):
            d = df[sel & (df.cls_anomaly == cls)].copy()
            if d.empty:
                continue
            d["diff_lstm_limit"] = d.det_lstm - d.det_limit
            d["diff_vaec_limit"] = d.det_vaec - d.det_limit
            d["diff_vaee_limit"] = d.det_vaee - d.det_limit
            d["difffull_lstm_limit"] = d.detfull_lstm - d.detfull_limit
            cols = ["det_lstm", "det_limit", "det_vaec", "det_vaee", "diff_lstm_limit",
                    "diff_vaec_limit", "diff_vaee_limit", "detfull_lstm", "detfull_limit",
                    "detfull_vaec", "detfull_vaee", "difffull_lstm_limit"]
            bt = cluster_boot_rate(d, cols)
            r = dict(subset=subset, cls_anomaly=cls, n_anomalies=len(d),
                     n_channels=d.chan_id.nunique(),
                     n_lstm_undefined=int((d.undef_lstm > 0).sum()))
            for j, c in enumerate(cols):
                r[c] = float(d[c].mean())
                r[c + "_lo95"], r[c + "_hi95"] = np.percentile(bt[:, j], [2.5, 97.5])
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "motivation_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
