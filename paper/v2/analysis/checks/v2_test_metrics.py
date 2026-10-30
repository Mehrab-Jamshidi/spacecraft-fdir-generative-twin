"""Brute-force check of v2_metrics' incremental stream counting (F1 confusion counts)
on one channel: rebuild every injected stream's alarm train from the stored regions
and the clean-stream scores, count TP/FN/FP/TN, point-adjust TP and post-fault alarms
directly, and compare with the cell totals of v2_metrics.

USAGE  python analysis/checks/v2_test_metrics.py P-1
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2_common import ALPHAS_ADD, ALPHAS_BLEND, POSTFAULT, RAW, blocks, k3  # noqa: E402
from v2_metrics import INJ_NAME, MODEL_NAME, channel_metrics  # noqa: E402

chan = sys.argv[1]
_, cells, _ = channel_metrics(chan)
z = np.load(RAW / f"{chan}.npz")
info = json.loads((RAW / f"{chan}.json").read_text())
meta = z["meta"]
_, b_blk = blocks(info["n_train"])
cs = z["lstm_clean"].astype(np.float64)
thr = k3(z["lstm_train"].astype(np.float64)[b_blk:])        # T-dep of the LSTM
reg = z["reg_lstm"]
n = len(cs)
rng = np.random.default_rng(0)
for _ in range(40):
    i = rng.integers(len(meta))
    inj, model, ai, d = (int(v) for v in meta[i, :4])
    T = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "fpE": 0, "tp_pa": 0}
    for r in range(int(meta[:, 4].max()) + 1):
        g = np.where((meta[:, 0] == inj) & (meta[:, 1] == model) & (meta[:, 2] == ai)
                     & (meta[:, 3] == d) & (meta[:, 4] == r))[0]
        if len(g) == 0:
            continue
        tr_ = cs.copy()
        y_ = np.zeros(n, bool)
        E_ = np.zeros(n, bool)
        for j in g:
            tau, r0, L, off = (int(v) for v in meta[j, 6:10])
            tr_[r0:r0 + L] = reg[off:off + L]
            y_[tau:tau + d] = True
            E_[tau + d:tau + d + POSTFAULT] = True
        a_ = np.where(np.isfinite(tr_), tr_ > thr, False)
        T["tp"] += int((a_ & y_).sum())
        T["fp"] += int((a_ & ~y_).sum())
        T["fn"] += int(y_.sum()) - int((a_ & y_).sum())
        T["tn"] += int((~y_).sum()) - int((a_ & ~y_).sum())
        T["fpE"] += int((a_ & E_).sum())
        T["tp_pa"] += sum(d for j in g if a_[meta[j, 6]:meta[j, 6] + d].any())
    alphas = ALPHAS_ADD if inj == 0 else ALPHAS_BLEND
    cell = [c for c in cells if c["detector"] == "lstm" and c["d"] == d
            and c["model"] == MODEL_NAME[model] and c["inj"] == INJ_NAME[inj]
            and abs(c["alpha"] - alphas[ai]) < 1e-9][0]
    mine = {k: cell[f"dep_{k}"] for k in T}
    assert mine == T, (mine, T)
print(f"{chan}: 40 random cells, incremental counts == brute-force counts")
