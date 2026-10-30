"""Independent re-computation of P_L (detection within L steps at T-op) from the raw
stored scores, compared with v2_metrics' cells, for one channel."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from v2_common import ALPHAS_ADD, ALPHAS_BLEND, MARGIN, RAW  # noqa: E402
from v2_metrics import INJ_NAME, MODEL_NAME, channel_metrics  # noqa: E402

chan = sys.argv[1]
z = np.load(RAW / f"{chan}.npz")
_, cells, _ = channel_metrics(chan)
cells = pd.DataFrame(cells)
meta = z["meta"]
bad = 0
for det in ("lstm", "vaec", "vaee"):
    cs = z[f"{det}_clean"].astype(np.float64)
    v = cs[np.isfinite(cs)]
    for L in (5, 20):
        # threshold by brute force: every (L+1)-window maximum, then the 0.95 quantile ('higher')
        mx = np.array([v[i:i + L + 1].max() for i in range(len(v) - L)])
        thr = np.sort(mx)[int(np.ceil(0.95 * (len(mx) - 1)))]
        reg = z[f"reg_{det}"]
        for (inj, mc, ai, d), g in pd.DataFrame(meta[:, :4], columns=list("imad")).groupby(list("imad")):
            idx = g.index.to_numpy()
            hits = 0
            for j in idx:
                off = meta[j, 9]
                w = reg[off + MARGIN: off + MARGIN + min(L, d - 1) + 1].astype(np.float64)
                hits += int(np.any(w[np.isfinite(w)] > thr))
            alphas = ALPHAS_ADD if inj == 0 else ALPHAS_BLEND
            row = cells[(cells.detector == det) & (cells.inj == INJ_NAME[inj]) & (cells.model == MODEL_NAME[mc])
                        & np.isclose(cells.alpha, alphas[ai]) & (cells.d == d)]
            mine = int(row[f"det_L{L}_op0.05"].iloc[0])
            if mine != hits:
                bad += 1
                if bad <= 5:
                    print("MISMATCH", det, L, inj, mc, ai, d, mine, hits)
print(f"{chan}: mismatches {bad}")
