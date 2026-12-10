"""
The campaign LSTM's paired post-fault tail on the 12 channels of set H (additive
step, alpha = 1, d = 64), for comparison with the look-back experiment, which uses the
same channels but only the last fault of each stream (a third as many faults).
Output results/v3/echo_paired_setH.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import OUT
from v2_echo import echo_end
from v3_echo_paired import channel

OUT3 = OUT.parent / "v3"


def main():
    ch = pd.read_csv(OUT / "channels.csv")
    H = ch[ch.heldout & ch.eligible].chan_id.tolist()
    acc = None
    for c in H:
        _, _, pool = channel(c)
        v = [np.asarray(x, float) for x in pool[("lstm", "add", "step", 1.0, 64)]]
        acc = v if acc is None else [a + x for a, x in zip(acc, v)]
    sda, sda2, n = acc[0], acc[1], acc[2]
    m = sda / np.maximum(n, 1)
    sd = np.sqrt(np.maximum(sda2 / np.maximum(n, 1) - m ** 2, 0))
    bar = np.maximum(0.01, 3 * sd / np.sqrt(np.maximum(n, 1)))
    row = dict(n_channels=len(H), n_faults=int(n[0]), paired_tail=int(echo_end(m, bar)),
               paired_excess=float(np.nansum(m)))
    pd.DataFrame([row]).to_csv(OUT3 / "echo_paired_setH.csv", index=False)
    print(row)


if __name__ == "__main__":
    main()
