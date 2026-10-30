"""Check that the campaign used the final generator pools.

Every learned fault's realised amplitude (stored in results/v2/raw/<chan>.npz) is
recomputed from the pools now on disk with the campaign's random draws and the
campaign's float32 arithmetic (the fault is added to the clean stream in float32, as
in v2_common.apply_fault), so the stored peak in the first 21 steps must be
reproduced exactly; a different pool would change it.

USAGE  python analysis/checks/v2_check_pools.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2_campaign import POOL_NEW, POOL_OLD, fault_amplitude, learned_segments  # noqa: E402
from v2_common import (ALPHAS_ADD, INJ_CODE, N_INJ, RAW, apply_fault,  # noqa: E402
                       labels_table, learned_pool, load_channel, waveform_rng)


def load(p):
    return (np.load(str(p).format("point")).astype(np.float32),
            np.load(str(p).format("contextual")).astype(np.float32))


def main():
    pools = {"learned": (4, load(POOL_NEW)), "learned_old": (5, load(POOL_OLD))}
    lab = labels_table()
    worst, n_checked, n_chan = 0.0, 0, 0
    for p in sorted(RAW.glob("*.json")):
        info = json.loads(p.read_text())
        if not info["heldout"]:
            continue
        z = np.load(p.with_suffix(".npz"))
        meta, amp = z["meta"], z["amp"]
        a0, b0 = (int(v) for v in z["clean_bounds"])
        clean = load_channel(info["chan_id"])[1][a0:b0].copy()
        idx = info["label_row"]
        cls = lab.loc[idx, "class"]
        n_chan += 1
        for name, (code, (pt, cx)) in pools.items():
            pool = learned_pool(cls, pt, cx)
            sel = np.where((meta[:, 0] == INJ_CODE["add"]) & (meta[:, 1] == code))[0]
            for i in sel:
                ai, d, r, k, tau = (int(v) for v in meta[i, 2:7])
                rng = waveform_rng(idx, "learned", d, r, k)
                _, gc = learned_segments(pool, d, rng)
                x = clean.copy()
                apply_fault(x, tau, gc, ALPHAS_ADD[ai], "add", "learned")
                expected = np.asarray(fault_amplitude(x, clean, tau, d))
                worst = max(worst, float(np.max(np.abs(expected - amp[i].astype(np.float64)))))
                n_checked += 1
        assert N_INJ == 3
    print(f"held-out channels {n_chan}, learned faults checked {n_checked}, "
          f"largest absolute difference in the five stored amplitudes {worst:.2e}")
    sys.exit(0 if worst < 1e-5 else 1)


if __name__ == "__main__":
    main()
