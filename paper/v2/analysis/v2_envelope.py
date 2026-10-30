"""
v2 envelope analysis (protocol sections 7, 8): probability of detection within a
deadline at a controlled false-call probability, minimum-detectable-fault
contours, and the duration / severity dependence of detection, per detector,
injection type, fault model and channel set.

L = "full" (exploratory addition, not in the protocol): detection before the
fault ends, at T-op(d - 1, P0), so the false-call probability refers to a nominal
window of the fault's own length.

Channel sets:  H  = eligible held-out channels (all five fault models)
               I  = eligible independent channels (parametric models only)
               HI = H u I (parametric models)
Outputs results/v2/envelope_PL.csv, contours_PL.csv, axis_effects_PL.csv,
        class_contours_PL.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, OUT, blocks, load_channel
from v2_stats import boot_means, contour_summary, surface

LS = (5, 10, 20)
P0S = (0.05, 0.01)
PREQ = (0.5, 0.9)


def load():
    ch = pd.read_csv(OUT / "channels.csv")
    cells = pd.read_csv(OUT / "cells.csv.gz")
    for L in LS:
        for p0 in P0S:
            cells[f"P{L}_op{p0}"] = cells[f"det_L{L}_op{p0}"] / cells.n_faults
        cells[f"P{L}_dep"] = cells[f"det_L{L}_dep"] / cells.n_faults
        cells[f"P{L}_fit"] = cells[f"det_L{L}_fit"] / cells.n_faults
    for p0 in P0S:                       # exploratory: detection before the fault ends
        cells[f"Pfull_op{p0}"] = cells[f"det_full_op{p0}"] / cells.n_faults
    cells["hit_step01_p"] = cells.hit_step01 / cells.n_faults
    cells["hit_dep_p"] = cells.hit_dep / cells.n_faults
    return ch, cells


def degenerate_calibration(chans, tol=0.01):
    """Amendment A7: channels whose calibration block (last 20 % of the training
    split) has a standard deviation below `tol` training standard deviations; k = 3
    on such a block gives a degenerate deployable threshold T-dep."""
    out = set()
    for c in chans:
        train, _ = load_channel(c)
        _, b = blocks(len(train))
        if float(np.std(train[b:])) < tol:
            out.add(c)
    return out


def channel_sets(ch):
    H = set(ch[ch.heldout & ch.eligible].chan_id)
    I = set(ch[~ch.heldout].chan_id)
    assert ch[~ch.heldout].eligible.all()
    return {"H": H, "I": I, "HI": H | I, "OLD20": set(ch[ch.heldout].chan_id),
            "DEGEN": degenerate_calibration(H | I)}


def configs(sets, dets):
    for det in dets:
        for inj in ("add", "blend"):
            for model in ("step", "ramp", "spike", "noise"):
                for s in ("HI", "H", "I", "OLD20"):
                    yield det, inj, model, s
            for s in ("H", "OLD20"):          # OLD20: the paper's 20 held-out channels,
                yield det, inj, "learned", s  # ineligible ones included (comparison only)
                yield det, inj, "learned_old", s


def main():
    ch, cells = load()
    sets = channel_sets(ch)
    env_rows, con_rows, eff_rows, cls_rows = [], [], [], []
    cls = ch.set_index("chan_id").cls
    dets = [d for d in ("lstm", "vaec", "vaee") if d in set(cells.detector)]
    for det, inj, model, s in configs(sets, dets):
        alphas = ALPHAS_ADD if inj == "add" else ALPHAS_BLEND
        sub = cells[(cells.detector == det) & (cells.inj == inj) & (cells.model == model)
                    & cells.chan_id.isin(sets[s])]
        if sub.empty:
            continue
        for L in LS + ("full",):
            for thr in [f"op{p}" for p in P0S] + (["dep"] if L != "full" else []):
                col = f"P{L}_{thr}"
                use = sub[~sub.chan_id.isin(sets["DEGEN"])] if thr == "dep" else sub   # A7
                chans, arr = surface(use, col, alphas, DURATIONS)
                boots = boot_means(arr)
                mean = np.nanmean(arr, axis=0)
                lo, hi, lcb = (np.nanpercentile(boots, q, axis=0) for q in (2.5, 97.5, 5))
                for i, a in enumerate(alphas):
                    for j, d in enumerate(DURATIONS):
                        env_rows.append(dict(detector=det, inj=inj, model=model, set=s, L=L,
                                             thr=thr, alpha=a, d=d, mean=mean[i, j],
                                             lo95=lo[i, j], hi95=hi[i, j], lcb95=lcb[i, j],
                                             n=int(np.isfinite(arr[:, i, j]).sum())))
                if thr.startswith("op"):
                    for preq in PREQ:
                        cs = contour_summary(arr, boots, alphas, DURATIONS, preq)
                        cs.insert(0, "preq", preq)
                        for k, v in (("thr", thr), ("L", L), ("set", s), ("model", model),
                                     ("inj", inj), ("detector", det)):
                            cs.insert(0, k, v)
                        con_rows.append(cs)
                # duration and severity effects, paired within channel
                if thr == "op0.05":
                    a_lo, a_hi = alphas.index(0.1), alphas.index(1.0)
                    for i, a in enumerate(alphas):
                        dd = arr[:, i, -1] - arr[:, i, 0]               # d = 256 minus d = 16
                        dd = dd[np.isfinite(dd)]
                        b = boot_means(dd[:, None, None])[:, 0, 0]
                        eff_rows.append(dict(detector=det, inj=inj, model=model, set=s, L=L,
                                             effect="duration_256_minus_16", at=f"alpha={a}",
                                             mean=float(dd.mean()), lo95=float(np.percentile(b, 2.5)),
                                             hi95=float(np.percentile(b, 97.5)), n=len(dd),
                                             max_abs_range_over_d=float(np.nanmax(np.abs(
                                                 np.nanmax(np.nanmean(arr[:, i, :], 0)) -
                                                 np.nanmin(np.nanmean(arr[:, i, :], 0)))))))
                    for j, d in enumerate(DURATIONS):
                        dd = arr[:, a_hi, j] - arr[:, a_lo, j]
                        dd = dd[np.isfinite(dd)]
                        b = boot_means(dd[:, None, None])[:, 0, 0]
                        eff_rows.append(dict(detector=det, inj=inj, model=model, set=s, L=L,
                                             effect="severity_1.0_minus_0.1", at=f"d={d}",
                                             mean=float(dd.mean()), lo95=float(np.percentile(b, 2.5)),
                                             hi95=float(np.percentile(b, 97.5)), n=len(dd),
                                             max_abs_range_over_d=np.nan))
                # contours by channel class (point / contextual), primary threshold only
                if thr == "op0.05" and L in (5, 20, "full") and s in ("HI", "H"):
                    for c in ("point", "contextual"):
                        subc = sub[sub.chan_id.map(cls) == c]
                        if subc.chan_id.nunique() < 3:
                            continue
                        _, arrc = surface(subc, col, alphas, DURATIONS)
                        bc = boot_means(arrc)
                        for preq in PREQ:
                            cs = contour_summary(arrc, bc, alphas, DURATIONS, preq)
                            for k, v in (("preq", preq), ("cls", c), ("L", L), ("set", s),
                                         ("model", model), ("inj", inj), ("detector", det)):
                                cs.insert(0, k, v)
                            cls_rows.append(cs)
        print(f"  {det:5s} {inj:5s} {model:7s} {s:3s} channels {sub.chan_id.nunique()}", flush=True)
    pd.DataFrame(env_rows).to_csv(OUT / "envelope_PL.csv", index=False)
    pd.concat(con_rows).to_csv(OUT / "contours_PL.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(OUT / "axis_effects_PL.csv", index=False)
    if cls_rows:
        pd.concat(cls_rows).to_csv(OUT / "class_contours_PL.csv", index=False)
    print("wrote envelope_PL.csv, contours_PL.csv, axis_effects_PL.csv, class_contours_PL.csv")


if __name__ == "__main__":
    main()
