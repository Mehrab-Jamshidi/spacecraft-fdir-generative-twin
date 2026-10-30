"""Statistical helpers for the v2 analysis: channel bootstrap of mean surfaces,
contour inversion (first upcrossing, linear interpolation, censoring) and the
bootstrap distribution of a contour."""
from __future__ import annotations

import numpy as np
import pandas as pd

B = 10_000
BOOT_SEED = 20261002


def surface(df: pd.DataFrame, value: str, alphas, durations):
    """Channel x alpha x d array of `value` (NaN where a cell is missing)."""
    chans = sorted(df.chan_id.unique())
    arr = np.full((len(chans), len(alphas), len(durations)), np.nan)
    ci = {c: i for i, c in enumerate(chans)}
    ai = {round(a, 6): i for i, a in enumerate(alphas)}
    di = {d: i for i, d in enumerate(durations)}
    for r in df[["chan_id", "alpha", "d", value]].itertuples(index=False):
        arr[ci[r[0]], ai[round(r[1], 6)], di[r[2]]] = r[3]
    return chans, arr


def boot_means(arr: np.ndarray, seed: int = BOOT_SEED, b: int = B) -> np.ndarray:
    """Bootstrap distribution of the channel-mean surface: (b, A, D)."""
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(b, n))
    out = np.empty((b,) + arr.shape[1:])
    for k in range(0, b, 500):
        out[k:k + 500] = np.nanmean(arr[idx[k:k + 500]], axis=1)
    return out


def upcross(values, alphas, target):
    """First alpha at which `values` reaches `target`, linearly interpolated.
    Returns (alpha, status) with status ok / left (met at the first grid point)
    / right (never met)."""
    v = np.asarray(values, float)
    if not np.isfinite(v).any():
        return np.nan, "nan"
    if v[0] >= target:
        return float(alphas[0]), "left"
    for i in range(1, len(v)):
        if np.isfinite(v[i]) and v[i] >= target:
            a0, a1, y0, y1 = alphas[i - 1], alphas[i], v[i - 1], v[i]
            if not np.isfinite(y0) or y1 == y0:
                return float(a1), "ok"
            return float(a0 + (target - y0) / (y1 - y0) * (a1 - a0)), "ok"
    return np.inf, "right"


def fmt_contour(a, status, amin, amax):
    if status == "left":
        return f"<={amin:.2f}"
    if status == "right" or not np.isfinite(a):
        return f">{amax:g}"
    return f"{a:.2f}"


def contour_summary(arr, boots, alphas, durations, target):
    """For each duration: contour on the mean surface, on the pointwise 2.5 %,
    5 % (one-sided 95 % lower bound) and 97.5 % percentile surfaces, and the
    2.5 / 97.5 percentiles of the bootstrap distribution of the contour itself."""
    mean = np.nanmean(arr, axis=0)
    p025, p05, p975 = (np.nanpercentile(boots, q, axis=0) for q in (2.5, 5, 97.5))
    rows = []
    for j, d in enumerate(durations):
        r = {"d": d}
        for name, surf in (("mean", mean), ("lo95", p025), ("lcb95", p05), ("hi95", p975)):
            a, s = upcross(surf[:, j], alphas, target)
            r[f"alpha_{name}"], r[f"status_{name}"] = a, s
            r[f"txt_{name}"] = fmt_contour(a, s, alphas[0], alphas[-1])
        bs = []
        for k in range(0, len(boots), 10):          # every 10th resample (1,000) is enough
            a, s = upcross(boots[k, :, j], alphas, target)
            bs.append(alphas[0] if s == "left" else (np.inf if s == "right" else a))
        bs = np.asarray(bs, float)
        # "never reached" is +inf; a finite sentinel keeps the percentile
        # interpolation defined (inf - inf), and is mapped back afterwards
        q = np.nanpercentile(np.where(np.isinf(bs), 1e9, bs), [2.5, 97.5])
        q = np.where(q >= 1e8, np.inf, q)
        r["boot_q025"], r["boot_q975"] = q
        r["boot_frac_never"] = float(np.mean(~np.isfinite(bs)))
        r["n_channels"] = int(np.isfinite(arr[:, :, j]).any(axis=1).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def ci(boots_1d, level=95):
    lo = (100 - level) / 2
    return np.nanpercentile(boots_1d, [lo, 100 - lo])
