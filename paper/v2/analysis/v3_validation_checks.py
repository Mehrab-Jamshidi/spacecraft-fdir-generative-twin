"""
Further checks of the real-fault validation (revision: be cautious with the
grade-A subset, check its significance, compare predicted probabilities with the
observed detection rates, and include a simple baseline). Reads the per-anomaly
table of the frozen validation (results/v2/validation_anomalies.csv); the frozen
code is not touched.

  * exact permutation test of the AUC (all assignments of the observed number of
    detections to the anomalies; one-sided, H1: AUC > 0.5) for the confirmatory
    set I and the grade-A subset;
  * reliability: predicted probability against the observed detection rate, binned;
  * Brier scores against two baselines that need no fault model:
      base rate   a constant equal to the observed detection rate (in-sample, so
                  flattering to the baseline);
      amplitude   the anomaly's peak |x| in the deadline window divided by the
                  limit check's threshold at the same false-call probability
                  (T-op of |x| on the clean stream, L = 20, P0 = 0.05), turned into
                  a probability by leave-one-out logistic regression on its logarithm.
Outputs results/v3/validation_checks.csv, validation_reliability.csv,
        validation_baseline_anomalies.csv
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from v2_common import OUT, RAW, load_channel, t_op

OUT3 = OUT.parent / "v3"
BINS = [0.0, 0.2, 0.5, 0.8, 1.0001]


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def exact_perm_p(p, y, max_enum=2_000_000, n_mc=200_000, seed=7):
    """One-sided p-value of the AUC under random assignment of the detections."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    obs, k, n = auc(p, y), int(y.sum()), len(y)
    from math import comb
    if comb(n, k) <= max_enum:
        ge, tot = 0, 0
        for pos in combinations(range(n), k):
            yy = np.zeros(n, int)
            yy[list(pos)] = 1
            ge += auc(p, yy) >= obs - 1e-12
            tot += 1
        return obs, ge / tot, "exact"
    rng = np.random.default_rng(seed)
    ge = sum(auc(p, rng.permutation(y)) >= obs - 1e-12 for _ in range(n_mc))
    return obs, (ge + 1) / (n_mc + 1), "monte carlo"


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def amplitude_ratio(rows):
    """Peak |x| in [s, s + min(20, d - 1)] over the limit-check threshold."""
    out, cache = [], {}
    for r in rows.itertuples(index=False):
        if r.chan_id not in cache:
            _, test = load_channel(r.chan_id)
            a0, b0 = (int(v) for v in np.load(RAW / f"{r.chan_id}.npz")["clean_bounds"])
            cache[r.chan_id] = (test, t_op(np.abs(test[a0:b0]).astype(np.float64), 20, 0.05))
        test, thr = cache[r.chan_id]
        seg = np.abs(test[int(r.s):int(r.s) + min(20, int(r.d) - 1) + 1])
        out.append(float(seg.max()) / max(thr, 1e-12))
    return np.asarray(out)


def loo_logistic(x, y):
    x = np.log(np.maximum(np.asarray(x, float), 1e-6))[:, None]
    p = np.empty(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        if len(np.unique(y[m])) < 2:
            p[i] = y[m].mean()
            continue
        p[i] = LogisticRegression(C=1e6).fit(x[m], y[m]).predict_proba(x[i:i + 1])[0, 1]
    return p


def main():
    v = pd.read_csv(OUT / "validation_anomalies.csv")
    v = v[v.inj == "add"]
    rows, rel = [], []
    base = v[(v.model == "spike")].drop_duplicates(["chan_id", "anomaly"]).copy()
    base["amp_ratio"] = amplitude_ratio(base)
    base[["chan_id", "set", "anomaly", "s", "d", "y", "cls_anomaly", "amp_ratio"]].to_csv(
        OUT3 / "validation_baseline_anomalies.csv", index=False)
    amp = base.set_index(["chan_id", "anomaly"]).amp_ratio
    subsets = {"I_all": lambda d: d.set == "I",
               "I_gradeA_both": lambda d: (d.set == "I") & (d.grade_pred == "A") & (d.grade_dist == "A"),
               "I_contextual": lambda d: (d.set == "I") & (d.cls_anomaly == "contextual"),
               "H_all": lambda d: d.set == "H"}
    for model in ("spike", "step", "ramp", "noise", "learned", "learned_old"):
        for sname, sfun in subsets.items():
            d = v[(v.model == model) & sfun(v)]
            if d.empty:
                continue
            y = d.y.to_numpy(int)
            a = amp.loc[list(zip(d.chan_id, d.anomaly))].to_numpy()
            p_amp = loo_logistic(a, y) if len(np.unique(y)) == 2 else np.full(len(y), y.mean())
            rate = y.mean()
            for place in ("pred", "dist"):
                p = d[f"p_{place}"].to_numpy(float)
                obs, pval, how = exact_perm_p(p, y)
                rows.append(dict(model=model, subset=sname, placement=place, n=len(y),
                                 n_channels=d.chan_id.nunique(), detected=int(y.sum()),
                                 observed_rate=rate, mean_predicted=float(p.mean()),
                                 auc=obs, p_perm=pval, p_method=how,
                                 brier=brier(p, y), brier_base_rate=brier(np.full(len(y), rate), y),
                                 auc_amplitude=auc(a, y), brier_amplitude_loo=brier(p_amp, y),
                                 p_perm_amplitude=exact_perm_p(a, y)[1]))
                if sname in ("I_all", "H_all"):
                    for lo, hi in zip(BINS[:-1], BINS[1:]):
                        m = (p >= lo) & (p < hi)
                        rel.append(dict(model=model, subset=sname, placement=place, bin_lo=lo,
                                        bin_hi=min(hi, 1.0), n=int(m.sum()),
                                        mean_predicted=float(p[m].mean()) if m.any() else np.nan,
                                        observed_rate=float(y[m].mean()) if m.any() else np.nan))
    OUT3.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT3 / "validation_checks.csv", index=False)
    pd.DataFrame(rel).to_csv(OUT3 / "validation_reliability.csv", index=False)
    pd.set_option("display.width", 240)
    print(out[out.model.isin(["spike", "learned", "learned_old"])].round(3).to_string(index=False))
    r = pd.DataFrame(rel)
    print(r[(r.model == "spike")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
