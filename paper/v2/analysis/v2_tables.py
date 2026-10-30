"""
LaTeX tables of the revised paper, generated from results/v2 so that no number in
a table is typed by hand. Writes manuscript/tables/*.tex.

  tab_contours.tex        minimum detectable severity, P_20 >= 0.9 (mean and lower bound)
  tab_reconciliation.tex  from the earlier pipeline to the revised one (R0-R5)
  tab_validation.tex      real-fault validation: confirmatory (set I) and exploratory (set H)
  tab_generator.tex       earlier and retrained generator: data, fidelity, amplitude, validation
  tab_analyses.tex        the two analyses: all 20 held-out channels against the eligible ones
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2_common import DURATIONS, OUT

TAB = OUT.parents[1] / "tables"
TAB.mkdir(parents=True, exist_ok=True)
MODELS = ("step", "ramp", "spike", "noise", "learned")
DET = {"lstm": "LSTM", "vaee": "VAE (ELBO)", "vaec": "VAE (thesis loss)"}


def ctext(txt):
    """Contour text from contour_summary ('0.22', '<=0.10', '>3') to LaTeX."""
    t = str(txt)
    if t.startswith("<="):
        return r"$\le 0.1$"
    if t.startswith(">"):
        return r"$>3$" if float(t[1:]) >= 3 else rf"$>{float(t[1:]):g}$"
    return f"${float(t):.2f}$"


def num(x, k=2, sign=False):
    if x is None or not np.isfinite(x):
        return "---"
    return f"${x:+.{k}f}$" if sign else f"${x:.{k}f}$"


def pval(p):
    """Bootstrap p-value to three decimals; one below 0.001 is not printed as 0.000."""
    if p is None or not np.isfinite(p):
        return "---"
    return r"$<0.001$" if p < 0.0005 else num(p, 3)


def write(name, body):
    (TAB / name).write_text(body, encoding="utf-8")
    print("  wrote", name)


def tab_contours():
    c = pd.read_csv(OUT / "contours_PL.csv")
    c["L"] = c.L.astype(str)
    lines = []
    for det in ("lstm", "vaee"):
        for k, m in enumerate(MODELS):
            s = "H" if m == "learned" else "HI"
            sub = c[(c.detector == det) & (c.inj == "add") & (c.model == m) & (c.set == s)
                    & (c.L == "20") & (c.thr == "op0.05") & (c.preq == 0.9)].set_index("d")
            if sub.empty:
                continue
            n = int(sub.n_channels.max())
            cells = []
            for d in DURATIONS:
                if d not in sub.index:
                    cells.append("---")
                    continue
                cells.append(f"{ctext(sub.loc[d, 'txt_mean'])}\\,/\\,{ctext(sub.loc[d, 'txt_lcb95'])}")
            lead = DET[det] if k == 0 else ""
            lines.append(f"    {lead} & {m} ({n}) & " + " & ".join(cells) + r" \\")
        lines.append(r"    \addlinespace")
    body = "\n".join(lines[:-1])
    write("tab_contours.tex", body + "\n")


RECON_LABEL = {
    "R0": "thesis pipeline: blend, in-sample threshold, all 20 channels, thesis generator",
    "R1": "+ eligible channels only",
    "R2": "+ held-out calibration threshold",
    "R3": "+ additive injection",
    "R4": "+ retrained generator",
    "R5": "+ deadline measure at false-call probability 0.05",
}
RECON_METRIC = {"PA-F1 >= 0.50": r"PA-$F_1$", "P5 >= 0.50": r"$\mathcal{P}_5$",
                "P20 >= 0.50": r"$\mathcal{P}_{20}$"}


def tab_reconciliation():
    r = pd.read_csv(OUT / "reconciliation.csv")
    lines = []
    seen = set()
    for row in r.itertuples():
        step = row.step.split(" ", 1)[0]
        cells = [ctext(getattr(row, f"contour_d{d}")) for d in DURATIONS]
        label = RECON_LABEL[step] if step not in seen else ""
        seen.add(step)
        lines.append(f"    {step if label else ''} & {label} & {RECON_METRIC[row.metric]} & {row.n_channels} & "
                     + " & ".join(cells) + r" \\")
    write("tab_reconciliation.tex", "\n".join(lines) + "\n")


def tab_validation():
    conf = pd.read_csv(OUT / "validation_confirmatory.csv")
    expl = pd.read_csv(OUT / "validation_exploratory.csv")
    lines = []

    def row(label, r, holm=True):
        if not np.isfinite(r.get("auc_pred", np.nan)):
            return f"    {label} & {int(r['n_anomalies'])}/{int(r['n_channels'])} & \\multicolumn{{6}}{{c}}{{{r.get('note', 'not estimable')}}} \\\\"
        auc = f"{num(r['auc_pred'])} [{r['auc_pred_lo95']:.2f}, {r['auc_pred_hi95']:.2f}]"
        gain = (f"{num(r['brier_gain'], 3, True)} [{num(r['brier_gain_lo95'], 3, True)}, "
                f"{num(r['brier_gain_hi95'], 3, True)}]")
        p1 = r.get("p_H1_holm", r.get("p_H1")) if holm else r.get("p_H1")
        p2 = r.get("p_H2_holm", r.get("p_H2")) if holm else r.get("p_H2")
        return (f"    {label} & {int(r['n_anomalies'])}/{int(r['n_channels'])} & {int(r['n_detected'])} & "
                f"{auc} & {num(r['auc_dist'])} & {gain} & {pval(p1)} & {pval(p2)} \\\\")

    for _, r in conf.iterrows():
        lab = {"primary": "spike train (primary)", "other parametric models": r["model"],
               "contextual-class channels": "spike, contextual channels",
               "grade A under both": "spike, grade A"}[r["family"]]
        lines.append(row(lab, r))
    lines.append(r"    \midrule")
    lines.append(r"    \multicolumn{8}{l}{\emph{set H (exploratory), additive injection}} \\")
    e = expl[(expl.inj == "add") & (expl.subset == "all")]
    for m in ("spike", "learned", "learned_old"):
        r = e[e.model == m]
        if len(r):
            lab = {"spike": "spike train", "learned": "learned (retrained)",
                   "learned_old": "learned (earlier)"}[m]
            lines.append(row(lab, r.iloc[0], holm=False))
    write("tab_validation.tex", "\n".join(lines) + "\n")


def tab_analyses():
    """The two analyses: the 20 held-out channels of the earlier analysis against the
    12 eligible ones (set H), and the 8 ineligible ones, under the same v2 pipeline."""
    ch = pd.read_csv(OUT / "channels.csv")
    dep = pd.read_csv(OUT / "deployable.csv")
    env = pd.read_csv(OUT / "envelope_PL.csv")
    env["L"] = env.L.astype(str)
    echo = pd.read_csv(OUT / "echo_cells.csv")
    held = ch[ch.heldout]
    groups = {"all 20": set(held.chan_id), "eligible (H)": set(held[held.eligible].chan_id),
              "ineligible": set(held[~held.eligible].chan_id)}
    lines = []

    def stat(vals, k=3):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        return f"${vals.mean():.{k}f}$ (${np.median(vals):.{k}f}$)" if len(vals) else "---"

    d = dep[dep.detector == "lstm"]
    for lab, col in (("nominal false-alarm rate, thesis (in-sample) threshold", "fa_fit"),
                     ("nominal false-alarm rate, deployable threshold", "fa_dep")):
        lines.append(f"    {lab} & " + " & ".join(stat(d[d.chan_id.isin(g)][col]) for g in groups.values())
                     + r" \\")
    cells = pd.read_csv(OUT / "cells.csv.gz", usecols=["chan_id", "detector", "inj", "model", "alpha",
                                                        "d", "det_L20_op0.05", "n_faults"])
    for lab, a in (("$\\Psurf_{20}$, step, $\\alphasev = 0.1$", 0.1), ("$\\Psurf_{20}$, step, $\\alphasev = 1$", 1.0)):
        vals = []
        for g in groups.values():
            s = cells[(cells.detector == "lstm") & (cells.inj == "add") & (cells.model == "step")
                      & np.isclose(cells.alpha, a) & (cells.d == 64) & cells.chan_id.isin(g)]
            vals.append(stat(s["det_L20_op0.05"] / s.n_faults))
        lines.append(f"    {lab} & " + " & ".join(vals) + r" \\")
    e = echo[(echo.detector == "lstm") & (echo.thr == "step01") & (echo.inj == "add")
             & (echo.model == "step") & np.isclose(echo.alpha, 1.0) & (echo.d == 64)]
    lines.append("    post-fault alarms per fault (step, $\\alphasev = 1$) & "
                 + " & ".join(stat(e[e.chan_id.isin(g)].excess_alarms_per_fault, 1) for g in groups.values())
                 + r" \\")
    write("tab_analyses.tex", "\n".join(lines) + "\n")


def tab_generator():
    gs = pd.read_csv(OUT / "generator" / "generator_saturation.csv").set_index(["source", "cls"])
    gq = pd.read_csv(OUT / "generator" / "generator_quality.csv")
    q = gq[gq.reference == "eligible"].set_index(["pool", "cls"])
    rows = [("earlier (thesis)", "61 incl.\\ 13 ineligible", "v4_thesis", "synthetic: thesis generator (v4)"),
            ("same data, retrained", "61 incl.\\ 13 ineligible", "v5_all", "synthetic: retrained v5_all"),
            ("eligible data, retrained", "48 eligible", "v5_eligible", "synthetic: retrained v5_eligible")]
    lines = []
    for lab, data, tag, src in rows:
        lines.append(f"    {lab} & {data} & {num(q.loc[(tag, 'point'), 'frechet'])} & "
                     f"{num(q.loc[(tag, 'contextual'), 'frechet'])} & "
                     f"{100 * gs.loc[(src, 'point'), 'saturated']:.1f} & "
                     f"{num(gs.loc[(src, 'point'), 'peak_shape_median'])} \\\\")
    lines.append(r"    \addlinespace")
    for lab, src in (("real, 48 eligible channels", "real: 48 eligible non-held-out"),
                     ("real, 13 ineligible channels", "real: 13 ineligible non-held-out")):
        lines.append(f"    {lab} & --- & --- & --- & {100 * gs.loc[(src, 'point'), 'saturated']:.1f} & "
                     f"{num(gs.loc[(src, 'point'), 'peak_shape_median'])} \\\\")
    write("tab_generator.tex", "\n".join(lines) + "\n")


def main():
    for fn in (tab_contours, tab_reconciliation, tab_validation, tab_analyses, tab_generator):
        try:
            fn()
        except Exception as ex:                      # report and continue
            print(f"  FAILED {fn.__name__}: {ex!r}")


if __name__ == "__main__":
    main()
