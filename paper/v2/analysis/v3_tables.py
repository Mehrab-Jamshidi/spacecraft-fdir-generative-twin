"""
Table rows of the third version of the paper (manuscript/tables/tab3_*.tex).

  tab3_contours        minimum detectable severity, P_20 >= 0.9, mean / lower bound, on
                       the channels that hold every duration (v3_contours.py); cells
                       whose requirement exceeds the spike train's construction
                       ceiling are marked
  tab3_analyses        tab_analyses (v2_tables.py) with neutral labels
  tab3_reconciliation  tab_reconciliation (v2_tables.py), the starting pipeline named
                       as a conventional one and the generators as uncurated/curated
  tab3_validation      tab_validation (v2_tables.py), generators named as above
  tab3_generators      generative fault models compared (v3_generator_compare.py,
                       v3_tstr.py, compute.csv)
Run v2_tables.py first: the relabelled tables are read from its output.
"""
from __future__ import annotations

import pandas as pd

from v2_common import DURATIONS, OUT

OUT3 = OUT.parent / "v3"
TAB = OUT.parents[1] / "tables"
RELABEL = {
    "tab_analyses.tex": [("nominal false-alarm rate, thesis (in-sample) threshold",
                          "nominal false-alarm rate, in-sample threshold")],
    "tab_reconciliation.tex": [("thesis pipeline: blend, in-sample threshold, all 20 channels, thesis generator",
                                "conventional pipeline: blend injection, in-sample threshold, all 20 channels, "
                                "uncurated generator"),
                               ("+ retrained generator", "+ curated generator")],
    "tab_validation.tex": [("learned (retrained)", "WGAN-GP, curated"), ("learned (earlier)", "WGAN-GP, uncurated")],
}


def write(name, body):
    (TAB / name).write_text(body, encoding="utf-8")
    print("  wrote", name)


def paired_postfault_row():
    """Post-fault alarms per fault of the LSTM (additive step, alpha = 1, d = 64), as
    the paired excess over the clean stream at the same steps (v3_echo_paired.py),
    for the 20 held-out channels, the eligible ones and the ineligible ones."""
    ch = pd.read_csv(OUT / "channels.csv").set_index("chan_id")
    e = pd.read_csv(OUT3 / "echo_paired_cells.csv")
    e = e[(e.detector == "lstm") & (e.inj == "add") & (e.model == "step") & (e.alpha == 1.0) & (e.d == 64)]
    e = e[e.chan_id.isin(ch.index[ch.heldout])].set_index("chan_id").paired_excess
    groups = (e, e[ch.loc[e.index].eligible.to_numpy()], e[~ch.loc[e.index].eligible.to_numpy()])
    cells = " & ".join(f"${g.mean():.1f}$ (${g.median():.1f}$)" for g in groups)
    return rf"    post-fault alarms per fault (step, $\alphasev = 1$), paired with the clean stream & {cells} \\"


def grade_a_exact(t):
    """Grade-A subset (14 anomalies, 3 detections): its H1 p-value is the exact
    permutation p (v3_validation_checks.py), Holm-adjusted within the subset's family
    {H1, H2}, instead of the channel bootstrap, which is unreliable with three
    detections. Marked with an asterisk, explained in the table's footnote."""
    v = pd.read_csv(OUT3 / "validation_checks.csv")
    ga = v[(v.model == "spike") & (v.subset == "I_gradeA_both") & (v.placement == "pred")].iloc[0]
    assert ga.p_method == "exact", ga.p_method
    lines = t.splitlines()
    k = [i for i, l in enumerate(lines) if l.strip().startswith("spike, grade A &")]
    assert len(k) == 1
    cells = lines[k[0]].rstrip().removesuffix(r"\\").split("&")
    assert cells[-2].strip() == "$<0.001$", cells[-2]          # the bootstrap value replaced
    cells[-2] = f" ${min(1.0, 2 * ga.p_perm):.3f}^{{\\ast}}$ "  # Holm over {H1, H2}: smaller p x 2
    lines[k[0]] = "&".join(cells) + r"\\"
    return "\n".join(lines) + "\n"


def relabel():
    for src, subs in RELABEL.items():
        t = (TAB / src).read_text(encoding="utf-8")
        for a, b in subs:
            assert a in t, (src, a)
            t = t.replace(a, b)
        if src == "tab_analyses.tex":
            lines = t.splitlines()
            k = [i for i, l in enumerate(lines) if l.strip().startswith("post-fault alarms per fault")]
            assert len(k) == 1
            lines[k[0]] = paired_postfault_row()
            t = "\n".join(lines) + "\n"
        if src == "tab_validation.tex":
            t = grade_a_exact(t)
        assert "thesis" not in t and "retrained" not in t and "earlier" not in t, src
        write(src.replace("tab_", "tab3_"), t)


def cell(r):
    m, lcb = r.txt_mean, r.txt_lcb95
    mark = r"$^{\dagger}$" if r.unreachable_by_construction else ""
    f = lambda s: "$>3$" if s.startswith(">") else f"${s}$"  # noqa: E731
    return f"{f(m)}\\,/\\,{f(lcb)}{mark}"


def contours():
    c = pd.read_csv(OUT3 / "contours_common.csv")
    c = c[(c.L == 20) & (c.p0 == 0.05) & (c.preq == 0.9)]
    lines = []
    for det, name in (("lstm", "LSTM"), ("vaee", "VAE (ELBO)")):
        for i, m in enumerate(("step", "ramp", "spike", "noise", "learned")):
            s = c[(c.detector == det) & (c.model == m)].set_index("d").loc[list(DURATIONS)]
            n = int(s.n_channels.max())
            lines.append(f"    {name if i == 0 else ''} & {m} ({n}) & "
                         + " & ".join(cell(r) for r in s.itertuples()) + r" \\")
        if det == "lstm":
            lines.append(r"    \addlinespace")
    write("tab3_contours.tex", "\n".join(lines) + "\n")


def generators():
    g = pd.read_csv(OUT3 / "generator_compare.csv")
    t = pd.read_csv(OUT3 / "tstr_summary.csv").set_index("source")
    # within-channel AUC of the same classifiers (v3_tstr_controls.py)
    wc = pd.read_csv(OUT3 / "tstr_controls.csv")
    wc = wc[wc.metric == "within-channel AUC"].set_index("source")

    def within(src):
        r = wc.loc[src]
        return f"${r.value:.2f}$ [{r.lo95:.2f}, {r.hi95:.2f}]"

    comp = pd.read_csv(OUT3 / "generator" / "compute.csv")
    order = [("WGAN-GP uncurated", "WGAN-GP, uncurated", "WGAN-GP uncurated"),
             ("WGAN-GP curated", "WGAN-GP, curated", "WGAN-GP curated"),
             ("DDPM curated", "DDPM, curated", "DDPM")]
    lines = []
    for cls in ("point", "contextual"):
        lines.append(rf"    \multicolumn{{9}}{{l}}{{\emph{{{cls} windows}}}} \\")
        for pool, label, _ in order:
            r = g[(g.pool == pool) & (g.cls == cls)].iloc[0]
            lines.append(f"    {label} & ${r.frechet_train:.2f}$ & ${r.frechet_heldout:.2f}$ & "
                         f"${r.disc_score:.2f}$ & ${r.precision_train:.2f}$ & ${r.recall_train:.2f}$ & "
                         f"${r.coverage_heldout:.2f}$ & ${100 * r.share_near_copies:.0f}$ & "
                         f"${100 * r.saturated:.1f}$ \\\\")
        r = g[(g.pool == "REAL training") & (g.cls == cls)].iloc[0]
        lines.append(f"    real training windows & --- & ${r.frechet_heldout:.2f}$ & --- & --- & --- & "
                     f"${r.coverage_heldout:.2f}$ & --- & ${100 * r.saturated:.1f}$ \\\\")
    write("tab3_generators.tex", "\n".join(lines) + "\n")
    # cost and training usefulness, one row per model
    rows = []
    for _, label, tsrc in order:
        model = "DDPM" if label.startswith("DDPM") else "WGAN-GP"
        cc = comp[comp.model == model]
        tr = t.loc[tsrc] if tsrc in t.index else None
        cost = (f"${cc.train_seconds.sum() / 60:.0f}$ & ${1000 * cc.sample_seconds.sum() / cc.n_sampled.sum():.2g}$ & "
                f"${cc.params.iloc[0] / 1e6:.2f}$") if label != "WGAN-GP, uncurated" else "--- & --- & ---"
        rows.append(f"    {label} & {cost} & ${tr.auc_seed_mean:.2f}$ [{tr.lo95:.2f}, {tr.hi95:.2f}] & "
                    f"{within(tsrc)} \\\\")
    for src, label in (("parametric", "parametric faults"), ("real", "real anomalies (set I)"),
                       ("real + WGAN-GP curated", "real + WGAN-GP, curated"), ("real + DDPM", "real + DDPM")):
        tr = t.loc[src]
        rows.append(f"    {label} & --- & --- & --- & ${tr.auc_seed_mean:.2f}$ [{tr.lo95:.2f}, {tr.hi95:.2f}] & "
                    f"{within(src)} \\\\")
    write("tab3_generators_use.tex", "\n".join(rows) + "\n")


def main():
    relabel()
    contours()
    if (OUT3 / "generator_compare.csv").exists() and (OUT3 / "tstr_summary.csv").exists():
        generators()


if __name__ == "__main__":
    main()
