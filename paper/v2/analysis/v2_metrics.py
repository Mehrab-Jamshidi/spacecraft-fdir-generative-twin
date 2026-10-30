"""
v2 metrics (protocol sections 4, 7, 9): from the stored scores of v2_campaign.py,
compute for every channel, score and (injection, fault model, alpha, d) cell:

  * thresholds: T-dep (k=3 on the calibration block), T-fit (k=3 in-sample on
    the fit block, the paper's rule, diagnostic), T-op(L, P0) (controlled
    false-call probability on the clean stream), T-step(0.01);
  * per-fault detection: within L steps of onset (L = 5, 10, 20) at T-op and at
    T-dep / T-fit; before the fault ends at T-op(d - 1, P0) (exploratory
    addition); anywhere inside the fault; alarms in the 64-step post-fault
    window; excess alarms in the 48 steps before onset (first fault of each
    stream, which has no earlier fault);
  * per-stream confusion counts (point-wise, point-adjust, post-fault-excluded)
    at T-dep, T-fit and T-step(0.01), summed over the cell's streams, plus the
    mean per-stream F1 exactly as the paper averaged it.

Point-adjust here is the convention of Xu et al. (2018), adopted for SMAP/MSL by
Su et al. (2019); it is NOT Hundman et al.'s event-level rule.

  * detection (within 5 / 20 steps at T-op, before the fault ends) as a function
    of the realised fault amplitude, binned (amendment A4).

Outputs results/v2/channels.csv, results/v2/cells.csv.gz, results/v2/amp_detection.csv.gz
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v2_common import (ALPHAS_ADD, ALPHAS_BLEND, DURATIONS, MARGIN, OUT, POSTFAULT,
                       RAW, blocks, k3, t_op, t_step)

INJ_NAME = {0: "add", 1: "blend"}
MODEL_NAME = {0: "step", 1: "ramp", 2: "spike", 3: "noise", 4: "learned", 5: "learned_old"}
DETS = ("lstm", "vaec", "vaee", "vaeold")
# realised fault amplitude (peak |injected - clean| in the 21-step deadline window,
# z-units): bin edges for detection-versus-amplitude curves
AMP_BINS = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0, np.inf])
LS = (5, 10, 20)
P0S = (0.05, 0.01)
F1_THR = ("dep", "fit", "step01")
PRE = 48


def window_hit_rate(scores, w, thr):
    """Fraction of sliding w-step windows (over defined scores) holding an alarm."""
    v = scores[np.isfinite(scores)]
    if len(v) < w:
        return np.nan
    a = np.concatenate([[0], np.cumsum(v > thr)])
    return float(((a[w:] - a[:-w]) > 0).mean())


def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 0.0


def channel_metrics(chan: str):
    z = dict(np.load(RAW / f"{chan}.npz"))
    info = json.loads((RAW / f"{chan}.json").read_text())
    dets = DETS
    info_e = info["vae_elbo"]
    meta, amp = z["meta"], z["amp"]
    a_blk, b_blk = blocks(info["n_train"])
    n = int(info["n_clean"])
    ch_row = dict(chan_id=chan, heldout=info["heldout"], eligible=info["eligible"],
                  reasons=info["reasons"], cls=info["cls"], spacecraft=info["spacecraft"],
                  n_train=info["n_train"], n_clean=n, n_test=info["n_test"],
                  lstm_epochs=info["lstm"]["epochs_run"], lstm_best_epoch=info["lstm"]["best_epoch"],
                  lstm_es_mse=info["lstm"]["es_mse"], lstm_es_var=info["lstm"]["es_var"],
                  lstm_es_persist=info["lstm"]["es_persistence_mse"],
                  vae_epochs=info["vae"]["epochs_run"], vae_best_epoch=info["vae"]["best_epoch"],
                  vae_es_recon=info["vae"]["es_recon_mse"], vae_es_zero=info["vae"]["es_mse_zero"],
                  vae_es_winmean=info["vae"]["es_mse_window_mean"],
                  vae_active_dims=info["vae"]["active_dims"])
    ch_row.update(vaee_best_epoch=info_e["best_epoch"], vaee_es_recon=info_e["es_recon_mse"],
                  vaee_active_dims=info_e["active_dims"])
    cells, amp_rows = [], []
    for det in dets:
        cs = z[f"{det}_clean"].astype(np.float64)
        tr = z[f"{det}_train"].astype(np.float64)
        reg = z[f"reg_{det}"]
        thr = {"dep": k3(tr[b_blk:]), "fit": k3(tr[:a_blk]), "step01": t_step(cs, 0.01)}
        for L in LS:
            for p0 in P0S:
                thr[f"op{L}_{p0}"] = t_op(cs, L, p0)
        # exploratory addition (not in the protocol): deadline = the fault's own
        # length, i.e. detection before the fault ends, at the threshold where a
        # nominal d-step window holds an alarm with probability P0
        for d_ in DURATIONS:
            for p0 in P0S:
                thr[f"opfull{d_}_{p0}"] = t_op(cs, d_ - 1, p0)
        # nominal behaviour of each threshold on the clean stream
        for key in ("dep", "fit", "step01"):
            v = cs[np.isfinite(cs)]
            ch_row[f"{det}_thr_{key}"] = thr[key]
            ch_row[f"{det}_fa_step_{key}"] = float((v > thr[key]).mean())
            for L in LS:
                ch_row[f"{det}_p0_L{L}_{key}"] = window_hit_rate(cs, L + 1, thr[key])
        for L in LS:
            for p0 in P0S:
                ch_row[f"{det}_thr_op{L}_{p0}"] = thr[f"op{L}_{p0}"]
                ch_row[f"{det}_p0_L{L}_op{L}_{p0}"] = window_hit_rate(cs, L + 1, thr[f"op{L}_{p0}"])
        for d_ in DURATIONS:
            for p0 in P0S:
                ch_row[f"{det}_p0_full{d_}_{p0}"] = window_hit_rate(cs, d_, thr[f"opfull{d_}_{p0}"])

        a0 = {k: (cs > thr[k]) for k in F1_THR}
        A0 = {k: int(a0[k].sum()) for k in F1_THR}

        for d in DURATIONS:
            sel = np.where(meta[:, 3] == d)[0]
            if len(sel) == 0:
                continue
            Lr = d + 2 * MARGIN
            R = np.stack([reg[o:o + Lr] for o in meta[sel, 9]]).astype(np.float64)
            Rm = np.where(np.isnan(R), -np.inf, R)
            Fm = Rm[:, MARGIN:MARGIN + d]
            Em = Rm[:, MARGIN + d:MARGIN + d + POSTFAULT]
            Pm = Rm[:, MARGIN - PRE:MARGIN]
            fmax_full = Fm.max(axis=1)
            fmax_L = {L: Fm[:, :min(L, d - 1) + 1].max(axis=1) for L in LS}
            taus, r0s = meta[sel, 6], meta[sel, 7]
            pre_clean = np.stack([cs[t - PRE:t] for t in taus])
            pf = {}
            for L in LS:
                for p0 in P0S:
                    pf[f"det_L{L}_op{p0}"] = fmax_L[L] > thr[f"op{L}_{p0}"]
                for key in ("dep", "fit"):
                    pf[f"det_L{L}_{key}"] = fmax_L[L] > thr[key]
            for p0 in P0S:
                pf[f"det_full_op{p0}"] = fmax_full > thr[f"opfull{d}_{p0}"]
            for key in F1_THR:
                pf[f"hit_{key}"] = fmax_full > thr[key]
                pf[f"post_{key}"] = (Em > thr[key]).sum(axis=1)
                pf[f"preexcess_{key}"] = ((Pm > thr[key]).sum(axis=1)
                                          - (pre_clean > thr[key]).sum(axis=1))
            first = meta[sel, 5] == 0

            # ---- detection versus realised fault amplitude (causal scores only)
            if det != "vaeold":
                a20 = amp[sel, 0].astype(np.float64)
                bins = np.digitize(a20, AMP_BINS) - 1
                for inj_c in np.unique(meta[sel, 0]):
                    for mc in np.unique(meta[sel, 1]):
                        m_ = (meta[sel, 0] == inj_c) & (meta[sel, 1] == mc)
                        for bi in np.unique(bins[m_]):
                            mm = m_ & (bins == bi)
                            amp_rows.append(dict(
                                chan_id=chan, detector=det, inj=INJ_NAME[int(inj_c)],
                                model=MODEL_NAME[int(mc)], d=d, amp_lo=AMP_BINS[bi],
                                amp_hi=AMP_BINS[bi + 1], n=int(mm.sum()),
                                amp_mean=float(a20[mm].mean()),
                                det20=int(pf["det_L20_op0.05"][mm].sum()),
                                det5=int(pf["det_L5_op0.05"][mm].sum()),
                                detfull=int(pf["det_full_op0.05"][mm].sum())))

            # ---- stream-level confusion counts (union of the three regions)
            keys = meta[sel][:, [0, 1, 2, 4]]                 # inj, model, ai, rep
            order = np.lexsort((meta[sel, 5], keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
            stream_rows = []
            for s0 in range(0, len(order), 3):
                idx3 = order[s0:s0 + 3]
                if len(idx3) < 3:
                    continue
                t3 = taus[idx3]
                u_lo, u_hi = int(r0s[idx3].min()), int(r0s[idx3].max()) + Lr
                span = np.full(u_hi - u_lo, np.nan)
                for j in idx3:
                    span[r0s[j] - u_lo:r0s[j] - u_lo + Lr] = R[j]
                # steps inside the union that are covered by some region
                cover = np.zeros(len(span), bool)
                for j in idx3:
                    cover[r0s[j] - u_lo:r0s[j] - u_lo + Lr] = True
                yF = np.zeros(len(span), bool)
                yE = np.zeros(len(span), bool)
                for t in t3:
                    yF[t - u_lo:t - u_lo + d] = True
                    yE[t - u_lo + d:t - u_lo + d + POSTFAULT] = True
                rec = {}
                for key in F1_THR:
                    aU = np.where(cover, span > thr[key], False)
                    a0U = a0[key][u_lo:u_hi] & cover
                    tp = int((aU & yF).sum())
                    fn = 3 * d - tp
                    fp = A0[key] - int(a0U.sum()) + int((aU & ~yF).sum())
                    tn = (n - 3 * d) - fp
                    fpE = int((aU & yE).sum())
                    tp_pa = sum(d for t in t3 if aU[t - u_lo:t - u_lo + d].any())
                    fn_pa = 3 * d - tp_pa
                    rec[key] = (tp, fn, fp, tn, fpE, tp_pa, fn_pa)
                stream_rows.append((tuple(keys[idx3[0]]), rec))

            # ---- aggregate per cell (inj, model, ai)
            cell_keys = sorted({k[:3] for k, _ in stream_rows})
            for ck in cell_keys:
                inj, model, ai = (int(v) for v in ck)
                fsel = (meta[sel, 0] == inj) & (meta[sel, 1] == model) & (meta[sel, 2] == ai)
                alphas = ALPHAS_ADD if inj == 0 else ALPHAS_BLEND
                row = dict(chan_id=chan, detector=det, inj=INJ_NAME[inj],
                           model=MODEL_NAME[model], alpha=alphas[ai], d=d,
                           n_faults=int(fsel.sum()))
                af = amp[sel][fsel].astype(np.float64)       # realised fault component
                row.update(amp_peak20_mean=float(af[:, 0].mean()), amp_peak_mean=float(af[:, 1].mean()),
                           amp_rms_mean=float(af[:, 2].mean()),
                           amp_step_into_fault_mean=float(af[:, 4].mean()))
                for k_, v_ in pf.items():
                    if k_.startswith("preexcess"):
                        row[k_ + "_first_mean"] = float(v_[fsel & first].mean())
                    elif k_.startswith("post"):
                        row[k_ + "_mean"] = float(v_[fsel].mean())
                    else:
                        row[k_] = int(v_[fsel].sum())
                srs = [rec for k_, rec in stream_rows if tuple(int(v) for v in k_[:3]) == ck]
                row["n_streams"] = len(srs)
                for key in F1_THR:
                    arr = np.array([r[key] for r in srs])          # (S, 7)
                    tp, fn, fp, tn, fpE, tp_pa, fn_pa = arr.sum(axis=0)
                    row.update({f"{key}_tp": int(tp), f"{key}_fn": int(fn), f"{key}_fp": int(fp),
                                f"{key}_tn": int(tn), f"{key}_fpE": int(fpE),
                                f"{key}_tp_pa": int(tp_pa), f"{key}_fn_pa": int(fn_pa),
                                f"{key}_nE": int(len(srs) * 3 * POSTFAULT)})
                    # the paper's way: F1 per stream, then the mean over streams
                    row[f"{key}_f1pw_mean"] = float(np.mean([f1(r[0], r[2], r[1]) for r in arr]))
                    row[f"{key}_f1pa_mean"] = float(np.mean([f1(r[5], r[2], r[6]) for r in arr]))
                    row[f"{key}_f1pw_noecho_mean"] = float(np.mean([f1(r[0], r[2] - r[4], r[1]) for r in arr]))
                    row[f"{key}_f1pa_noecho_mean"] = float(np.mean([f1(r[5], r[2] - r[4], r[6]) for r in arr]))
                cells.append(row)
    return ch_row, cells, amp_rows


def main():
    files = sorted(f for f in RAW.glob("*.npz") if not f.stem.endswith("_vaee"))
    ch_rows, cell_rows, amp_rows = [], [], []
    for f in files:
        chan = f.stem
        c, cells, ar = channel_metrics(chan)
        ch_rows.append(c)
        cell_rows += cells
        amp_rows += ar
        print(f"  {chan:<5} cells {len(cells)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ch_rows).to_csv(OUT / "channels.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(OUT / "cells.csv.gz", index=False)
    pd.DataFrame(amp_rows).to_csv(OUT / "amp_detection.csv.gz", index=False)
    print(f"wrote channels.csv ({len(ch_rows)}) and cells.csv.gz ({len(cell_rows)})")


if __name__ == "__main__":
    main()
