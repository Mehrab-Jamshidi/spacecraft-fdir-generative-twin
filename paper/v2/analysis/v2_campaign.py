"""
v2 campaign (notes/protocol_v2_2026-10-02.md, sections 1-6, with the amendments of
notes/protocol_v2_amendments.md that follow Prof. Colagrossi's comments of
2 October 2026).

For every channel in the campaign set (all 20 held-out channels, eligible or not,
plus the eligible non-held-out channels):
  1. train the LSTM and two VAEs (thesis loss, standard ELBO) on the fit block,
     early-stop on the early-stopping block (best weights restored);
  2. score the training split, the clean evaluation stream and the full test
     split with four scores: LSTM, causal VAE ('vaec', thesis loss), causal VAE
     ('vaee', standard ELBO) and the paper's non-causal VAE score ('vaeold',
     diagnostic only);
  3. inject faults (additive and blend; 4 parametric models, plus on held-out
     channels the learned model from the generator retrained on eligible
     channels ('learned') and from the thesis generator ('learned_old')),
     5 durations, the severity grid of each injection type, 10 replicates x 3
     faults, with common random numbers;
  4. store, for every fault, the scores on [tau - 80, tau + d + 80) and the
     realised fault component (injected minus clean signal): peak in the first
     21 steps, peak, RMS, value at onset, and the step into the fault.
     Outside the stored regions an injected stream's scores equal the clean
     stream's; this is checked on the stored margins.

No threshold is applied here; every metric is computed afterwards
(v2_metrics.py), so threshold or labelling choices never require a rerun.

USAGE  python analysis/v2_campaign.py [--channels A-8,B-1] [--reps 10] [--force]
Output results/v2/raw/<chan>.npz, results/v2/raw/<chan>.json, results/v2/campaign_log.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from v2_common import (ALPHAS_ADD, ALPHAS_BLEND, BATCH, DEVICE, DURATIONS, EPOCHS, INJ_CODE,
                       LOOKBACK, LR, MARGIN, MODEL_CODE, N_INJ, N_REP, OUT, PARAMETRIC,
                       PATIENCE, RAW, SCALE, SEED, VAE, VAE_TRAIN_STEP, WINDOW, _predict_lstm,
                       _vae_err, apply_fault, blocks, channel_class, clean_stream, eligibility,
                       labels_table, learned_pool, load_channel, lstm_scores, onset_rng,
                       parse_windows, sample_onsets, split_table, train_lstm, train_vae,
                       vae_scores_causal, vae_scores_old, waveform, waveform_rng)
from _paths import REPO

MODEL_CODE_EXT = {**MODEL_CODE, "learned_old": 5}
POOL_NEW = OUT / "generator" / "gan_v5_eligible_synth_{}.npy"
POOL_OLD = REPO / "data" / "synthetic" / "gan_v4_clean_synth_{}.npy"
CAUSAL = ("lstm", "vaec", "vaee")


# ---------------------------------------------------------------- VAE with the standard ELBO
def elbo(m, x):
    xh, mu, lv = m(x)
    kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp())
    return (0.5 * ((xh - x) ** 2).sum(1) + kl.sum(1)).mean()


def train_vae_elbo(train):
    """v2_common.train_vae with the standard evidence lower bound (beta = 1,
    unit-variance Gaussian decoder) as training and validation loss. The thesis
    loss (per-element mean MSE + per-dimension mean KL) weighs the KL term four
    times more and collapses the posterior (v2_vae_check.py)."""
    a, b = blocks(len(train))
    starts = np.arange(0, a - WINDOW + 1, VAE_TRAIN_STEP)
    Wf = np.stack([train[s:s + WINDOW] for s in starts]).astype(np.float32)
    ends = np.arange(WINDOW - 1, len(train))
    Wv = sliding_window_view(train, WINDOW)[(ends >= a) & (ends < b)].astype(np.float32)
    trl = DataLoader(TensorDataset(torch.from_numpy(Wf)), batch_size=BATCH, shuffle=True)
    m = VAE().to(DEVICE)
    opt = optim.Adam(m.parameters(), lr=LR)
    xv = torch.from_numpy(np.ascontiguousarray(Wv)).to(DEVICE)
    best, pc, best_state, best_ep, ep = float("inf"), 0, None, -1, 0
    for ep in range(EPOCHS):
        m.train()
        for (xb,) in trl:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            elbo(m, xb).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = elbo(m, xv).item()
        if vl < best - 1e-6:
            best, pc, best_ep = vl, 0, ep
            best_state = copy.deepcopy(m.state_dict())
        else:
            pc += 1
            if pc >= PATIENCE:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        mu, lv = m.encode(xv)
        rec = float(((m.decode(mu) - xv) ** 2).mean().item())
        kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).mean(0).cpu().numpy()
    Wv64 = Wv.astype(np.float64)
    return m, dict(epochs_run=ep + 1, best_epoch=best_ep + 1, best_es_loss=best,
                   es_recon_mse=rec, es_mse_zero=float(np.mean(Wv64 ** 2)),
                   es_mse_window_mean=float(np.mean((Wv64 - Wv64.mean(1, keepdims=True)) ** 2)),
                   kl_per_dim=[round(float(k), 5) for k in kl], active_dims=int((kl > 0.01).sum()))


# ---------------------------------------------------------------- learned waveforms
def learned_segments(pool, d, rng):
    """The generator waveform of one fault in two forms, from the SAME random draws
    as v2_common.generator_segment:
      paper      windows concatenated as they are (the paper's rule; level jumps
                 at every 64-step junction), used by the blend injection;
      continuous each further window shifted to start at the previous window's
                 last value, used by the additive injection (amendment A2: no
                 artificial discontinuity inside the fault)."""
    scaled = pool * SCALE
    W = scaled.shape[1]
    if d <= W:
        g = scaled[rng.integers(len(scaled)), :d].astype(np.float32).copy()
        return g, g.copy()
    k = (d + W - 1) // W
    idx = rng.integers(0, len(scaled), size=k)
    parts = [scaled[i].astype(np.float64) for i in idx]
    cont = [parts[0]]
    for p in parts[1:]:
        cont.append(p - p[0] + cont[-1][-1])
    return (np.concatenate(parts)[:d].astype(np.float32),
            np.concatenate(cont)[:d].astype(np.float32))


# ---------------------------------------------------------------- scoring
def vaeold_from_errors(e: np.ndarray, n: int) -> np.ndarray:
    """Vectorised equivalent of v2_common.vae_scores_old given the per-window
    errors e of the stride-16 windows of one stream of length n."""
    out = np.zeros(n, np.float32)
    K = len(e)
    if K == 0:
        return out
    pad = np.concatenate([np.full(3, -np.inf, np.float32), e.astype(np.float32),
                          np.full(3, -np.inf, np.float32)])
    block = sliding_window_view(pad, 4).max(axis=1)          # blocks 0 .. K+2
    cover = min(n, VAE_TRAIN_STEP * (K - 1) + WINDOW)
    out[:cover] = np.repeat(block, VAE_TRAIN_STEP)[:cover]
    return out


def _scatter(err, shapes):
    out, i = [], 0
    for (m, ok) in shapes:
        r = np.full(m, np.nan, np.float32)
        r[ok] = err[i:i + ok.sum()]
        i += ok.sum()
        out.append(r)
    return out


def score_cell(lstm, vaes, streams, taus, d):
    """Scores on the fault regions of a list of injected streams: LSTM, each causal
    VAE in `vaes` and the old (non-causal) score of vaes['vaec']. Returns a dict of
    flat arrays (regions concatenated stream-major, fault-minor) and the region
    start indices."""
    Xl, tl_idx, Wv, tv_idx, starts = [], [], [], [], []
    old_err_inputs, old_K = [], []
    for x, tt in zip(streams, taus):
        W65 = sliding_window_view(x, LOOKBACK + 1)
        W64 = sliding_window_view(x, WINDOW)
        for tau in tt:
            t = np.arange(tau - MARGIN, tau + d + MARGIN)
            starts.append(tau - MARGIN)
            ok_l, ok_v = t >= LOOKBACK, t >= WINDOW - 1
            Xl.append(W65[t[ok_l] - LOOKBACK])
            tl_idx.append((len(t), ok_l))
            Wv.append(W64[t[ok_v] - (WINDOW - 1)])
            tv_idx.append((len(t), ok_v))
        st = np.arange(0, len(x) - WINDOW + 1, VAE_TRAIN_STEP)
        old_err_inputs.append(np.stack([x[s:s + WINDOW] for s in st]))
        old_K.append(len(st))
    out = {}
    Xcat = np.concatenate(Xl)
    out["lstm"] = _scatter((_predict_lstm(lstm, Xcat[:, :LOOKBACK]) - Xcat[:, LOOKBACK]) ** 2, tl_idx)
    Wcat = np.concatenate(Wv)
    for name, vae in vaes.items():
        out[name] = _scatter(_vae_err(vae, Wcat), tv_idx)
    eo = _vae_err(vaes["vaec"], np.concatenate(old_err_inputs))
    ro, i = [], 0
    for x, tt, K in zip(streams, taus, old_K):
        s_old = vaeold_from_errors(eo[i:i + K], len(x))
        i += K
        for tau in tt:
            ro.append(s_old[tau - MARGIN:tau + d + MARGIN])
    out["vaeold"] = ro
    return {k: np.concatenate(v) for k, v in out.items()}, starts


def fault_amplitude(x, clean, tau, d):
    """Realised fault component delta = injected - clean on [tau, tau + d):
    peak |delta| over the first min(21, d) steps (the 20-step deadline window),
    peak |delta|, RMS of delta, delta at onset, and the absolute step into the
    fault |x(tau) - x(tau - 1)| of the injected stream."""
    delta = x[tau:tau + d].astype(np.float64) - clean[tau:tau + d].astype(np.float64)
    return [float(np.abs(delta[:min(21, d)]).max()), float(np.abs(delta).max()),
            float(np.sqrt(np.mean(delta ** 2))), float(delta[0]),
            float(abs(float(x[tau]) - float(x[tau - 1])))]


# ---------------------------------------------------------------- one channel
def run_channel(row, idx, heldout, pools_new, pools_old, n_rep, log):
    chan = row.chan_id
    t0 = time.time()
    train, test = load_channel(chan)
    seqs = parse_windows(row.anomaly_sequences)
    a0, b0 = clean_stream(test, seqs)
    clean = test[a0:b0].copy()
    elig = eligibility(train, clean)

    torch.manual_seed(SEED + idx)
    np.random.seed(SEED + idx)
    lstm, info_l = train_lstm(train)
    torch.manual_seed(SEED + idx)
    vae, info_v = train_vae(train)
    torch.manual_seed(SEED + idx)
    vae_e, info_e = train_vae_elbo(train)
    vaes = {"vaec": vae, "vaee": vae_e}
    t_train = time.time() - t0

    base = {}
    for name, sig in (("train", train), ("clean", clean), ("test", test)):
        base[f"lstm_{name}"] = lstm_scores(lstm, sig)
        base[f"vaec_{name}"] = vae_scores_causal(vae, sig)
        base[f"vaee_{name}"] = vae_scores_causal(vae_e, sig)
        base[f"vaeold_{name}"] = vae_scores_old(vae, sig)

    models = list(PARAMETRIC) + (["learned", "learned_old"] if heldout else [])
    pool_of = {"learned": learned_pool(row["class"], *pools_new) if heldout else None,
               "learned_old": learned_pool(row["class"], *pools_old) if heldout else None}
    meta, amp, reg = [], [], {"lstm": [], "vaec": [], "vaee": [], "vaeold": []}
    offset, infeasible = 0, []
    for inj, alphas in (("add", ALPHAS_ADD), ("blend", ALPHAS_BLEND)):
        for d in DURATIONS:
            onsets = [sample_onsets(len(clean), d, onset_rng(idx, d, r)) for r in range(n_rep)]
            if any(o is None for o in onsets):
                infeasible.append((inj, d))
                continue
            for model in models:
                base_model = "learned" if model.startswith("learned") else model
                g = []
                for r in range(n_rep):
                    gr = []
                    for k in range(N_INJ):
                        rng = waveform_rng(idx, base_model, d, r, k)   # same draws for both pools
                        if base_model == "learned":
                            gp, gc = learned_segments(pool_of[model], d, rng)
                            gr.append(gc if inj == "add" else gp)
                        else:
                            gr.append(waveform(model, d, rng, None))
                    g.append(gr)
                for ai, alpha in enumerate(alphas):
                    streams = []
                    for r in range(n_rep):
                        x = clean.copy()
                        for k, tau in enumerate(onsets[r]):
                            apply_fault(x, tau, g[r][k], alpha, inj, base_model)
                        streams.append(x)
                        for tau in onsets[r]:
                            amp.append(fault_amplitude(x, clean, tau, d))
                    sc, starts = score_cell(lstm, vaes, streams, onsets, d)
                    for k_ in reg:
                        reg[k_].append(sc[k_])
                    q = 0
                    for r in range(n_rep):
                        for k, tau in enumerate(onsets[r]):
                            L = d + 2 * MARGIN
                            meta.append([INJ_CODE[inj], MODEL_CODE_EXT[model], ai, d, r, k,
                                         tau, starts[q], L, offset])
                            offset += L
                            q += 1

    meta = np.asarray(meta, dtype=np.int64)
    amp = np.asarray(amp, dtype=np.float32)
    reg = {k: np.concatenate(v).astype(np.float32) for k, v in reg.items()}

    # ---- correctness check: at stored steps outside EVERY fault's influence zone
    # [tau_j, tau_j + d + 64) of the same stream, the injected-stream scores must
    # equal the clean-stream scores (causal scores only). Margins may overlap a
    # neighbouring fault's zone; there the stored value is the true faulted score.
    max_dev = {k: 0.0 for k in CAUSAL}
    groups = {}
    for i_, k_ in enumerate(map(tuple, meta[:, :5])):
        groups.setdefault(k_, []).append(i_)
    for gi, (k_, rows_) in enumerate(groups.items()):
        if gi % 7:                                  # every 7th stream is enough
            continue
        d = int(k_[3])
        zone = np.zeros(len(clean), bool)
        for i_ in rows_:
            tau = int(meta[i_, 6])
            zone[tau:tau + d + 64] = True
        for det in max_dev:
            cs = base[f"{det}_clean"]
            scale = float(np.nanpercentile(cs, 99)) + 1e-12
            for i_ in rows_:
                r0, L, off = (int(v) for v in meta[i_, 7:10])
                seg, ref = reg[det][off:off + L], cs[r0:r0 + L]
                ok = ~zone[r0:r0 + L] & np.isfinite(seg) & np.isfinite(ref)
                if ok.any():
                    max_dev[det] = max(max_dev[det], float(np.max(np.abs(seg[ok] - ref[ok])) / scale))

    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RAW / f"{chan}.npz", meta=meta, amp=amp,
        **{f"reg_{k}": v for k, v in reg.items()},
        clean_bounds=np.array([a0, b0]), seqs=np.asarray(seqs, dtype=np.int64).reshape(-1, 2),
        **base)
    info = dict(chan_id=chan, label_row=int(idx), heldout=bool(heldout),
                cls=channel_class(row["class"]), label_class=str(row["class"]),
                spacecraft=str(row.spacecraft), n_train=len(train), n_test=len(test),
                n_clean=len(clean), **elig,
                lstm=info_l, vae=info_v, vae_elbo=info_e,
                learned_pools={"learned": POOL_NEW.name, "learned_old": POOL_OLD.name},
                amp_columns=["peak20", "peak", "rms", "first", "step_into_fault"],
                infeasible=[list(x) for x in infeasible],
                n_faults=int(len(meta)), max_rel_dev_outside_region=max_dev,
                train_seconds=round(t_train, 1), total_seconds=round(time.time() - t0, 1))
    (RAW / f"{chan}.json").write_text(json.dumps(info, indent=1))
    log.append(dict(chan_id=chan, heldout=heldout, eligible=elig["eligible"],
                    n_faults=len(meta), lstm_epochs=info_l["epochs_run"],
                    vae_epochs=info_v["epochs_run"], vaee_epochs=info_e["epochs_run"],
                    **{f"dev_{k}": v for k, v in max_dev.items()},
                    seconds=round(time.time() - t0, 1)))
    print(f"  {chan:<5} heldout={int(heldout)} eligible={int(elig['eligible'])} "
          f"faults={len(meta):5d}  lstm ep {info_l['epochs_run']:3d} (best {info_l['best_epoch']:3d})  "
          f"vae ep {info_v['epochs_run']:3d}  vae-elbo ep {info_e['epochs_run']:3d} "
          f"act {info_e['active_dims']}  dev {max_dev['lstm']:.1e}/{max_dev['vaec']:.1e}/"
          f"{max_dev['vaee']:.1e}  {time.time() - t0:5.0f}s", flush=True)


def campaign_channels():
    """All 20 held-out channels plus the eligible non-held-out channels."""
    lab = labels_table()
    sp = split_table().set_index("chan_id")
    rows = []
    for idx, row in lab.iterrows():
        heldout = sp.loc[row.chan_id, "split"] == "holdout"
        if not heldout:
            train, test = load_channel(row.chan_id)
            a0, b0 = clean_stream(test, parse_windows(row.anomaly_sequences))
            if not eligibility(train, test[a0:b0])["eligible"]:
                continue
        rows.append((idx, row, bool(heldout)))
    rows.sort(key=lambda r: (not r[2], r[0]))          # held-out first
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="")
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    load = lambda p: (np.load(str(p).format("point")).astype(np.float32),  # noqa: E731
                      np.load(str(p).format("contextual")).astype(np.float32))
    todo = campaign_channels()
    if args.channels:
        want = set(args.channels.split(","))
        todo = [t for t in todo if t[1].chan_id in want]
    # the generator pools are needed only for held-out channels
    need = any(t[2] for t in todo)
    pools_new, pools_old = (load(POOL_NEW), load(POOL_OLD)) if need else (None, None)
    print(f"v2 campaign: {len(todo)} channels, {args.reps} replicates, device "
          f"{'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)
    log, t0 = [], time.time()
    for idx, row, heldout in todo:
        if (RAW / f"{row.chan_id}.npz").exists() and not args.force:
            print(f"  {row.chan_id:<5} exists, skipped", flush=True)
            continue
        run_channel(row, idx, heldout, pools_new, pools_old, args.reps, log)
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / "campaign_log.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(log[-1:])]).drop_duplicates("chan_id", keep="last").to_csv(f, index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
