"""Training of Fluxion on the Toce flume (both stages, from a JSON config).

Stage 1 trains from scratch; stage 2 fine-tunes the stage-1 weights with 32 transport substeps per step. Each stage:
  * one-step loss with pushforward: a batch starts at ground-truth frames t, is rolled k - 1 steps without gradient through the
    model (the curriculum ``k_schedule`` gives k per epoch), perturbed with Gaussian input noise, and the graded step is supervised
    with the MSE of the normalised increment towards ground-truth frame t + k (all three channels);
  * AdamW, cosine learning-rate decay over the epoch budget, gradient clipping at norm 1;
  * non-finite updates are skipped (the schedule still advances); a collapse guard reloads the last healthy epoch and halves the
    learning rate if the output spread on a fixed probe input falls below 2 % of its reference;
  * early stopping on the validation runs: after every epoch the mean rollout RMSE (the evaluation metric) is computed, training
    stops after ``patience`` epochs without a new best, and the best epoch's weights are the result (``score_init`` also scores the
    starting weights);
  * a resume file is written after every epoch; rerunning the same command continues from it.

Usage
  python -m fluxion.lab.train --config configs/toce_stage1.json --data-dir D --inflow-dir I --mesh-dir M \
      --splits configs/toce_splits.json --out runs/ --seed 0
  python -m fluxion.lab.train --config configs/toce_stage2_finetune32.json ... --init runs/toce_stage1_s0.pt --seed 0
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .context import ToceContext
from .data import ToceRuns, load_splits, load_toce_mesh
from .model import build_model, load_model, model_config, save_weights
from .rollout import evaluate_runs, prepare_meta, rollout_depth, score


def epoch_order(ds, perm, k, bad):
    """Samples of one epoch at pushforward depth k, in the order perm. A start too late for a k-window is moved onto the run's last
    window; samples whose window touches an interval that is not 1 s long are dropped."""
    keep = []
    for i in perm:
        s, t = ds.samples[i]
        t0 = min(t, ds.n_frames(s) - k - 1)
        if not bad[s][t0:t0 + k].any():
            keep.append(i)
    return np.array(keep)


def train(model, meta, ctx, ds, cfg, val_score=None, resume_file=None, log=print):
    """Train ``model`` in place. cfg keys: epochs given by k_schedule, batch_size, lr, weight_decay, grad_clip, input_noise, seed,
    patience, score_init, collapse_guard, nan_guard, optional max_batches_per_epoch (smoke tests only). val_score() -> float
    (lower is better) is called for early stopping.
    Returns a dict with the early-stopping record and the per-step losses."""
    k_sched = [int(k) for k in cfg["k_schedule"]]
    epochs, bs, noise, seed = len(k_sched), int(cfg["batch_size"]), float(cfg["input_noise"]), int(cfg["seed"])
    params = list(model.parameters())
    fwd = lambda x: model(x, meta)
    dev = ctx.device
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    n = len(ds.samples)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, n // bs))
    bad = ds.broken_intervals()
    norm_t = {s: torch.from_numpy(ds.norm[s]).to(dev) for s in sorted({s for s, _ in ds.samples})}
    probe_s = sorted(norm_t)[0]
    probe_x = ctx.make_input(norm_t[probe_s][60:61], [probe_s], [60])

    def probe_std():
        with torch.no_grad():
            return float(fwd(probe_x)[0, :, 0].std())

    rng = np.random.default_rng(seed)
    step, n_skip, start_ep, ref_std, good = 0, 0, 0, None, None
    patience = int(cfg.get("patience") or 0)
    es = dict(patience=patience, active=val_score is not None and patience > 0 and epochs > patience,
              best=None, best_epoch=None, history=[], stopped_at=None, init=None)
    best_state, losses = None, []
    if resume_file and os.path.exists(resume_file):
        st = torch.load(resume_file, map_location=dev, weights_only=False)
        for p, saved in zip(params, st["params"]):
            p.data.copy_(saved.to(dev))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_ep, step, ref_std, n_skip = st["ep"] + 1, st["step"], st["ref_std"], st["n_skip"]
        es, best_state = st["es"], st["best_state"]
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        log(f"resumed from epoch {start_ep}")

    def es_score(label):
        v = float(val_score())
        es["history"].append(v)
        if np.isfinite(v) and (es["best"] is None or v < es["best"]):
            es["best"], es["best_epoch"] = v, label
            return v, [p.detach().cpu().clone() for p in params]
        return v, None

    if es["active"] and cfg.get("score_init") and start_ep == 0:                       # starting weights = epoch -1
        v, b = es_score(-1); es["init"] = v; best_state = b if b is not None else best_state
        log(f"epoch -1 (starting weights) VAL {v:.5f}")
    for ep in range(start_ep, epochs):
        last_best = es["best_epoch"] if es["best_epoch"] is not None else -1
        if es["active"] and ep - 1 - last_best >= es["patience"]:
            es["stopped_at"] = ep - 1
            log(f"early stop before epoch {ep}: no new best VAL for {es['patience']} epochs (best {es['best']} at epoch {es['best_epoch']})")
            break
        k = k_sched[ep]
        order = epoch_order(ds, rng.permutation(n), k, bad)
        n_ep = len(order)
        t_ep = time.time()
        starts = range(0, n_ep - bs, bs)
        if cfg.get("max_batches_per_epoch"):
            starts = starts[:int(cfg["max_batches_per_epoch"])]
        for b0 in starts:
            pairs = [ds.samples[i] for i in order[b0:b0 + bs]]
            pairs = [(s, min(t, ds.n_frames(s) - k - 1)) for s, t in pairs]
            s_l = [p[0] for p in pairs]; t_l = [p[1] for p in pairs]
            state = torch.stack([norm_t[s][t] for s, t in pairs])
            with torch.no_grad():                                                       # pushforward, no gradient
                for j in range(k - 1):
                    state = state + fwd(ctx.make_input(state, s_l, [t + j for t in t_l]))
                    state[..., 0].clamp_(min=0.0)
            if noise > 0:                                                               # input noise on the graded step
                state = state + noise * torch.randn_like(state)
                state[..., 0].clamp_(min=0.0)
            opt.zero_grad()
            pred = fwd(ctx.make_input(state, s_l, [t + k - 1 for t in t_l]))
            truth_next = torch.stack([norm_t[s][t + k] for s, t in pairs])
            loss = torch.nn.functional.mse_loss(pred, truth_next - state)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]))
            if cfg.get("nan_guard", True) and not (torch.isfinite(gnorm) and torch.isfinite(loss)):
                opt.zero_grad(set_to_none=True); n_skip += 1                            # skip a non-finite update
            else:
                opt.step()
            sched.step()
            step += 1
            losses.append(float(loss.detach()))
            if step % int(cfg.get("log_every", 300)) == 0:
                log(f"step {step} epoch {ep} k={k} loss {losses[-1]:.5f}")
        ps = probe_std()
        if cfg.get("collapse_guard", True):
            if ref_std is None:
                ref_std = ps
            if ps < 0.02 * ref_std and good is not None:
                for p, g in zip(params, good):
                    p.data.copy_(g.to(dev))
                for grp in opt.param_groups:
                    grp["lr"] *= 0.5
                sched.base_lrs = [b * 0.5 for b in sched.base_lrs]
                opt.state.clear()
                log(f"collapse guard at epoch {ep}: probe std {ps:.6f} < 2% of {ref_std:.5f}; last healthy epoch reloaded, lr halved")
            else:
                good = [p.detach().cpu().clone() for p in params]
                ref_std = max(ref_std, ps)
        log(f"epoch {ep} done k={k} samples {n_ep} probe_std {ps:.5f} skipped_nonfinite {n_skip} ({time.time() - t_ep:.0f} s)")
        if es["active"]:
            v, b = es_score(ep); best_state = b if b is not None else best_state
            log(f"epoch {ep} VAL {v:.5f} (best {es['best']} at epoch {es['best_epoch']})")
        if resume_file:
            torch.save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "ep": ep, "step": step, "ref_std": ref_std, "n_skip": n_skip, "es": es, "best_state": best_state,
                        "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, resume_file)
    if es["active"] and best_state is not None:                                         # the best epoch's weights are the result
        for p, b in zip(params, best_state):
            p.data.copy_(b.to(dev))
    if resume_file and os.path.exists(resume_file):
        os.remove(resume_file)
    return {"early_stop": es, "skipped_nonfinite": n_skip, "steps": step, "losses": losses}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True, help="folder of <run>.npz field files")
    ap.add_argument("--inflow-dir", required=True, help="folder of the .ibc inflow hydrographs")
    ap.add_argument("--mesh-dir", required=True, help="folder holding mesh3_N8826_TOCE.mesh")
    ap.add_argument("--splits", required=True, help="split JSON (train / val run lists)")
    ap.add_argument("--out", required=True, help="output folder (weights, summary, resume file)")
    ap.add_argument("--seed", type=int, default=None, help="overrides the config seed")
    ap.add_argument("--init", default=None, help="weights to start from (stage 2); overrides the config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.init is not None:
        cfg["init"] = a.init
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['name']}_s{cfg['seed']}"
    log = lambda m: print(f"[{tag}] {m}", flush=True)
    splits = load_splits(a.splits)
    train_runs, val_runs = splits[cfg.get("train_split", "train")], splits[cfg.get("val_split", "val")]
    assert not set(train_runs) & set(val_runs), "train / validation overlap"
    assert not set(train_runs + val_runs) & set(splits.get("test", [])), "test runs are never used in training"
    mesh = load_toce_mesh(a.mesh_dir)
    ds_tr = ToceRuns(a.data_dir, a.inflow_dir, train_runs, mesh, inflow_files=splits.get("inflow_files"))
    ds_va = ToceRuns(a.data_dir, a.inflow_dir, val_runs, mesh, stats=ds_tr.stats, inflow_files=splits.get("inflow_files"))
    ctx_tr = ToceContext(ds_tr, device=a.device)                                        # V_ref from the training runs
    ctx_va = ToceContext(ds_va, ctx_tr.v_ref, device=a.device)
    mcfg = model_config(substeps=cfg["substeps"], **cfg.get("model", {}))
    torch.manual_seed(int(cfg["seed"]))
    if cfg.get("init"):
        model, st0, v0, mcfg = load_model(cfg["init"], mesh, a.device, substeps=cfg["substeps"])
        for key in ("h_std", "mom_std"):                                                 # same normalisation as the start weights
            assert abs(st0[key] - ds_tr.stats[key]) <= 1e-6 * abs(st0[key]), (key, st0[key], ds_tr.stats[key])
        assert abs(v0 - ctx_tr.v_ref) <= 1e-6 * abs(v0), (v0, ctx_tr.v_ref)
        model.train()
        log(f"initialised from {cfg['init']}")
    else:
        model = build_model(mesh, ds_tr.stats, mcfg).to(a.device)
    meta = prepare_meta(mesh, a.device, mcfg["win"])
    log(f"{sum(p.numel() for p in model.parameters())} parameters, {len(train_runs)} training runs, {len(val_runs)} validation runs, "
        f"{mcfg['substeps']} substeps, {len(cfg['k_schedule'])} epochs")

    def val_score():
        model.eval()
        v = [score(rollout_depth(model, meta, ctx_va, ds_va, r), ds_va.ground_truth_depth(r), mesh, ds_va.valid_frames(r))
             ["rmse_mean_mm"] for r in val_runs]
        model.train()
        return float(np.mean(v))

    t0 = time.time()
    hist = train(model, meta, ctx_tr, ds_tr, cfg, val_score=val_score, resume_file=str(out / f"{tag}.resume.pt"), log=log)
    model.eval()
    save_weights(out / f"{tag}.pt", model, ds_tr.stats, ctx_tr.v_ref, mcfg)
    res = evaluate_runs(model, meta, ctx_va, ds_va, val_runs, log=log)
    summary = {"config": cfg, "early_stop": hist["early_stop"], "skipped_nonfinite": hist["skipped_nonfinite"],
               "val": res, "val_mean_rmse_mm": float(np.mean([r["rmse_mean_mm"] for r in res.values()])),
               "minutes": round((time.time() - t0) / 60, 1)}
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done: VAL mean RMSE {summary['val_mean_rmse_mm']:.3f} mm -> {out / (tag + '.pt')}")


if __name__ == "__main__":
    main()
