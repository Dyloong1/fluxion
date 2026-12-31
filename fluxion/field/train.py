"""Stage trainer of the field-scale models.

One stage = one configuration file (configs/<dataset>_stage_<x>.json). A stage trains from scratch or warm-starts from the previous
stage's weights of the same seed, possibly at another substep count M. Objective per iteration (one run, one start time t drawn
from a per-epoch seeded generator):
  * pushforward (bptt = 0): from the ground-truth state at t, k - 1 model steps without gradient, then one graded step; loss = MSE
    of the predicted normalised increment against the ground truth's (depth only when the momentum state is off); k from the
    per-epoch schedule;
  * truncated backpropagation through the rollout (bptt = K): from the ground-truth state at t, K steps with the gradient through
    every step (each step recomputed in the backward pass); loss = mean over the K steps of the normalised depth MAE; the gradient
    passing from step j + 1 back into step j is multiplied by bptt_decay (forward values unchanged). Iterations per epoch are
    divided by K, so an epoch makes the same number of model steps.
AdamW (weight decay 1e-5), cosine learning rate over the stage, gradient norm clipped at 1 separately for the trunk / heads and
for the message-passing / stop modules; an update with a non-finite gradient norm is skipped (counted). Early stopping: when the
stage is longer than the patience, VAL is scored after every epoch and the stage stops after `patience` epochs without a new best
mean MAE; the best epoch's weights are returned (es_init: the starting weights are scored first, as epoch -1). Every epoch writes
a resume file; rerunning the same stage resumes from it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

from .data import DATASETS, compute_stats, guad_mesh_tables, make_run, run_file
from .metrics import evaluate, headline
from .model import build_model, model_config
from .rollout import step
from .splits import SPLITS
from .weights import load_weights, save_weights

TRAIN_DEFAULTS = dict(epochs=30, kschedule=[1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 12], lr=5e-4, weight_decay=1e-5, bptt=0, bptt_decay=1.0,
                      patience=15, es_init=False, iters_divisor=4)


def train_config(cfg):
    out = dict(TRAIN_DEFAULTS)
    out.update(cfg or {})
    unknown = set(out) - set(TRAIN_DEFAULTS)
    assert not unknown, f"unknown train options {sorted(unknown)}"
    return out


def fit(model, runs, tcfg, seed, resume_file=None, val_fn=None, log=print, ident=None):
    """Train `model` on the FieldRuns `runs` with the train configuration `tcfg`. val_fn(model) -> VAL mean MAE (needed when early
    stopping is active). Returns a dict with the early-stopping record, per-iteration losses and the skipped-update count."""
    tc = train_config(tcfg)
    epochs, ksched, bptt, decay = int(tc["epochs"]), [int(k) for k in tc["kschedule"]], int(tc["bptt"]), float(tc["bptt_decay"])
    assert bptt >= 0 and 0.0 <= decay <= 1.0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    per_ep = sum(r.T - 1 for r in runs) // int(tc["iters_divisor"])
    if bptt:
        per_ep = max(1, per_ep // bptt)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * per_ep)
    pat = int(tc["patience"])
    es = dict(patience=pat, active=bool(pat) and epochs > pat, best=None, best_epoch=None, history=[], stopped_at=None)
    best_state, ep0 = None, 0
    ident = json.loads(json.dumps(dict(ident or {}, train=tc, seed=seed, n_runs=len(runs))))
    rp = Path(resume_file) if resume_file else None
    if rp is not None and rp.exists():
        st = torch.load(rp, map_location=next(model.parameters()).device, weights_only=False)
        assert st.get("ident") == ident, f"resume file {rp} belongs to another configuration"
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); ep0 = st["epoch"] + 1
        es, best_state = st["es"], st.get("best_state")
        log(f"  resumed at epoch {ep0}")

    def score():
        was = model.training; model.eval()
        with torch.no_grad():
            v = float(val_fn(model))
        model.train(was)
        return v
    if tc["es_init"] and es["active"] and ep0 == 0:                          # the starting weights are candidate epoch -1
        mae = score()
        es["history"].append(mae); es["init"] = mae
        if np.isfinite(mae):
            es["best"], es["best_epoch"] = mae, -1
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        log(f"  epoch -1 (starting weights) VAL mae {mae:.5f}")
    losses, skipped = [], 0
    for ep in range(ep0, epochs):
        if es["active"] and ep - 1 - (es["best_epoch"] if es["best_epoch"] is not None else -1) >= pat:
            es["stopped_at"] = ep - 1
            break
        k = ksched[min(ep, len(ksched) - 1)]
        rng = np.random.default_rng(seed + ep)
        tot, n, bad = 0.0, 0, 0
        for it in range(per_ep):
            run = runs[int(rng.integers(len(runs)))]
            if bptt:
                t = int(rng.integers(0, run.T - bptt))
                s = run.state[t:t + 1]
                loss = 0.0
                for j in range(bptt):
                    s = torch.utils.checkpoint.checkpoint(step, model, run, s, t + j, use_reentrant=False)
                    loss = loss + (s[..., 0] - run.state[t + j + 1:t + j + 2, :, 0]).abs().mean()
                    if decay < 1.0:
                        s = s.detach() + decay * (s - s.detach())
                loss = loss / bptt
            else:
                t = int(rng.integers(0, run.T - k))
                s = run.state[t:t + 1]
                with torch.no_grad():
                    for j in range(k - 1):
                        s = step(model, run, s, t + j)
                pred = model(run.make_input(s, t + k - 1), run.meta)
                tgt = run.state[t + k:t + k + 1] - s
                if run.mom_off:                                              # depth channel only
                    loss = ((pred - tgt).pow(2) * run.loss_w).sum() / (run.loss_w.sum() * pred.shape[0])
                else:
                    loss = nn.functional.mse_loss(pred, tgt)
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.old_parameters(), 1.0) + torch.nn.utils.clip_grad_norm_(model.new_parameters(), 1.0)
            losses.append(float(loss.detach()))
            if not torch.isfinite(gn):                                       # never step on a non-finite gradient
                bad += 1; sched.step(); continue
            opt.step(); sched.step()
            tot += loss.item(); n += 1
            if (it + 1) % 500 == 0:
                log(f"  ep {ep} it {it + 1}/{per_ep} k={bptt or k} loss {tot / n:.5f}")
        skipped += bad
        log(f"  epoch {ep} done k={bptt or k} loss {tot / max(n, 1):.5f}" + (f" ({bad} non-finite updates skipped)" if bad else ""))
        if es["active"]:
            mae = score()
            es["history"].append(mae)
            if np.isfinite(mae) and (es["best"] is None or mae < es["best"]):
                es["best"], es["best_epoch"] = mae, ep
                best_state = {k_: t_.detach().cpu().clone() for k_, t_ in model.state_dict().items()}
            log(f"  epoch {ep} VAL mae {mae:.5f} (best {es['best']} at epoch {es['best_epoch']}, patience {pat})")
        if rp is not None:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, ident=ident, es=es,
                            best_state=best_state), rp)
    if es["active"] and best_state is not None:
        model.load_state_dict(best_state)
        log(f"  early stopping {'fired after epoch ' + str(es['stopped_at']) if es['stopped_at'] is not None else 'did not fire'};"
            f" best VAL epoch {es['best_epoch']} kept")
    return dict(early_stop=es, losses=losses, skipped=skipped)


def load_stage_config(path):
    cfg = json.loads(Path(path).read_text())
    assert cfg["dataset"] in DATASETS, cfg["dataset"]
    cfg["model"] = model_config(cfg.get("model"))
    cfg["train"] = train_config(cfg.get("train"))
    return cfg


def run_stage(cfg, data_dir, out_dir, seed_index, device, compiled=False, guad_tables=None, log=print, smoke=False):
    """Train one stage for one seed and write <out_dir>/<tag>_s<k>.pt and summary_<tag>_s<k>.json (VAL). Skipped if the summary
    exists. The previous stage (cfg["init_from"]) is read from <out_dir>/<init_from>_s<k>.pt. smoke=True: a pipeline check (two
    training runs and one VAL run cut to 14 frames, one epoch, files named <tag>_smoke_s<k>); its numbers mean nothing."""
    ds, tag = cfg["dataset"], cfg["tag"]
    if smoke:
        cfg = dict(cfg, tag=tag + "_smoke", init_from=cfg["init_from"] and cfg["init_from"] + "_smoke",
                   train=dict(cfg["train"], epochs=1))
        tag = cfg["tag"]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{tag}_s{seed_index}"
    if (out_dir / f"summary_{name}.json").exists():
        log(f"{name}: summary exists, skipped")
        return out_dir / f"{name}.pt"
    seed = int(cfg["seeds"][f"s{seed_index}"])
    tables = None
    if cfg["model"]["manning"] == "cell":
        tables = guad_tables if guad_tables is not None else guad_mesh_tables(data_dir)
    sp = SPLITS[ds]
    if smoke:
        sp = dict(train=sp["train"][:2], val=sp["val"][:1])
    stats, v_ref = compute_stats([run_file(data_dir, ds, r) for r in sp["train"]], DATASETS[ds].step_s)
    log(f"{name}: {ds} stats {stats} v_ref {v_ref:.4g} m3, model {cfg['model']}, train {cfg['train']}")
    torch.manual_seed(seed)
    model = build_model(ds, cfg["model"], stats, compiled=compiled).to(device)
    if cfg.get("init_from"):
        prev, w = load_weights(out_dir / f"{cfg['init_from']}_s{seed_index}.pt", device=device)
        assert all(abs(w["stats"][k] - stats[k]) < 1e-9 for k in stats), "previous stage was trained on other runs"
        for k in ("depth_diff", "thin", "dv_mode", "mom_state", "manning", "chan_f"):
            assert w["model"][k] == cfg["model"][k], f"init_from {cfg['init_from']}: {k} differs"
        model.load_state_dict(prev.state_dict())
        log(f"  warm start from {cfg['init_from']}_s{seed_index} (trained at M={w['model']['substeps']})")
    model.train()
    mk_full = lambda rid: make_run(data_dir, ds, rid, stats, v_ref, device, cfg["model"], tables)
    mk = (lambda rid: mk_full(rid).truncate(14)) if smoke else mk_full
    runs = [mk(r) for r in sp["train"]]
    val_fn = lambda m: headline(evaluate(m, sp["val"], mk, log=lambda *_: None), ds)
    t0 = time.time()
    rec = fit(model, runs, cfg["train"], seed, resume_file=out_dir / f"_resume_{name}.pt", val_fn=val_fn, log=log,
              ident=dict(tag=tag, dataset=ds, model=cfg["model"], init_from=cfg.get("init_from")))
    train_min = (time.time() - t0) / 60
    del runs
    model.eval()
    save_weights(out_dir / f"{name}.pt", model, ds, cfg["model"], stats, v_ref,
                 info=dict(tag=tag, seed=seed, init_from=cfg.get("init_from"), early_stop=rec["early_stop"]))
    val = evaluate(model, sp["val"], mk, log=log)
    summary = dict(tag=tag, seed=seed, dataset=ds, model=cfg["model"], train=cfg["train"], stats=stats, v_ref=v_ref, train_min=train_min,
                   early_stop=rec["early_stop"], skipped_updates=rec["skipped"], val=val, val_mae_m=headline(val, ds))
    (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=1))
    (out_dir / f"_resume_{name}.pt").unlink(missing_ok=True)
    log(f"{name}: VAL mean MAE {summary['val_mae_m']:.5f} m ({train_min:.1f} min)")
    return out_dir / f"{name}.pt"
