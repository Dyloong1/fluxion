"""Score released (or newly trained) field-scale weights on a split and write JSON.

    python scripts/evaluate_field.py --dataset dikebreach_mesh --weights weights/dikebreach_mesh_s0.pt [...] \
        --data-dir <run files> --split test --out results.json [--device cuda] [--compiled]

Metric (fluxion/field/metrics.py): DikeBreach-Mesh mean depth MAE over every 2 h frame, DikeBreach-Grid over every whole hour,
Guadalupe over every 240 s step; each run is rolled out from its first frame with the known inflow only. --runs restricts the runs;
--split all scores every split of the dataset found in the data folder. Several weight files give per-file results and their mean.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fluxion.field.data import guad_mesh_tables, make_run, run_file  # noqa: E402
from fluxion.field.metrics import evaluate, headline  # noqa: E402
from fluxion.field.splits import SPLITS  # noqa: E402
from fluxion.field.weights import load_weights  # noqa: E402


def score(weight_paths, dataset, data_dir, splits, device, compiled=False, runs=None, tables=None, log=print):
    res = {"dataset": dataset, "splits": {}, "weights": {}}
    for wp in weight_paths:
        model, w = load_weights(wp, device=device, compiled=compiled)
        assert w["dataset"] == dataset, (wp, w["dataset"])
        if w["model"]["manning"] == "cell" and tables is None:
            tables = guad_mesh_tables(data_dir)
        mk = lambda rid: make_run(data_dir, dataset, rid, w["stats"], w["v_ref"], device, w["model"], tables)
        out = {}
        for sp in splits:
            members = SPLITS[dataset][sp]
            ids = [r for r in runs if r in members] if runs else \
                [r for r in members if run_file(data_dir, dataset, r).exists()]
            missing = [r for r in members if not run_file(data_dir, dataset, r).exists()]
            if missing and not runs:
                log(f"  {sp}: {len(missing)} of {len(members)} run files missing in {data_dir}: {missing[:5]}")
            if not ids:
                log(f"[{Path(wp).name}] {sp}: no runs, skipped")
                continue
            res["splits"][sp] = [str(r) for r in ids]
            log(f"[{Path(wp).name}] {sp}: {len(ids)} runs")
            with torch.no_grad():
                s = evaluate(model, ids, mk, log=log)
            s["_headline_mae_m"] = headline(s, dataset)
            out[sp] = s
            log(f"[{Path(wp).name}|{sp}] mean MAE {s['_headline_mae_m']:.5f} m")
        res["weights"][str(wp)] = out
        del model
    res["mean_over_weights"] = {sp: float(np.mean([res["weights"][str(wp)][sp]["_headline_mae_m"] for wp in weight_paths]))
                                for sp in res["splits"]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPLITS))
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test", help="split name, comma list, or 'all'")
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--manning", default=None)
    ap.add_argument("--channel", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    splits = [s for s in SPLITS[a.dataset] if s != "train"] if a.split == "all" else a.split.split(",")
    tables = guad_mesh_tables(a.data_dir, a.manning, a.channel) if a.dataset == "guadalupe" else None
    runs = None if a.runs is None else [r if a.dataset == "guadalupe" else int(r) for r in a.runs]
    res = score(a.weights, a.dataset, a.data_dir, splits, torch.device(a.device), a.compiled, runs, tables,
                log=lambda s: print(s, flush=True))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mean_over_weights"]))


if __name__ == "__main__":
    main()
