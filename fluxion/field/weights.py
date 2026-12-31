"""Weight files of the field-scale models.

A weight file is a torch.save dict with the keys
  format      "fluxion-field-1"
  dataset     dikebreach_mesh | dikebreach_grid | guadalupe
  model       the complete model configuration (model.model_config)
  stats       {"h_std", "mom_std"}: normalisation of depth and unit discharge (m, m^2/s), from the training runs
  v_ref       volume scale (m^3): mean total inflow volume of the training runs
  state_dict  learned parameters only (no mesh-dependent tensors: the geometry comes with every run)
  info        optional free-form provenance (stage tag, seed, epochs)
"""
import torch

from .model import build_model, model_config

FORMAT = "fluxion-field-1"


def save_weights(path, model, dataset, model_cfg, stats, v_ref, info=None):
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(format=FORMAT, dataset=dataset, model=model_config(model_cfg), stats=dict(stats), v_ref=float(v_ref),
                    state_dict=sd, info=info or {}), path)


def load_weights(path, device="cpu", compiled=False, substeps=None):
    """-> (model in eval mode, weight dict). substeps overrides M (e.g. to evaluate at another substep count)."""
    w = torch.load(path, map_location="cpu", weights_only=False)
    assert w.get("format") == FORMAT, f"{path}: not a field weight file"
    cfg = dict(w["model"])
    if substeps is not None:
        cfg["substeps"] = int(substeps)
    model = build_model(w["dataset"], cfg, w["stats"], compiled=compiled)
    model.load_state_dict(w["state_dict"], strict=True)
    return model.to(device).eval(), w
