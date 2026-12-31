"""Fluxion on the Toce laboratory flume (8826-cell triangular mesh): model, inputs, data loading, rollout, metrics, training."""
from .context import IN_DIM, ToceContext
from .data import SNAP, STEPS, T0, ToceRuns, load_splits, load_toce_mesh
from .model import FluxionToce, build_model, load_model, save_weights
from .rollout import evaluate_runs, prepare_meta, rollout_depth, score
