"""One network step and the autoregressive rollout from the initial state."""
import torch


def step(model, run, state, t):
    """State (B, N, 3) normalised at step t -> step t + 1 (depth kept non-negative)."""
    nxt = state + model(run.make_input(state, t), run.meta)
    h = nxt[..., 0].clamp(min=0.0)
    return torch.cat([h.unsqueeze(-1), nxt[..., 1:]], -1)


@torch.no_grad()
def rollout(model, run, T=None):
    """Pure autoregression from the run's first frame (the only ground-truth state used) with the known inflow; (T, N, 3)."""
    T = T or run.T
    s = run.state[0:1].clone(); out = [s[0]]
    for t in range(T - 1):
        s = step(model, run, s, t); out.append(s[0])
    return torch.stack(out)
