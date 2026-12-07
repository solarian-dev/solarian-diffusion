"""Sampling a ``DiffusionUnetTimmPolicy`` with the noise under the caller's control.

The policy's own ``predict_action`` draws its noise from torch's global
generator, so two chunks of one episode never start from the same noise.
:func:`predict_action` is the same computation with a generator passed in,
which is what lets the server reuse one episode's noise for every chunk.

:func:`closest` is bidirectional decoding's backward-coherence choice
(Liu et al., *Bidirectional Decoding*, ICLR 2025): of several sampled chunks,
keep the one that agrees best with the chunk the arm is already executing.
"""

from typing import Any, Dict

import numpy as np


def predict_action(policy, obs_dict: Dict[str, Any], generator=None) -> Dict[str, Any]:
    """``DiffusionUnetTimmPolicy.predict_action`` without an action prefix, sampling with *generator*."""
    import torch

    assert "past_action" not in obs_dict, "not implemented yet"
    nobs = policy.normalizer.normalize(obs_dict)
    batch = next(iter(nobs.values())).shape[0]
    with torch.no_grad():
        global_cond = policy.obs_encoder(nobs)
        cond_data = torch.zeros(
            size=(batch, policy.action_horizon, policy.action_dim), device=policy.device, dtype=policy.dtype
        )
        nsample = policy.conditional_sample(
            condition_data=cond_data,
            condition_mask=torch.zeros_like(cond_data, dtype=torch.bool),
            local_cond=None,
            global_cond=global_cond,
            generator=generator,
            **policy.kwargs,
        )
    action_pred = policy.normalizer["action"].unnormalize(nsample)
    return {"action": action_pred, "action_pred": action_pred}


def closest(policy, action_pred, prev_action, weights: np.ndarray) -> tuple[int, list[float]]:
    """Which of the ``(N, H, A)`` sampled chunks is nearest *prev_action*, and every chunk's cost.

    The cost is the squared distance per chunk index, in the normalized action
    space so that metres, rotation and gripper width weigh alike, summed with
    *weights*: :func:`solarian_diffusion.rtc.prefix_weights`, so the indices
    the arm has committed to count fully and those it never reaches not at all.
    """
    import torch

    target = torch.as_tensor(np.asarray(prev_action), device=action_pred.device, dtype=action_pred.dtype)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    normalize = policy.normalizer["action"].normalize
    w = torch.as_tensor(weights, device=action_pred.device, dtype=action_pred.dtype)
    per_step = ((normalize(action_pred) - normalize(target)) ** 2).sum(dim=-1)
    costs = (per_step * w).sum(dim=-1)
    return int(torch.argmin(costs).item()), costs.detach().cpu().tolist()
