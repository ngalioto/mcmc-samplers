"""Autograd helpers shared by gradient-based proposals (HMC, MALA, NUTS)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Tuple

import torch

_SCALAR_ONES: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _scalar_one(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    one = _SCALAR_ONES.get(key)
    if one is None:
        one = torch.ones((), device=device, dtype=dtype)
        _SCALAR_ONES[key] = one
    return one


def log_prob_and_grad(
    target: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``target`` at ``point`` and return ``(log_prob, grad)``.

    Builds a fresh autograd graph for each call so no graph state leaks across
    sampler iterations. Returns detached tensors. The caller need not manage
    ``requires_grad`` on the input.

    Parameters
    ----------
    target : Callable
        Target log-density function. Takes a 1-D tensor ``(dim,)`` (or 2-D
        ``(num_chains, dim)`` when batched) and returns a 0-D (or 1-D) tensor.
    point : torch.Tensor
        Position at which to evaluate.

    Returns
    -------
    log_prob : torch.Tensor
        Detached log-density tensor (0-D for 1-D ``point``, 1-D for batched).
    grad : torch.Tensor
        Detached gradient tensor with the same shape and dtype as ``point``.
    """
    with torch.enable_grad():
        leaf = point.detach().requires_grad_(True)
        try:
            log_prob = target(leaf)
        except ValueError:
            if not torch.isfinite(leaf).all():
                if point.ndim == 1:
                    return (
                        torch.tensor(
                            -float("inf"), dtype=point.dtype, device=point.device
                        ),
                        torch.zeros_like(point),
                    )
                return (
                    torch.full(
                        (point.shape[0],),
                        -float("inf"),
                        dtype=point.dtype,
                        device=point.device,
                    ),
                    torch.zeros_like(point),
                )
            raise

        if point.ndim == 1:
            if log_prob.ndim > 0:
                log_prob = log_prob.squeeze()
            if not log_prob.requires_grad:
                return log_prob.detach(), torch.zeros_like(point)
            if log_prob.device.type == "cpu":
                if not torch.isfinite(log_prob):
                    return log_prob.detach(), torch.zeros_like(point)
                (grad,) = torch.autograd.grad(
                    log_prob,
                    leaf,
                    grad_outputs=_scalar_one(log_prob.device, log_prob.dtype),
                    create_graph=False,
                )
                return log_prob.detach(), grad.detach()
            (grad,) = torch.autograd.grad(
                log_prob,
                leaf,
                grad_outputs=_scalar_one(log_prob.device, log_prob.dtype),
                create_graph=False,
            )
            grad = torch.where(torch.isfinite(log_prob), grad, 0.0)
            return log_prob.detach(), grad.detach()

        if log_prob.ndim != 1 or log_prob.shape[0] != point.shape[0]:
            log_prob = log_prob.reshape(point.shape[0])
        if not log_prob.requires_grad:
            return log_prob.detach(), torch.zeros_like(point)
        lp_sum = log_prob.sum()
        (grad,) = torch.autograd.grad(
            lp_sum,
            leaf,
            grad_outputs=_scalar_one(lp_sum.device, lp_sum.dtype),
            create_graph=False,
        )
        grad = torch.where(torch.isfinite(log_prob).unsqueeze(-1), grad, 0.0)
    return log_prob.detach(), grad.detach()
