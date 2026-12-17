"""Metropolis-adjusted Langevin algorithm (MALA) sampler."""

from __future__ import annotations

from collections.abc import Callable
from typing import Union

import torch

from ..proposals.langevin import LangevinProposal
from ..samples.sample import Sample
from .._device import move_tensor
from ..utils.autograd import log_prob_and_grad
from .delayed_rejection import DelayedRejection


class MetropolisAdjustedLangevin(DelayedRejection):
    """Metropolis-adjusted Langevin algorithm (Roberts and Tweedie 1996).

    Uses :class:`~mcmc_samplers.proposals.langevin.LangevinProposal` for the
    gradient-driven proposal and the standard Metropolis-Hastings acceptance
    kernel.

    Parameters
    ----------
    target : Callable
        Log-density of the target distribution.
    x0 : Sample or torch.Tensor
        Initial chain state.
    step_size : float
        Langevin step size ``h``.
    preconditioner : torch.Tensor, optional
        Symmetric positive-definite preconditioner for the drift. Defaults to
        identity.
    """

    def __init__(
        self,
        target: Callable[[torch.Tensor], torch.Tensor],
        x0: Union[Sample, torch.Tensor],
        step_size: float = 1e-1,
        preconditioner: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        noisy: bool = False,
        reeval: int = 200,
        batched: bool = False,
    ):
        x0_point = x0.point if isinstance(x0, Sample) else x0
        aligned_pre = move_tensor(preconditioner, x0_point.device, x0_point.dtype)
        proposal = LangevinProposal(
            target=target,
            step_size=step_size,
            preconditioner=aligned_pre,
        )
        super().__init__(
            target=target,
            x0=x0,
            proposals=[proposal],
            num_stages=1,
            generator=generator,
            noisy=noisy,
            reeval=reeval,
            batched=batched,
        )
        if aligned_pre is not None and aligned_pre.shape[0] != self.dim:
            raise ValueError(
                f"preconditioner dimension ({aligned_pre.shape[0]}) does not "
                f"match x0 dimension ({self.dim})."
            )

    @property
    def x(self) -> Sample:
        return self._x

    @x.setter
    def x(self, value: Union[Sample, torch.Tensor]) -> None:
        """Set the chain state, eagerly populating both ``log_prob`` and ``grad``.

        Overrides the base setter to consolidate the initial forward-only
        ``_eval_target`` call and the subsequent forward+backward pass into a
        single ``log_prob_and_grad`` evaluation. This ensures iteration 1's
        propose call does no wasted target evaluations.
        """
        if isinstance(value, Sample):
            point = value.point.detach()
            log_prob = value.log_prob
            grad = value.grad
        elif isinstance(value, torch.Tensor):
            point = value.detach()
            log_prob = None
            grad = None
        else:
            raise TypeError(
                f"x must be a Sample or torch.Tensor, got {type(value).__name__}"
            )
        point = self._as_point(point)

        if log_prob is None or grad is None:
            log_prob, grad = log_prob_and_grad(self.target, point)
        else:
            log_prob = log_prob.detach()
            if self.batched:
                log_prob = log_prob.reshape(point.shape[0])
            elif log_prob.ndim > 0:
                log_prob = log_prob.squeeze()
            grad = grad.detach()

        if isinstance(value, Sample):
            value.point = point
            value.log_prob = log_prob
            value.grad = grad
            self._x = value
        else:
            self._x = Sample(point=point, log_prob=log_prob, grad=grad)

    def _reeval_log_prob(self) -> None:
        """Refresh both ``log_prob`` and ``grad`` at the current point."""
        log_prob, grad = log_prob_and_grad(self.target, self._x.point)
        self._x.log_prob = log_prob
        self._x.grad = grad

    def _reeval_batched(self, stuck: torch.Tensor) -> None:
        """Refresh both ``log_prob`` and ``grad`` for stuck batched chains."""
        fresh_lp, fresh_grad = log_prob_and_grad(self.target, self._x.point)
        self._x.log_prob = torch.where(stuck, fresh_lp, self._x.log_prob)
        self._x.grad = torch.where(stuck[:, None], fresh_grad, self._x.grad)
