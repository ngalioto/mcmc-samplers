"""Preconditioned Crank-Nicolson (pCN) sampler."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Union

import torch

from ..proposals.pcn import PreconditionedCrankNicolson
from ..samples.sample import Sample
from .._device import move_tensor
from .sampler import Sampler


class PreconditionedCrankNicolsonSampler(Sampler):
    """Convenience sampler pairing the pCN proposal with MH acceptance.

    Use this when the prior is exactly the Gaussian encoded by
    ``prior_cov``/``prior_sqrt_cov`` and the ``target`` argument is the
    *likelihood* (log-density minus log-prior). The pCN proposal is
    prior-reversible, so the Metropolis ratio reduces to the likelihood ratio
    alone -- giving a dimension-independent acceptance rate.

    Parameters
    ----------
    likelihood : Callable
        Log-likelihood function (NOT the full posterior log-density).
    x0 : Sample or torch.Tensor
        Initial chain state.
    prior_cov, prior_sqrt_cov : torch.Tensor
        Prior covariance, supplied as either ``prior_cov`` or its lower Cholesky
        factor. Exactly one must be provided.
    beta : float
        Step size in ``(0, 1]``. Smaller values give higher acceptance.
    """

    def __init__(
        self,
        likelihood: Callable[[torch.Tensor], torch.Tensor],
        x0: Union[Sample, torch.Tensor],
        prior_cov: torch.Tensor | None = None,
        prior_sqrt_cov: torch.Tensor | None = None,
        beta: float = 0.5,
        generator: torch.Generator | None = None,
        noisy: bool = False,
        reeval: int = 200,
        batched: bool = False,
    ):
        x0_point = x0.point if isinstance(x0, Sample) else x0
        proposal = PreconditionedCrankNicolson(
            prior_cov=move_tensor(prior_cov, x0_point.device, x0_point.dtype),
            prior_sqrt_cov=move_tensor(prior_sqrt_cov, x0_point.device, x0_point.dtype),
            beta=beta,
        )
        super().__init__(
            target=likelihood,
            x0=x0,
            proposals=[proposal],
            acceptance_kernels=[self._log_alpha],
            generator=generator,
            noisy=noisy,
            reeval=reeval,
            batched=batched,
        )
        if proposal.dim != self.dim:
            raise ValueError(
                f"prior covariance dimension ({proposal.dim}) does not match "
                f"x0 dimension ({self.dim})."
            )

    def _log_alpha(self, y: Sequence[Sample]) -> torch.Tensor:
        """Log-acceptance ``min(0, log L(y) - log L(x))``."""
        if y[-1].log_prob is None:
            y[-1].log_prob = self._eval_target(y[-1].point)
        log_alpha = y[-1].log_prob - y[0].log_prob
        log_alpha = torch.where(torch.isnan(log_alpha), -float("inf"), log_alpha)
        return log_alpha.clamp(max=0.0)
