"""Metropolis-adjusted Langevin (MALA) proposal.

References
----------
Roberts, G.O., and Rosenthal, J.S. (1998). "Optimal Scaling of Discrete
Approximations to Langevin Diffusions."
"""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Sequence

import torch

from ..samples.sample import Sample
from .._device import move_tensor, parse_to_args
from ..utils.autograd import log_prob_and_grad
from .gaussian_random_walk import _cholesky_with_jitter
from .proposal import Proposal


class LangevinProposal(Proposal):
    """Langevin (drift + diffusion) proposal used by MALA.

    The unadjusted Langevin update is

    .. math:: y = x + 0.5 h^2 \\, A \\, \\nabla \\log\\pi(x) + h \\, L \\, \\varepsilon,

    where ``A`` is an optional positive-definite preconditioner with Cholesky
    factor ``L`` (``A = L L^T``), and ``epsilon ~ N(0, I)``. The MH acceptance
    correction recovers the correct stationary distribution. Both ``propose``
    and ``log_prob`` cache and reuse the gradient on the input ``Sample``.

    Parameters
    ----------
    target : Callable
        Target log-density function.
    step_size : float
        Langevin step size ``h``. Note the drift uses ``h^2 / 2``.
    preconditioner : torch.Tensor, optional
        Symmetric positive-definite preconditioner ``A``. Defaults to identity.
    """

    def __init__(
        self,
        target: Callable[[torch.Tensor], torch.Tensor],
        step_size: float = 1e-1,
        preconditioner: torch.Tensor | None = None,
    ):
        if not isfinite(step_size) or step_size <= 0:
            raise ValueError(f"step_size must be finite and positive, got {step_size}")

        self.target = target
        self.step_size = float(step_size)

        if preconditioner is None:
            self._preconditioner = None
            self._sqrt_preconditioner = None
        else:
            if preconditioner.ndim != 2 or (
                preconditioner.shape[0] != preconditioner.shape[1]
            ):
                raise ValueError(
                    "preconditioner must be a square 2-D tensor; got "
                    f"{tuple(preconditioner.shape)}"
                )
            self._preconditioner = preconditioner.clone()
            self._sqrt_preconditioner = _cholesky_with_jitter(preconditioner)

    @property
    def is_symmetric(self) -> bool:
        return False

    @property
    def device(self) -> torch.device:
        if self._preconditioner is not None:
            return self._preconditioner.device
        return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        if self._preconditioner is not None:
            return self._preconditioner.dtype
        return torch.get_default_dtype()

    def _drift(self, point: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        half_h2 = 0.5 * self.step_size * self.step_size
        if self._preconditioner is None:
            return point + half_h2 * grad
        pre = move_tensor(self._preconditioner, point.device, point.dtype)
        if grad.ndim == 1:
            return point + half_h2 * (pre @ grad)
        return point + half_h2 * (grad @ pre.T)

    def _ensure_grad(self, sample: Sample) -> None:
        if sample.grad is None:
            log_prob, grad = log_prob_and_grad(self.target, sample.point)
            sample.log_prob = log_prob
            sample.grad = grad

    def propose(
        self,
        y: Sequence[Sample],
        N: int = 1,
        generator: torch.Generator | None = None,
    ) -> Sample | list:
        if N != 1:
            raise ValueError(
                "LangevinProposal supports only one proposal per call "
                f"(got N={N})."
            )

        current = y[0]
        self._ensure_grad(current)
        mean = self._drift(current.point, current.grad)

        eps = torch.randn(
            current.point.shape,
            generator=generator,
            device=current.point.device,
            dtype=current.point.dtype,
        )
        if self._sqrt_preconditioner is None:
            noise = eps
        else:
            sqrt_pre = move_tensor(
                self._sqrt_preconditioner, current.point.device, current.point.dtype
            )
            noise = sqrt_pre @ eps if eps.ndim == 1 else eps @ sqrt_pre.T
        new_point = mean + self.step_size * noise

        # MALA always needs the gradient at ``new_point`` to evaluate the
        # reverse-direction drift in ``log_prob`` during the MH ratio. Compute
        # it together with the log-density in a single forward+backward pass
        # and cache both on the returned Sample. ``log_prob_and_grad`` guards
        # ValueError on non-finite proposals without adding a GPU sync.
        if new_point.ndim == 1:
            new_log_prob, new_grad = log_prob_and_grad(self.target, new_point)
            return Sample(point=new_point, log_prob=new_log_prob, grad=new_grad)

        finite = torch.isfinite(new_point).all(dim=-1)
        safe_point = torch.where(
            finite.unsqueeze(-1), new_point, torch.zeros_like(new_point)
        )
        new_log_prob, new_grad = log_prob_and_grad(self.target, safe_point)
        new_log_prob = torch.where(
            finite, new_log_prob, torch.full_like(new_log_prob, -float("inf"))
        )
        new_grad = torch.where(
            finite.unsqueeze(-1), new_grad, torch.zeros_like(new_grad)
        )
        return Sample(point=new_point, log_prob=new_log_prob, grad=new_grad)

    def log_prob(self, y: Sequence[Sample]) -> torch.Tensor:
        """Log-density of moving from ``y[0]`` to ``y[-1]`` under the drift kernel.

        The drift uses the gradient at ``y[0]``; that gradient is cached on the
        Sample to avoid repeated autograd evaluations.
        """
        current, proposed = y[0], y[-1]
        self._ensure_grad(current)
        mean = self._drift(current.point, current.grad)
        delta = proposed.point - mean

        if self._sqrt_preconditioner is None:
            z = delta / self.step_size
            return -0.5 * (
                torch.dot(z, z) if z.ndim == 1 else z.pow(2).sum(dim=-1)
            )
        sqrt_pre = move_tensor(self._sqrt_preconditioner, delta.device, delta.dtype)
        scaled = delta / self.step_size
        if scaled.ndim == 2:
            z = torch.linalg.solve_triangular(sqrt_pre, scaled.T, upper=False)
            return -0.5 * z.pow(2).sum(dim=0)
        z = torch.linalg.solve_triangular(
            sqrt_pre, scaled.unsqueeze(-1), upper=False
        )
        return -0.5 * z.pow(2).sum()

    def to(
        self,
        *args,
        device: torch.device | str | int | None = None,
        dtype: torch.dtype | None = None,
    ) -> LangevinProposal:
        target_device, target_dtype = parse_to_args(*args, device=device, dtype=dtype)
        self._preconditioner = move_tensor(
            self._preconditioner, target_device, target_dtype
        )
        self._sqrt_preconditioner = move_tensor(
            self._sqrt_preconditioner, target_device, target_dtype
        )
        return self

    def state_dict(self) -> dict:
        return {
            "step_size": self.step_size,
            "preconditioner": (
                None
                if self._preconditioner is None
                else self._preconditioner.detach().clone()
            ),
        }

    def load_state_dict(self, state: dict) -> None:
        self.step_size = float(state["step_size"])
        pre = state.get("preconditioner")
        if pre is None:
            self._preconditioner = None
            self._sqrt_preconditioner = None
        else:
            self._preconditioner = pre.clone()
            self._sqrt_preconditioner = _cholesky_with_jitter(pre)
