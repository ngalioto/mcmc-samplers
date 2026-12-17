"""No-U-Turn Sampler (NUTS) with multinomial sampling and dual-averaging.

References
----------
Hoffman, M.D. and Gelman, A. (2014). "The No-U-Turn Sampler: Adaptively
Setting Path Lengths in Hamiltonian Monte Carlo." JMLR 15: 1593-1623.

Betancourt, M. (2016). "Identifying the Optimal Integration Time in
Hamiltonian Monte Carlo." arXiv:1601.00225.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from math import log
from typing import Union

import torch

from ..proposals.gaussian_random_walk import _cholesky_with_jitter
from ..proposals.hamiltonian import HamiltonianDynamics
from ..samples.hamiltonian import HamiltonianSample
from ..samples.sample import Sample
from .._device import move_tensor, parse_to_args
from ..utils.autograd import log_prob_and_grad
from .sampler import Sampler

_LOG_08 = math.log(0.8)
_LOG_02 = math.log(0.2)
_LOG_EPS_MIN = -30.0
_LOG_EPS_MAX = 20.0
_RAND_CHUNK = 128


class _SubTree:
    """Container for build-tree return values (multinomial NUTS)."""

    __slots__ = (
        "q_minus",
        "p_minus",
        "grad_minus",
        "q_plus",
        "p_plus",
        "grad_plus",
        "q_sample",
        "log_p_sample",
        "grad_sample",
        "log_weight",
        "diverged",
        "u_turn",
        "alpha_sum",
        "n_alpha",
    )

    def __init__(
        self,
        q_minus,
        p_minus,
        grad_minus,
        q_plus,
        p_plus,
        grad_plus,
        q_sample,
        log_p_sample,
        grad_sample,
        log_weight,
        diverged,
        u_turn,
        alpha_sum,
        n_alpha,
    ):
        self.q_minus = q_minus
        self.p_minus = p_minus
        self.grad_minus = grad_minus
        self.q_plus = q_plus
        self.p_plus = p_plus
        self.grad_plus = grad_plus
        self.q_sample = q_sample
        self.log_p_sample = log_p_sample
        self.grad_sample = grad_sample
        self.log_weight = log_weight
        self.diverged = diverged
        self.u_turn = u_turn
        self.alpha_sum = alpha_sum
        self.n_alpha = n_alpha


def _logsumexp_float(a: float, b: float) -> float:
    """Numerically stable ``log(exp(a) + exp(b))`` on Python floats."""
    if not math.isfinite(a):
        return b if a < 0.0 and math.isfinite(b) else -float("inf")
    if not math.isfinite(b):
        return a if b < 0.0 else -float("inf")
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


class NUTS(Sampler):
    """No-U-Turn Sampler (Hoffman & Gelman 2014; Betancourt 2016).

    Implements the multinomial-sampling variant of NUTS with dual-averaging
    step-size adaptation during a warmup phase. Each call to ``_sample``
    runs one NUTS iteration: it doubles a balanced binary tree of leapfrog
    states up to ``max_depth`` or until the no-U-turn (or divergence) criterion
    fires, then samples one state from the trajectory weighted by
    ``exp(-H)``.

    Parameters
    ----------
    target : Callable
        Log-density of the target distribution.
    x0 : Sample or torch.Tensor
        Initial chain state.
    step_size : float
        Initial leapfrog step size. Adapted during warmup.
    max_depth : int
        Maximum tree depth (``2 ** max_depth`` is the largest possible
        trajectory length).
    target_accept : float
        Desired average Metropolis-Hastings acceptance, used by dual averaging.
    max_energy_change : float
        Trajectories where the energy changes by more than this are flagged
        as diverging and the tree is terminated early.
    warmup : int
        Number of initial iterations during which the step size is adapted.
        After ``warmup`` steps, ``step_size`` is frozen at the adapted value.
    mass : torch.Tensor, optional
        Mass matrix for the kinetic energy. See
        :class:`~mcmc_samplers.proposals.hamiltonian.HamiltonianDynamics`.
    adapt_mass : {"auto", "none", "diag", "full"}, optional
        Warmup mass-matrix adaptation schedule (Stan-style expanding Welford
        windows). ``"auto"`` adapts ``"full"`` for ``dim <= 25`` and ``"diag"``
        for larger dimensions when ``mass is None`` and ``warmup >= 40``, and
        ``"none"`` otherwise.
    """

    def __init__(
        self,
        target: Callable[[torch.Tensor], torch.Tensor],
        x0: Union[Sample, torch.Tensor],
        step_size: float = 0.25,
        max_depth: int = 10,
        target_accept: float = 0.8,
        max_energy_change: float = 1000.0,
        warmup: int = 1000,
        mass: torch.Tensor | None = None,
        adapt_mass: str = "auto",
        generator: torch.Generator | None = None,
    ):
        if adapt_mass not in ("auto", "none", "diag", "full"):
            raise ValueError(
                f"adapt_mass must be one of 'auto', 'none', 'diag', 'full', got {adapt_mass!r}"
            )
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if not math.isfinite(target_accept) or not (0.0 < target_accept < 1.0):
            raise ValueError(
                f"target_accept must lie in (0, 1), got {target_accept}"
            )
        if not math.isfinite(max_energy_change) or max_energy_change <= 0.0:
            raise ValueError(
                f"max_energy_change must be finite and positive, got {max_energy_change}"
            )
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")

        point = x0.point if isinstance(x0, Sample) else x0
        if point.ndim != 1:
            point = point.reshape(-1)
        dim = int(point.shape[-1])

        dynamics = HamiltonianDynamics(
            target=target,
            dim=dim,
            step_size=step_size,
            num_steps=1,
            mass=mass,
            device=point.device,
            dtype=point.dtype,
        )
        super().__init__(
            target=target,
            x0=x0,
            proposals=[dynamics],
            acceptance_kernels=[
                lambda y: torch.zeros((), dtype=self.dtype, device=self.device)
            ],
            generator=generator,
            noisy=False,
            reeval=0,
        )

        self.max_depth = int(max_depth)
        self.target_accept = float(target_accept)
        self.max_energy_change = float(max_energy_change)
        self.warmup = int(warmup)
        self.adapt_mass = str(adapt_mass)

        if self.adapt_mass == "auto":
            if mass is not None or self.warmup < 40:
                self._mass_mode = "none"
            else:
                self._mass_mode = "full" if dim <= 25 else "diag"
        else:
            self._mass_mode = self.adapt_mass

        self._configure_mass_schedule()

        self._mass_win_idx = 0
        self._welford_n = 0
        self._welford_mean = torch.zeros(dim, device=point.device, dtype=point.dtype)
        if self._mass_mode == "full":
            self._welford_m2 = torch.zeros(
                dim, dim, device=point.device, dtype=point.dtype
            )
        else:
            self._welford_m2 = torch.zeros(dim, device=point.device, dtype=point.dtype)

        self._gamma = 0.05
        self._t0 = 10.0
        self._kappa = 0.75
        self._mu = log(10.0 * step_size)
        self._H_bar = 0.0
        self._log_eps_bar = log(step_size)
        self._adapt_step = 0
        self._warmup_step = 0
        self._rand_buf: list[float] = []
        self._rand_pos: int = 0
        self.last_tree_depth = 0
        self.last_alpha = 1.0
        self.last_diverged = False

    def _configure_mass_schedule(self) -> None:
        self._mass_init_buf = min(50, max(5, int(0.08 * self.warmup)))
        term_buf = min(75, max(5, int(0.10 * self.warmup)))
        self._mass_adapt_end = self.warmup - term_buf
        mid_len = self._mass_adapt_end - self._mass_init_buf
        if self._mass_mode != "none" and mid_len >= 10:
            if mid_len >= 120:
                w1 = self._mass_init_buf + max(25, min(60, mid_len // 6))
                w2 = w1 + max(50, (self._mass_adapt_end - w1) // 3)
                self._mass_window_ends: tuple[int, ...] = (
                    w1,
                    w2,
                    self._mass_adapt_end,
                )
            elif mid_len >= 40:
                self._mass_window_ends = (
                    self._mass_init_buf + mid_len // 3,
                    self._mass_adapt_end,
                )
            else:
                self._mass_window_ends = (self._mass_adapt_end,)
        else:
            self._mass_mode = "none"
            self._mass_window_ends = ()

    @property
    def dynamics(self) -> HamiltonianDynamics:
        return self.proposals[0]

    @property
    def step_size(self) -> float:
        return self.dynamics.step_size

    @property
    def x(self) -> HamiltonianSample:
        return self._x

    @x.setter
    def x(self, value: Union[torch.Tensor, Sample]) -> None:
        # See ``HamiltonianMonteCarlo.x`` setter: the hot path adopts the
        # already-detached HamiltonianSample produced internally; callers that
        # want to retain ownership should clone before assigning.
        if isinstance(value, HamiltonianSample):
            new = value
        elif isinstance(value, Sample):
            new = HamiltonianSample(
                point=value.point,
                log_prob=value.log_prob,
                grad=value.grad,
            )
        elif isinstance(value, torch.Tensor):
            new = HamiltonianSample(point=value.detach())
        else:
            raise TypeError(
                f"x must be a Sample or torch.Tensor, got {type(value).__name__}"
            )

        point = new.point
        if point.ndim != 1:
            point = point.reshape(-1)
        if point.requires_grad:
            point = point.detach()
        if point is not new.point:
            new.point = point

        if new.log_prob is None or new.grad is None:
            log_prob, grad = log_prob_and_grad(self.target, point)
            new.log_prob = log_prob
            new.grad = grad
        else:
            if new.log_prob.requires_grad:
                new.log_prob = new.log_prob.detach()
            if new.grad.requires_grad:
                new.grad = new.grad.detach()
        self._x = new

    def _sample_momentum(self) -> torch.Tensor:
        return self.dynamics._sample_momentum(generator=self.generator)

    def _hamiltonian(self, q_log_prob: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return -q_log_prob + self.dynamics.kinetic_energy(p)

    def _uniform_float(self) -> float:
        if self.generator.device.type == "cpu":
            return float(
                torch.rand(
                    (),
                    generator=self.generator,
                    device=self.generator.device,
                    dtype=self._x.point.dtype,
                ).item()
            )
        if self._rand_pos >= len(self._rand_buf):
            self._rand_buf = torch.rand(
                _RAND_CHUNK,
                generator=self.generator,
                device=self.generator.device,
                dtype=self._x.point.dtype,
            ).tolist()
            self._rand_pos = 0
        val = self._rand_buf[self._rand_pos]
        self._rand_pos += 1
        return val

    def _leaf(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        grad: torch.Tensor,
        h0_val: float,
        direction: int,
    ) -> _SubTree:
        """Single leapfrog step in direction ``+1`` or ``-1``; one tree leaf."""
        step = direction * self.step_size
        q_new, p_new, log_prob_new, grad_new = self.dynamics._leapfrog_single_step(
            q, p, grad, step_size=step
        )
        h_new_val = float(self._hamiltonian(log_prob_new, p_new).item())
        if not math.isfinite(h_new_val) or not math.isfinite(h0_val):
            log_weight = -float("inf")
            diverged = True
            accept_prob = 0.0
        else:
            log_weight = h0_val - h_new_val
            diverged = abs(h_new_val - h0_val) > self.max_energy_change
            accept_prob = 1.0 if log_weight >= 0.0 else math.exp(log_weight)
        return _SubTree(
            q_minus=q_new,
            p_minus=p_new,
            grad_minus=grad_new,
            q_plus=q_new,
            p_plus=p_new,
            grad_plus=grad_new,
            q_sample=q_new,
            log_p_sample=log_prob_new,
            grad_sample=grad_new,
            log_weight=log_weight,
            diverged=diverged,
            u_turn=False,
            alpha_sum=accept_prob,
            n_alpha=1,
        )

    def _u_turn(
        self,
        q_minus: torch.Tensor,
        p_minus: torch.Tensor,
        q_plus: torch.Tensor,
        p_plus: torch.Tensor,
    ) -> bool:
        """Euclidean-metric generalized U-turn check in whitened coordinates.

        With whitening ``q_tilde = M^{1/2} q`` and ``p_tilde = M^{-1/2} p``,
        the inner product ``(q_tilde^+ - q_tilde^-)^T p_tilde`` simplifies
        identically to ``(q^+ - q^-)^T p`` — exact under any mass matrix ``M``
        and avoiding two ``M^{-1}`` products per check.
        """
        delta = q_plus - q_minus
        if delta.device.type == "cpu":
            if float(torch.dot(delta, p_minus).item()) < 0.0:
                return True
            return float(torch.dot(delta, p_plus).item()) < 0.0
        dots = torch.stack((p_minus, p_plus)) @ delta
        return bool((dots < 0.0).any().item())

    def _build_tree(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        grad: torch.Tensor,
        h0_val: float,
        direction: int,
        depth: int,
    ) -> _SubTree:
        if depth == 0:
            return self._leaf(q, p, grad, h0_val, direction)

        left = self._build_tree(q, p, grad, h0_val, direction, depth - 1)
        if left.diverged or left.u_turn:
            return left

        if direction == -1:
            right = self._build_tree(
                left.q_minus, left.p_minus, left.grad_minus, h0_val, direction, depth - 1
            )
        else:
            right = self._build_tree(
                left.q_plus, left.p_plus, left.grad_plus, h0_val, direction, depth - 1
            )

        if right.diverged or right.u_turn:
            combined_log_weight = left.log_weight
            pick_right = False
        else:
            combined_log_weight = _logsumexp_float(left.log_weight, right.log_weight)
            if math.isfinite(combined_log_weight):
                log_prob_pick_right = right.log_weight - combined_log_weight
                u = self._uniform_float()
                pick_right = (u > 0.0) and (math.log(u) < log_prob_pick_right)
            else:
                pick_right = False

        if pick_right:
            q_sample = right.q_sample
            log_p_sample = right.log_p_sample
            grad_sample = right.grad_sample
        else:
            q_sample = left.q_sample
            log_p_sample = left.log_p_sample
            grad_sample = left.grad_sample

        if direction == -1:
            q_minus, p_minus, grad_minus = right.q_minus, right.p_minus, right.grad_minus
            q_plus, p_plus, grad_plus = left.q_plus, left.p_plus, left.grad_plus
        else:
            q_minus, p_minus, grad_minus = left.q_minus, left.p_minus, left.grad_minus
            q_plus, p_plus, grad_plus = right.q_plus, right.p_plus, right.grad_plus

        u_turn = right.u_turn or (
            not right.diverged and self._u_turn(q_minus, p_minus, q_plus, p_plus)
        )

        return _SubTree(
            q_minus=q_minus,
            p_minus=p_minus,
            grad_minus=grad_minus,
            q_plus=q_plus,
            p_plus=p_plus,
            grad_plus=grad_plus,
            q_sample=q_sample,
            log_p_sample=log_p_sample,
            grad_sample=grad_sample,
            log_weight=combined_log_weight,
            diverged=right.diverged,
            u_turn=u_turn,
            alpha_sum=left.alpha_sum + right.alpha_sum,
            n_alpha=left.n_alpha + right.n_alpha,
        )

    def _find_reasonable_step_size(self) -> None:
        q = self._x.point
        log_p = self._x.log_prob
        grad = self._x.grad
        p = self._sample_momentum()
        h0_val = float(self._hamiltonian(log_p, p).item())
        cur_eps = float(self.dynamics.step_size)
        if not math.isfinite(cur_eps) or cur_eps <= 0.0:
            cur_eps = 0.25
        eps = min(max(cur_eps, 1e-4), 1.0)
        if not math.isfinite(h0_val):
            self.dynamics.step_size = eps
            return
        for _ in range(6):
            q1, p1, lp1, g1 = self.dynamics._leapfrog_single_step(
                q, p, grad, step_size=eps
            )
            h1_val = float(self._hamiltonian(lp1, p1).item())
            finite = math.isfinite(h1_val)
            log_alpha = (h0_val - h1_val) if finite else -float("inf")
            if finite and log_alpha > _LOG_08:
                eps = min(eps * 2.0, 2.0)
            elif not finite or log_alpha < _LOG_02:
                eps = max(eps * 0.5, 1e-5)
            else:
                break
        self.dynamics.step_size = eps

    def _update_mass_adaptation(self, point: torch.Tensor) -> bool:
        """Update windowed Welford metric estimate; return True when mass updated."""
        if self._mass_mode == "none" or self._mass_win_idx >= len(self._mass_window_ends):
            return False
        if self._warmup_step < self._mass_init_buf or self._warmup_step >= self._mass_adapt_end:
            return False

        x = point.detach()
        self._welford_n += 1
        n = self._welford_n
        delta = x - self._welford_mean
        self._welford_mean.add_(delta, alpha=1.0 / n)
        if self._mass_mode == "full":
            if n > 1:
                self._welford_m2.add_(torch.outer(delta, delta), alpha=(n - 1) / n)
        else:
            self._welford_m2.addcmul_(delta, x - self._welford_mean)

        if self._warmup_step + 1 != self._mass_window_ends[self._mass_win_idx]:
            return False

        updated = False
        if n >= 5:
            reg = 1e-3
            w = n / (n + 5.0)
            if self._mass_mode == "diag":
                var = w * (self._welford_m2 / (n - 1)) + (1.0 - w) * reg
                new_mass = 1.0 / var.clamp_min(1e-8)
            else:
                cov = w * (self._welford_m2 / (n - 1))
                cov.diagonal().add_((1.0 - w) * reg)
                cov = 0.5 * (cov + cov.T)
                try:
                    chol = _cholesky_with_jitter(cov, eps=1e-8)
                    new_mass = torch.cholesky_inverse(chol, upper=False)
                except torch.linalg.LinAlgError:
                    diag_var = cov.diagonal().clamp_min(1e-8)
                    new_mass = torch.diag(1.0 / diag_var)
            self.dynamics.set_mass(new_mass)
            updated = True

        self._mass_win_idx += 1
        self._welford_n = 0
        self._welford_mean.zero_()
        self._welford_m2.zero_()
        return updated

    def _adapt_step_size(self, alpha: float) -> None:
        if not math.isfinite(alpha):
            alpha = 0.0
        self._adapt_step += 1
        m = float(self._adapt_step)
        weight = 1.0 / (m + self._t0)
        self._H_bar = (1.0 - weight) * self._H_bar + weight * (
            self.target_accept - alpha
        )
        log_eps = self._mu - math.sqrt(m) / self._gamma * self._H_bar
        log_eps = min(max(log_eps, _LOG_EPS_MIN), _LOG_EPS_MAX)
        eta = m ** (-self._kappa)
        self._log_eps_bar = min(
            max(eta * log_eps + (1.0 - eta) * self._log_eps_bar, _LOG_EPS_MIN),
            _LOG_EPS_MAX,
        )
        self.dynamics.step_size = math.exp(log_eps)

    def _sample(self) -> int:
        q0 = self._x.point
        p0 = self._sample_momentum()
        grad0 = self._x.grad
        log_p0 = self._x.log_prob

        h0_val = float(self._hamiltonian(log_p0, p0).item())

        q_minus = q_plus = q0
        p_minus = p_plus = p0
        grad_minus = grad_plus = grad0
        q_sample = q0
        log_p_sample = log_p0
        grad_sample = grad0
        log_total_weight = 0.0

        depth = 0
        diverged = False
        u_turn = False
        alpha_sum = 0.0
        n_alpha = 0

        while depth < self.max_depth and not u_turn and not diverged:
            direction = 1 if self._uniform_float() < 0.5 else -1
            if direction == -1:
                subtree = self._build_tree(
                    q_minus, p_minus, grad_minus, h0_val, direction, depth
                )
            else:
                subtree = self._build_tree(
                    q_plus, p_plus, grad_plus, h0_val, direction, depth
                )

            alpha_sum += subtree.alpha_sum
            n_alpha += subtree.n_alpha

            if not subtree.diverged and not subtree.u_turn:
                if math.isfinite(subtree.log_weight):
                    log_prob_pick = subtree.log_weight - log_total_weight
                    if log_prob_pick >= 0.0:
                        pick = True
                    else:
                        u = self._uniform_float()
                        pick = (u > 0.0) and (math.log(u) < log_prob_pick)
                    if pick:
                        q_sample = subtree.q_sample
                        log_p_sample = subtree.log_p_sample
                        grad_sample = subtree.grad_sample
                log_total_weight = _logsumexp_float(
                    log_total_weight, subtree.log_weight
                )

            if direction == -1:
                q_minus, p_minus, grad_minus = (
                    subtree.q_minus,
                    subtree.p_minus,
                    subtree.grad_minus,
                )
            else:
                q_plus, p_plus, grad_plus = (
                    subtree.q_plus,
                    subtree.p_plus,
                    subtree.grad_plus,
                )

            if subtree.diverged:
                diverged = True
                break
            if subtree.u_turn or self._u_turn(q_minus, p_minus, q_plus, p_plus):
                u_turn = True
            depth += 1

        self.last_tree_depth = depth
        self.last_diverged = diverged
        alpha = (alpha_sum / n_alpha) if n_alpha > 0 else 0.0
        self.last_alpha = alpha

        moved = q_sample is not q0
        # ``q_sample``, ``log_p_sample`` and ``grad_sample`` are already
        # detached outputs of ``leapfrog`` (or the prior ``self._x`` if the
        # trajectory never moved off the origin), and nothing else holds a
        # reference to them, so we adopt them directly instead of paying for
        # three detach+clone operations per step.
        self._x = HamiltonianSample(
            point=q_sample,
            log_prob=log_p_sample,
            grad=grad_sample,
        )

        if self._warmup_step < self.warmup:
            self._adapt_step_size(alpha)
            if self._update_mass_adaptation(q_sample):
                self._find_reasonable_step_size()
                self._H_bar = 0.0
                self._log_eps_bar = math.log(self.dynamics.step_size)
                self._mu = math.log(10.0 * self.dynamics.step_size)
                self._adapt_step = 0
            self._warmup_step += 1
            if self._warmup_step >= self.warmup:
                self.dynamics.step_size = math.exp(self._log_eps_bar)

        return 1 if moved else 0

    def to(
        self,
        *args,
        device: torch.device | str | int | None = None,
        dtype: torch.dtype | None = None,
    ) -> NUTS:
        target_device, target_dtype = parse_to_args(*args, device=device, dtype=dtype)
        super().to(device=target_device, dtype=target_dtype)
        self._welford_mean = move_tensor(
            self._welford_mean, target_device, target_dtype
        )
        self._welford_m2 = move_tensor(self._welford_m2, target_device, target_dtype)
        if target_device is not None:
            self._rand_buf = []
            self._rand_pos = 0
        return self

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update(
            {
                "step_size": self.dynamics.step_size,
                "H_bar": self._H_bar,
                "log_eps_bar": self._log_eps_bar,
                "adapt_step": self._adapt_step,
                "warmup_step": self._warmup_step,
                "warmup": self.warmup,
                "max_depth": self.max_depth,
                "target_accept": self.target_accept,
                "max_energy_change": self.max_energy_change,
                "mu": self._mu,
                "adapt_mass": self.adapt_mass,
                "mass_mode": self._mass_mode,
                "mass_win_idx": self._mass_win_idx,
                "mass_init_buf": self._mass_init_buf,
                "mass_adapt_end": self._mass_adapt_end,
                "mass_window_ends": tuple(self._mass_window_ends),
                "welford_n": self._welford_n,
                "welford_mean": self._welford_mean.detach().clone(),
                "welford_m2": self._welford_m2.detach().clone(),
                "rand_buf": list(self._rand_buf),
                "rand_pos": self._rand_pos,
            }
        )
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.dynamics.step_size = float(state["step_size"])
        self._H_bar = float(state["H_bar"])
        self._log_eps_bar = float(state["log_eps_bar"])
        self._adapt_step = int(state["adapt_step"])
        self._warmup_step = int(state.get("warmup_step", self._adapt_step))
        self.warmup = int(state["warmup"])
        self.max_depth = int(state["max_depth"])
        self.target_accept = float(state["target_accept"])
        self.max_energy_change = float(state["max_energy_change"])
        self._mu = float(state["mu"])
        self.adapt_mass = str(state.get("adapt_mass", "none"))
        self._mass_mode = str(state.get("mass_mode", "none"))
        self._mass_win_idx = int(state.get("mass_win_idx", 0))
        if "mass_window_ends" in state:
            self._mass_init_buf = int(state["mass_init_buf"])
            self._mass_adapt_end = int(state["mass_adapt_end"])
            self._mass_window_ends = tuple(int(x) for x in state["mass_window_ends"])
        else:
            self._configure_mass_schedule()
        self._welford_n = int(state.get("welford_n", 0))
        if "welford_mean" in state:
            self._welford_mean = state["welford_mean"].clone()
        if "welford_m2" in state:
            self._welford_m2 = state["welford_m2"].clone()
        self._rand_buf = list(state.get("rand_buf", []))
        self._rand_pos = int(state.get("rand_pos", 0))
