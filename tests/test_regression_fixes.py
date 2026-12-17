"""Regression tests for numerical stability, dtype alignment, and diagnostic edge cases."""

from __future__ import annotations

import math

import pytest
import torch

from mcmc_samplers import (
    DelayedRejectionAdaptiveMetropolis,
    GaussianRandomWalk,
    HamiltonianMonteCarlo,
    MetropolisAdjustedLangevin,
    NUTS,
    Sample,
    diagnostics,
)
from mcmc_samplers.utils.autograd import log_prob_and_grad


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_log_prob_and_grad_handles_nonfinite_and_detached_target():
    def box_target(x: torch.Tensor) -> torch.Tensor:
        if (x.abs() > 1.0).any():
            return torch.tensor(-float("inf"), dtype=x.dtype, device=x.device)
        return -0.5 * x.pow(2).sum()

    lp_out, grad_out = log_prob_and_grad(box_target, torch.tensor([2.0, 0.0]))
    assert torch.isneginf(lp_out)
    assert torch.equal(grad_out, torch.zeros(2, dtype=lp_out.dtype))

    def log_barrier(x: torch.Tensor) -> torch.Tensor:
        return torch.log(1.0 - x.pow(2).sum())

    lp_bar, grad_bar = log_prob_and_grad(log_barrier, torch.tensor([1.0, 0.0]))
    assert torch.isneginf(lp_bar)
    assert torch.equal(grad_bar, torch.zeros(2, dtype=lp_bar.dtype))

    lp_nan, grad_nan = log_prob_and_grad(log_barrier, torch.tensor([1.5, 0.0]))
    assert torch.isnan(lp_nan)
    assert torch.equal(grad_nan, torch.zeros(2, dtype=lp_nan.dtype))

    def const_target(x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(-3.0, dtype=x.dtype, device=x.device)

    lp_c, grad_c = log_prob_and_grad(const_target, torch.tensor([0.5, -0.5]))
    assert float(lp_c.item()) == pytest.approx(-3.0)
    assert torch.equal(grad_c, torch.zeros(2, dtype=lp_c.dtype))


def test_nuts_handles_barrier_and_nonfinite_states_without_nan_step_size():
    def box_target(x: torch.Tensor) -> torch.Tensor:
        if (x.abs() > 1.0).any():
            return torch.tensor(-float("inf"), dtype=x.dtype, device=x.device)
        return -0.5 * x.pow(2).sum()

    s_box = NUTS(
        box_target,
        torch.zeros(2, dtype=torch.float64),
        step_size=1.5,
        warmup=10,
        max_depth=3,
        generator=_gen(0),
    )
    samples_box, lps_box = s_box(20, show_progress=False)
    assert math.isfinite(s_box.step_size)
    assert s_box.step_size > 0.0
    assert torch.isfinite(samples_box).all()
    assert torch.isfinite(lps_box).all()

    def ball_barrier(x: torch.Tensor) -> torch.Tensor:
        return torch.log(1.0 - x.pow(2).sum())

    s_ball = NUTS(
        ball_barrier,
        torch.zeros(2, dtype=torch.float64),
        step_size=2.0,
        warmup=10,
        max_depth=3,
        generator=_gen(1),
    )
    samples_ball, lps_ball = s_ball(20, show_progress=False)
    assert math.isfinite(s_ball.step_size)
    assert s_ball.step_size > 0.0
    assert torch.isfinite(samples_ball).all()
    assert torch.isfinite(lps_ball).all()
    assert (samples_ball.pow(2).sum(dim=-1) < 1.0).all()


def test_hmc_leapfrog_short_circuits_on_nonfinite_target():
    calls = {"n": 0}

    def ball_barrier(x: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return torch.log(1.0 - x.pow(2).sum())

    hmc = HamiltonianMonteCarlo(
        ball_barrier,
        torch.zeros(2, dtype=torch.float64),
        step_size=3.0,
        num_steps=10,
        generator=_gen(0),
    )
    calls["n"] = 0
    samples, lps = hmc(6, show_progress=False)
    # With step_size=3.0 from the origin inside a unit ball, leapfrog leaves
    # support on step 1 and should short-circuit rather than burning all L=10 evals.
    assert calls["n"] < 6 * 10
    assert torch.isfinite(samples).all()
    assert torch.isfinite(lps).all()


def test_mala_and_grw_handle_mixed_float32_preconditioner_and_float64_state():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    x0 = torch.zeros(2, dtype=torch.float64)
    pre32 = torch.eye(2, dtype=torch.float32) * 0.5
    mala = MetropolisAdjustedLangevin(
        target, x0, step_size=0.25, preconditioner=pre32, generator=_gen(0)
    )
    mala_samples, _ = mala(10, show_progress=False)
    assert mala_samples.dtype == torch.float64
    assert torch.isfinite(mala_samples).all()

    grw = GaussianRandomWalk(cov=pre32)
    prop = grw.propose([Sample(x0)], N=1, generator=_gen(0))
    assert prop.point.dtype == torch.float64
    assert grw.log_prob([Sample(x0), prop]).dtype == torch.float64

    dram = DelayedRejectionAdaptiveMetropolis(
        target, x0, cov=pre32 * 20.0, n0=50, generator=_gen(0)
    )
    dram_samples, _ = dram(20, show_progress=False)
    assert dram_samples.dtype == torch.float64


def test_diagnostics_rhat_flags_constant_and_disjoint_stuck_chains():
    stuck_same = torch.ones(4, 20, 2, dtype=torch.float64)
    r_same = diagnostics.rhat(stuck_same)
    assert torch.isnan(r_same).all()

    stuck_disjoint = (
        torch.arange(4, dtype=torch.float64)[:, None, None].expand(4, 20, 2).clone()
    )
    r_disjoint = diagnostics.rhat(stuck_disjoint)
    assert torch.isinf(r_disjoint).all()

    # Symmetric two-cluster stuck chains: |x - median| is constant (tail W=B=0),
    # while bulk still has zero within-chain variance and nonzero between-chain variance.
    stuck_sym = torch.cat(
        [
            -torch.ones(2, 20, 1, dtype=torch.float64),
            torch.ones(2, 20, 1, dtype=torch.float64),
        ],
        dim=0,
    )
    r_sym = diagnostics.rhat(stuck_sym)
    assert torch.isinf(r_sym).all()

    g_same = diagnostics.gelman_rubin(stuck_same)
    g_disjoint = diagnostics.gelman_rubin(stuck_disjoint)
    assert torch.isnan(g_same).all()
    assert torch.isinf(g_disjoint).all()


@pytest.mark.parametrize("adapt_mode", ["diag", "full"])
def test_nuts_adapt_mass_recovers_anisotropic_correlated_gaussian(adapt_mode: str):
    dim = 6
    sd = torch.linspace(0.3, 2.5, dim, dtype=torch.float64)
    idx = torch.arange(dim, dtype=torch.float64)
    corr = 0.85 ** (idx[:, None] - idx[None, :]).abs()
    cov = sd[:, None] * corr * sd[None, :]
    chol = torch.linalg.cholesky(cov, upper=False)
    prec = torch.cholesky_inverse(chol, upper=False)
    mean = torch.linspace(-1.0, 1.0, dim, dtype=torch.float64)

    def log_prob(x: torch.Tensor) -> torch.Tensor:
        d = x - mean
        return -0.5 * (d @ prec @ d)

    sampler = NUTS(
        log_prob,
        x0=torch.zeros(dim, dtype=torch.float64),
        step_size=0.2,
        warmup=200,
        max_depth=8,
        adapt_mass=adapt_mode,
        generator=_gen(42),
    )
    samples, _ = sampler(800, burn_in=200, show_progress=False)
    assert sampler.dynamics.mass is not None
    step_after_warmup = sampler.step_size
    mass_after_warmup = sampler.dynamics.mass.clone()

    # Step size and mass remain strictly frozen after warmup completes.
    sampler(20, show_progress=False)
    assert sampler.step_size == pytest.approx(step_after_warmup)
    assert torch.equal(sampler.dynamics.mass, mass_after_warmup)

    ess = diagnostics.effective_sample_size(samples)
    assert float(ess.min().item()) > 80.0
    assert torch.allclose(samples.mean(dim=0), mean, atol=0.35)


def test_nuts_adapt_mass_state_dict_resumable():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * (x[0] ** 2 / 4.0 + x[1] ** 2 / 0.25)

    a = NUTS(target, torch.zeros(2), warmup=120, adapt_mass="full", generator=_gen(0))
    a(50, show_progress=False)
    state = a.state_dict()
    expected, _ = a(100, show_progress=False)

    b = NUTS(target, torch.zeros(2), warmup=120, adapt_mass="full", generator=_gen(99))
    b.load_state_dict(state)
    got, _ = b(100, show_progress=False)
    assert torch.allclose(expected, got)

