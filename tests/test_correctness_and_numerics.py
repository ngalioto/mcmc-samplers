"""Regression and invariant tests for correctness, edge cases, and numerical stability."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import biject_to, constraints

from mcmc_samplers import (
    NUTS,
    AdaptiveCovariance,
    AdaptiveMetropolis,
    DelayedRejectionAdaptiveMetropolis,
    GaussianRandomWalk,
    HamiltonianDynamics,
    HamiltonianMonteCarlo,
    HamiltonianSample,
    LangevinProposal,
    MetropolisAdjustedLangevin,
    MetropolisHastings,
    ParallelTempering,
    PreconditionedCrankNicolson,
    PreconditionedCrankNicolsonSampler,
    Sample,
    ScaledCovariance,
    diagnostics,
    transformed_target,
)
from mcmc_samplers.diagnostics import _average_ranks
from mcmc_samplers.proposals.gaussian_random_walk import _cholesky_with_jitter
from mcmc_samplers.samplers.delayed_rejection import DelayedRejection
from mcmc_samplers.utils.autograd import log_prob_and_grad


def _gen(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


# -----------------------------------------------------------------------------
# Cholesky jitter & GaussianRandomWalk / AdaptiveCovariance / ScaledCovariance
# -----------------------------------------------------------------------------


def test_cholesky_with_jitter_handles_zero_eps_and_float32_scale():
    singular64 = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    chol64 = _cholesky_with_jitter(singular64, eps=0.0)
    assert torch.isfinite(chol64).all()
    assert torch.allclose(chol64 @ chol64.T, singular64, atol=1e-4)

    # In float32, eps=1e-8 is below machine epsilon for scale=1e4; must floor
    # at finfo.eps * scale so jitter makes progress immediately.
    singular32 = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32) * 1e4
    chol32 = _cholesky_with_jitter(singular32, eps=1e-8)
    assert torch.isfinite(chol32).all()
    assert torch.allclose(chol32 @ chol32.T, singular32, rtol=1e-2, atol=1.0)


def test_cholesky_with_jitter_rejects_nonfinite_immediately():
    nan_mat = torch.tensor([[1.0, float("nan")], [float("nan"), 1.0]])
    with pytest.raises(torch.linalg.LinAlgError):
        _cholesky_with_jitter(nan_mat)

    inf_mat = torch.tensor([[float("inf"), 0.0], [0.0, 1.0]])
    with pytest.raises(torch.linalg.LinAlgError):
        _cholesky_with_jitter(inf_mat)


def test_adaptive_covariance_validation_and_n0_zero():
    eye2 = torch.eye(2)
    for bad_sd in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AdaptiveCovariance(cov=eye2, sd=bad_sd)
    for bad_eps in (-1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AdaptiveCovariance(cov=eye2, eps=bad_eps)
    with pytest.raises(ValueError):
        AdaptiveCovariance(cov=eye2, n0=-1)

    # n0=0 must not crash on iteration 1 and must start adapting at iteration 2.
    prop = AdaptiveCovariance(cov=eye2, sd=1.0, n0=0, eps=1e-6)
    prop._adapt(torch.tensor([1.0, 2.0]))
    assert torch.allclose(prop.cov, eye2)
    prop._adapt(torch.tensor([-1.0, 0.5]))
    assert torch.isfinite(prop.sqrt_cov).all()


def test_adaptive_covariance_adapt_handles_mixed_dtype():
    prop = AdaptiveCovariance(cov=torch.eye(2, dtype=torch.float32), n0=2, eps=1e-6)
    for i in range(5):
        prop._adapt(torch.tensor([float(i), -float(i)], dtype=torch.float64))
    assert prop.sqrt_cov.dtype == torch.float32
    assert torch.isfinite(prop.sqrt_cov).all()


def test_scaled_covariance_matches_explicit_grw_and_validates_gamma():
    for bad_gamma in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ScaledCovariance(GaussianRandomWalk(cov=torch.eye(2)), gamma=bad_gamma)

    cov = torch.tensor([[2.0, 0.7], [0.7, 1.5]])
    base = GaussianRandomWalk(cov=cov)
    gamma = 0.04
    scaled = ScaledCovariance(base, gamma=gamma)
    explicit = GaussianRandomWalk(sqrt_cov=scaled.sqrt_cov)

    a = Sample(torch.tensor([0.5, -1.0]))
    b = Sample(torch.tensor([-0.3, 0.8]))
    assert torch.allclose(scaled.log_prob([a, b]), explicit.log_prob([a, b]), atol=1e-12)

    a_b = Sample(torch.randn(8, 2, generator=_gen(0)))
    b_b = Sample(torch.randn(8, 2, generator=_gen(1)))
    assert torch.allclose(
        scaled.log_prob([a_b, b_b]), explicit.log_prob([a_b, b_b]), atol=1e-12
    )
    p1 = scaled.propose([a_b], generator=_gen(5))
    p2 = explicit.propose([a_b], generator=_gen(5))
    assert torch.allclose(p1.point, p2.point, atol=1e-12)


def test_grw_batched_log_prob_matches_per_row():
    cov = torch.tensor([[1.5, -0.4, 0.2], [-0.4, 2.0, 0.5], [0.2, 0.5, 1.2]])
    prop = GaussianRandomWalk(cov=cov)
    a = torch.randn(12, 3, generator=_gen(0))
    b = torch.randn(12, 3, generator=_gen(1))
    batched_lp = prop.log_prob([Sample(a), Sample(b)])
    per_row = torch.stack(
        [prop.log_prob([Sample(a[i]), Sample(b[i])]) for i in range(12)]
    )
    assert torch.allclose(batched_lp, per_row, atol=1e-12)


def test_proposal_dim_mismatch_raises_at_init():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum(dim=-1)

    x0 = torch.zeros(3)
    cov2 = torch.eye(2)
    with pytest.raises(ValueError):
        MetropolisHastings(target, x0, cov=cov2)
    with pytest.raises(ValueError):
        AdaptiveMetropolis(target, x0, cov=cov2)
    with pytest.raises(ValueError):
        DelayedRejectionAdaptiveMetropolis(target, x0, cov=cov2)
    with pytest.raises(ValueError):
        MetropolisAdjustedLangevin(target, x0, preconditioner=cov2)
    with pytest.raises(ValueError):
        PreconditionedCrankNicolsonSampler(target, x0, prior_cov=cov2)
    with pytest.raises(ValueError):
        DelayedRejection(target, x0, proposals=[])


# -----------------------------------------------------------------------------
# HMC, MALA, pCN, Sampler validation & edge cases
# -----------------------------------------------------------------------------


def test_hamiltonian_validation_and_sample_p_preservation():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    with pytest.raises(ValueError):
        HamiltonianDynamics(target, dim=0)
    for bad_step in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            HamiltonianDynamics(target, dim=2, step_size=bad_step)
    with pytest.raises(ValueError):
        HamiltonianDynamics(target, dim=2, num_steps=0)
    for bad_mass in (
        torch.tensor([1.0, float("nan")]),
        torch.tensor([1.0, float("inf")]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, -2.0]),
    ):
        with pytest.raises(ValueError):
            HamiltonianDynamics(target, dim=2, mass=bad_mass)

    dyn = HamiltonianDynamics(target, dim=2, step_size=0.1, num_steps=1)
    with pytest.raises(ValueError):
        dyn.leapfrog(torch.zeros(2), torch.zeros(2), torch.zeros(2), num_steps=0)

    hs = HamiltonianSample(
        point=torch.tensor([1.0, 2.0]),
        log_prob=torch.tensor(-2.5),
        grad=torch.tensor([-1.0, -2.0]),
        p=torch.tensor([0.3, -0.4]),
    )
    hs_copy = HamiltonianSample(hs)
    assert hs_copy.p is not None and torch.equal(hs_copy.p, hs.p)


def test_hmc_rejects_posinf_target_and_detaches_requires_grad():
    def bad_target(x: torch.Tensor) -> torch.Tensor:
        if x.abs().max() > 0.5:
            return torch.tensor(float("inf"), dtype=x.dtype, device=x.device)
        return -0.5 * x.pow(2).sum()

    x0 = torch.zeros(2, requires_grad=True)
    hmc = HamiltonianMonteCarlo(
        bad_target, x0, step_size=1.0, num_steps=2, generator=_gen(0)
    )
    assert not hmc.x.point.requires_grad
    samples, lps = hmc(30, show_progress=False)
    assert torch.isfinite(samples).all()
    assert torch.isfinite(lps).all()


def test_mala_exploding_gradient_and_validation():
    dist = torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))

    for bad_step in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LangevinProposal(dist.log_prob, step_size=bad_step)

    # Huge step_size + huge initial point overflows proposal to inf; strict
    # MultivariateNormal must not raise ValueError and step must be rejected.
    mala = MetropolisAdjustedLangevin(
        dist.log_prob,
        x0=torch.tensor([1e160, 0.0], dtype=torch.float64),
        step_size=1e160,
        generator=_gen(0),
    )
    samples, _ = mala(5, show_progress=False)
    assert torch.isfinite(samples).all()


def test_pcn_mixed_dtype_and_nan_likelihood():
    def nan_outside(x: torch.Tensor) -> torch.Tensor:
        if x.abs().max() > 0.2:
            return torch.tensor(float("nan"), dtype=x.dtype, device=x.device)
        return -0.5 * x.pow(2).sum(dim=-1)

    with pytest.raises(ValueError):
        PreconditionedCrankNicolson(prior_cov=torch.ones(2, 3), beta=0.5)
    with pytest.raises(ValueError):
        PreconditionedCrankNicolson(prior_cov=torch.eye(2), beta=float("nan"))

    prior_cov_32 = torch.eye(2, dtype=torch.float32)
    x0_64 = torch.zeros(2, dtype=torch.float64)
    pcn = PreconditionedCrankNicolsonSampler(
        nan_outside, x0_64, prior_cov=prior_cov_32, beta=0.8, generator=_gen(0)
    )
    samples, lps = pcn(30, show_progress=False)
    assert samples.dtype == torch.float64
    assert torch.isfinite(samples).all()
    assert torch.isfinite(lps).all()


def test_sampler_noisy_reeval_validation_and_sample_normalization():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    with pytest.raises(ValueError):
        MetropolisHastings(target, torch.zeros(2), cov=torch.eye(2), noisy=True, reeval=0)

    # Sample with 1-D log_prob (1,) and requires_grad point is normalized & detached.
    s = Sample(
        point=torch.zeros(2, requires_grad=True),
        log_prob=torch.tensor([0.0], requires_grad=True),
    )
    mh = MetropolisHastings(target, s, cov=torch.eye(2), generator=_gen(0))
    assert mh.x.log_prob.ndim == 0
    assert not mh.x.point.requires_grad
    assert not mh.x.log_prob.requires_grad
    samples, lps = mh(10, show_progress=False)
    assert samples.shape == (10, 2)
    assert lps.shape == (10,)


# -----------------------------------------------------------------------------
# NUTS correctness: whitened U-turn, step-size stability, resume across configs
# -----------------------------------------------------------------------------


def test_nuts_validation():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    x0 = torch.zeros(2)
    with pytest.raises(ValueError):
        NUTS(target, x0, max_depth=0)
    for bad_acc in (0.0, 1.0, -0.5, float("nan")):
        with pytest.raises(ValueError):
            NUTS(target, x0, target_accept=bad_acc)
    for bad_ec in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            NUTS(target, x0, max_energy_change=bad_ec)
    with pytest.raises(ValueError):
        NUTS(target, x0, warmup=-1)


def test_nuts_uturn_invariant_under_coordinate_rescaling():
    """The whitened Euclidean U-turn check must be invariant under linear
    rescaling q -> D q, p -> D^{-1} p, M -> D^{-2} M."""
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    scales = torch.tensor([100.0, 0.01, 7.5], dtype=torch.float64)
    nuts_iso = NUTS(target, torch.zeros(3), warmup=0, generator=_gen(0))
    nuts_scaled = NUTS(
        target,
        torch.zeros(3),
        warmup=0,
        mass=1.0 / (scales ** 2),
        generator=_gen(0),
    )
    g = _gen(123)
    for _ in range(50):
        qm = torch.randn(3, generator=g)
        pm = torch.randn(3, generator=g)
        qp = torch.randn(3, generator=g)
        pp = torch.randn(3, generator=g)
        u_iso = nuts_iso._u_turn(qm, pm, qp, pp)
        u_scaled = nuts_scaled._u_turn(
            qm * scales, pm / scales, qp * scales, pp / scales
        )
        assert u_iso == u_scaled


def test_nuts_step_size_adaptation_never_overflows_or_underflows():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    nuts = NUTS(target, torch.zeros(2), step_size=0.25, warmup=50000, adapt_mass="none")
    for _ in range(5000):
        nuts._adapt_step_size(0.0)
    assert math.isfinite(nuts.step_size) and nuts.step_size > 0.0

    nuts2 = NUTS(target, torch.zeros(2), step_size=0.25, warmup=50000, adapt_mass="none")
    for _ in range(5000):
        nuts2._adapt_step_size(1.0)
    assert math.isfinite(nuts2.step_size) and nuts2.step_size > 0.0


def test_nuts_nonfinite_initial_state_stays_finite_step_size():
    def impossible(x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(-float("inf"), dtype=x.dtype, device=x.device)

    nuts = NUTS(impossible, torch.zeros(2), warmup=10, max_depth=2, generator=_gen(0))
    nuts(15, show_progress=False)
    assert math.isfinite(nuts.step_size) and nuts.step_size > 0.0


def test_nuts_load_state_dict_into_different_warmup_config():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * (x[0] ** 2 / 4.0 + x[1] ** 2 / 0.25)

    a = NUTS(target, torch.zeros(2), warmup=120, adapt_mass="full", generator=_gen(0))
    a(50, show_progress=False)
    state = a.state_dict()
    expected, _ = a(100, show_progress=False)

    # Load into a NUTS constructed with a completely different warmup/adapt_mass.
    b = NUTS(target, torch.zeros(2), warmup=1000, adapt_mass="none", generator=_gen(99))
    b.load_state_dict(state)
    got, _ = b(100, show_progress=False)
    assert torch.equal(expected, got)


# -----------------------------------------------------------------------------
# ParallelTempering edge cases
# -----------------------------------------------------------------------------


def test_parallel_tempering_validation_and_no_sample_aliasing():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum()

    def factory(t, x0):
        return MetropolisHastings(t, x0, cov=torch.eye(2), generator=_gen(0))

    with pytest.raises(ValueError):
        ParallelTempering(target, torch.zeros(2), factory, betas=(1.0, 1.0, 0.5))
    with pytest.raises(ValueError):
        ParallelTempering(target, torch.zeros(2), factory, betas=(1.0, float("nan")))
    with pytest.raises(ValueError):
        ParallelTempering(target, torch.zeros(2), factory, betas=(1.0, float("inf")))
    with pytest.raises(ValueError):
        ParallelTempering(target, torch.zeros(2), factory, betas=(1.0, 0.5), swap_every=0)

    # Passing a Sample with pre-populated untempered log_prob must NOT leak
    # untempered log_prob or shared Sample identity into hot replicas.
    x0_sample = Sample(point=torch.tensor([2.0, 0.0]), log_prob=torch.tensor(-2.0))
    pt = ParallelTempering(
        target, x0_sample, factory, betas=(1.0, 0.5, 0.25), generator=_gen(0)
    )
    assert pt.replicas[0].x is not pt.replicas[1].x
    assert float(pt.replicas[0].x.log_prob.item()) == pytest.approx(-2.0)
    assert float(pt.replicas[1].x.log_prob.item()) == pytest.approx(-1.0)
    assert float(pt.replicas[2].x.log_prob.item()) == pytest.approx(-0.5)


# -----------------------------------------------------------------------------
# transformed_target & autograd edge cases
# -----------------------------------------------------------------------------


def test_transformed_target_guards_neginf_plus_posinf_nan():
    def clipped(x: torch.Tensor) -> torch.Tensor:
        return torch.where(
            torch.isfinite(x).all(),
            -x.sum(),
            torch.tensor(-float("inf"), dtype=x.dtype, device=x.device),
        )

    positive = biject_to(constraints.positive)
    t_target = transformed_target(clipped, positive)
    val = t_target(torch.tensor([float("inf")]))
    assert torch.isneginf(val)


def test_batched_log_prob_and_grad_isolates_nonfinite_chains():
    def barrier(x: torch.Tensor) -> torch.Tensor:
        return torch.log(1.0 - x.pow(2).sum(dim=-1))

    pts = torch.tensor([[0.2, -0.3], [1.5, 0.0], [0.1, 0.4]], dtype=torch.float64)
    lp, grad = log_prob_and_grad(barrier, pts)
    assert torch.isfinite(lp[0]) and torch.isnan(lp[1]) and torch.isfinite(lp[2])
    assert torch.equal(grad[1], torch.zeros(2, dtype=torch.float64))
    # Finite sibling chains must match exact analytical gradient -2x / (1 - ||x||^2)
    for idx in (0, 2):
        expected = -2.0 * pts[idx] / (1.0 - pts[idx].pow(2).sum())
        assert torch.allclose(grad[idx], expected, atol=1e-12)


# -----------------------------------------------------------------------------
# Diagnostics edge cases & vectorized rank oracle
# -----------------------------------------------------------------------------


def test_diagnostics_validation_and_constant_or_nan_chains():
    with pytest.raises(ValueError):
        diagnostics.autocorrelation(torch.empty(0))
    with pytest.raises(ValueError):
        diagnostics.autocorrelation(torch.ones(5), max_lag=5)
    with pytest.raises(ValueError):
        diagnostics.autocorrelation(torch.ones(5), max_lag=-1)
    with pytest.raises(ValueError):
        diagnostics.effective_sample_size(torch.ones(1))
    with pytest.raises(ValueError):
        diagnostics.gelman_rubin(torch.ones(2, 1))

    # Constant chain must report NaN ESS (undefined), not N.
    ess_const = diagnostics.effective_sample_size(torch.ones(100, 2))
    assert torch.isnan(ess_const).all()

    # Chains containing NaN must report NaN rhat and ESS.
    nan_chains = torch.randn(4, 50, 2)
    nan_chains[0, 10, 0] = float("nan")
    rh = diagnostics.rhat(nan_chains)
    es = diagnostics.effective_sample_size(nan_chains)
    assert torch.isnan(rh[0]) and torch.isfinite(rh[1])
    assert torch.isnan(es[0]) and torch.isfinite(es[1])


def test_average_ranks_matches_reference_with_ties():
    x = torch.tensor(
        [
            [3.0, 1.0, 5.0],
            [1.0, 1.0, 5.0],
            [2.0, 2.0, 5.0],
            [2.0, 2.0, 5.0],
            [2.0, 3.0, 5.0],
        ],
        dtype=torch.float64,
    )
    got = _average_ranks(x)
    expected = torch.tensor(
        [
            [5.0, 1.5, 3.0],
            [1.0, 1.5, 3.0],
            [3.0, 3.5, 3.0],
            [3.0, 3.5, 3.0],
            [3.0, 5.0, 3.0],
        ],
        dtype=torch.float64,
    )
    assert torch.equal(got, expected)
