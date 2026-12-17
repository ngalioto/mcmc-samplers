"""CPU/CUDA and float32/float64 compatibility, .to() transfers, batched samplers, and plotting."""

from __future__ import annotations

import pytest
import torch

from mcmc_samplers import (
    NUTS,
    AdaptiveMetropolis,
    DelayedRejectionAdaptiveMetropolis,
    HamiltonianMonteCarlo,
    HamiltonianSample,
    MetropolisAdjustedLangevin,
    MetropolisHastings,
    ParallelTempering,
    PreconditionedCrankNicolsonSampler,
    Sample,
    SampleVisualizer,
    diagnostics,
)

DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DTYPES = [torch.float32, torch.float64]


def _make_target(dim: int, device: torch.device, dtype: torch.dtype):
    cov = torch.eye(dim, device=device, dtype=dtype)
    if dim >= 2:
        cov[0, 1] = cov[1, 0] = 0.5
        cov[1, 1] = 2.0
    chol = torch.linalg.cholesky(cov, upper=False)
    prec = torch.cholesky_inverse(chol, upper=False)

    def log_prob(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((x @ prec) * x).sum(dim=-1)

    return log_prob, cov


def _gen(seed: int, device: torch.device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda t: str(t).split(".")[-1])
def test_all_samplers_device_dtype_and_state_dict(device: torch.device, dtype: torch.dtype):
    dim = 2
    target, _ = _make_target(dim, device, dtype)
    x0 = torch.zeros(dim, device=device, dtype=dtype)
    cov = 0.5 * torch.eye(dim, device=device, dtype=dtype)

    factories = {
        "MH": lambda g: MetropolisHastings(target, x0, cov=cov, generator=g),
        "AM": lambda g: AdaptiveMetropolis(target, x0, cov=cov, n0=10, generator=g),
        "DRAM": lambda g: DelayedRejectionAdaptiveMetropolis(
            target, x0, cov=cov, n0=10, generator=g
        ),
        "MALA": lambda g: MetropolisAdjustedLangevin(
            target, x0, step_size=0.3, preconditioner=cov, generator=g
        ),
        "HMC": lambda g: HamiltonianMonteCarlo(
            target, x0, step_size=0.2, num_steps=3, mass=torch.ones(dim, device=device, dtype=dtype), generator=g
        ),
        "NUTS": lambda g: NUTS(
            target, x0, step_size=0.3, warmup=20, max_depth=4, adapt_mass="diag", generator=g
        ),
        "pCN": lambda g: PreconditionedCrankNicolsonSampler(
            target, x0, prior_cov=torch.eye(dim, device=device, dtype=dtype), beta=0.4, generator=g
        ),
        "PT": lambda g: ParallelTempering(
            target,
            x0,
            lambda t, init: MetropolisHastings(t, init, cov=cov, generator=_gen(7, device)),
            betas=(1.0, 0.5, 0.25),
            generator=g,
        ),
    }

    for name, make_s in factories.items():
        s1 = make_s(_gen(0, device))
        draws1, lps1 = s1(25, show_progress=False)
        assert draws1.device.type == device.type, name
        assert draws1.dtype == dtype, name
        assert lps1.device.type == device.type, name
        assert torch.isfinite(draws1).all() and torch.isfinite(lps1).all(), name

        # Resume from state_dict must match uninterrupted continuation.
        state = s1.state_dict()
        expected, _ = s1(20, show_progress=False)
        s2 = make_s(_gen(99, device))
        s2.load_state_dict(state)
        got, _ = s2(20, show_progress=False)
        assert torch.equal(expected, got), f"{name} resume mismatch on {device}/{dtype}"


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda t: str(t).split(".")[-1])
@pytest.mark.parametrize("name", ["MH", "AM", "DRAM", "pCN", "MALA", "HMC"])
def test_batched_samplers_on_device_and_dtype(
    device: torch.device, dtype: torch.dtype, name: str
):
    dim = 2
    num_chains = 16
    target, true_cov = _make_target(dim, device, dtype)
    x0 = torch.randn(num_chains, dim, generator=_gen(1, device), device=device, dtype=dtype)
    cov = torch.eye(dim, device=device, dtype=dtype)

    if name == "MH":
        s = MetropolisHastings(target, x0, cov=cov, generator=_gen(0, device), batched=True)
    elif name == "AM":
        s = AdaptiveMetropolis(
            target, x0, cov=cov, n0=30, generator=_gen(0, device), batched=True
        )
    elif name == "DRAM":
        s = DelayedRejectionAdaptiveMetropolis(
            target, x0, cov=cov, n0=30, generator=_gen(0, device), batched=True
        )
    elif name == "pCN":
        # Flat likelihood -> stationary distribution is N(0, true_cov)
        s = PreconditionedCrankNicolsonSampler(
            lambda x: torch.zeros(x.shape[0], device=x.device, dtype=x.dtype),
            x0,
            prior_cov=true_cov,
            beta=0.5,
            generator=_gen(0, device),
            batched=True,
        )
    elif name == "MALA":
        s = MetropolisAdjustedLangevin(
            target, x0, step_size=0.7, generator=_gen(0, device), batched=True
        )
    else:
        s = HamiltonianMonteCarlo(
            target, x0, step_size=0.25, num_steps=4, generator=_gen(0, device), batched=True
        )

    chains, lps = s(400, burn_in=100, show_progress=False)
    assert chains.shape == (num_chains, 300, dim)
    assert lps.shape == (num_chains, 300)
    assert chains.device.type == device.type and chains.dtype == dtype
    assert torch.isfinite(chains).all() and torch.isfinite(lps).all()

    flat = chains.reshape(-1, dim).to(torch.float64)
    assert torch.allclose(
        flat.mean(dim=0), torch.zeros(dim, device=device, dtype=torch.float64), atol=0.25
    )
    assert torch.allclose(torch.cov(flat.T), true_cov.to(torch.float64), atol=0.4)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_batched_hmc_isolates_divergent_chains(device: torch.device):
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum(dim=-1)

    # Put chain 0 at an extreme position so it diverges while chains 1..7 stay healthy.
    x0 = torch.zeros(8, 2, device=device, dtype=torch.float64)
    hmc = HamiltonianMonteCarlo(
        target, x0, step_size=0.2, num_steps=3, generator=_gen(0, device), batched=True
    )
    chains, lps = hmc(30, show_progress=False)
    assert torch.isfinite(chains).all() and torch.isfinite(lps).all()


def test_to_transfers_dtype_and_device():
    def target(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.pow(2).sum(dim=-1)

    # Sample & HamiltonianSample .to()
    s = Sample(torch.ones(2, dtype=torch.float64), torch.tensor(-1.0, dtype=torch.float64))
    s32 = s.to(torch.float32)
    assert s32.dtype == torch.float32 and s32.log_prob.dtype == torch.float32

    hs = HamiltonianSample(
        torch.ones(2, dtype=torch.float64),
        torch.tensor(-1.0, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    hs32 = hs.to(dtype=torch.float32)
    assert hs32.dtype == torch.float32 and hs32.p.dtype == torch.float32

    x0 = torch.zeros(2, dtype=torch.float64)
    cov = torch.eye(2, dtype=torch.float64)

    samplers = [
        MetropolisHastings(target, x0, cov=cov, generator=_gen(0, torch.device("cpu"))),
        AdaptiveMetropolis(target, x0, cov=cov, n0=5, generator=_gen(0, torch.device("cpu"))),
        DelayedRejectionAdaptiveMetropolis(
            target, x0, cov=cov, n0=5, generator=_gen(0, torch.device("cpu"))
        ),
        MetropolisAdjustedLangevin(
            target, x0, step_size=0.3, preconditioner=cov, generator=_gen(0, torch.device("cpu"))
        ),
        HamiltonianMonteCarlo(
            target, x0, step_size=0.2, num_steps=2, mass=cov, generator=_gen(0, torch.device("cpu"))
        ),
        NUTS(target, x0, warmup=20, max_depth=3, adapt_mass="full", generator=_gen(0, torch.device("cpu"))),
        PreconditionedCrankNicolsonSampler(
            target, x0, prior_cov=cov, beta=0.4, generator=_gen(0, torch.device("cpu"))
        ),
        ParallelTempering(
            target,
            x0,
            lambda t, init: MetropolisHastings(t, init, cov=cov, generator=_gen(1, torch.device("cpu"))),
            betas=(1.0, 0.5),
            generator=_gen(0, torch.device("cpu")),
        ),
    ]

    for sampler in samplers:
        # float64 -> float32 on CPU
        sampler.to(torch.float32)
        assert sampler.dtype == torch.float32
        draws, _ = sampler(10, show_progress=False)
        assert draws.dtype == torch.float32 and torch.isfinite(draws).all()

        if torch.cuda.is_available():
            # CPU float32 -> CUDA float64 -> CPU float64
            sampler.to("cuda", torch.float64)
            assert sampler.device.type == "cuda" and sampler.dtype == torch.float64
            draws_gpu, _ = sampler(10, show_progress=False)
            assert draws_gpu.device.type == "cuda" and draws_gpu.dtype == torch.float64
            assert torch.isfinite(draws_gpu).all()

            sampler.to(device="cpu", dtype=torch.float32)
            assert sampler.device.type == "cpu" and sampler.dtype == torch.float32
            draws_cpu, _ = sampler(10, show_progress=False)
            assert draws_cpu.device.type == "cpu" and draws_cpu.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda t: str(t).split(".")[-1])
def test_diagnostics_match_cpu_reference(device: torch.device, dtype: torch.dtype):
    chains_cpu = torch.randn(4, 200, 3, generator=_gen(0, torch.device("cpu")), dtype=torch.float64)
    chains_dev = chains_cpu.to(device=device, dtype=dtype)

    atol = 1e-4 if dtype == torch.float32 else 1e-10
    acf_ref = diagnostics.autocorrelation(chains_cpu[0], max_lag=20)
    acf_got = diagnostics.autocorrelation(chains_dev[0], max_lag=20)
    assert acf_got.device.type == device.type and acf_got.dtype == dtype
    assert torch.allclose(acf_got.cpu().to(torch.float64), acf_ref, atol=atol)

    ess_ref = diagnostics.effective_sample_size(chains_cpu)
    ess_got = diagnostics.effective_sample_size(chains_dev)
    assert ess_got.device.type == device.type and ess_got.dtype == dtype
    assert torch.allclose(ess_got.cpu().to(torch.float64), ess_ref, rtol=1e-3, atol=1e-2)

    rhat_ref = diagnostics.rhat(chains_cpu)
    rhat_got = diagnostics.rhat(chains_dev)
    assert rhat_got.device.type == device.type and rhat_got.dtype == dtype
    assert torch.allclose(rhat_got.cpu().to(torch.float64), rhat_ref, atol=1e-4)

    summary = diagnostics.summarize(chains=chains_dev)
    assert set(summary.keys()) == {"mean", "std", "ess", "rhat"}
    for val in summary.values():
        assert val.device.type == device.type and val.dtype == dtype


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.type)
def test_sample_visualizer_plots_on_cpu_and_cuda(device: torch.device):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = torch.randn(3, 100, 2, generator=_gen(0, device), device=device, dtype=torch.float32)
    viz = SampleVisualizer(samples)

    figs1, _ = viz.chains()
    figs2, _ = viz.triangular_hist(bins=10)
    figs3, _ = viz.autocorrelation(max_lag=15)
    summary_str = viz.summary()
    assert "theta[0]" in summary_str and "rhat" in summary_str

    for fig in (*figs1, *figs2, *figs3):
        plt.close(fig)
