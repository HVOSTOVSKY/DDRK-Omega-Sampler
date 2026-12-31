"""Arc contracts independent of any preference for generated images."""

import json
import math

import pytest
import torch
from analytic import (
    ChainModel,
    DirectModel,
    GuidedDenoiser,
    make_model_sampling,
    reference_solution,
    rmse,
)
from test_real_models import (
    _build,
    _Counter,
    _flux_conds,
    _sd_conds,
    tiny_flux,
    tiny_sd15,
)


def _run(S, model, x, grid, **kwargs):
    return S.sample_ddrk_omega(
        model,
        x,
        grid,
        integrator="arc",
        disable=True,
        sharpness=0.0,
        sde_strength=0.0,
        saber_fusion=0.0,
        auto_optimize=False,
        **kwargs,
    )


def test_manual_nodes_offer_arc_without_changing_defaults(S):
    for cls in (S.DDRKOmegaSchedulerNode, S.DDRKOmegaUnifiedKSamplerNode):
        choices, options = cls.INPUT_TYPES()["required"]["scheduler_type"]
        assert "ddrk_arc" in choices and options["default"] == "ddrk_auto"
    for cls in (S.DDRKOmegaSamplerNode, S.DDRKOmegaUnifiedKSamplerNode):
        choices, options = cls.INPUT_TYPES()["required"]["integrator"]
        assert "arc" in choices and options["default"] == "hc3"


@pytest.mark.parametrize("flow", [True, False])
@pytest.mark.parametrize("n", [1, 2, 6, 12, 1000])
def test_arc_grid(S, flow, n):
    ms = make_model_sampling(flow)
    lo, hi = float(ms.sigma_min), float(ms.sigma_max)
    saved = ms.sigmas.clone()
    sig = S.get_ddrk_sigmas("ddrk_arc", n, lo, hi, "cpu", model_sampling=ms)
    assert sig.shape == (n + 1,) and sig.dtype == torch.float32
    assert sig[0] == hi and sig[-1] == 0 and (sig[:-1] > sig[1:]).all()
    if not flow and n > 1:
        assert sig[-2] == lo
    assert torch.equal(ms.sigmas, saved)
    if n == 12:
        # Independent integration of the RMS angular speed over log scales.
        s = sig.double() if flow else sig[:-1].double()
        q = torch.linspace(0, 1, 128, dtype=torch.double)
        z = torch.exp(
            torch.linspace(math.log(0.125), math.log(2), 257, dtype=torch.double)
        )
        x = s[1:, None] + (s[:-1] - s[1:])[:, None] * q
        a = 1 - x if flow else torch.ones_like(x)
        speed = z / ((a[..., None] * z).square() + x[..., None].square())
        density = torch.trapezoid(speed.square(), dim=-1).sqrt()
        mass = torch.trapezoid(density, x, dim=-1)
        assert float(mass.max() / mass.min()) < 1.001


@pytest.mark.parametrize("flow", [True, False])
def test_arc_affine_signal_and_terminal_extrapolation(S, flow):
    # For D(u)=0.1+0.2u, integral over z of u=z/hypot(1,z) is hypot(1,z).
    # Check an intermediate state after the initial predictor has been corrected,
    # then the exact zero-noise limit. The denoiser must never be called at 0.
    def value(x, s):
        assert (s > 0).all()
        a = (1 - s) * 0.5 if flow else torch.full_like(s, 0.5)
        return torch.full_like(x, 0.1) + 0.2 * (a / torch.hypot(a, s)).view(-1, 1, 1, 1)

    m = ChainModel(value, make_model_sampling(flow))
    x = torch.full((1, 1, 2, 2), 0.6, dtype=torch.float64)
    sig = torch.tensor([1.0, 0.6, 0.45, 0.3, 0.18, 0.1, 0.0])
    trace = []
    y = _run(S, m, x, sig, callback=lambda row: trace.append(row["x"]))
    assert m.calls == len(trace) == 6
    t = float(sig[2])
    r = lambda s: math.hypot(0.5 * (1 - s if flow else 1), s)
    expected = 0.6 * t + 0.1 * (1 - t) + 0.4 * (r(t) - t * r(1))
    torch.testing.assert_close(
        trace[1], torch.full_like(x, expected), rtol=0, atol=2e-7
    )
    torch.testing.assert_close(y, torch.full_like(x, 0.3), rtol=0, atol=2e-7)


@pytest.mark.parametrize("flow", [True, False])
def test_arc_one_call_and_guided_accuracy(S, flow):
    ms = make_model_sampling(flow)
    hi, lo = float(ms.sigma_max), float(ms.sigma_min)
    sig = S.get_ddrk_sigmas("ddrk_arc", 12, lo, hi, "cpu", model_sampling=ms)
    shape = (2, 4, 8, 8)
    den = GuidedDenoiser(shape, flow, 3.0)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(99)) * hi
    ref = reference_solution(den, x, hi, n=384)
    m = DirectModel(den)
    y = _run(S, m, x, sig)
    assert m.calls == 12 and rmse(y, ref) < 0.009
    assert torch.equal(y, _run(S, m, x, sig))
    assert torch.equal(y[:1], _run(S, m, x[:1], sig))


@pytest.mark.parametrize("flow", [True, False])
def test_arc_unified_short_masked(S, flow, tmp_path, monkeypatch):
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    model = _build(tiny_flux if flow else tiny_sd15)
    calls = _Counter(model)
    pos, neg = _flux_conds() if flow else _sd_conds()
    x = torch.randn(
        1, 16 if flow else 4, 16, 16, generator=torch.Generator().manual_seed(42)
    )
    mask = torch.zeros(1, 16, 16)
    mask[:, 2:9, 2:9] = 1
    (out,) = S.DDRKOmegaUnifiedKSamplerNode().sample(
        model,
        pos,
        neg,
        {"samples": x.clone(), "noise_mask": mask},
        4,
        6,
        2.0,
        0.6,
        "ddrk_arc",
        3.0,
        False,
        "arc",
        0.0,
        0.0,
        0,
        False,
        False,
        debug_mode=True,
    )
    y = out["samples"]
    assert torch.isfinite(y).all() and calls.calls == 6
    torch.testing.assert_close(y[..., 10:], x[..., 10:], rtol=0, atol=1.0e-5)
    assert not torch.equal(y[..., 3:7, 3:7], x[..., 3:7, 3:7])
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert record["meta"]["scheduler_type"] == "ddrk_arc"
    assert all(
        row["chosen_integrator"] == "arc" and row["model_calls"] == 1
        for row in record["steps"]
    )


def test_imagine_standalone_loader(S):
    """Imagine loads just sampler.py by path, outside the ComfyUI package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_ely_ddrk_sampler", S.__file__)
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)
    assert "ddrk_arc" in node._KNOWN_SCHEDULERS
    assert (
        "arc"
        in node.DDRKOmegaUnifiedKSamplerNode.INPUT_TYPES()["required"]["integrator"][0]
    )


@pytest.mark.parametrize("flow", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_arc_video_dtype_and_irregular_grid(S, flow, dtype):
    ms = make_model_sampling(flow)
    grid = torch.tensor([1.0, 0.98, 0.98, 0.4, 0.3999999, 0.1, 0.00001, 0.0])
    x = torch.randn(2, 3, 2, 4, 4, dtype=dtype)
    model = ChainModel(lambda y, s: y * 0.5, ms)
    out = _run(S, model, x, grid)
    assert model.calls == len(grid) - 1
    assert out.dtype == dtype and out.shape == x.shape and torch.isfinite(out).all()


@pytest.mark.parametrize("flow", [False, True])
def test_arc_stochastic_history(S, flow, monkeypatch):
    ms = make_model_sampling(flow)
    hi = float(ms.sigma_max)
    grid = S.get_ddrk_sigmas(
        "ddrk_arc", 20, float(ms.sigma_min), hi, "cpu", model_sampling=ms
    )
    shape = (1, 4, 8, 8)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(19)) * hi
    model = ChainModel(GuidedDenoiser(shape, flow, 1.0), ms)
    seen = []
    step = S.arc_step

    def capture(x, sigma, target, model_fn, state):
        seen.append((float(sigma), float(target), state.arc is None))
        return step(x, sigma, target, model_fn, state)

    monkeypatch.setattr(S, "arc_step", capture)
    opts = {
        "integrator": "arc",
        "disable": True,
        "auto_optimize": False,
        "sharpness": 0.0,
        "sde_strength": 0.1 if flow else 0.0,
        "s_churn": 0.0 if flow else 0.3,
        "sde_seed": 181,
        "saber_fusion": 0.0,
    }
    y = S.sample_ddrk_omega(model, x, grid, **opts)
    assert seen[0][2] and seen[1][2] and torch.isfinite(y).all()
    assert torch.equal(y, S.sample_ddrk_omega(model, x, grid, **opts))
    seen.clear()
    _run(S, model, x, grid, restart_repeats=1, restart_steps=3, sde_seed=42)
    gaps = [i for i in range(1, len(seen)) if seen[i][0] != seen[i - 1][1]]
    assert len(gaps) == 1 and seen[gaps[0]][2]
    assert not seen[gaps[0] + 1][2]


def test_bad_short_integrator_fails_before_sampling(S):
    m = DirectModel(lambda x, sigma: x)
    with pytest.raises(ValueError, match="Unknown integrator"):
        S.sample_ddrk_omega(
            m,
            torch.zeros(1, 4, 8, 8),
            torch.linspace(1, 0, 6),
            disable=True,
            integrator="acr",
        )
    assert m.calls == 0


@pytest.mark.parametrize("solver", ["hc2", "hc3", "arc"])
def test_fixed_grid_avoids_per_step_tensor_scalar_reads(S, solver, monkeypatch):
    # Count tensor-to-float conversions in a deterministic run. A CUDA scalar
    # read waits for queued model kernels, even when it only reads a sigma.
    values, trace = [], []
    original = torch.Tensor.__float__

    def count(value):
        values.append(value.shape)
        return original(value)

    monkeypatch.setattr(torch.Tensor, "__float__", count)
    grid = torch.linspace(1.0, 0.0, 26)
    m = DirectModel(lambda x, s: x * 0.5)
    S.sample_ddrk_omega(
        m,
        torch.ones(1, 4, 4, 4),
        grid,
        integrator=solver,
        callback=lambda r: trace.append(r["sigma"]),
        disable=True,
        sde_strength=0.0,
        sharpness=0.0,
        saber_fusion=0.0,
        auto_optimize=False,
    )
    assert m.calls == 25 and torch.equal(torch.stack(trace), grid[:-1])
    assert len(values) <= 3


def test_arc_tiny_gap_does_not_amplify_model_jitter(S):
    # A split/concatenated grid can leave a one-ulp interval. Its slope
    # must not feed an unbounded quadratic correction on the next interval.
    values = iter([0.3, 0.301, 0.302, 0.303])
    model = DirectModel(lambda x, s: torch.full_like(x, next(values)))
    grid = torch.tensor([1.0, 0.99999994, 0.5, 0.3, 0.2])
    trace = []
    _run(
        S,
        model,
        torch.zeros(1, 1, 1, 1),
        grid,
        callback=lambda row: trace.append(float(row["x"])),
    )
    assert max(map(abs, trace)) < 0.31, trace


def test_arc_workflow_and_benchmark_matrix():
    import csv
    import itertools
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    path = root / "example_workflows" / "DDRK Omega - Arc study (SDXL).json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {i: (a, port) for i, a, port, *_ in graph["links"]}

    def source(node, port):
        return links[next(i["link"] for i in node["inputs"] if i["name"] == port)]

    pairs, common = [], set()
    for save in nodes.values():
        if save["type"] == "SaveImage":
            decode = nodes[source(save, "images")[0]]
            sample = nodes[source(decode, "samples")[0]]
            assert sample["widgets_values"] == [True, 5050, "fixed", 6.0]
            common.add(
                tuple(
                    source(sample, p)
                    for p in ("model", "positive", "negative", "latent_image")
                )
                + (source(decode, "vae"),)
            )
            solver = nodes[source(sample, "sampler")[0]]
            schedule = nodes[source(sample, "sigmas")[0]]
            assert source(schedule, "model") == source(sample, "model")
            assert schedule["widgets_values"][0] == 25
            pairs.append((solver["widgets_values"][0], schedule["widgets_values"][1]))
    assert len(common) == 1
    assert sorted(pairs) == sorted(
        itertools.product(("hc3", "arc"), ("ddrk_edm_karras", "ddrk_arc"))
    )
    expected = set()
    for family, other in (
        ("FM", ("ddrk_model_beta", "ddrk_beta_sqrt")),
        ("EDM", ("ddrk_edm_karras", "ddrk_edm_angle")),
    ):
        for calls in (7, 8, 12, 15, 25):
            solvers = ("hc3", "arc", "euler", "dpmpp_2m") + (
                ("heun",) if calls % 2 else ()
            )
            expected.update(
                itertools.product(
                    (family,),
                    (211, 607, 991, 1607),
                    (1.0, 3.0, 6.0, 8.0),
                    (calls,),
                    (*other, "ddrk_arc"),
                    solvers,
                )
            )
    with (root / "docs" / "benchmarks" / "arc.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            n, steps = int(row["calls"]), int(row["steps"])
            assert n == (2 * steps - 1 if row["solver"] == "heun" else steps)
            assert 0 <= float(row["reference_delta"]) < 1e-5
            assert 0 <= float(row["rmse"]) < math.inf
            expected.remove(
                (
                    row["family"],
                    int(row["seed"]),
                    float(row["cfg"]),
                    n,
                    row["schedule"],
                    row["solver"],
                )
            )
    assert not expected
