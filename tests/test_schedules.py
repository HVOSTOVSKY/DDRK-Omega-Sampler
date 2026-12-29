"""Sigma schedules: shape, monotonicity, endpoints, and the ddrk_model path."""

import pytest
import torch

from analytic import make_model_sampling

CPU = torch.device("cpu")
EDM_MIN, EDM_MAX = 0.0292, 14.6146
FM_NAMES = ["ddrk_auto", "ddrk_cosine", "ddrk_beta", "ddrk_flow_linear",
            "ddrk_flow_cosmos", "ddrk_fewstep", "ddrk_anima"]
EDM_NAMES = ["ddrk_auto", "ddrk_edm_karras", "ddrk_edm_poly", "ddrk_edm_simple"]


def _check(sig, steps):
    assert sig.dim() == 1 and len(sig) == steps + 1
    assert float(sig[-1]) == 0.0
    assert bool(((sig[:-1] - sig[1:]) > 0).all()), sig.tolist()
    assert bool(torch.isfinite(sig).all())


@pytest.mark.parametrize("name", FM_NAMES)
@pytest.mark.parametrize("steps", [1, 2, 5, 8, 20, 50])
def test_fm_schedules(S, name, steps):
    ms = make_model_sampling(True, 3.0)
    sig = S.get_ddrk_sigmas(name, steps, float(ms.sigma_min), 1.0, CPU,
                            flow_shift=3.0, model_sampling=ms)
    _check(sig, steps)
    assert abs(float(sig[0]) - 1.0) < 1e-3


@pytest.mark.parametrize("name", EDM_NAMES)
@pytest.mark.parametrize("steps", [1, 2, 5, 8, 20, 50])
def test_edm_schedules(S, name, steps):
    sig = S.get_ddrk_sigmas(name, steps, EDM_MIN, EDM_MAX, CPU)
    _check(sig, steps)
    assert abs(float(sig[0]) - EDM_MAX) < 1e-3
    assert float(sig[-2]) >= EDM_MIN - 1e-6


def test_fm_auto_is_the_models_own_schedule(S):
    import comfy.samplers
    ms = make_model_sampling(True, 3.0)
    for steps in (4, 10, 25):
        ours = S.get_ddrk_sigmas("ddrk_auto", steps, float(ms.sigma_min), 1.0, CPU,
                                 flow_shift=1.0, model_sampling=ms)
        ref = comfy.samplers.calculate_sigmas(ms, "simple", steps)
        assert torch.allclose(ours, ref.float())


def test_ddrk_model_falls_back_loudly(S, capsys):
    sig = S.get_ddrk_sigmas("ddrk_model", 8, 0.001, 1.0, CPU, flow_shift=3.0,
                            model_sampling=None)
    lin = S.get_ddrk_sigmas("ddrk_flow_linear", 8, 0.001, 1.0, CPU, flow_shift=3.0)
    assert torch.equal(sig, lin)
    assert "unavailable" in capsys.readouterr().out


def test_unknown_scheduler_raises(S):
    with pytest.raises(ValueError):
        S.get_ddrk_sigmas("ddrk_cosin", 8, 0.001, 1.0, CPU)


def test_restart_insertion(S):
    sig = S.get_ddrk_sigmas("ddrk_edm_karras", 20, EDM_MIN, EDM_MAX, CPU)
    out, jumps = S._insert_restarts(sig, repeats=2, k_steps=3, t_min_frac=0.10,
                                    t_max_frac=0.35)
    assert jumps is not None and sum(jumps) == 2
    assert len(out) == len(sig) + 2 * (1 + 3)
    assert float(out[-1]) == 0.0
    # Restart window that no schedule point reaches: disabled, not silent.
    fm = S.get_ddrk_sigmas("ddrk_flow_linear", 8, 0.001, 1.0, CPU, flow_shift=3.0)
    out2, jumps2 = S._insert_restarts(fm, 1, 3, 0.01, 0.35)
    assert jumps2 is None and torch.equal(out2, fm)


def test_sigma_adapt_keeps_its_guarantees(S):
    ref = S.get_ddrk_sigmas("ddrk_flow_linear", 12, 0.001, 1.0, CPU, flow_shift=3.0)
    for activity in (0.01, 0.2, 5.0):
        work = ref.clone()
        S._adapt_remaining_sigmas(work, ref, 2, 1.0, activity, 0.1, 0.3)
        assert float(work[-1]) == 0.0 and torch.equal(work[:4], ref[:4])
        assert float(work[-2]) <= float(ref[-2]) + 1e-7          # last sigma never raised
        gaps, ref_gaps = work[:-1] - work[1:], ref[:-1] - ref[1:]
        assert bool((gaps[:-1] >= 0.5 * ref_gaps[:-1] - 1e-6).all())
        assert bool((gaps > 0).all())


@pytest.mark.parametrize("steps", [1, 2, 6, 10, 24])
def test_beta_sqrt_halves_log_shift_without_changing_model(S, steps):
    ms = make_model_sampling(True, 5.0)
    before = ms.sigmas.clone()
    args = (steps, float(ms.sigma_min), 1.0, CPU)
    beta = S.get_ddrk_sigmas("ddrk_model_beta", *args, model_sampling=ms)
    result = S.get_ddrk_sigmas("ddrk_beta_sqrt", *args, model_sampling=ms)
    _check(result, steps)
    assert torch.equal(before, ms.sigmas)
    assert torch.equal(result[[0, -1]], beta[[0, -1]])
    if steps > 1:
        assert (result[1:-1] < beta[1:-1]).all()
    # Compare to a separate model table shifted by sqrt(5).
    ref = make_model_sampling(True, 5 ** 0.5)
    expected = S.get_ddrk_sigmas("ddrk_model_beta", *args, model_sampling=ref)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("flow,shift", [(False, 5.0), (True, 1.0), (True, 0.5)])
def test_beta_sqrt_preserves_other_schedules(S, flow, shift):
    ms = make_model_sampling(flow, shift)
    args = (10, float(ms.sigma_min), float(ms.sigma_max), CPU)
    beta = S.get_ddrk_sigmas("ddrk_model_beta", *args, model_sampling=ms)
    assert torch.equal(S.get_ddrk_sigmas("ddrk_beta_sqrt", *args, model_sampling=ms), beta)


def test_beta_sqrt_does_not_guess_shift_conventions(S):
    from types import SimpleNamespace
    sigma = torch.tensor([1., 0.7, 0.4, 0.])
    assert S._soften_flow_shift(sigma, SimpleNamespace(shift=5.)) is sigma
    ms = make_model_sampling(True, 5.)
    for invalid in (None, float("nan"), float("inf"), "5"):
        ms.shift = invalid
        assert S._soften_flow_shift(sigma, ms) is sigma


def test_beta_sqrt_missing_table_uses_same_fallback_as_beta(S, capsys):
    args = (10, 0.001, 1.0, CPU)
    result = S.get_ddrk_sigmas("ddrk_beta_sqrt", *args)
    assert "ddrk_beta_sqrt unavailable" in capsys.readouterr().out
    assert torch.equal(result, S.get_ddrk_sigmas("ddrk_model_beta", *args))


@pytest.mark.parametrize("steps", [1, 2, 5, 15, 39, 1000])
def test_edm_angle_monotone_and_bounded(S, steps):
    grid = S.get_ddrk_sigmas("ddrk_edm_angle", steps, EDM_MIN, EDM_MAX, CPU)
    _check(grid, steps)
    assert float(grid[0]) == pytest.approx(EDM_MAX)
    if steps > 1:
        assert float(grid[-2]) == pytest.approx(EDM_MIN)
    if steps > 2:
        plain = S.get_ddrk_sigmas("ddrk_edm_karras", steps, EDM_MIN, EDM_MAX, CPU)
        assert not torch.allclose(grid, plain)


def test_fixed_turbo_schedule_and_invalid_choices(S):
    sig = S.get_ddrk_sigmas("ddrk_qwen21_turbo", 8, 0.001, 1., CPU)
    _check(sig, 8)
    assert sig.tolist() == pytest.approx(
        [1., .978453, .95418, .926626, .89508, .845148, .704534, .414568, 0.])
    with pytest.raises(ValueError, match="8 Flow Matching"):
        S.get_ddrk_sigmas("ddrk_qwen21_turbo", 7, 0.001, 1., CPU)
    with pytest.raises(ValueError, match="8 Flow Matching"):
        S.get_ddrk_sigmas("ddrk_qwen21_turbo", 8, EDM_MIN, EDM_MAX, CPU)
    with pytest.raises(ValueError, match="EDM model"):
        S.get_ddrk_sigmas("ddrk_edm_angle", 8, .001, 1., CPU)


@pytest.mark.parametrize("steps", [1, 2, 4, 8, 10, 24])
def test_beta_tail_preserves_initial_steps(S, steps):
    ms = make_model_sampling(True, 5.0)
    args = (steps, float(ms.sigma_min), 1.0, CPU)
    beta = S.get_ddrk_sigmas("ddrk_model_beta", *args, model_sampling=ms)
    tail = S.get_ddrk_sigmas("ddrk_beta_tail", *args, model_sampling=ms)
    _check(tail, steps)
    prefix = (3 * steps + 4) // 5 + 1
    assert torch.equal(tail[:prefix], beta[:prefix])
    if prefix < steps:
        assert (tail[prefix:-1] < beta[prefix:-1]).all()
        assert tail[-2] > 0
    else:
        assert torch.equal(tail, beta)
