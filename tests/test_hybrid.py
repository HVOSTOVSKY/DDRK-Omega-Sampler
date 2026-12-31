"""Hybrid FM schedules and checkpoint-aware Auto, exercised through real Comfy samplers."""

import pytest
import torch
from analytic import FakePatcher, fake_sample_custom, make_model_sampling

MOSS = "CottonMoss_test_turbo.safetensors"
KREA = "krea2AnimeUWUTurbo_turbo10Int8.safetensors"
CHECKPOINT = "auto / checkpoint"
HYBRID = "auto / checkpoint + Arc"
PAIRS = [("ddrk_model_arc", "ddrk_model"), ("ddrk_beta_arc", "ddrk_model_beta")]


def _sig(S, ms, grid, n):
    return S.get_ddrk_sigmas(
        grid, n, float(ms.sigma_min), float(ms.sigma_max), "cpu", model_sampling=ms
    )


@pytest.mark.parametrize("hybrid,base", PAIRS)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 12, 25, 40])
def test_hybrid_prefix_and_tail(S, hybrid, base, n):
    ms = make_model_sampling(True, shift=5.0)
    saved = ms.sigmas.clone()
    reference = _sig(S, ms, base, n)
    out = _sig(S, ms, hybrid, n)
    assert torch.equal(saved, ms.sigmas)
    assert out.shape == (n + 1,) and out.dtype == torch.float32
    assert out[-1] == 0 and (out[:-1] > out[1:]).all()
    if n < 4:
        assert torch.equal(out, reference)
        return
    anchor = n // 2
    assert torch.equal(out[: anchor + 1], reference[: anchor + 1])
    arc = S.arc_sigmas(n - anchor, 0.0, float(reference[anchor]), "cpu", True)
    assert out[-2] == arc[-2] and out[-2] != reference[-2]
    for i in range(1, n - anchor):
        t = i / (n - anchor - 1)
        weight = 3 * t * t - 2 * t**3
        assert float(out[anchor + i]) == pytest.approx(
            float(reference[anchor + i]) * (1 - weight) + float(arc[i]) * weight,
            abs=1e-7,
        )


@pytest.mark.parametrize("hybrid,base", PAIRS)
def test_hybrid_requires_native_fm_grid(S, hybrid, base):
    with pytest.raises(ValueError, match="Flow Matching"):
        _sig(S, make_model_sampling(False), hybrid, 8)
    with pytest.raises(ValueError, match="Flow Matching"):
        S.get_ddrk_sigmas(hybrid, 8, 0.0, 1.0, "cpu")
    ms = make_model_sampling(True)
    ms.sigmas = torch.ones_like(ms.sigmas)
    with pytest.raises(ValueError, match="table"):
        _sig(S, ms, hybrid, 8)
    for node in (S.DDRKOmegaUnifiedKSamplerNode, S.DDRKOmegaSchedulerNode):
        assert hybrid in node.INPUT_TYPES()["required"]["scheduler_type"][0]


def _model(cls, file, shape):
    m = FakePatcher(True, shape, model_class=cls, shift=5.0)
    m.cached_patcher_init = (None, (file, {}))
    m.patches = {}
    return m


@pytest.mark.parametrize(
    "cls,file,shape,n,cfg,grid,hybrid",
    [
        ("MOSSImage", MOSS, (1, 4, 12, 8), 12, 3.0, "ddrk_model_beta", "ddrk_beta_arc"),
        ("Krea2", KREA, (1, 4, 1, 12, 8), 8, 1.0, "ddrk_model", "ddrk_model_arc"),
    ],
)
@pytest.mark.parametrize("mode", [CHECKPOINT, HYBRID])
def test_checkpoint_matches_unified(
    S, monkeypatch, cls, file, shape, n, cfg, grid, hybrid, mode
):
    import comfy.sample

    monkeypatch.setattr(comfy.sample, "sample_custom", fake_sample_custom)
    model = _model(cls, "C:\\models\\" + file, shape)
    latent = {"samples": torch.zeros(shape)}
    grid = hybrid if mode == HYBRID else grid
    out, info = S.DDRKOmegaAutoNode().sample_auto(
        model, [], [], latent, 815, "balanced", mode, 0, 0.0
    )
    assert model.calls == n and grid in info and f"~{n} model calls" in info
    assert "C:" not in info
    (manual,) = S.DDRKOmegaUnifiedKSamplerNode().sample(
        model,
        [],
        [],
        latent,
        815,
        n,
        cfg,
        1.0,
        grid,
        3.0,
        False,
        "hc3",
        0.0,
        0.0,
        0,
        False,
        False,
    )
    assert torch.equal(out["samples"], manual["samples"])
    for quality in ("fast", "balanced", "best"):
        st = S._auto_settings(model, latent["samples"], quality, mode, 14, 2.0)
        assert (st["steps"], st["cfg"], st["scheduler"]) == (14, 2.0, grid)
        assert "refine_scale" not in st
    old = S._auto_settings(model, latent["samples"], "balanced", "auto", 0, 0.0)
    assert old["steps"] == 24 and old["cfg"] == 3.5


@pytest.mark.parametrize(
    "cls,file,patches",
    [
        ("Krea2", MOSS, {}),
        ("MOSSImage", "other_" + MOSS, {}),
        ("MOSSImage", MOSS, {"layer": [1]}),
        ("Krea2", None, {}),
        ("Krea2", "", {}),
    ],
)
def test_no_guessing_unknown_checkpoints(S, cls, file, patches):
    model = _model(cls, file, (1, 4, 8, 8))
    model.patches = patches
    default = S._auto_settings(model, None, "balanced", "auto", 0, 0.0)
    st = S._auto_settings(model, None, "balanced", CHECKPOINT, 0, 0.0)
    assert all(st[k] == default[k] for k in ("cfg", "steps", "scheduler", "integrator"))
    assert "unmatched" in S._auto_summary(st, 1.0)
    with pytest.raises(ValueError, match="checkpoint"):
        S._auto_settings(model, None, "balanced", HYBRID, 0, 0.0)


def test_auto_respects_generic_empty_canvas(S, monkeypatch):
    import comfy.sample

    monkeypatch.setattr(comfy.sample, "sample_custom", fake_sample_custom)
    shape = (1, 128, 8, 6)
    model = _model("MOSSImage", MOSS, shape)
    model.model.latent_format.spacial_downscale_ratio = 16
    latent = {
        "samples": torch.zeros(1, 4, 16, 12),
        "downscale_ratio_spacial": 8,
        "batch_index": [2],
    }
    result, _ = S.DDRKOmegaAutoNode().sample_auto(
        model, [], [], latent, 815, "balanced", HYBRID, 0, 0.0
    )
    assert result["samples"].shape == shape
    assert model.seen_shapes == [shape] * 12
    assert result["batch_index"] == [2] and "downscale_ratio_spacial" not in result
    assert latent["downscale_ratio_spacial"] == 8 and latent["samples"].shape[1] == 4


@pytest.mark.parametrize(
    "cls,file,budgets", [("MOSSImage", MOSS, (10, 12, 16)), ("Krea2", KREA, (6, 8, 10))]
)
def test_checkpoint_budgets_and_active_prefix(S, cls, file, budgets):
    model = _model(cls, file, (1, 4, 8, 8))
    for mode in (CHECKPOINT, HYBRID):
        for q, n in zip(("fast", "balanced", "best"), budgets):
            st = S._auto_settings(model, None, q, mode, 0, 0.0)
            assert st["steps"] == n and "refine_scale" not in st
            if mode == HYBRID:
                base = "Beta" if cls == "MOSSImage" else "Model"
                assert f"{n // 2} {base} steps" in S._auto_summary(st, 1.0)
                assert f"0 {base} steps" in S._auto_summary(st, 0.5)


@pytest.mark.parametrize(
    "cls,file,n",
    [("MOSSImage", MOSS, 12), ("Krea2", KREA, 8)],
)
def test_hc3_replays_the_same_trajectory_until_the_join(S, monkeypatch, cls, file, n):
    import comfy.sample

    monkeypatch.setattr(comfy.sample, "sample_custom", fake_sample_custom)
    model = _model(cls, file, (1, 4, 16, 16))
    original = model.denoise
    inputs = []

    def record(x, sigma):
        inputs.append(x.clone())
        return original(x, sigma)

    monkeypatch.setattr(model, "denoise", record)
    latent = {"samples": torch.zeros(1, 4, 16, 16)}
    for mode in [CHECKPOINT, HYBRID]:
        S.DDRKOmegaAutoNode().sample_auto(
            model, [], [], latent, 52193, "balanced", mode, 0, 0.0
        )
    assert len(inputs) == 2 * n
    k = n // 2 + 1
    assert torch.equal(torch.stack(inputs[:k]), torch.stack(inputs[n : n + k]))
    assert not torch.equal(inputs[k], inputs[n + k])


@pytest.mark.parametrize("cls,file", [("Krea2", KREA), ("MOSSImage", MOSS)])
def test_auto_profile_does_not_trust_the_filename_alone(S, cls, file):
    model = FakePatcher(False, (1, 4, 8, 8), model_class=cls)
    model.cached_patcher_init = (None, (file,))
    st = S._auto_settings(model, None, "balanced", CHECKPOINT, 0, 0.0)
    assert st["is_edm"] and "unmatched" in st["note"]
    with pytest.raises(ValueError, match="checkpoint"):
        S._auto_settings(model, None, "balanced", HYBRID, 0, 0.0)
