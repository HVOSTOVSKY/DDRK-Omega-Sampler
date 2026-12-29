"""Node-level tests: Unified, Lite, Sampler, Scheduler and Smart Config.

comfy.sample.sample_custom is replaced by analytic.fake_sample_custom, which
skips conditioning and model loading but runs ComfyUI's real KSAMPLER, so
noise scaling, the inpaint wrapper and inverse noise scaling are the
production code paths.
"""

import io
import contextlib
import itertools

import pytest
import torch

import analytic
from analytic import FakePatcher

SHAPE = (1, 4, 16, 16)


@pytest.fixture(autouse=True)
def fake_sampling(monkeypatch):
    import comfy.sample
    monkeypatch.setattr(comfy.sample, "sample_custom", analytic.fake_sample_custom)


def _latent(shape=SHAPE, fill=0.0):
    return {"samples": torch.full(shape, fill)}


def _unified(S, model, latent, **kw):
    args = dict(seed=11, steps=10, cfg=1.0, denoise=1.0, scheduler_type="ddrk_auto",
                flow_shift=3.0, auto_flow_shift=False, integrator="hc2",
                sde_strength=0.0, sharpness=0.0, warmup_steps=0, auto_optimize=False,
                smart_defaults=False, saber_fusion=0.0, momentum_beta=0.0)
    args.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        return S.DDRKOmegaUnifiedKSamplerNode().sample(model, [], [], latent, **args)[0]


@pytest.mark.parametrize("flow", [False, True], ids=["EDM", "FM"])
def test_unified_end_to_end(S, flow):
    model = FakePatcher(flow, SHAPE)
    out = _unified(S, model, _latent())
    assert out["samples"].shape == SHAPE
    assert bool(torch.isfinite(out["samples"]).all())
    assert model.calls == 10


def test_unified_is_reproducible_from_the_seed(S):
    a = _unified(S, FakePatcher(True, SHAPE), _latent(), sde_strength=0.2)["samples"]
    b = _unified(S, FakePatcher(True, SHAPE), _latent(), sde_strength=0.2)["samples"]
    c = _unified(S, FakePatcher(True, SHAPE), _latent(), sde_strength=0.2, seed=12)["samples"]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_unified_low_denoise_on_edm(S):
    """EDM img2img at denoise 0.4: FM-only features must stay off."""
    init = torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))
    a = _unified(S, FakePatcher(False, SHAPE), {"samples": init.clone()},
                 denoise=0.4, integrator="heun")["samples"]
    b = _unified(S, FakePatcher(False, SHAPE), {"samples": init.clone()},
                 denoise=0.4, integrator="heun", sde_strength=0.3,
                 sharpness=0.5)["samples"]
    assert torch.equal(a, b)
    assert bool(torch.isfinite(a).all())


def test_unified_passes_batch_index_to_the_noise(S, monkeypatch):
    import comfy.sample
    seen = {}
    real = comfy.sample.prepare_noise

    def spy(latent, seed, noise_inds=None):
        seen["inds"] = noise_inds
        return real(latent, seed, noise_inds)

    monkeypatch.setattr(comfy.sample, "prepare_noise", spy)
    shape = (2,) + SHAPE[1:]
    _unified(S, FakePatcher(True, shape), {"samples": torch.zeros(shape),
                                           "batch_index": [3, 5]})
    assert list(seen["inds"]) == [3, 5]


@pytest.mark.parametrize("scale,shape,expect", [
    (1.33, (1, 4, 16, 16), (22, 22)),
    (1.5, (1, 4, 12, 20), (18, 30)),
    (1.33, (1, 16, 3, 16, 16), (22, 22)),
])
def test_second_pass_canvas(S, scale, shape, expect):
    model = FakePatcher(True, shape)
    out = _unified(S, model, _latent(shape), refine_scale=scale, refine_steps=4)
    assert tuple(out["samples"].shape[-2:]) == expect
    assert out["samples"].shape[:-2] == torch.Size(shape[:-2])
    assert model.calls == 10 + 4
    assert all(s[-2] % 2 == 0 and s[-1] % 2 == 0 for s in model.seen_shapes)


def test_second_pass_keeps_the_inpaint_mask(S):
    """noise_mask = 0 everywhere: nothing may be redrawn, in either pass."""
    init = torch.randn(SHAPE, generator=torch.Generator().manual_seed(3))
    latent = {"samples": init.clone(), "noise_mask": torch.zeros(1, 1, 16, 16)}
    out = _unified(S, FakePatcher(True, SHAPE), latent, refine_scale=1.5,
                   refine_steps=4)["samples"]
    expected = S._upscale_latent(init, 1.5)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("cfg", [1.0, 4.0], ids=["cfg1", "cfg4"])
@pytest.mark.parametrize("flow", [False, True], ids=["EDM", "FM"])
def test_lite_is_exactly_the_unified_node(S, flow, cfg):
    for quality, character in itertools.product(("fast", "balanced", "best"),
                                                ("neutral", "sharp", "smooth")):
        with contextlib.redirect_stdout(io.StringIO()):
            lite = S.DDRKOmegaLiteKSamplerNode().sample_lite(
                FakePatcher(flow, SHAPE), [], [], _latent(), 11, 10, cfg,
                quality, character)[0]["samples"]
        p = S._lite_sampler_params(not flow, quality, character, steps=10, cfg=cfg)
        full = _unified(S, FakePatcher(flow, SHAPE), _latent(), cfg=cfg,
                        scheduler_type=p["scheduler"],
                        integrator=p["integrator"], sharpness=p["sharpness"],
                        saber_fusion=p["saber_fusion"], sigma_adapt=p["sigma_adapt"],
                        hc2_max_order=p.get("hc2_max_order", 2),
                        refine_scale=p.get("refine_scale", 1.0),
                        refine_denoise=p.get("refine_denoise", 0.35),
                        refine_steps=p.get("refine_steps", 5))["samples"]
        assert torch.equal(lite, full), (quality, character)


def test_lite_mapping_follows_the_image_ab(S):
    """1.11.1: no sigma_adapt on FM, beta schedule at CFG > 1.5, HC3 for EDM
    "fast" - each backed by the image A/B in abresult/."""
    for quality in ("fast", "balanced", "best"):
        fm = S._lite_sampler_params(False, quality, "neutral", steps=20, cfg=4.0)
        assert fm["sigma_adapt"] == 0.0 and fm["scheduler"] == "ddrk_model_beta"
        assert S._lite_sampler_params(False, quality, "neutral", cfg=1.0)[
            "scheduler"] == "ddrk_auto"
        assert S._lite_sampler_params(True, quality, "neutral", cfg=6.0)[
            "scheduler"] == "ddrk_auto"
    edm = {q: S._lite_sampler_params(True, q, "neutral")["integrator"]
           for q in ("fast", "balanced", "best")}
    assert edm == {"fast": "hc3", "balanced": "heun", "best": "rk4"}


def test_lite_rejects_unknown_dials(S):
    with pytest.raises(ValueError):
        S._lite_sampler_params(False, "ultra", "neutral")


def test_sampler_node_options(S):
    node = S.DDRKOmegaSamplerNode()
    spec = node.INPUT_TYPES()
    kwargs = {k: (v[1].get("default", v[0][0] if isinstance(v[0], list) else None))
              for k, v in spec["required"].items()}
    sampler = node.get_sampler(**kwargs, hc2_space="flow", hc2_free_corrector=True)[0]
    assert sampler.extra_options["hc2_space"] == "flow"
    assert sampler.extra_options["hc2_free_corrector"] is True
    assert sampler.extra_options["sde_seed"] is None


def test_sampler_node_runs_through_ksampler(S):
    """The SamplerCustom path: our SAMPLER object in ComfyUI's KSAMPLER."""
    import comfy.samplers
    model = FakePatcher(True, SHAPE)
    sampler = comfy.samplers.KSAMPLER(S.sample_ddrk_omega, extra_options=dict(
        integrator="hc2", sde_strength=0.0, sharpness=0.0, saber_fusion=0.0,
        momentum_beta=0.0, auto_optimize=False))
    sig = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"),
                                          "simple", 8)
    noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))
    out = analytic.fake_sample_custom(model, noise, 1.0, sampler, sig, [], [],
                                      torch.zeros(SHAPE), seed=0)
    assert out.shape == SHAPE and model.calls == 8


def test_scheduler_node(S):
    for flow in (False, True):
        sig = S.DDRKOmegaSchedulerNode().get_sigmas(
            FakePatcher(flow, SHAPE), 12, "ddrk_auto", 3.0, 0, True)[0]
        assert len(sig) == 13 and float(sig[-1]) == 0.0


def test_smart_config_profiles(S):
    node = S.DDRKOmegaSmartConfigNode()
    with contextlib.redirect_stdout(io.StringIO()):
        fm = node.detect(FakePatcher(True, SHAPE, image_model="flux"), _latent())
        edm = node.detect(FakePatcher(False, SHAPE), _latent())
    assert fm[0] == "flux" and fm[5] == "hc3"
    assert edm[0] == "sd15" and edm[5] == "auto" and edm[7] == 0.0


def test_smart_config_recognises_sd3(S):
    """SD3 has no image_model; up to 1.10.0 it was reported as Flux."""
    with contextlib.redirect_stdout(io.StringIO()):
        prof = S._detect_model_profile(FakePatcher(True, SHAPE, model_class="SD3"))
    assert prof["family"] == "sd3" and prof["model_class"] == "SD3"


def test_flux_conditioning_passthrough_and_scaling(S):
    node = S.DDRKFluxConditioning()
    emb = torch.ones(1, 6, 8)
    cond = [[emb, {"attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]])}]]
    with contextlib.redirect_stdout(io.StringIO()):
        same = node.apply(cond, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, False)[0]
        out = node.apply(cond, 1.0, 2.0, 0.0, 1.0, 1.0, 1.0, False)[0]
    assert same is cond
    t = out[0][0]
    assert torch.equal(t[0, :4], torch.full((4, 8), 2.0))
    assert torch.equal(t[0, 4:], torch.zeros(2, 8))
    assert torch.equal(emb, torch.ones(1, 6, 8))           # input untouched


# ------------------------------------------------------------ Auto node

def _auto(S, model, latent, **kw):
    args = dict(seed=5, quality="balanced", model_type="auto", steps=0, cfg=0.0)
    args.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        return S.DDRKOmegaAutoNode().sample_auto(model, [], [], latent, **args)


@pytest.mark.parametrize("model_class,flow,steps,cfg,label", [
    ("SDXL", False, 25, 6.0, "SDXL"),
    ("SD15", False, 25, 7.0, "SD 1.5"),
    ("SD3", True, 28, 4.5, "SD 3"),
    ("Flux", True, 20, 1.0, "Flux"),
    ("QwenImage", True, 20, 2.5, "Qwen"),
    (None, True, 24, 3.5, "Flow Matching model"),
    (None, False, 25, 6.0, "EDM model"),
])
def test_auto_picks_per_model_defaults(S, model_class, flow, steps, cfg, label):
    model = FakePatcher(flow, SHAPE, model_class=model_class)
    st = S._auto_settings(model, torch.zeros(SHAPE), "balanced", "auto", 0, 0.0)
    assert (st["steps"], st["cfg"], st["integrator"]) == (steps, cfg, "hc3")
    assert label in st["label"] and not st["turbo"]
    out, summary = _auto(S, model, _latent())
    assert out["samples"].shape == SHAPE and bool(torch.isfinite(out["samples"]).all())
    assert model.calls == steps
    assert f"{steps} steps (auto)" in summary and f"CFG {cfg:g} (auto)" in summary


def test_auto_quality_levels(S):
    edm = {q: S._auto_settings(FakePatcher(False, SHAPE, model_class="SDXL"), None, q,
                               "auto", 0, 0.0) for q in ("fast", "balanced", "best")}
    assert [edm[q]["steps"] for q in ("fast", "balanced", "best")] == [15, 25, 38]
    assert all("refine_scale" not in v for v in edm.values())
    fm = S._auto_settings(FakePatcher(True, SHAPE, model_class="Flux"), torch.zeros(SHAPE),
                          "best", "auto", 0, 0.0)
    assert fm["steps"] == 20 and fm["refine_scale"] > 1.0
    # Flux runs at CFG 1: the model's schedule. Real CFG: beta (1.11.1).
    assert fm["scheduler"] == "ddrk_auto"
    cfg4 = S._auto_settings(FakePatcher(True, SHAPE, model_class="Flux"),
                            torch.zeros(SHAPE), "balanced", "auto", 0, 4.0)
    assert cfg4["scheduler"] == "ddrk_model_beta"
    video = S._auto_settings(FakePatcher(True, SHAPE, model_class="Flux"),
                             torch.zeros(1, 16, 3, 8, 8), "best", "auto", 0, 0.0)
    assert "refine_scale" not in video


def test_auto_best_on_flow_matching_runs_the_second_pass(S):
    model = FakePatcher(True, SHAPE, model_class="Flux")
    out, summary = _auto(S, model, _latent(), quality="best")
    assert tuple(out["samples"].shape[-2:]) == (22, 22)
    assert model.calls == 20 + 8 and "second pass" in summary


def test_auto_turbo_mode(S):
    for cls, flow in (("SDXL", False), ("Flux", True)):
        st = S._auto_settings(FakePatcher(flow, SHAPE, model_class=cls), None, "balanced",
                              "turbo / lightning / few-step", 0, 0.0)
        assert (st["steps"], st["cfg"], st["turbo"]) == (6, 1.0, True)
        # EDM turbo uses the model's own schedule (Lightning's 999/749/... timesteps).
        assert st["scheduler"] == ("ddrk_model" if not flow else "ddrk_auto")
    schnell = S._auto_settings(FakePatcher(True, SHAPE, model_class="FluxSchnell"), None,
                               "fast", "auto", 0, 0.0)
    assert schnell["turbo"] and schnell["steps"] == 4 and schnell["cfg"] == 1.0
    forced = S._auto_settings(FakePatcher(True, SHAPE, model_class="SDXL"), None,
                              "balanced", "standard", 0, 0.0)
    assert not forced["turbo"]


def test_auto_overrides_and_img2img(S):
    model = FakePatcher(False, SHAPE, model_class="SDXL")
    init = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1))
    out, summary = _auto(S, model, {"samples": init}, steps=12, cfg=4.0, denoise=0.5)
    assert "12 steps |" in summary and "CFG 4 |" in summary and "denoise 0.5" in summary
    assert model.calls == 12
    assert bool(torch.isfinite(out["samples"]).all())


def test_auto_rejects_unknown_dials(S):
    with pytest.raises(ValueError):
        S._auto_settings(FakePatcher(True, SHAPE), None, "ultra", "auto", 0, 0.0)


@pytest.mark.parametrize("shape", [SHAPE, (1, 4, 2, 16, 16)])
@pytest.mark.parametrize("flow", [True, False], ids=["FM", "EDM"])
def test_inpaint_preserves_zero_mask_after_postprocessing(S, shape, flow):
    source = torch.randn(shape, generator=torch.Generator().manual_seed(13))
    # An intentional outlier in the protected half also exercises the final clamp.
    source[..., 1, 1] = 22
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., 8:] = 1
    latent = {"samples": source.clone(), "noise_mask": mask}
    model = FakePatcher(flow, shape)
    out = _unified(S, model, latent, integrator="hc3", sharpness=0.2,
                   denoise=0.65, saber_fusion=0.15)["samples"]
    assert torch.equal(out[..., :8], source[..., :8])
    assert not torch.equal(out[..., 8:], source[..., 8:])
    assert torch.equal(latent["samples"], source)


def test_mask_restoration_respects_feathering_hooks_and_split_schedules(S):
    from types import SimpleNamespace
    model = SimpleNamespace(latent_image=torch.ones(1, 1, 1, 4))
    x = torch.full_like(model.latent_image, 0.25)
    args = {"denoise_mask": torch.tensor([0.0, 0.001, 0.5, 1.0])}
    restore = S._restore_masked_background
    assert restore(x, model, {}, 0.0) is x
    assert restore(x, model, args, 0.05) is x
    assert restore(x, object(), args, 0.0) is x
    out = restore(x, model, args, 0.0)
    assert out.flatten().tolist() == [1.0, 0.25, 0.25, 0.25]
    args["model_options"] = {"denoise_mask_function": lambda *a: None}
    assert restore(x, model, args, 0.0) is x


@pytest.mark.parametrize("cls,image,family", [
    ("MOSSImage", "moss_image", "moss"), ("QwenImage21", "qwen_image21", "qwen21"),
    ("Krea2", "krea2", "krea"), ("Anima", "anima", "anima"),
])
def test_image_profile_names_with_and_without_unet_key(S, cls, image, family):
    for key in (image, None):
        model = FakePatcher(True, SHAPE, model_class=cls, image_model=key)
        profile = S._detect_model_profile(model)
        assert profile["family"] == family
        assert profile["integrator"] == "hc3"
        assert profile["hint"]
        if key:
            # New profile labels must preserve existing Smart Config settings.
            assert profile["flow_shift"] == (1. if family in ("qwen21", "krea") else 1.5)
            assert profile["sharpness"] == (0.10 if family in ("qwen21", "krea") else 0.12)


@pytest.mark.parametrize("cls,mode,steps,cfg,solver,schedule", [
    ("MOSSImage", "MOSS Image / short run", 10, 2.5, "hc3", "ddrk_beta_tail"),
    ("QwenImage21", "Qwen Image 2.1 Turbo", 8, 1., "euler", "ddrk_qwen21_turbo"),
])
def test_explicit_recipes_match_unified(S, cls, mode, steps, cfg, solver, schedule):
    model = FakePatcher(True, SHAPE, model_class=cls, shift=5.)
    result, summary = _auto(S, model, _latent(), model_type=mode, quality="best")
    assert model.calls == steps and solver.upper() in summary
    assert "second pass" not in summary
    manual = _unified(S, model, _latent(), seed=5, steps=steps, cfg=cfg,
                      scheduler_type=schedule, integrator=solver)
    assert torch.equal(result["samples"], manual["samples"])
    generic = S._auto_settings(model, None, "balanced", "auto", 0, 0.)
    assert generic["scheduler"] == "ddrk_model_beta" and not generic["turbo"]
    with pytest.raises(ValueError, match="requires"):
        _auto(S, FakePatcher(True, SHAPE, model_class="Flux"), _latent(), model_type=mode)


def test_qwen_turbo_does_not_silently_replace_steps_or_refine(S):
    model = FakePatcher(True, SHAPE, model_class="QwenImage21")
    with pytest.raises(ValueError, match="steps=0"):
        _auto(S, model, _latent(), model_type="Qwen Image 2.1 Turbo", steps=6)
    for options in ({"denoise": 0.9}, {"refine_scale": 1.33}):
        with pytest.raises(ValueError, match="denoise=1"):
            _unified(S, model, _latent(), steps=8, scheduler_type="ddrk_qwen21_turbo", **options)
    assert model.calls == 0


@pytest.mark.parametrize("solver,steps", [("hc2", 19), ("hc3", 19), ("heun", 10)])
def test_angle_solver_evaluation_budget(S, solver, steps):
    model = FakePatcher(False, SHAPE, model_class="SDXL")
    result = _unified(S, model, _latent(), steps=steps, scheduler_type="ddrk_edm_angle",
                      integrator=solver)
    assert model.calls == 19
    assert torch.isfinite(result["samples"]).all()


def test_qwen_fixed_sigmas_ignore_resolution_shift(S, monkeypatch):
    def unexpected_shift(*args):
        pytest.fail("Fixed schedule requested a resolution-dependent shift")

    monkeypatch.setattr(S, "_resolution_aware_shift", unexpected_shift)
    model = FakePatcher(True, SHAPE, model_class="QwenImage21")
    _unified(S, model, _latent(), steps=8, scheduler_type="ddrk_qwen21_turbo",
             integrator="euler", auto_flow_shift=True)
    assert model.calls == 8
