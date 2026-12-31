"""A higher Auto budget must not move the first half of the Balanced path."""

import pytest
import torch
from analytic import FakePatcher, fake_sample_custom, make_model_sampling

DETAIL = "best / Arc detail"
MODE = "auto / checkpoint"
PROFILES = [
    (
        "Krea2",
        "krea2AnimeUWUTurbo_turbo10Int8.safetensors",
        8,
        10,
        1.0,
        "ddrk_model",
        "ddrk_model8_arc",
    ),
    (
        "MOSSImage",
        "CottonMoss_test_turbo.safetensors",
        12,
        16,
        3.0,
        "ddrk_model_beta",
        "ddrk_beta12_arc",
    ),
]


def sig(S, ms, name, n):
    return S.get_ddrk_sigmas(
        name, n, float(ms.sigma_min), float(ms.sigma_max), "cpu", model_sampling=ms
    )


def model_for(cls, filename, shape):
    model = FakePatcher(True, shape, model_class=cls, shift=5.0)
    model.cached_patcher_init = (None, (filename,))
    model.patches = {}
    return model


@pytest.mark.parametrize("cls,filename,n,budget,cfg,base,detail", PROFILES)
def test_detail_schedule(S, cls, filename, n, budget, cfg, base, detail):
    ms = make_model_sampling(True, shift=5.0)
    saved = ms.sigmas.clone()
    baseline = sig(S, ms, base, n)
    k = n // 2
    for total in (n, budget, budget + 1, 24):
        actual = sig(S, ms, detail, total)
        assert actual.dtype == torch.float32 and actual.shape == (total + 1,)
        assert torch.equal(actual[: k + 1], baseline[: k + 1])
        tail = S.arc_sigmas(total - k, 0.0, float(baseline[k]), "cpu", True)
        assert torch.equal(actual[k:], tail)
        assert (actual[1:] < actual[:-1]).all() and actual[-1] == 0
        assert torch.equal(ms.sigmas, saved)
    for node in (S.DDRKOmegaSchedulerNode, S.DDRKOmegaUnifiedKSamplerNode):
        assert detail in node.INPUT_TYPES()["required"]["scheduler_type"][0]
    with pytest.raises(ValueError, match="at least"):
        sig(S, ms, detail, n - 1)
    with pytest.raises(ValueError, match="Flow Matching"):
        sig(S, make_model_sampling(False), detail, budget)
    ms.sigmas = torch.ones_like(ms.sigmas)
    with pytest.raises(ValueError, match="table"):
        sig(S, ms, detail, budget)


@pytest.mark.parametrize("cls,filename,n,budget,cfg,base,detail", PROFILES)
def test_auto_preserves_the_actual_balanced_prefix(
    S, monkeypatch, cls, filename, n, budget, cfg, base, detail
):
    import comfy.sample

    monkeypatch.setattr(comfy.sample, "sample_custom", fake_sample_custom)
    shape = (1, 4, 1, 12, 8) if cls == "Krea2" else (1, 4, 12, 8)
    model = model_for(cls, filename, shape)
    latent = {"samples": torch.zeros(shape)}
    inputs = []
    fn = model.denoise

    def capture(x, sigma):
        inputs.append(x.clone())
        return fn(x, sigma)

    monkeypatch.setattr(model, "denoise", capture)
    node = S.DDRKOmegaAutoNode()
    assert DETAIL in node.INPUT_TYPES()["required"]["quality"][0]
    paths = {}
    for quality, size, schedule in (
        ("balanced", n, base),
        ("best", budget, base),
        (DETAIL, budget, detail),
    ):
        inputs.clear()
        out, info = node.sample_auto(
            model, [], [], latent, 52193, quality, MODE, 0, 0.0
        )
        assert (
            len(inputs) == size and schedule in info and f"CFG {cfg:g} (auto)" in info
        )
        assert out["samples"].shape == shape and torch.isfinite(out["samples"]).all()
        assert "second pass" not in info
        paths[quality] = torch.stack(inputs)
    k = n // 2
    assert torch.equal(paths["balanced"][: k + 1], paths[DETAIL][: k + 1])
    assert not torch.equal(paths["balanced"][k + 1], paths[DETAIL][k + 1])
    assert not torch.equal(paths["balanced"][1], paths["best"][1])
    assert f"{k} Balanced + {budget - k} Arc" in info
    for mode in ("auto", MODE, MODE + " + Arc"):
        st = S._auto_settings(model, None, DETAIL, mode, budget + 2, 2.25)
        assert (st["steps"], st["cfg"], st["scheduler"]) == (budget + 2, 2.25, detail)
    with pytest.raises(ValueError, match="denoise"):
        node.sample_auto(model, [], [], latent, 1, DETAIL, MODE, 0, 0.0, denoise=0.5)
    with pytest.raises(ValueError, match="at least"):
        S._auto_settings(model, None, DETAIL, MODE, n - 1, 0.0)


@pytest.mark.parametrize(
    "mode", ["auto", MODE, MODE + " + Arc", "standard", "MOSS Image / short run"]
)
def test_detail_never_guesses_or_silently_changes_mode(S, mode):
    model = model_for("MOSSImage", "unlisted.safetensors", (1, 4, 8, 8))
    with pytest.raises(ValueError, match="checkpoint"):
        S._auto_settings(model, None, DETAIL, mode, 0, 0.0)
    model.cached_patcher_init = (None, (PROFILES[1][1],))
    model.patches = {"test": [1]}
    with pytest.raises(ValueError, match="checkpoint"):
        S._auto_settings(model, None, DETAIL, mode, 0, 0.0)


@pytest.mark.parametrize(
    "title,filename", [("Krea 2", PROFILES[0][1]), ("CottonMoss", PROFILES[1][1])]
)
def test_best_workflow_shares_the_complete_input(title, filename):
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "example_workflows"
    wf = json.loads(
        (folder / f"DDRK Omega - {title} Best study.json").read_text(encoding="utf-8")
    )
    nodes = {n["id"]: n for n in wf["nodes"]}
    assert len(nodes) == len(wf["nodes"])
    links = {
        i: (nodes[src], port, dst, slot) for i, src, port, dst, slot, _ in wf["links"]
    }
    assert len(links) == len(wf["links"])

    def inputs(node):
        sources = {}
        for port, socket in enumerate(node["inputs"]):
            upstream, slot, dst, idx = links[socket["link"]]
            assert (dst, idx) == (node["id"], port)
            assert socket["link"] in upstream["outputs"][slot]["links"]
            sources[socket["name"]] = upstream
        return sources

    saves = [node for node in nodes.values() if node["type"] == "SaveImage"]
    assert len({n["widgets_values"][0] for n in saves}) == len(saves) == 3
    shared = []
    qualities = []
    vaes = []
    for save in saves:
        dec = inputs(inputs(save)["images"])
        vaes.append(dec["vae"]["id"])
        auto = dec["samples"]
        assert auto["type"] == "DDRKOmegaAutoNode"
        seed, fix, q, mode, steps, cfg, denoise = auto["widgets_values"]
        assert (seed, fix, mode, steps, cfg, denoise) == (
            52193,
            "fixed",
            MODE,
            0,
            0.0,
            1.0,
        )
        qualities.append(q)
        args = inputs(auto)
        assert set(args) == {"model", "positive", "negative", "latent_image", "seed"}
        assert (
            args["model"]["type"] == "UNETLoader"
            and args["model"]["widgets_values"][0] == filename
        )
        assert args["seed"]["type"] == "PrimitiveInt" and args["seed"][
            "widgets_values"
        ] == [seed, fix]
        assert args["negative"]["widgets_values"] == [""]
        assert args["latent_image"]["widgets_values"] == [768, 1024, 1]
        shared.append({name: n["id"] for name, n in args.items()})
    assert shared[0] == shared[1] == shared[2] and len(set(vaes)) == 1
    assert set(qualities) == {"balanced", "best", DETAIL}
