"""Keep the four manuals navigable and consistent with the installed nodes."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README", "docs/guide", "docs/reference", "docs/validation")
LANGS = ("", ".ru", ".ja", ".zh")


def _page(name, lang):
    return ROOT / f"{name}{lang}.md"


def _links(page):
    text = page.read_text(encoding="utf-8")
    assert text.count("<details>") == text.count("</details>")
    assert text.count("```") % 2 == 0
    links = set()
    for url in re.findall(r'(?:\]\(|src=")([^)"\s]+)', text):
        parts = urlsplit(url)
        if parts.scheme or parts.netloc:
            continue
        target = (page.parent / unquote(parts.path)).resolve() if parts.path else page
        assert target.is_relative_to(ROOT) and target.exists(), (page, url)
        links.add(target)
    return links


def test_research_links():
    _links(ROOT / "RESEARCH.md")


@pytest.mark.parametrize("lang", LANGS)
def test_manual_navigation(lang):
    for name in PAGES:
        page = _page(name, lang)
        links = _links(page)
        for other in LANGS:
            if other != lang:
                assert _page(name, other) in links
        for other in PAGES:
            if other != name:
                assert _page(other, lang) in links


@pytest.mark.parametrize("lang", LANGS)
def test_reference_matches_comfy_widgets(S, lang):
    text = _page("docs/reference", lang).read_text(encoding="utf-8")
    for name in S.NODE_DISPLAY_NAME_MAPPINGS.values():
        assert name in text
    defaults = {}
    for line in text.splitlines():
        if line.startswith("| `"):
            names, values = line.split("|")[1:3]
            keys = re.findall(r"`([^`]+)`", names)
            vals = values.strip().replace("−", "-").split(" / ")
            assert len(keys) == len(vals)
            defaults.update(zip(keys, vals))
    for node in (S.DDRKOmegaUnifiedKSamplerNode, S.DDRKFluxConditioning):
        for group in node.INPUT_TYPES().values():
            for key, spec in group.items():
                if len(spec) < 2 or "default" not in spec[1]:
                    continue
                expected = spec[1]["default"]
                value = defaults[key]
                if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                    assert float(value) == expected, key
                else:
                    assert value.strip('"`') == str(expected).lower(), key
    for scheduler in S.DDRKOmegaSchedulerNode.INPUT_TYPES()["required"]["scheduler_type"][0]:
        assert f"`{scheduler}`" in text


@pytest.mark.parametrize("budget", ["calls", "steps"])
def test_edm_measurements_match_budget(budget):
    import csv
    import itertools
    import math

    path = ROOT / "docs/benchmarks" / f"edm-angle-{budget}.csv"
    sizes = (15, 19, 25, 39) if budget == "calls" else (8, 10, 13, 20)
    expected = set(itertools.product(
        (17, 71, 143), (1., 4., 6., 8.), sizes,
        ("ddrk_edm_karras", "ddrk_edm_angle"), ("hc2", "hc3", "heun", "ddrk_heun")))
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            solver = row["solver"]
            steps, calls = int(row["steps"]), int(row["calls"])
            assert calls == (2 * steps - 1 if solver.endswith("heun") else steps)
            assert 0 <= float(row["rmse"]) < math.inf
            expected.remove((int(row["seed"]), float(row["cfg"]), int(row[budget]),
                             row["schedule"], solver))
    assert not expected
