"""Compare five equal-cost HC3 grids on FM test fields using the two model tables.

Run python tests/bench_hybrid.py result.csv with COMFYUI_PATH set. No weights
or images are used here. Each table has the tested resolution of the sigma
grid and its own call budget. CFG is crossed with both for sensitivity checks.
Use --detail for Balanced, original Best and Best / Arc detail at the Auto
profile budgets. Only the two Best variants have equal cost in that study.
"""

import argparse
import csv
from pathlib import Path

from bench_arc import (
    CASES,
    GUIDANCE,
    Coupled,
    GuidedDenoiser,
    MixtureDenoiser,
    S,
    reference_solution,
    rmse,
    run,
    torch,
)
from comfy import model_sampling as cms


def grids(detail=False):
    class Krea(cms.ModelSamplingFlux, cms.CONST):
        pass

    class Moss(cms.ModelSamplingDiscreteFlow, cms.CONST):
        pass

    schedules = (
        "ddrk_model",
        "ddrk_model_arc",
        "ddrk_model_beta",
        "ddrk_beta_arc",
        "ddrk_arc",
    )
    for ms, shift, n in ((Krea(), 1.15, 8), (Moss(), 5.0, 12)):
        ms.set_parameters(shift=shift)
        assert float(ms.sigma_max) == 1.0
        if detail:
            if isinstance(ms, Krea):
                base, budget, tail = "ddrk_model", 10, "ddrk_model8_arc"
            else:
                base, budget, tail = "ddrk_model_beta", 16, "ddrk_beta12_arc"
            trials = [(base, n), (base, budget), (tail, budget)]
        else:
            trials = [(name, n) for name in schedules]
        for name, steps in trials:
            grid = S.get_ddrk_sigmas(
                name, steps, float(ms.sigma_min), 1.0, "cpu", model_sampling=ms
            )
            yield ms, steps, name, grid


def cases(detail=False):
    shape = (2, 4, 12, 12)
    tables = list(grids(detail))
    for seed, stds in CASES:
        field = Coupled if seed == 1607 else MixtureDenoiser
        x = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
        for cfg in GUIDANCE:
            den = GuidedDenoiser(shape, True, cfg)
            den.cond = field(shape, True, seed + 1, stds=stds)
            den.uncond = field(shape, True, seed + 2, stds=tuple(s * 1.7 for s in stds))
            coarse = reference_solution(den, x, 1.0, n=640)
            ref = reference_solution(den, x, 1.0, n=1280)
            check = rmse(coarse, ref)
            for ms, n, name, grid in tables:
                y = run("hc3", den, ms, x, grid, n)
                yield type(ms).__name__, seed, cfg, n, name, rmse(y, ref), check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ("table", "seed", "cfg", "calls", "schedule", "rmse", "reference_delta")
        )
        writer.writerows(cases(args.detail))
