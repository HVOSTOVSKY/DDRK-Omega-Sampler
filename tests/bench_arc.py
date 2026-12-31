"""Matched NFE experiment for Arc. Run with COMFYUI_PATH, OMP_NUM_THREADS=1.

Example: python tests/bench_arc.py result.csv
Every case varies the solver AND the grid independently. This measures
numerical error on synthetic fields, not perceptual image quality.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

from comfy_env import bootstrap

if bootstrap() is None:
    sys.exit("Set COMFYUI_PATH to a ComfyUI checkout.")

import torch
from analytic import (
    ChainModel,
    GuidedDenoiser,
    MixtureDenoiser,
    make_model_sampling,
    reference_solution,
    rmse,
)
from comfy.k_diffusion.sampling import sample_dpmpp_2m, sample_euler, sample_heun

from ddrk_omega import sampler as S

BUDGETS = (7, 8, 12, 15, 25)
GUIDANCE = (1.0, 3.0, 6.0, 8.0)
CASES = ((211, (0.12, 0.28)), (607, (0.31, 0.65)), (991, (0.55, 0.95)), (1607, (0.22, 0.57)))
STOCK = {"euler": sample_euler, "heun": sample_heun, "dpmpp_2m": sample_dpmpp_2m}


class Coupled(MixtureDenoiser):
    """Two Gaussian components sharing their label across channels at each pixel."""

    def __call__(self, x, sigma):
        sig = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1, 1, 1, 1)
        a = 1 - sig if self.flow else torch.ones_like(sig)
        means, logs = [], []
        for m, std, w in ((self.m1, self.s1, self.w1), (self.m2, self.s2, 1 - self.w1)):
            var = (a * std).square() + sig.square()
            diff = x.double() - a * m
            means.append(m + a * std**2 / var * diff)
            logs.append(math.log(w) - 0.5 * (var.log() + diff.square() / var).sum(1, keepdim=True))
        return torch.lerp(means[1], means[0], (logs[0] - logs[1]).sigmoid()).to(x.dtype)


def run(solver, den, ms, x, grid, budget):
    model = ChainModel(den, ms)
    if solver in STOCK:
        y = STOCK[solver](model, x.clone(), grid, disable=True)
    else:
        y = S.sample_ddrk_omega(
            model,
            x.clone(),
            grid,
            integrator=solver,
            disable=True,
            auto_optimize=False,
            sde_strength=0.0,
            momentum_beta=0.0,
            sharpness=0.0,
            saber_fusion=0.0,
        )
    if model.calls != budget or not torch.isfinite(y).all():
        raise RuntimeError((solver, grid, budget, model.calls))
    return y


def cases():
    shape = (2, 4, 12, 12)
    for flow in (True, False):
        family = "FM" if flow else "EDM"
        ms = make_model_sampling(flow, shift=3.0)
        lo, hi = float(ms.sigma_min), float(ms.sigma_max)
        schedules = (
            ("ddrk_model_beta", "ddrk_beta_sqrt") if flow else ("ddrk_edm_karras", "ddrk_edm_angle")
        ) + ("ddrk_arc",)
        for seed, stds in CASES:
            field = Coupled if seed == 1607 else MixtureDenoiser
            x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * hi
            for cfg in GUIDANCE:
                den = GuidedDenoiser(shape, flow, cfg)
                den.cond = field(shape, flow, seed + 1, stds=stds)
                den.uncond = field(shape, flow, seed + 2, stds=tuple(s * 1.7 for s in stds))
                coarse = reference_solution(den, x, hi, n=640)
                ref = reference_solution(den, x, hi, n=1280)
                check = rmse(coarse, ref)
                print(f"{family} seed={seed} cfg={cfg} reference delta={check:.3g}", flush=True)
                for n in BUDGETS:
                    for name in schedules:
                        for solver in ("hc3", "arc", *STOCK):
                            # Stock Heun costs 2*steps-1. No equal match at even budgets.
                            if solver == "heun" and n % 2 == 0:
                                continue
                            steps = (n + 1) // 2 if solver == "heun" else n
                            sig = S.get_ddrk_sigmas(name, steps, lo, hi, "cpu", model_sampling=ms)
                            y = run(solver, den, ms, x, sig, n)
                            yield family, seed, cfg, n, name, solver, steps, rmse(y, ref), check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "family",
                "seed",
                "cfg",
                "calls",
                "schedule",
                "solver",
                "steps",
                "rmse",
                "reference_delta",
            )
        )
        writer.writerows(cases())


if __name__ == "__main__":
    main()
