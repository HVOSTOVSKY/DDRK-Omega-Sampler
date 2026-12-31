"""Independent solver-specific mesh experiment. No production switch."""

import csv
import math
from pathlib import Path

import torch
from bench_arc import (
    Coupled,
    GuidedDenoiser,
    MixtureDenoiser,
    S,
    make_model_sampling,
    reference_solution,
    rmse,
    run,
)


def defect(steps, lo, hi, flow):
    # RMS of the one-cell linear predictor remainder over Gaussian scales,
    # with the multiscale angular metric as floor at pure signal and pure noise.
    t = torch.linspace(
        0.0 if flow else math.atan(lo),
        math.atan2(hi, 1 - hi if flow else 1),
        2049,
        dtype=torch.float64,
    )
    c2 = 2.0 ** torch.linspace(-6.0, 2.0, 33, dtype=t.dtype)
    a, b = t.cos()[:, None], t.sin()[:, None]
    r2 = c2 * a * a + b * b
    k = 3 * c2 * abs(c2 - 0.25) * a * b / (r2**3 * (0.25 * a * a + b * b))
    norm = torch.trapezoid(c2 / r2.square(), dim=-1) / (len(c2) - 1)
    w = (torch.trapezoid(k * k, dim=-1) / (len(c2) - 1) + norm**3) ** (1 / 6)
    c = torch.cat((t.new_zeros(1), (w[1:] + w[:-1]).cumsum(0)))
    points = torch.linspace(float(c[-1]), 0.0, steps + int(flow), dtype=t.dtype)[1:-1]
    j = torch.searchsorted(c, points)
    angle = torch.lerp(t[j - 1], t[j], (points - c[j - 1]) / (c[j] - c[j - 1]))
    s = angle.sin() / (angle.cos() + angle.sin()) if flow else angle.tan()
    return torch.tensor([hi] + s.tolist() + ([0.0] if flow else [lo, 0.0]), dtype=torch.float32)


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = Path("arc-defect.csv")
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("family", "seed", "cfg", "calls", "schedule", "solver", "rmse"))
        for flow in (True, False):
            ms = make_model_sampling(flow)
            hi, lo = float(ms.sigma_max), float(ms.sigma_min)
            budgets = (8, 12, 16, 24)
            grids = {
                (n, g): (
                    defect(n, lo, hi, flow)
                    if g == "defect"
                    else S.get_ddrk_sigmas("ddrk_arc", n, lo, hi, "cpu", model_sampling=ms)
                )
                for n in budgets
                for g in ("arc", "defect")
            }
            for g in ("arc", "defect"):
                print(flow, g, [round(v, 4) for v in grids[12, g].tolist()])
            for seed, stds, dist in [
                (377, (0.14, 0.42), MixtureDenoiser),
                (839, (0.35, 0.8), MixtureDenoiser),
                (1221, (0.18, 0.46), Coupled),
                (1879, (0.53, 0.89), Coupled),
            ]:
                shape = (2, 4, 12, 12)
                x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * hi
                for cfg in (1.0, 3.0, 5.0, 7.0):
                    den = GuidedDenoiser(shape, flow, cfg)
                    den.cond = dist(shape, flow, seed + 1, stds=stds)
                    den.uncond = dist(shape, flow, seed + 2, stds=tuple(s * 1.7 for s in stds))
                    ref = reference_solution(den, x, hi, n=1024)
                    for n in budgets:
                        for g in ("arc", "defect"):
                            for solver in ("hc3", "arc"):
                                y = run(solver, den, ms, x, grids[n, g], n)
                                writer.writerow(
                                    ("FM" if flow else "EDM", seed, cfg, n, g, solver, rmse(y, ref))
                                )
                    print(flow, seed, cfg, flush=True)
