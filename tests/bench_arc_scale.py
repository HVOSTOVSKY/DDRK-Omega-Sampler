"""Closed-form Gaussian amplitude check. Run with COMFYUI_PATH, OMP_NUM_THREADS=1."""

import csv
import math

import torch
from bench_arc import S, make_model_sampling, run


def measure():
    for flow in (True, False):
        ms = make_model_sampling(flow, shift=3.0)
        lo, hi = float(ms.sigma_min), float(ms.sigma_max)
        a = (1.0 - hi) if flow else 1.0
        grids = (
            ["ddrk_arc", "ddrk_model", "ddrk_model_beta"]
            if flow
            else ["ddrk_arc", "ddrk_edm_karras", "ddrk_edm_angle"]
        )
        for n in [8, 12, 25]:
            for g in grids:
                sig = S.get_ddrk_sigmas(g, n, lo, hi, "cpu", model_sampling=ms)
                for c in [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0]:
                    # No latent exceeds the EDM safety clamp. No stochasticity.
                    noise = torch.full((1, 4, 4, 4), 0.375, dtype=torch.float64)
                    initial = noise * math.hypot(hi, a * c)
                    target = noise * c

                    def denoise(x, s, c=c, flow=flow):
                        alpha = (1.0 - s) if flow else 1.0
                        return x * (alpha * c * c / (s * s + (alpha * c) ** 2))

                    for solver in ("hc3", "arc", "euler", "dpmpp_2m"):
                        y = run(solver, denoise, ms, initial, sig, n)
                        ratio = float((y / target).mean())
                        yield (
                            "FM" if flow else "EDM",
                            c,
                            n,
                            g,
                            solver,
                            ratio,
                            abs(ratio - 1),
                        )


if __name__ == "__main__":
    with open("arc-scale.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "family",
                "signal_std",
                "calls",
                "schedule",
                "solver",
                "amplitude_ratio",
                "relative_error",
            ]
        )
        writer.writerows(measure())
