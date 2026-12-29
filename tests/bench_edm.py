"""Compare EDM solvers at equal call or step counts on held-out analytic examples.

Run with COMFYUI_PATH set, using the same Python environment as the tests.
Each result uses a high-resolution RK4 solution as the numerical reference.
No checkpoint is loaded. This does not evaluate image quality.
"""
import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_env import bootstrap

if bootstrap() is None:
    sys.exit("Set COMFYUI_PATH to a ComfyUI checkout.")

import torch
from analytic import (DirectModel, GuidedDenoiser, MixtureDenoiser,
                      make_model_sampling, reference_solution, rmse)
from comfy.k_diffusion.sampling import sample_heun
from ddrk_omega import sampler as S


def cases(equal_steps=False):
    shape = (2, 4, 16, 16)
    model = make_model_sampling(False)
    lo, hi = float(model.sigma_min), float(model.sigma_max)
    for seed, stds in ((17, (0.15, 0.42)), (71, (0.35, 0.8)), (143, (0.5, 1.0))):
        initial = torch.randn(shape, generator=torch.Generator().manual_seed(seed),
                              dtype=torch.float64) * hi
        for cfg in (1., 4., 6., 8.):
            den = GuidedDenoiser(shape, False, cfg)
            den.cond = MixtureDenoiser(shape, False, seed=seed + 1, stds=stds)
            den.uncond = MixtureDenoiser(shape, False, seed=seed + 2,
                                         stds=tuple(s * 1.7 for s in stds))
            ref = reference_solution(den, initial, hi, 0., n=2000)
            for budget in (15, 19, 25, 39):
                for schedule in ("ddrk_edm_karras", "ddrk_edm_angle"):
                    for solver in ("heun", "ddrk_heun", "hc2", "hc3"):
                        # Heun takes a single evaluation on its terminal step.
                        two_stage = solver in ("heun", "ddrk_heun")
                        steps = (budget + 1) // 2 if two_stage or equal_steps else budget
                        calls = 2 * steps - 1 if two_stage else steps
                        sigmas = S.get_ddrk_sigmas(schedule, steps, lo, hi, torch.device("cpu"))
                        m = DirectModel(den)
                        # Compare directly to ComfyUI. DDRK's own Heun also
                        # applies safety clamps, so keep it as a separate control.
                        if solver == "heun":
                            y = sample_heun(m, initial.float(), sigmas, disable=True)
                        else:
                            with contextlib.redirect_stdout(io.StringIO()):
                                y = S.sample_ddrk_omega(
                                    m, initial.float(), sigmas, integrator=solver.removeprefix("ddrk_"),
                                    auto_optimize=False, sde_strength=0., momentum_beta=0.,
                                    sharpness=0., saber_fusion=0., disable=True)
                        assert m.calls == calls and torch.isfinite(y).all()
                        yield seed, cfg, steps, calls, schedule, solver, rmse(y, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-steps", action="store_true",
                        help="Match step counts instead of denoiser calls.")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("seed", "cfg", "steps", "calls", "schedule", "solver", "rmse"))
    writer.writerows(cases(equal_steps=args.equal_steps))
