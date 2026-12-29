# DDRK Omega · Research notes

[Quick start](README.md) · [Benchmarks](docs/validation.md) · [Reference](docs/reference.md) · [Changelog](CHANGELOG.md) · [Credits](#credits)

These notes preserve the original experiments through 1.11.1. The current node settings are in the reference.

## Measured on images (1.11.1)

Bench: every variant with the same prompt, seed and resolution, one model per run, each image compared by eye and by RMSE to a reference of the same seed, as in [1.9.0](#measured-on-images-190). The reference on Flow Matching is HC2 at 4x the steps (100 model calls for Anima, 48 for Krea 2), on EDM RK4 at the same steps (4x the calls). Seeds 5050 and 505050, the same as in 1.9.0. ComfyUI's own samplers (DPM++ 2M, DPM++ 2M Karras) ran on the same schedule through the same graph. RTX 2070 8 GB. The sheets and every number are in [`abresult/`](abresult/) (`results.csv`); the bench is the ablation harness of the Elysium project.

Checkpoints: MolKeunMix **Anima** (Flow Matching, 25 steps, CFG 4, 832x1216), RedCraft **Krea 2** (Flow Matching, distilled, 12 steps, CFG 1, 1024x1024), **One Obsession** (Illustrious, EDM, 20 steps, CFG 5, 832x1216) and Jib Mix **Qwen Image** (14 steps, CFG 1, one seed, no reference).

| Claim before 1.11.1 | On images | Verdict |
|:--|:--|:--|
| `ddrk_model_beta`: 1.7-4.3x closer on FM (exact problem) | Anima, CFG 4: **0.075 / 0.091** against 0.114 / 0.202 for the model's plain schedule. Krea 2, CFG 1: 0.187 / 0.103 against 0.205 / 0.085 | **Confirmed at CFG > 1**, both seeds; a tie at CFG 1, as the bench predicted. Now the Lite/Auto FM schedule at CFG >= 1.5 |
| `sigma_adapt = 0.10` (the fixed 1.8.0 controller) | Anima: **0.193 / 0.304** against 0.114 / 0.202 without it; washed out on one seed, the dress changes colour on the other | **Negative.** Removed from Lite |
| HC3 beats Heun on EDM at equal calls | Illustrious, 20 calls: HC3 **0.099 / 0.167**, Euler 0.140 / 0.172, Heun 10 steps 0.167 / 0.190, DPM++ 2M Karras 0.122 / 0.166 | **Confirmed.** Lite `fast` on EDM is HC3 now. Heun at 40 calls (0.099 / 0.158) stays `balanced` |
| HC3 is the most accurate on FM at CFG 4 | Anima: HC3 0.114 / 0.202, HC2 0.118 / 0.183, DPM++ 2M 0.116 / 0.194. Krea 2: HC3 0.205 / 0.085, HC2 0.203 / 0.071 | **Not confirmed on images:** a tie with HC2 and DPM++ 2M |
| FM at CFG 1: all good samplers tie | Krea 2: Euler, HC2, HC3, HC3 + beta within 0.02 of each other on each seed | Confirmed |
| HC2 shows no advantage on EDM | HC2 0.122 / 0.165 against DPM++ 2M Karras 0.122 / 0.166 | Confirmed |
| `sharpness = 0.12` | RMSE unchanged (0.119 / 0.206 against 0.114 / 0.202); edge contrast of HC3 0.92x / 0.74x of the reference goes to 1.14x / 0.93x | A look, not an accuracy dial: it gives back the edges the final jump takes away |
| Second pass adds detail | Anima: detail (mean gradient) 1.05x of the reference against 0.96x; Krea 2: 0.91x against 0.83x; +65% time | Confirmed, with a slightly narrower luminance range on Krea 2 |

**`ddrk_model_beta` at CFG 4: closer to the reference on both seeds.** The brooch, the bow at the waist and the hands follow the reference; with the plain schedule the larger final one-shot jump to sigma 0 averages such details into something else.

<img src="abresult/02_anima_beta_schedule_s5050.jpg" width="100%" alt="model schedule vs ddrk_model_beta">

**`sigma_adapt = 0.10` moves the image furthest from the reference.** It was in Lite `balanced` and `best` since 1.7.0 on the strength of a measurement of the pre-1.8.0, sign-inverted controller. The fixed controller, measured on images for the first time, lost on both seeds.

<img src="abresult/03_anima_sigma_adapt_s505050.jpg" width="100%" alt="sigma_adapt 0.10 vs off">

**HC3 on EDM at equal model calls.** At 20 calls HC3 matched Heun at 40 on seed 5050 and was the closest of the one-call methods on both seeds.

<img src="abresult/04_illustrious_equal_calls_s5050.jpg" width="100%" alt="EDM integrators at equal calls">

**On Flow Matching HC3, HC2 and DPM++ 2M are a draw on images** - the integrator matters less than the schedule there.

<img src="abresult/01_anima_integrators_s5050.jpg" width="100%" alt="FM integrators at equal calls">

**At CFG 1 on a distilled model the variants tie** - they move the composition, not the detail.

<img src="abresult/05_krea_cfg1_s5050.jpg" width="100%" alt="Krea 2 at CFG 1">

Not measured here: `hc2_free_corrector` on its own (it is part of HC3), `hc2_space = flow`, SDE, SABER and the Auto node as a whole. Flux.2 Klein was in the plan and dropped out: its INT8 Qwen3-8B text encoder loads as float32 (~32 GB), so generation took hours - a text-encoder problem, not a sampler one.

---

## How it compares (1.11.0)

No GPU image run backs this section (for images see [above](#measured-on-images-1111)): it is the exact-solution bench (`python tests/bench_analytic.py`, [below](#checked-on-an-exact-problem-1100)) against ComfyUI's own samplers, at equal model calls, on each family's usual schedule. Error to the exact solution of the sampling ODE (lower is better):

| EDM, Karras | 6 calls | 10 | 16 | 25 |
|:--|--:|--:|--:|--:|
| euler, CFG 1 | 0.151 | 0.089 | 0.055 | 0.035 |
| ipndm, CFG 1 | **0.028** | 0.011 | 0.0034 | 0.0012 |
| uni_pc_bh2, CFG 1 | 0.187 | 0.035 | 0.0042 | **0.0011** |
| DDRK hc2, CFG 1 | 0.048 | 0.033 | 0.016 | 0.0056 |
| **DDRK hc3, CFG 1** | 0.035 | **0.010** | **0.0026** | 0.0012 |
| euler, CFG 6 | **0.31** | 0.13 | 0.092 | 0.068 |
| ipndm, CFG 6 | 0.80 | 0.27 | 0.11 | 0.012 |
| deis, CFG 6 | 0.51 | 0.16 | **0.013** | **0.0052** |
| uni_pc_bh2, CFG 6 | 1.38 | 0.55 | 0.084 | 0.0058 |
| DDRK hc2, CFG 6 | 0.70 | 0.22 | 0.025 | 0.010 |
| **DDRK hc3, CFG 6** | 0.37 | **0.11** | 0.029 | 0.0066 |

**Where DDRK is strong**

- **HC3 is the only sampler that is good in both regimes.** At CFG 1 it matches the best ODE samplers in ComfyUI (ipndm, uni_pc) from 10 calls up. At CFG 6 with few calls every extrapolating method overshoots - ipndm and uni_pc end up 2.6-4.5x *worse than Euler* at 6 calls - while HC3 stays within 20% of Euler and beats everything at 10. Same one model call per step as Euler.
- **On Flow Matching at CFG 4** HC3 is the most accurate at 10-25 calls (0.030 at 25 against 0.031-0.052 for the rest).
- **One node for both families**, with the family read from the model, not guessed.

**Where it is not**

- **Flow Matching at CFG 1: all good samplers tie.** With the model's shifted schedule the last step is a one-shot jump to sigma 0 from 0.1-0.4, it returns the posterior *mean*, and that averaging - not the integrator - is most of the error and most of the lost fine detail. The lever there is the schedule: `ddrk_model_beta` (the model's own shift, steps denser at both ends) cut the distance to the data distribution 1.7-4.3x at equal steps on the bench. It is offered, not defaulted, until an image A/B confirms it.
- **5-6 calls at CFG 1 on EDM:** ipndm, with a four-point history, is still more accurate.
- **Stochastic sampling:** `dpmpp_3m_sde` reproduces the FM data distribution about 2x better than any ODE sampler at 25 calls. A stochastic HC3 was built and measured no better, so it did not ship. DDRK's own masked `sde_strength` was the *worst* of all on that measure (74 against 25-27 for plain ODE); treat it as a variation dial and leave it at 0 for quality.

---

---

## Measured on images (1.9.0)

Bench: one process loads the model once and runs every variant with the same seed, prompt and resolution; each image is compared by eye and by RMSE to a high-accuracy reference of the same seed (RK4, 24 steps = 96 model calls; lower RMSE = closer to the exact solution of the same ODE). Models: RedCraft Krea 2 (FM, distilled, 12 steps, CFG 1, 1024x1024, 3 seeds) and MolKeunMix Anima (FM, 25 steps, CFG 4, 832x1216, 2 seeds). Hardware: RTX 2070 8 GB. All sheets are in [`docs/ab-1.9.0/`](docs/ab-1.9.0/).

**Canvas size matters more than any sampler setting.**

<img src="docs/ab-1.9.0/01_canvas_512_vs_1024.jpg" width="100%" alt="512 vs 1024">

**The pre-1.8.0 Flow Matching defaults washed images out.** Cosine schedule + `auto_flow_shift` + limiter 0.995 + the old `sigma_adapt` controller: RMSE to the reference **0.286 / 0.281**, against **0.108 / 0.155** for the current defaults.

<img src="docs/ab-1.9.0/02_anima_old_vs_new_defaults_s505050.jpg" width="100%" alt="old vs new defaults">

**The second pass adds real detail** (1.33x, denoise 0.35): on every seed of both models, without changing the composition. Cost on an RTX 2070: Krea 2 12 steps went from 71 s to 125 s; peak VRAM 7.1 GB at 1360x1360.

<img src="docs/ab-1.9.0/03_second_pass_s505050.jpg" width="100%" alt="second pass">

**HC2 is the most accurate integrator at equal model calls where it matters** (Anima, CFG 4, ~25 calls):

| Integrator | Calls | RMSE seed 5050 | RMSE seed 505050 |
|:--|--:|--:|--:|
| Euler, 25 steps | 25 | 0.123 | 0.210 |
| Heun, 13 steps | 25 | 0.123 | 0.230 |
| **HC2, 25 steps** | 25 | **0.108** | **0.155** |

<img src="docs/ab-1.9.0/04_integrators_equal_calls_s505050.jpg" width="100%" alt="integrators">

On the distilled Krea 2 at 12 steps and CFG 1 the three integrators were visually close. The integrator matters where the trajectory is hard.

**`hc2_space = flow` is a draw on images.** It is the exact FM parameterisation of HC2's correction (below), and on the analytic FM problem it is more accurate from 10 steps up but less accurate at 6-8. On images it was 0.106 vs 0.108 on one seed and 0.165 vs 0.155 on the other. It ships opt-in; `ve` stays the default.

---

## What is actually verified

This section exists because it is easy for a project like this to accumulate claims. Image-path results below were measured with the built-in telemetry on real generations across five checkpoints (Anima, Krea2, Qwen, Illustrious, PonyXL); convergence orders were measured separately on the stated synthetic ODE.

### Measured

**Integrator convergence.** On the semi-linear test ODE with a known solution, the measured convergence orders are: Euler **1.02**, Heun **2.03**, RK4 **4.02**, HC2 order 2 **2.01**, and HC2 order 3 **3.11**. At an equal budget of 32 model calls, HC2 order 2 is **13.8x more accurate than Heun**, and HC2 order 3 is **11x more accurate than RK4**. These are numerical integration results, not an image-quality score.

**HC2 vs Heun on Flow Matching, equal compute.** HC2 at 20 steps (20 calls) vs Heun at 10 steps (19 calls), three seeds, every enhancer at zero: HC2's final latent held a **16-25% wider dynamic range on all three seeds**, mean +21%. The same metric had previously separated Euler from Heun/RK4 and matched blind visual judgement both times.

**HC2 vs Heun on Flow Matching, equal step count.** Both at 8 steps on a cosine schedule, three seeds: HC2 matched or beat Heun on 2 of 3 seeds (mean +5% range) while using **9 model calls against 15** and finishing roughly 40% faster.

**HC2 does not lean on the enhancer stack.** Turning sharpening, SDE and SABER off moved HC2's result by +0.2% while Heun's dropped 4.6%. HC2's detail comes from the integration, not from filters applied afterwards.

**Integrator ordering on Flow Matching at equal compute.** Euler came last on all three seeds, both by eye and by dynamic range, which ran 12-17% narrower than Heun/RK4.

**Stability and reproducibility.** No NaN or Inf across every logged run. Identical inputs reproduce identical output; residual variation between runs is ~1e-7 and comes from non-deterministic GPU kernels, not from the sampler.

### Measured, and negative

**HC2 shows no advantage on EDM.** Illustrious, three seeds, equal settings: mean range difference +1.2%, and HC2 used 10% more model calls to get it. On EDM, Heun or `auto` remains the sensible choice.

A plausible explanation: HC2 assumes the denoiser varies smoothly in lambda = -log(sigma). The Karras EDM schedule is already close to uniform in lambda, so it does much of that work already. Flow Matching schedules cannot be uniform in lambda — sigma reaches exactly zero, so lambda diverges — which is where an exponential integrator has the most to offer. **This explanation is plausible but not proven**, and it cannot be tested directly on Flow Matching for the same structural reason.

**The selective corrector did not show a consistent measurable gain.** It remains opt-in and off by default. **Adaptive step placement did:** `sigma_adapt=0.10` was the largest single measured gain (+3.3% dynamic range), while the response saturates above 0.20 and higher values can hurt. **That measurement is of the pre-1.8.0 controller, which live telemetry showed was sign-inverted** (it lengthened the step after a high-error step, raised the last non-zero sigma by 10% and produced near-empty steps). 1.8.0 fixes the controller. **Measured on images in 1.11.1, the fixed controller lost on both seeds** (Anima, CFG 4: RMSE 0.193 / 0.304 against 0.114 / 0.202 without it), and Lite no longer uses it.

**SABER consistently narrows dynamic range.** It is a deliberate smoothing control with a real cost and is not a default in Lite. Repeated external reports of a SABER memory leak were investigated and rejected as false positives; no leak workaround is applied.

**Small SDE strengths were indistinguishable from off.** Values from 0.08 through 0.15 stayed within 0.2% of the deterministic dynamic range in the measured runs. **The old sharpness cap was binding, not a plateau:** 0.12 still increased the measured effect, so larger values remain reachable but unvalidated.

### Not verified

- Cross-enhancer interactions and AB2 extrapolation have not been fully ablated. SABER, SDE, sharpening, and sigma adaptation do have the individual measurements stated here; unlisted combinations remain starting points rather than tuned optima.
- HC2's third-order mode is mathematically verified on synthetic ODEs but rarely accepted on real trajectories at low step counts, and has not been shown to improve images. HC3 (1.11.0) was measured on images in 1.11.1: better than Euler and Heun at equal calls on EDM, a tie with HC2 on Flow Matching.
- Dynamic range is a proxy metric. It tracked visual quality in every comparison where the difference was obvious, and stopped discriminating on subtle ones.
- GPU image quality is not automatically tested; CPU tests verify numerics, invariants, shape handling, and wrapper equivalence.

### Checked on an exact problem (1.10.0)

`tests/analytic.py` draws every latent element from a Gaussian mixture. For that data the denoiser and the exact solution of the sampling ODE are known in closed form, so the error of a sampler can be measured directly instead of judged. It is a check of the numerics, not of image quality. RMSE to the exact solution at equal model calls, smooth mixture (`python tests/bench_analytic.py` prints all four cases):

| | EDM, Karras, 12 calls | EDM, 30 calls | FM, model schedule, 12 calls | FM, 30 calls |
|:--|--:|--:|--:|--:|
| Euler | 7.4e-2 | 3.0e-2 | 1.07e-1 | 4.5e-2 |
| Heun (15 steps at 30 calls) | - | 1.27e-2 | - | 4.3e-2 |
| DPM++ 2M (ComfyUI) | 2.1e-2 | 2.4e-3 | 6.2e-2 | 1.75e-2 |
| HC2 | 2.6e-2 | 3.6e-3 | 6.2e-2 | 1.74e-2 |
| HC2 + `hc2_free_corrector` | **1.3e-2** | **8.8e-4** | 6.3e-2 | **1.66e-2** |

What it established:

- **Measured orders** (log-uniform schedule): Euler 1.0, Heun 2.0, RK4 4.0, HC2 2.0; HC2 with the free corrector ~3.
- **`momentum_beta` broke Heun and RK4** (fixed in 1.10.0): at 0.25 RK4 fell from order 4 to 0.9 and Heun from 2 to ~1.1. On realistic EDM schedules that was 1.1-6x more error; on FM with the model's schedule it happened to be 0-17% less, by partly offsetting the final jump. Momentum now applies to Euler steps only.
- **The free corrector** lowers HC2's EDM error 1.1-2x at 8-12 calls and 1.3-4x at 20-30, at no extra calls. On FM it is within a few percent: there the **final one-shot jump to sigma 0 dominates the error** - the last step is first order in every sampler - so the integrator matters less than where the last non-zero sigma sits.
- **`sigma_adapt = 0.10` was 0-22% less accurate** than no adaptation in every case; `hc2_space = flow` was a draw, as on images.
- **HC2 and DPM++ 2M are within a few percent of each other**, as expected of two second-order exponential multistep methods. HC2's additions are the limiter, the FM parameterisation, the order selection and now the corrector.

---

## The HC2 integrator

### What it is

The core is an **exponential (semi-linear) multistep method** — the same family as DPM-Solver++(2M) and UniPC. That part is published mathematics, not invented here. The slope limiter and the measured-error order selection built on top are specific to this sampler.

### Why it beats Heun per model call

The sampling ODE is `dx/dsigma = (x - D(x, sigma)) / sigma`. It is *linear in x*, with all the difficulty living in the denoiser `D`. Euler on it already integrates the linear part exactly — the update reduces to DDIM. Euler's only error is treating `D` as constant across the step.

Heun and RK4 spend their extra model calls re-approximating the whole right-hand side, including the linear part that needed no approximating, and they evaluate `D` at intermediate points on a *predicted* trajectory, so those evaluations carry their own error.

HC2 keeps the exact linear solve and approximates `D` as linear in lambda = -log(sigma), using the previous step's evaluation — already exact, already paid for, no prediction required:

```
x_next = e^(-h) * x  +  (1 - e^(-h)) * D_n  +  limit( r * [(h - 1) + e^(-h)] )

    h = log(sigma_n / sigma_next)        r = (D_n - D_prev) / h_prev
```

The first two terms are Euler/DDIM. The third is the correction, whose coefficient behaves as `h^2/2` for small `h` — second order, at **one** model call per step.

### The slope limiter

`r` is an extrapolation from past data. Under high CFG the denoiser swings hard between steps and an unlimited extrapolation overshoots — the classic oscillation of high-order schemes near a sharp feature.

Finite-volume CFD solved this decades ago with slope limiters: keep full accuracy where the solution is smooth, drop toward first order where it is not, decided per element. Here the correction is capped elementwise at `limiter_kappa x` the magnitude of the first-order step. Unlike a clamp on latent values, this never touches the output range, so it costs no contrast.

In practice the limiter engages on 1-3% of elements on a typical step, rising to ~28% on the first step with history. It intervenes, it does not dominate.

### Order selection

With `hc2_max_order = 3`, HC2 fits a quadratic through three past evaluations and compares the third-order term against the second. If each successive term is smaller, the expansion is behaving and the extra order is used; if the third rivals the second, the fit is being driven by noise in `D` rather than real curvature, and HC2 falls back to second order. Both the ratio and the order chosen are logged.

Third order also pays one extra model call on the first step. A multistep method's first step is first-order, and that single step otherwise caps the entire run at second order — measured: cold start converged at 4x per halving, seeded start at 7.7x toward the theoretical 8x.

---

## The HC3 integrator (1.11.0)

HC3 is HC2 with two additions. Both are free: one model call per step, like Euler.

**1. A corrector that costs nothing** (the UniC idea from UniPC, Zhao et al. 2023). HC2 has to *extrapolate* the denoiser across a step from past values. One step later the model has been evaluated at the step's end anyway, so the finished step can be redone by *interpolating* between known values - linear through the last two, quadratic through three:

```
x_n  <-  x_n  +  alpha_n * [ phi2(h) r_a  +  (2 phi3(h) - h phi2(h)) dd ]  -  (the correction HC2 applied)

    r_a = (D_n - D_{n-1}) / h        dd = (r_a - r_{n-1}) / (h + h_{n-1})
    phi2(h) = h - 1 + e^-h           phi3(h) = h^2/2 - h + 1 - e^-h
```

It is applied as a delta, so anything done to the latent in between (SABER, clamps) is kept, and it switches itself off after SDE noise, churn or a restart jump, where the latent did not arrive by that step. Measured order: 2.9-3.0 on both families (HC2: 2.0).

**2. Trust damping.** Extrapolation is what makes multistep methods accurate on a resolved trajectory and what makes them overshoot on an unresolved one - high CFG at few steps, where the guided denoiser swings between evaluations. The slope history tells the two apart:

```
rho   = |r_n - r_{n-1}| / (|r_n| + |r_{n-1}|)      (norms per image in the batch)
theta = 1 - rho          r_n  <-  theta * r_n
```

On a smooth trajectory consecutive slopes agree, rho is O(h) and HC3 keeps its order; where they disagree, theta goes to 0 and the step becomes DDIM, which is exact for a denoiser that is constant over the step. DPM-Solver and UniPC lower their order by step index ("lower order final"); HC3 decides per step and per image from what the model actually did. The trust per step is in the telemetry (`hc3_trust`).

Candidates that were measured and *not* adopted: a third-order predictor (worse at 16-25 calls), no limiter or a looser one (mixed), squared or linear-gain damping (worse at CFG 1), a stochastic HC3 (no better than `dpmpp_3m_sde`), and a Richardson correction of the final jump (better at 6-8 FM steps, worse above).

---

## Architecture

```
PHASE 1  (~55% FM / ~65% EDM of steps)
    Integrator chosen per step in auto mode, or pinned
    FM   ancestral SDE injection, gated to flat regions
    EDM  optional churn (Karras Alg. 2), SABER at very high sigma

PHASE 2  (~35% FM / ~22% EDM)
    Integrator per phase policy
    FM   SABER spatial fusion
    EDM  no SABER - mid-step blur shifts anatomy

PHASE 3  (remainder)
    HC2 in auto mode
    FM   final perceptual sharpen on the last step
    EDM  no sharpen
```

**Adaptive integrator order.** In `auto` mode, phase 1 picks per step from a curvature measure: the fractional change of the denoiser output over the previous step. Because it is dimensionless, one pair of thresholds is valid on both families — an earlier version divided by the sigma step, which made the same quantity read ~0.6 on EDM and ~17 on FM.

**Ancestral SDE split.** A step from sigma to sigma_next decomposes into a shorter deterministic step to sigma_down plus noise of standard deviation sigma_up, calibrated so the combined variance reproduces sigma_next's marginal exactly (Karras et al. 2022). The spatial gating on top — noise only into flat, low-detail regions — is this sampler's own texture-preservation heuristic, not part of that derivation.

**Soft clamp.** EDM only, bound tied to the noise level (`max(4*sigma, 10)`) rather than a constant. A constant bound was clipping ~39% of the tensor at high sigma — ordinary early noise, not divergence. Flow Matching gets no per-step clamp at all; both families keep a wide final guard against actual blowups, which widens with the output sigma so a latent handed on still noisy (SplitSigmas) is not clipped.

**Family detection.** Inside the sampler the family comes from the model (`isinstance(model_sampling, CONST)`, as in ComfyUI's own samplers), not from the schedule. Up to 1.9.0 it was `sigmas.max() > 5`, which sent EDM img2img below denoise ~0.6 down the Flow Matching path.

**Edge detection.** The LoG mask flags pixels whose local curvature exceeds the background level, estimated robustly from the median. A percentile cutoff was used before and was tautological — it marked a fixed 20% of every tensor as "edge" regardless of content, including at step 0 where the latent is still pure noise.

**Reproducibility.** SDE noise and EDM churn draw from one seeded generator. With `sde_seed = -1` the seed derives from the global RNG, which ComfyUI seeds from the workflow seed, so runs repeat from the seed widget alone.

---

## Credits

**Concept, prototype and direction** — [HVOSTOVSKY](https://github.com/HVOSTOVSKY). The phase-based sampler design, SDE noise masking and SABER stabilization are his.

**Production hardening (v1.1-v1.5.2)** — iterative audits and implementation by **Kimi** (Moonshot AI).

**Telemetry, correctness pass and HC2 (v1.6.0), live-telemetry fixes (v1.8.0), GPU A/B bench and second pass (v1.9.0), audit, test suite and exact-solution bench (v1.10.0), HC3 and the Auto node (v1.11.0), image A/B of 1.10-1.11 (v1.11.1)** — by **Claude** (Anthropic).

HC2's core follows the exponential-integrator line of work — Lu et al., *DPM-Solver++* (2022) and Zhao et al., *UniPC* (2023). The ancestral noise split follows Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (2022).
