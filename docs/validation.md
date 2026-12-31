**English** · [Русский](validation.ru.md) · [日本語](validation.ja.md) · [简体中文](validation.zh.md)

[DDRK Omega Sampler](../README.md) · [User guide](guide.md) · [Node reference](reference.md)

# Benchmarks & tests

## New in 1.13.0 · Arc

The study used two prompts on two checkpoints without LoRAs, with seeds 52193 and 80412 at 768 × 1024. At the same call count as Best, Arc detail reduced mean RGB distance to Balanced from 28.20 to 7.04 on a 0–255 scale. This measures similarity. The experiment did not rank image quality.

[Measurements](benchmarks/arc-detail-clean.csv) · [Method and limitations](../RESEARCH.md#best-with-an-arc-tail)

## Reading the image comparisons

The [1.11.1 data](../abresult/results.csv) comes from the Elysium benchmark on an RTX 2070 8 GB. Within each series the prompt, seed and resolution stayed fixed. Lower RMSE means closer to a specific high-compute rendering. It cannot tell you whether a face looks right. Inspect the sheets alongside the numbers.

The FM reference uses HC2 at four times the steps. The EDM reference uses RK4 at the same step count, with four evaluations per full step.

| Model | CFG | Steps | Variant | RMSE · 5050 | RMSE · 505050 |
| --- | --- | --- | --- | --- | --- |
| Anima | 4 | 25 | HC3 | 0.114 | 0.202 |
| Anima | 4 | 25 | HC3 + ddrk_model_beta | **0.075** | **0.091** |
| Anima | 4 | 25 | HC3 + sigma_adapt 0.10 | 0.193 | 0.304 |
| Krea 2 | 1 | 12 | HC3 | 0.205 | **0.085** |
| Krea 2 | 1 | 12 | HC3 + ddrk_model_beta | **0.187** | 0.103 |
| Illustrious | 5 | 20 | Euler | 0.140 | 0.172 |
| Illustrious | 5 | 20 | HC3 | **0.099** | **0.167** |

On Anima, beta helped on both seeds. Krea 2 split the result. On Illustrious HC3 outperformed Euler on this metric. Qwen Image ran with one seed and no reference. These samples do not establish a universal ranking or video quality.

<details>
<summary>Anima · CFG 4 · 832 × 1216</summary>

![Anima · CFG 4 · 832 × 1216](../abresult/02_anima_beta_schedule_s5050.jpg)

</details>

<details>
<summary>Krea 2 · CFG 1 · 1024 × 1024</summary>

![Krea 2 · CFG 1 · 1024 × 1024](../abresult/05_krea_cfg1_s505050.jpg)

</details>

<details>
<summary>Illustrious · CFG 5 · 832 × 1216</summary>

![Illustrious · CFG 5 · 832 × 1216](../abresult/04_illustrious_equal_calls_s5050.jpg)

</details>

## EDM · numerical comparison

![Angle · HC3 < HC2 < Heun · RMSE](brand/edm.svg)

*Synthetic ODEs with Angle. Each point is the median error over 12 runs at a fixed call budget. The vertical axis is logarithmic.*

We used three held-out Gaussian mixture problems, CFG 1, 4, 6 and 8, and budgets of 15, 19, 25 and 39 denoiser calls. Each pair starts from the same noise and uses the same RK4 reference (2,000 steps in float64). Heun uses two calls per step except for its final Euler step. HC2 and HC3 use one. The table reports the median of the 48 pairwise percentage changes in RMSE. Negative values mean less error.

| Candidate | Baseline | Lower RMSE | Median change |
| --- | --- | ---: | ---: |
| HC3 · Angle | HC3 · Karras | 48/48 | −49.54% |
| HC2 · Angle | HC2 · Karras | 45/48 | −42.00% |
| HC3 · Angle | Heun · Karras | 48/48 | −94.64% |
| HC3 · Angle | Heun · Angle | 48/48 | −88.51% |
| HC2 · Angle | Heun · Karras | 48/48 | −80.43% |
| HC2 · Angle | Heun · Angle | 48/48 | −65.35% |

The tests measure ODE integration error. They do not predict image quality on a checkpoint. The original image results above remain unchanged.

Heun here is ComfyUI’s built-in sampler. The CSV also includes DDRK’s Heun with its safety clamps as a separate control (`ddrk_heun`).

**Same number of steps.** With Angle on both sides at 8, 10, 13 and 20 steps, HC3 had lower error than Heun in 33/48 pairs (median −26.97%). HC2 did so in 11/48 (median +69.65%). At CFG 8, HC3 won only 4/12. Heun used 15 to 39 evaluations, compared with 8 to 20 for HC2 and HC3.

[Equal calls](benchmarks/edm-angle-calls.csv) · [Equal steps](benchmarks/edm-angle-steps.csv) · [Script](../tests/bench_edm.py)

## Short Flow Matching runs

On an accelerated MOSS checkpoint we rendered six paired cases at 640 × 768 (two adapters, three prompts each, fixed seed per case, adapter weight 1, HC3, CFG 2.5). Each case used beta, Tail and Sqrt at 10 steps, plus beta at 24 steps as a comparison. We measured RGB RMSE on a 0–1 scale.

- Compared with 10-step beta, Tail had lower RGB RMSE than Sqrt in 5/6 cases. The median relative reduction in this distance was 48.84%.
- Compared with 24-step beta, Tail came closer than 10-step beta in 3/6 cases and Sqrt in 2/6. Median error changes were +2.62% and +32.34% respectively.

The longer run is one possible rendering. These metrics also respond to changes in pose and framing. Keep beta as the starting point. Try Tail for a variation with the same early steps.

**MOSS at 1152 × 1536.** In a second test we used 12 steps, CFG 3, HC3 and sharpness 0.12 on the same six cases. We compared model beta directly with Tail, keeping all other settings fixed. The first eight intervals matched exactly. On five pairs the mean absolute difference per RGB channel was 0.85–1.10 on a 0–255 scale. On the sixth it reached 8.86. Neither schedule had a consistent visual advantage. The 24-step run above is not a target for this accelerated model.

**Qwen Image 2.1 Turbo.** On two prompts at 1024 × 1024, 8 steps, CFG 1, Q4 and no LoRA, switching HC3 from the model schedule to the fixed Turbo schedule produced a larger difference (RGB RMSE 0.122 and 0.205 on a 0–1 scale) than switching from HC3 to Euler on the same Turbo schedule (0.059 and 0.073). Two cases do not establish a solver ranking.

## HC2 → HC3

HC2 estimates the next correction from past denoiser outputs and limits the slope. HC3 reuses the next evaluation to correct the previous step. When consecutive slopes disagree it dampens extrapolation per image. Noise jumps invalidate the correction history. Inspect `hc3_trust` in the log.

```text
rho = ‖r[n] − r[n−1]‖ / (‖r[n]‖ + ‖r[n−1]‖)
trust = 1 − rho
```

[HC2](../RESEARCH.md#the-hc2-integrator) · [HC3](../RESEARCH.md#the-hc3-integrator-1110) · [Derivations and credits · EN](../RESEARCH.md)

## Reproduce and diagnose

Save the workflow, model revision, LoRA weights, seed, dimensions and batch. Disable random effects and refinement. Use Unified with `smart_defaults=false`, `auto_optimize=false`, `debug_mode=true`. Change one option, then compare total model calls, time, detail and artifacts on several seeds.

Run from the repository root with ComfyUI’s Python environment on CPU.

```bash
python -m pip install pytest
export COMFYUI_PATH=/path/to/ComfyUI
python -m pytest -q -rs
python tests/bench_analytic.py
python tests/bench_edm.py > calls.csv
python tests/bench_edm.py --equal-steps > steps.csv
```

If tests skip, check COMFYUI_PATH. The analytic benchmark measures solver error against a known solution. Tiny SD 1.5 and FLUX use random weights to exercise real ComfyUI paths. For inpainting, the FLUX regression checks that the selected area changes while protected latent drift stays below 1e−5.

Review logs for private data before sharing. Include settings, a stack trace or paired images in your [bug report](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues).
