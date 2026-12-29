**English** · [Русский](validation.ru.md) · [日本語](validation.ja.md) · [简体中文](validation.zh.md)

[DDRK Omega Sampler](../README.md) · [User guide](guide.md) · [Node reference](reference.md)

# Benchmarks & tests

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
```

If tests skip, check COMFYUI_PATH. The analytic benchmark measures solver error against a known solution. Tiny SD 1.5 and FLUX use random weights to exercise real ComfyUI paths. For inpainting, the FLUX regression checks that the selected area changes while protected latent drift stays below 1e−5.

Review logs for private data before sharing. Include settings, a stack trace or paired images in your [bug report](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues).
