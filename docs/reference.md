**English** · [Русский](reference.ru.md) · [日本語](reference.ja.md) · [简体中文](reference.zh.md)

[DDRK Omega Sampler](../README.md) · [User guide](guide.md) · [Benchmarks & tests](validation.md)

# Node reference

## Nodes and ports

The first three nodes share `model`, `positive`, `negative`, `latent_image` and return a new `LATENT`. Names match the ComfyUI interface. Values in the parameter tables are Unified defaults unless marked otherwise.

**DDRK Omega Auto (one-click)**<br>
Adds settings (STRING). quality and model_type determine the starting values. steps and cfg default to 0 here.

**DDRK Omega Lite**<br>
seed, steps, cfg, quality and character. Full denoise. Same solver as Unified.

**DDRK Omega Unified KSampler (advanced)**<br>
All-in-one solver, schedule, refinement and telemetry. Accepts noise_mask in the latent dictionary.

**DDRK Omega Sampler**<br>
SAMPLER → SamplerCustom.sampler. The downstream node supplies seed, CFG and conditioning.

**DDRK Omega Scheduler**<br>
MODEL → SIGMAS → SamplerCustom.sigmas. Use the same model on both branches.

**DDRK Omega Smart Config**<br>
model + latent_image → family, hint, guidance_embed and suggested solver controls. No denoising.

**DDRK Flux Conditioning**<br>
CONDITIONING → CONDITIONING. Place after the text encoder. Reset the controls before comparing changes.

## Sampling

| Field | Default | Effect |
| --- | --- | --- |
| `seed` | 0 | Fix for comparisons. Keep batch shape unchanged. |
| `steps` / `cfg` | 20 / 5 | Step budget and guidance strength. Embedded guidance can be separate. |
| `denoise` | 1.0 | Lower values use a later portion of the trajectory and retain more input structure. |
| `integrator` | hc3 | hc3, arc, hc2, euler, heun, rk4 or auto. See call costs below. |
| `smart_defaults` | false | Selects family-specific solver, schedule and effects. Leave off for manual control. |
| `auto_optimize` | true | Limits FM effects at low step counts. Disable for controlled comparisons. |

Euler, HC2 (order 2), HC3 and Arc normally use one model call per step. Heun uses up to two and RK4 up to four. At ≤6 steps only HC2, HC3 and Arc avoid the Euler rule. At 7–10 EDM steps RK4 becomes Heun. Check the actual call count in telemetry.

## Schedules

| Field | Default | Effect |
| --- | --- | --- |
| `scheduler_type` | `ddrk_auto` | Model schedule for FM, Karras for EDM. The Auto node has its own preset logic. |
| `flow_shift` / `auto_flow_shift` | 3 / false | Manual or size-based shift on custom FM schedules. Model schedules use the model’s shift. |
| `beta_a` / `beta_b` | 2 / 1 | Shape ddrk_beta only. |
| `warmup_steps` | 0 | Adjusts early linear FM steps when steps > 4. |

`ddrk_model` → ComfyUI `simple` · `ddrk_model_beta` → ComfyUI `beta` (0.6, 0.6)

Lite and regular Auto FM images switch to model beta at CFG ≥ 1.5. If the sigma table produces duplicate steps or a wrong length, check the console for a fallback. Auto uses the model schedule for turbo and FM video.

**FM** · `ddrk_flow_linear` (linear) · `ddrk_cosine` (cos) · `ddrk_beta` (a, b) · `ddrk_fewstep` (4–8) · `ddrk_flow_cosmos` (Cosmos)

**EDM** · `ddrk_edm_karras` (ρ = 7) · `ddrk_edm_simple` (exp) · `ddrk_edm_poly` (quadratic)

## Experimental schedules · 1.12.0

In Unified, leave `smart_defaults=false` and choose `scheduler_type`. Scheduler exposes the same choices for SamplerCustom. Existing Auto and Lite presets keep their schedules.

- `ddrk_beta_sqrt` · For discrete Flow Matching with a multiplicative shift above 1, replace the shift by its square root on the beta grid. More evaluations land at low noise. Composition may change.

- `ddrk_beta_tail` · Keep the first ⌈0.6 × steps⌉ beta intervals. Redistribute the remainder relative to the boundary using the fourth root of the shift. Both beta variants fall back to model beta on EDM, logarithmic shifts and shifts ≤ 1.

- `ddrk_edm_angle` · EDM only. Geometric mean of Karras (ρ = 7) and a grid uniform in atan(σ / 0.5). Preserves the endpoints. Tested on synthetic ODEs only.

- `ddrk_qwen21_turbo` · Use the eight [published sigmas](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json) plus terminal zero. Requires `steps=8`, `denoise=1` and `refine_scale=1`. Start with Euler and CFG 1.

## Compare three Auto outputs

Set `model_type=auto / checkpoint` and `quality=best / Arc detail`. Keep steps and CFG at 0 and denoise at 1. The graph shares one seed, both prompts and the input latent across Balanced, the new option and original Best.

With a matching checkpoint, `best / Arc detail` locks the first 4 of 8 Model steps for Krea 2 or the first 6 of 12 Beta steps for CottonMoss. It runs the remaining 6 or 10 steps on a local Arc grid. HC3 keeps its history. This single pass uses the same resolution and call count as the checkpoint profile's original Best. The independent Arc solver is unused.

In Unified or Scheduler choose `ddrk_model8_arc` (at least 8 steps) or `ddrk_beta12_arc` (at least 12). An explicit step count changes the total budget. Keep full denoise and disable refinement, smart defaults and sigma adaptation in Unified. Auto also accepts this quality with `auto` or `auto / checkpoint + Arc`, always taking the checkpoint profile's Balanced prefix. Use the plain checkpoint mode to compare all three budgets. Unmatched or patched weights produce an error for this quality.

## Arc experiment

Choose `auto / checkpoint` for the baseline or `auto / checkpoint + Arc` for the hybrid. Keep steps and CFG at zero to use the profile.

Use `ddrk_model_arc` to start with the model grid or `ddrk_beta_arc` to start with Beta. Both keep the first half of the full schedule, rounded down, and ease into Arc. They require Flow Matching. Below four steps they keep the original grid. Partial denoising takes the end of the full schedule and may skip the shared start.

**Auto** checks the architecture and loader filename for a match without weight patches. Krea 2 Anime UWU Turbo INT8 uses Model, CFG 1 and 6 / 8 / 10 calls for fast / balanced / best. CottonMoss Test Turbo uses Beta, CFG 3 and 10 / 12 / 16 calls. The Arc option changes the tail. Both use HC3 in one pass at the requested size. Check `settings` to see the decision. Unknown filenames fall back to generic Auto in the baseline mode. The hybrid requires a match. The name check does not authenticate weights.

Keep `smart_defaults=false`. Test the `ddrk_arc` grid with `hc3` first, then try `arc` on the same grid. The multi-scale angular grid ignores flow shift and can alter composition. The solver limits prediction separately in each latent cell. It uses one model call per step. Both options support FM and EDM. Keep fixed turbo schedules intact. Auto and Lite are unchanged.

[Four-way SDXL workflow](../example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [Math and results](../RESEARCH.md#arc-research-build)

## Corrections and history

| Field | Default | Effect |
| --- | --- | --- |
| `hc2_max_order` | 2 | HC2 order 3 needs history and an extra startup evaluation. |
| `limiter_kappa` | 1 | Limits the slope correction. Try 0.5–0.7 for clipped highlights. |
| `hc2_space` | ve | flow changes the FM parameterization. No effect on EDM. |
| `hc2_corrector` | 0 | Extra evaluation above a correction threshold. Zero disables it. |
| `hc2_free_corrector` | false | Revises the last step using the next evaluation. |
| `sigma_adapt` | 0 | Redistributes intermediate noise levels. Leave off for the measured presets. |
| `momentum_beta` | 0 | Extrapolates previous slopes on Euler steps only. |

## Noise and restarts

| Field | Default | Effect |
| --- | --- | --- |
| `sde_strength` / `sde_seed` | 0 / −1 | FM ancestral noise. Give it a fixed seed to isolate it. Batch shape affects draws. |
| `s_churn` / `s_noise` | 0 / 1 | EDM churn and noise multiplier. Zero churn disables it. |
| `s_tmin` / `s_tmax` | 0 / 999999 | Sigma interval for churn. |
| `restart_repeats` / `restart_steps` | 0 / 3 | Number of noise jumps and steps per repeat. Try with SDE off. |
| `restart_t_min` / `restart_t_max` | 0.10 / 0.35 | Lower and upper fractions of maximum sigma. The schedule must reach the lower threshold before zero. |

## Texture and refinement

| Field | Default | Effect |
| --- | --- | --- |
| `sharpness` | 0 | Final sharpening on FM only. Check edges for halos. |
| `saber_fusion` / `content_aware` | 0 / true | SABER blending and edge gating. Zero fusion disables blending. |
| `saber_mode` | auto | image or video. Auto uses video for 5D latents with multiple frames. |
| `use_ema_saber` / `ema_decay` | true / 0.7 | Temporal averaging for video and its decay. |
| `dyn_thresh_percentile` | 1 | Clips late peaks without global renormalization. 1 disables clipping. |
| `latent_rescale` | 0 | Softens latent outliers per image. CFG stays unchanged. |
| `refine_scale` | 1 | Above 1, resize the latent and sample again. Lite FM best uses 1.33. |
| `refine_denoise` / `refine_steps` | 0.35 / 5 | Strength and steps on the larger canvas. Lite uses max(4, round(0.4 × steps)) on its second pass. |
| `debug_mode` / `debug_tag` | false / "" | Writes tagged JSON, CSV and summary to the ComfyUI output directory. |

## Flux Conditioning

| Field | Default | Effect |
| --- | --- | --- |
| `conditioning` | CONDITIONING | Encoded text with optional attention_mask. |
| `pad_attenuation` | 0 | Damp padding tokens only when an attention mask is available. |
| `active_gain` / `norm_equalize` | 1 / 0 | Scale active tokens and bring their norms closer to the mean. |
| `front_scale` / `mid_scale` / `end_scale` | 1 / 1 / 1 | Weight thirds of the active sequence by position. |
| `report` | true | Print token counts and norms to the console. |

[ddrk_omega/sampler.py](../ddrk_omega/sampler.py) · [Auto / Lite / Unified](../tests/test_nodes.py)
