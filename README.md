![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

**English** · [Русский](README.ru.md) · [日本語](README.ja.md) · [简体中文](README.zh.md)　　[![Tests](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml/badge.svg?branch=ddrk_omega)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml)

**[Download 1.13.0](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**　·　[User guide](docs/guide.md)　·　[Node reference](docs/reference.md)　·　[Image comparisons](docs/validation.md)

**DDRK Omega is a set of sampler nodes for ComfyUI.** If you switch between models like SDXL and FLUX, you’ve probably had to look up the right step count, CFG and noise schedule again. DDRK can make that first choice for you and show exactly what it picked.

It supports both **Flow Matching** and **EDM**. Start with **Auto** to try a checkpoint. Once you like a result, you can keep those settings or move to **Unified KSampler** to tune the solver, edit a masked region or add a second pass at a higher resolution.

## New in 1.13.0 · Arc

Use **best / Arc detail** to finish a Balanced composition at the original resolution. Krea 2 keeps 4 Model steps and adds 6 Arc steps. CottonMoss keeps 6 Beta steps and adds 10 Arc steps. Both use HC3 in one pass.

[Four-way SDXL workflow](example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [Math and results](RESEARCH.md#arc-research-build)

**Auto workflows** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Auto.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Auto.json)

Choose `auto / checkpoint` for the baseline or `auto / checkpoint + Arc` for the hybrid. Keep steps and CFG at zero to use the profile.

**Compare three Auto outputs** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Best.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Best.json)

Select a matching checkpoint with its original filename and no weight patches or LoRAs. Choose `model_type=auto / checkpoint`, `quality=best / Arc detail`, `steps=0`, `cfg=0` and `denoise=1`. Compare the three outputs using the same seed. The original Best remains available.

## First run

1. Extract the [ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip) into `ComfyUI/custom_nodes/` and restart ComfyUI.
2. Open [DDRK-Auto.json](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json) in ComfyUI and choose a standard SDXL checkpoint.
3. Keep `steps` and `cfg` at **0**. Run once and look at **Preview Any**.

[![SDXL → DDRK Omega Auto → VAE Decode + Preview Any](docs/brand/auto.svg)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json)

Want to see what a schedule changes? Try the [Karras vs Angle workflow](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Compare.json). Both branches use HC3, seed 5050, 25 steps and CFG 6.

<details>
<summary>Install or update</summary>

For a Git installation, run this from the ComfyUI directory. If you already installed the ZIP, keep only one copy.

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

Update this clone with `git -C custom_nodes/ddrk-omega-sampler pull --ff-only`. Restart ComfyUI and search for **DDRK Omega Auto**.

</details>

## More presets and masked edits

These presets are opt-in. Saved workflows keep their schedules.

| Use case | Where to start |
| --- | --- |
| Accelerated MOSS | Auto → `MOSS Image / short run` · HC3 · 10 steps · CFG 2.5 |
| Qwen Image 2.1 Turbo | Auto → `Qwen Image 2.1 Turbo` · Euler · 8 steps · CFG 1 · full denoise |
| Flow Matching · Tail / Sqrt | Keep early beta steps or redistribute the entire run |
| EDM · Angle | Compare against Karras on your own checkpoint |
| Inpainting | At final σ = 0 the sampler restores latent cells where the static mask is zero. |

## What changes in the image?

The sampler decides how to move from noise to an image. With a limited number of steps, spending more of them on fine details can also change the composition. DDRK’s **HC3** uses previous model predictions to estimate the next step and backs off when they disagree. It normally takes one model evaluation per step.

**[Auto · text to image](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · advanced graph](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

<details>
<summary>Which node should I use?</summary>

| Node | Use case |
| --- | --- |
| Auto | Try a new model |
| Lite | Set steps, CFG and a look |
| Unified KSampler | Tune or log each step |
| Sampler + Scheduler | Supply SamplerCustom |
| Smart Config | Inspect model detection |
| Flux Conditioning | Adjust token weights |

</details>

<details>
<summary>Using a Turbo or Lightning LoRA?</summary>

Set `model_type` to `turbo / lightning / few-step`. Auto sees the model class and can miss an attached LoRA. Positive step and CFG values override its estimates.

</details>

---

[MIT](LICENSE) · [Changelog](CHANGELOG.md) · [Research & credits](RESEARCH.md) · [Issues](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)
