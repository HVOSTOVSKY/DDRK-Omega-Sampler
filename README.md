![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

**English** · [Русский](README.ru.md) · [日本語](README.ja.md) · [简体中文](README.zh.md)

# DDRK Omega Sampler

**DDRK Omega is a set of sampler nodes for ComfyUI.** If you switch between models like SDXL and FLUX, you’ve probably had to look up the right step count, CFG and noise schedule again. DDRK can make that first choice for you and show exactly what it picked.

It supports both **Flow Matching** and **EDM**. Start with **Auto** to try a checkpoint. Once you like a result, you can keep those settings or move to **Unified KSampler** to tune the solver, edit a masked region or add a second pass at a higher resolution.

## What changes in the image?

The sampler decides how to move from noise to an image. With a limited number of steps, spending more of them on fine details can also change the composition. DDRK’s **HC3** uses previous model predictions to estimate the next step and backs off when they disagree. It normally takes one model evaluation per step.

Curious what that looks like? [Compare images made with the same seed](docs/validation.md), [wire your first graph](docs/guide.md) or [look up a specific control](docs/reference.md).

**[Auto · text to image](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · advanced graph](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

## First run

1. Install DDRK below and open the Auto workflow in ComfyUI. Select your local checkpoint.
2. Leave `steps` and `cfg` at **0**. Connect `settings` to **Preview Any**.
3. Queue the graph. Check the family, steps, CFG and schedule before changing anything.

<details>
<summary>Install or update</summary>

From the ComfyUI directory, run once

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

Update this clone with `git -C custom_nodes/ddrk-omega-sampler pull --ff-only`. Restart ComfyUI and search for **DDRK Omega Auto**.

</details>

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
