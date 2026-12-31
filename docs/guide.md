**English** · [Русский](guide.ru.md) · [日本語](guide.ja.md) · [简体中文](guide.zh.md)

[DDRK Omega Sampler](../README.md) · [Node reference](reference.md) · [Benchmarks & tests](validation.md)

# User guide

## 1 · Install once

Use the Python environment that runs ComfyUI. DDRK uses its existing dependencies. Check `custom_nodes` for a previous installation first. Two copies can register the same names.

**[Download 1.13.0 · ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**

Extract the archive into `ComfyUI/custom_nodes/`. Check that `ddrk-omega-sampler/__init__.py` is directly inside that directory. Restart ComfyUI. Use one installation method per copy.

**Git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git ddrk-omega-sampler
```

Restart the server, refresh the browser and search for `DDRK Omega Auto`. For a Git update, run `git -C ddrk-omega-sampler pull --ff-only` from `custom_nodes`. Keep a copy of your workflow and record `git -C ddrk-omega-sampler rev-parse HEAD` before updating.

## 2 · Wire a working graph

Download a JSON from [examples](../example_workflows/) and drop it on the canvas. For a model with separate loaders, start from its working graph and replace just KSampler. Keep the matching text encoders, latent format, guidance and VAE.

```text
MODEL                     → Auto.model
CONDITIONING (+)          → Auto.positive
CONDITIONING (−)          → Auto.negative
LATENT                    → Auto.latent_image
Auto.latent               → VAE Decode.samples → Save Image
VAE                       → VAE Decode.vae
Auto.settings             → Preview Any
```

For a quick check use SDXL, an empty 1024 × 1024 latent, batch 1, fixed seed 5050 and `balanced`. At `steps=0`, `cfg=0` a standard SDXL should report EDM, 25 steps, CFG 6, HC3 and Karras. Change one setting at a time.

### [SDXL · Karras / Angle](../example_workflows/DDRK%20Omega%20-%20Compare%20Karras%20and%20Angle.json)

Choose a standard SDXL checkpoint. The two branches share the model, text, latent and HC3 sampler. Both use seed 5050, 25 steps and CFG 6. Compare `DDRK_Karras` with `DDRK_Angle` in the output folder. To try another seed, change it in both SamplerCustom nodes.

## 3 · Choose a budget

### New in 1.13.0 · Arc

Use **best / Arc detail** to finish a Balanced composition at the original resolution. Krea 2 keeps 4 Model steps and adds 6 Arc steps. CottonMoss keeps 6 Beta steps and adds 10 Arc steps. Both use HC3 in one pass.

Select a matching checkpoint with its original filename and no weight patches or LoRAs. Choose `model_type=auto / checkpoint`, `quality=best / Arc detail`, `steps=0`, `cfg=0` and `denoise=1`. Compare the three outputs using the same seed. The original Best remains available.

- [Krea 2 Anime UWU Turbo INT8](../example_workflows/DDRK%20Omega%20-%20Krea%202%20Best%20study.json) · `krea2AnimeUWUTurbo_turbo10Int8.safetensors` · CFG 1
- [CottonMoss Test Turbo](../example_workflows/DDRK%20Omega%20-%20CottonMoss%20Best%20study.json) · `CottonMoss_test_turbo.safetensors` · CFG 3

### Auto / Lite

| Mode | fast | balanced | best |
| --- | --- | --- | --- |
| Auto · EDM | ×0.6 | ×1 | ×1.5 |
| Auto · FM | ×0.6 | ×1 | ×1 + second pass¹ |
| Auto · turbo (CFG 1) | 4 | 6 | 8 |
| Lite · EDM | HC3 | Heun | RK4 |
| Lite · FM | HC2 | HC2 | HC2 + second pass |

¹ Auto scales the preset step count and uses HC3. The second pass applies only to ordinary FM images. Auto skips it on 5D video and turbo models. A positive value overrides each automatic field independently. Use the LoRA author’s settings for distilled models.

Lite takes explicit steps and CFG. On FM, reduce steps for speed. Start with `neutral`. `sharp` adds 0.12 sharpening on FM only. `smooth` uses 0.10 SABER fusion and may flatten contrast.

### Two explicit Auto recipes

Choose these in `model_type` only for the corresponding checkpoint. Both ignore `quality` and run one pass. The class alone cannot identify a distilled model.

- `MOSS Image / short run` · HC3 · 10 steps · CFG 2.5 · `ddrk_beta_tail`
- `Qwen Image 2.1 Turbo` · Euler · 8 steps · CFG 1 · `ddrk_qwen21_turbo` · `denoise=1`

The short MOSS recipe is an experiment for accelerated models. For [MOSS Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) the published recipe uses 50 steps and CFG 3.

## 4 · Edit an image

`Load Image → VAE Encode → Set Latent Noise Mask → Unified KSampler → VAE Decode`

Connect the mask to Set Latent Noise Mask. White redraws, black protects. Start at `denoise=0.35` and `refine_scale=1`. Raise denoise to allow larger changes. For whole-image img2img omit the mask node. For exact original pixels outside a mask, composite over the original after decoding. VAE reconstruction can change pixels.

Since 1.12.0, a completed pass ending at σ = 0 restores latent cells where the prepared static mask is exactly zero. Fractional cells retain the sampler result. Dynamic mask hooks and intermediate stops bypass restoration.

## 5 · Troubleshooting

| Symptom | First check |
| --- | --- |
| Missing node | Check the first import error in the server log and the Python environment. |
| Noise or washed-out image | Check model type, LoRA, VAE and embedded guidance. Try native resolution and neutral settings. |
| Out of memory | Batch 1, balanced, refine_scale 1. A 1.33× pass processes about 1.77× the area. |
| Unexpected solver | Inspect debug_mode and the console for overrides at low step counts. |
