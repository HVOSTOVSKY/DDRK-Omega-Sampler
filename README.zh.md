![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · [Русский](README.ru.md) · [日本語](README.ja.md) · **简体中文**　　[![Tests](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml/badge.svg?branch=ddrk_omega)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml)

**[下载 1.13.0](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**　·　[使用指南](docs/guide.zh.md)　·　[节点参考](docs/reference.zh.md)　·　[图片对比](docs/validation.zh.md)

**DDRK Omega 是一套适用于 ComfyUI 的采样节点。** 在 SDXL 和 FLUX 之间切换时，你是否也得重新查一遍步数、CFG 和噪声调度？DDRK 可以根据模型选择一组初始参数，并显示实际采用的设置。

DDRK 支持 **Flow Matching** 和 **EDM**。试用新模型时，先用 **Auto** 生成一张图。满意后可以沿用这组参数，也可以切换到 **Unified KSampler**，手动调整求解器、按蒙版局部重绘，或在更高分辨率下进行二次采样。

## 1.13.0 新功能 · Arc

**best / Arc detail** 保留 Balanced 的前半段，在原分辨率下细化画面。Krea 2 先走 4 步 Model，再走 6 步 Arc。CottonMoss 先走 6 步 Beta，再走 10 步 Arc。两者均使用 HC3，单次采样完成。

[SDXL 四组对比工作流](example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [公式与结果](RESEARCH.md#arc-research-build)

**Auto 工作流** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Auto.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Auto.json)

原始网格选择 `auto / checkpoint`，混合网格选择 `auto / checkpoint + Arc`。将步数和 CFG 设为 0 即可使用预设。

**比较三种 Auto 输出** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Best.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Best.json)

使用支持的检查点，保留原始文件名，不加载权重补丁或 LoRA。选择 `model_type=auto / checkpoint`、`quality=best / Arc detail`、`steps=0`、`cfg=0` 和 `denoise=1`。在同一种子下比较三张图片。原版 Best 仍然可用。

## 首次运行

1. 将 [ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip) 解压到 `ComfyUI/custom_nodes/`，然后重启 ComfyUI。
2. 在 ComfyUI 中打开 [Auto 工作流](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json)，选择标准 SDXL 检查点。
3. 保持 `steps` 和 `cfg` 为 **0**，运行后查看 **Preview Any**。

[![SDXL → DDRK Omega Auto → VAE Decode + Preview Any](docs/brand/auto.svg)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json)

用 [Karras 和 Angle 对比工作流](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Compare.json) 查看调度差异。两路均使用 HC3、种子 5050、25 步和 CFG 6。

<details>
<summary>安装与更新</summary>

通过 Git 安装时，从 ComfyUI 目录运行以下命令。请勿同时安装 ZIP 版。

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

使用 `git -C custom_nodes/ddrk-omega-sampler pull --ff-only` 更新此副本。重启 ComfyUI 并搜索 **DDRK Omega Auto**。

</details>

## 其他预设与蒙版编辑

新模式需手动选择。已保存工作流的调度方案保持不变。

| 用途 | 起点 |
| --- | --- |
| 加速版 MOSS | Auto → `MOSS Image / short run` · HC3 · 10 步 · CFG 2.5 |
| Qwen Image 2.1 Turbo | Auto → `Qwen Image 2.1 Turbo` · Euler · 8 步 · CFG 1 · 完整去噪 |
| Flow Matching · Tail / Sqrt | 保留 beta 前段或重新分配全部步数 |
| EDM · Angle | 在自己的模型上与 Karras 对比 |
| Inpainting | 最终 σ = 0 时恢复静态蒙版为零处的潜空间单元。 |

## 采样器如何影响画面？

采样器决定了从噪声逐步生成图像的过程。同样是 10 步，分配方式不同，发丝的细节甚至整个构图都可能发生变化。DDRK 的 **HC3** 根据模型之前的预测修正下一步，在预测趋势不一致时减弱修正。通常每步只需调用一次模型。

**[Auto · 文生图](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · 进阶工作流](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

<details>
<summary>如何选择节点？</summary>

| 节点 | 用途 |
| --- | --- |
| Auto | 试用新模型 |
| Lite | 指定步数、CFG 和风格 |
| Unified KSampler | 精细调整和记录每步数据 |
| Sampler + Scheduler | 接入 SamplerCustom |
| Smart Config | 检查模型识别结果 |
| Flux Conditioning | 调整词元权重 |

</details>

<details>
<summary>使用 Turbo 或 Lightning LoRA？</summary>

把 `model_type` 设为 `turbo / lightning / few-step`。Auto 按模型类判断，可能识别不到外接的 LoRA。步数和 CFG 填正数即可覆盖自动值。

</details>

---

[MIT](LICENSE) · [更新记录](CHANGELOG.md) · [研究与致谢](RESEARCH.md) · [Issues](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)
