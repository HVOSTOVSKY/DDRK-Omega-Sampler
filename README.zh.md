![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · [Русский](README.ru.md) · [日本語](README.ja.md) · **简体中文**

# DDRK Omega Sampler

**DDRK Omega 是一套适用于 ComfyUI 的采样节点。** 在 SDXL 和 FLUX 之间切换时，你是否也得重新查一遍步数、CFG 和噪声调度？DDRK 可以根据模型选择一组初始参数，并显示实际采用的设置。

DDRK 支持 **Flow Matching** 和 **EDM**。试用新模型时，先用 **Auto** 生成一张图。满意后可以沿用这组参数，也可以切换到 **Unified KSampler**，手动调整求解器、按蒙版局部重绘，或在更高分辨率下进行二次采样。

## 采样器如何影响画面？

采样器决定了从噪声逐步生成图像的过程。同样是 10 步，分配方式不同，发丝的细节甚至整个构图都可能发生变化。DDRK 的 **HC3** 根据模型之前的预测修正下一步，在预测趋势不一致时减弱修正。通常每步只需调用一次模型。

想看看实际效果，可以先看[相同种子的图片对比](docs/validation.zh.md)。更多细节请参考[工作流连接指南](docs/guide.zh.md)和[参数手册](docs/reference.zh.md)。

**[Auto · 文生图](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · 进阶工作流](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

## 首次运行

1. 按下方说明安装 DDRK，在 ComfyUI 打开 Auto 工作流并选择本地检查点。
2. 将 `steps` 和 `cfg` 保持为 **0**，把 `settings` 接到 **Preview Any**。
3. 运行工作流，确认模型类型、步数、CFG 和调度方案。

<details>
<summary>安装与更新</summary>

首次安装时在 ComfyUI 根目录执行以下命令。

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

使用 `git -C custom_nodes/ddrk-omega-sampler pull --ff-only` 更新此副本。重启 ComfyUI 并搜索 **DDRK Omega Auto**。

</details>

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
