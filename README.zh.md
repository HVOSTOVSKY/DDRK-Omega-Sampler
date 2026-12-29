![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · [Русский](README.ru.md) · [日本語](README.ja.md) · **简体中文**

[使用指南](docs/guide.zh.md) · [节点参考](docs/reference.zh.md) · [对比与测试](docs/validation.zh.md)

# DDRK Omega Sampler

适用于 **Flow Matching** 和 **EDM** 的 ComfyUI 采样器。切换检查点时可保留采样节点和连线。每次运行都能查看 Auto 选择的参数。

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
