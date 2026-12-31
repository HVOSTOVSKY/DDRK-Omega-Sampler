[English](guide.md) · [Русский](guide.ru.md) · [日本語](guide.ja.md) · **简体中文**

[DDRK Omega Sampler](../README.zh.md) · [节点参考](reference.zh.md) · [对比与测试](validation.zh.md)

# 使用指南

## 1 · 安装

使用 ComfyUI 自带的 Python 环境和依赖。先检查 `custom_nodes`，若已安装则按原方式更新。两份插件可能注册相同名称。

**[下载 1.13.0 · ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**

解压到 `ComfyUI/custom_nodes/`，确认文件路径为 `custom_nodes/ddrk-omega-sampler/__init__.py`，然后重启 ComfyUI。若之前用 Git 安装，请直接更新原有副本。

**Git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git ddrk-omega-sampler
```

重启服务并刷新页面，搜索 `DDRK Omega Auto`。更新前先保存工作流，在 `custom_nodes` 下执行 `git -C ddrk-omega-sampler rev-parse HEAD` 记录版本，再执行 `git -C ddrk-omega-sampler pull --ff-only`。

## 2 · 连接工作流

将[示例](../example_workflows/)中的 JSON 拖到画布。若模型需要分开加载，请在已验证的工作流里只替换 KSampler，保留配套的文本编码器、潜空间格式、引导设置和 VAE。

```text
MODEL                     → Auto.model
CONDITIONING (+)          → Auto.positive
CONDITIONING (−)          → Auto.negative
LATENT                    → Auto.latent_image
Auto.latent               → VAE Decode.samples → Save Image
VAE                       → VAE Decode.vae
Auto.settings             → Preview Any
```

建议用标准 SDXL、1024 × 1024 空潜变量、批量 1、固定种子 5050 和 `balanced` 试跑。`steps=0` 和 `cfg=0` 时应显示 EDM、25 步、CFG 6、HC3 和 Karras。每次只改一个参数。

### [SDXL · Karras / Angle](../example_workflows/DDRK%20Omega%20-%20Compare%20Karras%20and%20Angle.json)

选择标准 SDXL。两路共用模型、文本、潜空间输入和 HC3 采样器，均使用种子 5050、25 步和 CFG 6。比较输出目录里的 `DDRK_Karras` 和 `DDRK_Angle`。换种子时请同时修改两个 SamplerCustom 节点。

## 3 · 计算量与细节

### 1.13.0 新功能 · Arc

**best / Arc detail** 保留 Balanced 的前半段，在原分辨率下细化画面。Krea 2 先走 4 步 Model，再走 6 步 Arc。CottonMoss 先走 6 步 Beta，再走 10 步 Arc。两者均使用 HC3，单次采样完成。

使用支持的检查点，保留原始文件名，不加载权重补丁或 LoRA。选择 `model_type=auto / checkpoint`、`quality=best / Arc detail`、`steps=0`、`cfg=0` 和 `denoise=1`。在同一种子下比较三张图片。原版 Best 仍然可用。

- [Krea 2 Anime UWU Turbo INT8](../example_workflows/DDRK%20Omega%20-%20Krea%202%20Best%20study.json) · `krea2AnimeUWUTurbo_turbo10Int8.safetensors` · CFG 1
- [CottonMoss Test Turbo](../example_workflows/DDRK%20Omega%20-%20CottonMoss%20Best%20study.json) · `CottonMoss_test_turbo.safetensors` · CFG 3

### Auto / Lite

| 模式 | fast | balanced | best |
| --- | --- | --- | --- |
| Auto · EDM | ×0.6 | ×1 | ×1.5 |
| Auto · FM | ×0.6 | ×1 | ×1 + 二次采样¹ |
| Auto · turbo (CFG 1) | 4 | 6 | 8 |
| Lite · EDM | HC3 | Heun | RK4 |
| Lite · FM | HC2 | HC2 | HC2 + 二次采样 |

¹ Auto 的倍率作用于预设步数，积分器为 HC3。仅普通 FM 图片会自动二次采样，五维视频和 turbo 模式会跳过。步数和 CFG 可分别填正数覆盖。加速 LoRA 请参考作者的建议。

Lite 手动设置步数和 CFG。FM 要提速可减少步数。先试 `neutral`，`sharp` 仅对 FM 加入 0.12 的锐化，`smooth` 启用 0.10 的 SABER 融合，可能降低对比度。

### Auto 中可手动选择的两种方案

仅在对应检查点的 `model_type` 中选择。两种方案均忽略 `quality` 并只执行一轮。仅凭模型类无法判断是否经过蒸馏。

- `MOSS Image / short run` · HC3 · 10 步 · CFG 2.5 · `ddrk_beta_tail`
- `Qwen Image 2.1 Turbo` · Euler · 8 步 · CFG 1 · `ddrk_qwen21_turbo` · `denoise=1`

MOSS 短流程用于加速模型实验。[MOSS Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 公布的设置为 50 步、CFG 3。

## 4 · 局部重绘

`Load Image → VAE Encode → Set Latent Noise Mask → Unified KSampler → VAE Decode`

将蒙版接入 Set Latent Noise Mask。白色重绘，黑色保留。先用 `denoise=0.35` 和 `refine_scale=1`，提高 denoise 可加大变化。整图图生图可跳过蒙版节点。VAE 重建可能改变像素，若要精确保留背景，请解码后按蒙版合成到原图。

从 1.12.0 起，在 σ = 0 结束时恢复处理后静态蒙版恰为零的潜空间单元。羽化边缘保留采样结果。动态蒙版钩子和中途停止会跳过恢复。

## 5 · 排查问题

| 现象 | 优先检查 |
| --- | --- |
| 找不到节点 | 检查服务日志中首个导入错误和 Python 环境。 |
| 噪点或褪色 | 检查模型类型、LoRA、VAE 和内置引导，尝试原生分辨率和 neutral。 |
| 显存不足 | 批量 1、balanced、refine_scale 1。放大 1.33 倍后面积约为原来的 1.77 倍。 |
| 积分器变化 | 查看 debug_mode 和控制台中的低步数替换提示。 |
