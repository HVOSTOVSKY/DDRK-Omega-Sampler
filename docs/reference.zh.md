[English](reference.md) · [Русский](reference.ru.md) · [日本語](reference.ja.md) · **简体中文**<br>

[DDRK Omega Sampler](../README.zh.md) · [使用指南](guide.zh.md) · [对比与测试](validation.zh.md)

# 节点参考

## 节点与端口

前三个节点接收 `model`、`positive`、`negative`、`latent_image` 并输出新的 `LATENT`。名称与 ComfyUI 界面一致。表中默认值除特别注明外均为 Unified 的默认值。

**DDRK Omega Auto (one-click)**<br>
额外输出 settings (STRING)。quality 和 model_type 决定预设。此处 steps 和 cfg 默认为 0。

**DDRK Omega Lite**<br>
指定 seed、steps、cfg、quality 和 character。denoise 为 1，内部使用 Unified。

**DDRK Omega Unified KSampler (advanced)**<br>
集成求解器、调度、细化和日志。支持潜变量字典中的 noise_mask。

**DDRK Omega Sampler**<br>
SAMPLER → SamplerCustom.sampler。在后者设置种子、CFG 和条件。

**DDRK Omega Scheduler**<br>
MODEL → SIGMAS → SamplerCustom.sigmas。两条分支使用同一模型。

**DDRK Omega Smart Config**<br>
model + latent_image → family、hint、guidance_embed 和建议参数。不会执行采样。

**DDRK Flux Conditioning**<br>
CONDITIONING → CONDITIONING。接在文本编码器之后，从默认值开始比较。

## 采样

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `seed` | 0 | 对比时固定种子并保持批次形状。 |
| `steps` / `cfg` | 20 / 5 | 步数和引导强度。内置引导可能需要单独设置。 |
| `denoise` | 1.0 | 降低后使用轨迹后段，保留更多原始结构。 |
| `integrator` | hc3 | 可选 hc3、arc、hc2、euler、heun、rk4 或 auto。调用次数见下文。 |
| `smart_defaults` | false | 按模型类型选择积分器、调度与效果。手动调参时关闭。 |
| `auto_optimize` | true | 低步数时限制 FM 效果。控制变量测试时关闭。 |

Euler、二阶 HC2、HC3 和 Arc 通常每步调用模型一次，Heun 最多两次，RK4 最多四次。步数不超过 6 时，除 HC2、HC3 和 Arc 外均使用 Euler。EDM 在 7–10 步时会把 RK4 换成 Heun。实际调用次数以日志为准。

## 噪声调度

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `scheduler_type` | `ddrk_auto` | FM 使用模型调度，EDM 使用 Karras。Auto 节点另有预设规则。 |
| `flow_shift` / `auto_flow_shift` | 3 / false | 自定义 FM 调度采用手动或按分辨率计算的偏移。模型调度使用模型本身的偏移。 |
| `beta_a` / `beta_b` | 2 / 1 | 仅调整 ddrk_beta 的形状。 |
| `warmup_steps` | 0 | steps > 4 时微调线性 FM 的前几步。 |

`ddrk_model` → ComfyUI `simple` · `ddrk_model_beta` → ComfyUI `beta` (0.6, 0.6)

常规 FM 图片在 CFG ≥ 1.5 时，Lite 和 Auto 使用 model beta。若 σ 序列重复或长度有误，请在控制台查看回退信息。Auto 的 turbo 和 FM 视频使用模型调度。

**FM** · `ddrk_flow_linear` (线性) · `ddrk_cosine` (cos) · `ddrk_beta` (a, b) · `ddrk_fewstep` (4–8) · `ddrk_flow_cosmos` (Cosmos)

**EDM** · `ddrk_edm_karras` (ρ = 7) · `ddrk_edm_simple` (exp) · `ddrk_edm_poly` (二次曲线)

## 实验性调度 · 1.12.0

在 Unified 中保留 `smart_defaults=false` 并选择 `scheduler_type`。SamplerCustom 可通过 Scheduler 选择相同方案。原有 Auto 和 Lite 预设保持不变。

- `ddrk_beta_sqrt` · 对于偏移倍率大于 1 的离散 Flow Matching，将 beta 网格的偏移倍率替换为其平方根。低噪声区域的求值增多，构图可能变化。

- `ddrk_beta_tail` · 保留前 ⌈0.6 × steps⌉ 个 beta 区间，剩余部分相对于分界点按偏移倍率的四次方根重新分配。EDM、对数偏移或倍率 ≤ 1 时，两种变体均沿用模型 beta。

- `ddrk_edm_angle` · 仅适用于 EDM。取 Karras（ρ = 7）与 atan(σ / 0.5) 等间距网格的几何平均值。保留两端，仅做了数值验证。

- `ddrk_qwen21_turbo` · 采用 [Qwen 公布的八个噪声值](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json)并在末尾补零。要求 `steps=8`、`denoise=1`、`refine_scale=1`。建议从 Euler 和 CFG 1 开始。

## 比较三种 Auto 输出

选择 `model_type=auto / checkpoint` 和 `quality=best / Arc detail`。步数和 CFG 保持为 0，denoise 设为 1。Balanced、新模式和原始 Best 共用同一个种子、正负提示词和输入潜变量。

`best / Arc detail` 保留 Krea 2 的 8 步 Model 网格中的前 4 步，或 CottonMoss 的 12 步 Beta 网格中的前 6 步。从交接点起，剩下的 6 步或 10 步采用 Arc 网格。HC3 保留历史状态。单次采样的分辨率和调用次数与该预设的原始 Best 相同。

在 Unified 或 Scheduler 中选择 `ddrk_model8_arc`（至少 8 步）或 `ddrk_beta12_arc`（至少 12 步）。手动输入的步数是总预算。Unified 需要 denoise 为 1，并关闭二次采样、smart defaults 和自适应噪声调整。该质量选项在 `auto` 和 `auto / checkpoint + Arc` 下也会沿用对应检查点的 Balanced 起始步骤。无法匹配或权重带有补丁时会报错。

## Arc 实验

原始网格选择 `auto / checkpoint`，混合网格选择 `auto / checkpoint + Arc`。将步数和 CFG 设为 0 即可使用预设。

`ddrk_model_arc` 从模型网格开始，`ddrk_beta_arc` 从 Beta 开始。两者都保留前半段步数（向下取整），然后平滑过渡到 Arc。仅适用于 Flow Matching。少于四步时保留原始网格。denoise 小于 1 时只取完整网格的末段，可能会跳过相同的起始步骤。

**Auto** 检查模型架构、加载器文件名和权重补丁状态。匹配且无补丁时，Krea 2 Anime UWU Turbo INT8 使用 Model、CFG 1，fast / balanced / best 分别调用 6 / 8 / 10 次。CottonMoss Test Turbo 使用 Beta、CFG 3，分别调用 10 / 12 / 16 次。二者都使用 HC3，单次采样并保持原分辨率。Arc 选项改变后半段。`settings` 显示选择结果。无法匹配时基础模式回退到通用 Auto，混合模式停止。文件名无法验证权重内容。

保持 `smart_defaults=false`。先用 `hc3` 测试 `ddrk_arc`，再在同一网格上切换到 `arc`。多尺度角度网格忽略 flow shift，可能会改变构图。求解器对潜空间的每个元素单独限制校正幅度，每步调用模型一次。两项均支持 FM 和 EDM。请保留 Turbo 的专用固定调度。Auto 和 Lite 保持原设置。

[SDXL 四组对比工作流](../example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [公式与结果](../RESEARCH.md#arc-research-build)

## 校正与历史

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `hc2_max_order` | 2 | 三阶 HC2 需要历史记录和额外启动求值。 |
| `limiter_kappa` | 1 | 限制斜率修正。高光溢出时尝试 0.5–0.7。 |
| `hc2_space` | ve | flow 改变 FM 参数化，对 EDM 无影响。 |
| `hc2_corrector` | 0 | 超过校正阈值后额外求值，0 关闭。 |
| `hc2_free_corrector` | false | 用下一次求值修正上一步。 |
| `sigma_adapt` | 0 | 重新分配中间噪声水平。已验证预设中关闭。 |
| `momentum_beta` | 0 | 仅在 Euler 步外推之前的斜率。 |

## 噪声与重启

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `sde_strength` / `sde_seed` | 0 / −1 | FM 祖先采样噪声。对比时指定固定种子，批次形状会影响噪声序列。 |
| `s_churn` / `s_noise` | 0 / 1 | EDM 的 churn 强度和噪声倍率。churn 为零时禁用。 |
| `s_tmin` / `s_tmax` | 0 / 999999 | churn 生效的 σ 区间。 |
| `restart_repeats` / `restart_steps` | 0 / 3 | 重新加噪次数和每次步数。建议先关闭 SDE。 |
| `restart_t_min` / `restart_t_max` | 0.10 / 0.35 | 上下限为最大 σ 的比例。调度须在归零前达到下限。 |

## 纹理与细化

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `sharpness` | 0 | 仅 FM 末步锐化。检查边缘光晕。 |
| `saber_fusion` / `content_aware` | 0 / true | SABER 融合强度和边缘感知。强度为零时关闭融合。 |
| `saber_mode` | auto | 可选 image 或 video。多帧五维潜变量自动选 video。 |
| `use_ema_saber` / `ema_decay` | true / 0.7 | 视频时间维移动平均及衰减率。 |
| `dyn_thresh_percentile` | 1 | 后期裁剪峰值，无全局重归一化。1 关闭。 |
| `latent_rescale` | 0 | 按图抑制潜变量异常值，保持 CFG。 |
| `refine_scale` | 1 | 大于 1 时放大潜变量并再次采样。Lite 的 FM best 为 1.33。 |
| `refine_denoise` / `refine_steps` | 0.35 / 5 | 放大后的重绘强度和步数。Lite 二次采样取 max(4, round(0.4 × steps))。 |
| `debug_mode` / `debug_tag` | false / "" | 将带标记的 JSON、CSV 和摘要写入 ComfyUI 输出目录。 |

## Flux Conditioning

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `conditioning` | CONDITIONING | 编码后的文本，可带 attention_mask。 |
| `pad_attenuation` | 0 | 仅在提供注意力掩码时削弱填充词元。 |
| `active_gain` / `norm_equalize` | 1 / 0 | 缩放有效词元，使其范数趋近均值。 |
| `front_scale` / `mid_scale` / `end_scale` | 1 / 1 / 1 | 按位置为有效序列的前三分之一、中段和末段加权。 |
| `report` | true | 在控制台输出词元数和范数。 |

[ddrk_omega/sampler.py](../ddrk_omega/sampler.py) · [Auto / Lite / Unified](../tests/test_nodes.py)
