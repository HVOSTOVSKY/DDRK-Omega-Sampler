[English](validation.md) · [Русский](validation.ru.md) · [日本語](validation.ja.md) · **简体中文**

[DDRK Omega Sampler](../README.zh.md) · [使用指南](guide.zh.md) · [节点参考](reference.zh.md)

# 对比与测试

## 1.13.0 新功能 · Arc

测试使用两个检查点和两条提示词，种子为 52193 和 80412，分辨率为 768 × 1024，不使用 LoRA。在模型调用次数与 Best 相同的条件下，Arc detail 相对 Balanced 的 RGB 平均绝对误差从 28.20 降至 7.04（范围 0–255）。该指标衡量相似度。本次实验未对画质进行排名。

[测量数据](benchmarks/arc-detail-clean.csv) · [方法与局限](../RESEARCH.md#best-with-an-arc-tail)

## 如何解读对比图

[1.11.1 数据](../abresult/results.csv)来自 Elysium 在 RTX 2070 8 GB 上的测试。每组固定提示词、种子和分辨率。RMSE 越低表示越接近指定的高计算量参考图。人物是否相像还要结合对比图判断。

FM 参考图使用四倍步数的 HC2。EDM 参考图使用相同步数的 RK4，每个完整步求值四次。

| 模型 | CFG | 步数 | 方案 | RMSE · 5050 | RMSE · 505050 |
| --- | --- | --- | --- | --- | --- |
| Anima | 4 | 25 | HC3 | 0.114 | 0.202 |
| Anima | 4 | 25 | HC3 + ddrk_model_beta | **0.075** | **0.091** |
| Anima | 4 | 25 | HC3 + sigma_adapt 0.10 | 0.193 | 0.304 |
| Krea 2 | 1 | 12 | HC3 | 0.205 | **0.085** |
| Krea 2 | 1 | 12 | HC3 + ddrk_model_beta | **0.187** | 0.103 |
| Illustrious | 5 | 20 | Euler | 0.140 | 0.172 |
| Illustrious | 5 | 20 | HC3 | **0.099** | **0.167** |

Anima 两个种子都受益于 beta，Krea 2 结果各有胜负。Illustrious 上 HC3 比 Euler 更接近参考图。Qwen Image 只有一个种子且无参考图。这些样本不足以给出通用排名或评估视频质量。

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

## EDM 数值对比

![Angle · HC3 < HC2 < Heun · RMSE](brand/edm.svg)

*使用 Angle 调度的合成常微分方程测试。每个点表示相同模型调用次数下 12 次测试的误差中位数。纵轴为对数刻度。*

测试采用三组未参与调参的高斯混合分布，CFG 取 1、4、6、8，模型调用次数为 15、19、25、39。每组对比使用相同的初始噪声和参考解（float64 精度的 RK4，2,000 步）。Heun 每步调用两次，最后一步用 Euler，只调用一次。HC2 和 HC3 每步调用一次。末列为 48 组配对 RMSE 变化率的中位数，负值表示误差降低。

| 测试方案 | 对照方案 | 误差更小的组数 | 变化率中位数 |
| --- | --- | ---: | ---: |
| HC3 · Angle | HC3 · Karras | 48/48 | −49.54% |
| HC2 · Angle | HC2 · Karras | 45/48 | −42.00% |
| HC3 · Angle | Heun · Karras | 48/48 | −94.64% |
| HC3 · Angle | Heun · Angle | 48/48 | −88.51% |
| HC2 · Angle | Heun · Karras | 48/48 | −80.43% |
| HC2 · Angle | Heun · Angle | 48/48 | −65.35% |

这里测量的是常微分方程的数值积分误差。实际模型的画质需要单独验证。上方的历史图像结果保持不变。

表中的 Heun 使用 ComfyUI 自带的实现。CSV 还单列了 DDRK 中限制极端值的 Heun 实现（`ddrk_heun`）作为对照。

**步数相同时。** 双方都用 Angle，分别运行 8、10、13、20 步。HC3 在 48 组中有 33 组误差低于 Heun（中位数 −26.97%），HC2 有 11 组（中位数 +69.65%）。在 CFG 8 下，HC3 仅在 12 组中的 4 组胜出。Heun 调用了模型 15 至 39 次，HC2 和 HC3 则为 8 至 20 次。

[相同调用次数](benchmarks/edm-angle-calls.csv) · [相同步数](benchmarks/edm-angle-steps.csv) · [脚本](../tests/bench_edm.py)

## 少步数 Flow Matching 测试

在加速版 MOSS 上测试了 6 个场景，分辨率为 640 × 768。使用两种 LoRA，每种配 3 条提示词，权重为 1，积分器为 HC3，CFG 为 2.5。每个场景固定随机种子，生成 10 步的 Beta、Tail、Sqrt 以及 24 步的 Beta 共 4 张图，按 0 到 1 的 RGB 值计算 RMSE。

- 与 10 步 Beta 相比，Tail 在 6 个场景中的 5 个场景里比 Sqrt 更接近原图，像素距离相对降幅的中位数为 48.84%。
- 与 24 步 Beta 相比，Tail 有 3 个场景的误差小于 10 步 Beta，Sqrt 有 2 个。误差变化率中位数分别为 +2.62% 和 +32.34%。

更多步数只能提供一种参考画面。姿势和构图的变化也会影响指标。建议先用 Beta，想保留前期步骤再尝试变化时可用 Tail。

**1152 × 1536 的 MOSS 测试。** 在同样的 6 个场景下使用 12 步、CFG 3、HC3、锐度 0.12，每对仅在 Beta 和 Tail 之间切换。前 8 个区间完全相同。按 0 到 255 计算 RGB 各通道的平均绝对差，5 组为 0.85–1.10，另 1 组为 8.86。未发现稳定的画质优势。无需把 24 步作为这款加速模型的目标步数。

**Qwen Image 2.1 Turbo。** 用 2 条提示词测试，分辨率 1024 × 1024，8 步、CFG 1、Q4 量化、不使用 LoRA。在 HC3 下将模型原生调度换成固定 Turbo 调度，RGB RMSE（0 到 1）分别为 0.122 和 0.205。在同一 Turbo 调度下将 HC3 换成 Euler，分别为 0.059 和 0.073。两个样本不足以判断积分器的优劣。

## HC2 → HC3

HC2 根据历史去噪输出估计校正并限制斜率。HC3 复用下一次求值来校正上一步。连续斜率不一致时逐图减弱外推。噪声跳变后旧的校正历史会失效。可查看日志中的 `hc3_trust`。

```text
rho = ‖r[n] − r[n−1]‖ / (‖r[n]‖ + ‖r[n−1]‖)
trust = 1 − rho
```

[HC2](../RESEARCH.md#the-hc2-integrator) · [HC3](../RESEARCH.md#the-hc3-integrator-1110) · [推导与致谢 · EN](../RESEARCH.md)

## 复现与诊断

保存工作流、模型版本、LoRA 权重、种子、尺寸和批次。关闭随机效果和二次采样，在 Unified 设置 `smart_defaults=false`、`auto_optimize=false`、`debug_mode=true`。每次更改一项，用多个种子比较总调用次数、时间、细节和瑕疵。

在仓库根目录使用 ComfyUI 的 Python 环境运行 CPU 测试。

```bash
python -m pip install pytest
export COMFYUI_PATH=/path/to/ComfyUI
python -m pytest -q -rs
python tests/bench_analytic.py
python tests/bench_edm.py > calls.csv
python tests/bench_edm.py --equal-steps > steps.csv
```

若测试跳过，请检查 COMFYUI_PATH。解析测试测量相对已知解的误差。小型 SD 1.5 和 FLUX 用随机权重验证真实 ComfyUI 路径。FLUX 局部重绘测试要求选区有变化且受保护区域的潜变量偏差低于 1e−5。

请检查日志中的隐私内容，附上参数、报错信息或对比图后[提交问题](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)。
