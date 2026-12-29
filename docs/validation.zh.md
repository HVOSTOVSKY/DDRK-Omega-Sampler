[English](validation.md) · [Русский](validation.ru.md) · [日本語](validation.ja.md) · **简体中文**

[DDRK Omega Sampler](../README.zh.md) · [使用指南](guide.zh.md) · [节点参考](reference.zh.md)

# 对比与测试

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
```

若测试跳过，请检查 COMFYUI_PATH。解析测试测量相对已知解的误差。小型 SD 1.5 和 FLUX 用随机权重验证真实 ComfyUI 路径。FLUX 局部重绘测试要求选区有变化且受保护区域的潜变量偏差低于 1e−5。

请检查日志中的隐私内容，附上参数、报错信息或对比图后[提交问题](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)。
