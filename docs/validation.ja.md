[English](validation.md) · [Русский](validation.ru.md) · **日本語** · [简体中文](validation.zh.md)

[DDRK Omega Sampler](../README.ja.md) · [使い方](guide.ja.md) · [ノードリファレンス](reference.ja.md)

# 比較とテスト

## 比較画像の読み方

[1.11.1 の測定値](../abresult/results.csv)は Elysium で RTX 2070 8 GB を使用した結果です。各系列ではプロンプト、シード、解像度を固定しました。RMSE が低いほど高い計算量で生成した参照画像に近づきます。顔の再現度は比較画像でも確認してください。

FM の参照には 4 倍のステップ数で HC2 を使いました。EDM の参照は同じステップ数の RK4 で、通常のステップごとに 4 回評価します。

| モデル | CFG | ステップ | 方式 | RMSE · 5050 | RMSE · 505050 |
| --- | --- | --- | --- | --- | --- |
| Anima | 4 | 25 | HC3 | 0.114 | 0.202 |
| Anima | 4 | 25 | HC3 + ddrk_model_beta | **0.075** | **0.091** |
| Anima | 4 | 25 | HC3 + sigma_adapt 0.10 | 0.193 | 0.304 |
| Krea 2 | 1 | 12 | HC3 | 0.205 | **0.085** |
| Krea 2 | 1 | 12 | HC3 + ddrk_model_beta | **0.187** | 0.103 |
| Illustrious | 5 | 20 | Euler | 0.140 | 0.172 |
| Illustrious | 5 | 20 | HC3 | **0.099** | **0.167** |

Anima では両シードで beta が改善し、Krea 2 では結果が分かれました。Illustrious では HC3 が Euler より参照に近づきました。Qwen Image は参照なしの 1 シードです。全モデルの順位や動画品質までは判断できません。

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

HC2 は過去の出力から補正を推定し傾きを制限します。HC3 は次の評価を再利用して直前のステップを補正します。傾きが一致しない場合は画像ごとに外挿を弱めます。ノイズのジャンプ後はそれまでの履歴を補正に使えません。ログの `hc3_trust` を確認してください。

```text
rho = ‖r[n] − r[n−1]‖ / (‖r[n]‖ + ‖r[n−1]‖)
trust = 1 − rho
```

[HC2](../RESEARCH.md#the-hc2-integrator) · [HC3](../RESEARCH.md#the-hc3-integrator-1110) · [導出とクレジット · EN](../RESEARCH.md)

## 再現と診断

グラフ、モデルの版、LoRA の重み、シード、寸法、バッチを保存します。確率的な効果と再処理を切り、Unified で `smart_defaults=false`、`auto_optimize=false`、`debug_mode=true` を指定します。項目を一つ変えて複数シードで総呼び出し数、時間、細部、破綻を比較します。

ComfyUI の Python 環境でリポジトリのルートから CPU テストを実行します。

```bash
python -m pip install pytest
export COMFYUI_PATH=/path/to/ComfyUI
python -m pytest -q -rs
python tests/bench_analytic.py
```

スキップ時は COMFYUI_PATH を確認します。解析ベンチでは既知の解との誤差を測定します。縮小した SD 1.5 と FLUX はランダムな重みで実際の ComfyUI 経路を検証します。FLUX のテストでは指定領域が変化し、保護領域の潜在誤差が 1e−5 未満か確認します。

ログの個人情報を確認し、設定とエラー内容または比較画像を添えて[問題を報告](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)してください。
