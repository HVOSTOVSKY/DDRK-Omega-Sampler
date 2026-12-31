[English](validation.md) · [Русский](validation.ru.md) · **日本語** · [简体中文](validation.zh.md)

[DDRK Omega Sampler](../README.ja.md) · [使い方](guide.ja.md) · [ノードリファレンス](reference.ja.md)

# 比較とテスト

## 1.13.0 の新機能 · Arc

2 種類のチェックポイントで LoRA を使わず、2 つのプロンプトをシード 52193 と 80412、解像度 768 × 1024 で比較しました。Best と同じモデル呼び出し回数で、Balanced からの RGB 平均絶対誤差は 0～255 の尺度で 28.20 から 7.04 に減少しました。これは類似度の指標です。画質の優劣は評価していません。

[測定値](benchmarks/arc-detail-clean.csv) · [手法と制約](../RESEARCH.md#best-with-an-arc-tail)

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

## EDM の数値比較

![Angle · HC3 < HC2 < Heun · RMSE](brand/edm.svg)

*Angle を使った合成 ODE の比較。各点は同じモデル評価回数での 12 試行の誤差の中央値です。縦軸は対数です。*

調整には使っていない 3 種類の混合ガウス分布で、CFG を 1、4、6、8、モデルの評価回数を 15、19、25、39 回に設定しました。各ペアで初期ノイズと参照解（float64 の RK4、2,000 ステップ）をそろえています。Heun は最後の Euler ステップだけ 1 回、それ以外は各 2 回、HC2 と HC3 は毎ステップ 1 回評価します。最後の列は 48 組それぞれの RMSE 変化率の中央値です。負の値は誤差の減少を表します。

| 候補 | 比較対象 | 誤差が小さいケース | 変化率の中央値 |
| --- | --- | ---: | ---: |
| HC3 · Angle | HC3 · Karras | 48/48 | −49.54% |
| HC2 · Angle | HC2 · Karras | 45/48 | −42.00% |
| HC3 · Angle | Heun · Karras | 48/48 | −94.64% |
| HC3 · Angle | Heun · Angle | 48/48 | −88.51% |
| HC2 · Angle | Heun · Karras | 48/48 | −80.43% |
| HC2 · Angle | Heun · Angle | 48/48 | −65.35% |

このテストで測るのは常微分方程式の積分誤差です。実際のモデルでの画質は別途検証が必要です。上の画像比較は従来の結果をそのまま掲載しています。

表の Heun は ComfyUI 標準の実装です。CSV には極端な値を抑える DDRK 版の Heun（`ddrk_heun`）も比較用に収録しています。

**ステップ数をそろえた場合。** 両方に Angle を使い、8、10、13、20 ステップで比較すると、HC3 の誤差が Heun より小さかったのは 48 組中 33 組（中央値 −26.97%）、HC2 では 11 組（中央値 +69.65%）でした。CFG 8 で HC3 が勝ったのは 12 組中 4 組だけです。評価回数は Heun が 15〜39 回、HC2 と HC3 が 8〜20 回です。

[評価回数を統一](benchmarks/edm-angle-calls.csv) · [ステップ数を統一](benchmarks/edm-angle-steps.csv) · [スクリプト](../tests/bench_edm.py)

## Flow Matching の少ステップ生成

高速化した MOSS で 640 × 768 の 6 シーンをテストしました。LoRA は 2 種類、各 3 プロンプトで、重み 1、HC3、CFG 2.5 を使用しました。シーンごとに seed を固定し、10 ステップの Beta、Tail、Sqrt と 24 ステップの Beta の計 4 枚を生成し、0〜1 の RGB 値で RMSE を測定しました。

- 10 ステップの Beta からのずれは 6 件中 5 件で Tail の方が Sqrt より小さく、相対的な減少率の中央値は 48.84% でした。
- 24 ステップの Beta に対して、10 ステップの Beta より誤差が小さかったのは Tail が 6 件中 3 件、Sqrt が 6 件中 2 件です。変化率の中央値はそれぞれ +2.62%、+32.34% でした。

ステップ数を増やした画像も表現の一例です。ポーズや構図の変化も数値に影響します。まず Beta を使い、序盤を保ったまま変化をつけたいときに Tail を試してください。

**1152 × 1536 の MOSS。** 同じ 6 シーンで 12 ステップ、CFG 3、HC3、シャープネス 0.12 に設定し、各ペアで Beta と Tail のみを切り替えました。最初の 8 区間は完全に一致しました。RGB 各チャンネルの平均絶対差（0〜255）は 5 組で 0.85〜1.10、残りの 1 組で 8.86 でした。画質に一貫した優劣は見られませんでした。この高速化モデルで 24 ステップを目標にする必要はありません。

**Qwen Image 2.1 Turbo。** 2 つのプロンプトで 1024 × 1024、8 ステップ、CFG 1、Q4、LoRA なしで比較しました。HC3 でモデルのスケジュールから固定 Turbo に変更したときの RGB RMSE（0〜1）は 0.122 と 0.205 です。同じ Turbo で HC3 から Euler に切り替えたときは 0.059 と 0.073 でした。2 例だけで積分器の優劣は判断できません。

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
python tests/bench_edm.py > calls.csv
python tests/bench_edm.py --equal-steps > steps.csv
```

スキップ時は COMFYUI_PATH を確認します。解析ベンチでは既知の解との誤差を測定します。縮小した SD 1.5 と FLUX はランダムな重みで実際の ComfyUI 経路を検証します。FLUX のテストでは指定領域が変化し、保護領域の潜在誤差が 1e−5 未満か確認します。

ログの個人情報を確認し、設定とエラー内容または比較画像を添えて[問題を報告](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)してください。
