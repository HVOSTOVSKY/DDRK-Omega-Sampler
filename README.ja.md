![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · [Русский](README.ru.md) · **日本語** · [简体中文](README.zh.md)　　[![Tests](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml/badge.svg?branch=ddrk_omega)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml)

**[ダウンロード 1.13.0](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**　·　[使い方](docs/guide.ja.md)　·　[ノード一覧](docs/reference.ja.md)　·　[画像比較](docs/validation.ja.md)

**DDRK Omega は ComfyUI 用のサンプラーノード集です。** SDXL と FLUX を使い分けるたびに、ステップ数や CFG、ノイズスケジュールを調べ直していませんか？ DDRK はモデルに合わせて初期設定を選び、実際に使った値を表示します。

**Flow Matching** と **EDM** に対応しています。新しいモデルはまず **Auto** で試せます。気に入った設定をそのまま使うことも、**Unified KSampler** に移って積分器を調整したり、マスクで一部を描き直したり、高解像度で再処理したりすることもできます。

## 1.13.0 の新機能 · Arc

**best / Arc detail** は Balanced の前半を維持し、元の解像度で細部を描き込みます。Krea 2 は Model 4 ステップの後に Arc を 6 ステップ、CottonMoss は Beta 6 ステップの後に Arc を 10 ステップ実行します。どちらも HC3 で 1 パスです。

[SDXL の 4 条件比較](example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [数式と結果](RESEARCH.md#arc-research-build)

**Auto のワークフロー** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Auto.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Auto.json)

元のグリッドは `auto / checkpoint`、ハイブリッドは `auto / checkpoint + Arc` を選択します。steps と CFG を 0 にするとプロファイルの値が使われます。

**Auto の 3 出力を比較** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Best.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Best.json)

対応チェックポイントはファイル名を変えず、重みのパッチや LoRA を適用せずに使います。`model_type=auto / checkpoint`、`quality=best / Arc detail`、`steps=0`、`cfg=0`、`denoise=1` を選び、同じシードで 3 つの出力を比較してください。従来の Best も使えます。

## はじめての生成

1. [ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip) を `ComfyUI/custom_nodes/` に展開し、ComfyUI を再起動します。
2. ComfyUI で [Auto の JSON](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json) を開き、標準の SDXL チェックポイントを選びます。
3. `steps` と `cfg` は **0** のまま実行し、**Preview Any** を確認します。

[![SDXL → DDRK Omega Auto → VAE Decode + Preview Any](docs/brand/auto.svg)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json)

[Karras と Angle の比較](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Compare.json)では、両方とも HC3、シード 5050、25 ステップ、CFG 6 でスケジュールだけを変えます。

<details>
<summary>導入と更新</summary>

Git で導入する場合は ComfyUI ディレクトリで実行します。ZIP 版との二重インストールは避けてください。

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

更新には `git -C custom_nodes/ddrk-omega-sampler pull --ff-only` を使います。ComfyUI を再起動し、**DDRK Omega Auto** を検索してください。

</details>

## その他のプリセットとマスク編集

新しい設定は手動で選択します。保存済みのスケジュールは変わりません。

| 用途 | 推奨設定 |
| --- | --- |
| 高速版 MOSS | Auto → `MOSS Image / short run` · HC3 · 10 ステップ · CFG 2.5 |
| Qwen Image 2.1 Turbo | Auto → `Qwen Image 2.1 Turbo` · Euler · 8 ステップ · CFG 1 · 完全なデノイズ |
| Flow Matching · Tail / Sqrt | beta の序盤を保つか、全体を再配分 |
| EDM · Angle | 手元のモデルで Karras と比較 |
| Inpainting | 最終 σ = 0 で静的マスクが 0 の潜在セルを復元します。 |

## 画像はどう変わる？

サンプラーはノイズから画像を生成する道筋を決めます。同じ 10 ステップでも配分を変えると、髪の細部だけでなく構図まで変わることがあります。DDRK の **HC3** は過去の予測から次のステップを補正し、予測の傾向が食い違うと補正を弱めます。通常は 1 ステップにつき 1 回のモデル評価で動作します。

**[Auto · テキストから画像を生成](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · 応用編](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

<details>
<summary>どのノードを使う？</summary>

| ノード | 用途 |
| --- | --- |
| Auto | 新しいモデルを試す |
| Lite | ステップ数、CFG、仕上がりを指定 |
| Unified KSampler | 詳細な調整とログ出力 |
| Sampler + Scheduler | SamplerCustom に接続 |
| Smart Config | モデルの判定を確認 |
| Flux Conditioning | トークンの重みを調整 |

</details>

<details>
<summary>Turbo や Lightning の LoRA を使う場合</summary>

`model_type` を `turbo / lightning / few-step` にします。Auto はモデルのクラスで判定するため、追加した LoRA を見落とすことがあります。ステップ数と CFG は正の指定値が優先されます。

</details>

---

[MIT](LICENSE) · [変更履歴](CHANGELOG.md) · [研究とクレジット](RESEARCH.md) · [Issues](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)
