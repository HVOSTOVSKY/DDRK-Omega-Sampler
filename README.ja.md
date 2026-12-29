![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · [Русский](README.ru.md) · **日本語** · [简体中文](README.zh.md)

[使い方](docs/guide.ja.md) · [ノードリファレンス](docs/reference.ja.md) · [比較とテスト](docs/validation.ja.md)

# DDRK Omega Sampler

**Flow Matching** と **EDM** に対応する ComfyUI 用サンプラーです。チェックポイントを切り替えても、サンプラー部分の配線をそのまま使えます。Auto が選んだ設定は実行ごとに確認できます。

**[Auto · テキストから画像を生成](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · 応用編](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

## はじめての生成

1. 下記の手順で DDRK を導入し、ComfyUI で Auto のワークフローを開いて手元のチェックポイントを選びます。
2. `steps` と `cfg` は **0** のまま、`settings` を **Preview Any** につなぎます。
3. 実行して、モデルの系統、ステップ数、CFG、スケジュールを確認します。

<details>
<summary>導入と更新</summary>

ComfyUI のルートで初回のみ実行します。

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

更新には `git -C custom_nodes/ddrk-omega-sampler pull --ff-only` を使います。ComfyUI を再起動し、**DDRK Omega Auto** を検索してください。

</details>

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
