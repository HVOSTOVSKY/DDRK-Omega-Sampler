[English](guide.md) · [Русский](guide.ru.md) · **日本語** · [简体中文](guide.zh.md)

[DDRK Omega Sampler](../README.ja.md) · [ノードリファレンス](reference.ja.md) · [比較とテスト](validation.ja.md)

# 使い方

## 1 · インストール

ComfyUI と同じ Python 環境と依存パッケージを使います。先に `custom_nodes` を確認し、導入済みなら元の方法で更新します。複数のコピーが同じ名前を登録する場合があります。

**[ダウンロード 1.13.0 · ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**

アーカイブを `ComfyUI/custom_nodes/` に展開します。`custom_nodes/ddrk-omega-sampler/__init__.py` を確認して ComfyUI を再起動します。Git で導入済みの場合は既存のコピーを更新してください。

**Git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git ddrk-omega-sampler
```

サーバーを再起動し、ページを更新して `DDRK Omega Auto` を検索します。更新前にワークフローを保存し、`custom_nodes` で `git -C ddrk-omega-sampler rev-parse HEAD` を記録します。更新コマンドは `git -C ddrk-omega-sampler pull --ff-only` です。

## 2 · 接続手順

[サンプル](../example_workflows/)の JSON をキャンバスにドロップします。分割モデルでは動作済みのグラフで KSampler だけを置き換え、テキストエンコーダー、潜在形式、guidance、VAE はそのまま使います。

```text
MODEL                     → Auto.model
CONDITIONING (+)          → Auto.positive
CONDITIONING (−)          → Auto.negative
LATENT                    → Auto.latent_image
Auto.latent               → VAE Decode.samples → Save Image
VAE                       → VAE Decode.vae
Auto.settings             → Preview Any
```

動作確認には SDXL、1024 × 1024 の空の潜在、バッチ 1、固定シード 5050、`balanced` を使います。`steps=0` と `cfg=0` なら標準 SDXL で EDM、25 ステップ、CFG 6、HC3、Karras が目安です。設定は一つずつ変えます。

### [SDXL · Karras / Angle](../example_workflows/DDRK%20Omega%20-%20Compare%20Karras%20and%20Angle.json)

標準の SDXL を選びます。モデル、テキスト、潜在画像、HC3 を共有し、両方ともシード 5050、25 ステップ、CFG 6 で生成します。出力先で `DDRK_Karras` と `DDRK_Angle` を比較してください。別のシードを試す場合は両方の SamplerCustom を変更します。

## 3 · 計算量の調整

### 1.13.0 の新機能 · Arc

**best / Arc detail** は Balanced の前半を維持し、元の解像度で細部を描き込みます。Krea 2 は Model 4 ステップの後に Arc を 6 ステップ、CottonMoss は Beta 6 ステップの後に Arc を 10 ステップ実行します。どちらも HC3 で 1 パスです。

対応チェックポイントはファイル名を変えず、重みのパッチや LoRA を適用せずに使います。`model_type=auto / checkpoint`、`quality=best / Arc detail`、`steps=0`、`cfg=0`、`denoise=1` を選び、同じシードで 3 つの出力を比較してください。従来の Best も使えます。

- [Krea 2 Anime UWU Turbo INT8](../example_workflows/DDRK%20Omega%20-%20Krea%202%20Best%20study.json) · `krea2AnimeUWUTurbo_turbo10Int8.safetensors` · CFG 1
- [CottonMoss Test Turbo](../example_workflows/DDRK%20Omega%20-%20CottonMoss%20Best%20study.json) · `CottonMoss_test_turbo.safetensors` · CFG 3

### Auto / Lite

| モード | fast | balanced | best |
| --- | --- | --- | --- |
| Auto · EDM | ×0.6 | ×1 | ×1.5 |
| Auto · FM | ×0.6 | ×1 | ×1 + 再サンプリング¹ |
| Auto · turbo (CFG 1) | 4 | 6 | 8 |
| Lite · EDM | HC3 | Heun | RK4 |
| Lite · FM | HC2 | HC2 | HC2 + 再サンプリング |

¹ Auto の倍率は標準ステップ数に対する値で、積分器は HC3 です。2 回目の処理は通常の FM 画像のみで、5 次元の動画と turbo では行いません。ステップ数と CFG は個別に正の値で上書きできます。高速化 LoRA では作者の推奨値を確認します。

Lite はステップ数と CFG を手動指定します。FM の高速化にはステップ数を減らします。まず `neutral` で試し、FM のみ `sharp` で鮮鋭化 0.12 を加えられます。`smooth` は SABER を 0.10 にし、コントラストが落ちることがあります。

### Auto で明示的に選べる 2 つの設定

対応するチェックポイントの `model_type` で選択します。両方とも `quality` に関係なく 1 パスで実行します。モデルのクラスだけでは蒸留の有無を判定できません。

- `MOSS Image / short run` · HC3 · 10 ステップ · CFG 2.5 · `ddrk_beta_tail`
- `Qwen Image 2.1 Turbo` · Euler · 8 ステップ · CFG 1 · `ddrk_qwen21_turbo` · `denoise=1`

MOSS の短い設定は高速モデル向けの実験用です。[MOSS Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) の公開設定は 50 ステップ、CFG 3 です。

## 4 · 画像の一部を修正

`Load Image → VAE Encode → Set Latent Noise Mask → Unified KSampler → VAE Decode`

Set Latent Noise Mask にマスクを接続します。白が描き直す領域、黒が保護領域です。`denoise=0.35`、`refine_scale=1` から始め、変化を強めるには denoise を上げます。全体の img2img ではマスクを省きます。VAE の復元で画素値が変わるため、背景を完全に残すにはデコード後にマスクで元画像と合成します。

1.12.0 以降では σ = 0 で完了した時、整形済みの静的マスクがちょうど 0 の潜在セルを元に戻します。中間値のセルはそのままです。動的マスクのフックや途中停止では復元を行いません。

## 5 · トラブル対処

| 症状 | 確認事項 |
| --- | --- |
| ノードがない | サーバーログの最初の import エラーと Python 環境を確認します。 |
| ノイズや色あせ | モデル種別、LoRA、VAE、埋め込み guidance を確認し、標準解像度と neutral で試します。 |
| メモリ不足 | バッチ 1、balanced、refine_scale 1。1.33 倍に拡大すると面積は約 1.77 倍です。 |
| 積分器が変わる | debug_mode とコンソールで少ステップ時の置き換えを確認します。 |
