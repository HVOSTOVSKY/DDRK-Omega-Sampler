[English](reference.md) · [Русский](reference.ru.md) · **日本語** · [简体中文](reference.zh.md)

[DDRK Omega Sampler](../README.ja.md) · [使い方](guide.ja.md) · [比較とテスト](validation.ja.md)

# ノードリファレンス

## ノードと端子

最初の 3 ノードは `model`、`positive`、`negative`、`latent_image` を受け取り、新しい `LATENT` を返します。表記は ComfyUI に合わせ、特記のない初期値は Unified の値です。

**DDRK Omega Auto (one-click)**<br>
settings (STRING) も出力。quality と model_type から初期値を選び、steps と cfg は既定で 0。

**DDRK Omega Lite**<br>
seed、steps、cfg、quality、character を指定。denoise は 1 で、内部で Unified を使用。

**DDRK Omega Unified KSampler (advanced)**<br>
積分、スケジュール、再処理、ログを一括設定。潜在辞書の noise_mask に対応。

**DDRK Omega Sampler**<br>
SAMPLER → SamplerCustom.sampler。シード、CFG、条件は SamplerCustom 側で指定。

**DDRK Omega Scheduler**<br>
MODEL → SIGMAS → SamplerCustom.sigmas。両方の枝に同じモデルを接続。

**DDRK Omega Smart Config**<br>
model + latent_image → family、hint、guidance_embed、推奨設定。生成処理なし。

**DDRK Flux Conditioning**<br>
CONDITIONING → CONDITIONING。テキストエンコーダーの後につなぎ、初期値から比較。

## サンプリング

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `seed` | 0 | 比較時は固定し、バッチ形状も維持。 |
| `steps` / `cfg` | 20 / 5 | ステップ数と誘導強度。埋め込み guidance は別設定の場合があります。 |
| `denoise` | 1.0 | 下げると軌道の後半を使い、元の構図を維持。 |
| `integrator` | hc3 | hc3、hc2、euler、heun、rk4、auto。呼び出し回数は下記。 |
| `smart_defaults` | false | モデル系統に応じて積分器、スケジュール、効果を選択。手動設定時はオフ。 |
| `auto_optimize` | true | 少ステップの FM で効果を制限。条件固定時はオフ。 |

Euler、2 次 HC2、HC3 は通常 1 ステップ 1 回、Heun は最大 2 回、RK4 は最大 4 回です。6 ステップ以下は HC2 と HC3 以外が Euler、EDM の 7～10 ステップでは RK4 が Heun になります。実測値はログで確認します。

## ノイズスケジュール

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `scheduler_type` | `ddrk_auto` | FM はモデル固有、EDM は Karras。Auto ノードには独自の選択規則があります。 |
| `flow_shift` / `auto_flow_shift` | 3 / false | 独自 FM 用の手動または解像度依存シフト。モデル固有の設定ではモデル側の値を使用。 |
| `beta_a` / `beta_b` | 2 / 1 | ddrk_beta の形状専用。 |
| `warmup_steps` | 0 | steps > 4 の線形 FM で序盤を調整。 |

`ddrk_model` → ComfyUI `simple` · `ddrk_model_beta` → ComfyUI `beta` (0.6, 0.6)

通常の FM 画像では Lite と Auto は CFG ≥ 1.5 で model beta を使用します。シグマが重複したり長さが合わない場合はコンソールで代替設定を確認します。Auto の turbo と FM 動画はモデル固有の配列を使用します。

**FM** · `ddrk_flow_linear` (線形) · `ddrk_cosine` (cos) · `ddrk_beta` (a, b) · `ddrk_fewstep` (4–8) · `ddrk_flow_cosmos` (Cosmos)

**EDM** · `ddrk_edm_karras` (ρ = 7) · `ddrk_edm_simple` (exp) · `ddrk_edm_poly` (二次式)

## 実験的なスケジュール · 1.12.0

Unified では `smart_defaults=false` にして `scheduler_type` を選びます。SamplerCustom では Scheduler から選択できます。既存の Auto と Lite のスケジュールは変わりません。

- `ddrk_beta_sqrt` · 倍率が 1 を超える離散 Flow Matching で、beta のシフト倍率を平方根に置き換えます。低ノイズ域の評価が増え、構図が変わることがあります。

- `ddrk_beta_tail` · beta の先頭 ⌈0.6 × steps⌉ 区間を維持し、残りは境界を基準にシフト倍率の 4 乗根で再配分します。EDM、対数シフト、倍率が 1 以下の場合、両方式は通常のモデル beta を使います。

- `ddrk_edm_angle` · EDM 専用。Karras（ρ = 7）と atan(σ / 0.5) の等間隔グリッドの幾何平均です。両端を維持し、数値問題のみで検証しました。

- `ddrk_qwen21_turbo` · [Qwen 公開設定](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json)の 8 点に終端の 0 を加えます。`steps=8`、`denoise=1`、`refine_scale=1` が必要です。まず Euler と CFG 1 を試します。

## 補正と履歴

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `hc2_max_order` | 2 | HC2 の 3 次は履歴と初期の追加評価が必要。 |
| `limiter_kappa` | 1 | 傾きの補正量を制限。白飛びには 0.5～0.7 を試す。 |
| `hc2_space` | ve | flow は FM の変数を変更。EDM には影響なし。 |
| `hc2_corrector` | 0 | 補正が閾値を超えると追加評価。0 で無効。 |
| `hc2_free_corrector` | false | 次の評価で直前のステップを補正。 |
| `sigma_adapt` | 0 | 途中のノイズレベルを再配分。検証済みプリセットでは無効。 |
| `momentum_beta` | 0 | Euler ステップのみ過去の傾きを外挿。 |

## ノイズと再始動

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `sde_strength` / `sde_seed` | 0 / −1 | FM の追加ノイズ。比較時は専用シードを固定。バッチ形状で乱数列が変わります。 |
| `s_churn` / `s_noise` | 0 / 1 | EDM の churn とノイズ倍率。churn が 0 なら無効。 |
| `s_tmin` / `s_tmax` | 0 / 999999 | churn が有効な σ の範囲。 |
| `restart_repeats` / `restart_steps` | 0 / 3 | 再加ノイズの回数と各反復のステップ数。SDE はオフで試す。 |
| `restart_t_min` / `restart_t_max` | 0.10 / 0.35 | 最大 σ に対する下限と上限の比。終端の 0 より前に下限に達する必要があります。 |

## 質感と再処理

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `sharpness` | 0 | FM のみ最終段で鮮鋭化。縁のハローに注意。 |
| `saber_fusion` / `content_aware` | 0 / true | SABER の混合強度とエッジ判定。強度 0 で混合なし。 |
| `saber_mode` | auto | image または video。複数フレームの 5 次元潜在で自動的に video。 |
| `use_ema_saber` / `ema_decay` | true / 0.7 | 動画の時間方向の移動平均と減衰率。 |
| `dyn_thresh_percentile` | 1 | 終盤のピークを全体の再正規化なしで制限。1 で無効。 |
| `latent_rescale` | 0 | 画像ごとの潜在外れ値を抑制。CFG は維持。 |
| `refine_scale` | 1 | 1 より大きいと潜在を拡大して再処理。Lite の FM best は 1.33。 |
| `refine_denoise` / `refine_steps` | 0.35 / 5 | 拡大後の強度とステップ数。Lite の 2 回目は max(4, round(0.4 × steps))。 |
| `debug_mode` / `debug_tag` | false / "" | タグ付きの JSON、CSV、要約を ComfyUI 出力先に保存。 |

## Flux Conditioning

| 項目 | 初期値 | 効果 |
| --- | --- | --- |
| `conditioning` | CONDITIONING | エンコード済みテキスト。attention_mask は任意。 |
| `pad_attenuation` | 0 | 注意マスクがある場合だけパディングを減衰。 |
| `active_gain` / `norm_equalize` | 1 / 0 | 有効トークンの倍率とノルムを平均に寄せる強さ。 |
| `front_scale` / `mid_scale` / `end_scale` | 1 / 1 / 1 | 有効な列を位置で 3 分割して重み付け。 |
| `report` | true | トークン数とノルムをコンソールに表示。 |

[ddrk_omega/sampler.py](../ddrk_omega/sampler.py) · [Auto / Lite / Unified](../tests/test_nodes.py)
