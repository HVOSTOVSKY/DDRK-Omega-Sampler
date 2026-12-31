[English](guide.md) · **Русский** · [日本語](guide.ja.md) · [简体中文](guide.zh.md)

[DDRK Omega Sampler](../README.ru.md) · [Справочник нод](reference.ru.md) · [Сравнения и тесты](validation.ru.md)

# Руководство

## 1 · Установка

DDRK работает в окружении ComfyUI с его зависимостями. Сначала проверь `custom_nodes`. Если там уже есть DDRK, обнови его тем же способом, которым устанавливал. Две копии могут зарегистрировать одинаковые имена.

**[Скачать 1.13.0 · ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**

Распакуй архив в `ComfyUI/custom_nodes/`. Проверь, что получился путь `custom_nodes/ddrk-omega-sampler/__init__.py`, и перезапусти ComfyUI. Если уже ставил через Git, обнови существующую копию.

**Git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git ddrk-omega-sampler
```

Перезапусти сервер, обнови страницу и найди `DDRK Omega Auto`. Перед обновлением сохрани схему и запиши ревизию командой `git -C ddrk-omega-sampler rev-parse HEAD`. В каталоге `custom_nodes` выполни `git -C ddrk-omega-sampler pull --ff-only`.

## 2 · Сборка схемы

Перетащи JSON из [примеров](../example_workflows/) на холст. Если модель загружается по частям, открой её рабочую схему и замени только KSampler. Оставь родные текстовые энкодеры, формат латента, guidance и VAE.

```text
MODEL                     → Auto.model
CONDITIONING (+)          → Auto.positive
CONDITIONING (−)          → Auto.negative
LATENT                    → Auto.latent_image
Auto.latent               → VAE Decode.samples → Save Image
VAE                       → VAE Decode.vae
Auto.settings             → Preview Any
```

Для проверки возьми SDXL, пустой латент 1024 × 1024, одно изображение, фиксированный seed 5050 и `balanced`. При `steps=0` и `cfg=0` для обычной SDXL ожидай EDM, 25 шагов, CFG 6, HC3 и Karras. Меняй по одному параметру.

### [SDXL · Karras / Angle](../example_workflows/DDRK%20Omega%20-%20Compare%20Karras%20and%20Angle.json)

Выбери обычный SDXL. Обе ветки используют одну модель, текст, латент и сэмплер HC3. В каждой выставлены seed 5050, 25 шагов и CFG 6. В папке результатов сравни `DDRK_Karras` и `DDRK_Angle`. Для следующей пары поменяй seed в обеих нодах SamplerCustom.

## 3 · Скорость и детализация

### Новое в 1.13.0 · Arc

**best / Arc detail** сохраняет начало Balanced и уточняет детали в исходном разрешении. Krea 2 выполняет 4 шага Model и 6 шагов Arc, CottonMoss — 6 шагов Beta и 10 шагов Arc. Обе модели используют HC3 за один проход.

Используй поддерживаемый чекпойнт с исходным именем файла без патчей весов и LoRA. Выбери `model_type=auto / checkpoint`, `quality=best / Arc detail`, `steps=0`, `cfg=0` и `denoise=1`. Сравни три результата с одним сидом. Прежний Best остаётся доступен.

- [Krea 2 Anime UWU Turbo INT8](../example_workflows/DDRK%20Omega%20-%20Krea%202%20Best%20study.json) · `krea2AnimeUWUTurbo_turbo10Int8.safetensors` · CFG 1
- [CottonMoss Test Turbo](../example_workflows/DDRK%20Omega%20-%20CottonMoss%20Best%20study.json) · `CottonMoss_test_turbo.safetensors` · CFG 3

### Auto / Lite

| Режим | fast | balanced | best |
| --- | --- | --- | --- |
| Auto · EDM | ×0.6 | ×1 | ×1.5 |
| Auto · FM | ×0.6 | ×1 | ×1 + второй проход¹ |
| Auto · turbo (CFG 1) | 4 | 6 | 8 |
| Lite · EDM | HC3 | Heun | RK4 |
| Lite · FM | HC2 | HC2 | HC2 + второй проход |

¹ В Auto коэффициент относится к числу шагов пресета. Интегратор HC3. Второй проход включается только для обычных FM-изображений. На 5D-видео и в turbo Auto его пропускает. Шаги и CFG можно переопределить независимо положительными числами. Для ускоряющих LoRA сверься с рекомендациями автора.

В Lite задавай шаги и CFG вручную. Для ускорения FM уменьши шаги. Начни с `neutral`. Режим `sharp` добавляет резкость 0.12 только на FM. Режим `smooth` включает SABER с весом 0.10 и может снизить контраст.

### Два дополнительных режима Auto

Эти варианты выбираются вручную в `model_type` для подходящего чекпойнта. Оба выполняют один проход независимо от `quality`. По одному классу модели нельзя определить, прошла ли она дистилляцию.

- `MOSS Image / short run` · HC3 · 10 шагов · CFG 2.5 · `ddrk_beta_tail`
- `Qwen Image 2.1 Turbo` · Euler · 8 шагов · CFG 1 · `ddrk_qwen21_turbo` · `denoise=1`

Короткий режим MOSS предназначен для экспериментов с ускоренными моделями. Для [MOSS Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) авторы указывают 50 шагов и CFG 3.

## 4 · Как изменить часть изображения

`Load Image → VAE Encode → Set Latent Noise Mask → Unified KSampler → VAE Decode`

Подай маску в Set Latent Noise Mask. Белое перерисовывается, чёрное защищено. Начни с `denoise=0.35` и `refine_scale=1`. Для более сильных изменений увеличь denoise. Для img2img по всему кадру убери ноду маски. Если фон должен совпасть до пикселя, после VAE наложи результат на оригинал по маске. Само декодирование может изменить пиксели.

Начиная с 1.12.0 после завершения прохода при σ = 0 DDRK восстанавливает исходные ячейки латента там, где подготовленная статическая маска равна нулю. На мягких краях остаётся результат сэмплера. При динамической маске или промежуточной остановке восстановления нет.

## 5 · Если что-то пошло не так

| Симптом | Что проверить |
| --- | --- |
| Нет ноды | Найди первую ошибку импорта в логе сервера и проверь окружение Python. |
| Шум или блеклый кадр | Проверь тип модели, LoRA, VAE и встроенный guidance. Начни с родного разрешения и neutral. |
| Мало VRAM | Одно изображение, balanced, refine_scale 1. Увеличение в 1.33 раза даёт в 1.77 раза больше площади. |
| Сменился интегратор | Включи debug_mode и посмотри в консоли замены на малом числе шагов. |
