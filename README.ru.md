![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · **Русский** · [日本語](README.ja.md) · [简体中文](README.zh.md)　　[![Tests](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml/badge.svg?branch=ddrk_omega)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/actions/workflows/tests.yml)

**[Скачать 1.13.0](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip)**　·　[Руководство](docs/guide.ru.md)　·　[Настройки нод](docs/reference.ru.md)　·　[Сравнение картинок](docs/validation.ru.md)

**DDRK Omega — набор нод для сэмплирования в ComfyUI.** Если ты переключаешься между SDXL и FLUX, то наверняка хоть раз ловил себя на мысли «Так-с, а сколько шагов тут надо было ставить и какой CFG?» DDRK умеет подобрать стартовые настройки и показывает, что именно выбрал.

Поддерживаются **Flow Matching** и **EDM**. Новую модель удобно попробовать через **Auto**. Когда результат устроит, можно оставить эти настройки или перейти на **Unified KSampler**, чтобы вручную настроить алгоритм, перерисовать часть кадра по маске или добавить второй проход в большем разрешении.

## Новое в 1.13.0 · Arc

**best / Arc detail** сохраняет начало Balanced и уточняет детали в исходном разрешении. Krea 2 выполняет 4 шага Model и 6 шагов Arc, CottonMoss — 6 шагов Beta и 10 шагов Arc. Обе модели используют HC3 за один проход.

[Схема SDXL на четыре варианта](example_workflows/DDRK%20Omega%20-%20Arc%20study%20%28SDXL%29.json) · [Формулы и результаты](RESEARCH.md#arc-research-build)

**Схемы Auto** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Auto.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Auto.json)

Выбери `auto / checkpoint` для исходной сетки или `auto / checkpoint + Arc` для гибрида. Оставь шаги и CFG на нуле, чтобы сработал профиль.

**Сравнение трёх режимов Auto** · [Krea 2](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Krea2-Best.json) · [CottonMoss](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-CottonMoss-Best.json)

Используй поддерживаемый чекпойнт с исходным именем файла без патчей весов и LoRA. Выбери `model_type=auto / checkpoint`, `quality=best / Arc detail`, `steps=0`, `cfg=0` и `denoise=1`. Сравни три результата с одним сидом. Прежний Best остаётся доступен.

## Первый запуск

1. Распакуй [ZIP](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Omega-1.13.0.zip) в `ComfyUI/custom_nodes/` и перезапусти ComfyUI.
2. Открой [схему Auto](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json) в ComfyUI и выбери обычный чекпойнт SDXL.
3. Оставь `steps` и `cfg` на **0**. Запусти генерацию и посмотри, что вывела **Preview Any**.

[![SDXL → DDRK Omega Auto → VAE Decode + Preview Any](docs/brand/auto.svg)](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Auto.json)

Хочешь увидеть, что меняет расписание? В [схеме Karras и Angle](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/releases/download/V1.13.0/DDRK-Compare.json) обе ветки используют HC3, seed 5050, 25 шагов и CFG 6.

<details>
<summary>Установка и обновление</summary>

Для установки через Git выполни команду из папки ComfyUI. Если уже распаковал ZIP, оставь только одну копию DDRK.

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

Для обновления этой копии выполни `git -C custom_nodes/ddrk-omega-sampler pull --ff-only`. Перезапусти ComfyUI и найди **DDRK Omega Auto**.

</details>

## Другие пресеты и правка по маске

Новые режимы включаются вручную. В сохранённых схемах остаются прежние расписания.

| Задача | С чего начать |
| --- | --- |
| Ускоренная MOSS | Auto → `MOSS Image / short run` · HC3 · 10 шагов · CFG 2.5 |
| Qwen Image 2.1 Turbo | Auto → `Qwen Image 2.1 Turbo` · Euler · 8 шагов · CFG 1 · полный проход |
| Flow Matching · Tail / Sqrt | Сохранить первые шаги beta или перераспределить весь проход |
| EDM · Angle | Сравнить с Karras на своём чекпойнте |
| Inpainting | При финальной σ = 0 сэмплер восстанавливает ячейки латента там, где статическая маска равна нулю. |

## А на что это влияет?

Сэмплер определяет, как из шума постепенно получается изображение. Даже при одинаковых десяти шагах их можно распределить по-разному. Где-то лучше прорисуются пряди волос, а где-то поменяется и сама композиция. Алгоритм **HC3** использует предыдущие предсказания модели, чтобы уточнить следующий шаг. Если они расходятся, он уменьшает поправку. Обычно на один шаг хватает одного вызова модели.

**[Auto · из текста в изображение](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · расширенная схема](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

<details>
<summary>Какую ноду выбрать?</summary>

| Нода | Когда пригодится |
| --- | --- |
| Auto | Первое знакомство с моделью |
| Lite | Задать шаги, CFG и характер обработки |
| Unified KSampler | Настроить алгоритм и записать ход генерации |
| Sampler + Scheduler | Собрать свою схему SamplerCustom |
| Smart Config | Проверить распознавание модели |
| Flux Conditioning | Изменить веса токенов |

</details>

<details>
<summary>Подключаешь Turbo или Lightning LoRA?</summary>

Поставь `model_type` в `turbo / lightning / few-step`. Auto видит класс модели и может пропустить подключённую LoRA. Положительные значения шагов и CFG имеют приоритет.

</details>

---

[MIT](LICENSE) · [История версий](CHANGELOG.md) · [Исследования и авторы](RESEARCH.md) · [Issues](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues)
