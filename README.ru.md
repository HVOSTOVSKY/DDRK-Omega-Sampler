![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · **Русский** · [日本語](README.ja.md) · [简体中文](README.zh.md)

# DDRK Omega Sampler

**DDRK Omega — набор нод для сэмплирования в ComfyUI.** Если ты переключаешься между SDXL и FLUX, то наверняка хоть раз ловил себя на мысли «Так-с, а сколько шагов тут надо было ставить и какой CFG?» DDRK умеет подобрать стартовые настройки и показывает, что именно выбрал.

Поддерживаются **Flow Matching** и **EDM**. Новую модель удобно попробовать через **Auto**. Когда результат устроит, можно оставить эти настройки или перейти на **Unified KSampler**, чтобы вручную настроить алгоритм, перерисовать часть кадра по маске или добавить второй проход в большем разрешении.

## А на что это влияет?

Сэмплер определяет, как из шума постепенно получается изображение. Даже при одинаковых десяти шагах их можно распределить по-разному. Где-то лучше прорисуются пряди волос, а где-то поменяется и сама композиция. Алгоритм **HC3** использует предыдущие предсказания модели, чтобы уточнить следующий шаг. Если они расходятся, он уменьшает поправку. Обычно на один шаг хватает одного вызова модели.

Если интересно, [вот сравнения на одинаковых seed](docs/validation.ru.md). А в документации есть [схемы подключения](docs/guide.ru.md) и [справочник по настройкам](docs/reference.ru.md).

**[Auto · из текста в изображение](example_workflows/DDRK%20Omega%20Auto%20-%20text%20to%20image.json)**　·　[SamplerCustom · расширенная схема](example_workflows/DDRK%20Omega%20-%20SamplerCustom%20%28advanced%29.json)

## Первый запуск

1. Установи DDRK по инструкции ниже и открой схему Auto в ComfyUI. Выбери свой чекпойнт.
2. Оставь **0** в `steps` и `cfg`. Подключи выход `settings` к **Preview Any**.
3. Запусти генерацию. Посмотри, какое семейство, число шагов, CFG и расписание выбрала нода.

<details>
<summary>Установка и обновление</summary>

В каталоге ComfyUI выполни один раз

```bash
git clone https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler.git custom_nodes/ddrk-omega-sampler
```

Для обновления этой копии выполни `git -C custom_nodes/ddrk-omega-sampler pull --ff-only`. Перезапусти ComfyUI и найди **DDRK Omega Auto**.

</details>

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
