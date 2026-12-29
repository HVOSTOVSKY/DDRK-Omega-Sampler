![DDRK Omega Sampler for ComfyUI](docs/brand/omega.webp)

[English](README.md) · **Русский** · [日本語](README.ja.md) · [简体中文](README.zh.md)

[Руководство](docs/guide.ru.md) · [Справочник нод](docs/reference.ru.md) · [Сравнения и тесты](docs/validation.ru.md)

# DDRK Omega Sampler

Один сэмплер ComfyUI для **Flow Matching** и **EDM**. При смене чекпойнта можно оставить ту же ноду сэмплера. Auto покажет, какие настройки выбрал для каждого запуска.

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
