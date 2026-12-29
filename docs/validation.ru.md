[English](validation.md) · **Русский** · [日本語](validation.ja.md) · [简体中文](validation.zh.md)

[DDRK Omega Sampler](../README.ru.md) · [Руководство](guide.ru.md) · [Справочник нод](reference.ru.md)

# Сравнения и тесты

## Как читать сравнения

[Данные 1.11.1](../abresult/results.csv) получены в тестах Элизиума на RTX 2070 8 ГБ. Внутри серии совпадают запрос, seed и разрешение. Меньший RMSE означает большее сходство с конкретным эталонным рендером. По этой метрике нельзя судить о сходстве лица с персонажем. Смотри и на сами изображения.

Эталон для FM получен на HC2 с учетверённым числом шагов. Для EDM использован RK4 с тем же числом шагов и четырьмя вызовами на полный шаг.

| Модель | CFG | Шаги | Вариант | RMSE · 5050 | RMSE · 505050 |
| --- | --- | --- | --- | --- | --- |
| Anima | 4 | 25 | HC3 | 0.114 | 0.202 |
| Anima | 4 | 25 | HC3 + ddrk_model_beta | **0.075** | **0.091** |
| Anima | 4 | 25 | HC3 + sigma_adapt 0.10 | 0.193 | 0.304 |
| Krea 2 | 1 | 12 | HC3 | 0.205 | **0.085** |
| Krea 2 | 1 | 12 | HC3 + ddrk_model_beta | **0.187** | 0.103 |
| Illustrious | 5 | 20 | Euler | 0.140 | 0.172 |
| Illustrious | 5 | 20 | HC3 | **0.099** | **0.167** |

На Anima beta помогла на обоих seed, на Krea 2 результат зависел от seed. На Illustrious HC3 оказался ближе к эталону, чем Euler. Для Qwen Image есть один запуск без эталона. Этого мало для общего рейтинга и оценки качества видео.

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

HC2 оценивает поправку по прошлым ответам модели и ограничивает наклон. HC3 использует следующий ответ, чтобы уточнить предыдущий шаг. Когда наклоны расходятся, он ослабляет экстраполяцию отдельно для каждого изображения. После скачка шума прежняя история для коррекции непригодна. Смотри `hc3_trust` в логе.

```text
rho = ‖r[n] − r[n−1]‖ / (‖r[n]‖ + ‖r[n−1]‖)
trust = 1 − rho
```

[HC2](../RESEARCH.md#the-hc2-integrator) · [HC3](../RESEARCH.md#the-hc3-integrator-1110) · [Вывод формул и авторы · EN](../RESEARCH.md)

## Как повторить проверку

Сохрани схему, ревизию модели, веса LoRA, seed, размер и батч. Выключи случайные эффекты и второй проход. В Unified задай `smart_defaults=false`, `auto_optimize=false`, `debug_mode=true`. Поменяй одну настройку и сравни число вызовов, время, детали и артефакты на нескольких seed.

Запускай из корня репозитория в окружении Python для ComfyUI. Тесты работают на CPU.

```bash
python -m pip install pytest
export COMFYUI_PATH=/path/to/ComfyUI
python -m pytest -q -rs
python tests/bench_analytic.py
```

Если тесты пропущены, проверь COMFYUI_PATH. Аналитический тест измеряет ошибку относительно известного решения. Уменьшенные SD 1.5 и FLUX со случайными весами проверяют реальный путь ComfyUI. В тесте FLUX выделенная область меняется, а отклонение защищённого латента должно быть меньше 1e−5.

Проверь логи на личные данные. Приложи настройки, текст ошибки или пару изображений к [сообщению об ошибке](https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler/issues).
