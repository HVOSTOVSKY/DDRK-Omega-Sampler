[English](reference.md) · **Русский** · [日本語](reference.ja.md) · [简体中文](reference.zh.md)

[DDRK Omega Sampler](../README.ru.md) · [Руководство](guide.ru.md) · [Сравнения и тесты](validation.ru.md)

# Справочник нод

## Ноды и разъёмы

Первые три ноды принимают `model`, `positive`, `negative`, `latent_image` и возвращают новый `LATENT`. Имена совпадают с интерфейсом ComfyUI. Если не указано иное, начальные значения в таблицах относятся к Unified.

**DDRK Omega Auto (one-click)**<br>
Дополнительный выход settings (STRING). quality и model_type задают пресет. Здесь steps и cfg по умолчанию равны 0.

**DDRK Omega Lite**<br>
seed, steps, cfg, quality и character. Полный denoise. Расчёт выполняет Unified.

**DDRK Omega Unified KSampler (advanced)**<br>
Объединяет сэмплер, расписание, второй проход и диагностику. Принимает noise_mask в словаре латента.

**DDRK Omega Sampler**<br>
SAMPLER → SamplerCustom.sampler. Seed, CFG и условия задаются в SamplerCustom.

**DDRK Omega Scheduler**<br>
MODEL → SIGMAS → SamplerCustom.sigmas. Подай одну и ту же модель в обе ветки.

**DDRK Omega Smart Config**<br>
model + latent_image → family, hint, guidance_embed и рекомендуемые параметры. Генерацию не запускает.

**DDRK Flux Conditioning**<br>
CONDITIONING → CONDITIONING. Поставь после текстового энкодера. Начни сравнение с исходных значений.

## Сэмплирование

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `seed` | 0 | Зафиксируй для сравнения. Сохрани размер и форму батча. |
| `steps` / `cfg` | 20 / 5 | Число шагов и сила ведения по запросу. Встроенный guidance может задаваться отдельно. |
| `denoise` | 1.0 | Меньшее значение использует конец траектории и сохраняет больше исходной структуры. |
| `integrator` | hc3 | hc3, hc2, euler, heun, rk4 или auto. Стоимость см. ниже. |
| `smart_defaults` | false | Подбирает алгоритм, расписание и эффекты по семейству. Для ручной настройки выключи. |
| `auto_optimize` | true | Ограничивает эффекты на FM при малом числе шагов. Для сравнения отключи. |

Euler, HC2 второго порядка и HC3 обычно тратят один вызов модели на шаг, Heun до двух, RK4 до четырёх. При ≤6 шагах остаются HC2, HC3 или Euler. На EDM при 7–10 шагах RK4 заменяется на Heun. Точное число вызовов смотри в логе.

## Расписания шума

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `scheduler_type` | `ddrk_auto` | Для FM расписание модели, для EDM Karras. У ноды Auto свои правила. |
| `flow_shift` / `auto_flow_shift` | 3 / false | Сдвиг для собственных расписаний FM вручную или по размеру. Модельные расписания берут сдвиг из модели. |
| `beta_a` / `beta_b` | 2 / 1 | Меняют форму только ddrk_beta. |
| `warmup_steps` | 0 | Корректирует начало линейного FM при steps > 4. |

`ddrk_model` → ComfyUI `simple` · `ddrk_model_beta` → ComfyUI `beta` (0.6, 0.6)

Lite и Auto для обычных изображений FM выбирают model beta при CFG ≥ 1.5. При повторах сигм или неверной длине таблицы смотри сообщение о замене расписания в консоли. Для turbo и FM-видео Auto берёт расписание модели.

**FM** · `ddrk_flow_linear` (линейное) · `ddrk_cosine` (cos) · `ddrk_beta` (a, b) · `ddrk_fewstep` (4–8) · `ddrk_flow_cosmos` (Cosmos)

**EDM** · `ddrk_edm_karras` (ρ = 7) · `ddrk_edm_simple` (exp) · `ddrk_edm_poly` (квадратичное)

## Поправки и история шагов

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `hc2_max_order` | 2 | Для третьего порядка HC2 нужны история и дополнительный вызов при старте. |
| `limiter_kappa` | 1 | Ограничивает поправку наклона. При пересвете попробуй 0.5–0.7. |
| `hc2_space` | ve | flow меняет параметризацию FM. На EDM не влияет. |
| `hc2_corrector` | 0 | Дополнительный вызов выше порога поправки. Ноль отключает. |
| `hc2_free_corrector` | false | Уточняет прошлый шаг по следующему вычислению. |
| `sigma_adapt` | 0 | Перераспределяет промежуточные уровни шума. В проверенных пресетах выключено. |
| `momentum_beta` | 0 | Экстраполяция наклона только на шагах Euler. |

## Шум и повторные шаги

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `sde_strength` / `sde_seed` | 0 / −1 | Дополнительный шум на FM. Для сравнения задай отдельный seed. Форма батча влияет на выборку. |
| `s_churn` / `s_noise` | 0 / 1 | Интенсивность churn на EDM и множитель шума. Нулевой churn отключает эффект. |
| `s_tmin` / `s_tmax` | 0 / 999999 | Интервал сигм для churn. |
| `restart_repeats` / `restart_steps` | 0 / 3 | Число возвратов к шуму и шагов на повтор. Пробуй без SDE. |
| `restart_t_min` / `restart_t_max` | 0.10 / 0.35 | Нижняя и верхняя границы в долях максимальной сигмы. Нижнего порога нужно достичь до финального нуля. |

## Фактура и второй проход

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `sharpness` | 0 | Финальная резкость только на FM. Проверь ореолы на границах. |
| `saber_fusion` / `content_aware` | 0 / true | Сила сглаживания SABER и учёт границ. При нулевом весе сглаживания нет. |
| `saber_mode` | auto | image или video. Автоматически выбирает video для 5D с несколькими кадрами. |
| `use_ema_saber` / `ema_decay` | true / 0.7 | Временное усреднение на видео и коэффициент затухания. |
| `dyn_thresh_percentile` | 1 | Срезает пики в конце без общей перенормировки. 1 отключает. |
| `latent_rescale` | 0 | Смягчает выбросы латента отдельно для каждого изображения. CFG сохраняется. |
| `refine_scale` | 1 | Выше 1 увеличивает латент и запускает второй проход. В Lite FM best стоит 1.33. |
| `refine_denoise` / `refine_steps` | 0.35 / 5 | Сила изменений и шаги на большем холсте. Для второго прохода Lite берёт max(4, round(0.4 × steps)). |
| `debug_mode` / `debug_tag` | false / "" | Сохраняет JSON, CSV и сводку с меткой в каталог вывода ComfyUI. |

## Flux Conditioning

| Поле | По умолчанию | Действие |
| --- | --- | --- |
| `conditioning` | CONDITIONING | Текст после энкодера с необязательной attention_mask. |
| `pad_attenuation` | 0 | Ослабляет заполнители только при наличии маски внимания. |
| `active_gain` / `norm_equalize` | 1 / 0 | Усиливает активные токены и приближает их нормы к средней. |
| `front_scale` / `mid_scale` / `end_scale` | 1 / 1 / 1 | Веса трёх частей последовательности по позиции токенов. |
| `report` | true | Выводит число токенов и их нормы в консоль. |

[ddrk_omega/sampler.py](../ddrk_omega/sampler.py) · [Auto / Lite / Unified](../tests/test_nodes.py)
