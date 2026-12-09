# WikiGPT from Scratch

**Русский** · [English](README.en.md)

Учебная GPT-модель на PyTorch для продолжения английского текста. Проект охватывает весь цикл: обучение byte-level BPE, подготовку WikiText-103, обучение с нуля, оценку perplexity и генерацию. Внутри одной архитектуры можно переключать ручной расчёт каузального внимания и PyTorch SDPA.

На **RTX 2070** вариант SDPA прошёл те же **5000 шагов** за **84,01 с** вместо **115,13 с**. Test loss у обеих версий около **5,6028**.

## Архитектура

```mermaid
flowchart TD
    A["Вход · до 256 токенов"] --> B["Эмбеддинги токенов и позиций · 128"]
    B --> C["4 блока Transformer · 4 головы в блоке"]
    C --> D["LayerNorm и линейный слой"]
    D --> E["Logits следующего токена · словарь 8192"]
```

Это decoder-only Transformer с **2 929 920 параметрами**. В каждом блоке две остаточные ветки с предварительной нормализацией. Первая выполняет каузальное self-attention, вторая — MLP с GELU. Ручная версия явно вычисляет оценки, накладывает маску и применяет softmax. Версия SDPA вызывает `torch.nn.functional.scaled_dot_product_attention` с `is_causal=True`.

## Данные и обучение

Использован сплит `wikitext-103-raw-v1` из WikiText-103 (Merity и др.). Byte-level BPE обучается на train. После каждой непустой строки добавляется `[EOS]`. Модель получает окна по 256 токенов и предсказывает следующий токен в каждой позиции. В эксперименте использовано **20 000 000** токенов train, **283 756** validation и **324 436** test. [Карточка датасета и лицензирование](https://huggingface.co/datasets/Salesforce/wikitext) · [Статья Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)

| Настройка | Значение |
|---|---:|
| Seed | 42 |
| Размер батча | 16 |
| Шаги обучения | 5000 |
| Оптимизатор | AdamW |
| Максимальный learning rate | 0,0003 |
| Warmup | 200 шагов |
| Learning rate после косинусного спада | 0,00003 |
| Точность на CUDA | FP16 autocast с GradScaler |

## Результаты эксперимента

Обе модели стартовали с одинаковых начальных весов и сделали по 5000 обновлений AdamW. Замеры получены на Windows с Python 3.13.2 и PyTorch 2.14.1+cu126. Validation и test loss усреднены по целевым токенам во всех полных окнах соответствующего сплита.

| Показатель | Manual Attention | SDPA |
|---|---:|---:|
| Forward pass | 5,157 мс | **2,792 мс** |
| Обучающий шаг | 20,727 мс | **14,662 мс** |
| Training loss последнего батча | 5,475555 | 5,475606 |
| Validation loss | 5,611425 | 5,611441 |
| Test loss | 5,602811 | 5,602818 |
| Test perplexity | 271,1876 | 271,1895 |
| Полное время запуска `train.py` | 115,13 с | **84,01 с** |

SDPA ускорил прямой проход в **1,85×**, обучающий шаг в **1,41×** и полный запуск `train.py` в **1,37×**. Полный запуск включает загрузку данных, обучение, валидацию и сохранение весов. В `src/benchmark.py` максимальная абсолютная разница FP32 logits на одних и тех же входах и весах составила **1,43 × 10⁻⁶**. Замеры скорости выполнялись после 10 разогревочных итераций и усреднялись по 50 прямым проходам или 20 обучающим шагам. [Точные метрики и условия теста](reports/metrics.json)

### Графики обучения

По 500 замеров на модель, каждый десятый шаг. Светлые линии показывают loss отдельных батчей, выделенные — скользящее среднее по 15 замерам. Кривые двух моделей почти накладываются друг на друга.

[![Training loss для Manual Attention и SDPA](reports/training_loss.png)](reports/training_loss.png)

Обе модели использовали одинаковый warmup и косинусный спад learning rate.

[![Learning rate для Manual Attention и SDPA](reports/learning_rate.png)](reports/learning_rate.png)

[История Manual Attention в CSV](reports/manual_history.csv) · [История SDPA в CSV](reports/sdpa_history.csv)

### Пример генерации

Обе модели получили промпт `The history of the Roman Empire` и выдали одинаковый текст при temperature 0,7, top-k 40 и seed 42.

> The history of the Roman Empire . The A. Lolo is the first two and his gest @-@ century .

Продолжение теряет связь с темой и содержит грамматические ошибки и артефакты пунктуации. Результат показывает поведение на одном промпте. [Вывод Manual Attention](reports/manual_generate.txt) · [Вывод SDPA](reports/sdpa_generate.txt)

## Запуск на Windows

Выполняйте команды из корня проекта. Для GPU нужна сборка PyTorch с CUDA. [Установка PyTorch](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/wikigpt-from-scratch.git
cd wikigpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data.py
python src/benchmark.py
python src/train.py
python src/evaluate.py
python src/generate.py
```

`data.py` скачивает датасет и создаёт токенизатор и тензоры в `data/`. После обучения `evaluate.py` считает loss и perplexity на test, а `generate.py` загружает тот же checkpoint и продолжает встроенный промпт.

По умолчанию выбран SDPA с `data/checkpoint_sdpa.pt`. Для ручной версии установите `use_sdpa: false` и `checkpoint_path: data/checkpoint_manual.pt` в `config.yaml`. Для прогона с нуля используйте новый путь или предварительно сохраните старый checkpoint в другом месте. Подготовленные данные и веса хранятся локально. [Конфигурация Manual Attention](reports/config_manual.yaml) · [Конфигурация SDPA](reports/config_sdpa.yaml)
