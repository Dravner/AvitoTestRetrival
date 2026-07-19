# Avito knowledge-base retrieval

Воспроизводимое локальное решение задачи ранжирования статей базы знаний.
Итоговая метрика — MAP@10, формат результата — `query_id,answer`, где
`answer` содержит десять уникальных `article_id`.

Готовый результат находится в [`answer.csv`](answer.csv).
Подробное описание для проверяющего: [`docs/SOLUTION.md`](docs/SOLUTION.md).

## Итог

| Метрика | Значение |
|---|---:|
| Random OOF MAP@10 | 0.763439 |
| Grouped OOF MAP@10 | 0.733704 |
| Финальный blended OOF MAP@10 | **0.763882** |
| OOF Recall@10 | 0.967000 |

Финальный score — rank-percentile blend:

- 90% ансамбля random-fold моделей с mean-softmax;
- 10% ансамбля grouped-fold моделей с median-rank;
- 5 folds × 3 seeds для каждого варианта.

Адаптивный disagreement gate был отклонён: nested OOF MAP@10 составил
`0.757192`, то есть оказался хуже простого фиксированного blend.

## Архитектура

1. HTML-aware разбор статей и смысловые чанки.
2. BM25+ по исходным русским словоформам.
3. Символьный TF-IDF `char_wb`, n-граммы 2–5.
4. Локальный dense retrieval по `Qwen/Qwen3-Embedding-0.6B`.
5. OOF centroids, query-kNN и label propagation.
6. Объединённый candidate pool с сохранением всех calibration positives.
7. CatBoostRanker с train-fold-only supervised признаками.
8. Ансамбль из 30 моделей: 15 random-fold и 15 grouped-fold.

Reranker и co-occurrence не входят в финальное решение: ablation не
подтвердил улучшения, поэтому их код и тяжёлые зависимости удалены.

## Входные данные

Положите предоставленные проверяющим файлы в:

```text
data/
  articles.f
  calibration.f
  test.f
```

## Полный запуск

```bash
python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml
```

Для полного пересчёта:

```bash
python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml \
  --force
```

## Офлайн-запуск

После первого скачивания модели:

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml
```

Для строгого офлайн-режима также установите:

```yaml
model:
  local_files_only: true
```

в `configs/qwen_embedding_06b.yaml`.

## Модель и compliance

- Модель: `Qwen/Qwen3-Embedding-0.6B`
- Revision: `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- Фактическое число параметров: `595,776,512`
- Лимит: `1,000,000,000`
- Лицензия: Apache-2.0
- Источник: <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>
- Инференс: локальный, без external embedding API

Число параметров вычисляется после загрузки модели через
`sum(parameter.numel() for parameter in model.parameters())`. Модели с
названиями `4B`/`8B` отклоняются до загрузки, а модели сверх лимита — после
фактического подсчёта параметров.

## Основные команды

Проверка модели:

```bash
python3 scripts/validate_embedding_model.py \
  --config configs/qwen_embedding_06b.yaml
```

Построение корпуса:

```bash
python3 scripts/build_corpus.py \
  --articles-path data/articles.f \
  --config configs/preprocessing.yaml \
  --output-dir artifacts/corpus
```

Финальная сборка `answer.csv` из уже обученных fold-seed моделей:

```bash
python3 scripts/build_final_answer.py \
  --config configs/final.yaml
```

Проверка формата:

```bash
python3 scripts/validate_submission.py \
  --config configs/final.yaml \
  --submission-path answer.csv
```

## Тесты

```bash
python3 -m pytest -q
```

Тесты проверяют HTML parsing/chunking, формулу BM25+, char retrieval, dense
search, отсутствие supervised leakage, наличие positives, OOF coverage,
детерминированность ансамбля и формат submission.

## Воспроизводимость

- фиксированные fold assignments;
- seeds: `42`, `52`, `62`;
- детерминированные tokenizer/chunking/candidate ordering;
- query-level нормализация score;
- все supervised calibration-признаки строятся OOF;
- test labels не используются;
- embeddings, индексы и модели кэшируются локально;
- артефакты не хранятся в Git.

Точная конфигурация финального LTR сохранена в
[`configs/ltr_selected.json`](configs/ltr_selected.json), а схема blend — в
[`configs/final.yaml`](configs/final.yaml).
