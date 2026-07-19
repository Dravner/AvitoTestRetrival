# Описание решения

```bash
python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml
```

Ожидаемый файл — `answer.csv`, SHA-256:

```text
7e923dc6b5b01f4fa5e1ceece6d9c9e9ae805ae20f9d5f665bfc8d0c12f76a6d
```

Pipeline автоматически проверяет checksum и формат `500 × 10`.

## 1. Обработка HTML

Формат `articles.f` сначала читается как Arrow IPC; структура не
предполагается по расширению файла.

HTML parser:

- удаляет `script`, `style`, CSS, JavaScript и скрытые технические элементы;
- сохраняет placeholders вида `<MONEY>`, `<DATE>`, `<ID>`;
- извлекает заголовок, параграфы, section headings, списки, таблицы,
  вкладки, спойлеры, подписи элементов интерфейса и ссылки;
- внутренние ссылки связывает с `article_id`;
- нормализует пробелы, не уничтожая полезный текст;
- сохраняет исходный HTML отдельно от `clean_text`.

Статья преобразуется в структурные блоки с `block_type`, `breadcrumb` и
`block_id`. Chunker сначала использует HTML-границы, затем предложения:

- целевой размер 180–300 токенов;
- overlap 40–60 токенов;
- предложение не разрывается без необходимости;
- в каждый чанк добавляются title и breadcrumb;
- короткая статья получает хотя бы один чанк;
- длинная статья не обрезается.

На предоставленном корпусе получено 793 статьи и 3470 чанков.

Код:

- `src/preprocessing/html_parser.py`
- `src/preprocessing/chunker.py`
- `src/preprocessing/corpus_builder.py`
- `scripts/build_corpus.py`

## 2. Retrieval и признаки

### BM25+

Основной лексический индекс использует нормализованные исходные русские
словоформы без агрессивного стемминга. Отдельные индексы строятся по title,
full text и chunks. Сохраняются score и rank каждого представления, максимум,
второй максимум и mean top-3 chunk scores.

### Char TF-IDF

Используется `char_wb`, n-граммы 2–5. Канал устойчив к:

- опечаткам;
- `авито доставка` / `авитодоставка`;
- лишним или отсутствующим пробелам;
- вариантам словоформ;
- написанию названий служб доставки.

### Dense retrieval

Модель `Qwen/Qwen3-Embedding-0.6B`, revision:

```text
97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
```

Инференс полностью локальный. Фактическое число параметров проверяется после
загрузки и равно 595,776,512. Документы кодируются по чанкам; начало длинной
статьи не используется как единственное представление.

Dense score включает title cosine, лучший/второй/третий chunk, top-3 mean,
margin и число чанков выше порога.

### Supervised query-to-query признаки

Используются:

- article centroids по calibration-запросам;
- char/word/Qwen query-kNN;
- sparse label propagation;
- article frequency только по train folds.

Для calibration эти признаки всегда OOF. Validation query, его label и его
validation fold не участвуют в построении соответствующего признака.

### Candidate pool

Объединяются top кандидаты BM25+, char TF-IDF, dense retrieval, centroids,
kNN и propagation. В calibration dataset принудительно сохраняются все
positives.

Candidate Recall@100:

- random folds: 0.990333;
- grouped folds: 0.986333.

## 3. Финальная модель

Одна строка LTR dataset соответствует паре `query_id–article_id`.
CatBoostRanker использует 104 признака:

- retrieval scores и ranks;
- reciprocal ranks;
- supervised OOF scores;
- query/article length;
- число chunks/blocks/sections;
- hyperlink counts;
- число каналов, вернувших статью;
- train-fold article frequency.

Параметры финального ranker зафиксированы в
`configs/ltr_selected.json`. Обучаются:

- 5 random-fold моделей × seeds 42, 52, 62;
- 5 grouped-fold моделей × seeds 42, 52, 62.

Итоговый score:

```text
0.90 × rank_percentile(random mean-softmax ensemble)
+ 0.10 × rank_percentile(grouped median-rank ensemble)
```

## 4. Проверка на calibration.f

Использовались два протокола:

1. Детерминированный multilabel-compatible random 5-fold.
2. Grouped 5-fold, в котором близкие/парафразные запросы находятся в одном
   fold.

Все predictions в calibration являются OOF: модель, обученная на запросе,
никогда не оценивает этот же запрос.

| Вариант | MAP@10 | Recall@10 |
|---|---:|---:|
| Random fold-seed ensemble | 0.763439 | 0.966 |
| Grouped fold-seed ensemble | 0.733704 | 0.966 |
| Финальный фиксированный blend | **0.763882** | **0.967** |

Адаптивный disagreement gate показывал более высокий результат при подборе на
тех же данных, но nested-проверка дала только 0.757192. Gate был отклонён.

## 5. Найденные ошибки и исправления

### HTML boilerplate и потеря структуры

Простой `BeautifulSoup.get_text()` смешивал таблицы, вкладки, заголовки и
служебные подписи. Исправлено структурным parser и HTML-aware chunking.

### Обрезка длинных статей

Передача полного текста с truncation теряла ответ в середине или конце.
Основной dense и lexical retrieval переведены на chunks; full text оставлен
дополнительным диагностическим представлением.

### Опечатки и слитное написание

Word retrieval плохо обрабатывал `авитодоставка`, переставленные пробелы и
опечатки. Добавлен char TF-IDF 2–5.

### Разные словоформы русского языка

Агрессивный stemming ухудшал точные термины и названия интерфейса. Основной
BM25 оставлен на исходных нормализованных словоформах; семантическое покрытие
даёт dense канал.

### Оптимистичная random CV

Random OOF был заметно выше grouped OOF, поскольку близкие пользовательские
формулировки могли попадать в разные folds. Для диагностики добавлен grouped
split, а в финальный score — небольшой grouped ensemble weight.

### Leakage supervised признаков

Centroids, kNN, propagation и frequency могут напрямую запоминать calibration
labels. Для каждого validation fold они строятся только на остальных folds.
Fold assignments сохраняются и переиспользуются всеми seeds.

### Переобучение сложного ensemble

Query-dependent gate улучшал non-nested метрику, но ухудшался в nested CV.
Оставлен простой фиксированный blend.

### Неэффективные тяжёлые ветки

Локальный reranker и co-occurrence не подтвердили улучшение в ablation.
Они удалены из финального репозитория, чтобы проверяющий не выполнял тяжёлые
вычисления, не влияющие на `answer.csv`.

## 6. Структура репозитория

```text
configs/       зафиксированные параметры каждого этапа
data/          README; входные .f не коммитятся
scripts/       CLI и orchestration
src/
  preprocessing/
  retrieval/
  embeddings/
  supervised/
  features/
  ltr/
  ensemble/
tests/         unit tests и leakage checks
answer.csv     воспроизводимый итог
```

## 7. Воспроизведение

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements-lock.txt

python3 -m pytest -q

python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml
```

Первый запуск скачивает open-source веса с Hugging Face. После скачивания
pipeline работает с `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. Никакие
запросы, статьи или labels не отправляются во внешние inference API.
