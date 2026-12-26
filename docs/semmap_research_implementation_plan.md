# СемКарта: пошаговый план реализации исследования в коде

Дата: 26.12.2026. Статус: **проект реализации**, не отчёт о новых выполненных расчётах.

База разработки: [PR #29](https://github.com/SemanticMap/semgraphex/pull/29), ветка feature/text-corpus-joint-catalog, ревизия 2b2d7a4fc14f5f3f24188757a174b32964370c93. PR остаётся открытым. Настоящий документ продолжает [text_multiscale_research_roadmap.md](text_multiscale_research_roadmap.md) и [text_joint_catalog.md](text_joint_catalog.md), а не заменяет их контракты. Старые H1–H6 в [AGENTS.md](../AGENTS.md) относятся к Haken-coarsening; ниже D-H1–D-H4 — гипотезы диссертационного плана, E1–E4 — следующий векторно-динамический эксперимент. Не смешивать одноимённые гипотезы.

**Операционная спецификация следующего опыта:** [SVD–Wishart–nSBM–PF/VAMP: пошаговый план по модулям, тестам и артефактам](svd_vector_dynamics_implementation_plan.md). Она уточняет этапы P0–P6, фиксирует параметры пилота и имеет приоритет над прежними иллюстративными настройками для этого опыта. P7 остаётся отдельной задачей.

## 0. Научная цель и границы

Центральная гипотеза: большие семантические сети обладают многоуровневой организацией, проявляющейся в существовании воспроизводимых структурных уровней, сохраняющихся при изменении масштаба сети.

* D-H1 — предпочтительность вложенной статистической модели относительно плоской при сопоставимом бюджете обучения; MDL и отложенный прогноз.
* D-H2 — устойчивость при изменении выборки, масштаба, параметров и источника данных.
* D-H3 — интерпретируемые повторяющиеся формы, независимая структурно-информационная и динамическая проверка; измеримая полная стоимость кодирования.
* D-H4 — согласованное семейство графонных/графексовых моделей и сохранение существенных статистик.

Ближайший эксперимент E1–E4 выполняется на том же корпусе, из которого получены независимые лексические сети:

| ID | Проверяемое утверждение | Основное свидетельство | Что НЕ считается доказательством |
|---|---|---|---|
| E1 | В геометрии лексических векторов есть устойчивые нетривиальные масштабы организации | Неструктурированный/плоский контроль, независимые refit, устойчивые уровни | Колено спектра SVD или число кластеров одного запуска |
| E2 | Эти структуры согласуются со структурными уровнями Text/ConceptNet | ARI/AMI, VI, парная ко-кластеризация, семантическое обогащение сверх matched null на общих идентификаторах и масштабах | Равенство числа блоков; совпадение номеров кластеров |
| E3 | Блоки сохраняют медленные процессы лучше контрольных разбиений | Перекрытие поднятых медленных подпространств, ошибка многошагового прогноза | Сохранение стационарной меры по построению |
| E4 | Смена масштаба допускает единое перемасштабирование динамики в измеримом диапазоне | Один коэффициент времени на масштаб, предсказание независимых мод/лагов, сравнение с альтернативами | Три почти одинаковых отношения числа блоков, один log-log R² |

Первичный вариант векторизации — PPMI-SVD с симметричным распределением sqrt(Σ); собственный GloVe — сопоставимый альтернативный метод, предобученный GloVe — отдельная внешняя ветка. Выбор первичного варианта — рабочее решение, которое фиксируется до confirmatory test. Не утверждаем, что SVD всегда лучше GloVe. Геометрия, nSBM-иерархия, фрактальность, динамическое подобие и реальное сжатие — разные свойства.

## 1. Отправная точка: что уже есть

По ранее рассмотренным отчётам (не повторная проверка первичных файлов):
* опубликовано 100 документов: 24 полных occurrence-архива и 76 с ограничением 150 млн записей рёбер; compact sources должны проверяться заново перед запуском;
* ConceptNet-10k: кандидатная иерархия train-fit 19 → 6 → 3 → 1 и преимущество MDL относительно DC-SBM около 675 бит; два нулевых ансамбля, Holm p=0,02. MRR-эффект мал и неоднороден по отношениям; отдельный full-fit 22 → 7 → 3 не эквивалентен этому train-fit;
* ConceptNet-100k: 94 → 28 → 8 → 2 нетривиальных блока; полная подтверждающая проверка H1 ещё требуется;
* Colab 23 PILOT: 6 из 8 задач обработаны, 2 skipped_budget. Малый Text (718 лексем) дал 53 → 21 → 8 → 3, ΔMDL +7,31%, MRR 0,3053 → 0,4719, но без nulls. Средний Text не показал прироста MRR. Два больших Text-графа не влезли в лимит 1 млн рёбер;
* предыдущий GloVe/Wishart: 46 persistent lineages, но выявлены артефакты OOV/дубликатов; прежние Wishart-словари и тесты самоподобия не дали достаточного подтверждения D-H3.

Это зафиксированные исходные наблюдения, а не новые результаты. Не подгонять правила/пороги под эти числа. Смысл уровней пока неизвестен: nSBM группирует статистические роли, а не обязательно тематические классы.

### 1.1. Аудит кода на базовой ревизии

| Существующий модуль | Что переиспользовать | Что предстоит |
|---|---|---|
| src/semmap_haken/text_corpus_catalog.py | build_catalogue, open_verified_catalogue, verify_catalogue_sources | повторный аудит 100 документов, staging компактных файлов |
| text_joint_views.py | CorpusGraphInput, load_corpus_research_input, точные компактные projection views | отдельное хранение exposure, multiplicity, document support |
| text_independent_graph.py | lexeme_uri, load_independent_text_graph, NFC lowercase lemma/fallback surface, ordered position joins | выделить переиспользуемый поток tokens / pair counts без лимита графовых рёбер; не обходить лимит молча |
| text_joint_experiment.py | run_joint, task planning, source contract, split, checkpoint_hook | общие identity, schedule, сравнение с векторной веткой; не переписывать оркестратор |
| hypothesis/graph.py | TypedGraph, p_sample (удаляет изоляты), edge_dropout | адаптер derived kNN с явной симметрией, единый ID-манифест |
| hypothesis/runner.py | H1Config, run_h1, split и matched restarts | раздельная проверка геометрических нулей и предиктивной утечки; калиброванный constrained null |
| hypothesis/observation.py, splits.py, nulls.py | support, групповой split, typed degree/null logic | риск-сеты для новых представлений; диагностика смешивания |
| text_hierarchy_compare.py | Hierarchy, checked_hierarchy, compare_hierarchies, load_nsbm_hierarchy | сравнение невложенных Wishart partitions отдельным интерфейсом; семантические карточки |
| wishart_gpu.py | cuda_cosine_neighbors, cupy_cosine_neighbors, resolve_device | проверить точность и контракт расстояния; адаптер точек вместо графовых фигур |
| wishart_hierarchy.py | существующий graph dictionary / contraction / transition artifacts | НЕ подменять кластеризацию векторов стягиванием точных графовых фигур |
| hypothesis/projection.py | estimate_block_kernel, finite W projection, block masses | exposure-aware, degree-corrected и held-out модель; S/I сейчас not estimated |
| operators.py, modes.py, dynamics.py | sparse линейные диагностики | отдельно reversible geometry diffusion и directed observed transition, weighted projections |
| notebooks/23_text_joint_multiscale_t4_l4_colab.ipynb | паттерн notebook-first, библиотечный backend, NEW/RESUME | отдельный тонкий ноутбук для векторного цикла |

Пути модулей без префикса в таблице относятся к src/semmap_haken/. Проверены документация и ключевые интерфейсы на базовой ревизии, а не все функции и CI. Новые пути ниже обозначены как **предлагаемые**. Названия следующих PR и конфигураций рабочие, не существующие файлы.

## 2. Архитектурное решение

Не вводить новый сервис, БД или framework. DuckDB — локальная проверяемая витрина к неизменяемым Parquet; данные вычислений — локальный SSD; Python/NumPy/SciPy sparse и текущий graph-tool; Git — код/конфиги; Google Drive — долговременные данные и контрольные точки. Не включать идентификаторы частных файлов, сырой корпус и лицензируемые внешние данные в публичный Git.

Пайплайн:

    verified compact corpus + immutable manifest
      → grouped document split, train vocab
      → sparse word-context counts
      → PPMI/SVD and matched GloVe baseline
      → embedding audit and sparse kNN
      → Wishart partitions / nSBM hierarchy
      → comparison with original Text and ConceptNet
      → semantic audit and stability refits
      → geometric diffusion / held-out token transitions
      → coarse dynamics and scale tests
      → independent full MDL coding and finite W model
      → evidence ledger (E1–E4, D-H1–D-H4)

### 2.1. Предлагаемая структура кода

    src/semmap_haken/vector_research/
      __init__.py
      config.py          # typed config, validation, run contract
      corpus.py          # document split, verified token stream, vocab
      counts.py          # sparse counts, per-document sufficient statistics
      svd.py             # PPMI, solver, balanced factors, diagnostics
      glove.py           # optional baseline adapter, no second tokenization
      geometry.py        # audit, kNN, derived affinity and TypedGraph
      partitions.py      # direct Wishart + nSBM adapter
      compare.py         # scales, coverage, lineage, matched nulls
      semantics.py       # block profiles, audit exports
      transitions.py     # observed transition operators and exposures
      reduction.py       # mass-weighted coarse operators, slow subspaces
      scaling.py         # scale curves, time-rescaling tests
      coding.py          # token code experiment, complete cost
      runner.py          # DAG, stage/replicate checkpoints, evidence
      cli.py             # plan / run / resume / report
    configs/vector_research_smoke.yaml
    configs/vector_research_pilot.yaml
    configs/vector_research_confirmatory.yaml
    notebooks/24_vector_multiscale_research_colab.ipynb
    tests/test_vector_*.py
    docs/vector_research_protocol.md

Reuse before adding: if a shared helper already exists on the integration revision, extend it instead of creating parallel implementations. Move only the smallest validated pieces to common helpers. Preserve compatibility of old notebook 23 and run schemas. No production code change is part of this planning PR.

## 3. P0 — source integrity, cohort and preregistration

### P0.1. Проверка корпуса и восстановление компактных представлений

- [ ] Через open_verified_catalogue() проверить опубликованность, SHA-256 исходных occurrences.parquet и assertions.parquet, совместимость snapshot/tokenizer, уникальность document_key и отсутствие дублей. Если каталога нет, собрать через существующий text_corpus_catalog. Сохранить ожидаемые и фактические количества документов; 100/24/76 — прежние наблюдения, не hard-coded assertion.
- [ ] Считывать occurrences всех допущенных документов, включая OOV, unmapped, стоп-слова; порядок по occurrence_id, токен определяется lower(nfc_normalize(coalesce(nonempty lemma, surface))). Не считать идентичные леммы уникальными смыслами.
- [ ] Восстановить ConceptNet-проекцию без чтения гигантских capped edges_part. Для assertion a→b полный вклад в документе равен n_d(a)n_d(b) минус n_d(a) при a=b. Хранить unique assertion presence, pair counts, weight и support раздельно. Не выдавать ConceptNet-проекцию за независимую текстовую сеть.
- [ ] Для документа сохранить SHA, word_count, full/capped/unknown state, архивные/вычисленные counts, доступность compact sources, ошибки. Отдельная проверка полной сохранности edge archive нужна только для claims о нём.
- [ ] Выпустить corpus_audit.json и documents.parquet. Входные данные read-only. При ошибке хеша или неполном наборе исходных occurrences/assertions исключить/остановить с явным статусом; не использовать частичный граф как полный.

Тесты: синтетические full/capped дают одинаковые восстановленные count/projection при одинаковых compact sources; неправильный хеш и дубль запрещены; проверка подсчёта self-pairs, направлений, междокументного отсутствия рёбер и совместимости версий.

### P0.2. Разбиения и идентичность

- [ ] До любых статистик обучения группировать дубли и связанные документы. Split по document_group_id, не по токенам; пилот 60/20/20 документов с балансом длины/тематики где метаданные доступны. Не требовать точных 60/20/20 при неделимых группах; публиковать реальные доли и token counts. Независимые домены/корпуса использовать отдельной внешней репликацией.
- [ ] Детерминированные term_id по лексической идентичности только TRAIN; vocab.parquet(term_id, lexeme_uri, lemma, train_count, train_doc_freq, eligible, exclusion_reason). Одинаковый vocabulary для основного сравнения SVD/GloVe/Text. ConceptNet URI не склеивать с lexical IDs; отдельный audit mapping с one-to-many, ambig/OOV. Freeze normalization и vocabulary policy.
- [ ] Задать первичный объект леммы; отдельные чувствительности surface, bigram/trigram (явные границы и overlap), stopword/min_count, direction, context window. Не строить n-граммы поверх удалённых слов и не соединять документы. Исходная матрица/тестовая экспозиция не зависят от найденных кластеров.
- [ ] Протокол preregistration.yaml: гипотезы, primary metrics, null families, minimum coverage, practical effect/margin, правила остановки, размеры выборок, multiplicity family, seed tree, tuning vs confirmatory. Пилот выбирает ресурсные параметры/порог, затем новый confirmatory RUN_ID с замороженными правилами; TEST не участвует в подборе rank, k, масштаба и порогов.

DoD P0: аудит всех доступных документов, сквозной воспроизводимый ID и один неизменяемый split; тестовые токены не участвуют в train vocabulary/counts. Все пропуски отражены. При недостатке данных явно inconclusive.

## 4. P1 — разреженные статистики и векторизация

### P1.1. Общая матрица co-occurrence

- [ ] Выделить из text_independent_graph.py нормализацию и bounded within-document positional join в общий внутренний helper (без изменения старого результата). Сначала хранить per-document pair counts, затем агрегировать split/train/validation/test по независимым группам. Предпочитать offset-join для lag=1..w; не материализовывать декартово произведение повторов ConceptNet.
- [ ] Основное представление X: строки target term, столбцы context term, w=5 (пилот), исходные directed unit-count пары как у Colab 23, симметричное X=C+Cᵀ; сравнения window=20, вес 1/distance, ordered contexts и при наличии dependency contexts. Сохранять ordered source counts отдельно; X_ij = forward weighted count + transposed contribution при симметризации, диагональ удваивается корректно. Для count-only forward проверка sum_d sum_{k=1..w} max(0,L_d−k) до фильтрации; для symmetric weighted — удвоенный взвешенный аналог. Отдельно учесть отброшенную массу при min_count/OOV.
- [ ] Лексические исходные directed graphs строить на всех пригодных tokens через существующий loader или адаптер к агрегированным статистикам; не использовать kNN граф как исходные co-occurrence данные. Частота, количество различных пар и число документов — три разные величины.
- [ ] Хранить CSR (индексы, indptr, values) с coalesced sorted duplicates, shape, dtype, marginals, nnz, SHA, документы/окно/weight policy. Integer counts аккумулировать int64/HUGEINT с проверкой overflow, weighted float64. Запрет dense |V|². Если требуется out-of-core, сохранять локальные sorted Parquet shards по row bucket; объединять суммы до глобальной PPMI, не усреднять PMI отдельных документов.
- [ ] Ресурсный preflight: число candidate pairs O(w·tokens), прогноз nnz, объём CSR и solver workspace; ограничение на локальный scratch, SQL memory/threads, пакетное построение. Если невозможно построить полный граф заданного представления — new explicitly sampled graph, а не скрытый prefix; отдельно помечать exploratory subset.

Тесты: короткие токены [a,b,a] и второй документ с теми же словами, окно 1/2, обе симметрии, diagonal, distance weights, boundary/cap, identical train counts при изменении test. Параметры из notebook и CLI должны давать один digest.

### P1.2. Сбалансированное SVD (основная ветка)

Пусть X≥0, r_i=Σ_j X_ij, c_j=Σ_i X_ij, N=Σ_ij X_ij. Для наблюдаемых X_ij>0:

    q_j = c_j^β / Σ_j c_j^β
    M_ij = max(0, log(X_ij/r_i) − log(q_j) − log(k_shift))
    M ≈ U_d diag(s) V_d^T
    E_word(α) = U_d diag(s^α)
    E_context(α) = V_d diag(s^(1−α))

Первичный вариант β=1, k_shift=1 (PPMI), α=0.5. Анализ чувствительности β=0.75 и shift=5, α={0,0.25,0.5,0.75,1}; rank={50,100,200}, основной 100 если shape/rank допускает. Параметры — предлагаемые, фиксируются после пилота на validation. Не путать α с параметром GloVe, степень Σ — не масштаб coarse-graining.

- [ ] Рассчитывать PPMI только по ненулевым наблюдениям, implicit zeros остаются 0; coalesce, удалить explicit zeros; обработать нулевые строки, контексты и невалидные значения. Сохранить потерянные tokens/rows и статистику редких counts.
- [ ] Основной solver sklearn.utils.extmath.randomized_svd над CSR (seed, oversampling=10–20, n_iter=4–7 как pilot defaults); альтернативный scipy.sparse.linalg.svds для проверки точности на небольшой матрице. Dense scipy.linalg.svd только на малом тесте. Не вычислять M^T M и не делать toarray() на реальных данных.
- [ ] Вычислить E_word=U*sqrt(s), E_context=V*sqrt(s) по сохранённым факторам; сохранять раздельно. E_word+E_context — дополнительная ветка только при одинаковом выравненном vocabulary. Сравнить raw и L2-нормированные векторы; нулевые строки и численно нулевые сингулярные значения маскировать. Не использовать TruncatedSVD.fit_transform как U*sqrt(s): он возвращает U*s (приближённо).
- [ ] Проверить residuals ||M V−UΣ|| и ||M^T U−VΣ||, orthogonality, sorting, finite values, reconstruction estimate, shape/row mapping. При приблизительном решении оценивать actual residual/probes; не утверждать точное равенство tail energy. Нормировать energy по полной sparse Frobenius norm. Сохранять stable rank и entropy effective rank отдельно от intrinsic dimension.
- [ ] В рангах и bootstrap сравнивать Gram/PIP на одних anchors, neighbor overlap, Procrustes (fit на train anchors, оценка на holdout anchors) и principal angles при общей системе координат. Смена знака/вращение вырожденных мод не считается нестабильностью.

Предлагаемые API: build_counts(split_id, vocab, context_spec) → CountArtifact; transform_ppmi(count_artifact, beta, shift) → MatrixArtifact; fit_svd(matrix, rank, solver_spec) → FactorArtifact; export_embeddings(factors, alpha, mode) → EmbeddingArtifact. Артефакты — ссылки на immutable файлы + hashes, не глобальные mutable объекты.

Тесты: плотный эталон 4×5, rank deficiency, пустой контекст, повторные counts, s=0; реконструкция E_word E_context^T одинакового усечённого M для всех α; sign/rotation invariance; repeat seed, tolerances и проверка memory guard.

### P1.3. Сравнение с GloVe и проверка векторной семантики

- [ ] Обучить GloVe на том же X/vocab TRAIN и одинаковых dimensions/validation budget. Objective: сумма по X_ij>0 f(X_ij)(w_i^T c_j+b_i+b_j−log X_ij)^2. Предлагаемые x_max=100, power=0.75, epochs=20–50 с selection по validation; 5 seed. Использовать официальный CPU baseline или проверенный sparse PyTorch adapter; проверять, что cooccurrence binary input в выбранной версии соответствует X, в том числе fractional counts. Не обещать GPU для Stanford C и exact resume без optimizer state.
- [ ] Сохранить word/context/raw export W+C как отдельный тип, одинаково нормировать для geometric comparison. Предобученный GloVe 100d только внешний контроль, со своим provenance и coverage. Не подставлять вектор известного head word при partial coverage без флага. Основной анализ — общий валидный vocabulary, дополнительно coverage-adjusted results для всех единиц.
- [ ] Базовые controls: raw/log1p counts SVD, PPMI rows (sparse cosine), частотный/degree-only baseline, случайное облако matched size/dimension/anisotropy; optional SGNS после primary gates. Сравнить similarity и retrieval отдельно от relatedness; если нет лицензированного независимого semantic gold, результаты nearest neighbors — exploratory. Не использовать ConceptNet edges одновременно как train features и независимый gold.
- [ ] Отчёт embedding_audit: coverage/OOV, zero rows, duplicates, norm vs frequency, anisotropy, hubness, stability по seeds, время/RAM/VRAM, результаты по frequency bins. Публиковать только разрешённые агрегаты/примеры; сырой vocabulary частных текстов не коммитить.

DoD P1: одинаковая train матрица и stable vocabulary, воспроизводимые factors, корректная balanced export, memory guards, сохранённый аудит; если GloVe не прошёл совместимость, отметить baseline pending, не подменять его другим корпусом.

## 5. P2 — геометрическая и статистическая иерархия

### P2.1. kNN и affinity

- [ ] Прямая кластеризация Wishart по L2-нормированным вектора́м; косинус для поиска соседей, метрическое chord distance sqrt(max(0,2−2cos)) для алгоритма при необходимости. Проверить, какая метрика ожидается используемым ядром Wishart. Записывать k_wishart отдельно от k_graph. При k_wishart={2,3,4,5,10} проверять sensitivity и sample density; согласовывать квантиль соседства при смене метрик.
- [ ] Построить sparse cosine kNN для nSBM и диффузии: k_graph=20 primary, {10,40} sensitivity; self-exclusion, deterministic ties по term_id, mutual/union rule (primary union), вес nonnegative exp(−d²/(2σ_iσ_j)) с guard σ=0 и symmetric policy (либо binary baseline). kNN reciprocity, connectivity, isolates, degrees, hubness. Не считать cosine вероятностью семантического ребра.
- [ ] Reuse existing GPU neighbor kernels после проверки semantics. Точный chunked поиск малых выборок — baseline; для large ANN выбрать backend после пилота, измерить Recall@k на exact query subset и стабильность. Предлагаемый минимальный ANN recall=0.95, фиксировать до test; иначе exact/blocking/неконклюзивный результат. Memory O(Nd+Nk+batch·N), выбирать batch по VRAM. На CPU ограничить BLAS threads.
- [ ] Adapter kNN→TypedGraph. Для текущего directed typed fitter при симметричном графе хранить обе дуги с единым holdout group для unordered pair и одной relation 'VectorNeighbor'; учитывать зависимость взаимных дуг: либо отдельный undirected graph-tool fit, либо paired null preserving reciprocity. Нельзя использовать independent directed-stub null и объявлять преимущество, вызванное только симметрией. Вес ядра отдельный от binary presence. Fit веса — только с корректной likelihood, текущая H1 игнорирует weight.

### P2.2. Два метода кластеризации — разные результаты

- [ ] Direct Wishart(adapter distances,k,significance) → PartitionSet, сохранять labels + noise/OOV masks и стабильные term_id. Ветку графового словаря не запускать вместо него. Разные k не гарантируют вложенности: строить lineage по Jaccard/retention, split-merge events, centroid drift и triple intersections. Не принуждать независимые разбиения к дереву; если нужен hierarchical candidate, recursive partition обозначить как imposed и проверить flat controls.
- [ ] nSBM: на Text, ConceptNet и vector-kNN по отдельности выполнить SBM/DC-SBM/nested DC-SBM с matched seeds/restarts, MDL в битах, block counts без повторных roots, parent mapping, original membership. Использовать hypothesis.runner.run_h1 и существующие reports где протокол применим. Сравнивать длины кода только моделей одного графа.
- [ ] Для vector-kNN MDL и nested-vs-flat проверяют структуру построенного графа, не независимый прогноз семантики. Holdout kNN edges сам по себе transductive; embeddings уже построены из train X. Отдельный прогноз на held-out документных переходах/внешнем gold (P3/P4) не использует held-out counts в построении embeddings/kNN. Если тестовые пары отсутствуют в train kNN, это нормальный случай, не удалять их ради улучшения MRR.
- [ ] Сохранять partition membership таблицей (representation, fit_id, scale_id, term_id, block_id, status), parent-child edges (только для nested), block_mass из исходных term_id, B_l, effective B_l=exp(H_mass), noise fraction, child-count distribution. Проверить nestedness на всех vertices, отсутствие пустых блоков/циклов, корректный composition of membership; root не содержательный уровень.

### P2.3. Согласование между представлениями и масштабами

- [ ] Сравнивать на общей лексике с явно заявленным coverage, ambiguity и noise. Сначала одно множество term IDs для Text/SVD/GloVe; ConceptNet mapping отдельная чувствительность с исключением неоднозначных соответствий. Сопоставлять по близкому B_eff и/или доле coarsening 1−B/N, а не номеру уровня. Критерий ближайшего масштаба и допустимый диапазон зафиксировать на validation; не выбирать по максимальному тестовому ARI.
- [ ] Метрики ARI, AMI, normalized VI, sampled pair-coassignment, mass-weighted overlap, relation profiles JS; compare_hierarchies использовать только для валидных nested partitions. Для Wishart сравнивать nonnested partitions в отдельном adapter. Два noise policies: shared valid mask и singleton noise, не считать всю noise одним блоком. Отдельно отстаивать долю покрытия.
- [ ] Между независимыми документами измерять стабильность на intersection с refit на документе/группе; не сравнивать global граф с входящим в него документом как независимую репликацию. Если совпадают 3 блока из разных сетей, это только candidate correspondence, требующий независимого семантического профиля.
- [ ] Измерить B_l/B_{l+1}, разброс числа children, распределение original masses, не только отношение средних. Стабильная последовательность 3 коэффициентов не доказывает масштабный закон.

DoD P2: прозрачные разбиения, reproducible alignment, независимые refits на нескольких группах; E1/E2 получают отдельные статусы после P3, а не из числа кластеров.

## 6. P3 — устойчивость, нулевые модели, смысл уровней

- [ ] Синтетика до реального теста: flat DC-SBM / nested typed SBM; непрерывное облако без классов, одноуровневая смесь, nested mixture; noisy samples, duplicated vectors, unequal densities. Проверить ложноположительные результаты, восстановление planted hierarchy (ARI/VI), правильный status no hierarchy. Наличие иерархии в смеси не означает динамическое самоподобие.
- [ ] H1 для исходных графов: рестарты (pilot 2–3, confirmatory около 10), configuration/typed-degree null и flat DC-SBM null с сохранением exposure; MRR/Hits@10/macro MRR, групповой split по assertion/pair, bootstrap по source/doc groups. До теста зарегистрировать noninferiority margin, primary outcome, stability/coverage floors. Для больших графов rejection sampler может не дать admissible null; реализовать bounded typed edge swaps respecting support, reciprocal and simple constraints. Проверить mixing (multiple chains, diagnostics) и калибровку на exact small enumeration; до этого inconclusive. Не выдавать любую degree-preserving rewiring за uniform null.
- [ ] Геометрическая E1: token-position permutation внутри TRAIN документов сохраняет unigram counts и тематический состав; full pipeline counts→PPMI→SVD/GloVe→kNN→fit. Дополнительный fixed-marginal count null при валидном sampler и nonhierarchical geometry matched covariance/density. Учитывать optimization selection на null так же, как observed; topology-only degree null не заменяет геометрический.
- [ ] E2: перемешивать term_id внутри frequency/degree groups (только correspondence null, не E1); matching partition sizes и masses. Нулевые сравнения исключают искусственный выигрыш из размера блоков и общего словаря. Случайные разбиения сами не обучают embeddings.
- [ ] D-H2: 20 document/group bootstrap/subsample replicates как рабочий старт; p-sampling {0.25,0.5,0.75}, edge perturbation {0.05,0.1,0.2} с независимым refit всех зависящих стадий. p-sampling графекса = induced Bernoulli vertex sample с удалением isolates (существующий p_sample); для geometry perturbation различать sampling points vs rebuild counts; фиксировать разные scale axes. Отдельно от p-sampling использовать document counts (например 10/25/50/60 train groups если доступны), corpus fractions, k и rank. Не сравнивать их как одну физическую шкалу.
- [ ] Confirmatory budget: минимум 99 null replicates на выбранную primary test family, больше если multiplicity/power требуют; p=(1+#T_null>=T_obs)/(B+1), Holm для заранее заданного семейства, paired effect CI, доля failed nulls, seed schedule. Не применять adaptive stop по удобному p без корректного sequential protocol. 19 replicates — только пилот; при 99 минимум p=0.01 до коррекции. Нет достаточного числа valid nulls → inconclusive.
- [ ] Семантические карточки всех уровней: level, block_id, mass original, top characteristic lexemes по enrichment относительно frequency/degree matched reference, частоты и направления типов отношений, internal/external exposures, характерные контексты и примеры/контрпримеры, child/parent links, bootstrap stability. Слепая интерпретация без видимых labels методов; независимые экспертные/эталонные метки при наличии, inter-rater agreement. Тематический блок и структурная роль могут быть разными. Не присваивать двум верхним блокам имена вроде «объекты»/«процессы», пока содержание не проверено. Первым делом аудит верхних 2–3 блоков и первичных 19/94/53 в существующих сохранённых разбиениях, если verified IDs доступны.
- [ ] Переиспользовать отчёты существующих fits только если совпадают graph hash, vocabulary, train split, model/config. Исторические результаты с несовпадающей гранулярностью — отдельная таблица, не pooled inference.

DoD P3: E1/E2/D-H1/D-H2 оценены раздельно с uncertainty, coverage, valid nulls и честными negative/inconclusive; отсутствие выигрыша — приемлемый научный результат, не причина менять гипотезу задним числом.

## 7. P4 — медленная динамика и её сохранность (E3)

Два разных эксперимента. Не отождествлять модельную диффузию с реальной эволюцией языка.

### P4.1. Геометрическая диффузия

- [ ] Из symmetric nonnegative affinity A строить P=(I+D^{-1}A)/2 для connected positive-degree support; изоляты обрабатывать отдельно, connected components учитывать явно. π_i=d_i/Σd_j на компоненте. Проверка row stochasticity, stationarity, detailed balance. Телепортация — отдельная ablation с явным operator contract, не скрытое исправление disconnected graph.
- [ ] Для lazy reversible P использовать symmetric similar operator; вычислять eigsh нетривиальные modes, исключать все stationary λ=1; для 0<λ<1 τ=−1/log λ. Спектральные residuals, IPR/participation, spectral gap и timescale gap, локализация на hubs. Сохранить sign/near-degeneracy handling и uncertainty. Не применять SVD сингулярные значения co-occurrence M как собственные значения P. Выбор числа медленных мод по predeclared validation/gap/stability, не по тестовой сохранности.

### P4.2. Наблюдаемые направленные переходы

- [ ] Из train token stream сформировать C_lag(i,j) при лаге ℓ={1,2,4,8,16,32,64}, без cross-document, с учётом OOV и валидных consecutive positions; normalizing/smoothing/backoff определить на train/validation. Не удалять OOV и затем считать соседними ранее несоседние токены. Сохранять lag counts и coverage. Для необратимого оператора использовать VAMP/singular subspaces между source и target measures, не искусственно symmetrize. Stationary π, если идентифицируема и применима; иначе эмпирические endpoint measures, отдельная постановка.
- [ ] Проверить Chapman–Kolmogorov: сравнить P(ℓ) с P(1)^ℓ на train/validation/test с CI по документам. Это проверка марковского приближения, а не аксиома. Held-out прогноз оценить log loss/bits per transition, MRR/Recall с фиксированным risk set и baseline unigram/flat Markov. Нулевая вероятность на test — учтённый loss или заранее определённый backoff, не исключение события.

### P4.3. Проекция на блоки

Для row-stochastic P, measure π, membership S (n×B), Π=diag(π), M=S^TΠS:

    P_B = M^{-1} S^T Π P S
    R_m = M^{-1} S^T Π P^m S
    E_m = ||P_B^m − R_m||_M

Не вычислять n×n P^m. Операторный matvec/propagation sparse, batch по колонкам/стартовым состояниям, выборки и confidence intervals для больших B. Использовать stationary mass только для обратимого эксперимента или явно обоснованного stationary направленного режима. Для nonstationary — отдельная условная агрегация flow с endpoint measure и VAMP. M диагональная, все блоки положительной массы. Пустые блоки — ошибка. Проверять P_B·1=1 и π_B invariance там, где она следует. R_1=P_B по определению; это unit test, не научное свидетельство. Основной E_m для m>1.

- [ ] Поднять coarse eigenvectors в исходное пространство через S, ортонормировать в π-inner product, сравнить principal angles/projection overlap с fine subspace при одинаковом r. При B≤r+1 сравнивать r≤B−1 (с учётом component count), указывать недостаточный rank, не включать trivial stationary modes.
- [ ] Сравнить slow modes, τ, block retention/escape, MFPT вместе с hit rate, multi-step error и held-out transition prediction с size/mass-matched random partitions, degree bins и flat/spectral/Markov Stability baselines. Если динамический критерий используется для поиска разбиения, независимая проверка на другом операторе или held-out наблюдениях обязательна.
- [ ] Отдельно изучить реконструированный оператор из coarse centroids (новый граф) и projected operator (та же динамика). Нельзя смешивать два результата. Для Wishart noise либо singleton states, либо одна общая induced область с отчётом потерянной массы.
- [ ] Опционально после устойчивых линейных эффектов: существующий Haken linear J=−αI+βS_norm и cubic baseline; проверить timescale separation, out-of-sample b≈h(a), траектории и perturbations. Не выдавать eigenmodes за order parameters без этой проверки.

Тесты P4: planted reversible Markov chain с lumpable partition (E_m≈0 для всех m), non-lumpable control (E_1≈0, E_2>0), disconnected graph, isolates, near-degenerate eigenvalues, stationary measure conservation, mass-zero rejection, nonreversible test и границы документа. E3 оценивается по multi-step и holdout, а не только формальной проекции.

## 8. P5 — динамическое самоподобие (E4), геометрия и границы

- [ ] Определить масштаб заранее (например B_eff и соответствующая средняя масса блока на общей исходной популяции; отдельный анализ metric ball radius), не отождествлять rank/k_wishart/lag с масштабом. Для сравнения выбрать минимум информативных масштабов до confirmatory; корни 2–3 блоков не дают достаточно мод для многомодовой оценки.
- [ ] Нормированная релаксационная кривая, несколько τ-отношений, return probabilities или выбранные spectral observables. Fit одного положительного time-rescaling a_l на заранее выделенных модах/лагах TRAIN/VAL, проверить тот же a_l на отложенных модах, временах и документах. Не подгонять отдельный коэффициент на каждую моду. Сравнить residual error, complexity-penalized model и out-of-sample prediction с моделью без scaling и независимыми laws на каждом уровне.
- [ ] Повторить процедуру на random partitions, degree controls, planted scaling chain и hierarchy-without-scaling. Fit parameters/scale selection повторить в каждом null. Проецированный coarse operator закономерно сохраняет некоторые инварианты; тест должен быть сильнее этой тавтологии.
- [ ] Независимое статистическое self-similarity: typed weighted motif profiles, mass distributions, normalized block kernels на разных масштабах/выборках; избежать бинарного насыщения. Для graph box-covering и metric balls разные определения масштаба; использовать диапазон вне saturation, несколько алгоритмов/seed, сравнить power vs exponential и альтернативы, report CI. D_q рассчитывать только с объявленной measure, корректными empty-box правилами для q<0 и проверкой D_q nonincreasing; при нарушении — invalid estimator, не найденный multifractal spectrum. Intrinsic dimension через kNN/MST как отдельное исследование с synthetic calibration, не rank SVD.

DoD P5: E4 может быть supported лишь в заявленном конечном диапазоне и при преимуществе над контролем, стабильном held-out scaling и достаточном масштабе. Иначе not_supported или inconclusive. Не делать универсального заявления о фрактальности языка.

## 9. P6 — независимая структурно-информационная проверка (D-H3)

- [ ] Сравнить lossless coding одной и той же исходной последовательности train/test token IDs, а не сокращённого потока block IDs. Для C=f(X) выполняется H(C)+H(X|C)=H(X); без residual переименование не является compression. Использовать flat unigram canonical Huffman, compact varint/zstd, flat context model, hierarchical block+within-block conditional code; считать полную цену dictionaries, code tables, membership, parameters, residual, EOS/OOV и разбиения. Для predictive bits на test не включать статистики test в train model; полноценный archive — отдельная задача от conditional cross-entropy. Сопоставить точный round-trip исходных token IDs и boundaries.
- [ ] Для исходных графов отдельно: переиспользовать graph_dictionary.py, grammar_codec.py и Wishart exact hierarchy. Typed WL/filter + VF2 (или exact canonical certificate), shape_id и interface variant; непересекающиеся occurrences, port costs, residuals. Baselines raw compressed CSR/edge list, compact binary non-grammar с тем же contract, compact occurrences+assertions+deterministic expansion для corpus projection. Нельзя сравнивать архив, сохраняющий разные объекты. Полный final-level→level-0 round-trip, метрики bytes/edge, coverage, reuse, time/RAM. Семантическая принадлежность к Wishart cluster не равна isomorphism.
- [ ] RelatedTo ablation (same input mask and exact baseline), typed weighted motifs; сравнить при одинаковой compression fraction, разных seeds; не требовать положительной экономии как условия существования статистической иерархии.
- [ ] Если кандидат не даёт экономии, фиксировать reason (ports/residual/dictionary) и остановить расширение codec до новой обоснованной гипотезы. Результат H3 может быть отрицательным.

## 10. P7 — иерархическое W и graphex (D-H4)

Зависит от D-H1/D-H2 и стабильности оценок; реализация возможна как baseline даже при отрицательных результатах, но без claim о естественной иерархии.

- [ ] Расширить hypothesis/projection.py: по original memberships и train exposure для каждого r,a,b оценить count/eligible ordered pairs. Отдельно binary probability p∈[0,1] и count intensity λ≥0; loops, multiplicity, eligible co-presence, degree heterogeneity и zero exposure. Текущий finite kernel по всем возможным парам — diagnostic, не calibrated predictor для текстового support.
- [ ] Добавить degree-corrected W baseline с регуляризацией и предиктивными параметрами, fitted train-only; отдельно compare W-only flat vs nested vs direct sparse spectral. Held-out log loss/calibration/Brier для binary, predictive deviance для counts, relation and mass breakdown, baseline edge densities. Не трактовать ConceptNet confidence weight как вероятность.
- [ ] Масштабная согласованность: один level-0 mass/exposure contract; compare независимо refitted subgraphs на p-samples, учитывать перестановочную инвариантность и common anchors, использовать normalization appropriate to sparse regime, sampling convergence diagnostics. Расстояния межуровневой агрегации одного графа не равны доказательству предельной сходимости.
- [ ] Отдельный эксперимент W vs W+S vs W+I vs W+S+I: латентные механизмы z_e, совместная оценка с exposure / observation process. Synthetic graphex samples с известными компонентами, posterior calibration, идентифицируемость при p-sampling; degree-1/isolated observed pair не доказывает S/I. W покрывает внутри- и межблочные связи, S — leaf generator, I — dust; exact corrections Δ хранятся отдельно. При неидентифицируемости сообщать bounds/uncertainty и оставить W-only.
- [ ] SIGL/c-IGNR/FI-KAN — дальнейшие opt-in approximators только после фиксированных finite/sparse baselines. Не навязывать fractal prior до независимого теста и не сравнивать density graphon с sparse graphex как одно представление.
- [ ] Практический этап: benchmark semantic search/link ranking, retrieval на независимых queries и latency/storage vs исходные методы; тот же fidelity contract, coverage и hardware, cold/warm runs. При отсутствии внешнего эталона не утверждать улучшение поиска.

## 11. План вычислительных серий и порядок PR

| PR/этап (предложение) | Зависит от | Deliverable, который можно принять независимо |
|---|---|---|
| A: corpus-contract-and-sparse-counts | PR29 head | P0 + P1.1, audit 100 docs, verified splits, CSR и синтетические тесты |
| B: balanced-svd-embeddings | A | P1.2, solver parity и artifact contract, rank/α grid |
| C: vector-hierarchy-pilot | B | P1.3/P2, matched GloVe, direct Wishart, kNN-nSBM, семантические карточки пилота |
| D: confirmatory-hierarchy-and-null-refits | C | P3, полный H1/E1/E2, stability, диссертационный отчёт |
| E: multiscale-diffusion-and-transitions | C + split contract A | P4, E3, synthetic lumpability и held-out data |
| F: scale-law-and-independent-coding | D/E | P5/P6, E4, honest negative outcomes |
| G: exposure-aware-w-graphex | D, verified graph/exposure contract A | P7, model selection, independent validation |

Не ждать всех этапов для полезного артефакта. Параллельно с A/B возможно повторить существующий bounded H1 по PR29 и интерпретировать сохранённые verified partitions; не изменять исторические outputs. Приоритеты: A–D → E → F → G. Не блокировать статистическое исследование на дорогостоящем GloVe, codec или graphex; при ресурсном ограничении фиксировать незавершённую альтернативу.

### 11.1. Запуски

Реально существующие команды на базовой ревизии (переменные окружения указывают проверенные локальные/стадированные пути):

    python -m semmap_haken.text_corpus_catalog --corpus "$CORPUS" \
      --output "$SCRATCH/corpus.duckdb" --scratch "$SCRATCH/spill" \
      --threads 4 --memory-limit 4GB

    python -m semmap_haken.text_joint_experiment --catalogue "$SCRATCH/corpus.duckdb" \
      --output "$SCRATCH/joint-pilot-new" --method both --scope global \
      --network both --text-window 5 \
      --wishart-config configs/wishart_conceptnet_colab.yaml \
      --restarts 2 --nulls 0 --workers 2 --device auto \
      --max-vertices 100000 --max-edges 1000000

Вторая команда — diagnostic smoke/pilot, не confirmatory, может честно пропустить крупные сети. Для H1 перейти на preregistered 10 restarts / 99 nulls на доступном bounded graph. Увеличение max-edges только после preflight; новый run. Использовать disjoint --global-document-key/--document-key cohorts при локальных сравнениях.

**Будущий интерфейс, пока не реализован:**

    python -m semmap_haken.vector_research.cli plan --config configs/vector_research_pilot.yaml
    python -m semmap_haken.vector_research.cli run --config configs/vector_research_pilot.yaml --run-id vector-pilot-01
    python -m semmap_haken.vector_research.cli resume --run-id vector-pilot-01
    python -m semmap_haken.vector_research.cli report --run-id vector-pilot-01

YAML example (схема-предложение, не существующий конфиг):

    schema_version: 1
    corpus: {catalogue_env: SEMMAP_CATALOGUE, verify_sources: true}
    split: {unit: document_group, fractions: [0.6, 0.2, 0.2], seed: 42}
    vocabulary: {unit: lemma, min_count: 5, stopwords: keep, primary_window: 5}
    cooccurrence: {direction: symmetric, weighting: unit}
    svd: {transform: ppmi, context_beta: 0.75, shift: 1, rank: 100, alpha: 0.5}
    geometry: {metric: chord, k_graph: 20, neighbor_rule: union}
    wishart: {k_grid: [2, 3, 4, 5, 10]}
    nsbm: {restarts: 10, null_replicates: 99}
    stability: {document_refits: 20, p_grid: [0.25, 0.5, 0.75]}
    dynamics: {lags: [1, 2, 4, 8, 16, 32, 64], steps: [1, 2, 4, 8, 16, 32, 64, 128]}
    inference: {alpha: 0.05, multiplicity: holm, primary_metrics: preregister}
    resources: {device: auto, max_ram_fraction: 0.65, sql_threads: 4}

Границы rank, budgets, min coverage/effect и решение по primary metrics уточняются на пилоте и затем сохраняются в frozen confirmatory config; пример не является готовой preregistration. Не запускать декартово произведение всех сеток на всех 100 документах: сначала небольшой smoke, затем representative grouped pilot (учитывая 24/76), затем один frozen primary и ограниченные sensitivity. Все 100 документов учитываются в аудите и разбиениях; основной train не может одновременно содержать все 100 при held-out тесте. Итоговый descriptive full-corpus fit разрешён отдельно после завершения теста и маркируется как full-fit.

## 12. Артефакты, устойчивость Colab и ресурсы

Предлагаемый layout нового run (сохранять compatibility adapters старых отчётов):

    <run_id>/
      manifest.json            # code SHA, source SHA, config + scientific contract
      corpus_audit.json
      splits.parquet
      vocabulary.parquet
      plan.json                # immutable tasks / expected outputs
      progress.json            # processed/failed/skipped counts, stage, heartbeat
      stages/
        counts/<task_id>/      # sparse matrices, marginals, doc shards
        embeddings/<task_id>/  # U,s,Vt + raw/norm vectors, masks, audit
        geometry/<task_id>/    # knn ids/distances, sparse affinity, audit
        hierarchy/<task_id>/   # membership, parents, lineage, scores
        nulls/<task_id>/       # controls + model-fit metadata
        dynamics/<task_id>/    # operator definition, eigenvalues, curves, errors
        scaling/<task_id>/
        coding/<task_id>/
        kernels/<task_id>/
      report/
        evidence.parquet
        level_cards.parquet
        metrics.parquet
        figures/
        report.md
        report.json
      COMPLETED

Каждая стадия содержит identity/checksums и completion marker. task_id детерминирован от научного контракта, входных артефактов и seed; report schema включает network, split/group, representation, rank, alpha, k, scale axis, B/B_eff, coverage, metric, value, CI, null_count, adjusted p, status, caveats, artifact_ref. Различать execution status completed/failed/skipped_budget и evidence status supported/not_supported/inconclusive/not_tested. Root COMPLETED означает исчерпание запланированных задач, не подтверждение гипотезы.

- [ ] На Colab: preflight Python/graph-tool/BLAS compatibility, CPU/cgroup RAM/free SSD/VRAM/Drive; exact code revision, constrained dependencies, не обновлять весь stack. На CPU — DuckDB, graph-tool MCMC, scipy sparse SVD, VF2/codec; GPU только где проверено (Torch/CuPy kNN, некоторые kernels). Измерять actual device, peak RSS/VRAM, wall time, bytes read/write, throughput. Не обещать T4/L4 speedup без замеров.
- [ ] Матрица 100k×100k float32 = 40 GB только dense input; два фактора 100k×100 float32 ≈80 MB без workspace. Использовать sparse CSR, batched products, no NxN distances, external sorting. Budget до allocations; при OOM уменьшить batch или перейти CPU с тем же алгоритмом, иначе явный skip/new experiment. Resource knobs, которые не меняют научный результат, отделить от scientific contract после тестов воспроизводимости.
- [ ] Staging compact sources на /content или local SSD; не копировать огромные capped archive, если не нужны для конкретного теста. Пути из env/config, не hard-code private IDs. Reuse snapshot protocol PR29 (SHA-256 blobs, LATEST, verified restore, atomic publish), один writer; восстановление после падения на каждом дорогом boundary. При изменении scientific config/splits/source/code — новый RUN_ID; при смене VM и batch/worker без научного эффекта записать runtime history. Если алгоритм/precision/optimizer изменились, это другой run или явно warm-start. Не принимать marker без файлов и hashes.
- [ ] Notebook 24: mount/restore → preflight → pinned install/import check → select config/run → run/resume library CLI → load report/tables. Идемпотентность, чистый kernel Restart/Run All, без scientific logic внутри ячеек. Для CPU-only этапов не требовать GPU.

## 13. Критерии готовности, тестирование и контроль качества

| Проверка | Gate |
|---|---|
| Data | exact source hashes, grouped split disjoint, no cross-doc pairs, capped independence, traceable term IDs |
| Numerical | finite CSR, correct weighted marginals, balanced-factor reconstruction, sparse solver residuals/tolerances, OOV masks |
| Geometry | exact reference kNN, ANN recall & hubness, deterministic ties, no dense N² |
| Hierarchy | nested parent integrity, noise handling, block masses, flat/nested fair comparison, matched scale alignment |
| Statistics | validated null invariants/mixing, complete fit repetitions, grouped CIs, multiplicity, no test selection |
| Semantics | reproducible level cards, independent labels where available, uncertainty/ambiguity, no premature ontological names |
| Dynamics | stationary/row-sum invariants, lumpable/non-lumpable controls, lifted subspaces, held-out multi-step |
| Scaling | predeclared scales, competing fits, one time factor per scale, control replication |
| Encoding | same fidelity and baseline, consolidated exact round-trip, complete bytes |
| W/S/I | exposure & probability/count semantics, synthetic recovery, posterior/predictive checks, Δ distinct from I |
| Reproducibility | smoke, clean-run, resume equivalence/corrupt snapshot tests, resource guard and explicit skips |

CI: existing pytest suite; new tests in test_vector_corpus.py, test_vector_counts.py, test_vector_svd.py, test_vector_geometry.py, test_vector_partitions.py, test_vector_nulls.py, test_vector_transitions.py, test_vector_reduction.py, test_vector_scaling.py, test_vector_coding.py, test_vector_resume.py (proposed). Unit/integration small CPU fixtures in CI; graph-tool and GPU optional integration jobs with explicit skips, actual Colab execution separately. A mocked graph-tool fitter tests orchestration only, not scientific validity. Every PR includes requirement→module→test→artifact mapping and commands, links to results; don't equate CI green with experimental success.

First implementation ticket A: freeze parent revision; add verified corpus splitter and count artifact; add full/capped-equivalence, leakage and boundary tests; run existing catalogue tests + new unit tests; smoke pipeline on tiny synthetic data; audit real published compact corpus; document observed counts/resources, commit without changing historical runs. Only after A gate begin solver.

## 14. Итоговая матрица доказательств

| Гипотеза | Основные этапы | Выход |
|---|---|---|
| D-H1 | P2/P3 | MDL, flat/null, held-out, calibrated statistical decision |
| D-H2 | P3, P5, P7 | refit stability, p-sampling, cross-corpus, independent scale comparison |
| D-H3 | P3/P4/P6 | semantic cards, structural motifs, exact MDL, slow dynamics |
| D-H4 | P7 | finite W accuracy, scale concordance, validated need for S/I |
| E1 | P1/P2/P3 | vector hierarchy beyond geometric null |
| E2 | P2/P3 | matched-scale cross-view correspondence |
| E3 | P4 | dynamical preservation beyond matched partitions |
| E4 | P5 | held-out scaling law, alternatives and limitations |

Report rule: distinguish supported, not_supported and inconclusive; do not aggregate into an arbitrary readiness percentage. Generalization beyond observed graphs requires independently sampled corpora and representation controls. All new code paths remain proposed until implemented, tested and verified against real inputs. No scientific result is created by this document.

## 15. Методические источники и скиллы

* [Репозиторий проекта: text_multiscale_research_roadmap.md](text_multiscale_research_roadmap.md), [text_joint_catalog.md](text_joint_catalog.md), [haken_coarsening_roadmap.md](haken_coarsening_roadmap.md), [AGENTS.md](../AGENTS.md), [PR #29](https://github.com/SemanticMap/semgraphex/pull/29). База кода зафиксирована в начале документа.
* [skills_superset: svd-numerical-methods](https://github.com/stanta/skills_superset/blob/main/atomic-skills/svd-numerical-methods/SKILL.md), [svd-semantic-embeddings](https://github.com/stanta/skills_superset/blob/main/atomic-skills/svd-semantic-embeddings/SKILL.md), [svd-multiscale-research](https://github.com/stanta/skills_superset/blob/main/atomic-skills/svd-multiscale-research/SKILL.md), [glove-embeddings](https://github.com/stanta/skills_superset/blob/main/atomic-skills/glove-embeddings/SKILL.md).
* [google-colab-python](https://github.com/stanta/skills_superset/blob/main/atomic-skills/google-colab-python/SKILL.md), [analyzing-wishart-graph-compression](https://github.com/stanta/skills_superset/blob/main/atomic-skills/analyzing-wishart-graph-compression/SKILL.md), [grammar-based-graph-compression evaluation](https://github.com/stanta/skills_superset/blob/main/atomic-skills/grammar-based-graph-compression/references/evaluation-and-experiments.md), [design-minimal-architecture](https://github.com/stanta/skills_superset/blob/main/atomic-skills/design-minimal-architecture/SKILL.md), [rlm-roec-context-reasoning](https://github.com/stanta/skills_superset/blob/main/atomic-skills/rlm-roec-context-reasoning/SKILL.md).
* GloVe: Pennington et al., https://aclanthology.org/D14-1162/ ; distributional methods: Levy et al., https://aclanthology.org/Q15-1016/ ; randomized SVD: Halko et al., https://arxiv.org/abs/0909.4061 .
* Hierarchical SBM: Peixoto, https://arxiv.org/abs/1310.4377 ; Markov Stability: Delvenne et al., https://arxiv.org/abs/0812.1811 ; VAMP: Wu & Noé, https://arxiv.org/abs/1707.04659 ; graphex: Veitch & Roy, https://arxiv.org/abs/1512.03099 .

Методический контекст — исследовательские отчёты СемКарты о дорожной карте и векторной иерархии, а также план диссертации v5. Их частные Drive-ссылки не включены в публичный репозиторий. Перед внедрением сверить версию внешних зависимостей/методов и актуальный head; предложенные численные настройки не являются доказанными оптимумами.
