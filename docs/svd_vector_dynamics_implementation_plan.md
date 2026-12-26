# СемКарта: технический план SVD–Wishart–nSBM–PF/VAMP

Дата: 26.12.2026. Статус: **спецификация реализации, не реализованный код и не отчёт об эксперименте**.

Родительский документ: [общая дорожная карта реализации исследования](semmap_research_implementation_plan.md), PR #30. База кода: PR #29, ветка feature/text-corpus-joint-catalog, commit [2b2d7a4f](https://github.com/SemanticMap/semgraphex/tree/2b2d7a4fc14f5f3f24188757a174b32964370c93). Эта ветка ещё не объединена с main. Все новые пути и команды ниже — предлагаемые. Перед PR реализации сверить head и ancestry. Не переносить исследовательские изменения в main в обход существующего стека PR.

## 0. Решение и пределы текущей итерации

Главный вопрос: сохраняются ли воспроизводимые уровни организации исходной независимой лексической сети при переходе к геометрии PPMI–SVD и сохраняют ли эти уровни медленные процессы при укрупнении?

Основная модель E = U_d Σ_d^(1/2), GloVe не является prerequisite. Источник — те же проверенные исходные документы Colab 23, а не ConceptNet-эмбеддинги, не внешний GloVe и не многомиллиардный развёрнутый архив occurrence-edges. В этой итерации не строим новый полный graphon/graphex estimator: это отдельный P7 общей дорожной карты. Не изменяем исторические run directories и Colab 23. Положительные и отрицательные результаты одинаково валидны.

| ID | Проверка | Первичный предлагаемый показатель | Условие содержательного вывода |
|---|---|---|---|
| E1 | Нетривиальная иерархия геометрического графа | ΔMDL = MDL_flat − MDL_nested, в битах/ребро; ≥2 нетривиальных вложенных уровня | Превышение matched flat и geometry null, устойчивость refit, адекватное покрытие; Wishart служит независимой алгоритмической диагностикой |
| E2 | Согласие исходной сети и геометрии | AMI при заранее согласованной гранулярности; VI и парное совпадение вторичны | Превышение перестановок ID в frequency/degree bins; повтор на непересекающихся документах |
| E3 | Сохранение медленной динамики | Сходство медленного подпространства после lift и ошибка прямой vs итеративной агрегации; на held-out текстах — выигрыш прогнозирования лаговых переходов | На одном P_ref и общей популяции лучше mass-matched null и не хуже согласованного плоского baseline |
| E4 | Динамическое масштабное подобие | Вневыборочная ошибка collapse F_l(t) ≈ f(t/r_l^z) | Единый z, диапазон масштабов, превосходство альтернатив и matched null; независимое повторение |
| I1 | Информационная полезность | Полный размер lossless-кода и held-out bits/token | Экономия относительно сильной плоской модели при равном fidelity; самостоятельный результат, не условие E1–E4 |
| G1 | Геометрическое масштабирование | N(r), correlation integral, mass–radius; D_q при достаточных данных | Стабильный диапазон и превосходство альтернатив/контролей; не выводить из ранга d |

Связь с диссертацией: E1/E2 → D-H1/D-H2, E3/E4/I1/G1 → уточняющие свидетельства D-H2/D-H3; D-H4 не закрывается этой итерацией. Старые H1–H6 в AGENTS.md — отдельные гипотезы Haken-coarsening. Критерии выше — проект preregistration, утверждаются после пилота и до открытия test; не выдавать предложенные пороги за уже установленную научную норму.

## 1. Аудит существующих интерфейсов и конкретные ограничения

Проверенные файлы на 2b2d7a4f (не утверждение о выполнении тестов):

| Существующий интерфейс | Решение по переиспользованию |
|---|---|
| [text_corpus_catalog.py](../src/semmap_haken/text_corpus_catalog.py), open_verified_catalogue | Read-only доступ к verified compact corpus; сохранить исходные SHA, document_key, run provenance. |
| [text_independent_graph.py](../src/semmap_haken/text_independent_graph.py), _load_verified_text_graph | Сейчас ранжирует occurrence_id внутри документа, NFC lowercase lemma/fallback surface, JOIN pos+k, unit forward count, relation /r/TextCooccursBefore. Выделить общий bounded token/pair helper, не менять прежние outputs. Сейчас max_candidate_pairs/max_edges прерывают расчёт; новые shards не должны обходить бюджет скрытым усечением. |
| [text_joint_experiment.py](../src/semmap_haken/text_joint_experiment.py), [text_joint_views.py](../src/semmap_haken/text_joint_views.py) | Использовать task/cohort contracts и исходный graph adapter; не дублировать catalog. |
| [wishart_cluster.py](../src/semmap_haken/wishart_cluster.py), wishart_cluster(indices, distances, significance, min_cluster_size, sample_weights, min_cluster_mass) | Прямой вызов по лексическим точкам. NOISE=-1, UNASSIGNED=-2; имеющаяся log_density=log(weight)−log(kth_radius), а не общая оценка плотности в d-мерном пространстве. Сохранять формулу и калибровать на контролях. |
| [wishart_gpu.py](../src/semmap_haken/wishart_gpu.py), cuda_cosine_neighbors, cupy_cosine_neighbors | Возвращают 1−cos, не chord. Оба backend материализуют sparse features через toarray(); допустимо для компактных dense SVD-векторов, недопустимо для raw PPMI N×V. Конверсия sqrt(2*max(0,d_cos)) для Wishart; тест CPU/GPU и tie policy. |
| [hypothesis/graph.py](../src/semmap_haken/hypothesis/graph.py), TypedGraph | Directed records; не выдавать два встречных arc за независимые наблюдения. p_sample удаляет isolates, не использовать его для refit геометрии без явного изменения популяции. |
| [hypothesis/inference.py](../src/semmap_haken/hypothesis/inference.py), fit_one | Текущий graph-tool — directed LayeredBlockState CPU/OpenMP; weight игнорируется (weights_modelled=False). Для kNN нужен явный undirected adapter и подходящие undirected nulls либо корректный paired-reciprocal контракт; не менять legacy directed fit. |
| [hypothesis/runner.py](../src/semmap_haken/hypothesis/runner.py), H1Config/run_h1 | Reuse рестарты, атомарные checkpoint и статистический протокол. Встроенный edge split 0.8/0.1/0.1 не заменяет document split. Для vector-kNN MDL сравнение только на одном графе; независимую оценку делать по новым документам, а не искусственно удалённым kNN-рёбрам. |
| [text_hierarchy_compare.py](../src/semmap_haken/text_hierarchy_compare.py), checked_hierarchy, compare_hierarchies | Принимает полные nonnegative nested labels. Независимые Wishart partitions сравнивать отдельной функцией; noise либо singleton в валидной иерархии, либо общий valid mask. |
| [hypothesis/selfsim_metrics.py](../src/semmap_haken/hypothesis/selfsim_metrics.py), dynamics, box_covering | Существующие diagnostics для графа; не подменять ими metric-ball scaling или наблюдаемую lag dynamics. Не переносить eigenvectors между уровнями без original-ID lift и согласованной меры. |
| [grammar_huffman.py](../src/semmap_haken/grammar_huffman.py), encode_symbols/decode_symbols | Текущий encode строит код по переданному потоку. Оставить существующий API и exact graph codec; выделить train-frozen canonical table + encode_with_table/decode_with_table для нового held-out token experiment. |
| [text_joint_drive.py](../src/semmap_haken/text_joint_drive.py), JointDriveSync | Требует immutable experiment.json; LATEST.json и blobs с SHA-256, restore только в пустой локальный output. Переиспользовать формат или совместимый адаптер, не дублировать writer/restore. |
| [pyproject.toml](../pyproject.toml), [notebooks/23…](../notebooks/23_text_joint_multiscale_t4_l4_colab.ipynb) | Core NumPy/SciPy/sklearn, text extra требует Python 3.12+, CUDA optional, graph-tool системный. Notebook 24 — тонкий клиент CLI, не набор самостоятельных исследовательских ячеек. |

Риски, выявленные при аудите: (1) shared co-occurrence — зависимые представления; (2) прежний граф содержит счётчики, но H1 моделирует topology; (3) GPU kNN не sparse backend для raw PPMI; (4) раздельные настройки Wishart не гарантируют дерева; (5) train-frozen Huffman отсутствует; (6) локальный Drive snapshot не равен сохранению первичного архива. Ни один риск не разрешать изменением научного объекта без нового config/run.

## 2. Предлагаемая структура и интерфейсы

Сохраняем пакет semmap_haken и уже предложенную структуру vector_research из общего плана. Не создаём новую БД/сервис/второй оркестратор. Все интерфейсы ниже — design contract, имена можно уточнить в implementation PR без изменения семантики.

~~~text
src/semmap_haken/vector_research/
  config.py       ExperimentConfig, validate(), frozen_identity()
  corpus.py       audit_catalogue(), freeze_split(), iter_tokens(), build_vocab()
  counts.py       count_doc_lags(), aggregate_counts(), to_csr(), make_text_graph()
  svd.py          ppmi_csr(), fit_svd(), export_embedding(), audit_svd()
  geometry.py     audit_vectors(), knn(), affinity(), to_vector_graph()
  partitions.py   fit_wishart(), recursive_wishart(), fit_nested()
  compare.py      align_ids(), compare_partitions(), lineages(), scale_match()
  semantics.py    build_level_cards(), enrichment()
  transitions.py  lag_counts(), fit_reference(), fit_vamp(), score_transitions()
  reduction.py    aggregate_operator(), lifted_modes(), ck_error()
  scaling.py      metric_cover(), relaxation_curve(), fit_and_test_collapse()
  coding.py       fit_codebooks(), encode_test(), decode_test(), score_code()
  runner.py       plan_tasks(), execute_task(), run(), resume(), report()
  cli.py          plan/run/resume/report/verify
configs/vector_research_{smoke,pilot,confirmatory}.yaml
notebooks/24_vector_multiscale_research_colab.ipynb
tests/test_vector_{corpus,counts,svd,geometry,partitions,nulls,transitions,
                   reduction,scaling,coding,resume}.py
~~~

Contract: functions receive immutable config + explicit inputs, return typed dataclasses/arrays + diagnostics; IO/checkpoint in runner, not scientific kernels. Existing helpers reused via narrow adapters. New optional backend dependency added only if required; sklearn randomized_svd baseline already in core. Proposed artifact schemas versioned; use integer indices in matrices and stable lexical URI as cross-run identity.

### 2.1. Configuration (proposal, not executable repository config)

This experiment-specific pilot overrides illustrative settings in the general roadmap. To maximize comparability the primary forward counts are unweighted and use exactly the existing word-position semantics; symmetric SVD counts are built from the same raw directed pairs. Inverse-distance weighting and gamma=1 are explicit sensitivity branches, not silent changes.

~~~yaml
schema_version: 1
profile: pilot
seed: 42
corpus:
  catalogue_env: SEMMAP_CATALOGUE
  verify_sources: true
  unit: lemma
  normalization: legacy_nfc_lower_lemma_fallback_surface
  boundary: document
  duplicate_groups: required
split:
  unit: document_group
  train: 0.60
  validation: 0.20
  test: 0.20
vocabulary:
  min_count: 5
  stopwords: keep
  preserve_original_positions: true
  unknown: escape
counts:
  window: 5
  weighting: unit
  direction: forward
  svd_context: symmetric
svd:
  transform: ppmi
  context_beta: 0.75
  shift: 1
  rank_max: 300
  primary_rank: 100
  alpha: 0.5
  n_iter: 7
  oversampling: 20
  solver: randomized_cpu
geometry:
  metric: chord
  normalized: true
  k_graph: 20
  neighbor_rule: union
  affinity: binary
wishart:
  k: 3
  min_cluster_size: 2
  significance: tune_on_validation
  recursive: true
  mass_policy: original_type_mass
nsbm:
  pilot_restarts: 3
  confirmatory_restarts: 10
  topology: unweighted
dynamics:
  reference: symmetric_weighted_text_train
  component_policy: fixed_common_largest_positive_degree_component
  slow_modes: 4
  lags_tokens: [1, 2, 4, 8, 16, 32, 64]
  lazy_probability: 0.5
  time_steps: [1, 2, 4, 8, 16, 32, 64, 128]
  vamp_regularization: tune_on_validation
scaling:
  spatial_scale: weighted_rms_radius_in_fixed_normalized_E
  min_informative_scales: 5
  min_dynamic_modes: 2
  time_factor: shared_power_law
inference:
  pilot_nulls: 0
  confirmatory_nulls_min: 99
  multiplicity: holm
  group_bootstrap_replicates: 1000
  decision_margins: freeze_after_pilot
resources:
  device: auto
  max_ram_fraction: 0.65
  max_vram_fraction: 0.65
  sql_threads: 4
~~~

Sensitivity, one factor at a time around primary then only justified interactions: d∈{10,25,50,100,200,300}, α∈{0,0.5,1}, beta∈{0.75,1}, window∈{5,20}, weighting∈{unit,1/distance}, k_graph∈{10,20,40}, Wishart k∈{2,3,4,5}, union vs mutual, binary vs heat affinity, raw PPMI vs SVD and matched GloVe. Record requested vs actual rank/k when bounded by size; do not silently substitute settings in confirmation. String tune_on_validation is a design placeholder: actual frozen confirmatory YAML must contain numeric values, accepted tolerances, fixed primary metric family, sample/coverage floors, seeds and resource bounds. Fail closed if placeholder remains.

## 3. Implementation slice A — corpus identity, split and sparse counts

Dependencies: PR29. First reproducible software increment, before any SVD.

A1. Stage only text.txt, occurrences.parquet, assertions.parquet and manifests using verified compact mirror logic from text_joint_colab/text_corpus_catalog. Compute corpus_audit.json. Check document counts, per-document word count, exact source hashes and completeness. Recover exact historical 718/7161-lexeme task cohorts from saved experiment.json/manifest if accessible. Do not select documents by these output counts. Mark legacy reproduction unavailable if manifests missing; continue new pilot with explicit verified cohorts. Historical cohorts are smoke/regression, not fresh test evidence.

A2. Split document groups before vocabulary, contexts, thresholds or statistics. Group exact duplicates and available near-duplicate/series metadata; record grouping algorithm. Deterministic sorted group IDs + seeded split; actual document/token counts, coverage and domain balance. Disjoint groups asserted. Validation for choices, test only final scoring. No vocabulary or normalization statistics inferred from test. Source metadata may be inspected for splitting without reading target outcomes.

A3. Extract original word positions with the legacy normalization and occurrence_id order. Export a train vocabulary with stable lexeme_uri plus local contiguous term_id; record full mapping including excluded low-frequency/unknown terms. Keep positions before filtering; OOV never closes gaps. Identical registry across Text and geometry comparisons. ConceptNet URI alignment only secondary, one-to-one mapping plus ambiguous/unmapped report. Primary unigrams; n-grams separate future config.

A4. Extend bounded positional helper: per document, per lag δ in [1,max_window] produce count of source_word,target_word. Use DuckDB integer aggregation over offsets or a bounded streaming positional implementation; keep halo across chunk boundaries, no double count, no document crossing. Store raw per-lag forward counts and per-document term frequencies once; derive window≤w by sum. Unit weights: C_δ aggregated as int64/HUGEINT with checked cast; inverse-distance after counts in float64. Symmetric X = C_forward + C_forward^T, including twice a diagonal self-type count (two oriented contexts of two distinct token occurrences); record policy. For graph retain forward C and binary presence with self-loop policy matching old loader; for random walk use weights. Count matrix for train-eligible vocabulary uses fixed endpoints; record omitted mass and context exposure. Test lag pairs may be created after freeze for scoring only.

A5. Implement sorted shards and CSR materialization with bounded row blocks. No dense N×N, no full Cartesian join of repeated words. Preflight candidate bound Σ_d w*T_d, exact total before filtering Σ_d Σ_{δ=1..w} max(T_d−δ,0). Conserve counts; resource failure = explicit skipped_budget or FAILED; new named sample contract if needed. No silently clipped graph or matrix. Test empty docs, window>doc length, repeats, Unicode, duplicate/empty lexemes, boundary/halo, OOV, cap equivalence, large counts, deterministic order.

Outputs: corpus_audit.json, documents.parquet, splits.parquet, vocabulary.parquet, counts/doc_shards, count manifests, train_forward.npz, X_train.npz, margins.npz, counts_audit.json. Each artifact shape/dtype/nnz/hash/provenance. No raw corpus/vocabulary in public Git.

### A reference fixture (must be executable in unit tests)

Document A = [a,b,a], B = [b,c], w=2, all terms eligible. Forward counts a→b=1, b→a=1, a→a=1, b→c=1; total 4. In order a,b,c:

~~~text
C = [[1,1,0],
     [1,0,1],
     [0,0,0]]
X = [[2,2,0],
     [2,0,1],
     [0,1,0]]
~~~

X total 8; row/column sums [4,3,1]. For beta=1, shift=1, M_ab=max(0,ln(4/3)), M_bc=max(0,ln(8/3)), M_aa=0. Also verify c→b. If b becomes excluded, keep a→a at original lag 2, never fabricate lag 1. Old loader's unfiltered forward graph must match C including weights and lexeme URIs. Compare full/capped inputs with identical compact sources. Split leakage test: introduce test-only term and assert train artifacts remain byte-identical (excluding test manifest fields).

**Gate A:** verified source, deterministic document groups, no leakage, parity with old unfiltered Text-count builder on fixtures, valid CSR, no cross-boundary edges. Run existing text/catalogue tests and new corpus/count tests; publish resource/audit report. If real corpus unavailable, A code may pass synthetic CI but data gate remains inconclusive.

## 4. Slice B — PPMI–SVD factorization

B1. Validate CSR nonnegative finite, sum duplicates, drop explicit zeros; compute r_i=sum_j X_ij, c_j=sum_i X_ij. q_j=c_j^beta/sum(c^beta), beta=0.75. For each positive X_ij, M_ij=max(0,log(X_ij)−log(r_i)−log(q_j)−log(shift)); zeros implicit. Float64 for logs/margins. Zero row or column flagged; no log(0), no dense pseudocounts. Save gamma, shift, rank and masks.

B2. Fit randomized_svd on CSR up to d_max (subject to positive numerical rank, min(shape) and memory). For tiny matrices compare exact dense SVD; for medium validate against scipy.sparse.linalg.svds/PROPACK if available. Sort factors consistently; save U,s,Vt. At d, α use E_w=U[:,:d]*s[:d]**α; E_c=Vt[:d].T*s[:d]**(1−α). Verify E_w E_c^T represents the same truncated approximation for positive retained singular values. Keep E_w raw and separately unit-normalized, and E_c raw. Do not use sklearn fit_transform output as balanced E. Zero row/norm mask; no fictitious OOV vectors.

B3. Numerical gates: finite ordered positive s, orthogonality ||UᵀU−I|| and ||VᵀV−I||, normalized triplet residuals ||MV−UΣ|| and ||MᵀU−VΣ||, reconstruction relative error on fixture and sampled/probed estimate for approximate full run. Report total ||M||_F² and fraction sum(s²)/total; don't equate to explained variance of centered PCA or exact residual identity for approximate solver. Proposed small float64 fixture tolerances 1e-10 for exact factors, 1e-6 for balanced reconstruction relative to same factors; randomized acceptance relative to exact/reference error on pilot, freeze before real confirmatory. No explicitly formed MᵀM. Near-degenerate modes compare subspaces, not signs.

B4. Audit semantic geometry: duplicate vector counts, zero rows, norm-frequency correlation, anisotropy, top-neighbor hubness, neighborhood overlap across α/rank/seed/document refit. Use PIP/Gram comparisons on common anchors, Procrustes only where needed. Neither rank nor α constitutes hierarchical level or dynamical time.

Outputs: ppmi.npz, svd_factors.npz, embeddings/{rank,alpha}/word_raw.npy, word_unit.npy, context_raw.npy, mask.npy; svd_audit.json, vector_audit.parquet. IDs hash tied to arrays. Save one d_max factorization per X/solver for slicing (refit separately on document replicates). No repeated factorization solely for alpha. **Gate B:** fixture parity, numeric audit and reproducible restore; honest rank deficiency and budget failure.

## 5. Slice C — geometry, Wishart and nSBM pilot

C1. On fixed valid term mask, use batched exact cosine search for compact E on CPU and CUDA. Exclude self, deterministic stable ID ties, return indices + distance_kind. Convert existing 1−cos outputs to chord sqrt(2*distance). Reuse max-k neighbors for Wishart sweep when metrics/IDs identical. Raw sparse PPMI control uses sparse CPU block products or separately validated sparse ANN; never existing CUDA .toarray() on raw M. Exact GPU tiling avoids N² storage but not quadratic work or sort; measure pilot throughput; large ANN allowed only with predeclared Recall@k floor (candidate 0.95), exact held-out query check and sensitivity. No mixed precision/backend inside one graph without a declared contract.

C2. Geometry graph: construct unordered union of kNN edges (one per pair, no self, explicit isolates) plus separate symmetric affinity CSR. Primary binary; heat weights exp(−distance²/(2h²)) or local scale as sensitivity, h tuned on validation and frozen. Store reciprocity, degree/strength, components, density, hubness, graph hash. Cosine is not probability.

C3. Wishart: call existing wishart_cluster on sorted chord neighbors with explicit significance/min_size. Preserve noise flags and original IDs. Sweep k independent from k_graph; build Jaccard lineages, splits/merges, stability and centroid drift. For genuine nested branch start from first partition, promote noise to individual singleton objects, keep original member lists and mass. At every level centroid = weighted mean of original unit vectors (carry sum vector and mass; re-normalize only for direction, store norm and RMS spread). Zero centroid flagged, do not force merge. Compute kNN among current representatives; pass sample_weights=original mass and min_cluster_mass to existing Wishart; compare unweighted variant, because weighted implementation uses log(weight)−log(radius), not replicated point density. Compose parent mappings down to original term IDs, preserve no-change/stop reason. Candidate stop: no accepted merge, n≤2, max_levels or resource cap; no target 3 blocks forced. Exact centroid/mass/nesting/noise tests.

C4. Add undirected single-relation graph-tool adapter for kNN, with one unordered edge counted once, paired test/rewire semantics and explicit binary model. Reuse fit_one compatibility logic but do not alter directed layered Text/ConceptNet path. Flat DC-SBM and nested DC-SBM same graph/restarter budget, score mdl_bits, compose original partitions; repeated root=1 ignored. If undirected adapter/null not validated, label pilot diagnostic only. Never pass similarity weight expecting weighted SBM; weight-model extension separate. For Text keep observed relation and directed H1, derive same train mask from registry. Score MDL per graph only; no raw MDL comparison across graphs with different edge counts.

C5. For comparison independent of Wishart/nSBM: flat density/size-matched partitions, optional HDBSCAN hierarchy and unprojected PPMI rows. Match levels by nearest log effective block count B_eff=exp(−Σ p_a log p_a) within a validation-frozen tolerance, e.g. 20% multiplicative; no matching possible → report missing. Use uniform lexical type mass primary for partition comparison; token mass secondary. On fixed common IDs measure AMI/ARI/VI, overlap, coverage, noise policy; rerun matching on every null. Export semantic cards (mass, radii, representative terms, enriched contexts/relations, parent-child, cross-document stability) to private experiment outputs, not Git. Do not name themes based on block numbers alone.

**Gate C:** small 718/7161 historical cases if verified, then grouped pilot. Flat/nonhierarchical and nested synthetic fixtures, no false nesting from independent k, test exact kNN & optional GPU parity. No full-size significance claim. Outputs: knn shards, affinity.npz, graph contract, partitions.parquet, parents.parquet, lineages.parquet, level_cards, comparisons and pilot report. GloVe optional after primary pipeline; matched in-domain counts/vocab/dimensions for fair baseline, pretrained external separately.

## 6. Slice D — hierarchy confirmation and stability

D1. Freeze primary parameters, support mask rules, matched-scale rule, minimum coverage/effect, practical noninferiority margin, multiplicity family and null sample budget on validation; record protocol hash. Example candidate criteria: at least two nontrivial levels, shared-type coverage ≥0.8, median refit ARI ≥0.5 (legacy H1 threshold is a starting point), positive excess MDL beyond flat/geometry null; revise only using pilot calibration, not test. Independent document groups or external corpus for replication. Test labels/transition counts not used to select partitions.

D2. E1 full-pipeline nulls: within-document position permutation preserving frequencies, re-count → PPMI → SVD → kNN → nSBM/Wishart. Nonhierarchical anisotropic continuous or single-scale mixture with matched N, covariance/density and frequency effects; re-run graph construction. Undirected degree-preserving rewires and flat DC-SBM sampled graphs for excess nested description (validate degree/support/mixing; do not call directed null on symmetric arcs). E2 correspondence null permutes term IDs within fixed frequency/degree groups without changing cloud; random size/mass-matched partitions separately. No permutation of embeddings as test of geometric hierarchy itself.

D3. Repeat document-group bootstrap/subsample refits, 20 as initial candidate, preserve training/test separation and exact identities; graph p-sampling and geometry point sampling are different experiments. Use whole groups for uncertainty, not millions of dependent word pairs as independent observations. At least 99 valid null replicates per chosen primary test, raise budget if Holm family/power require. Same optimization budgets/selection in null, preplanned seeds, failed replicate policy and diagnostics. p=(1+#null≥obs)/(B+1), Holm; report effect size and grouped confidence interval. If maximum over scales used repeat maximum for every null. Do not stop because an attractive p appears.

D4. Classify E1/E2 separately. supported requires completed tests, preregistered practical effects + corrected significance + replication/stability/coverage; not_supported for adequately powered completed test that fails criteria (not proof of absence); inconclusive when controls, data, power or implementation missing. Historical Text 53→21→8→3 had no nulls and is not confirmatory. **Gate D:** primary reports, complete null ledger, no test selection, semantic interpretation distinct from statistics.

## 7. Slice E — slow dynamics on a fixed reference process and on text trajectories

E1. (Here E1 is slice task, hypothesis IDs remain in §0.) Freeze a common state population V* from train validity and chosen compared representations; for diffusion choose largest connected positive-degree component of symmetric weighted Text reference, report dropped type/token/stationary mass. All partitions compared on the same V*, not separate largest components. Preserve full source graph and masks. Define A_ref=C_train+C_train^T on V* (documented diagonal convention), D=diag(A1), P=(I+D^−1 A)/2, π_i=D_ii/sum(D). Check row sums, nonnegativity, stationarity and detailed balance. Separate P_geo built on affinity, optional legacy linear Haken J=−aI+bS (same parameters) as comparison; not primary reference. Teleport only explicit alternative. No language cognition/physical time claim.

E2. Symmetric similar matrix B=Π^(1/2)PΠ^(−1/2) for reversible P. eigsh leading eigenvalues, remove all stationary λ≈1 and track connected components; slow modes 0<λ<1, τ=−1/log λ in steps, residuals, gaps, IPR. Convert eigenfunctions to original ID coordinates and Π-orthonormalize. Degenerate eigenspaces compared as subspace; compare at shared rank m=min(requested, available nontrivial dimensions); if insufficient mark not comparable, no padded roots. Large singular value of PPMI is not slow eigenmode.

E3. For each full nested/flat partition S (N×B indicator; noise singleton in primary), M=SᵀΠS, R=M^−1 SᵀΠ. Build Q=RPS by aggregating sparse edge flows, no N×N projection matrix. Q stochastic and π_coarse=Sᵀπ stationary; this is a construction invariant, not evidence. Compute direct T_l(t)=RP^tS vs Q^t. For small B use exact sparse/dense products, for large B matrix-free multiply by common random probes or sampled columns in chunks; report estimator error and probe seed. Never materialize P^t dense. Error e_l(t)=||M^(1/2)(T_l(t)−Q^t)M^(−1/2)||_F/sqrt(B), or unbiased estimate of squared norm with fixed probes, report exact vs estimated. Lift coarse slow modes SΦ_coarse, Π-QR, overlap ||Φ_fineᵀΠ SΦ_coarse||_F²/m after orthonormalization; principal angles. Compare random mass/size matched partitions with the same operator, B, coverage and m. Also compare flat, spectral and optional Markov Stability; if optimized on P_ref, held-out observed process is necessary independent criterion.

E4. Actual text dynamics: use original token positions to extract ordered lag pairs (1,2,4,8,16,32,64) within each doc. Save eligible and all pair denominators; OOV never causes artificial adjacency. Use train counts to estimate P_obs(τ) with predeclared backoff (unigram + smoothed conditional) for row zero/unseen; validation chooses regularization. On held-out docs score conditional word and/or block predictions with same target space, support and OOV policy. Check Chapman–Kolmogorov against direct lag counts, not assume Markov/stationarity. For block prediction compare aggregated empirical T_l, Q_l^t and direct lag model; when scoring words include within-block emission model fitted on train. Include unigram and flat Markov baselines. If empirical weights not stationary, report row-conditional errors with actual source mass, not reversible τ formula.

E5. VAMP on sequences e(w_t): use fixed train embedding (not refit on test), center time-0/time-τ features with train means; C00,C01,C11 from eligible train pairs, whiten with regularization or numerical positive eigenspace; K=C00^−1/2 C01 C11^−1/2, SVD. Train left/right functions; evaluate frozen VAMP-E or equivalent held-out predictive score with test covariances and same mode rank, group CIs. Compare SVD geometry, cluster indicators and reference features at matched rank/complexity. For many block features avoid full covariance where memory exceeds preflight; use low-rank/sparse operator or explicit skip. Distinguish singular predictability from relaxation times; no nonlinear slaving claim. Optional after linear gate: existing Haken cubic dynamics with separate nonlinear perturbation/slaving test.

E6. Required unit fixtures: 4-state reversible lumpable chain with two blocks (exact T_l(t)=Q^t for every t); non-lumpable chain with same coarse one-step flux but different higher-step transitions; stationary eigenvalue exclusion, disconnected input, unequal π, eigenbasis rotations, permuted IDs, directed nonreversible chain, OOV lag gap and no cross-doc pairs. Check principal angle for identical vs orthogonal subspaces and test-only data mutation leaves train artifacts unchanged. Small exact synthetic dynamic-scaling fixtures before E4.

**Gate E:** T/Q/π invariants and test scoring correct; E3 conclusion only if preservation exceeds matched null AND held-out prediction passes predefined practical criterion. Publish spectra, modes, component/coverage audit, transition scores, e_l(t), overlap and group uncertainty. Zero result or disagreement between P_ref/P_geo/P_obs is a finding, not a bug to tune away.

## 8. Slice F — self-similarity and exact informational test

F1. Fix geometric space E at one selected d/α; hierarchy level scale r_l = sqrt(Σ_a Σ_{i∈a} μ_i||e_i−c_a||² / Σ_i μ_i), centroids unnormalized in this metric; μ uniform lexical mass for primary or fixed π for dynamic mass sensitivity. r=0 singleton and one-block curve excluded; record individual radii, masses, finite range, effective count. Require candidate ≥5 informative scales, ≥2 comparable nonstationary modes for spectral comparison, sufficient r range and coverage frozen on validation. If natural hierarchy has fewer levels, report E4 inconclusive and analyze independently parameterized geometric covers as a different scale family; do not manufacture intermediate hierarchy levels solely for collapse.

F2. On fixed reversible mixing P_ref and fixed partitions define R_l(t)=Σ_a π_a T_l(t)_{aa}. F_l(t)=(R_l(t)−Σ_a π_a²)/(1−Σ_a π_a²), π_a=Sᵀπ. F_l(0)=1 and mixing limit zero; denominator zero → not comparable. Compute exact trace for small B, seeded importance/probe estimator with uncertainty for large B (same estimator on controls); never use only Q^t if testing actual projected dynamics. Fit one z in F_l(t)≈f(t/r_l^z) on train/validation scales and times using predetermined interpolation grid/weights; positive z candidate but allow no-scale/null z=0. Compare with no shared rescaling, exponential/mixture relaxation and unconstrained per-level time factor penalized or scored out-of-sample. Hold out scales/time windows and replicate on independently estimated document reference; evaluate frozen z and curve f without retuning. Avoid interpolating outside fitted domain. Report collapse error, time/scale support, CI across document refits, null p. A nice visual collapse is not evidence alone.

F3. Separately test metric balls N(r), correlation integral, mass–radius in fixed E, uniform type and frequency measures clearly distinguished. Greedy cover is an algorithmic bound/estimate, not exact minimum; repeat seeds and sample-size sensitivity. Fit power law vs exponential and plausible alternatives, use held-out scales and uncertainty (overlapping radii not iid); avoid boundary saturation. Multifractal Z(q,r) on specified partition/measure and adequate range; empty boxes/negative q, monotonic D_q and finite-sample bias. Graph box-covering from selfsim_metrics remains separate. Synthetic nonfractal manifold, finite mixture, planted recursive fractal, dynamic nested-without-scaling and with-scaling; verify discrimination and measure power before confirmatory.

F4. I1 coding of exactly the same normalized lexical sequence + doc boundaries (not raw text bytes, not shortened ID stream). Train-frozen unigram canonical Huffman; compact varint+compression baseline; smoothed flat Markov; hierarchy block/child transitions with within-block word probabilities. Fit all tables on train, choose contexts/smoothing on validation. Use explicit escape for unseen lexeme/transitions and raw UTF-8 normalized token or equivalent reversible dictionary extension; test cannot alter table. Compare like-for-like: probability log-loss in bits/token separately from actual integer code length and archive bytes. Full total includes vocabulary/ID table, partition/parent data, codebook, lengths, OOV, boundaries, residual and codec header; common externally supplied model cost report separately with declared amortization. If using arithmetic/range coding use same entropy backend across model comparisons. Existing encode_symbols builds adaptive codebook, so new frozen API must be independently tested; never call encode_symbols(test) and label train-frozen. Exact round-trip for every code; single-symbol, empty doc, OOV, truncated/corrupt code, skewed frequencies, canonical tie order. H(C)+H(W|C)=H(W) for deterministic C(W); gain requires conditional structure/regularization, not simply two-stage unigram labels.

**Gate F:** E4/G1/I1 separately supported/not_supported/inconclusive, no claims from three levels or code length proxy; exact decode SHA and full archive accounting. Full graph grammar and W/S/I validation remain follow-on research in general roadmap.

## 9. Slice G — orchestration, Colab and delivery

Implement stage DAG (A→B→C; C→D and C→E; D/E→F), not one monolithic notebook. Thin command examples (future interface):

~~~bash
python -m semmap_haken.vector_research.cli plan --config configs/vector_research_pilot.yaml
python -m semmap_haken.vector_research.cli run --config configs/vector_research_pilot.yaml --run-id svd-pilot-01
python -m semmap_haken.vector_research.cli resume --run-id svd-pilot-01
python -m semmap_haken.vector_research.cli verify --run-id svd-pilot-01
python -m semmap_haken.vector_research.cli report --run-id svd-pilot-01
~~~

Layout: immutable experiment.json (scientific identity; required by JointDriveSync), manifest.json (code, config, environment, hashes), plan.json (task graph + budget), progress.json, stage/<task_id>/manifest.json + verified outputs + COMPLETED, report/metrics.parquet, report/evidence.parquet, report/report.json, report/report.md, root COMPLETED when all planned tasks accounted for. Stage cache key includes input digests, code/solver versions, config, seed and dependency IDs; no use of orphan/incompatible output. State execution (planned/running/completed/skipped_budget/failed) separate from scientific verdict (supported/not_supported/inconclusive/not_tested). Root completion includes explicit skips and does not imply science supported. New scientific settings/source/code → new RUN_ID. Resume same validated identity, no rewriting source markers, one writer lock. Drive publish blobs then LATEST.json; corrupt/truncated blobs fail restore, simulated interruption before pointer publication must retain prior snapshot. Resource knobs changing precision/backend count as scientific unless equivalence verified.

Colab 24: mount → pin exact future code SHA → install constrained extras and import check incl graph-tool (CPU) → restore/stage compact source → preflight → plan → run/resume → report. Config in first cell, no hidden logic in notebook. CPU sparse SVD is reference; GPU only dense compact E kNN / validated kernels. Monitor CPU RAM/VRAM/local SSD/Drive quota, candidate pair bound, CSR nnz, factor workspace, task count and number of graph-tool fits. Example for 100k square float32: dense input 40 GB; two 100k×300 factors 240 MB before workspace; exact kNN is O(N²d) work even tiled. Measure actual wall time/peak RSS/VRAM, batch size, ANN recall, kernel backend; no estimated speedup claimed. Nulls run one dataset/refit at a time or bounded parallelism, cache only verified artifacts, explicit budget; do not silently drop nulls. Local scratch, incremental checksum snapshots after each expensive replicate. Smoke CI no GPU required; graph-tool and CUDA integration test real optional environment, skip disclosed. No fake science from mock fitter.

### PR sequence and verification commands

The general plan uses A–G for broader program. This document refines A–F for the immediate vector experiment; orchestration work begins with A, is integrated across slices, and is completed with F. Broad roadmap PR G (graphon/graphex) remains separate. Each implementation PR may be accepted independently against its gate and should link this specification; create branches from verified predecessor rather than merge draft stack automatically.

| Ticket / branch suggestion | Implement | Acceptance test commands (after implementation) |
|---|---|---|
| A feature/vector-corpus-sparse-counts | corpus, counts, config, minimal stage contracts | python -m pytest -q tests/test_text_joint_catalog.py tests/test_text_corpus.py tests/test_vector_corpus.py tests/test_vector_counts.py |
| B feature/vector-balanced-svd | ppmi + factors + audit | python -m pytest -q tests/test_vector_svd.py tests/test_vector_counts.py |
| C feature/vector-hierarchy-pilot | geometry, direct and recursive Wishart, undirected adapter, comparisons | python -m pytest -q tests/test_vector_geometry.py tests/test_vector_partitions.py tests/test_text_hierarchy_compare.py tests/test_semmap_haken_wishart.py |
| D feature/vector-hierarchy-validation | null/refit pipeline, semantic cards, statistical decisions | python -m pytest -q tests/test_vector_nulls.py tests/test_vector_partitions.py tests/test_h1_science.py |
| E feature/vector-slow-dynamics | common P_ref, lag transitions, VAMP, quotient/lift | python -m pytest -q tests/test_vector_transitions.py tests/test_vector_reduction.py tests/test_semmap_haken_dynamics.py |
| F feature/vector-scale-coding-colab | scale tests, frozen coding, complete runner/notebook/report | python -m pytest -q tests/test_vector_scaling.py tests/test_vector_coding.py tests/test_vector_resume.py tests/test_grammar_huffman.py |
| final integration | pinned notebook 24 clean run, resume, existing regressions, CPU/GPU parity | python -m pytest -q ; actual T4/L4 notebook smoke and recorded run manifests |

Tests named test_vector_* do not yet exist. Before each PR verify actual test inventory and run applicable existing tests. No claim of green CI from this document. Do not require all GloVe or codec/graphex ablations before beginning A–E.

### Report schema and definition of done

metrics.parquet key = run_id, task_id, document_group/split, representation, operator_id, rank, alpha, window, cluster_method, scale_axis, scale_id, metric_id, replicate_id. Values: value, unit, numerator/denominator, population_hash, coverage, uncertainty bounds, null_family, n_valid/n_failed, adjusted_p, status, artifact hash/ref. Separate full-fit descriptive reports from held-out; use hashes to prove same data and state population. Each hypothesis has primary criterion, observed effect, comparator, null/CI, valid/failed replicates, decision, limitations. No arbitrary readiness percentage.

Minimal first deliverable: verified compact source and split + exact sparse C/X artifact + tests (A). Stop and fix any gate failure before relying on its outputs downstream. Scientific final requires E1–E4 evaluated separately; if E4 cannot be tested due to range/power, explicit inconclusive is acceptable. A–E can yield a useful hierarchy/dynamics result even if E4/I1/G1 are negative. No empirical result was produced by writing this plan.

## 10. Review checklist and source pointers

- [ ] Verify parent commit, compare against PR29 and existing general plan; preserve old runs, code and schemas.
- [ ] Reconcile unit forward window with symmetric PPMI input and observed lag dynamics; no ConceptNet leakage into primary embeddings.
- [ ] Confirm full corpus/document selection and original positions; split before fitting; no test-only lexeme/parameter leakage.
- [ ] Check sparse numerical and GPU distance semantics; no dense square PPMI/Gram/operator; actual backend logged.
- [ ] Distinguish induced hierarchy from evidence, raw PPMI rank from spatial radius, stationary-flow invariant from slow-mode preservation, VAMP singular values from relaxation times, Huffman from discovered grammar.
- [ ] Preregister primary outcomes, multiple testing, null invariants and power; independently evaluate on held-out documents; explicitly account for missing tasks.
- [ ] Review exact decoding, resource budget and verified restore; record deviations/limitations.

Methods: [Levy, Goldberg, Dagan 2015](https://aclanthology.org/Q15-1016/), [Halko et al.](https://arxiv.org/abs/0909.4061), [Peixoto](https://arxiv.org/abs/1310.4377), [Wu & Noé: VAMP](https://arxiv.org/abs/1707.04659), [Song et al.](https://www.nature.com/articles/nature03248). Project method skills (read during design): [svd-semantic-embeddings](https://github.com/stanta/skills_superset/tree/main/atomic-skills/svd-semantic-embeddings), [svd-numerical-methods](https://github.com/stanta/skills_superset/tree/main/atomic-skills/svd-numerical-methods), [svd-multiscale-research](https://github.com/stanta/skills_superset/tree/main/atomic-skills/svd-multiscale-research), [github-pull-request-workflows](https://github.com/stanta/skills_superset/tree/main/atomic-skills/github-pull-request-workflows). These provide methodological guidance; they do not establish results on this corpus.

This specification is deliberately documentation-only. Implementation starts after review with slice A, on the verified dependency branch. No source corpus, private Drive path, unpublished token data, credentials or model artifacts belong in this public repository.
