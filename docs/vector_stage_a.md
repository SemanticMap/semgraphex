# Vector research — Stage A: verified corpus and sparse counts

Research plan: PR #30, docs/svd_vector_dynamics_implementation_plan.md.
Implementation base: PR #29, 2b2d7a4fc14f5f3f24188757a174b32964370c93.
This is the data preparation slice, not SVD/hierarchy/dynamics evaluation.

## Colab

Open notebooks/24_vector_multiscale_research_colab.ipynb. Select T4/L4 or CPU.
The first code cell contains all paths, run ID and parameters; select the
actual corpus used for Colab 23. The notebook runs the importable CLI in a
separate process, from a pinned Git commit, not hidden notebook state.

- CPU: verified compact staging, normalization and positional token shards,
  bounded spawn workers per document, multi-threaded DuckDB aggregation.
- CUDA: optional exact int64 packed-pair sort/unique for large documents.
  One parent GPU owner, concurrent small-document CPU workers; no CUDA fork.
  Before counting, a real CUDA-vs-CPU integer parity fixture must pass.
  AUTO uses CPU for small inputs or unavailable CUDA, and can fall back on
  exact CPU reduction after CUDA OOM; explicit cuda fails if unavailable/OOM.
  Counts of pairs processed per backend appear in the report. Speedup has not
  been established by the design alone.
- No dense vocabulary-square allocation. GPU accelerates pair reduction,
  not Parquet IO or DuckDB; aggregate CSR and SQL remain CPU tasks.
- Preflight uses CPU affinity/cgroup limits, available RAM, actual free VRAM,
  candidate pair count and scratch estimates. Resource knobs can be adjusted
  on resume; do not silently truncate the scientific population.

## CLI (after installing the text extra on Python >=3.12)

    python -m pip install -e '.[text]'
    python -m semmap_haken.vector_research.cli \
      --corpus "$CORPUS" --work-root "$WORK" \
      --output "$WORK/runs/stage-a-01" \
      --drive-run-dir "$PERSISTENT/runs/stage-a-01" \
      --window 5 --max-lag 20 --min-count 5 \
      --workers auto --device auto --resume

Repeat --corpus for compatible disjoint published roots or use --catalogue for
an existing verified catalogue. The optional --groups-json maps catalogue
document_key to a common group ID, e.g. for near-duplicate documents or a series.
The catalogue rejects exact duplicate texts. Default grouping uses text hash;
near duplicates are not automatically detected and thematic stratification is
not implemented in this slice. Inspect cohort metadata and supply a group map
before confirmatory research. Split is seeded by group count; report actual
document and token fractions. For historical single-document engineering
regression use --fractions 1 0 0 --min-count 1 with a distinct run ID. This is
not held-out scientific evidence.

If the original root completion marker is missing but the full published
compact manifest and all documents verify, --allow-missing-root-marker
explicitly uses the existing local compact recovery. It never writes original
source markers or reads expanded capped edge archives. Use a new run ID if
the corpus, split, vocabulary policy, scientific config or code changes.
For interruption, rerun with --resume; do not delete locks until verifying
there is no active writer. To recover a completed remote run with damaged
local output, move the local directory aside and restore into an empty path.

## Artifacts

    experiment.json                     immutable science, code, sources, split
    runtime_history.json                measured CPU/RAM/GPU resource selections
    progress.json
    corpus/documents.parquet            source IDs, hashes, archive states
    corpus/splits.parquet               group, split, original word count
    corpus/corpus_audit.json            source/coverage and actual split counts
    tokens/<doc hash>/tokens.parquet    original dense position, lexical word
    tokens/<doc hash>/frequencies.parquet
    vocabulary/vocabulary.parquet      train-only term_id, URI, eligible, matrix_id
    counts/<train doc hash>/lag_counts.parquet
    matrices/train_forward.npz         forward directed integer CSR, primary window
    matrices/X_train.npz                symmetric integer CSR = C+C.T
    matrices/margins.npz
    report.json
    manifest.json
    COMPLETED

Per-stage manifest hashes and completion markers are validated before reuse.
Every source text and registered compact occurrence/assertion Parquet is
verified. All normalized documents preserve original positions, including
rare/unmapped words. Only TRAIN contributes to the vocabulary and lag counts.
The vocabulary retains all train types with term_id, eligibility and contiguous
matrix_id only for eligible types. Raw lag shards include excluded rare train
types, so later refits/thresholds need not fabricate positions. Held-out
normalized documents are stored but no held-out count model is fitted.
Per-document lag records are exact integer (lag,source_id,target_id,pair_count).
For primary C, retain eligible endpoints and sum lag<=window. X=C+C.T doubles
diagonal same-type pair counts because there are two oriented contexts.
Rows and columns follow eligible matrix_id. Counts never cross documents.
A known OOV at an intermediate position must not compress the token lag.

The report records original train pair mass, retained/dropped pairs, nnz,
zero rows, backend pair counts and execution status. No positive hierarchy
claim follows from data preparation. Budget exhaustion raises an explicit
error and retains already published stages. No prefix clipping.

Local verification:

    python -m semmap_haken.vector_research.cli --output "$OUTPUT" --verify-only
    python -m pytest -q tests/test_vector_corpus.py tests/test_vector_counts.py \
      tests/test_vector_stage_a.py tests/test_text_joint_catalog.py

GPU parity test skips if no accelerator is available. CPU CI and a clean real
Colab run are distinct gates; see PR checks and the actual run manifests.
