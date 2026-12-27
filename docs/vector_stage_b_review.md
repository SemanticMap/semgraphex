# Stage B: code review and CPU/GPU performance

Review date: 2026-12-27. Baseline: dfd4b400650bd0fd6f71bf79a06707705f0f6649, branch feature/vector-ppmi-svd. Scope: sparse PPMI, SVD, audits, resource preflight and resume. Stage A corpus data and split are unchanged. No full-corpus SVD or GPU performance experiment is claimed.

## Correctness findings fixed

1. **Empty PPMI is valid.** The former transform raised ValueError for a fully zero matrix after positive clipping/shift; this caused the failing test for beta=.75, shift=2. Transform now returns empty CSR, zero masks and no_positive_ppmi. Runner publishes explicit skipped factor/embedding artifacts and completes with data_status=no_positive_ppmi, evidence_status=not_tested. No invented rank or zero-vector geometry. Completion, interrupted resume and load_variant refusal are regression-tested.
2. **False empty exact-reference submatrix.** Independently selected highest-degree rows and columns may have no intersecting nonzeros even when the full matrix is nonempty. A 328x328 block-bipartite fixture reproduces this. Reference selection falls back to columns supported by the selected rows, retaining an independent exact CPU SVD check.
3. **CPU sketch allocation mismatch.** sklearn could allocate rank+oversampling columns although memory planning capped width by min(shape). Clamp oversampling to the declared sketch width for CPU as already done for CUDA. This matters for wide/small matrices and large oversampling.
4. **Dtype-sensitive resource guards.** Float64 GPU factors/workspace were estimated with the same coefficients as float32. Guards now account for scalar bytes, explicit bounded audit workspace and sample diagnostics. Estimates remain guards, not measured peaks.
5. **Precision configuration and finite audits.** CUDA matmul precision uses either the modern fp32_precision API or legacy set_float32_matmul_precision, never both; settings restore on failure. Nonfinite residual/Gram diagnostics cannot pass the numerical gate.

## Performance changes implemented

- PPMI uses two CSR boundary searches per chunk and row-span repeat instead of a binary search per nonzero. Read-only shared CSR, disjoint writes, bounded thread tasks; no process copies of the matrix. Existing runner caps PPMI workers at min(threads,8); benchmark rather than increasing blindly.
- Float64 residual audit shares CSR and its transpose across bounded workers. It partitions singular-vector columns, chooses block/worker counts under a 512 MiB residual-temporary budget, limits nested BLAS to one during residual workers, and keeps deterministic reduction order. Gram calculations can use BLAS threads separately. This does not claim SciPy sparse multiplication itself became multithreaded.
- Sampled geometry comparison computes ||XX^T-YY^T||F through feature Gram matrices X^T X, Y^T Y, X^T Y. It no longer allocates two sample-by-sample matrices. Reuses reference neighbors for identical common IDs and batches query-by-candidate scores. Metric and tie policy preserved up to floating rounding.
- CUDA solver records stream phase times (upload, range finder, reduced SVD, export), VRAM peaks and actual sketch width. These are instrumentation, not measured speedup evidence. M and M^T were already kept on-device during power iterations; this existing correct design is preserved.

## Local synthetic CPU measurements (not the user's corpus)

Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, sklearn 1.8.0, CPU affinity 5, CUDA unavailable. One warm-up, median of three calls except two for the large Gram and residual comparisons. Matrix 12000x12000, 996488 nonzeros. Original PPMI copied from baseline; positive outputs bitwise equal for this fixture.

| Operation | Baseline seconds | Changed seconds | Scope |
|---|---:|---:|---|
| PPMI, one worker | 0.04136 | 0.03034 | includes masks/norm computation |
| PPMI, four requested workers | 0.02908 | 0.02839 | only two 500k chunks for this fixture; not four-way scaling |
| Gram discrepancy, 4096 points, 100 vs 200 features | 0.62141 | 0.00940 | metric only, not the whole experiment |
| Residual audit, rank128 | 0.23212 | 0.18974 | serial block32 vs two active block64 workers; same statistics |

These microbenchmarks show a substantial algorithmic benefit for Gram diagnostics and modest gains elsewhere. They are not a forecast of runtime on 51787 terms, not an end-to-end speedup, and not CUDA measurements. Noise, NUMA, thread counts and sparse distribution can change results.

## Next improvements for a large-RAM multiprocessor/GPU machine

1. **Measure phase proportions first.** Retain fit_seconds/audit_seconds, add process-level IO/hash/snapshot timings before choosing the next optimization. GPU utilization alone is not the objective.
2. **GPU-resident residual audit (not implemented here).** On a high-FP64-throughput accelerator, calculate MV and M^T U before releasing device CSR/factors; float64 accumulation and a separate CPU reference sample remain mandatory. On GPUs with weak FP64, compare with the current bounded CPU audit. VRAM capacity alone does not determine FP64 speed.
3. **Bounded CPU/GPU pipeline (not implemented here).** Prepare beta=1 on CPU while beta=.75 SVD is on the sole GPU owner, then audit/serialize the prior result on CPU while the next GPU fit runs. Use capacity-one queues, explicit per-stage RAM accounting, immutable manifests and a single checkpoint writer. Do not fork initialized CUDA or launch many full SVD processes at one GPU.
4. **Reuse X statistics across betas/seeds (future).** Precompute verified log counts and margins once when memory permits; keep checkpoints/read-only lineage. Alpha/rank variants must continue slicing a single d_max factorization, not retraining.
5. **Many CPU cores are not automatically many sparse threads.** SciPy defaults to single-threaded code outside BLAS/LAPACK. Benchmark 4/8/16/32 thread budgets; avoid process_count*BLAS_threads oversubscription. On multi-socket hosts measure NUMA affinity and first-touch placement for CPU-only sparse work. Do not force all cores when memory bandwidth is the bottleneck.
6. **NVMe and persistence.** Compute on local storage. Consider separate uncompressed .npy factor arrays with mmap for repeated rank exports, verified once per immutable loader session. Do not remove checksum validation to obtain attractive timings. Stage B currently stores NPZ factors and validates on load_variant.
7. **Multiple GPUs (future).** Prefer one independent fixed-seed/bootstrap/beta experiment per GPU with disjoint output paths; only implement distributed range-finding after demonstrating single-GPU capacity is insufficient. Current code targets the selected default device and is not distributed.

For the reported 51787x51787 X, density is about 0.532%. A dense float32 copy alone is 10.73 GB (float64 21.46 GB); fitting it in VRAM does not justify dense SVD. At d_max=300, oversampling=20, the sketch is only 51787x320 (about 66.3 MB float32); two word/context factors are about 124.3 MB total. Sparse CSR plus transpose and QR workspace should be budgeted separately. Keep the sparse algorithm; do not increase scientific rank merely to fill the GPU.

## Verification and release limits

Added unit regressions: zero PPMI; row/empty-row/chunk boundaries for 1/2/4 workers; unchanged input; bounded sketch; parallel vs serial residuals; bounded audit workspace; finite-value rejection; feature-Gram equality and stable batched neighbors; precision-context restore. Added integration regressions: empty output completion/resume; disjoint degree-reference; dtype-aware guards. Existing CPU Stage A/B suites remain in CI. Python 3.12 and 3.13 matrix jobs no longer cancel each other on first failure.

Local numerical suite: 14 passed. Integration and the exact submitted source must be checked in the commit's GitHub Actions run. CUDA kernels cannot be validated on the local CPU-only machine; real-device tests and a clean Colab run remain required. Numerical settings/gates and source hashes remain fixed; use a new Stage B RUN_ID after this implementation change. Stage A must not be rerun merely because Stage B changed. Notebook25 is a separate unfinished delivery; this review does not claim it exists.

Primary references: https://docs.scipy.org/doc/scipy/tutorial/parallel_execution.html ; https://docs.scipy.org/doc/scipy/tutorial/thread_safety.html ; https://docs.pytorch.org/docs/stable/notes/cuda.html ; https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html . Project skills reviewed: svd-numerical-methods and rlm-roec-context-reasoning in stanta/skills_superset.
