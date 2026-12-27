# Stage C — vector hierarchy pilot (Wishart / nSBM)

This stage is based on the verified Stage A/B artifacts and the experiment
implementation plan in PR #30. No corpus reconstruction or SVD refit is
performed. Stage C is train-only exploratory; statistical confirmation,
document-group refits, nulls, dynamics and coding are later stages.

## Run

Notebook 26 uses Colab's existing Torch/CUDA environment for the geometry
and a separate CPU graph-tool interpreter for nSBM. It first tries a
configured/available graph-tool interpreter; otherwise it creates an isolated
micromamba Python 3.12 environment with graph-tool-base 2.98 (the version used
in Colab 23). The actual graph-tool version and numerical dependency versions
are frozen with the run; an explicit conda lock is stored when generated.
CPU and CUDA are supported; graph-tool never claims CUDA acceleration.

Default core pilot:
- A: vector-stage-a-01, B: vector-stage-b-01; new C: vector-stage-c-01.
- Common selected variants: beta=.75 and 1, d=100, alpha=.5.
- Near-zero threshold: 1e-6 times the median positive supported raw norm,
  computed separately per variant. Common support is the intersection.
  This is a declared exploratory mask, not a universal semantic threshold.
- Exact chord kNN, graph k=10/20/40, primary k=20, binary union.
- Direct Wishart k=2/3/4/5, primary k=3; min_cluster_size=2;
  h=.1 is a numeric pilot choice, not validation-tuned yet.
- Recursive weighted and unweighted Wishart, original type masses, max 8
  levels. No target count or forced merge/root.
- nSBM on primary geometry k=20 and induced directed Text on identical
  lexical IDs; three independent restarts per model and graph (12 fits).
  Configure restarts explicitly to reduce/increase the pilot budget.
- Same-graph flat and nested degree-corrected BlockState, binary topology;
  Text is directed single-relation, includes self pairs. This is a new
  single-layer adapter, not a rerun of the historical layered H1 protocol.
  Counts/heat weights are retained separately; neither is an SBM likelihood.
- Match levels by effective block count within factor 1.2, not by level
  index. Primary uniform type mass, secondary token-weighted VI. AMI
  explicitly skipped when B_left*B_right exceeds the declared budget
  (default 500,000); ARI and VI still reported.
- Every raw Wishart noise point gets its own full-partition singleton.
  Joint non-noise coverage and ARI are an additional diagnostic.
- Sensitivity profile adds ranks 10/25/50/200/300 and alpha=0/1 around
  primary beta=.75, with intersection mask recomputed for the new run.
  Optional --raw-ppmi uses sparse CPU products and direct Wishart only;
  --neighbor-rule mutual and --heat-bandwidth H are explicit variations.
  --nsbm-all-geometry requests fits on every selected variant and graph k.
  It is not the default (substantial additional fitting budget).
  --no-nsbm is a geometry-only run with its own scientific identity.

Resource controls: auto CPU affinity/cgroup budget; exact GPU top-k
with stable ties at computed precision, query tiles limited by free VRAM
and explicit batch size; FP64 CPU full-candidate reference for sampled
queries (tie-aware recall and cosine-error gate). No dense vocabulary-square
matrix. CUDA OOM retries a smaller tile; it does not mix CPU/GPU graphs.
The optional raw PPMI control uses bounded sparse CPU product tiles,
with an explicit estimated work guard. Wishart k-sweep uses spawn processes
mapping the same verified neighbor arrays read-only. Independent graph-tool
fits run in separate CPU subprocesses, with memory- and CPU-bounded concurrency.
Native graph-tool memory estimates are guards, not guarantees; use
--sbm-workers 1 when the machine has limited RAM. No prefix clipping;
budget exhaustion raises an explicit error and preserves completed stages.
No GPU utilization or speedup claim without actual measurements.

## Run identities and output

A and B remain unchanged. The new C experiment stores source identities
and SHA-256, configuration and numerical environment, actual backend,
per-stage manifests and a final verified COMPLETED marker. On a lost
runtime restore the A projection and complete B from Drive; no raw corpus
or count shards needed. Use AUTO/--resume to resume a matching run; changing
scientific settings or implementation requires a new run ID. Stage C
source files are read-only. Real fit errors/timeouts do not create a completed
scientific result. Per-restart checkpoints make long CPU nSBM fits resumable.

Main private output files:
- population/population.parquet, reliability.parquet, matrix_ids.npy,
  weak_projection_diagnostics.json (weak/excluded row projection, local
  residual, context names, bipartite components and small-block spectrum
  where available). Weak row diagnostics at the primary rank/alpha for each
  beta. The numerical mask does not claim semantic reliability of all other
  vectors. Near-zero rows are retained in A/B and in the full population map.
- geometry/<variant>/indices.npy, distances.npy (local positions in
  matrix_ids.npy), unit.npy, affinity_k*.npz, optional heat_k*.npz;
  graph diagnostics, graph hashes and CPU parity in stage manifests.
- text/forward.npz (induced original weighted forward counts), binary.npz;
  exact unique edge lists for requested SBM fits.
- wishart/<variant>/partitions.npz: direct raw and full labels,
  nested original-member levels and explicit parent maps; each nested
  level stores original type/token mass, native centroid norm and RMS
  spread. Sums/centroids are calculated directly from original unit vectors
  and original membership at each step, not from renormalized child centers.
  Zero centroids stay singleton objects; no imposed root.
- sbm/<graph>/<model>_<seed>/levels.npz, fit.json, worker.log; finite MDL bits,
  directed flag, edge count and CPU metadata. Best by minimum description
  length with deterministic seed tie-break, first-level restart ARI.
  Delta MDL is flat minus nested on that same graph; do not compare raw
  MDL across different graphs. No null p-values at this stage.
- analysis/partitions.parquet, parents.parquet, blocks.parquet,
  lineages.parquet; level summaries, comparisons.json, level_cards.json.
  Level cards include top frequent and centroid-representative words,
  train count context enrichment; cards limited to largest configured
  blocks. Block radii in analysis use the same fixed primary embedding
  for comparison; native radii are preserved in recursive artifacts.
  Independently fitted k values have overlap/split/merge lineages, never
  fictitious parent links. A single size-matched random partition is an
  exploratory baseline, not a confirmatory null. Joint non-noise coverage
  is recorded; semantic enrichment is descriptive, not a test of meaning.
- report.json, experiment.json, manifest.json, COMPLETED; evidence_status
  remains not_tested.

Cross-document stability, fully matched null ensembles, held-out prediction,
and scientific decisions are Stage D/E. The previous historical small
718/7161 cohorts are not silently reconstructed by node count; reproduce
them only with their verified original manifests. Raw-PPMI and alternative
rank/alpha/k/graph configurations remain distinct from true nested levels.

## Testing

CPU numerical/regression tests and a separate real graph-tool CI job
(Ubuntu 24.04 graph-tool 2.59) exercise the actual directed and undirected
worker and the A->B->C fixture. The optional CUDA test runs only on a real
GPU; the notebook is compiled by CI, not a substitute for a clean hardware
run. No real-corpus Stage C hierarchy, execution time, or significance is
claimed by the implementation.
