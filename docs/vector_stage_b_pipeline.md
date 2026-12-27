# Stage B: resident CUDA residual audit and CPU/GPU pipeline

Implements the two prioritized changes in [the review](vector_stage_b_review.md).
Scientific inputs and Stage A artifacts are unchanged. Stage B uses a new run
identity after the implementation change. No full-corpus timing or CUDA speedup
has been measured by this commit.

## Run

Open notebooks/25_vector_ppmi_svd_colab.ipynb. Code is pinned to 3965b56811797ad43d625cd08c0d122e935c9b17.
The notebook points to the existing vector-stage-a-01 local/Drive input and
restores only the verified Stage A projection if local files have disappeared.
The default new Stage B run ID is vector-stage-b-01; change it if that ID already
belongs to an older numerical/code contract. Stage A must not be rerun.

```bash
python -m semmap_haken.vector_research.svd_cli \
  --stage-a "$STAGE_A" --stage-a-drive "$STAGE_A_DRIVE" \
  --output "$OUTPUT" --drive-run-dir "$DRIVE_B" \
  --device auto --audit-device auto --pipeline auto --threads auto --resume
```

- --audit-device auto: on CUDA compare FP64 residual wall times on at most
  16 evenly spaced actual retained modes; timing includes FP64 preparation
  and selected-factor transfer. CUDA is selected only if the GPU sample is
  faster and memory preflight permits it. This conservative calibration is
  not a prediction of the full audit speedup.
- --audit-device cuda: require resident FP64 audit with CUDA factorization;
  do not silently fall back. --audit-device cpu: retain CPU FP64 full audit.
  AUTO may use CPU when the solver is CPU, GPU FP64 memory is insufficient,
  a known unsupported/OOM audit failure occurs, or calibration favors CPU.
  Unknown CUDA failures and numerical mismatches fail closed.
- --pipeline auto: enable on CUDA, with >=3 available CPU slots, >=2 betas
  and sufficient RAM. --pipeline on: require these conditions; off: serial.
  Pipeline settings may change on resume; requested audit policy is frozen
  with the numerical contract. Use a distinct RUN_ID for other audit policies.

## Resident audit

The thin QR/SVD intermediate buffers are released before the audit. Retained
device CSR M/M^T and U/s/Vt are still live. The resident audit converts the
matrices and factors to FP64 on device and evaluates M V and M^T U in bounded
64-mode blocks, with FP64 Gram matrices (rank x rank), squared sparse norm,
cross term and residual reductions. It transfers compact audit statistics
and the exported thin factors; never constructs a vocabulary-square dense
matrix. Existing relative residual, per-mode residual, orthogonality and
reconstruction gates are unchanged. On the CPU finishing stage, independently
recompute the full sparse products for up to eight sampled actual exported
modes; compare FP64 normalized residuals to the device results using
rtol=2e-6, atol=1e-8. Also preserve exact independent CPU SVD on a small training
submatrix and the corresponding CUDA reference spectrum, computed on the GPU
owner. This is not a full CPU/GPU factorization parity claim.

## Pipeline

Three stages: prepare next PPMI on CPU -> compute SVD + selected resident
audit on one caller/CUDA owner -> finish prior CPU residual/sample audit,
independent reference, factor serialization, geometry diagnostics and
checkpoint. Only one preparation future and one finishing future; backpressure
prevents an unbounded queue of matrices. There may be three in-flight variants
(previous, current, next). Explicit resource estimates include this extra RAM;
CPU thread slots are split between preparation, finishing and owner. No fork
after CUDA initialization, no duplicate GPU contexts, and no new process per
beta. CPU-only runs remain sequential. Workers only publish complete verified
stage directories; publication and Drive snapshots share a lock. All workers
join before failure reporting. A prior verified stage can be reused after
interruption; Stage A stays immutable.

Report fields: pipeline.trace and compute_cpu_overlap_seconds (wall overlap of
CPU work with compute, not actual GPU utilization); audit_selection;
resident_audit_wall_seconds; cpu_audit_seconds; independent_cpu_sample;
gpu_stream_phase_seconds and peak VRAM. PPMI, fit, audit, and pipeline times are
separate. Compare identical settings with distinct runs and same device;
record full elapsed time, sample choice, residuals, numerical gates, RSS and
VRAM. Compare pipeline=off/on with audit-device fixed, then compare audit-device
cpu/cuda/auto. Auto decisions are measured on the actual run; a large VRAM alone
does not determine FP64 throughput. CPU CI tests validate scheduling, guards,
failure/restore and numerical parity of deferred/serial work; actual CUDA tests
skip without a device and must run on T4/L4 or the intended workstation.

## Outputs

report.json, manifest.json, COMPLETED; input/vocabulary.parquet and split
lineage; ppmi/beta_*/ppmi.npz and masks; factors/beta_*/svd_factors.npz;
embeddings/beta_*/word_raw.npy, word_unit.npy, context arrays and masks.
Other rank/alpha variants are reproducible slices of saved factors through
load_variant; they do not require new SVD. No scientific hierarchy or
self-similarity verdict is produced by Stage B.
