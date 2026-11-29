# Joint text corpus catalogue (DuckDB)

Base: feature/text-multiscale-research-p1-h1, PR #28.

The catalogue provides one read-only research interface across one or more
**published** text corpus runs. It is not a merger of the raw graph archives.
Original Parquet files remain immutable. A local DuckDB file contains the
document/file registry and compact derived tables; views refer to the original
occurrence and assertion Parquet by absolute path.

## Build in Colab or locally

From the repository on Python 3.12+:

    pip install -e '.[text]'
    python -m semmap_haken.text_corpus_catalog \
      --corpus /content/drive/MyDrive/SemanticMap/colab/text-corpus-semmap-text-hf55-spacy-capped-01 \
      --output /content/semmap-catalogue/corpus.duckdb \
      --scratch /content/semmap-catalogue/spill --threads 4 --memory-limit 4GB

Repeat --corpus for additional disjoint, compatible published roots. Do not
combine old runs of the same documents. Exact duplicate text hashes, different
ConceptNet snapshot hashes, mapping implementation hashes, relation filters,
or incompatible tokenizer configurations are rejected. Storage caps and worker
counts do not affect compatibility. The build never overwrites an existing
catalogue and requires a new output path on rebuild.

The catalogue may be copied to Drive once DuckDB is closed. The source paths
must remain accessible at the same absolute locations; rebuild after relocation
or use only the already materialized compact tables.

## Tables and views

| Name | Scope |
|---|---|
| runs | Run ID (run.json SHA-256), source path, manifest hash, compatibility |
| documents_all | One row per document, run ID, original ID, full/capped/unknown state |
| parquet_files | Manifest-listed Parquet paths, SHA-256, verification status |
| occurrences_all | External view, all original word positions and mappings |
| assertions_all | External view, assertions with document and run provenance |
| document_concepts | Count of each mapped concept in each document |
| document_assertions | Assertion and exact full occurrence pair count in its document |
| document_concept_edges | Typed directed concept edges and pair counts per document |
| document_graph_stats | Archived and reconstructed edge counts per document |
| corpus_concepts | Stable URI-ordered node IDs, document frequency and occurrence count |
| corpus_assertions | One row per unique ConceptNet assertion; document support and pair counts |
| corpus_concept_graph | Typed directed concept graph; distinct assertion count, weight, support, pair counts |
| catalogue_metadata | Schema version and summary |

Use document_key for joins (run hash + document ID hash); occurrence_id alone
is not globally unique. A concept self-assertion may exist when only one
occurrence of that concept is present, in which case it contributes zero
occurrence pairs. document_support counts assertion presence in a document;
occurrence_pair_document_support counts documents with at least one pair.
document_support_fraction divides by ALL catalogue documents, not by eligible
co-occurrence opportunities. Distinguish support, assertion weight and pair
multiplicity instead of treating them as one statistical weight.

## Scientific contract

For each document, each assertion a->b contributes n_d(a)*n_d(b) pairs minus
n_d(a) when a=b. The global count is the sum of those within-document counts.
There are no new links between occurrences in different documents, and
repeated assertions from the same database snapshot do not become independent
assertions. Parallel assertions with distinct IDs and direction are preserved.
Unmapped words stay in occurrences_all; mapped concepts with no edges remain
in corpus_concepts.

The implementation verifies SHA-256 of occurrences.parquet and
assertions.parquet against the published manifests, verifies run identity,
checks input counts and assertion endpoints, and conserves exact integer edge
counts. Archived edge Parquet files are registered but NOT hashed or read;
their stored completeness is not claimed to have been independently audited.
Thus a prefix-capped archive does not bias the reconstructed concept network.
Immutable inputs are a prerequisite; verify/rebuild if source files change.

This is still a corpus-conditioned ConceptNet graph, not an independent
extraction of relations expressed by the texts.

## Query and pass the global graph to nSBM

    import duckdb
    from semmap_haken.text_joint_views import load_corpus_typed_graph
    from semmap_haken.hypothesis.runner import H1Config, run_h1
    from semmap_haken.text_corpus import sha256
    from pathlib import Path

    path = Path("/content/semmap-catalogue/corpus.duckdb")
    with duckdb.connect(str(path), read_only=True) as db:
        print(db.execute("SELECT * FROM catalogue_metadata").fetchall())
        print(db.execute("""
            SELECT source_concept, target_concept, relation_uri,
                   document_support, full_occurrence_edges
            FROM corpus_concept_graph
            ORDER BY document_support DESC
            LIMIT 10
        """).fetchall())

    graph = load_corpus_typed_graph(path, max_vertices=100_000, max_edges=1_000_000)
    # Optional CPU graph-tool pilot. Actual H1 needs matched nulls and restarts.
    run_h1(graph, "/content/research/global-h1",
           config=H1Config(restarts=2, null_replicates=0, workers=2),
           source_contract={"catalogue_sha256": sha256(path),
                            "projection": "unique corpus ConceptNet assertions"})

The loader prechecks vertex/edge counts and refuses oversized inputs, never
silently clipping. It preserves original assertion weights, but the existing
nSBM H1 model ignores continuous edge weights. The shared Wishart/nSBM driver below now uses this same assertion graph.
The independent lexical network and hierarchy comparison are described below.
No real 100-document benchmark is claimed.

## Verify

    python -m pytest -q tests/test_text_joint_catalog.py

The catalogue deliberately reads compact inputs on CPU using DuckDB threads
and local spill. GPU is not used by this SQL stage. No extra DuckDB service,
copy of the text corpus, or mutable distributed database is required.


## Shared Wishart / nSBM pilot (P0.2–P1.2)

After creating the catalogue, run from the checked-out repository:

    python -m semmap_haken.text_joint_experiment \
      --catalogue /content/semmap-catalogue/corpus.duckdb \
      --output /content/semmap-research/joint-pilot-01 \
      --wishart-config configs/wishart_conceptnet_colab.yaml \
      --method both --scope both --max-vertices 100000 --max-edges 1000000 \
      --restarts 2 --nulls 0 --workers 2 --device auto

The default is a diagnostic pilot, NOT a significance experiment. The
graph-tool environment must be available for nSBM. The Wishart-only mode
does not require graph-tool. The joint driver:

- verifies the registered compact sources and opens the catalogue read-only;
  it uses a single verified session and revalidates sources before publication;
- loads the global unique-assertion concept graph and/or each local graph
  (use repeated --document-key to choose documents, or --scope global);
- preserves directions, relation types, loops, and parallel assertions.
  The shared comparison uses unit assertion multiplicities, not continuous
  ConceptNet weights or document-support counts;
- runs H1 using the existing grouped split and model fitter, and Wishart
  independently on the SAME deterministic training split in method=both.
  In method=wishart it uses the full selected graph;
- passes the sparse relation layers directly to the existing Wishart runner;
- records oversize, insufficient-memory, empty and inconclusive results,
  rather than silently taking a prefix of a large graph;
- writes input.json, wishart_input.json, per-method output directories,
  progress.json and report.json. COMPLETED means that the planned tasks were
  processed, NOT that all fits succeeded or that H1 was supported.

Use --resume with exactly the same configuration, catalogue file, document
keys, revision and output directory. Existing per-method checkpoints are
reused. The optional --drive-run-dir publishes crash-consistent verified
snapshots, described below. An interrupted or skipped task is not a scientific
result. A new output is required for changed budgets or configuration
(including the new v2 joint-experiment contract).

For full H1 validation, register restart count, null count, alpha and stability
criteria before fitting. The default stability gate requires >=3 restarts and
mean finest informative-level ARI >=0.5 (override with --min-restart-ari
only before the run). This is a configurable screening criterion, not a
universally established scientific threshold.

Observation support is derived from word positions and mapping eligibility
for occurrence graphs, or concept co-presence across documents for the
global graph. Negative candidates are restricted to that exposure, without
using held-out relation labels to select the risk set. Existing independent
degree-preserving and flat-model null generators are conditioned by bounded
rejection sampling. When an admissible null cannot be obtained within
--support-null-attempts (default 8), significance for that ensemble is
not reported and the result is inconclusive. This is intentionally
conservative: on a large graph or narrow window, acceptance may be extremely
rare. A scalable calibrated constrained sampler remains research work. The separate
lexical position-shuffle refits below preserve frequencies within documents.
The nSBM model still ignores continuous weights.

Use the current open_verified_catalogue() API for verified research queries.
Plain DuckDB read-only inspection of a copied materialized catalogue is useful
for diagnostics, but does not check the external source paths. Rebuild the
catalogue if sources were moved or changed.

The older text-corpus export command now reconstructs from verified compact
sources rather than scanning archived (possibly capped) edge files. Its
max_expanded_edges guard (default 10 million) refuses overly expensive full
occurrence expansions, including proximity-weighted concept exports; use the
compact unique-assertion joint catalogue path for large concept graphs.

Scientific boundary: the ConceptNet graph remains corpus-conditioned, not
independent linguistic evidence. The lexical graph below provides a distinct
edge-generation mechanism. Agreement across these two graph constructions
is a descriptive result, not a proof of semantic equivalence.


## P1.3 — independent lexical networks

The new loader text_independent_graph.load_independent_text_graph reads the
verified occurrences, including words with no ConceptNet mapping. Its
lexical identity is NFC lowercase lemma, falling back to the original surface
form. Edges connect a lexical type to a subsequent type within a window of
w word tokens, in the SAME document, across storage chunks. No ConceptNet
assertion or mapped/unmapped filter determines an edge. A pair of different
occurrences of the same word may produce a self-loop at the lexical-type
level. Distinct ordered lexical pairs are the binary observed edges;
the complete number of occurrences of each pair is kept separately in
TypedGraph.weight (not used by the current H1 or standard Wishart fit).
All tokens, including stop words, are retained.

The DuckDB join aggregates offsets 1 through w; it does not expand all
repeated-word pairs. Pair conservation is checked against the exact
within-document window count. Oversized candidate-pair, vertex or edge
budgets cause a documented skip, never a prefix truncation. For each
requested window, --text-shuffle-seed builds additional deterministic
position-permuted graphs with the same per-document token frequencies.
The shuffle is reproducible with the recorded DuckDB version and seed.
The lexical identity and position control are not semantic disambiguation.
The existing tokenizer/lemmatizer is reused; no new parsing model is needed.
Syntactic dependency graphs are not implemented in this slice.

Options:
- --network conceptnet (default), text, or both
- --text-window 5 --text-window 20 (repeated, units: word tokens)
- --text-shuffle-seed 42 (additional control, may repeat)
- --max-candidate-pairs 50000000 (upper bound per graph)
- --sql-threads 4 --sql-memory-limit 2GB (connection-local DuckDB settings;
  local OS temporary directory for spill; memory limit is not a hard
  bound on all process allocations)

For disjoint-cohort analysis, select the training documents with repeated
--global-document-key and the local test documents with repeated
--document-key and --scope both. The global graph is built ONLY from the
selected training cohort. If --global-document-key is omitted, the global
graph includes all documents in the catalogue. Select disjoint groups
before fitting; shared lexical vertices are compared afterward. This is
a transfer-of-hierarchy experiment, not yet held-out-document link prediction.
The joint report records both cohort identities and shared-document counts.
ConceptNet relations, lexical pair frequencies and corpus support remain
separate. Co-presence masks for lexical types do not use held-out edges;
null proposals must also respect simple directed pair presence. Bounded
rejection may exhaust its budget; the corresponding H1 result is inconclusive.

## P1.4 — verified automatic Drive synchronization

Use a dedicated Drive run directory and a separate local output. In Colab,
mount Drive first. For example (diagnostic pilot):

    python -m semmap_haken.text_joint_experiment \
      --catalogue /content/semmap-catalogue/corpus.duckdb \
      --output /content/semmap-research/joint-multiscale-01 \
      --drive-run-dir /content/drive/MyDrive/SemanticMap/colab/research/joint-multiscale-01 \
      --wishart-config configs/wishart_conceptnet_colab.yaml \
      --method both --scope global --network both \
      --text-window 5 --text-window 20 --text-shuffle-seed 42 \
      --sample-p 0.5 --sample-seed 42 \
      --restarts 2 --nulls 0 --selfsim-nulls 0 \
      --workers 2 --sql-threads 4 --sql-memory-limit 2GB --device auto

The initial catalogue must already exist locally (see the build command).
The driver copies the closed catalogue to the dedicated Drive directory.
Original source Parquet paths in the catalogue must remain accessible at the
same absolute paths. A single trusted writer may use a run directory;
Wishart checkpoint payloads include pickle and must not be loaded from
untrusted sources.

Drive contains catalogue.duckdb, a content-addressed blobs directory, and
LATEST.json, the authoritative snapshot manifest. Unchanged payloads are
reused. A new manifest is committed last, after all referenced files have
been checked. A failed publication cannot invalidate the previous committed
snapshot. Restore verifies each referenced blob and stages a complete local
tree before making it available. No raw edge archives are copied.

Publication boundaries: experiment contract, prepared graph, H1 split,
completed real fit group, each completed null fit group, Wishart level
checkpoints, completed tasks and final report. If a session is lost in the
middle of a group, work since the last durable snapshot may be repeated.
This is not per-iteration/interrupt-anywhere persistence.

To resume, rerun the same command with --resume, the same revision and
parameters, and the same paths. If local output/catalogue disappeared,
the driver restores them from Drive. An existing complete local run can
be republished. Never remove a lock while a writer is active. A stale
WRITER.lock (Drive) or .joint.lock sibling (local) left by an interrupted
process requires manual removal after confirming the old writer is gone.
Blob storage is append-only in this implementation; there is no automatic
garbage collection. Monitor available Drive space, especially with many null
fits and levels. LATEST.json is the authoritative progress/checkpoint
record; restore the run to inspect its ordinary report files.

## P2 — compare independently refit hierarchies

The driver fits Wishart and nSBM independently on exactly the same
deterministic training split when method=both. It reads Wishart's original
vertex memberships and the minimum-MDL nSBM restart's verified partition.
Identity/root/duplicate partitions are excluded from informative-level
comparisons. It verifies nesting and full original-vertex coverage.

For each eligible task:
- hierarchy_comparison.json: ARI, VI (nats), normalized VI, coverage of the
  shared original vertices, all informative level pairs, and scale matches
  chosen by closest log block count, not the maximum ARI.
- self_similarity.json: sparse quotient motif distributions and adjacent
  JS divergence, sampled finite typed count kernels (JS and log-intensity
  RMSE), and linear symmetric diffusion slow-subspace overlap and spectral
  error. Diagnostics use the fitting graph, not held-out edges. The motif
  profile is directed but not relation-typed; the kernel channel is typed.
  It is an empirical all-pair intensity diagnostic, not yet a fitted
  observation-adjusted degree-corrected W. Dynamics use the existing
  symmetric linear Haken proxy, not a directed transfer operator or
  nonlinear slaving result.
- With --selfsim-nulls 19 (or a pre-registered larger count), compare the
  descriptive measures to a conditional permutation of vertex memberships
  within degree bins, preserving all block sizes and nesting. Report
  empirical p-values only with all requested valid controls and Holm
  correction within the measured method/task family. This is not a
  re-fitted graph-null significance test, and is not a corpus-wide
  multiplicity correction.

The root comparison.json compares the same method across global/local
graphs, independently re-fitted windows, position-shuffle controls and
p-samples. --sample-p 0.5 --sample-seed 42 (both repeatable) applies standard
induced p-sampling then removes isolates and repeats the fit; it does NOT
merely restrict an already fitted partition. Current implementation first
loads a bounded full source graph; p-sampling cannot bypass that initial
budget. For cross-network comparisons, use only exact one-to-one lexical
matches after fitting, not presumed word-sense identity. The report
distinguishes overlapping and disjoint document sets.

--min-shared 10 is the minimum shared vertex count for alignment;
--diagnostics-max-vertices 20000 and --diagnostics-max-edges 200000 bound
the per-graph diagnostics. --compare-all-documents enables additional
local/local pairs. --max-comparisons 1000 bounds aggregate cross-task
comparisons; exceeding it gives a recorded skipped_budget, not a silently
selected subset. Insufficient levels or overlap are inconclusive. The task
report is a commit marker; completed tasks are reused on RESUME.

Output includes lexical_graph (compact IDs and arrays with occurrence
weights), input.json (source contract), self_similarity.json,
hierarchy_comparison.json when both methods produced hierarchies, and the
root progress.json/report.json/comparison.json.

P2 scope: this slice enables comparison and controlled scale diagnostics.
Do not infer a graphon/graphex limit from agreement, or infer fractality
from two levels. Independent directed dynamics/Markov Stability,
frequency/semantic embedding validations, compression against the implicit
text baseline, exposure-calibrated degree-aware W fitting and joint W/S/I
estimation remain separate research steps in the broader roadmap.
A complete large-corpus Colab benchmark is still required.

Regression tests:

    python -m pytest -q tests/test_text_joint_catalog.py tests/test_text_hierarchy_compare.py

These exercise actual DuckDB and Wishart on synthetic texts, including
disjoint document cohorts, restored runs and the common H1 training
split. H1 orchestration tests use a deterministic test fitter; validate
actual graph-tool and GPU use in the target environment before a scientific
run.
