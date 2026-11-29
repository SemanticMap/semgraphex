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
Independent corpus-only text networks and scientific hierarchy comparison
remain subsequent work. No real 100-document benchmark is claimed.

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
reused; the joint driver itself uses local filesystem outputs. For Colab,
persist the output tree and closed catalogue to Drive, and restore them to
the same absolute paths. This CLI does not yet include automatic Drive sync
during a session. An interrupted or skipped task is not a scientific result.
A new output is required for changed budgets or configuration.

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
rare. A scalable calibrated constrained sampler and additional
position/frequency nulls remain research work, not claimed completed.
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

Scientific boundary: the global graph is a corpus-conditioned projection of
ConceptNet, not an independent text-derived network. A shared fit input is
necessary but insufficient for hierarchy/self-similarity evidence. Cross-
document hierarchy alignment, independent text-only graphs, perturbation
studies and W/S/I modelling remain later stages.
