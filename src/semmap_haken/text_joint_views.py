"""Joint DuckDB research views, with no cross-document occurrence expansion."""
from __future__ import annotations

from .text_corpus import _literal


def _source_view(db, name, filename, columns):
    paths = [r[0] for r in db.execute(
        "SELECT path FROM parquet_files WHERE file_name=? "
        "AND verified_research_source ORDER BY path", [filename]).fetchall()]
    if not paths:
        raise ValueError(f"No verified {filename} sources")
    path_list = ",".join(_literal(p) for p in paths)
    db.execute(f"""
        CREATE VIEW {name} AS
        SELECT d.document_key, d.run_id, d.doc_id, {columns}
        FROM read_parquet([{path_list}], filename=true) p
        JOIN parquet_files f ON p.filename=f.path
        JOIN documents_all d ON f.document_key=d.document_key
    """)


def _require_zero(db, query, message):
    if db.execute(query).fetchone()[0]:
        raise ValueError(message)


def build_joint_views(db):
    """Build only compact derived relations; raw inputs remain Parquet views.

    All counts are exact integer arithmetic (HUGEINT for products/sums).
    A ConceptNet assertion repeated in documents is deduplicated globally,
    but each document's support and within-document pair counts are retained.
    """
    _source_view(db, "occurrences_all", "occurrences.parquet", """
        p.doc_id AS source_doc_id, p.occurrence_id, p.surface, p.lemma,
        p.char_start, p.char_end, p.concept_uri, p.mapping_status
    """)
    _source_view(db, "assertions_all", "assertions.parquet", """
        p.assertion_id, p.source_concept, p.target_concept,
        p.relation_uri, p.conceptnet_weight
    """)

    _require_zero(db, """
        SELECT count(*) FROM (
            SELECT d.document_key
            FROM documents_all d LEFT JOIN occurrences_all o USING(document_key)
            GROUP BY d.document_key, d.doc_id, d.word_count, d.mapped_words
            HAVING count(o.occurrence_id) <> d.word_count
                OR count(DISTINCT o.occurrence_id) <> d.word_count
                OR count(o.concept_uri) <> d.mapped_words
                OR count(*) FILTER (WHERE o.source_doc_id IS DISTINCT FROM d.doc_id
                                    AND o.occurrence_id IS NOT NULL) > 0
        ) x
    """, "Occurrence counts, IDs or document provenance disagree with manifest")

    _require_zero(db, """
        SELECT count(*) FROM (
            SELECT d.document_key
            FROM documents_all d LEFT JOIN assertions_all a USING(document_key)
            GROUP BY d.document_key, d.assertion_count
            HAVING count(a.assertion_id) <> d.assertion_count
                OR count(DISTINCT a.assertion_id) <> d.assertion_count
        ) x
    """, "Assertion counts or IDs disagree with manifest")
    _require_zero(db, """
        SELECT count(*) FROM assertions_all
        WHERE assertion_id IS NULL OR source_concept IS NULL OR target_concept IS NULL
           OR relation_uri IS NULL OR conceptnet_weight IS NULL
           OR NOT isfinite(conceptnet_weight)
    """, "Invalid assertion fields")

    db.execute("""
        CREATE TABLE document_concepts AS
        SELECT document_key, run_id, doc_id, concept_uri, count(*)::BIGINT AS n
        FROM occurrences_all WHERE concept_uri IS NOT NULL
        GROUP BY document_key, run_id, doc_id, concept_uri
    """)
    _require_zero(db, """
        SELECT count(*) FROM assertions_all a
        LEFT JOIN document_concepts s ON
            a.document_key=s.document_key AND a.source_concept=s.concept_uri
        LEFT JOIN document_concepts t ON
            a.document_key=t.document_key AND a.target_concept=t.concept_uri
        WHERE s.n IS NULL OR t.n IS NULL
    """, "Assertion endpoint missing in its original document")

    db.execute("""
        CREATE TABLE document_assertions AS
        SELECT a.document_key, a.run_id, a.doc_id, a.assertion_id,
               a.source_concept, a.target_concept, a.relation_uri,
               a.conceptnet_weight,
               s.n::HUGEINT*t.n::HUGEINT -
                   CASE WHEN a.source_concept=a.target_concept THEN s.n ELSE 0 END
                   AS full_occurrence_pairs
        FROM assertions_all a
        JOIN document_concepts s ON
            a.document_key=s.document_key AND a.source_concept=s.concept_uri
        JOIN document_concepts t ON
            a.document_key=t.document_key AND a.target_concept=t.concept_uri
    """)
    db.execute("""
        CREATE TABLE document_graph_stats AS
        SELECT d.*, coalesce(a.full_occurrence_edges, 0)::HUGEINT AS full_occurrence_edges
        FROM documents_all d
        LEFT JOIN (
            SELECT document_key, sum(full_occurrence_pairs) AS full_occurrence_edges
            FROM document_assertions GROUP BY document_key
        ) a USING(document_key)
    """)
    _require_zero(db, """
        SELECT count(*) FROM document_graph_stats
        WHERE full_occurrence_edges < stored_edges
           OR (expected_edges IS NOT NULL AND full_occurrence_edges <> expected_edges)
    """, "Implicit full edge counts disagree with published manifest")

    # IDs are scoped to one pinned SQLite snapshot; incompatible snapshots
    # were rejected before opening this connection.
    _require_zero(db, """
        SELECT count(*) FROM (
            SELECT assertion_id FROM document_assertions GROUP BY assertion_id
            HAVING count(DISTINCT struct_pack(s := source_concept, t := target_concept,
                       r := relation_uri, w := conceptnet_weight)) <> 1
        ) x
    """, "Conflicting assertion ID across documents")

    db.execute("""
        CREATE TABLE document_concept_edges AS
        SELECT document_key, run_id, doc_id, source_concept, target_concept, relation_uri,
               count(*)::BIGINT AS assertion_count,
               sum(conceptnet_weight) AS assertion_weight_sum,
               sum(full_occurrence_pairs)::HUGEINT AS full_occurrence_edges
        FROM document_assertions
        GROUP BY document_key, run_id, doc_id, source_concept, target_concept, relation_uri
    """)

    db.execute("""
        CREATE TABLE corpus_concepts AS
        SELECT (row_number() OVER (ORDER BY concept_uri)-1)::BIGINT AS node_id, *
        FROM (
            SELECT concept_uri, count(*)::BIGINT AS document_frequency,
                   sum(n)::HUGEINT AS occurrence_count
            FROM document_concepts GROUP BY concept_uri
        ) x
    """)
    db.execute("""
        CREATE TABLE corpus_assertions AS
        SELECT assertion_id, source_concept, target_concept, relation_uri,
               conceptnet_weight, count(*)::BIGINT AS document_support,
               count(*) FILTER (WHERE full_occurrence_pairs>0)::BIGINT
                   AS occurrence_pair_document_support,
               sum(full_occurrence_pairs)::HUGEINT AS full_occurrence_edges
        FROM document_assertions
        GROUP BY assertion_id, source_concept, target_concept, relation_uri, conceptnet_weight
    """)
    db.execute("""
        CREATE TABLE corpus_concept_graph AS
        WITH unique_edges AS (
            SELECT source_concept, target_concept, relation_uri,
                   count(*)::BIGINT AS unique_assertion_count,
                   sum(conceptnet_weight) AS unique_assertion_weight_sum,
                   sum(full_occurrence_edges)::HUGEINT AS full_occurrence_edges
            FROM corpus_assertions
            GROUP BY source_concept, target_concept, relation_uri
        ), support AS (
            SELECT source_concept, target_concept, relation_uri,
                   count(*)::BIGINT AS document_support,
                   count(*) FILTER (WHERE full_occurrence_edges>0)::BIGINT
                       AS occurrence_pair_document_support
            FROM document_concept_edges
            GROUP BY source_concept, target_concept, relation_uri
        )
        SELECT s.node_id AS source_id, t.node_id AS target_id,
               e.*, d.document_support, d.occurrence_pair_document_support,
               d.document_support::DOUBLE /
                   (SELECT count(*) FROM documents_all) AS document_support_fraction
        FROM unique_edges e
        JOIN support d USING(source_concept, target_concept, relation_uri)
        JOIN corpus_concepts s ON s.concept_uri=e.source_concept
        JOIN corpus_concepts t ON t.concept_uri=e.target_concept
    """)
    # Keep a lightweight, explicitly typed graph interface for consumers.
    # No extra edges between concepts that never co-occurred in one document.
    _require_zero(db, """
        SELECT CASE WHEN
            (SELECT coalesce(sum(full_occurrence_edges),0) FROM corpus_concept_graph)
            <> (SELECT coalesce(sum(full_occurrence_edges),0) FROM document_graph_stats)
            THEN 1 ELSE 0 END
    """, "Corpus/document edge conservation failed")


def catalogue_summary(db):
    queries = {
        "runs": "SELECT count(*) FROM runs",
        "documents": "SELECT count(*) FROM documents_all",
        "capped_documents": "SELECT count(*) FROM documents_all WHERE archived_graph_state='capped'",
        "concepts": "SELECT count(*) FROM corpus_concepts",
        "unique_assertions": "SELECT count(*) FROM corpus_assertions",
        "typed_concept_edges": "SELECT count(*) FROM corpus_concept_graph",
        "full_occurrence_edges": "SELECT coalesce(sum(full_occurrence_edges),0) FROM document_graph_stats",
        "archived_occurrence_edges": "SELECT coalesce(sum(stored_edges),0) FROM documents_all",
        "occurrences": "SELECT coalesce(sum(word_count),0) FROM documents_all",
    }
    out = {k: int(db.execute(q).fetchone()[0]) for k, q in queries.items()}
    out["edge_scope"] = "within-document pairs only; unique ConceptNet assertions"
    out["source_verification"] = "SHA256 of occurrences and assertions; edge archives not scanned"
    out["interpretation"] = "Corpus-conditioned ConceptNet projection, not independent text-extracted semantics"
    return out


from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusGraphInput:
    graph: object
    support: object
    source_contract: dict


def load_corpus_research_input(catalogue, *, document_key=None, corpus_document_keys=(),
                               max_vertices=100_000, max_edges=1_000_000):
    """Public research loader; verifies external sources before reading."""
    from .text_corpus_catalog import open_verified_catalogue
    from .text_corpus import sha256
    with open_verified_catalogue(catalogue) as db:
        return _load_verified_graph(db, sha256(Path(catalogue)),
                                    document_key=document_key,
                                    corpus_document_keys=corpus_document_keys,
                                    max_vertices=max_vertices, max_edges=max_edges)


def _load_verified_graph(db, catalogue_sha256, *, document_key=None, corpus_document_keys=(),
                         max_vertices=100_000, max_edges=1_000_000):
    """Read from an already verified, read-only catalogue session."""
    import numpy as np
    from .hypothesis.graph import TypedGraph
    from .hypothesis.observation import ObservationSupport
    if any(type(x) is not int or x < 1 for x in (max_vertices, max_edges)):
        raise ValueError("Positive integer vertex/edge budgets required")
    if document_key is not None and corpus_document_keys:
        raise ValueError("Specify one document or a corpus cohort")
    if document_key is None and corpus_document_keys:
        docs = sorted(set(corpus_document_keys))
        all_docs = {x[0] for x in db.execute("SELECT document_key FROM documents_all").fetchall()}
        if not set(docs) <= all_docs:
            raise ValueError("Unknown selected corpus document_key")
        where = " WHERE document_key IN (" + ",".join(_literal(d) for d in docs) + ")"
        nodes_sql = "SELECT DISTINCT concept_uri FROM document_concepts" + where
        edges_sql = ("SELECT DISTINCT assertion_id, source_concept, target_concept, relation_uri, "
                     "conceptnet_weight FROM document_assertions" + where)
        presence_sql = "SELECT document_key, concept_uri FROM document_concepts" + where
    elif document_key is None:
        nodes_sql = "SELECT concept_uri FROM corpus_concepts"
        edges_sql = "SELECT assertion_id, source_concept, target_concept, relation_uri, conceptnet_weight FROM corpus_assertions"
        presence_sql = "SELECT document_key, concept_uri FROM document_concepts"
        docs = [x[0] for x in db.execute(
            "SELECT document_key FROM documents_all ORDER BY document_key"
        ).fetchall()]
    else:
        if db.execute("SELECT count(*) FROM documents_all WHERE document_key=?",
                      [document_key]).fetchone()[0] != 1:
            raise ValueError("Unknown catalogue document_key")
        where = " WHERE document_key=" + _literal(document_key)
        nodes_sql = "SELECT concept_uri FROM document_concepts" + where
        edges_sql = ("SELECT assertion_id, source_concept, target_concept, relation_uri, "
                     "conceptnet_weight FROM document_assertions" + where)
        presence_sql = "SELECT document_key, concept_uri FROM document_concepts" + where
        docs = [document_key]
    n = db.execute(f"SELECT count(*) FROM ({nodes_sql})").fetchone()[0]
    m = db.execute(f"SELECT count(*) FROM ({edges_sql})").fetchone()[0]
    if n > max_vertices or m > max_edges:
        raise ValueError(f"Graph exceeds budget: vertices={n}, edges={m}; no silent clipping")
    nodes = tuple(x[0] for x in db.execute(nodes_sql + " ORDER BY concept_uri").fetchall())
    index = {uri: i for i, uri in enumerate(nodes)}
    relations = tuple(x[0] for x in db.execute(
        f"SELECT DISTINCT relation_uri FROM ({edges_sql}) ORDER BY relation_uri"
    ).fetchall())
    relation_id = {r: i for i, r in enumerate(relations)}
    source = np.empty(m, dtype=np.int64)
    target = np.empty(m, dtype=np.int64)
    relation = np.empty(m, dtype=np.int32)
    weight = np.empty(m, dtype=np.float64)
    assertion_ids = []
    cursor = db.execute(edges_sql + " ORDER BY assertion_id")
    offset = 0
    while batch := cursor.fetchmany(8192):
        for aid, src, dst, rel, w in batch:
            source[offset], target[offset] = index[src], index[dst]
            relation[offset], weight[offset] = relation_id[rel], w
            assertion_ids.append(aid)
            offset += 1
    if offset != m:
        raise ValueError("Graph count changed")
    graph = TypedGraph(nodes, relations, source, target, relation, weight,
                       tuple(assertion_ids))
    # A pair of corpus concepts is an observation opportunity only if
    # they were both present in at least one source document. These masks
    # use word presence, never the truth of a held-out relation.
    doc_index = {key: i for i, key in enumerate(docs)}
    masks = [0] * n
    cursor = db.execute(presence_sql)
    while batch := cursor.fetchmany(8192):
        for key, uri in batch:
            masks[index[uri]] |= 1 << doc_index[key]
    support = ObservationSupport(tuple(True for _ in nodes),
                                 document_masks=tuple(masks))
    if not support.accepts(graph):
        raise ValueError("Assertion lacks a co-presence observation opportunity")
    contract = {
        "catalogue_sha256": catalogue_sha256,
        "document_key": document_key,
        "document_keys": docs,
        "projection": "unique ConceptNet assertions",
        "observation_support_sha256": support.fingerprint(),
        "weights_modelled_by_h1": False,
    }
    return CorpusGraphInput(graph, support, contract)


def load_corpus_typed_graph(catalogue, *, max_vertices=100_000, max_edges=1_000_000):
    """Backward-compatible bounded global graph; new callers use research input."""
    return load_corpus_research_input(catalogue, max_vertices=max_vertices,
                                      max_edges=max_edges).graph
