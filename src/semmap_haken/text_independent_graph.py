"""Independent text-only lexical networks from the verified corpus catalogue.

Edges are ordered token-window co-occurrences, not ConceptNet assertions.
Unmapped words and stop words are retained. The projection is a directed
binary graph of observed lexical pairs, with occurrence counts as separate
edge weights (the current H1 model ignores these weights). All pairs are
formed WITHIN the original document, including across its storage chunks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .hypothesis.graph import TypedGraph
from .hypothesis.observation import ObservationSupport
from .text_joint_views import CorpusGraphInput
from .text_corpus import sha256

RELATION = "/r/TextCooccursBefore"


def lexeme_uri(word: str) -> str:
    """An independent lexical identity, not a ConceptNet concept URI."""
    return "urn:semmap:lexeme:" + quote(word, safe="")


def load_independent_text_graph(catalogue, *, document_key=None,
                                corpus_document_keys=(), window=5,
                                shuffle_seed=None, max_vertices=100_000,
                                max_edges=1_000_000, max_candidate_pairs=50_000_000):
    from .text_corpus_catalog import open_verified_catalogue
    with open_verified_catalogue(catalogue) as db:
        return _load_verified_text_graph(
            db, sha256(Path(catalogue)), document_key=document_key,
            corpus_document_keys=corpus_document_keys, window=window,
            shuffle_seed=shuffle_seed, max_vertices=max_vertices,
            max_edges=max_edges, max_candidate_pairs=max_candidate_pairs)


def _selected_documents(db, document_key, corpus_document_keys):
    docs = [x[0] for x in db.execute(
        "SELECT document_key FROM documents_all ORDER BY document_key"
    ).fetchall()]
    selected = ([document_key] if document_key is not None
                else sorted(set(corpus_document_keys)) if corpus_document_keys else docs)
    if not selected or not set(selected) <= set(docs):
        raise ValueError("Unknown or empty selected document cohort")
    if document_key is not None and corpus_document_keys:
        raise ValueError("Specify a single document or a corpus cohort, not both")
    return selected


def _load_verified_text_graph(db, catalogue_sha256, *, document_key=None,
                              corpus_document_keys=(), window=5, shuffle_seed=None,
                              max_vertices=100_000, max_edges=1_000_000,
                              max_candidate_pairs=50_000_000):
    """Bounded temporary SQL aggregation, O(number of tokens * window).

    Equal-length text controls permute the token labels within each document.
    The hash ordering is deterministic for the pinned DuckDB version and seed.
    The observation support for lexical types is co-presence in documents,
    NOT the observed window edges themselves: the latter would leak positives.
    """
    import duckdb
    for name, value in (("window", window), ("max_vertices", max_vertices),
                        ("max_edges", max_edges), ("max_candidate_pairs", max_candidate_pairs)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if window > 4096:
        raise ValueError("window must not exceed 4096 tokens")
    if shuffle_seed is not None and (
        type(shuffle_seed) is not int or not 0 <= shuffle_seed < 2**63
    ):
        raise ValueError("shuffle_seed must be a nonnegative 63-bit integer")
    docs = _selected_documents(db, document_key, corpus_document_keys)
    # This is a conservative upper bound for offset-join work. It also
    # prevents a giant temporary join even when the final graph is small.
    lengths = dict(db.execute("SELECT document_key, word_count FROM documents_all").fetchall())
    expected = sum(min(window, max(0, int(lengths[d])-1)) * int(lengths[d])
                   for d in docs)
    if expected > max_candidate_pairs:
        raise ValueError(f"Graph exceeds budget: candidate pairs upper bound={expected}; "
                         f"max_candidate_pairs={max_candidate_pairs}; no silent clipping")
    # Filter by exact registered file paths BEFORE scanning Parquet. This
    # avoids scanning the whole corpus again for every local experiment.
    paths = db.execute("""
        SELECT document_key, path FROM parquet_files
        WHERE file_name='occurrences.parquet' AND verified_research_source
        ORDER BY document_key
    """).fetchall()
    # Check the registry is one-to-one; never silently accept duplicates.
    wanted = set(docs)
    selected_paths = [(d, path) for d, path in paths if d in wanted]
    if len(selected_paths) != len(docs) or len({d for d, _ in selected_paths}) != len(docs):
        raise ValueError("Invalid occurrences file registry")
    names = ("_independent_tokens", "_independent_doc_pairs", "_independent_edges")
    for name in names:
        db.execute(f"DROP TABLE IF EXISTS {name}")
    try:
        # Parameterize all source paths and identities. Neither ConceptNet
        # mapping status nor concept_uri participates in the lexical graph.
        # Rank positions densely so that the window is defined in word tokens
        # (not punctuation, bytes, or Parquet row-group boundaries).
        position_order = ("occurrence_id" if shuffle_seed is None else
                          f"hash(occurrence_id, {shuffle_seed}), occurrence_id")
        db.execute(f"""
            CREATE TEMP TABLE {names[0]} AS
            SELECT f.document_key,
                   row_number() OVER (PARTITION BY f.document_key
                                      ORDER BY {position_order})-1 AS pos,
                   lower(nfc_normalize(coalesce(nullif(trim(o.lemma), ''),
                                                trim(o.surface)))) AS word
            FROM read_parquet(?, filename=true) o
            JOIN parquet_files f ON o.filename=f.path
            WHERE f.file_name='occurrences.parquet'
        """, [[path for _,path in selected_paths]])
        bad = db.execute(f"SELECT count(*) FROM {names[0]} WHERE word IS NULL OR word=''").fetchone()[0]
        if bad:
            raise ValueError("Empty lexical identity in verified word table")
        actual = dict(db.execute(f"SELECT document_key, count(*) FROM {names[0]} GROUP BY 1").fetchall())
        if any(int(actual.get(d,0)) != int(lengths[d]) for d in docs) or set(actual)-set(docs):
            raise ValueError("Token count differs from published document")
        n = db.execute(f"SELECT count(DISTINCT word) FROM {names[0]}").fetchone()[0]
        if n > max_vertices:
            raise ValueError(f"Graph exceeds budget: vertices={n}; no silent clipping")
        words = tuple(row[0] for row in db.execute(
            f"SELECT DISTINCT word FROM {names[0]} ORDER BY word").fetchall())
        # Exact positional equijoin, NOT a Cartesian join of repeated words.
        db.execute(f"""
            CREATE TEMP TABLE {names[1]} AS
            SELECT a.document_key, a.word AS source_word, b.word AS target_word,
                   count(*)::BIGINT AS pair_count
            FROM {names[0]} a
            CROSS JOIN range(1, ?) AS delta(k)
            JOIN {names[0]} b
              ON a.document_key=b.document_key AND b.pos=a.pos+delta.k
            GROUP BY 1,2,3
        """, [window+1])
        db.execute(f"""
            CREATE TEMP TABLE {names[2]} AS
            SELECT source_word, target_word, sum(pair_count)::HUGEINT AS pair_count,
                   count(*)::BIGINT AS document_support
            FROM {names[1]} GROUP BY 1,2
        """)
        m,total_pairs = db.execute(
            f"SELECT count(*), coalesce(sum(pair_count),0) FROM {names[2]}"
        ).fetchone()
        exact_pairs = sum(sum(max(0, int(lengths[d])-k)
                              for k in range(1,min(window,max(0,int(lengths[d])-1))+1))
                          for d in docs)
        if int(total_pairs) != exact_pairs:
            raise ValueError("Window pair conservation failed")
        if m > max_edges:
            raise ValueError(f"Graph exceeds budget: edges={m}; no silent clipping")
        index = {word: i for i, word in enumerate(words)}
        source = np.empty(m,dtype=np.int64)
        target = np.empty(m,dtype=np.int64)
        weight = np.empty(m,dtype=np.float64)
        ids = []
        cursor = db.execute(f"SELECT * FROM {names[2]} ORDER BY source_word,target_word")
        offset = 0
        while batch := cursor.fetchmany(8192):
            for src,dst,count,_support in batch:
                if count > 2**53:
                    raise ValueError("Occurrence multiplicity exceeds exact float64 integer range")
                source[offset],target[offset],weight[offset] = index[src],index[dst],count
                # Stable identity of the lexical pair across document subsets
                # and windows, not the identity of an individual observation.
                key = json.dumps([src,dst],ensure_ascii=False,separators=(",",":"))
                ids.append("text-pair:"+hashlib.sha256(key.encode()).hexdigest())
                offset += 1
        if offset != m:
            raise ValueError("Lexical graph edge count changed")
        graph = TypedGraph(tuple(map(lexeme_uri,words)), (RELATION,), source,target,
                           np.zeros(m,dtype=np.int32),weight,tuple(ids))
        doc_index = {key:i for i,key in enumerate(docs)}
        masks = [0]*n
        token_counts = [0]*n
        cursor = db.execute(f"SELECT document_key,word,count(*) FROM {names[0]} GROUP BY 1,2")
        while batch := cursor.fetchmany(8192):
            for d,word,c in batch:
                masks[index[word]] |= 1 << doc_index[d]
                token_counts[index[word]] += int(c)
        support = ObservationSupport(tuple(True for _ in words),
                                     document_masks=tuple(masks),allow_self=True,simple_edges=True)
        if not support.accepts(graph):
            raise ValueError("Invalid lexical graph observation support")
        contract = {
            "catalogue_sha256": catalogue_sha256,
            "document_key": document_key,
            "document_keys": docs,
            "projection": "independent directed lexical token-window pair presence",
            "lexical_identity": "NFC lowercase lemma, fallback surface; no ConceptNet filtering",
            "window_tokens": window,
            "position_shuffle_seed": shuffle_seed,
            "duckdb_version": duckdb.__version__,
            "observed_token_pairs": exact_pairs,
            "tokens": sum(token_counts),
            "edge_weight": "within-document occurrence-pair count; ignored by H1/standard Wishart",
            "observation_support_sha256": support.fingerprint(),
            "weights_modelled_by_h1": False,
        }
        return CorpusGraphInput(graph,support,contract)
    finally:
        for name in reversed(names):
            db.execute(f"DROP TABLE IF EXISTS {name}")
