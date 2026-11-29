"""Joint catalogue: no invented inter-document edges and no prefix-cap bias."""
import json
from pathlib import Path
import sqlite3

import pytest

duckdb = pytest.importorskip("duckdb")
from semmap_haken.text_corpus import Document, Options, build_corpus
from semmap_haken.text_corpus_catalog import build_catalogue


@pytest.fixture
def database(tmp_path):
    p = tmp_path / "cn.db"
    with sqlite3.connect(p) as db:
        db.executescript("""
            CREATE TABLE node_norm (node_pk INTEGER PRIMARY KEY,
                node_url TEXT UNIQUE NOT NULL);
            CREATE TABLE rel_norm (rel_pk INTEGER PRIMARY KEY, rel_url TEXT UNIQUE);
            CREATE TABLE edge_norm (start_fk INTEGER, end_fk INTEGER,
                rel_fk INTEGER, weight REAL);
        """)
        db.executemany("INSERT INTO node_norm VALUES (?,?)", [
            (1, "http://conceptnet.io/c/en/cat"),
            (2, "http://conceptnet.io/c/en/animal"),
            (3, "http://conceptnet.io/c/en/dog"),
        ])
        db.executemany("INSERT INTO rel_norm VALUES (?,?)", [
            (1, "http://conceptnet.io/r/IsA"),
            (2, "http://conceptnet.io/r/RelatedTo"),
        ])
        db.executemany("INSERT INTO edge_norm VALUES (?,?,?,?)", [
            (1, 2, 1, 2.0), (2, 1, 2, 1.0), (1, 1, 2, 1.4),
            (1, 2, 1, 3.0),
        ])
    return p


def make_run(db, root, docs, *, cap=3, relations=()):
    return build_corpus(docs, Options(
        database=str(db), output=str(root), chunked_graph=True,
        chunk_chars=20, edge_partition_rows=2, relations=relations,
        max_edges_per_document=None, max_total_edges_per_document=cap,
    ))


@pytest.fixture
def runs(database, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_run(database, a, [Document("same-id", "cat animal cat"),
                          Document("one", "cat")])
    make_run(database, b, [Document("same-id", "animal animal cat"),
                          Document("two", "dog dog"),
                          Document("three", "animal")], cap=1000)
    return a, b


def test_catalogue_exact_global_counts_and_provenance(runs, tmp_path):
    out = tmp_path / "joint.duckdb"
    result = build_catalogue(runs, out, threads=2)
    assert result["runs"] == 2
    assert result["documents"] == 5
    assert result["concepts"] == 3
    assert result["unique_assertions"] == 4
    assert result["typed_concept_edges"] == 3
    assert result["capped_documents"] == 1
    # A: 2+2 IsA, 2 reverse, 2 cat self pairs = 8; B: 4+2=6.
    assert result["full_occurrence_edges"] == 14
    assert result["archived_occurrence_edges"] == 9
    with duckdb.connect(str(out), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM occurrences_all").fetchone()[0] == 10
        assert db.execute("SELECT count(DISTINCT document_key) FROM documents_all "
                          "WHERE doc_id='same-id'").fetchone()[0] == 2
        assert db.execute("""
            SELECT unique_assertion_count, unique_assertion_weight_sum,
                   document_support, full_occurrence_edges
            FROM corpus_concept_graph WHERE relation_uri='/r/IsA'
        """).fetchone() == (2, 5.0, 2, 8)
        # Repeated assertion is not a new globally unique graph edge.
        assert db.execute("""
            SELECT count(*), sum(document_support), sum(full_occurrence_edges)
            FROM corpus_assertions WHERE relation_uri='/r/IsA'
        """).fetchone() == (2, 4, 8)
        # dog is present as a vertex even when it has no assertions.
        assert db.execute("SELECT occurrence_count FROM corpus_concepts "
                          "WHERE concept_uri='/c/en/dog'").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM parquet_files "
                          "WHERE verified_research_source").fetchone()[0] == 10
        assert db.execute("SELECT sum(full_occurrence_edges) "
                          "FROM document_graph_stats").fetchone()[0] == 14
        assert db.execute("SELECT count(*) FROM corpus_concept_graph "
                          "WHERE source_concept='/c/en/cat' AND target_concept='/c/en/cat'"
                          " AND occurrence_pair_document_support=1 AND document_support=3"
                          ).fetchone()[0] == 1
    # Output is durable and never silently overwritten.
    with pytest.raises(FileExistsError):
        build_catalogue(runs, out)


def test_archive_is_not_read_and_capped_graph_is_reconstructed(runs, tmp_path):
    a, b = runs
    manifest = json.loads((a / "manifest.json").read_text())
    row = next(r for r in manifest["documents"] if r["identity"]["doc_id"] == "same-id")
    folder = a / "documents" / row["identity"]["key"]
    part = next(folder.glob("edges_part_*.parquet"))
    part.write_bytes(b"not used by catalogue")
    report = build_catalogue([a,b], tmp_path / "safe.duckdb")
    assert report["full_occurrence_edges"] == 14
    assert report["source_verification"].endswith("edge archives not scanned")


def test_corrupt_source_refused_before_publish(runs, tmp_path):
    a, _ = runs
    target = next(a.glob("documents/*/occurrences.parquet"))
    target.write_bytes(b"bad")
    output = tmp_path / "failed.duckdb"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        build_catalogue([a], output)
    assert not output.exists()


def test_duplicate_text_and_incompatible_sources_rejected(database, runs, tmp_path):
    a, _ = runs
    duplicate = tmp_path / "duplicate"
    make_run(database, duplicate, [Document("different-id", "cat animal cat")])
    with pytest.raises(ValueError, match="Duplicate text"):
        build_catalogue([a, duplicate], tmp_path / "dup.duckdb")
    different = tmp_path / "different"
    make_run(database, different, [Document("another", "cat dog animal")],
             relations=("IsA",))
    with pytest.raises(ValueError, match="Incompatible corpus"):
        build_catalogue([a, different], tmp_path / "incompatible.duckdb")
    assert not (tmp_path / "dup.duckdb").exists()
    assert not (tmp_path / "incompatible.duckdb").exists()


def test_unpublished_run_and_source_output_refused(runs, tmp_path):
    a, _ = runs
    with pytest.raises(ValueError, match="outside"):
        build_catalogue([a], a / "illegal.duckdb")
    (a / "COMPLETED").unlink()
    with pytest.raises(ValueError, match="not published"):
        build_catalogue([a], tmp_path / "incomplete.duckdb")


def test_no_cross_document_edges_when_endpoints_only_in_different_docs(database, tmp_path):
    a = tmp_path / "separate"
    make_run(database, a, [Document("first", "cat"), Document("second", "animal")])
    out = tmp_path / "separate.duckdb"
    r = build_catalogue([a], out)
    assert r["concepts"] == 2
    assert r["full_occurrence_edges"] == 0
    with duckdb.connect(str(out), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM corpus_concept_graph "
                          "WHERE source_concept<>target_concept").fetchone()[0] == 0


def test_global_typed_graph_preserves_unique_assertions_and_isolates(runs, tmp_path):
    from semmap_haken.text_joint_views import load_corpus_typed_graph
    out = tmp_path / "typed.duckdb"
    build_catalogue(runs, out)
    graph = load_corpus_typed_graph(out, max_vertices=3, max_edges=4)
    assert graph.vertex_count == 3
    assert graph.edge_count == 4
    assert len(set(graph.assertion_ids)) == 4
    assert "/c/en/dog" in graph.node_ids
    assert sorted(graph.weight.tolist()) == [1., 1.4, 2., 3.]
    with pytest.raises(ValueError, match="exceeds budget"):
        load_corpus_typed_graph(out, max_edges=3)
