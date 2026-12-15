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


def test_catalogue_reopen_rejects_changed_research_input(runs, tmp_path):
    from semmap_haken.text_joint_views import load_corpus_typed_graph
    out = tmp_path / "verified.duckdb"
    build_catalogue(runs, out)
    assert load_corpus_typed_graph(out).edge_count == 4
    next(runs[0].glob("documents/*/occurrences.parquet")).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_corpus_typed_graph(out)


def test_global_observation_support_and_local_input(runs, tmp_path):
    from semmap_haken.text_joint_views import load_corpus_research_input
    out = tmp_path / "support.duckdb"
    build_catalogue(runs, out)
    item = load_corpus_research_input(out)
    g = item.graph
    cat = g.node_ids.index("/c/en/cat")
    dog = g.node_ids.index("/c/en/dog")
    animal = g.node_ids.index("/c/en/animal")
    assert set(item.support.candidate_pool(cat)) == {cat, animal}
    assert dog not in item.support.candidate_pool(cat)
    assert item.support.accepts(g)
    with duckdb.connect(str(out), read_only=True) as db:
        doc = db.execute("SELECT document_key FROM documents_all WHERE doc_id='two'").fetchone()[0]
    local = load_corpus_research_input(out, document_key=doc)
    assert local.graph.node_ids == ("/c/en/dog",)
    assert local.graph.edge_count == 0


def test_direct_wishart_layers_preserve_multiplicity(runs, tmp_path):
    from semmap_haken.text_joint_views import load_corpus_research_input
    from semmap_haken.text_wishart_adapter import prepare_typed_wishart
    out = tmp_path / "typed-layers.duckdb"
    build_catalogue(runs, out)
    g = load_corpus_research_input(out).graph
    prepared, layers = prepare_typed_wishart(g)
    cat, animal = [g.node_ids.index("/c/en/" + n) for n in ("cat", "animal")]
    assert prepared.node_ids == g.node_ids
    assert prepared.selected_edges == ()
    assert layers["IsA"][cat, animal] == 2
    assert layers["IsA"][animal, cat] == 0
    assert prepared.adjacency[cat, cat] == 1
    assert prepared.adjacency.sum() == g.edge_count
    assert sum(layer.sum() for layer in layers.values()) == g.edge_count


def test_joint_actual_wishart_and_resume(runs, tmp_path, monkeypatch):
    from semmap_haken import text_joint_experiment as experiment
    out = tmp_path / "joint-analysis.duckdb"
    build_catalogue(runs, out)
    config = tmp_path / "wishart.yaml"
    config.write_text("""
wishart:
  metric: typed_wl
  max_levels: 1
  min_graph_nodes: 4
  slow_modes: 2
  mfpt_pairs: 1
  mfpt_walks_per_pair: 1
  mfpt_max_steps: 5
  betweenness_samples: 1
  clustering_samples: 1
  distance_samples: 1
colab:
  device: cpu
  cpu_workers: 1
""")
    monkeypatch.setattr(experiment, "_available_memory_bytes", lambda: 4_000_000_000)
    dest = tmp_path / "joint-analysis"
    result = experiment.run_joint(out, dest, method="wishart", wishart_config=config,
                                  device="cpu")
    assert result["tasks"][0]["wishart"]["status"] == "complete"
    assert (dest / "global" / "wishart" / "hierarchy.json").exists()
    assert (dest / "COMPLETED").exists()
    assert experiment.run_joint(out, dest, method="wishart", wishart_config=config,
                                device="cpu", resume=True) == result
    skipped = experiment.run_joint(out, tmp_path / "skip", method="wishart",
                                   wishart_config=config, max_edges=1)
    assert skipped["tasks"][0]["status"] == "skipped_budget"


def test_joint_both_wishart_matches_h1_train_split(runs, tmp_path, monkeypatch):
    """Actual dispatcher/H1 split/CSR path; a tiny deterministic test fitter."""
    import numpy as np
    from scipy import sparse
    from semmap_haken import text_joint_experiment as experiment
    from semmap_haken.hypothesis.runner import H1Config, _load_graph, _sha_bytes
    out = tmp_path / "common.duckdb"
    build_catalogue(runs, out)
    config = tmp_path / "wishart.yaml"
    config.write_text("""
wishart:
  metric: typed_wl
  max_levels: 1
  min_graph_nodes: 4
  slow_modes: 2
  mfpt_pairs: 1
  mfpt_walks_per_pair: 1
  mfpt_max_steps: 5
  betweenness_samples: 1
  clustering_samples: 1
  distance_samples: 1
colab:
  device: cpu
  cpu_workers: 1
""")
    real_runner = experiment.run_h1
    def test_fit(graph, *, kind, seed, threads):
        labels = [i%2 for i in range(graph.vertex_count)]
        return {"kind": kind, "seed": seed, "mdl_bits": 100.,
                "partitions": [labels], "blocks_by_level": [len(set(labels))]}
    def with_test_fit(*args, **kwargs):
        return real_runner(*args, **kwargs, fit_fn=test_fit)
    monkeypatch.setattr(experiment, "run_h1", with_test_fit)
    monkeypatch.setattr(experiment, "_available_memory_bytes", lambda: 4_000_000_000)
    dest = tmp_path / "both"
    result = experiment.run_joint(
        out, dest, method="both", wishart_config=config, device="cpu",
        h1_config=H1Config(restarts=1, null_replicates=0, train_fraction=.5,
                           validation_fraction=0, bootstrap_repetitions=20, workers=1))
    row = result["tasks"][0]
    assert row["nsbm"]["status"] in ("inconclusive", "not_supported")
    assert row["wishart"]["status"] == "complete"
    train = _load_graph(dest/"global"/"nsbm"/"data"/"train")
    assert 0 < train.edge_count < 4
    identity = json.loads((dest/"global"/"wishart_input.json").read_text())
    assert identity["graph_sha256"] == _sha_bytes(train)
    matrix = sparse.load_npz(dest/"global"/"wishart"/"level_000"/"adjacency.npz")
    assert np.isclose(matrix.sum(), train.edge_count)


def test_independent_network_contains_unmapped_words_and_no_conceptnet_filter(database,tmp_path):
    from semmap_haken.text_independent_graph import load_independent_text_graph,lexeme_uri
    root=tmp_path/"independent"
    make_run(database,root,[Document("a","cat quux dog cat"),Document("b","animal xyz")],cap=1)
    catalogue=tmp_path/"independent.duckdb"
    build_catalogue([root],catalogue)
    obj=load_independent_text_graph(catalogue,window=1)
    g=obj.graph
    rows={(g.node_ids[u],g.node_ids[v]):int(w) for u,v,w in zip(g.source,g.target,g.weight)}
    assert rows=={(lexeme_uri(a),lexeme_uri(b)):1 for a,b in
                  [("cat","quux"),("quux","dog"),("dog","cat"),("animal","xyz")]}
    assert obj.source_contract["observed_token_pairs"]==4
    assert obj.source_contract["tokens"]==6
    assert obj.support.simple_edges
    assert obj.support.accepts(g)
    with duckdb.connect(str(catalogue),read_only=True) as db:
        a,b=[row[0] for row in db.execute(
            "SELECT document_key FROM documents_all ORDER BY doc_id").fetchall()]
    local=load_independent_text_graph(catalogue,document_key=a,window=2)
    assert local.source_contract["observed_token_pairs"]==5
    cohort=load_independent_text_graph(catalogue,corpus_document_keys=(b,),window=2)
    assert cohort.graph.node_ids==(lexeme_uri("animal"),lexeme_uri("xyz"))
    assert cohort.graph.edge_count==1
    assert cohort.source_contract["document_keys"]==[b]
    # The ConceptNet projection uses precisely the same disjoint cohort API.
    from semmap_haken.text_joint_views import load_corpus_research_input
    cn=load_corpus_research_input(catalogue,corpus_document_keys=(b,))
    assert cn.graph.node_ids==("/c/en/animal",)
    assert cn.graph.edge_count==0


def test_independent_frequency_and_seeded_permutation_conservation(runs,tmp_path):
    from semmap_haken.text_independent_graph import load_independent_text_graph,lexeme_uri
    from semmap_haken.hypothesis.runner import _sha_bytes
    out=tmp_path/"lexical.duckdb"
    build_catalogue(runs,out)
    original=load_independent_text_graph(out,window=2)
    shuffled=load_independent_text_graph(out,window=2,shuffle_seed=37)
    repeated=load_independent_text_graph(out,window=2,shuffle_seed=37)
    assert original.graph.node_ids==shuffled.graph.node_ids
    assert original.graph.weight.sum()==shuffled.graph.weight.sum()==7
    assert original.support.document_masks==shuffled.support.document_masks
    assert _sha_bytes(shuffled.graph)==_sha_bytes(repeated.graph)
    assert shuffled.source_contract["position_shuffle_seed"]==37
    with pytest.raises(ValueError,match="candidate pairs"):
        load_independent_text_graph(out,window=2,max_candidate_pairs=1)
    with pytest.raises(ValueError,match="exceeds budget"):
        load_independent_text_graph(out,window=2,max_edges=1)


def test_joint_drive_actual_wishart_restore_and_comparison(database,tmp_path,monkeypatch):
    from semmap_haken import text_joint_experiment as experiment
    from semmap_haken.text_joint_drive import run_joint_drive
    import shutil
    root=tmp_path/"source"
    make_run(database,root,[Document("train","cat animal quux dog cat animal"),
                            Document("heldout","cat dog quux animal dog")])
    catalogue=tmp_path/"catalogue.duckdb"
    build_catalogue([root],catalogue)
    with duckdb.connect(str(catalogue),read_only=True) as db:
        keys=dict(db.execute("SELECT doc_id,document_key FROM documents_all").fetchall())
    cfg=tmp_path/"wishart.yaml"
    cfg.write_text("""
wishart:
  metric: typed_wl
  max_levels: 1
  min_graph_nodes: 10
  slow_modes: 2
  mfpt_pairs: 1
  mfpt_walks_per_pair: 1
  mfpt_max_steps: 5
  betweenness_samples: 1
  clustering_samples: 1
  distance_samples: 1
colab:
  device: cpu
  cpu_workers: 1
""")
    monkeypatch.setattr(experiment,"_available_memory_bytes",lambda:4_000_000_000)
    dest=tmp_path/"scratch-run"
    drive=tmp_path/"drive-run"
    options=dict(method="wishart",scope="both",network="text",text_windows=(1,2),
                 document_keys=(keys["heldout"],),global_document_keys=(keys["train"],),
                 sample_probabilities=(.8,),sample_seeds=(7,),min_shared=2,
                 wishart_config=cfg,device="cpu")
    result=run_joint_drive(catalogue,dest,drive_run_dir=drive,**options)
    assert len(result["tasks"])==8
    comparison=json.loads((dest/"comparison.json").read_text())
    assert any(p["kind"]=="global_local" and p["disjoint_document_cohorts"]
               for p in comparison["pairs"])
    assert any(p["kind"]=="window_scale_refit" for p in comparison["pairs"])
    assert any(p["kind"]=="p_sample_refit" for p in comparison["pairs"])
    latest=json.loads((drive/"LATEST.json").read_text())
    assert latest["complete"] is True
    assert "report.json" in latest["files"]
    # Simulate lost ephemeral Colab runtime, including catalogue.
    shutil.rmtree(dest)
    catalogue.unlink()
    restored=run_joint_drive(catalogue,dest,drive_run_dir=drive,resume=True,**options)
    assert restored==result
    assert catalogue.is_file() and (dest/"COMPLETED").is_file()


def test_colab_compact_stage_skips_huge_edge_archives(runs,tmp_path):
    from semmap_haken.text_joint_colab import stage_compact_corpora
    roots,identity=stage_compact_corpora(runs,tmp_path/"stage",workers=2,reserve_bytes=0)
    assert len(roots)==len(identity)==2
    for root in roots:
        assert (root/"COMPLETED").is_file()
        assert list(root.glob("documents/*/occurrences.parquet"))
        assert not list(root.glob("documents/*/edges*.parquet"))
        assert not list(root.glob("documents/*/concept_edges.parquet"))
    # Mirrors are directly usable by the catalogue.
    out=tmp_path/"staged.duckdb"
    assert build_catalogue(roots,out)["full_occurrence_edges"]==14
    assert stage_compact_corpora(runs,tmp_path/"stage",workers=2,reserve_bytes=0)[0]==roots


def test_colab_resources_use_hardware_and_document_selection():
    from semmap_haken.text_joint_colab import resource_plan,select_documents
    t4=resource_plan(cpus=12,available_bytes=12*2**30,gpu_free_bytes=14*2**30,
                     max_vertices=100_000,device="cuda")
    l4=resource_plan(cpus=12,available_bytes=50*2**30,gpu_free_bytes=22*2**30,
                     max_vertices=100_000,device="cuda")
    assert t4["h1_workers"]==l4["h1_workers"]==12
    assert 1<=t4["wishart_workers"]<=12 and l4["wishart_workers"]==12
    assert t4["gpu_batch_size"]<l4["gpu_batch_size"]
    assert select_documents([("x",100),("y",10),("z",50)],2)==["x","y"]
    assert select_documents([("x",100),("y",10),("z",50)],0)==["x","y","z"]


def test_colab_prepare_freezes_catalogue_and_launch_contract(runs,tmp_path,monkeypatch):
    from semmap_haken import text_joint_colab as c
    monkeypatch.setattr(c,"_available_cpus",lambda:4)
    monkeypatch.setattr(c,"_available_memory_bytes",lambda:8*2**30)
    s={"run_id":"pilot","profile":"PILOT","method":"wishart","network":"both",
       "scope":"both","device":"cpu","max_vertices":1000,"max_edges":1000,
       "max_candidate_pairs":100000,"max_comparisons":1000,
       "work_root":str(tmp_path/"work"),"drive_root":str(tmp_path/"drive"),
       "corpora":[str(r) for r in runs]}
    # CI test disk can be small; actual staging keeps a reserve.
    original=c.stage_compact_corpora
    monkeypatch.setattr(c,"stage_compact_corpora",lambda *a,**kw:original(*a,**kw,reserve_bytes=0))
    plan=c.prepare(s)
    assert plan["planned_tasks"]==8 and plan["maximum_h1_fits"]==0
    assert (tmp_path/"drive/runs/pilot/catalogue.duckdb").is_file()
    assert c.prepare(s)==plan
    with pytest.raises(ValueError,match="launch contract changed"):
        c.prepare({**s,"max_edges":999})


def test_joint_colab_notebook_is_pinned_and_python_cells_compile():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    path=root/"notebooks"/"23_text_joint_multiscale_t4_l4_colab.ipynb"
    nb=json.loads(path.read_text())
    assert nb["nbformat"]==4 and nb["metadata"]["accelerator"]=="GPU"
    source="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None and cell["outputs"]==[]
    assert 'SOURCE_REVISION = "2aeab25daf54a7d92d70a65dbfc078c8660027d0"' in source
    assert 'ALLOW_MISSING_ROOT_MARKER = True' in source
    assert '"allow_missing_root_marker": ALLOW_MISSING_ROOT_MARKER' in source
    assert "semmap_haken.text_joint_colab" in source and "cuda_cosine_neighbors" in source
    assert '"python-duckdb="+DUCKDB_VERSION' in source
    assert '"--only-binary=:all:"' in source
    assert "SELECT 42" in source
    assert "stderr=subprocess.STDOUT" in source
    assert '"--no-build-isolation"' in source
    assert '"-py312-v2"' in source
    assert '"--no-capture-output"' not in source
    assert 'PY = [str(MAMBA),"run","-p",str(ENV_ROOT),str(ENV_PY)]' in source
    assert "pathlib.Path(sys.prefix).resolve()" in source


def test_colab_recovers_missing_root_marker_without_touching_source(runs,tmp_path):
    from semmap_haken.text_joint_colab import stage_compact_corpora
    a,b=runs
    before=(a/"manifest.json").read_bytes()
    (a/"COMPLETED").unlink()
    with pytest.raises(ValueError,match="missing COMPLETED"):
        stage_compact_corpora(runs,tmp_path/"strict",reserve_bytes=0)
    roots,identity=stage_compact_corpora(
        runs,tmp_path/"recovered",workers=2,reserve_bytes=0,
        allow_missing_root_marker=True)
    recovered=next(x for x in identity if x["source"]==str(a))
    assert recovered["source_root_marker_present"] is False
    assert recovered["verification_scope"]=="compact_research_sources_only"
    marker=Path(recovered["local_root"])/"COMPLETED"
    assert json.loads(marker.read_text())["scope"]=="compact_research_sources_only"
    assert not (a/"COMPLETED").exists()
    assert (a/"manifest.json").read_bytes()==before
    assert build_catalogue(roots,tmp_path/"recovered.duckdb")["full_occurrence_edges"]==14
    assert stage_compact_corpora(runs,tmp_path/"recovered",reserve_bytes=0,
                                 allow_missing_root_marker=True)[1]==identity


@pytest.mark.parametrize("damage",["missing_doc_marker","corrupt_compact","partial_manifest",
                                    "wrong_run_hash","unsafe_key"])
def test_colab_recovery_refuses_incomplete_or_corrupt_corpus(runs,tmp_path,damage):
    from semmap_haken.text_joint_colab import stage_compact_corpora
    a,_=runs
    (a/"COMPLETED").unlink()
    manifest=json.loads((a/"manifest.json").read_text())
    folder=a/"documents"/manifest["documents"][0]["identity"]["key"]
    if damage=="missing_doc_marker":
        (folder/"COMPLETED").unlink()
    elif damage=="corrupt_compact":
        (folder/"occurrences.parquet").write_bytes(b"corrupted")
    elif damage=="partial_manifest":
        manifest["documents"].pop()
        (a/"manifest.json").write_text(json.dumps(manifest))
    elif damage=="wrong_run_hash":
        (a/"run.json").write_bytes((a/"run.json").read_bytes()+b"\n")
    else:
        manifest["documents"][0]["identity"]["key"]="../unsafe"
        (a/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        stage_compact_corpora([a],tmp_path/"refused",reserve_bytes=0,
                              allow_missing_root_marker=True)
    assert not (a/"COMPLETED").exists()
    assert not list((tmp_path/"refused").glob("*/COMPLETED"))
