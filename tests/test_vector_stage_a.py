import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
duckdb=pytest.importorskip("duckdb")

from test_text_joint_catalog import database, runs, make_run
from semmap_haken.text_corpus import Document
from semmap_haken.text_corpus_catalog import build_catalogue
from semmap_haken.text_independent_graph import load_independent_text_graph
from semmap_haken.vector_research.artifacts import sha
from semmap_haken.vector_research.config import CountConfig
from semmap_haken.vector_research.runner import run_stage_a,verify_run


def test_stage_a_legacy_parity_resume_and_corruption(runs,tmp_path):
    cat=tmp_path/"joint.duckdb"
    build_catalogue(runs,cat,threads=1)
    out=tmp_path/"a-output"
    remote=tmp_path/"drive-snapshot"
    config=CountConfig(fractions=(1.,0.,0.),min_count=1,window=2,max_lag=3)
    result=run_stage_a(cat,out,config=config,workers=1,device="cpu",chunk_pairs=2,
                       checkpoint_every=2,drive_run_dir=remote)
    C=sparse.load_npz(out/"matrices"/"train_forward.npz")
    X=sparse.load_npz(out/"matrices"/"X_train.npz")
    graph=load_independent_text_graph(cat,window=2).graph
    ref=sparse.csr_matrix((graph.weight,(graph.source,graph.target)),shape=C.shape)
    with duckdb.connect() as db:
        uris=tuple(r[0] for r in db.execute(
            "SELECT lexeme_uri FROM read_parquet(?) WHERE eligible ORDER BY matrix_id",
            [str(out/"vocabulary"/"vocabulary.parquet")]).fetchall())
    assert uris==graph.node_ids
    assert (C!=ref).nnz==0
    assert (X!=C+C.T).nnz==0
    assert result["matrix"]["symmetric_mass"]==2*result["matrix"]["eligible_forward_pairs"]
    assert result["backend_pairs"]["cpu"]==sum(result["lag_totals"])
    assert verify_run(out)==result
    before=sha(out/"matrices"/"X_train.npz")
    assert run_stage_a(cat,out,config=config,workers=1,device="cpu",resume=True,
                       drive_run_dir=remote)==result
    assert sha(out/"matrices"/"X_train.npz")==before
    import shutil
    shutil.rmtree(out)
    assert run_stage_a(cat,out,config=config,workers=1,device="cpu",resume=True,
                       drive_run_dir=remote)==result
    assert sha(out/"matrices"/"X_train.npz")==before
    with pytest.raises(ValueError,match="identity"):
        run_stage_a(cat,out,config=CountConfig(fractions=(1.,0.,0.),min_count=2,window=2,max_lag=3),
                    workers=1,device="cpu",resume=True)
    (out/"matrices"/"X_train.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="Corrupt"):
        verify_run(out)


def test_grouped_train_vocab_no_test_leakage(runs,tmp_path):
    cat=tmp_path/"joint.duckdb"
    build_catalogue(runs,cat,threads=1)
    out=tmp_path/"split-output"
    cfg=CountConfig(min_count=1,window=2,max_lag=2)
    result=run_stage_a(cat,out,config=cfg,workers=2,device="cpu",chunk_pairs=2)
    with duckdb.connect() as db:
        splits=db.execute("SELECT document_key,split FROM read_parquet(?)",
                          [str(out/"corpus"/"splits.parquet")]).fetchall()
        train=[k for k,s in splits if s=="train"]
        vocab=set(r[0] for r in db.execute("SELECT lemma FROM read_parquet(?)",
                       [str(out/"vocabulary"/"vocabulary.parquet")]).fetchall())
    from semmap_haken.vector_research.artifacts import fingerprint
    with duckdb.connect() as db:
        expected=set(r[0] for r in db.execute("SELECT DISTINCT word FROM read_parquet(?)",
            [[str(out/"tokens"/fingerprint(k)/"tokens.parquet") for k in train]]).fetchall())
    assert vocab==expected
    assert len(list((out/"counts").iterdir()))==len(train)
    assert result["raw_counts_train_only"] is True
    assert result["split_summary"]["test"]["documents"]>0


def test_capped_and_full_same_compact_counts(database,tmp_path):
    docs=[Document("a","cat animal cat"),Document("b","animal animal cat")]
    a,b=tmp_path/"capped",tmp_path/"full"
    make_run(database,a,docs,cap=1)
    make_run(database,b,docs,cap=1000)
    matrices=[]
    for i,root in enumerate((a,b)):
        cat=tmp_path/f"cat{i}.duckdb"
        build_catalogue([root],cat,threads=1)
        out=tmp_path/f"out{i}"
        run_stage_a(cat,out,config=CountConfig(fractions=(1.,0.,0.),min_count=1,window=2,max_lag=2),
                    workers=1,device="cpu",chunk_pairs=1)
        matrices.append(sparse.load_npz(out/"matrices"/"X_train.npz"))
    assert (matrices[0]!=matrices[1]).nnz==0


def test_budget_fail_before_run(runs,tmp_path):
    cat=tmp_path/"joint.duckdb"
    build_catalogue(runs,cat,threads=1)
    with pytest.raises(ValueError,match="budget"):
        run_stage_a(cat,tmp_path/"bad",config=CountConfig(fractions=(1.,0.,0.),min_count=1),
                    max_candidate_pairs=1,workers=1,device="cpu")
    assert not (tmp_path/"bad").exists()


def test_resume_from_verified_document_shards(runs,tmp_path):
    import shutil
    from semmap_haken.vector_research.artifacts import fingerprint
    cat=tmp_path/"joint.duckdb"
    build_catalogue(runs,cat,threads=1)
    out=tmp_path/"partial"
    cfg=CountConfig(fractions=(1.,0.,0.),min_count=1,window=2,max_lag=3)
    result=run_stage_a(cat,out,config=cfg,workers=1,device="cpu",chunk_pairs=2)
    old=sparse.load_npz(out/"matrices"/"X_train.npz")
    # Simulate a runtime lost just before matrix publication.
    (out/"COMPLETED").unlink()
    shutil.rmtree(out/"matrices")
    counts_before={p.name:sha(p/"manifest.json") for p in (out/"counts").iterdir()}
    resumed=run_stage_a(cat,out,config=cfg,workers=2,device="cpu",chunk_pairs=1,resume=True)
    assert (old!=sparse.load_npz(out/"matrices"/"X_train.npz")).nnz==0
    assert resumed["lag_totals"]==result["lag_totals"]
    assert counts_before=={p.name:sha(p/"manifest.json") for p in (out/"counts").iterdir()}


def test_test_only_lexeme_never_enters_train_vocab(database,tmp_path):
    from semmap_haken.vector_research.artifacts import fingerprint
    order=sorted(["g1","g2","g3"],key=lambda g:(fingerprint([42,g]),g))
    words={order[0]:"trainunique",order[1]:"validationunique",order[2]:"testunique"}
    corpus=tmp_path/"corpus"
    make_run(database,corpus,[Document(g,"cat "+words[g]+" cat") for g in order])
    cat=tmp_path/"catalogue.duckdb"
    build_catalogue([corpus],cat,threads=1)
    with duckdb.connect(str(cat),read_only=True) as db:
        groups=dict(db.execute("SELECT document_key,doc_id FROM documents_all").fetchall())
    out=tmp_path/"out"
    run_stage_a(cat,out,config=CountConfig(min_count=1,window=2,max_lag=2),
                groups=groups,workers=1,device="cpu",chunk_pairs=1)
    with duckdb.connect() as db:
        terms={r[0] for r in db.execute("SELECT lemma FROM read_parquet(?)",
                  [str(out/"vocabulary"/"vocabulary.parquet")]).fetchall()}
    assert "trainunique" in terms
    assert "validationunique" not in terms
    assert "testunique" not in terms
