"""End-to-end C on a real A/B synthetic corpus; no fake hierarchy evidence."""
import json
from pathlib import Path
import shutil
import os
import numpy as np
import pytest
duckdb=pytest.importorskip("duckdb")
from test_text_joint_catalog import database,make_run
from semmap_haken.text_corpus import Document
from semmap_haken.text_corpus_catalog import build_catalogue
from semmap_haken.vector_research.config import CountConfig
from semmap_haken.vector_research.runner import run_stage_a
from semmap_haken.vector_research.svd_config import SVDConfig
from semmap_haken.vector_research.svd_runner import run_stage_b
from semmap_haken.vector_research.hierarchy_config import HierarchyConfig
from semmap_haken.vector_research.hierarchy_runner import run_stage_c,verify_c
from semmap_haken.vector_research.artifacts import sha


@pytest.fixture
def ready(database,tmp_path):
    corpus=tmp_path/"corpus"
    words="cat dog animal tree river apple music stone paper book".split()
    rng=np.random.default_rng(47)
    docs=[Document(f"doc{i}"," ".join(rng.permutation(words).tolist()*4)+" cat dog")
          for i in range(5)]
    make_run(database,corpus,docs,cap=20)
    cat=tmp_path/"cat.duckdb"
    build_catalogue([corpus],cat,threads=1)
    a=tmp_path/"a";b=tmp_path/"b"
    remote_a=tmp_path/"drive-a";remote_b=tmp_path/"drive-b"
    run_stage_a(cat,a,config=CountConfig(fractions=(1.,0.,0.),min_count=1,window=2,max_lag=3),
                workers=1,device="cpu",drive_run_dir=remote_a)
    cfg=SVDConfig(betas=(.75,1.),rank_max=4,primary_rank=2,ranks=(1,2,4),
                  n_iter=2,oversampling=8,dtype="float64",audit_sample=8)
    run_stage_b(a,b,config=cfg,threads=1,device="cpu",drive_run_dir=remote_b)
    return a,b,remote_a,remote_b


def config(nsbm=False):
    return HierarchyConfig(variants=((.75,2,.5),(1.,2,.5)),primary=(.75,2,.5),
        graph_ks=(2,3),primary_graph_k=2,wishart_ks=(1,2),primary_wishart_k=2,
        max_levels=3,min_shared=2,min_common_coverage=.5,nsbm=nsbm,restarts=1,
        max_ami_pairs=1000,max_cards_per_level=3,parity_queries=3)


def test_stage_c_cpu_outputs_and_drive_resume(ready,tmp_path):
    a,b,ra,rb=ready
    a_hash=sha(a/"manifest.json");b_hash=sha(b/"manifest.json")
    out=tmp_path/"c";remote=tmp_path/"drive-c"
    r=run_stage_c(a,b,out,config=config(),device="cpu",threads=2,batch_size=2,drive_run_dir=remote)
    assert r["data_status"]=="pilot_prepared" and r["evidence_status"]=="not_tested"
    assert r["population"]["common_types"]>3
    assert verify_c(out)==r
    assert sha(a/"manifest.json")==a_hash and sha(b/"manifest.json")==b_hash
    n=r["population"]["common_types"]
    with duckdb.connect() as db:
        path=str(out/"analysis/partitions.parquet")
        assert db.execute("SELECT min(n),max(n) FROM (SELECT count(*) n FROM read_parquet(?) GROUP BY method,level)",[path]).fetchone()==(n,n)
        p=str(out/"analysis/parents.parquet")
        assert db.execute("SELECT count(*) FROM read_parquet(?) WHERE method LIKE '%_direct'",[p]).fetchone()[0]==0
    h=sha(out/"analysis/partitions.parquet")
    # Simulate lost Colab runtime and restore both inputs and completed output.
    shutil.rmtree(a);shutil.rmtree(b);shutil.rmtree(out)
    recovered=run_stage_c(a,b,out,stage_a_drive=ra,stage_b_drive=rb,input_cache=tmp_path/"cache",
                drive_run_dir=remote,config=config(),device="cpu",threads=1,resume=True)
    assert recovered==r and sha(out/"analysis/partitions.parquet")==h
    (out/"analysis/partitions.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="Corrupt"):
        verify_c(out)


def test_stage_c_partial_resume(ready,tmp_path):
    from dataclasses import replace
    a,b,*_=ready
    out=tmp_path/"partial"
    c=replace(config(),raw_ppmi=True,neighbor_rule="mutual")
    r=run_stage_c(a,b,out,config=c,device="cpu",threads=1,batch_size=2)
    assert r["geometry"]["raw_ppmi"]["knn"]["algorithm"]=="sparse_tiled_products"
    assert r["wishart"]["raw_ppmi"]["recursive"]=={}
    assert r["geometry"]["b0p75_d2_a0p5"]["graphs"]["2"]["neighbor_rule"]=="mutual"
    checksum=sha(out/"geometry/b0p75_d2_a0p5/indices.npy")
    (out/"COMPLETED").unlink()
    shutil.rmtree(out/"analysis")
    result=run_stage_c(a,b,out,config=c,device="cpu",threads=1,batch_size=3,resume=True)
    assert result["population"]==r["population"]
    assert sha(out/"geometry/b0p75_d2_a0p5/indices.npy")==checksum


def test_stage_c_real_graph_tool(ready,tmp_path):
    python=os.environ.get("TEST_GRAPH_TOOL_PYTHON")
    if not python:
        pytest.skip("Mandatory graph-tool CI job sets TEST_GRAPH_TOOL_PYTHON")
    a,b,*_=ready
    out=tmp_path/"real"
    r=run_stage_c(a,b,out,config=config(True),device="cpu",threads=2,
                  graph_tool_command=[python],batch_size=3)
    assert set(r["sbm"])=={"text","b0p75_d2_a0p5_k2"}
    assert r["sbm"]["text"]["nested_best"]["directed"] is True
    assert r["sbm"]["b0p75_d2_a0p5_k2"]["nested_best"]["directed"] is False
    assert all(np.isfinite(v["delta_mdl_bits"]) for v in r["sbm"].values())
    assert verify_c(out)==r


def test_notebook_compiles_and_pins_code():
    p=Path(__file__).resolve().parents[1]/"notebooks/26_vector_hierarchy_colab.ipynb"
    if not p.exists():
        pytest.skip("Notebook published after code revision")
    nb=json.loads(p.read_text())
    assert nb["nbformat"]==4
    codes=["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
    for i,c in enumerate(codes):
        compile(c,f"cell-{i}","exec")
    import re
    assert re.search(r"CODE_REF = '[0-9a-f]{40}'",codes[0])
    assert "semmap_haken.vector_research.hierarchy_cli" in "\n".join(codes)
