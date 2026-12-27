import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy import sparse
duckdb=pytest.importorskip("duckdb")

from test_text_joint_catalog import database,runs,make_run
from semmap_haken.text_corpus import Document
from semmap_haken.text_corpus_catalog import build_catalogue
from semmap_haken.vector_research.artifacts import sha,read_json
from semmap_haken.vector_research.config import CountConfig
from semmap_haken.vector_research.runner import run_stage_a
from semmap_haken.vector_research.svd_config import SVDConfig
from semmap_haken.vector_research.svd_input import prepare_a_input,verify_a_projection
from semmap_haken.vector_research.svd_runner import run_stage_b,verify_b,load_variant


def cfg():
    return SVDConfig(betas=(.75,1.),rank_max=3,primary_rank=1,ranks=(1,2,3),
                     oversampling=3,n_iter=2,dtype="float64",audit_sample=8,audit_queries=3)


@pytest.fixture
def prepared(runs,tmp_path):
    cat=tmp_path/"joint.duckdb"
    build_catalogue(runs,cat,threads=1)
    a=tmp_path/"stage-a"
    remote=tmp_path/"drive-a"
    run_stage_a(cat,a,config=CountConfig(fractions=(1.,0.,0.),min_count=1,window=2,max_lag=3),
                workers=1,device="cpu",chunk_pairs=2,drive_run_dir=remote)
    return a,remote


def test_stage_b_factor_grid_and_source_immutable(prepared,tmp_path):
    a,remote=prepared
    before=sha(a/"matrices/X_train.npz")
    original_manifest=sha(a/"manifest.json")
    out=tmp_path/"stage-b"
    remote_b=tmp_path/"drive-b"
    report=run_stage_b(a,out,config=cfg(),threads=2,device="cpu",drive_run_dir=remote_b)
    assert report["data_status"]=="prepared" and report["evidence_status"]=="not_tested"
    assert report["backend"]=="cpu"
    assert sha(a/"matrices/X_train.npz")==before
    assert sha(a/"manifest.json")==original_manifest
    assert sha(out/"input/vocabulary.parquet")==sha(a/"vocabulary/vocabulary.parquet")
    assert sha(out/"input/splits.parquet")==sha(a/"corpus/splits.parquet")
    for key,v in report["variants"].items():
        assert v["factor_audit"]["numerical_pass"]
        assert v["primary_embedding"]["primary_available"]
        assert v["grid_audit"]
        with np.load(out/"factors"/key/"svd_factors.npz",allow_pickle=False) as f:
            u,s,vt=f["U"],f["s"],f["Vt"]
        rank=min(2,len(s))
        emb=load_variant(out,v["beta"],rank,.5)
        assert np.allclose(emb["word_raw"]@emb["context_raw"].T,(u[:,:rank]*s[:rank])@vt[:rank])
    assert verify_b(out)==report
    assert run_stage_b(a,out,config=cfg(),threads=1,device="cpu",resume=True,
                       drive_run_dir=remote_b)==report
    shutil.rmtree(out)
    assert run_stage_b(a,out,config=cfg(),threads=1,device="cpu",resume=True,
                       drive_run_dir=remote_b)==report
    (out/"factors/beta_0p75/singular_values.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="Corrupt"):
        verify_b(out)


def test_minimal_stage_a_restore_and_partial_resume(prepared,tmp_path):
    a,remote=prepared
    old=verify_a_projection(a)
    shutil.rmtree(a)
    cache=tmp_path/"cache-a"
    projected,info=prepare_a_input(a,remote,cache)
    assert info==old
    assert not (projected/"tokens").exists()
    assert not (projected/"counts").exists()
    assert (projected/"matrices/X_train.npz").is_file()
    out=tmp_path/"partial-b"
    report=run_stage_b(a,out,stage_a_drive=remote,input_cache=cache,
                       config=cfg(),device="cpu",threads=1)
    checksum=sha(out/"factors/beta_0p75/svd_factors.npz")
    (out/"COMPLETED").unlink()
    shutil.rmtree(out/"embeddings/beta_0p75")
    new=run_stage_b(a,out,stage_a_drive=remote,input_cache=cache,
                    config=cfg(),device="cpu",threads=2,resume=True)
    assert sha(out/"factors/beta_0p75/svd_factors.npz")==checksum
    assert new["variants"]["beta_0p75"]["ranks_energy_fraction"]==report["variants"]["beta_0p75"]["ranks_energy_fraction"]
    with pytest.raises(ValueError,match="identity"):
        run_stage_b(a,out,stage_a_drive=remote,input_cache=cache,
                    config=SVDConfig(rank_max=2,primary_rank=1,ranks=(1,2)),
                    device="cpu",threads=1,resume=True)


def test_refuse_corrupt_stage_a_before_factorization(prepared,tmp_path):
    a,_=prepared
    (a/"matrices/X_train.npz").write_bytes(b"bad")
    out=tmp_path/"bad-b"
    with pytest.raises(ValueError,match="Corrupt"):
        run_stage_b(a,out,config=cfg(),device="cpu",threads=1)
    assert not out.exists()


def test_notebook_pinned_and_compiles():
    path=Path(__file__).resolve().parents[1]/"notebooks/25_vector_ppmi_svd_colab.ipynb"
    if not path.exists():
        pytest.skip("Notebook published in following commit")
    nb=json.loads(path.read_text())
    assert nb["nbformat"]==4
    codes=["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
    for i,code in enumerate(codes):
        compile(code,f"notebook-cell-{i}","exec")
    import re
    assert re.search(r"CODE_REF = '[0-9a-f]{40}'",codes[0])
    assert "semmap_haken.vector_research.svd_cli" in "\n".join(codes)
