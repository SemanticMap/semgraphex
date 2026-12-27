"""Actual Stage B artifacts plus a simulated CUDA-owner schedule in CPU CI."""
import shutil
import threading
import numpy as np
import pytest
pytest.importorskip("duckdb")

from test_text_joint_catalog import database,runs
from test_vector_stage_b import prepared,cfg
from semmap_haken.vector_research import svd_runner as runner
from semmap_haken.vector_research.svd import compute_svd as real_compute
from semmap_haken.vector_research.artifacts import sha


def test_pipeline_matches_serial_artifacts_and_resumes(prepared,tmp_path,monkeypatch):
    a,_=prepared
    config=cfg()
    serial=tmp_path/"serial"
    ref=runner.run_stage_b(a,serial,config=config,threads=1,device="cpu",pipeline="off")
    # Emulate GPU ownership on CPU for orchestration/IO only; do not claim
    # CUDA arithmetic. Use actual CPU factorization in the compute callback.
    original_plan=runner.runtime_plan
    owner=threading.get_ident()
    def plan(*args,**kwargs):
        v=original_plan(*args,**{**kwargs,"pipeline":"off"})
        v.update(pipeline_enabled=True,pipeline_reason=None,prep_threads=1,post_threads=1)
        return v
    def compute(*args,**kwargs):
        assert threading.get_ident()==owner
        return real_compute(*args,**kwargs)
    monkeypatch.setattr(runner,"runtime_plan",plan)
    monkeypatch.setattr(runner,"compute_svd",compute)
    out=tmp_path/"pipeline"
    drive=tmp_path/"drive-b"
    result=runner.run_stage_b(a,out,config=config,threads=1,device="cpu",drive_run_dir=drive)
    assert result["pipeline"]["enabled"]
    assert runner.verify_b(out)==result
    for key,v in result["variants"].items():
        assert v["available_ranks"]==ref["variants"][key]["available_ranks"]
        assert v["factor_audit"]["numerical_pass"]
        with np.load(out/"factors"/key/"svd_factors.npz") as p, np.load(serial/"factors"/key/"svd_factors.npz") as q:
            assert np.allclose(p["s"],q["s"])
            assert np.allclose((p["U"]*p["s"])@p["Vt"],(q["U"]*q["s"])@q["Vt"])
    checksum=sha(out/"factors/beta_0p75/svd_factors.npz")
    shutil.rmtree(out)
    assert runner.run_stage_b(a,out,config=config,threads=1,device="cpu",resume=True,
                              drive_run_dir=drive)==result
    assert sha(out/"factors/beta_0p75/svd_factors.npz")==checksum


def test_resource_plan_disables_pipeline_and_audit_with_memory_guard(monkeypatch):
    config=cfg()
    monkeypatch.setattr(runner,"_available_cpus",lambda:16)
    monkeypatch.setattr(runner,"_available_memory_bytes",lambda:64*2**30)
    monkeypatch.setattr(runner,"cuda_info",lambda:dict(available=True,free_bytes=16*2**30))
    monkeypatch.setattr(runner,"cuda_preflight",lambda dtype:{"mock":True})
    v=runner.runtime_plan((51787,51787),14277031,8997185,config,"auto","auto")
    assert v["pipeline_enabled"] and v["audit_policy"]=="auto"
    assert v["prep_threads"]+v["post_threads"]+1<=v["threads"]
    # Enough for solver, insufficient for extra FP64 resident audit.
    required=v["estimates"]
    available=int((required["estimated_gpu_bytes"]+required["estimated_gpu_audit_bytes"])/2/.70)
    monkeypatch.setattr(runner,"cuda_info",lambda:dict(available=True,free_bytes=available))
    v=runner.runtime_plan((51787,51787),14277031,8997185,config,"auto","cuda")
    assert v["backend"]=="cuda" and v["audit_policy"]=="cpu"
    with pytest.raises(MemoryError):
        runner.runtime_plan((51787,51787),14277031,8997185,config,"auto","cuda",audit_device="cuda")
    # CPU-only operation retains the original sequential path.
    v=runner.runtime_plan((100,100),100,100,config,"auto","cpu")
    assert not v["pipeline_enabled"] and v["audit_policy"]=="cpu"
