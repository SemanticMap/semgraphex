"""Scheduling and numerical checks that do not require a physical GPU."""
from dataclasses import replace
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from scipy import sparse

from semmap_haken.vector_research.svd import (
    compute_svd, finish_svd, fit_svd, factor_audit, _assert_residual_parity,
    _cpu_mode_residuals, _cuda_residual_blocks)
from semmap_haken.vector_research.svd_config import SVDConfig
from semmap_haken.vector_research.svd_pipeline import run_pipeline,publish_stage
from semmap_haken.vector_research.artifacts import verify_stage


def tiny_config():
    return SVDConfig(betas=(.75,1.),rank_max=4,primary_rank=2,ranks=(1,2,4),
                     oversampling=3,n_iter=2,dtype="float64")


def test_deferred_audit_same_as_serial_and_resident_sample():
    rng=np.random.default_rng(42)
    a=rng.uniform(size=(25,19))
    a[a<.7]=0
    M=sparse.csr_matrix(a)
    c=tiny_config()
    u,s,v,meta=compute_svd(M,c,"cpu",threads=2)
    _,_,_,actual=finish_svd(M,u,s,v,meta,c,threads=2)
    _,_,_,ref=fit_svd(M,c,"cpu",threads=2)
    for k in ("left_residual","right_residual","relative_reconstruction_error",
              "max_mode_residual","orthogonality_u","orthogonality_v"):
        assert actual[k]==pytest.approx(ref[k],abs=1e-12)
    # Simulate the resident result using independent CPU metrics. This tests
    # handoff/gating, not execution on CUDA.
    resident=factor_audit(M,u,s,v,threads=1)
    resident["audit_backend"]="cuda_float64_resident_csr"
    fake=dict(meta,_resident_audit=resident,device="cuda",
              audit_selection=dict(selected="cuda"))
    _,_,_,audit=finish_svd(M,u,s,v,fake,c,threads=1)
    assert audit["audit_backend"]=="cuda_float64_resident_csr"
    assert audit["independent_cpu_sample"]["max_abs_difference"]<1e-10
    assert "_resident_audit" not in audit
    bad=dict(resident,per_mode_left_residual=[x+.1 for x in resident["per_mode_left_residual"]])
    with pytest.raises(ValueError,match="residual sample mismatch"):
        finish_svd(M,u,s,v,dict(fake,_resident_audit=bad),c,threads=1)
    with pytest.raises(ValueError,match="Nonfinite"):
        _assert_residual_parity((np.array([np.nan]),np.zeros(1)),(np.zeros(1),np.zeros(1)))


def test_pipeline_overlaps_prepare_and_previous_finish_on_one_owner():
    owner=threading.get_ident()
    prep_next=threading.Event()
    first_compute=threading.Event()
    post_first=threading.Event()
    next_compute=threading.Event()
    def prepare(i):
        assert threading.get_ident()!=owner
        if i==1:
            prep_next.set()
            assert first_compute.wait(3)
        return i
    def compute(i):
        assert threading.get_ident()==owner
        if i==0:
            assert prep_next.wait(3)
            first_compute.set()
        else:
            assert post_first.wait(3)
            next_compute.set()
        return i
    def finish(i):
        assert threading.get_ident()!=owner
        if i==0:
            post_first.set()
            assert next_compute.wait(3)
        return i*10
    result,stats=run_pipeline([0,1],prepare,compute,finish,True)
    assert result==[0,10]
    assert stats["enabled"] and stats["queue_capacity_per_cpu_stage"]==1
    assert stats["compute_cpu_overlap_seconds"]>0
    assert len(stats["trace"])==6


def test_pipeline_failure_joins_workers():
    active=threading.Event()
    stopped=threading.Event()
    def prepare(i):
        if i==1:
            active.set()
            time.sleep(.025)
            stopped.set()
        return i
    def fail(i):
        assert active.wait(3)
        raise ValueError("device failure")
    with pytest.raises(ValueError,match="device failure"):
        run_pipeline([0,1],prepare,fail,lambda i:i,True)
    assert stopped.is_set()


def test_stage_publication_waits_for_snapshot_lock(tmp_path):
    lock=threading.Lock()
    ready=threading.Event()
    published=threading.Event()
    target=tmp_path/"stage"
    def worker():
        with publish_stage(target,"id",lock) as (work,meta):
            (work/"x.txt").write_text("data")
            meta["value"]=1
            ready.set()
        published.set()
    with lock:
        t=threading.Thread(target=worker)
        t.start()
        assert ready.wait(3)
        assert not published.wait(.02)
        assert not target.exists()
    t.join(3)
    assert not t.is_alive() and published.is_set()
    assert verify_stage(target,"id")["metadata"]=={"value":1}


def test_torch_sparse_residual_arithmetic_when_installed():
    torch=pytest.importorskip("torch")
    a=np.array([[3.,0,1],[0,2,1],[1,1,0],[0,1,4]],dtype=np.float64)
    M=sparse.csr_matrix(a)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    A=torch.from_numpy(a).to_sparse_csr()
    AT=torch.from_numpy(a.T.copy()).to_sparse_csr()
    l,r,cross=_cuda_residual_blocks(torch,A,AT,torch.from_numpy(u.copy()),
                                   torch.from_numpy(s.copy()),torch.from_numpy(v.copy()),block=2)
    cpu=_cpu_mode_residuals(M,u,s,v)
    assert _assert_residual_parity(cpu,(l.sqrt().numpy()/s,r.sqrt().numpy()/s))<1e-10
    assert float(cross)==pytest.approx(float(s@s))


def test_real_cuda_resident_audit_parity_when_available():
    from semmap_haken.vector_research.counts import cuda_info
    if not cuda_info()["available"]:
        pytest.skip("CUDA hardware unavailable")
    rng=np.random.default_rng(123)
    a=rng.normal(size=(49,37)).astype(np.float32)
    a[np.abs(a)<1]=0
    M=sparse.csr_matrix(a)
    c=replace(tiny_config(),rank_max=12,primary_rank=4,ranks=(4,12),
              oversampling=37,dtype="float32")
    u,s,v,stats=fit_svd(M,c,"cuda",threads=2,audit_policy="cuda")
    assert stats["audit_backend"]=="cuda_float64_resident_csr"
    assert stats["numerical_pass"]
    assert stats["independent_cpu_sample"]["max_abs_difference"]<1e-8
    cpu=factor_audit(M,u,s,v,threads=2)
    for k in ("left_residual","right_residual","relative_reconstruction_error",
              "max_mode_residual","orthogonality_u","orthogonality_v"):
        assert stats[k]==pytest.approx(cpu[k],rel=2e-6,abs=1e-8)
    _,_,_,auto=fit_svd(M,c,"cuda",threads=2,audit_policy="auto")
    assert auto["audit_selection"]["selected"] in ("cpu","cuda")
