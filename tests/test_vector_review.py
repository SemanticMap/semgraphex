"""Numerical regression tests for Stage B correctness/performance review."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import sparse
from semmap_haken.vector_research.svd import (
    ppmi_csr, factor_audit, cpu_randomized, fit_svd, _ieee_matmul)
from semmap_haken.vector_research.svd_config import SVDConfig
from semmap_haken.vector_research.svd_geometry import (
    _gram_relative_error, _top_neighbors)


def test_ppmi_zero_is_valid_but_not_svd_signal():
    X = sparse.csr_matrix([[4.,0,0,1,0],[0,2,0,3,0],[0,0,0,0,0],[2,1,0,0,0]])
    for beta in (.75,1.):
        M, r, c, a = ppmi_csr(X,beta,2.,"float64",workers=3,chunk_entries=1)
        assert M.nnz==0 and a["signal_status"]=="no_positive_ppmi"
        assert not r.any() and not c.any() and a["frobenius_squared"]==0
        cfg=SVDConfig(rank_max=3,primary_rank=1,ranks=(1,3),dtype="float64")
        with pytest.raises(ValueError,match="positive-signal"):
            fit_svd(M,cfg,"cpu")


@pytest.mark.parametrize("workers",[1,2,4])
@pytest.mark.parametrize("chunk",[1,7,10000])
def test_ppmi_span_transform_matches_dense(workers,chunk):
    rng=np.random.default_rng(42)
    a=rng.integers(0,8,(70,60)).astype(np.float64)
    a[rng.uniform(size=a.shape)<.8]=0
    a[[0,1,15,28,69]]=0
    a[:,[3,59]]=0
    for beta in (.75,1.):
        for shift in (1.,2.,100.):
            X=sparse.csr_matrix(a)
            before=X.copy()
            M,r,c,meta=ppmi_csr(X,beta,shift,"float64",workers,chunk)
            q=a.sum(0)**beta;q/=q.sum()
            rows=a.sum(1);i,j=np.nonzero(a)
            ref=np.zeros_like(a)
            ref[i,j]=np.maximum(np.log(a[i,j])-np.log(rows[i])-np.log(q[j])-np.log(shift),0)
            assert np.allclose(M.toarray(),ref,rtol=2e-14,atol=2e-14)
            assert (X!=before).nnz==0
            assert np.array_equal(r,(ref>0).any(1))
            assert np.array_equal(c,(ref>0).any(0))


def test_residual_parallel_is_same_statistic():
    rng=np.random.default_rng(8)
    a=rng.normal(size=(120,90));a[np.abs(a)<1]=0
    M=sparse.csr_matrix(a)
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    k=24;u=u[:,:k];s=s[:k];vt=vt[:k]
    one=factor_audit(M,u,s,vt,threads=1,block=7)
    many=factor_audit(M,u,s,vt,threads=4,block=7)
    assert many["residual_workers"]==4
    for name in ("left_residual","right_residual","relative_reconstruction_error",
                 "orthogonality_u","orthogonality_v","max_mode_residual"):
        assert many[name]==pytest.approx(one[name],abs=1e-12,rel=1e-10)
    assert one["relative_reconstruction_error"]==pytest.approx(
        np.linalg.norm(a-(u*s)@vt)/np.linalg.norm(a),rel=1e-12)
    tiny=factor_audit(M,u,s,vt,threads=8,block=64,workspace_bytes=48*(120+90)*3)
    assert tiny["residual_block"]*tiny["residual_workers"]<=3
    with pytest.raises(MemoryError):
        factor_audit(M,u,s,vt,workspace_bytes=1)
    bad=M.copy();bad.data[0]=np.nan
    with pytest.raises(ValueError):
        factor_audit(bad,u,s,vt)


def test_cpu_sketch_is_bounded(monkeypatch):
    import semmap_haken.vector_research.svd as module
    actual=module.randomized_svd
    seen={}
    def spy(M,**kw):
        seen.update(kw)
        return actual(M,**kw)
    monkeypatch.setattr(module,"randomized_svd",spy)
    M=sparse.csr_matrix(np.diag([4.,3.,2.,1.]))
    u,s,vt=cpu_randomized(M,3,1000000,1,42,1)
    assert seen["n_oversamples"]==1
    assert np.allclose(s,[4,3,2])


def test_gram_identity_and_batched_neighbors():
    rng=np.random.default_rng(21)
    x=rng.normal(size=(100,7));y=rng.normal(size=(100,11))
    reference=np.linalg.norm(x@x.T-y@y.T)/np.linalg.norm(x@x.T)
    assert _gram_relative_error(x,y)==pytest.approx(reference,rel=1e-12)
    assert _gram_relative_error(x,x)==0
    q=np.arange(83)
    assert np.array_equal(_top_neighbors(x,q,5,query_batch=3),_top_neighbors(x,q,5,query_batch=1000))


def test_precision_context_restores_and_never_mixes_apis():
    state=SimpleNamespace(fp32_precision="tf32")
    fake=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=state)))
    with pytest.raises(RuntimeError):
        with _ieee_matmul(fake):
            assert state.fp32_precision=="ieee"
            raise RuntimeError("fixture failure")
    assert state.fp32_precision=="tf32"
    calls=[]
    fake=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=object())),
                         get_float32_matmul_precision=lambda:"high",
                         set_float32_matmul_precision=lambda x:calls.append(x))
    with _ieee_matmul(fake):
        pass
    assert calls==["highest","high"]
