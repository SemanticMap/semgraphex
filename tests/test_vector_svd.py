"""Independent exact references for sparse PPMI and balanced SVD."""
import numpy as np
import pytest
from scipy import sparse

from semmap_haken.vector_research.svd_config import SVDConfig
from semmap_haken.vector_research.svd import (ppmi_csr,fit_svd,factor_audit,
    export_embedding,cuda_preflight,cuda_randomized)
from semmap_haken.vector_research.counts import cuda_info


def test_ppmi_matches_dense_reference_and_workers():
    # Rectangular, implicit zeros, empty row and column; fractional counts.
    a=np.array([[4.,0,0,1,0],[0,2,0,3,0],[0,0,0,0,0],[2,1,0,0,0]])
    X=sparse.csr_matrix(a)
    before=X.copy()
    for beta in (.75,1.):
        for shift in (1.,2.):
            r=a.sum(axis=1)
            q=a.sum(axis=0)**beta
            q/=q.sum()
            ref=np.zeros_like(a)
            i,j=np.nonzero(a)
            ref[i,j]=np.maximum(np.log(a[i,j]/(r[i]*q[j]))-np.log(shift),0)
            M,row,col,audit=ppmi_csr(X,beta,shift,"float64",workers=1,chunk_entries=2)
            parallel,*_=ppmi_csr(X,beta,shift,"float64",workers=3,chunk_entries=1)
            assert np.allclose(M.toarray(),ref,rtol=1e-13,atol=1e-13)
            assert (M!=parallel).nnz==0
            assert np.array_equal(row,(ref>0).any(axis=1))
            assert np.array_equal(col,(ref>0).any(axis=0))
            assert audit["frobenius_squared"]==pytest.approx((ref**2).sum())
    assert (X!=before).nnz==0


def test_invalid_empty_and_duplicate_counts():
    with pytest.raises(ValueError):
        ppmi_csr(np.eye(3))
    with pytest.raises(ValueError):
        ppmi_csr(sparse.csr_matrix([[1.,-1.],[0,2]]))
    with pytest.raises(ValueError):
        ppmi_csr(sparse.csr_matrix((2,2)))
    with pytest.raises(ValueError):
        ppmi_csr(sparse.csr_matrix([[np.nan,1],[1,1]]))
    X=sparse.coo_matrix(([1.,2.,3.,0.],([0,0,1,1],[0,0,1,0])),shape=(2,2))
    M,*_=ppmi_csr(X,1.,1.,"float64")
    assert np.allclose(M.toarray(),np.eye(2)*np.log(2))


def test_balanced_factorization_signed_indefinite_and_numerical_audit():
    # A symmetric nonnegative matrix need not be positive semidefinite.
    A=np.array([[0.,3,0,0],[3,0,1,0],[0,1,0,2],[0,0,2,0]],dtype=np.float64)
    M=sparse.csr_matrix(A)
    config=SVDConfig(betas=(1.,),rank_max=3,primary_rank=2,ranks=(1,2,3),
                     n_iter=2,oversampling=4,dtype="float64")
    U,s,Vt,a=fit_svd(M,config,"cpu",threads=2)
    assert a["numerical_pass"]
    assert np.allclose(s,np.linalg.svd(A,compute_uv=False)[:3],rtol=1e-11)
    approx=(U*s)@Vt
    assert a["relative_reconstruction_error"]==pytest.approx(
        np.linalg.norm(A-approx)/np.linalg.norm(A),abs=1e-10)
    for alpha in (0.,.5,1.):
        e=export_embedding(U,s,Vt,2,alpha,np.ones(4,bool),np.ones(4,bool))
        assert np.allclose(e["word_raw"]@e["context_raw"].T,(U[:,:2]*s[:2])@Vt[:2])
        assert np.allclose(np.linalg.norm(e["word_unit"],axis=1),1)
    # Do not silently drop sign information by identifying U and V.
    assert not np.allclose(U,Vt.T)


def test_rank_deficiency_and_invalid_geometry_mask():
    M=sparse.csr_matrix(np.array([[2,0,0],[0,0,0],[0,0,0]],dtype=np.float64))
    cfg=SVDConfig(rank_max=3,primary_rank=1,ranks=(1,2,3),betas=(1.,),dtype="float64")
    U,s,Vt,a=fit_svd(M,cfg,"cpu")
    assert len(s)==1 and a["discarded_numerical_modes"]==2
    for alpha in (0.,.5,1.):
        e=export_embedding(U,s,Vt,1,alpha,[True,False,False],[True,False,False])
        assert e["word_valid"].tolist()==[True,False,False]
        assert not e["word_unit"][1:].any()
    with pytest.raises(ValueError):
        export_embedding(U,s,Vt,2,.5,[True]*3,[True]*3)


def test_config_rejects_bad_grid():
    with pytest.raises(ValueError):
        SVDConfig(betas=(.75,.75))
    with pytest.raises(ValueError):
        SVDConfig(rank_max=20)
    with pytest.raises(ValueError):
        SVDConfig(shift=.5)


def test_cuda_real_sparse_factorization_when_available():
    if not cuda_info()["available"]:
        pytest.skip("CUDA hardware unavailable")
    cuda_preflight()
    rng=np.random.default_rng(42)
    a=rng.uniform(size=(48,37)).astype(np.float32)
    a[a<.8]=0
    M=sparse.csr_matrix(a)
    (u,s,v),runtime=cuda_randomized(M,12,37,2,42)
    ref=np.linalg.svd(a.astype(np.float64),compute_uv=False)[:12]
    assert np.allclose(s,ref,rtol=5e-5,atol=5e-6)
    audit=factor_audit(M,u,s,v)
    assert max(audit["left_residual"],audit["right_residual"])<1e-4
    assert runtime["device"]=="cuda" and runtime["peak_vram_allocated_bytes"]>0
