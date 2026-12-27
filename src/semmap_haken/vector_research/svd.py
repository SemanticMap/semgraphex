"""Sparse PPMI and audited randomized SVD, CPU and actual CUDA CSR backends.

No dense vocabulary-by-vocabulary matrix, no explicit normal equations.
Randomized range finder on CUDA uses QR at every power step; a final thin
QR of A.T @ Q reduces the only dense SVD to a small square matrix.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from .svd_config import SVDConfig


def ppmi_csr(X, beta=0.75, shift=1.0, dtype="float32", workers=1, chunk_entries=500_000):
    if not sparse.issparse(X):
        raise ValueError("PPMI input must be sparse")
    if (not math.isfinite(beta) or not 0<beta<=1 or not math.isfinite(shift) or shift<1
            or dtype not in ("float32","float64") or workers<1 or chunk_entries<1):
        raise ValueError("Invalid PPMI configuration")
    X=X.tocsr(copy=False)
    if X.nnz and (not np.isfinite(X.data).all() or np.any(X.data<0)):
        raise ValueError("PPMI requires finite nonnegative counts")
    if not X.has_canonical_format or np.any(X.data==0):
        X=X.copy()
        X.sum_duplicates()
        X.eliminate_zeros()
        X.sort_indices()
    if not X.nnz or not np.isfinite(X.data).all() or np.any(X.data<=0):
        raise ValueError("Empty or invalid observed count matrix")
    r=np.asarray(X.sum(axis=1,dtype=np.float64)).ravel()
    c=np.asarray(X.sum(axis=0,dtype=np.float64)).ravel()
    if not np.isfinite(r).all() or not np.isfinite(c).all():
        raise ValueError("Invalid count margins")
    q=np.power(c,beta)
    total=q.sum(dtype=np.float64)
    if not np.isfinite(total) or total<=0:
        raise ValueError("Invalid context distribution")
    q/=total
    log_r=np.zeros_like(r); log_q=np.zeros_like(q)
    np.log(r,out=log_r,where=r>0)
    np.log(q,out=log_q,where=q>0)
    data=np.empty(X.nnz,dtype=dtype)
    def block(start):
        end=min(start+chunk_entries,X.nnz)
        # Work only on stored entries. searchsorted is correct with empty rows.
        rows=np.searchsorted(X.indptr[1:],np.arange(start,end,dtype=np.int64),side="right")
        j=X.indices[start:end]
        values=np.log(X.data[start:end].astype(np.float64))-log_r[rows]-log_q[j]-math.log(shift)
        data[start:end]=np.maximum(values,0)
    starts=range(0,X.nnz,chunk_entries)
    if workers==1:
        for i in starts:
            block(i)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(block,starts))
    M=sparse.csr_matrix((data,X.indices.copy(),X.indptr.copy()),shape=X.shape)
    M.eliminate_zeros()
    M.sort_indices()
    if not M.nnz or not np.isfinite(M.data).all() or np.any(M.data<=0):
        raise ValueError("PPMI has no positive finite entries")
    row_ok=np.diff(M.indptr)>0
    col_ok=np.bincount(M.indices,minlength=M.shape[1])>0
    norm2=frobenius_squared(M)
    return M, row_ok, col_ok, dict(beta=float(beta),shift=float(shift),shape=list(M.shape),
            input_nnz=int(X.nnz),nnz=int(M.nnz),density=float(M.nnz/(M.shape[0]*M.shape[1])),
            zero_rows=int((~row_ok).sum()),zero_cols=int((~col_ok).sum()),
            retained_positive_fraction=float(M.nnz/X.nnz),frobenius_squared=norm2,
            dtype=str(M.dtype),workers=int(workers))


def frobenius_squared(M, block=1_000_000):
    total=0.
    for i in range(0,M.nnz,block):
        x=M.data[i:i+block].astype(np.float64,copy=False)
        total+=float(x@x)
    return total


def _canonicalize(U,s,Vt):
    order=np.argsort(-s,kind="stable")
    U,s,Vt=U[:,order],s[order],Vt[order]
    # Deterministic sign convention; repeated singular subspaces still rotate.
    pivots=np.argmax(np.abs(U),axis=0)
    signs=np.where(U[pivots,np.arange(len(s))]<0,-1.,1.).astype(U.dtype)
    return U*signs,s,Vt*signs[:,None]


def cpu_randomized(M, rank, oversampling, n_iter, seed, threads):
    with threadpool_limits(limits=threads):
        U,s,Vt=randomized_svd(M,n_components=rank,n_oversamples=oversampling,
                             n_iter=n_iter,power_iteration_normalizer="QR",
                             random_state=seed,transpose=False,flip_sign=False)
    return _canonicalize(U,s,Vt)


def cuda_randomized(M, rank, oversampling, n_iter, seed):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA SVD requested but no accelerator is available")
    if not sparse.isspmatrix_csr(M):
        raise ValueError("CUDA SVD requires CSR")
    m,n=M.shape
    ell=min(rank+oversampling,m,n)
    dtype=torch.float32 if M.dtype==np.float32 else torch.float64
    device=torch.device("cuda")
    def tensor_csr(a):
        return torch.sparse_csr_tensor(
            torch.from_numpy(a.indptr.astype(np.int64,copy=False)).to(device),
            torch.from_numpy(a.indices.astype(np.int64,copy=False)).to(device),
            torch.from_numpy(a.data).to(device),size=a.shape,dtype=dtype,device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    old_precision=torch.get_float32_matmul_precision()
    old_tf32=torch.backends.cuda.matmul.allow_tf32
    # Disable TF32 for a reproducible float32 arithmetic contract.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        with torch.no_grad():
            A=tensor_csr(M)
            AT=tensor_csr(M.T.tocsr())
            rng=torch.Generator(device=device)
            rng.manual_seed(int(seed))
            omega=torch.randn((n,ell),generator=rng,dtype=dtype,device=device)
            def qr(x):
                return torch.linalg.qr(x,mode="reduced").Q
            Q=qr(torch.sparse.mm(A,omega))
            del omega
            for _ in range(n_iter):
                Z=qr(torch.sparse.mm(AT,Q))
                Q=qr(torch.sparse.mm(A,Z))
                del Z
            # B^T = A^T Q = Z R; SVD(B) follows from SVD(R^T).
            Z,R=torch.linalg.qr(torch.sparse.mm(AT,Q),mode="reduced")
            u,s,vh=torch.linalg.svd(R.T,full_matrices=False)
            U=Q@u[:,:rank]
            Vt=vh[:rank,:]@Z.T
            s=s[:rank]
            result=(U.cpu().numpy(),s.cpu().numpy(),Vt.cpu().numpy())
            torch.cuda.synchronize()
            stats=dict(device="cuda",algorithm="torch_csr_randomized_qr",
                       gpu_name=torch.cuda.get_device_name(),
                       torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                       peak_vram_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                       peak_vram_reserved_bytes=int(torch.cuda.max_memory_reserved()))
            del A,AT,Q,Z,R,u,s,vh,U,Vt
        return _canonicalize(*result),stats
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32=old_tf32


def cuda_preflight(dtype="float32"):
    """Real sparse products + QR/SVD + independent exact CPU reference."""
    fixture=np.array([[4,0,1,0],[0,2,0,1],[1,0,3,0],[0,1,0,2],[1,1,0,0]],dtype=dtype)
    M=sparse.csr_matrix(fixture)
    (u,s,v),stats=cuda_randomized(M,3,2,2,42)
    ref=np.linalg.svd(fixture.astype(np.float64),compute_uv=False)[:3]
    if not np.allclose(s,ref,rtol=2e-5,atol=2e-6):
        raise RuntimeError("CUDA sparse SVD preflight differs from exact CPU singular values")
    audit=factor_audit(M,u,s,v,threads=1)
    if max(audit["left_residual"],audit["right_residual"])>2e-5:
        raise RuntimeError("CUDA sparse SVD preflight residual failed")
    return stats


def factor_audit(M,U,s,Vt,threads=1,block=32):
    """Exact sparse Frobenius cross term and triplet residuals, not dense reconstruction."""
    k=len(s)
    if (k<1 or U.shape!=(M.shape[0],k) or Vt.shape!=(k,M.shape[1])
            or not np.isfinite(U).all() or not np.isfinite(Vt).all()
            or not np.isfinite(s).all() or np.any(s<=0) or np.any(s[:-1]<s[1:])):
        raise ValueError("Invalid SVD factors")
    if block<1:
        raise ValueError("Invalid audit block")
    with threadpool_limits(limits=threads):
        # Accumulate Gram matrices in float64, without a dense copy of all M.
        gu=np.zeros((k,k),dtype=np.float64)
        gv=np.zeros((k,k),dtype=np.float64)
        for i in range(0,U.shape[0],4096):
            a=U[i:i+4096].astype(np.float64)
            gu+=a.T@a
        for i in range(0,Vt.shape[1],4096):
            a=Vt[:,i:i+4096].astype(np.float64)
            gv+=a@a.T
        Md=M.astype(np.float64,copy=False)
        MT=Md.T.tocsr()
        norm2=frobenius_squared(Md)
        s64=s.astype(np.float64)
        power=float(s64@s64)
        cross=0.; left2=0.; right2=0.; worst=0.
        per_left=[];per_right=[]
        for start in range(0,k,block):
            end=min(start+block,k)
            u=U[:,start:end].astype(np.float64)
            v=Vt[start:end].T.astype(np.float64)
            sig=s64[start:end]
            mv=Md@v
            mtu=MT@u
            cross+=float(np.sum(sig*np.einsum("ij,ij->j",u,mv)))
            l=np.sum((mv-u*sig)**2,axis=0)
            r=np.sum((mtu-v*sig)**2,axis=0)
            left2+=float(l.sum());right2+=float(r.sum())
            per_left.extend((np.sqrt(l)/sig).tolist())
            per_right.extend((np.sqrt(r)/sig).tolist())
        # ||U diag(s) Vt||_F^2 uses Gram matrices, even if not perfectly orthogonal.
        approximation2=float(np.sum((s64[:,None]*s64[None,:])*gu*gv))
        error2=norm2+approximation2-2*cross
        if error2 < -1e-8*norm2:
            raise ValueError("Invalid reconstruction norm")
        mass=s64/s64.sum()
        return dict(rank=k,orthogonality_u=float(np.linalg.norm(gu-np.eye(k))/np.sqrt(k)),
                    orthogonality_v=float(np.linalg.norm(gv-np.eye(k))/np.sqrt(k)),
                    left_residual=math.sqrt(left2/power),right_residual=math.sqrt(right2/power),
                    max_mode_residual=max(per_left+per_right),
                    per_mode_left_residual=per_left,per_mode_right_residual=per_right,
                    frobenius_squared=norm2,retained_singular_energy_fraction=power/norm2,
                    relative_reconstruction_error=math.sqrt(max(0.,error2)/norm2),
                    estimated_stable_rank=norm2/(s64[0]**2),
                    retained_spectrum_effective_rank=float(np.exp(-np.sum(mass*np.log(mass)))))


def fit_svd(M,config:SVDConfig,backend,threads=1):
    if not sparse.isspmatrix_csr(M) or not M.nnz or M.dtype!=np.dtype(config.dtype):
        raise ValueError("SVD expects nonempty configured CSR")
    rank=min(config.rank_max,*M.shape)
    started=time.monotonic()
    if backend=="cuda":
        (U,s,Vt),runtime=cuda_randomized(M,rank,config.oversampling,config.n_iter,config.seed)
    elif backend=="cpu":
        U,s,Vt=cpu_randomized(M,rank,config.oversampling,config.n_iter,config.seed,threads)
        runtime=dict(device="cpu",algorithm="sklearn_randomized_svd_qr",threads=int(threads))
    else:
        raise ValueError("Unknown frozen SVD backend")
    fit_seconds=time.monotonic()-started
    if not np.isfinite(s).all() or s[0]<=0:
        raise ValueError("No positive finite singular spectrum")
    # Relative numerical threshold is an explicit pilot choice, not proof of rank.
    good=s>s[0]*config.rank_rtol
    U,s,Vt=U[:,good],s[good],Vt[good,:]
    if not len(s):
        raise ValueError("All singular values were numerically discarded")
    audit_started=time.monotonic()
    a=factor_audit(M,U,s,Vt,threads)
    a.update(runtime,requested_rank=config.rank_max,computed_rank=rank,
             discarded_numerical_modes=int(rank-len(s)),rank_rtol=config.rank_rtol,
             fit_seconds=fit_seconds,audit_seconds=time.monotonic()-audit_started)
    a["numerical_pass"]=bool(max(a["orthogonality_u"],a["orthogonality_v"])<=config.orthogonality_tol
                             and max(a["left_residual"],a["right_residual"])<=config.residual_tol
                             and a["max_mode_residual"]<=config.mode_residual_tol)
    return U,s,Vt,a


def export_embedding(U,s,Vt,rank,alpha,row_supported,col_supported):
    if type(rank) is not int or not 1<=rank<=len(s) or not 0<=alpha<=1:
        raise ValueError("Unavailable embedding rank or invalid alpha")
    W=U[:,:rank]*(s[:rank]**alpha)
    C=Vt[:rank].T*(s[:rank]**(1-alpha))
    def normalize(x,support):
        support=np.asarray(support,dtype=bool)
        if support.shape!=(x.shape[0],) or not np.isfinite(x).all():
            raise ValueError("Invalid embedding support or factors")
        norm=np.linalg.norm(x.astype(np.float64),axis=1)
        valid=support & (norm>0)
        # Preserve raw factors for reconstruction, but mask unusable rows in
        # normalized geometry. No fabricated zero vectors used as neighbors.
        unit=np.zeros_like(x)
        unit[valid]=x[valid]/norm[valid,None]
        return unit,valid,norm
    wu,wm,wn=normalize(W,row_supported)
    cu,cm,cn=normalize(C,col_supported)
    return dict(word_raw=W,word_unit=wu,context_raw=C,context_unit=cu,
                word_valid=wm,context_valid=cm,word_norm=wn,context_norm=cn)
