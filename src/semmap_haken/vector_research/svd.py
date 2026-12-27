"""Sparse PPMI and audited randomized SVD, CPU and CUDA CSR backends.

No dense vocabulary-square matrix or explicit normal equations. CPU audits
use shared read-only CSR and bounded residual workers, not copied processes.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
    if (not math.isfinite(beta) or not 0 < beta <= 1 or not math.isfinite(shift) or shift < 1
            or dtype not in ("float32", "float64") or type(workers) is not int or workers < 1
            or type(chunk_entries) is not int or chunk_entries < 1):
        raise ValueError("Invalid PPMI configuration")
    X = sparse.csr_matrix(X, copy=False)
    if X.nnz and (not np.isfinite(X.data).all() or np.any(X.data < 0)):
        raise ValueError("PPMI requires finite nonnegative counts")
    if not X.has_canonical_format or np.any(X.data == 0):
        # Avoid integer overflow while summing duplicate count entries.
        X = X.astype(np.float64, copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
        X.sort_indices()
    if not X.nnz or not np.isfinite(X.data).all() or np.any(X.data <= 0):
        raise ValueError("Empty or invalid observed count matrix")
    r = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
    c = np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
    if not np.isfinite(r).all() or not np.isfinite(c).all():
        raise ValueError("Invalid count margins")
    q = np.power(c, beta)
    total = q.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid context distribution")
    q /= total
    log_r = np.zeros_like(r)
    log_q = np.zeros_like(q)
    np.log(r, out=log_r, where=r > 0)
    np.log(q, out=log_q, where=q > 0)
    data = np.empty(X.nnz, dtype=dtype)
    log_shift = math.log(shift)

    def block(start):
        end = min(start + chunk_entries, X.nnz)
        # Two searches per block, not one search for every nonzero. Empty
        # rows and split rows at a chunk boundary are handled by clipped spans.
        lo = int(np.searchsorted(X.indptr, start, side="right") - 1)
        hi = int(np.searchsorted(X.indptr, end - 1, side="right") - 1)
        lengths = np.diff(np.clip(X.indptr[lo:hi + 2], start, end))
        row_logs = np.repeat(log_r[lo:hi + 1], lengths)
        values = np.log(X.data[start:end].astype(np.float64))
        values -= row_logs
        values -= log_q[X.indices[start:end]]
        values -= log_shift
        np.maximum(values, 0, out=values)
        data[start:end] = values

    starts = range(0, X.nnz, chunk_entries)
    actual_workers = min(workers, len(starts))
    if actual_workers == 1:
        for i in starts:
            block(i)
    else:
        # NumPy loops release the GIL; processes would copy the large CSR.
        # Static worker strides also bound the number of submitted futures.
        def stride(worker):
            for i in range(worker * chunk_entries, X.nnz, actual_workers * chunk_entries):
                block(i)
        with ThreadPoolExecutor(max_workers=actual_workers) as pool:
            list(pool.map(stride, range(actual_workers)))
    M = sparse.csr_matrix((data, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    M.eliminate_zeros()
    M.sort_indices()
    if not np.isfinite(M.data).all() or np.any(M.data <= 0):
        raise ValueError("PPMI contains invalid finite-positive entries")
    # A shift may remove every association. This is a legitimate transform,
    # not a corrupt matrix. The runner must record no_positive_ppmi, not fit SVD.
    row_ok = np.diff(M.indptr) > 0
    col_ok = np.bincount(M.indices, minlength=M.shape[1]) > 0
    return M, row_ok, col_ok, dict(
        beta=float(beta), shift=float(shift), shape=list(M.shape),
        input_nnz=int(X.nnz), nnz=int(M.nnz), density=float(M.nnz / (M.shape[0] * M.shape[1])),
        zero_rows=int((~row_ok).sum()), zero_cols=int((~col_ok).sum()),
        retained_positive_fraction=float(M.nnz / X.nnz), frobenius_squared=frobenius_squared(M),
        dtype=str(M.dtype), workers=int(actual_workers),
        signal_status="positive" if M.nnz else "no_positive_ppmi")


def frobenius_squared(M, block=1_000_000):
    total = 0.
    for i in range(0, M.nnz, block):
        x = M.data[i:i + block].astype(np.float64, copy=False)
        total += float(np.einsum("i,i->", x, x))
    return total


def _canonicalize(U, s, Vt):
    order = np.argsort(-s, kind="stable")
    U, s, Vt = U[:, order], s[order], Vt[order]
    pivots = np.argmax(np.abs(U), axis=0)
    signs = np.where(U[pivots, np.arange(len(s))] < 0, -1., 1.).astype(U.dtype)
    return U * signs, s, Vt * signs[:, None]


def cpu_randomized(M, rank, oversampling, n_iter, seed, threads):
    if not 1 <= rank <= min(M.shape) or threads < 1 or oversampling < 0:
        raise ValueError("Invalid randomized SVD dimensions/resources")
    # sklearn otherwise allocates n_features * (rank + oversampling), even
    # when the preflight estimated min(rank + oversampling, min(shape)).
    extra = max(0, min(rank + oversampling, *M.shape) - rank)
    with threadpool_limits(limits=threads):
        U, s, Vt = randomized_svd(M, n_components=rank, n_oversamples=extra,
                                 n_iter=n_iter, power_iteration_normalizer="QR",
                                 random_state=seed, transpose=False, flip_sign=False)
    return _canonicalize(U, s, Vt)


@contextmanager
def _ieee_matmul(torch):
    """Use one precision API at a time; always restore the caller's setting."""
    backend = torch.backends.cuda.matmul
    if hasattr(backend, "fp32_precision"):
        old = backend.fp32_precision
        backend.fp32_precision = "ieee"
        try:
            yield
        finally:
            backend.fp32_precision = old
    else:
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(old)


def cuda_randomized(M, rank, oversampling, n_iter, seed, *, rank_rtol=None, audit_policy=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA SVD requested but no accelerator is available")
    if (not sparse.isspmatrix_csr(M) or M.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not 1 <= rank <= min(M.shape) or oversampling < 0 or n_iter < 0):
        raise ValueError("CUDA SVD requires floating CSR and valid dimensions")
    m, n = M.shape
    ell = min(rank + oversampling, m, n)
    dtype = torch.float32 if M.dtype == np.float32 else torch.float64
    device = torch.device("cuda")
    def tensor_csr(a):
        return torch.sparse_csr_tensor(
            torch.from_numpy(a.indptr.astype(np.int64, copy=False)).to(device),
            torch.from_numpy(a.indices.astype(np.int64, copy=False)).to(device),
            torch.from_numpy(a.data).to(device), size=a.shape, dtype=dtype, device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    phases = []
    def mark():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        phases.append(e)
    with _ieee_matmul(torch), torch.no_grad():
        mark()
        A = tensor_csr(M)
        AT = tensor_csr(M.T.tocsr())
        mark()
        rng = torch.Generator(device=device)
        rng.manual_seed(int(seed))
        omega = torch.randn((n, ell), generator=rng, dtype=dtype, device=device)
        def qr(x):
            return torch.linalg.qr(x, mode="reduced").Q
        Q = qr(torch.sparse.mm(A, omega))
        del omega
        for _ in range(n_iter):
            Z = qr(torch.sparse.mm(AT, Q))
            Q = qr(torch.sparse.mm(A, Z))
            del Z
        mark()
        Z, R = torch.linalg.qr(torch.sparse.mm(AT, Q), mode="reduced")
        u, s, vh = torch.linalg.svd(R.T, full_matrices=False)
        U = Q @ u[:, :rank]
        Vt = vh[:rank, :] @ Z.T
        s = s[:rank]
        # Release range-finder workspace before allocating FP64 audit buffers.
        del Q, Z, R, u, vh
        mark()
        resident = None
        audit_selection = None
        audit_wall = 0.
        if rank_rtol is not None:
            if not bool(torch.isfinite(s).all()) or float(s[0]) <= 0:
                raise ValueError("No positive finite singular spectrum")
            keep = int((s > s[0]*rank_rtol).sum().item())
            if not keep:
                raise ValueError("All singular values were numerically discarded")
            U, s, Vt = U[:, :keep], s[:keep], Vt[:keep, :]
        if audit_policy is not None:
            started_audit = time.monotonic()
            resident, audit_selection = _resident_audit(
                torch, M, A, AT, U, s, Vt, audit_policy)
            audit_wall = time.monotonic()-started_audit
        mark()
        result = (U.cpu().numpy(), s.cpu().numpy(), Vt.cpu().numpy())
        mark()
        torch.cuda.synchronize()
        stats = dict(device="cuda", algorithm="torch_csr_randomized_qr",
                     gpu_name=torch.cuda.get_device_name(), sketch_width=ell,
                     torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                     peak_vram_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                     peak_vram_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                     gpu_stream_phase_seconds={name: phases[i].elapsed_time(phases[i+1]) / 1000.
                         for i, name in enumerate(("upload", "range_finder", "reduced_svd", "resident_audit", "export"))},
                     resident_audit_wall_seconds=audit_wall,
                     audit_selection=audit_selection, _resident_audit=resident)
    return _canonicalize(*result), stats


def cuda_preflight(dtype="float32"):
    fixture = np.array([[4, 0, 1, 0], [0, 2, 0, 1], [1, 0, 3, 0], [0, 1, 0, 2], [1, 1, 0, 0]], dtype=dtype)
    M = sparse.csr_matrix(fixture)
    (u, s, v), stats = cuda_randomized(M, 3, 2, 2, 42)
    ref = np.linalg.svd(fixture.astype(np.float64), compute_uv=False)[:3]
    if not np.allclose(s, ref, rtol=2e-5, atol=2e-6):
        raise RuntimeError("CUDA sparse SVD preflight differs from exact CPU singular values")
    audit = factor_audit(M, u, s, v, threads=1)
    if max(audit["left_residual"], audit["right_residual"]) > 2e-5:
        raise RuntimeError("CUDA sparse SVD preflight residual failed")
    return stats


def factor_audit(M, U, s, Vt, threads=1, block=64, workspace_bytes=512*2**20):
    """Float64 audit: shared immutable CSR, deterministic bounded parallel blocks.

    BLAS parallelism serves the small Gram matrices; sparse residual workers
    use one BLAS thread each. workspace_bytes bounds dense residual temporaries,
    excluding shared CSR/factors/Grams (accounted for by runtime preflight).
    """
    k = len(s)
    if (k < 1 or not sparse.issparse(M) or U.shape != (M.shape[0], k) or Vt.shape != (k, M.shape[1])
            or not np.isfinite(U).all() or not np.isfinite(Vt).all() or not np.isfinite(s).all()
            or np.any(s <= 0) or np.any(s[:-1] < s[1:]) or not np.isfinite(M.data).all()):
        raise ValueError("Invalid SVD factors/matrix")
    if any(type(x) is not int or x < 1 for x in (threads, block, workspace_bytes)):
        raise ValueError("Invalid audit resources")
    m, n = M.shape
    bytes_per_col = max(1, 48 * (m + n))
    if workspace_bytes < bytes_per_col:
        raise MemoryError("Insufficient residual workspace for one column")
    wanted = min(threads, (k + block - 1) // block, max(1, workspace_bytes // bytes_per_col))
    block = min(block, k, max(1, workspace_bytes // (bytes_per_col * wanted)))
    workers = min(wanted, (k + block - 1) // block)
    with threadpool_limits(limits=threads):
        gu = np.zeros((k, k), dtype=np.float64)
        gv = np.zeros((k, k), dtype=np.float64)
        for i in range(0, m, 4096):
            a = U[i:i+4096].astype(np.float64)
            gu += a.T @ a
        for i in range(0, n, 4096):
            a = Vt[:, i:i+4096].astype(np.float64)
            gv += a @ a.T
        Md = sparse.csr_matrix(M, dtype=np.float64)
        MT = Md.T.tocsr()
        norm2 = frobenius_squared(Md)
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError("Audit matrix norm must be positive and finite")
    s64 = s.astype(np.float64)
    power = float(s64 @ s64)
    def residual(start):
        end = min(start+block, k)
        u = U[:, start:end].astype(np.float64)
        v = Vt[start:end].T.astype(np.float64)
        sig = s64[start:end]
        mv = Md @ v
        mtu = MT @ u
        cross = float(np.sum(sig * np.einsum("ij,ij->j", u, mv)))
        mv -= u * sig
        mtu -= v * sig
        l = np.einsum("ij,ij->j", mv, mv)
        r = np.einsum("ij,ij->j", mtu, mtu)
        return cross, l, r
    with threadpool_limits(limits=1):
        starts = list(range(0, k, block))
        if workers == 1:
            parts = [residual(start) for start in starts]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(residual, starts))
    cross = math.fsum(p[0] for p in parts)
    l = np.concatenate([p[1] for p in parts])
    r = np.concatenate([p[2] for p in parts])
    return _audit_metrics(s64, gu, gv, norm2, cross, l, r,
                          dict(audit_backend="cpu_float64_parallel_csr",
                               residual_workers=workers, residual_block=block,
                               residual_workspace_budget_bytes=workspace_bytes))


def _audit_metrics(s64, gu, gv, norm2, cross, l, r, runtime):
    """Common FP64 diagnostics for either device; no dense reconstruction."""
    k=len(s64)
    power=float(s64 @ s64)
    if not math.isfinite(norm2) or norm2<=0 or not math.isfinite(power) or power<=0:
        raise ValueError("Invalid audit matrix/singular norm")
    per_left = np.sqrt(l) / s64
    per_right = np.sqrt(r) / s64
    approximation2 = float(np.sum((s64[:, None] * s64[None, :]) * gu * gv))
    error2 = norm2 + approximation2 - 2*cross
    if error2 < -1e-8*norm2:
        raise ValueError("Invalid reconstruction norm")
    mass = s64/s64.sum()
    result = dict(rank=k, orthogonality_u=float(np.linalg.norm(gu-np.eye(k))/np.sqrt(k)),
                  orthogonality_v=float(np.linalg.norm(gv-np.eye(k))/np.sqrt(k)),
                  left_residual=math.sqrt(float(l.sum())/power), right_residual=math.sqrt(float(r.sum())/power),
                  max_mode_residual=float(max(per_left.max(), per_right.max())),
                  per_mode_left_residual=per_left.tolist(), per_mode_right_residual=per_right.tolist(),
                  frobenius_squared=norm2, retained_singular_energy_fraction=power/norm2,
                  relative_reconstruction_error=math.sqrt(max(0., error2)/norm2),
                  estimated_stable_rank=norm2/(s64[0]**2),
                  retained_spectrum_effective_rank=float(np.exp(-np.sum(mass*np.log(mass)))),
                  **runtime)
    scalars = [v for v in result.values() if isinstance(v, (int, float))]
    if not all(math.isfinite(v) for v in scalars) or not np.isfinite(per_left).all() or not np.isfinite(per_right).all():
        raise ValueError("Nonfinite numerical audit; gate cannot pass")
    return result


def _sample_mode_ids(k, limit=8):
    return np.unique(np.linspace(0,k-1,min(k,limit),dtype=np.int64))


def _cpu_mode_residuals(M,U,s,Vt):
    """Independent FP64 sparse products for a small subset of actual modes."""
    Md=sparse.csr_matrix(M,dtype=np.float64)
    MT=Md.T.tocsr()
    u=np.ascontiguousarray(U,dtype=np.float64)
    v=np.ascontiguousarray(Vt.T,dtype=np.float64)
    sig=np.asarray(s,dtype=np.float64)
    mv=Md@v-u*sig
    mtu=MT@u-v*sig
    return (np.sqrt(np.einsum("ij,ij->j",mv,mv))/sig,
            np.sqrt(np.einsum("ij,ij->j",mtu,mtu))/sig)


def _assert_residual_parity(cpu, gpu):
    # Absolute tolerance handles nearly zero residuals; FP64 accumulation on
    # identical exported factors must not materially change the gate.
    if not all(np.isfinite(x).all() for x in (*cpu,*gpu)):
        raise ValueError("Nonfinite CPU/CUDA audit sample")
    if not all(np.allclose(x,y,rtol=2e-6,atol=1e-8) for x,y in zip(cpu,gpu)):
        raise ValueError("Independent CPU/CUDA FP64 residual sample mismatch")
    return float(max(np.max(np.abs(x-y)) for x,y in zip(cpu,gpu)))


def _cuda_residual_blocks(torch,A,AT,U,s,Vt,block=64):
    left=[];right=[];cross=[]
    for start in range(0,len(s),block):
        end=min(start+block,len(s))
        u=U[:,start:end].contiguous()
        v=Vt[start:end].T.contiguous()
        sig=s[start:end]
        mv=torch.sparse.mm(A,v)
        mtu=torch.sparse.mm(AT,u)
        cross.append(torch.sum(sig*torch.sum(u*mv,dim=0)))
        mv.sub_(u*sig)
        mtu.sub_(v*sig)
        left.append(torch.sum(mv.square(),dim=0))
        right.append(torch.sum(mtu.square(),dim=0))
    return torch.cat(left),torch.cat(right),torch.stack(cross).sum()


def _resident_audit(torch,M,A,AT,U,s,Vt,policy):
    """Audit while CSR and factors remain resident on the sole CUDA owner.

    Auto compares wall time for the same selected modes (including FP64
    preparation and sample transfer). It is a conservative calibration, not
    a measured full-run speedup. FP64 discrepancy is never a fallback reason.
    """
    if policy not in ("cpu","cuda","auto"):
        raise ValueError("Invalid residual audit policy")
    selection=dict(requested=policy,selected="cpu",sample_modes=[])
    if policy=="cpu":
        selection["reason"]="explicit CPU audit"
        return None,selection
    ids=_sample_mode_ids(len(s),limit=16)
    selection["sample_modes"]=ids.tolist()
    try:
        torch.cuda.synchronize()
        started=time.monotonic()
        ad=A.to(dtype=torch.float64)
        at=AT.to(dtype=torch.float64)
        ud=U.to(dtype=torch.float64)
        sd=s.to(dtype=torch.float64)
        vd=Vt.to(dtype=torch.float64)
        if policy=="auto":
            ix=torch.as_tensor(ids,device=s.device,dtype=torch.long)
            us=ud.index_select(1,ix)
            ss=sd.index_select(0,ix)
            vs=vd.index_select(0,ix)
            l,r,_=_cuda_residual_blocks(torch,ad,at,us,ss,vs)
            gpu_sample=((l.sqrt()/ss).cpu().numpy(),(r.sqrt()/ss).cpu().numpy())
            # Copy only sampled thin factors, not the full factorization.
            host=(us.cpu().numpy(),ss.cpu().numpy(),vs.cpu().numpy())
            torch.cuda.synchronize()
            gpu_seconds=time.monotonic()-started
            t=time.monotonic()
            cpu_sample=_cpu_mode_residuals(M,*host)
            cpu_seconds=time.monotonic()-t
            selection.update(gpu_sample_seconds=gpu_seconds,cpu_sample_seconds=cpu_seconds,
                             sample_max_abs_difference=_assert_residual_parity(cpu_sample,gpu_sample),
                             decision_rule="CUDA if measured sample wall time < CPU; includes preparation")
            del us,ss,vs,host,l,r
            if gpu_seconds>=cpu_seconds:
                selection["reason"]="measured sample favors CPU"
                return None,selection
        # Same exact (up to FP64 rounding) audit as the CPU reference.
        # Gram matrices are k x k, not vocabulary-square.
        l,r,cross=_cuda_residual_blocks(torch,ad,at,ud,sd,vd)
        gu=ud.T@ud
        gv=vd@vd.T
        norm2=0.
        # Bounded norm accumulation on device; no dense A or A^T A.
        vals=ad.values()
        norm=torch.zeros((),dtype=torch.float64,device=s.device)
        for start in range(0,vals.numel(),1_000_000):
            norm=norm+torch.sum(vals[start:start+1_000_000].square())
        norm2=float(norm.item())
        audit=_audit_metrics(sd.cpu().numpy(),gu.cpu().numpy(),gv.cpu().numpy(),
                            norm2,float(cross.item()),l.cpu().numpy(),r.cpu().numpy(),
                            dict(audit_backend="cuda_float64_resident_csr",
                                 residual_workers=1,residual_block=64))
        torch.cuda.synchronize()
        selection["selected"]="cuda"
        selection["reason"]="explicit CUDA audit" if policy=="cuda" else "measured sample favors CUDA"
        return audit,selection
    except (RuntimeError,NotImplementedError) as exc:
        # Only known resource/unsupported-kernel failures may select CPU.
        # Unknown CUDA failures (e.g. illegal address/device assertion) and
        # numerical disagreements fail closed; do not keep a poisoned context.
        message=str(exc).lower()
        recoverable=(isinstance(exc,(torch.cuda.OutOfMemoryError,NotImplementedError))
                     or any(x in message for x in ("out of memory","not supported",
                        "not implemented","unsupported","cusparse_status_alloc_failed")))
        if policy=="cuda" or not recoverable:
            raise
        selection["reason"]=f"CUDA FP64 audit unavailable: {type(exc).__name__}: {exc}"
        return None,selection


def compute_svd(M,config:SVDConfig,backend,threads=1,audit_policy="auto"):
    """CUDA owner returns only host factors and resident audit metadata."""
    if not sparse.isspmatrix_csr(M) or not M.nnz or M.dtype!=np.dtype(config.dtype):
        raise ValueError("SVD requires positive-signal PPMI in configured CSR dtype")
    rank=min(config.rank_max,*M.shape)
    started=time.monotonic()
    if backend=="cuda":
        (U,s,Vt),runtime=cuda_randomized(M,rank,config.oversampling,config.n_iter,config.seed,
                                       rank_rtol=config.rank_rtol,audit_policy=audit_policy)
    elif backend=="cpu":
        if audit_policy=="cuda":
            raise ValueError("CUDA resident audit requires CUDA factorization")
        U,s,Vt=cpu_randomized(M,rank,config.oversampling,config.n_iter,config.seed,threads)
        runtime=dict(device="cpu",algorithm="sklearn_randomized_svd_qr",threads=int(threads),
                     audit_selection=dict(requested=audit_policy,selected="cpu",reason="CPU solver"))
    else:
        raise ValueError("Unknown frozen SVD backend")
    fit_wall=time.monotonic()-started
    if not np.isfinite(s).all() or not len(s) or s[0]<=0:
        raise ValueError("No positive finite singular spectrum")
    good=s>s[0]*config.rank_rtol
    U,s,Vt=U[:,good],s[good],Vt[good,:]
    if not len(s):
        raise ValueError("All singular values were numerically discarded")
    # CUDA already truncated to this exact prefix before resident audit.
    resident=runtime.get("_resident_audit")
    if resident is not None and resident["rank"]!=len(s):
        raise ValueError("Resident audit and exported rank differ")
    runtime.update(requested_rank=config.rank_max,computed_rank=rank,
                   discarded_numerical_modes=int(rank-len(s)),rank_rtol=config.rank_rtol,
                   fit_seconds=max(0.,fit_wall-runtime.get("resident_audit_wall_seconds",0.)),
                   fit_and_resident_audit_seconds=fit_wall)
    return U,s,Vt,runtime


def finish_svd(M,U,s,Vt,runtime,config:SVDConfig,threads=1):
    """CPU worker finishes audit; no CUDA operations or tensors cross threads."""
    runtime=dict(runtime)
    resident=runtime.pop("_resident_audit",None)
    started=time.monotonic()
    if resident is None:
        audit=factor_audit(M,U,s,Vt,threads)
        if runtime.get("audit_selection") is None:
            runtime["audit_selection"]=dict(selected="cpu")
        runtime["audit_selection"]["selected"]="cpu"
    else:
        audit=dict(resident)
        ids=_sample_mode_ids(len(s))
        cpu=_cpu_mode_residuals(M,U[:,ids],s[ids],Vt[ids])
        gpu=(np.asarray(audit["per_mode_left_residual"])[ids],
             np.asarray(audit["per_mode_right_residual"])[ids])
        audit["independent_cpu_sample"]=dict(mode_ids=ids.tolist(),
            max_abs_difference=_assert_residual_parity(cpu,gpu),
            rtol=2e-6,atol=1e-8,
            scope="actual exported factors; full sparse matrix on sampled modes")
    cpu_seconds=time.monotonic()-started
    audit.update(runtime,cpu_audit_seconds=cpu_seconds,
                 audit_seconds=cpu_seconds+runtime.get("resident_audit_wall_seconds",0.))
    audit["numerical_pass"]=bool(max(audit["orthogonality_u"],audit["orthogonality_v"])<=config.orthogonality_tol
                             and max(audit["left_residual"],audit["right_residual"])<=config.residual_tol
                             and audit["max_mode_residual"]<=config.mode_residual_tol)
    return U,s,Vt,audit


def fit_svd(M,config:SVDConfig,backend,threads=1,audit_policy="auto"):
    """Compatibility wrapper for sequential callers."""
    U,s,Vt,runtime=compute_svd(M,config,backend,threads,audit_policy)
    return finish_svd(M,U,s,Vt,runtime,config,threads)


def export_embedding(U, s, Vt, rank, alpha, row_supported, col_supported):
    if type(rank) is not int or not 1 <= rank <= len(s) or not 0 <= alpha <= 1:
        raise ValueError("Unavailable embedding rank or invalid alpha")
    W = U[:, :rank]*(s[:rank]**alpha)
    C = Vt[:rank].T*(s[:rank]**(1-alpha))
    def normalize(x, support):
        support = np.asarray(support, dtype=bool)
        if support.shape != (x.shape[0],) or not np.isfinite(x).all():
            raise ValueError("Invalid embedding support or factors")
        norm = np.linalg.norm(x.astype(np.float64), axis=1)
        valid = support & (norm > 0)
        unit = np.zeros_like(x)
        unit[valid] = x[valid]/norm[valid, None]
        return unit, valid, norm
    wu, wm, wn = normalize(W, row_supported)
    cu, cm, cn = normalize(C, col_supported)
    return dict(word_raw=W, word_unit=wu, context_raw=C, context_unit=cu,
                word_valid=wm, context_valid=cm, word_norm=wn, context_norm=cn)
