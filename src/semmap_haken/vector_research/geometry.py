"""Bounded exact kNN on compact embeddings; separate sparse CPU control."""
import time
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .svd import _ieee_matmul
from .counts import cuda_info


def normalize_dense(x):
    x=np.asarray(x)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Expected finite 2-D dense features")
    norms=np.linalg.norm(x.astype(np.float64),axis=1)
    if np.any(norms<=0):
        raise ValueError("Zero vectors are not kNN vertices")
    return np.ascontiguousarray(x/norms[:,None],dtype=np.float32)


def _select_cpu(scores,k):
    """Exact top-k at the computed precision; stable candidate ID ties."""
    n=scores.shape[1]
    if k==n-1:
        cand=np.argsort(-scores,axis=1,kind="stable")[:,:k]
    else:
        cand=np.argpartition(-scores,kth=k,axis=1)[:,:k+1]
        vals=np.take_along_axis(scores,cand,axis=1)
        order=np.lexsort((cand,-vals),axis=1)
        cand=np.take_along_axis(cand,order,axis=1)
        vals=np.take_along_axis(vals,order,axis=1)
        tied=vals[:,k-1]==vals[:,k]
        cand=cand[:,:k].copy()
        for row in np.flatnonzero(tied):
            cand[row]=np.argsort(-scores[row],kind="stable")[:k]
    vals=np.take_along_axis(scores,cand,axis=1)
    return cand,vals


def _select_cuda(torch,scores,k):
    n=scores.shape[1]
    if k==n-1:
        idx=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:k]
    else:
        vals,idx=torch.topk(scores,k+1,dim=1,largest=True,sorted=True)
        tied=torch.nonzero(vals[:,k-1]==vals[:,k],as_tuple=False).flatten()
        idx=idx[:,:k].contiguous()
        if tied.numel():
            # Only ambiguous cutoff rows need a full stable sort.
            for sub in tied.split(32):
                idx[sub]=torch.argsort(scores[sub],dim=1,descending=True,stable=True)[:,:k]
        # Sort the small selected sets by ID first, then stable by score.
        idx=torch.sort(idx,dim=1).values
        order=torch.argsort(torch.gather(scores,1,idx),dim=1,descending=True,stable=True)
        idx=torch.gather(idx,1,order)
    return idx,torch.gather(scores,1,idx)


def _cpu_scores(x,q):
    # A query tile only. Raw PPMI is NEVER densified as a feature matrix.
    if sparse.issparse(x):
        return (x[q]@x.T).toarray()
    return x[q]@x.T


def _parity(x,indices,distances,k,seed,queries,threads,min_recall,atol):
    n=x.shape[0]
    rng=np.random.default_rng(seed)
    q=np.sort(rng.choice(n,size=min(n,queries),replace=False))
    ref=x.astype(np.float64,copy=False)
    strict=[];tie_aware=[];err=0.
    with threadpool_limits(limits=threads):
        for first in range(0,len(q),8):
            ids=q[first:first+8]
            scores=_cpu_scores(ref,ids)
            np.clip(scores,-1,1,out=scores)
            scores[np.arange(len(ids)),ids]=-np.inf
            expected,values=_select_cpu(scores,k)
            for i,query in enumerate(ids):
                chosen=indices[query]
                strict.append(len(np.intersect1d(chosen,expected[i],assume_unique=True))/k)
                true=scores[i,chosen]
                tie_aware.append(float(np.mean(true>=values[i,-1]-atol)))
                actual=1-distances[query].astype(np.float64)**2/2
                err=max(err,float(np.max(np.abs(actual-true))))
    audit=dict(queries=len(q),strict_recall=float(np.mean(strict)),
               tie_aware_recall=float(np.mean(tie_aware)),max_abs_cosine_error=err,
               tie_atol=atol,minimum_recall=min_recall,
               scope="full candidate database on sampled queries; FP64 CPU reference")
    # Near-identical floating-point ties can legitimately exchange IDs.
    if audit["tie_aware_recall"]<min_recall or err>max(5*atol,1e-5):
        raise ValueError("kNN numerical reference/recall gate failed")
    return audit


def exact_knn(features,k,*,device="cpu",threads=1,batch_size=256,
              memory_bytes=512*2**20,seed=42,parity_queries=32,
              min_recall=.95,atol=2e-6):
    """Return original row indices and chord distances, no dense N^2 storage."""
    if type(k) is not int or k<1 or threads<1 or batch_size<1 or memory_bytes<1:
        raise ValueError("Invalid kNN resources")
    if sparse.issparse(features):
        if device!="cpu":
            raise ValueError("Raw sparse PPMI control only supports CPU")
        x=sparse.csr_matrix(features,dtype=np.float32)
        if not np.isfinite(x.data).all() or np.any(np.diff(x.indptr)==0):
            raise ValueError("Invalid sparse rows")
        x=normalize(x,norm="l2",axis=1,copy=True)
    else:
        x=normalize_dense(features)
    n=x.shape[0]
    if n<=k:
        raise ValueError("k must be smaller than common population")
    # Budget score tile, sort/temp index buffers, and sparse tile overhead.
    batch=min(batch_size,n,max(1,memory_bytes//(32*n)))
    if memory_bytes<32*n:
        raise MemoryError("Insufficient kNN tile memory")
    idx=np.empty((n,k),dtype=np.int32 if n<2**31 else np.int64)
    dist=np.empty((n,k),dtype=np.float32)
    started=time.monotonic()
    if device=="cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA kNN requested without GPU")
        free=int(torch.cuda.mem_get_info()[0])
        if free<x.nbytes+32*n+128*2**20:
            raise MemoryError("CUDA database/tile budget unavailable")
        batch=min(batch,max(1,int((free-x.nbytes)*.5)//(32*n)))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _ieee_matmul(torch),torch.no_grad():
            tx=torch.from_numpy(x).to("cuda")
            first=0
            while first<n:
                stop=min(first+batch,n)
                try:
                    scores=tx[first:stop]@tx.T
                    scores.clamp_(-1.,1.)
                    scores[torch.arange(stop-first,device="cuda"),
                           torch.arange(first,stop,device="cuda")]=-float("inf")
                    ii,ss=_select_cuda(torch,scores,k)
                    idx[first:stop]=ii.cpu().numpy()
                    dist[first:stop]=(2*(1-ss)).clamp_min_(0).sqrt_().cpu().numpy()
                    del scores,ii,ss
                    first=stop
                except torch.cuda.OutOfMemoryError:
                    # Do not silently mix CPU/CUDA results. Retry smaller tiles.
                    for name in ("scores","ii","ss"):
                        if name=="scores" and "scores" in locals(): del scores
                        if name=="ii" and "ii" in locals(): del ii
                        if name=="ss" and "ss" in locals(): del ss
                    if batch==1:
                        raise
                    batch=max(1,batch//2)
            torch.cuda.synchronize()
            peak=int(torch.cuda.max_memory_allocated())
            del tx
        meta=dict(device="cuda",algorithm="torch_exact_full_candidates_topk_stable_cutoff",
                  gpu_name=torch.cuda.get_device_name(),peak_vram_allocated_bytes=peak)
    elif device=="cpu":
        with threadpool_limits(limits=threads):
            for first in range(0,n,batch):
                stop=min(first+batch,n)
                scores=_cpu_scores(x,np.arange(first,stop))
                np.clip(scores,-1,1,out=scores)
                scores[np.arange(stop-first),np.arange(first,stop)]=-np.inf
                ii,ss=_select_cpu(scores,k)
                idx[first:stop]=ii
                dist[first:stop]=np.sqrt(np.maximum(0,2*(1-ss)))
        meta=dict(device="cpu",algorithm="sparse_tiled_products" if sparse.issparse(x)
                  else "dense_tiled_products",threads=threads)
    else:
        raise ValueError("Invalid kNN device")
    if (not np.isfinite(dist).all() or np.any(idx==np.arange(n)[:,None])
            or np.any(dist[:,1:]<dist[:,:-1]) or np.any(idx<0) or np.any(idx>=n)):
        raise ValueError("Invalid sorted kNN output")
    fit_seconds=time.monotonic()-started
    parity=_parity(x,idx,dist,k,seed,parity_queries,threads,min_recall,atol)
    meta.update(candidate_count=n,k=k,query_batch_size=batch,distance_kind="chord",
                feature_dtype="float32",tie_policy="lowest row ID at equal computed cosine cutoff",
                fit_seconds=fit_seconds,wall_seconds=time.monotonic()-started,parity=parity)
    return idx,dist,meta


def union_affinity(indices,distances,k,heat_bandwidth=None,rule="union"):
    """One unordered edge per pair; symmetric CSR for subsequent dynamics."""
    n=len(indices)
    if rule not in ("union","mutual"):
        raise ValueError("Invalid neighbor rule")
    if not 1<=k<=indices.shape[1] or indices.shape!=distances.shape:
        raise ValueError("Invalid k graph arrays")
    src=np.repeat(np.arange(n,dtype=np.int64),k)
    dst=np.asarray(indices[:,:k],dtype=np.int64).ravel()
    if np.any(src==dst) or np.any(dst<0) or np.any(dst>=n):
        raise ValueError("Self/invalid neighbor")
    arcs=sparse.csr_matrix((np.ones(len(src),dtype=np.uint8),(src,dst)),shape=(n,n))
    if arcs.nnz!=len(src):
        raise ValueError("Duplicate neighbors")
    mutual=int(arcs.multiply(arcs.T).nnz)
    A=(arcs.maximum(arcs.T) if rule=="union" else arcs.minimum(arcs.T)).tocsr()
    A.sort_indices()
    deg=np.diff(A.indptr)
    indeg=np.bincount(dst,minlength=n)
    comp,labels=connected_components(A,directed=False)
    counts=np.bincount(labels,minlength=comp)
    # Heat sensitivity: take max of the two arc weights; do not model these
    # as probabilities, and never pass them to the binary SBM.
    heat=None
    if heat_bandwidth is not None:
        values=np.exp(-np.asarray(distances[:,:k],dtype=np.float64).ravel()**2/(2*heat_bandwidth**2))
        if not np.all(values>0):
            raise ValueError("Heat affinity underflow; choose a different bandwidth")
        H=sparse.csr_matrix((values,(src,dst)),shape=(n,n))
        heat=(H.maximum(H.T) if rule=="union" else H.minimum(H.T)).tocsr()
    stats=dict(vertices=n,arcs=int(arcs.nnz),edges=int(A.nnz//2),
               reciprocity=float(mutual/arcs.nnz),components=int(comp),
               largest_component=int(counts.max()),isolates=int((deg==0).sum()),
               degree_quantiles=np.quantile(deg,[0,.25,.5,.75,.95,1]).tolist(),
               indegree_quantiles=np.quantile(indeg,[0,.25,.5,.75,.95,1]).tolist(),
               hubness_max=int(indeg.max()),density=float(A.nnz/(n*(n-1))),
               heat_bandwidth=heat_bandwidth,neighbor_rule=rule,graph=f"undirected binary {rule}; no loops")
    return A,heat,stats


def text_graph(C,ids):
    """Induced original directed train graph; preserve counts including loops."""
    W=C[ids][:,ids].tocsr()
    W.sort_indices()
    if np.any(W.data<=0) or not W.has_canonical_format:
        raise ValueError("Invalid source directed counts")
    A=W.copy()
    A.data=np.ones(A.nnz,dtype=np.uint8)
    n=A.shape[0]
    comp,labels=connected_components(A,directed=True,connection="weak")
    deg=np.diff(A.indptr)+np.bincount(A.indices,minlength=n)
    stats=dict(vertices=n,edges=int(A.nnz),loops=int(np.count_nonzero(A.diagonal())),
               retained_count_mass=int(W.sum()),original_count_mass=int(C.sum()),
               retained_unique_pairs=int(A.nnz),original_unique_pairs=int(C.nnz),
               weak_components=int(comp),largest_component=int(np.bincount(labels).max()),
               isolates=int((deg==0).sum()),relation="/r/TextCooccursBefore",
               graph="directed binary unique forward pairs; self pairs preserved",
               weights_modelled=False)
    return A,W,stats
