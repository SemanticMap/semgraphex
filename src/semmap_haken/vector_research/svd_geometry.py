"""Train-only diagnostics. Sampled neighborhoods are not a full kNN graph."""
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from .svd import export_embedding


def _safe_spearman(x,y):
    if len(x)<2 or np.all(x==x[0]) or np.all(y==y[0]):
        return None
    r=float(spearmanr(x,y).statistic)
    return r if np.isfinite(r) else None


def audit_primary(embedding,freq):
    raw=embedding["word_raw"]
    unit=embedding["word_unit"]
    valid=embedding["word_valid"]
    if freq.shape!=(len(valid),):
        raise ValueError("Frequency alignment mismatch")
    v=unit[valid]
    n=len(v)
    # Exact duplicates in the exported representation, not approximate
    # semantic equivalence. Ignore invalid rows rather than grouping zeros.
    distinct=len(np.unique(raw[valid],axis=0)) if n else 0
    sum_v=v.sum(axis=0,dtype=np.float64)
    diagonal=float(np.sum(v.astype(np.float64)**2)) if n else 0.
    mean_cos=(float(sum_v@sum_v)-diagonal)/(n*(n-1)) if n>1 else None
    norms=embedding["word_norm"][valid]
    return dict(valid_words=n,invalid_words=int(len(valid)-n),
                valid_contexts=int(embedding["context_valid"].sum()),
                exact_duplicate_word_rows=n-distinct,
                type_coverage=float(n/len(valid)),
                token_coverage=float(freq[valid].sum()/freq.sum()),
                mean_off_diagonal_cosine=mean_cos,
                norm_frequency_spearman=_safe_spearman(norms,np.log1p(freq[valid])),
                raw_norm_quantiles=np.quantile(norms,[0,.25,.5,.75,1]).tolist() if n else [])


def _sample_geometry(U,s,rank,alpha,ids):
    x=U[ids,:rank].astype(np.float64)*(s[:rank].astype(np.float64)**alpha)
    norm=np.linalg.norm(x,axis=1)
    valid=norm>0
    x[valid]/=norm[valid,None]
    return x,valid


def _top_neighbors(x, queries, k):
    scores=x[queries]@x.T
    scores[np.arange(len(queries)),queries]=-np.inf
    return np.argsort(-scores,axis=1,kind="stable")[:,:k]


def audit_grid(U,s,Vt,row_supported,primary,config,threads):
    """One deterministic train sample for all variants; compare on common valid IDs."""
    base_valid=primary["word_valid"]
    pool=np.flatnonzero(base_valid & row_supported)
    rng=np.random.default_rng(config.seed)
    ids=np.sort(rng.choice(pool,size=min(config.audit_sample,len(pool)),replace=False))
    result=[]
    with threadpool_limits(limits=threads):
        for d in config.ranks:
            for a in config.alphas:
                row=dict(rank=d,alpha=float(a),available=bool(d<=len(s)))
                if d>len(s):
                    row.update(reason="insufficient_numerical_rank")
                    result.append(row)
                    continue
                sample,ok=_sample_geometry(U,s,d,a,ids)
                common=np.flatnonzero(ok)
                n=len(common)
                row["sample_common_words"]=n
                if n<2:
                    row.update(neighbor_overlap=None,sampled_gram_relative_error=None)
                    result.append(row)
                    continue
                base=primary["word_unit"][ids[common]].astype(np.float64)
                variant=sample[common]
                bgram=base@base.T
                vgram=variant@variant.T
                row["sampled_gram_relative_error"]=float(np.linalg.norm(vgram-bgram)/np.linalg.norm(bgram))
                # Same candidate set and query IDs for this comparison.
                qrng=np.random.default_rng(config.seed+1)
                queries=np.sort(qrng.choice(n,size=min(config.audit_queries,n),replace=False))
                k=min(config.audit_k,n-1)
                bn=_top_neighbors(base,queries,k)
                vn=_top_neighbors(variant,queries,k)
                row["neighbor_overlap"]=float(np.mean([len(set(x)&set(y))/k for x,y in zip(bn,vn)]))
                row["queries"]=int(len(queries))
                row["candidate_pool"]=n
                row["k"]=int(k)
                row["max_sampled_in_degree"]=int(np.bincount(vn.ravel(),minlength=n).max())
                result.append(row)
    return dict(sample_seed=config.seed,sampled_matrix_ids=ids.tolist(),
                scope="sampled training candidate pool, not full-vocabulary kNN",
                variants=result)
