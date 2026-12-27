"""Train-only diagnostics. Sampled neighborhoods are not a full kNN graph."""
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits


def _safe_spearman(x, y):
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    r = float(spearmanr(x, y).statistic)
    return r if np.isfinite(r) else None


def audit_primary(embedding, freq):
    raw = embedding["word_raw"]
    unit = embedding["word_unit"]
    valid = embedding["word_valid"]
    if (freq.shape != (len(valid),) or not np.isfinite(freq).all()
            or np.any(freq < 0) or freq.sum() <= 0):
        raise ValueError("Frequency alignment or mass mismatch")
    v = unit[valid]
    n = len(v)
    distinct = len(np.unique(raw[valid], axis=0)) if n else 0
    sum_v = v.sum(axis=0, dtype=np.float64)
    diagonal = float(np.einsum("ij,ij->", v, v, dtype=np.float64)) if n else 0.
    mean_cos = (float(sum_v @ sum_v)-diagonal)/(n*(n-1)) if n > 1 else None
    norms = embedding["word_norm"][valid]
    return dict(valid_words=n, invalid_words=int(len(valid)-n),
                valid_contexts=int(embedding["context_valid"].sum()),
                exact_duplicate_word_rows=n-distinct,
                type_coverage=float(n/len(valid)),
                token_coverage=float(freq[valid].sum()/freq.sum()),
                mean_off_diagonal_cosine=mean_cos,
                norm_frequency_spearman=_safe_spearman(norms, np.log1p(freq[valid])),
                raw_norm_quantiles=np.quantile(norms, [0,.25,.5,.75,1]).tolist() if n else [])


def _sample_geometry(U, s, rank, alpha, ids):
    x = U[ids, :rank].astype(np.float64)*(s[:rank].astype(np.float64)**alpha)
    norm = np.linalg.norm(x, axis=1)
    valid = norm > 0
    x[valid] /= norm[valid, None]
    return x, valid


def _top_neighbors(x, queries, k, query_batch=64):
    """Stable ties by sampled matrix ID; bounded query x candidate buffer."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for first in range(0, len(queries), query_batch):
        q = queries[first:first+query_batch]
        scores = x[q] @ x.T
        scores[np.arange(len(q)), q] = -np.inf
        out[first:first+len(q)] = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return out


def _gram_relative_error(x, y):
    """||xx^T - yy^T||F / ||xx^T||F without square sample Gram matrices."""
    gx, gy, cross = x.T @ x, y.T @ y, x.T @ y
    denominator2 = float(np.sum(gx*gx))
    numerator2 = denominator2 + float(np.sum(gy*gy)) - 2*float(np.sum(cross*cross))
    if denominator2 <= 0 or not np.isfinite(numerator2):
        raise ValueError("Invalid Gram error inputs")
    if numerator2 < -1e-10*denominator2:
        raise ValueError("Negative Gram error beyond rounding tolerance")
    if abs(numerator2) <= 1e-14*denominator2:
        numerator2 = 0.
    return float(np.sqrt(max(0., numerator2)/denominator2))


def audit_grid(U, s, Vt, row_supported, primary, config, threads):
    base_valid = primary["word_valid"]
    pool = np.flatnonzero(base_valid & row_supported)
    rng = np.random.default_rng(config.seed)
    ids = np.sort(rng.choice(pool, size=min(config.audit_sample, len(pool)), replace=False))
    result = []
    cached_ids = None
    cached_base = cached_neighbors = cached_queries = None
    with threadpool_limits(limits=threads):
        for d in config.ranks:
            for a in config.alphas:
                row = dict(rank=d, alpha=float(a), available=bool(d <= len(s)))
                if d > len(s):
                    row.update(reason="insufficient_numerical_rank")
                    result.append(row)
                    continue
                sample, ok = _sample_geometry(U, s, d, a, ids)
                common = np.flatnonzero(ok)
                n = len(common)
                row["sample_common_words"] = n
                if n < 2:
                    row.update(neighbor_overlap=None, sampled_gram_relative_error=None)
                    result.append(row)
                    continue
                k = min(config.audit_k, n-1)
                if cached_ids is None or not np.array_equal(common, cached_ids):
                    cached_ids = common.copy()
                    cached_base = primary["word_unit"][ids[common]].astype(np.float64)
                    qrng = np.random.default_rng(config.seed+1)
                    cached_queries = np.sort(qrng.choice(n, size=min(config.audit_queries, n), replace=False))
                    cached_neighbors = _top_neighbors(cached_base, cached_queries, k)
                variant = sample[common]
                row["sampled_gram_relative_error"] = _gram_relative_error(cached_base, variant)
                vn = _top_neighbors(variant, cached_queries, k)
                row["neighbor_overlap"] = float(np.mean([
                    len(set(x) & set(y))/k for x, y in zip(cached_neighbors, vn)]))
                row["queries"] = int(len(cached_queries))
                row["candidate_pool"] = n
                row["k"] = int(k)
                row["max_sampled_in_degree"] = int(np.bincount(vn.ravel(), minlength=n).max())
                result.append(row)
    return dict(sample_seed=config.seed, sampled_matrix_ids=ids.tolist(),
                scope="sampled training candidate pool, not full-vocabulary kNN",
                gram_method="small_feature_gram_identity", variants=result)
