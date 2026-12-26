"""Exact integer lag counts, bounded CPU/CUDA chunks and sparse CSR aggregation."""
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import sparse

from .artifacts import stage_directory, verify_stage
from .corpus import sql_connect, copy_query


def expected_pairs(length, max_lag):
    k = min(max_lag, max(0, length-1))
    return k*length - k*(k+1)//2


def cuda_info():
    try:
        import torch
        if torch.cuda.is_available():
            free,total = torch.cuda.mem_get_info()
            return dict(available=True, free_bytes=int(free), total_bytes=int(total),
                        name=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    except (ImportError, RuntimeError, OSError):
        pass
    return dict(available=False, free_bytes=0)


def unique_pairs(ids, lag, size, chunk_pairs, device="cpu"):
    """Yield (packed keys, counts, actual backend) for each bounded chunk.

    A pair's starting position is counted once; the right endpoint may lie
    outside that chunk but never outside the original document. -1 is OOV.
    No dense V*V buffer. Int64 packing is checked before multiplication.
    """
    if size < 1 or size*size-1 > np.iinfo(np.int64).max:
        raise ValueError("Vocabulary too large for exact packed pair keys")
    if lag < 1 or chunk_pairs < 1 or device not in ("cpu","cuda","auto"):
        raise ValueError("Invalid lag, chunk or device")
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected 1-D integer token IDs")
    use_cuda = device != "cpu" and cuda_info()["available"]
    if device == "cuda" and not use_cuda:
        raise RuntimeError("CUDA requested but unavailable")
    for start in range(0, max(0,len(ids)-lag), chunk_pairs):
        end = min(start+chunk_pairs, len(ids)-lag)
        a,b = ids[start:end],ids[start+lag:end+lag]
        if np.any(a < -1) or np.any(b < -1) or np.any(a >= size) or np.any(b >= size):
            raise ValueError("Token ID outside vocabulary")
        keep = (a>=0)&(b>=0)
        keys = a[keep].astype(np.int64)*size+b[keep].astype(np.int64)
        if not len(keys):
            continue
        if use_cuda:
            import torch
            try:
                tensor = torch.from_numpy(keys).to("cuda")
                u,n = torch.unique(tensor, sorted=True, return_counts=True)
                values = u.cpu().numpy(),n.cpu().numpy()
                del tensor,u,n
                yield *values,"cuda"
                continue
            except torch.cuda.OutOfMemoryError:
                # An exact CPU reduction of the same integer chunk is safe.
                # Explicit CUDA requests fail rather than silently fall back.
                if device == "cuda":
                    raise
                use_cuda = False
        u,n = np.unique(keys, return_counts=True)
        yield u,n.astype(np.int64,copy=False),"cpu"


def count_document(job):
    d, tokens, vocab, size, target, identity, max_lag, chunk_pairs, memory_mb, device = job
    target = Path(target)
    if target.exists():
        return verify_stage(target, identity)["metadata"]
    started = time.monotonic()
    length = d["word_count"]
    if expected_pairs(length,max_lag) > np.iinfo(np.int64).max:
        raise OverflowError("Document pair count exceeds int64")
    with stage_directory(target, identity) as (work,meta):
        with sql_connect(memory_mb, scratch=work.parent / "spill") as db:
            # Mapping is streamed in original positional order. A memmap
            # prevents each process from keeping an extra large token array.
            path = work.parent / "ids.npy"
            ids = np.lib.format.open_memmap(path,mode="w+",dtype=np.int64,shape=(length,))
            cur = db.execute("""SELECT t.pos, v.term_id
                FROM read_parquet(?) t LEFT JOIN read_parquet(?) v ON t.word=v.lemma
                ORDER BY t.pos""",[str(tokens),str(vocab)])
            at=0
            while rows := cur.fetchmany(8192):
                block=np.asarray(rows)
                if (block.dtype.kind not in "iu" or not np.array_equal(block[:,0],
                        np.arange(at,at+len(rows))) or np.any(block[:,1]<0)):
                    raise ValueError("Missing or nonsequential train token identity")
                ids[at:at+len(rows)]=block[:,1]
                at+=len(rows)
            if at!=length:
                raise ValueError("Token count differs from source")
            ids.flush()
            db.execute("CREATE TEMP TABLE parts(lag INTEGER, key BIGINT, n BIGINT)")
            per_lag=[]
            backends={}
            for lag in range(1,max_lag+1):
                count=0
                for keys, values, actual in unique_pairs(ids,lag,size,chunk_pairs,device):
                    # Lists are deliberately bounded by chunk_pairs, not the
                    # entire document. DuckDB can spill the subsequent GROUP BY.
                    db.execute("""INSERT INTO parts SELECT ?,unnest(?::BIGINT[]),
                        unnest(?::BIGINT[])""",[lag,keys.tolist(),values.tolist()])
                    observed=int(values.sum(dtype=np.int64))
                    count+=observed
                    backends[actual]=backends.get(actual,0)+observed
                if count!=max(0,length-lag):
                    raise ValueError("Per-lag pair conservation failed")
                per_lag.append(count)
            del ids
            path.unlink()
            copy_query(db, f"""SELECT lag, key//{size} AS source_id, key%{size} AS target_id,
                sum(n)::BIGINT AS pair_count FROM parts GROUP BY 1,2,3
                ORDER BY lag,source_id,target_id""", work/"lag_counts.parquet")
            actual=db.execute("SELECT coalesce(sum(pair_count),0) FROM read_parquet(?)",
                              [str(work/"lag_counts.parquet")]).fetchone()[0]
            if actual!=sum(per_lag):
                raise ValueError("Aggregated document counts do not conserve pairs")
        meta.update(document_key=d["document_key"], tokens=length, lag_totals=per_lag,
                    pairs=int(actual), backend_pairs=backends, requested_backend=device,
                    wall_seconds=time.monotonic()-started)
    return meta


def aggregate_train(target, identity, shards, vocab, eligible_size, window,
                    raw_primary_pairs, max_nnz, memory_bytes, memory_mb, threads):
    """Aggregate eligible forward C and symmetric X without any dense square array."""
    if Path(target).exists():
        return verify_stage(target,identity)["metadata"]
    if raw_primary_pairs > np.iinfo(np.int64).max//2:
        raise OverflowError("Symmetric count mass exceeds int64")
    started=time.monotonic()
    with stage_directory(target,identity) as (work,meta):
        with sql_connect(memory_mb,threads,work.parent/"spill") as db:
            db.execute("""CREATE TEMP TABLE fwd AS SELECT a.matrix_id AS i,b.matrix_id AS j,
                sum(c.pair_count)::BIGINT AS n
                FROM read_parquet(?) c
                JOIN read_parquet(?) a ON c.source_id=a.term_id
                JOIN read_parquet(?) b ON c.target_id=b.term_id
                WHERE c.lag<=? AND a.eligible AND b.eligible GROUP BY 1,2""",
                [list(map(str,shards)),str(vocab),str(vocab),window])
            nnz,total=db.execute("SELECT count(*),coalesce(sum(n),0) FROM fwd").fetchone()
            if total>raw_primary_pairs or total<0:
                raise ValueError("Invalid eligible pair count")
            # CSR plus transposition, symmetric sum and buffers; conservative
            # estimate, checked BEFORE allocating the sparse arrays.
            estimated=80*int(nnz)+40*(eligible_size+1)
            if nnz>max_nnz or estimated>memory_bytes:
                raise MemoryError(f"CSR exceeds declared budget: nnz={nnz}, estimate={estimated}")
            if shutil.disk_usage(work).free<estimated+64*2**20:
                raise OSError("Insufficient scratch for sparse matrices")
            data=np.empty(nnz,dtype=np.int64)
            indices=np.empty(nnz,dtype=np.int64)
            rows=np.zeros(eligible_size,dtype=np.int64)
            cur=db.execute("SELECT i,j,n FROM fwd ORDER BY i,j")
            at=0
            while batch := cur.fetchmany(8192):
                b=np.asarray(batch,dtype=np.int64)
                end=at+len(b)
                indices[at:end],data[at:end]=b[:,1],b[:,2]
                np.add.at(rows,b[:,0],1)
                at=end
            if at!=nnz:
                raise ValueError("CSR row count mismatch")
        indptr=np.concatenate((np.zeros(1,dtype=np.int64),np.cumsum(rows,dtype=np.int64)))
        C=sparse.csr_matrix((data,indices,indptr),shape=(eligible_size,eligible_size))
        C.check_format(full_check=True)
        X=(C+C.T).tocsr()
        X.sum_duplicates()
        X.sort_indices()
        if int(C.sum())!=total or int(X.sum())!=2*total or np.any(X.data<=0):
            raise ValueError("Symmetric count mass not conserved")
        sparse.save_npz(work/"train_forward.npz",C)
        sparse.save_npz(work/"X_train.npz",X)
        r=np.asarray(X.sum(axis=1)).ravel()
        c=np.asarray(X.sum(axis=0)).ravel()
        np.savez(work/"margins.npz",rows=r,cols=c,total=np.int64(2*total))
        meta.update(matrix_size=eligible_size, window=window, forward_nnz=int(C.nnz),
                    symmetric_nnz=int(X.nnz), raw_primary_pairs=int(raw_primary_pairs),
                    eligible_forward_pairs=int(total), dropped_forward_pairs=int(raw_primary_pairs-total),
                    symmetric_mass=int(2*total), zero_rows=int(np.count_nonzero(r==0)),
                    estimated_csr_peak_bytes=estimated, wall_seconds=time.monotonic()-started)
    return meta
