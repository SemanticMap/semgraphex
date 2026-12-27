"""Read-only verified inputs from completed A/B; no re-tokenization or SVD."""
import shutil
from pathlib import Path
import numpy as np
from scipy import sparse
from .artifacts import sha, read_json, local_writer
from .svd_input import prepare_a_input, load_stage_a
from .svd_runner import verify_b
from .svd_config import beta_key
from ..text_joint_drive import JointDriveSync


def prepare_b_input(local,drive,cache):
    if local is not None:
        local=Path(local).resolve()
        if local.exists() and (not local.is_dir() or any(local.iterdir())):
            return local,verify_b(local)
    if drive is None:
        raise FileNotFoundError("No complete Stage B input; specify local path or Drive run")
    cache,drive=Path(cache).resolve(),Path(drive).resolve()
    if cache.is_relative_to(drive) or drive.is_relative_to(cache):
        raise ValueError("Stage B cache and Drive snapshot overlap")
    probe=JointDriveSync(cache,drive)
    snap=probe.latest()
    if not snap or not snap["complete"]:
        raise ValueError("Stage B snapshot incomplete")
    digest=snap["files"]["manifest.json"]["sha256"]
    probe._blob(digest)
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/digest
    with local_writer(target):
        if not target.exists():
            needed=sum(int(v["size"]) for v in snap["files"].values())
            if shutil.disk_usage(cache).free<needed+128*2**20:
                raise OSError("Insufficient SSD space for Stage B restore")
            JointDriveSync(target,drive).restore()
        report=verify_b(target)
        if sha(target/"manifest.json")!=digest:
            raise ValueError("Restored Stage B differs from selected snapshot")
    return target,report


def prepare_inputs(a_local,a_drive,b_local,b_drive,cache,config):
    cache=Path(cache)
    a,a_info=prepare_a_input(a_local,a_drive,cache/"a")
    b,b_report=prepare_b_input(b_local,b_drive,cache/"b")
    bc=read_json(b/"experiment.json")
    if (b_report.get("data_status")!="prepared" or bc.get("source")!=a_info
            or b_report.get("stage_a_identity")!=a_info["stage_a_identity"]
            or sha(b/"input/vocabulary.parquet")!=a_info["vocabulary_sha256"]
            or sha(b/"input/splits.parquet")!=a_info["splits_sha256"]):
        raise ValueError("Stage A/B input lineage or preparation status mismatch")
    for beta,d,alpha in config.variants:
        s=bc["science"]
        key=beta_key(beta)
        if (beta not in s["betas"] or d not in s["ranks"] or alpha not in s["alphas"]
                or not b_report["variants"][key]["factor_audit"]["numerical_pass"]
                or d not in b_report["variants"][key]["available_ranks"]):
            raise ValueError(f"Variant {(beta,d,alpha)} unavailable in verified Stage B")
    source=dict(stage_a=a_info,stage_b_identity=b_report["identity"],
                stage_b_manifest_sha256=sha(b/"manifest.json"),
                stage_b_report_sha256=sha(b/"report.json"),
                scope="verified A corpus/vocabulary/matrices projection; verified complete B")
    return a,b,source


def load_vocabulary(a,info):
    import duckdb
    # Reuse A's exact CSR/vocab/marginal conservation gates.
    X,rows,cols,freq=load_stage_a(a,info)
    with duckdb.connect() as db:
        records=db.execute("""SELECT matrix_id,term_id,lemma,lexeme_uri,train_count,train_doc_freq
             FROM read_parquet(?) WHERE eligible ORDER BY matrix_id""",
             [str(Path(a)/"vocabulary/vocabulary.parquet")]).fetchall()
    if len(records)!=len(freq) or any(row[0]!=i or row[4]!=freq[i] for i,row in enumerate(records)):
        raise ValueError("Vocabulary/frequency alignment")
    C=sparse.load_npz(Path(a)/"matrices/train_forward.npz")
    return X,C,records,freq


def read_word_variant(root,variant,rtol):
    """Mask numerical near-zero raw rows, retaining immutable matrix IDs."""
    beta,d,alpha=variant
    key=beta_key(beta)
    with np.load(Path(root)/"factors"/key/"svd_factors.npz",allow_pickle=False) as f:
        U=f["U"][:,:d].astype(np.float64)
        s=f["s"][:d].astype(np.float64)
    with np.load(Path(root)/"ppmi"/key/"support.npz",allow_pickle=False) as f:
        support=f["row_supported"].astype(bool)
    if U.shape!=(len(support),d) or len(s)!=d or np.any(s<=0) or not np.isfinite(U).all():
        raise ValueError("Invalid factors or unavailable rank")
    W=U*(s**alpha)
    norm=np.linalg.norm(W,axis=1)
    positive=support & (norm>0) & np.isfinite(norm)
    if not positive.any():
        raise ValueError("No positive supported embedding norms")
    median=float(np.median(norm[positive]))
    threshold=rtol*median
    valid=positive & (norm>=threshold)
    # No unit vectors manufactured for excluded terms.
    unit=np.zeros(W.shape,dtype=np.float32)
    unit[valid]=(W[valid]/norm[valid,None]).astype(np.float32)
    return unit,norm,valid,dict(median_positive_norm=median,near_zero_threshold=threshold,
        unsupported=int((~support).sum()),near_zero=int((support & ~valid).sum()),
        valid=int(valid.sum()),threshold_sensitivity={str(t):int((support & (norm<t*median)).sum())
             for t in (1e-8,1e-6,1e-4)})


def weak_projection_diagnostics(root,variant,norm,valid,records,limit=20):
    """Sample actual row projections; inspect small bipartite blocks of excluded IDs."""
    from scipy.sparse.csgraph import connected_components
    beta,d,alpha=variant
    key=beta_key(beta)
    with np.load(Path(root)/"factors"/key/"svd_factors.npz",allow_pickle=False) as f:
        U=f["U"][:,:d].astype(np.float64);s=f["s"][:d].astype(np.float64)
        Vt=f["Vt"][:d].astype(np.float64)
        cutoff=float(f["s"][-1])
    M=sparse.load_npz(Path(root)/"ppmi"/key/"ppmi.npz")
    excluded=np.flatnonzero(~valid)[:100]
    selected=np.unique(np.r_[excluded,np.argsort(norm,kind="stable")[:limit]])
    R=M[selected].astype(np.float64)
    e=np.asarray(R.power(2).sum(axis=1)).ravel()
    z=R@Vt.T
    z_hat=U[selected]*s
    rows=[]
    for j,k in enumerate(selected):
        cols=M[k].indices
        rows.append(dict(matrix_id=int(k),lemma=records[k][2],train_count=int(records[k][4]),
                         valid=bool(valid[k]),norm=float(norm[k]),ppmi_nnz=int(len(cols)),
                         rho=float(np.sum(z[j]**2)/e[j]) if e[j]>0 else None,
                         local_error=float(np.linalg.norm(z[j]-z_hat[j])/np.sqrt(e[j])) if e[j]>0 else None,
                         contexts=[records[c][2] for c in cols[:12]],
                         context_list_truncated=bool(len(cols)>12)))
    if len(excluded):
        B=M.astype(bool).astype(np.int8)
        G=sparse.bmat([[None,B],[B.T,None]],format="csr")
        count,labels=connected_components(G,directed=False)
        del B,G
        n=M.shape[0]
        sizes_word=np.bincount(labels[:n],minlength=count)
        sizes_ctx=np.bincount(labels[n:],minlength=count)
        by_id={row["matrix_id"]:row for row in rows}
        for k in excluded:
            label=labels[k]
            row=by_id[int(k)]
            row.update(component_words=int(sizes_word[label]),component_contexts=int(sizes_ctx[label]),
                       global_last_retained_sigma=cutoff)
            if 0<sizes_word[label]<=512 and 0<sizes_ctx[label]<=512:
                rr=np.flatnonzero(labels[:n]==label);cc=np.flatnonzero(labels[n:]==label)
                sig=np.linalg.svd(M[rr][:,cc].toarray().astype(np.float64),compute_uv=False)
                row["local_sigma_max"]=float(sig[0]) if len(sig) else 0.
    return dict(sample=rows,excluded_sample_limit=100,
                scope="direct sparse projection of weakest/excluded rows; no new fit")
