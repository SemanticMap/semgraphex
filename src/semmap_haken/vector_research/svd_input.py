"""Read-only, hash-verified Stage A input, including a minimal Drive projection.

A completed Stage A snapshot is authoritative for B. Restore only root metadata,
corpus, vocabulary and matrices, not hundreds of token/count shards. This is
explicitly a selected-artifact verification, not a new audit of the full corpus.
"""
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy import sparse

from .artifacts import sha, read_json, fingerprint, verify_stage, local_writer
from ..text_joint_drive import JointDriveSync

ROOT_FILES = ("experiment.json", "manifest.json", "report.json", "COMPLETED")
STAGES = ("corpus", "vocabulary", "matrices")


def _root_contract(root):
    root = Path(root)
    manifest = read_json(root/"manifest.json")
    contract = read_json(root/"experiment.json")
    report = read_json(root/"report.json")
    marker = read_json(root/"COMPLETED")
    if (marker["manifest_sha256"] != sha(root/"manifest.json")
            or manifest["experiment_sha256"] != sha(root/"experiment.json")
            or manifest["report_sha256"] != sha(root/"report.json")
            or manifest["identity"] != fingerprint(contract)
            or report["identity"] != manifest["identity"]):
        raise ValueError("Stage A root hashes/identity mismatch")
    if (contract.get("schema") != "vector-stage-a-v1"
            or report.get("schema") != "vector-stage-a-report-v1"
            or report.get("data_status") != "prepared"
            or report.get("raw_counts_train_only") is not True):
        raise ValueError("Stage A is not a completed train-only prepared run")
    expected = set(STAGES)
    expected.update("tokens/"+fingerprint(d["document_key"]) for d in contract["sources"]["documents"])
    expected.update("counts/"+fingerprint(d["document_key"]) for d in contract["splits"] if d["split"]=="train")
    if set(manifest["stages"]) != expected:
        raise ValueError("Stage A stage inventory mismatch")
    return contract, manifest, report


def verify_a_projection(root):
    root = Path(root)
    contract, manifest, report = _root_contract(root)
    for name in STAGES:
        entry = manifest["stages"][name]
        if sha(root/name/"manifest.json") != entry["manifest_sha256"]:
            raise ValueError("Stage A selected stage manifest mismatch")
        verify_stage(root/name, entry["identity"])
    return dict(stage_a_identity=manifest["identity"],
                stage_a_manifest_sha256=sha(root/"manifest.json"),
                stage_a_experiment_sha256=manifest["experiment_sha256"],
                stage_a_report_sha256=manifest["report_sha256"],
                x_sha256=sha(root/"matrices/X_train.npz"),
                vocabulary_sha256=sha(root/"vocabulary/vocabulary.parquet"),
                splits_sha256=sha(root/"corpus/splits.parquet"),
                verification_scope="Stage A root contract + corpus/vocabulary/matrices; no full token-shard audit",
                report=report)


def prepare_a_input(local, drive, cache):
    """Use existing verified local input, else restore a minimal immutable snapshot."""
    if local is not None:
        local = Path(local).resolve()
        if local.exists() and (not local.is_dir() or any(local.iterdir())):
            return local, verify_a_projection(local)
    if drive is None:
        raise FileNotFoundError("No complete local Stage A; provide its Drive run directory")
    cache = Path(cache).resolve()
    drive = Path(drive).resolve()
    if cache.is_relative_to(drive) or drive.is_relative_to(cache):
        raise ValueError("Stage A cache and Drive snapshot must be disjoint")
    # Read a single committed pointer. Blob digests are immutable; no writer
    # lock or source modification is needed to read a complete snapshot.
    sync = JointDriveSync(cache, drive)
    snap = sync.latest()
    if not snap or not snap["complete"]:
        raise ValueError("Stage A Drive snapshot is not complete")
    entries = snap["files"]
    if entries.get("experiment.json",{}).get("sha256") != snap["experiment_sha256"]:
        raise ValueError("Stage A Drive contract mismatch")
    if not all(name in entries for name in ROOT_FILES):
        raise ValueError("Incomplete Stage A root snapshot")
    names = sorted(name for name in entries if name in ROOT_FILES
                   or any(name.startswith(s+"/") for s in STAGES))
    for name in names:
        path = sync._relative(name)
        if name != path.as_posix() or (len(path.parts)>1 and
                (len(path.parts)!=2 or path.parts[0] not in STAGES)):
            raise ValueError("Unsafe Stage A projection path")
    digest=entries["manifest.json"]["sha256"]
    sync._blob(digest)  # validate content address before constructing local path
    target = cache / digest
    cache.mkdir(parents=True,exist_ok=True)
    with local_writer(target):
        if target.exists():
            info = verify_a_projection(target)
            if info["stage_a_manifest_sha256"] != entries["manifest.json"]["sha256"]:
                raise ValueError("Cached Stage A manifest differs from Drive")
            return target, info
        required = sum(int(entries[n]["size"]) for n in names)
        if shutil.disk_usage(cache).free < required+128*2**20:
            raise OSError("Insufficient SSD space for Stage A projection")
        with tempfile.TemporaryDirectory(prefix=".a-input-",dir=cache) as tmp:
            root = Path(tmp)/"input"
            root.mkdir()
            for name in names:
                meta = entries[name]
                src = sync._blob(meta["sha256"])
                dst = root/name
                dst.parent.mkdir(parents=True,exist_ok=True)
                if src.stat().st_size != meta["size"]:
                    raise ValueError("Stage A Drive blob size mismatch")
                shutil.copyfile(src,dst)
                if sha(dst)!=meta["sha256"]:
                    raise ValueError("Stage A Drive blob checksum mismatch")
            info = verify_a_projection(root)
            if info["stage_a_manifest_sha256"] != entries["manifest.json"]["sha256"]:
                raise ValueError("Stage A restored manifest mismatch")
            os.replace(root,target)
    return target, info


def _validate_count_csr(matrix, shape):
    if (not sparse.isspmatrix_csr(matrix) or matrix.shape != shape
            or not np.issubdtype(matrix.dtype,np.integer) or not matrix.has_canonical_format):
        raise ValueError("Expected canonical integer CSR counts with declared shape")
    matrix.check_format(full_check=True)
    if matrix.nnz and np.any(matrix.data<=0):
        raise ValueError("Counts must be strictly positive at stored entries")


def load_stage_a(root, info):
    """Check matrix/vocabulary alignment, exact conservation and train scope."""
    import duckdb
    root = Path(root)
    a = info["report"]
    ma = a["matrix"]
    n = int(ma["matrix_size"])
    if n < 1 or n != a["vocabulary"]["eligible_types"]:
        raise ValueError("Invalid Stage A matrix/vocabulary shape")
    X = sparse.load_npz(root/"matrices/X_train.npz")
    C = sparse.load_npz(root/"matrices/train_forward.npz")
    _validate_count_csr(X,(n,n))
    _validate_count_csr(C,(n,n))
    if (X.nnz!=ma["symmetric_nnz"] or C.nnz!=ma["forward_nnz"]
            or ma["symmetric_mass"]>np.iinfo(np.int64).max
            or ma["symmetric_mass"]!=2*ma["eligible_forward_pairs"]
            or ma["raw_primary_pairs"]!=ma["eligible_forward_pairs"]+ma["dropped_forward_pairs"]):
        raise ValueError("Stage A count metadata mismatch")
    if int(C.sum())!=ma["eligible_forward_pairs"] or int(X.sum())!=ma["symmetric_mass"]:
        raise ValueError("Stage A count mass mismatch")
    sym=(C+C.T).tocsr()
    sym.sort_indices()
    if (not np.array_equal(sym.indptr,X.indptr)
            or not np.array_equal(sym.indices,X.indices)
            or not np.array_equal(sym.data,X.data)):
        raise ValueError("Stage A X differs from C+C.T")
    del C,sym
    rows=np.asarray(X.sum(axis=1)).ravel()
    cols=np.asarray(X.sum(axis=0)).ravel()
    with np.load(root/"matrices/margins.npz",allow_pickle=False) as m:
        if (not np.array_equal(rows,m["rows"]) or not np.array_equal(cols,m["cols"])
                or int(m["total"])!=int(rows.sum())):
            raise ValueError("Stage A margin mismatch")
    if int(np.count_nonzero(rows==0))!=ma["zero_rows"]:
        raise ValueError("Stage A zero row count mismatch")
    contract,_,_=_root_contract(root)
    with duckdb.connect() as db:
        v=str(root/"vocabulary/vocabulary.parquet")
        ids=db.execute("""SELECT matrix_id,term_id,train_count FROM read_parquet(?)
                    WHERE eligible ORDER BY matrix_id""",[v]).fetchall()
        total, tokens = db.execute("SELECT count(*),sum(train_count) FROM read_parquet(?)",[v]).fetchone()
        split_path=str(root/"corpus/splits.parquet")
        splits=db.execute("""SELECT split,count(*),sum(word_count) FROM read_parquet(?)
                     GROUP BY split""",[split_path]).fetchall()
        exact_splits=db.execute("""SELECT document_key,group_id,split,word_count
                    FROM read_parquet(?) ORDER BY document_key""",[split_path]).fetchall()
    expected_splits=sorted((d["document_key"],d["group_id"],d["split"],d["word_count"])
                           for d in contract["splits"])
    if exact_splits!=expected_splits:
        raise ValueError("Stage A frozen split differs from split table")
    groups={}
    for _,g,s,_ in exact_splits:
        groups.setdefault(g,set()).add(s)
    if any(len(x)!=1 for x in groups.values()):
        raise ValueError("Stage A document group leakage")
    if (len(ids)!=n or any(r[0]!=i for i,r in enumerate(ids))
            or len({r[1] for r in ids})!=n or any(r[2]<a["vocabulary"]["min_count"] for r in ids)
            or total!=a["vocabulary"]["types"] or tokens!=a["vocabulary"]["train_tokens"]):
        raise ValueError("Stage A vocabulary ID/count mismatch")
    for name, count, mass in splits:
        if (count!=a["split_summary"][name]["documents"]
                or mass!=a["split_summary"][name]["tokens"]):
            raise ValueError("Stage A split summary mismatch")
    freq=np.array([r[2] for r in ids],dtype=np.int64)
    if int(freq.sum())!=a["vocabulary"]["eligible_train_tokens"]:
        raise ValueError("Stage A eligible token mass mismatch")
    return X, rows, cols, freq
