"""Stage B orchestration, immutable lineage and verified resume."""
from contextlib import ExitStack
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time

import numpy as np
from scipy import sparse
import scipy
import sklearn

from .artifacts import fingerprint, sha, read_json, write_json, verify_stage, stage_directory, local_writer
from .counts import cuda_info
from .svd_config import SVDConfig, beta_key
from .svd_input import prepare_a_input, verify_a_projection, load_stage_a
from .svd import (ppmi_csr, compute_svd, finish_svd, export_embedding, cuda_preflight,
                  cpu_randomized, cuda_randomized)
from .svd_pipeline import run_pipeline, publish_stage
from .svd_geometry import audit_primary, audit_grid
from ..hypothesis.runner import _available_cpus, _available_memory_bytes, _git_revision
from ..text_joint_drive import JointDriveSync, _drive_writer


def _disjoint(a,b):
    a,b=Path(a).resolve(),Path(b).resolve()
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def estimate_resources(shape,nnz,forward_nnz,config):
    m,n=shape
    width=min(config.rank_max+config.oversampling,m,n)
    scalar=np.dtype(config.dtype).itemsize
    # Include retained X, CSR/transpose float64 audit copies, QR workspaces,
    # bounded residual workers and geometry feature-Grams. Never assume that
    # float64 GPU factors occupy the same memory as float32 ones.
    geometry_sample=min(config.audit_sample,m)
    geometry=8*(4*geometry_sample*width+4*width*width+3*64*geometry_sample)
    cpu=max(64*(nnz+forward_nnz),96*nnz+(12*scalar+32)*(m+n)*width)+640*2**20+geometry
    gpu=2*(scalar+8)*nnz+8*scalar*(m+n)*width+256*2**20
    # During resident audit, fit range-finder intermediates have been released,
    # but original device CSR/factors coexist with their FP64 versions.
    gpu_audit=gpu+24*nnz+24*(m+n)*width+256*2**20
    # Up to three in-flight variants: prior CPU finish, current device fit,
    # one prefetched PPMI. Include extra CSR/factors, compression/temp buffers.
    pipeline_extra=2*(scalar+8)*nnz+4*scalar*(m+n)*width+256*2**20
    disk=len(config.betas)*(20*nnz+2*scalar*(m+n)*(config.rank_max+2*config.primary_rank))+128*2**20
    return dict(estimated_cpu_bytes=int(cpu),estimated_gpu_bytes=int(gpu),
                estimated_gpu_audit_bytes=int(gpu_audit),
                estimated_pipeline_cpu_bytes=int(cpu+pipeline_extra),
                estimated_disk_bytes=int(disk),sketch_width=int(width),
                numerical_itemsize=int(scalar))


def runtime_plan(shape,nnz,forward_nnz,config,threads,device,frozen_backend=None,
                 audit_device="auto",pipeline="auto"):
    if device not in ("auto","cpu","cuda") or audit_device not in ("auto","cpu","cuda"):
        raise ValueError("Invalid SVD/audit backend")
    if pipeline not in ("auto","on","off"):
        raise ValueError("Invalid pipeline mode")
    cpus=_available_cpus()
    workers=cpus if threads=="auto" else int(threads)
    if workers<1:
        raise ValueError("threads must be positive")
    workers=min(cpus,workers)
    ram=_available_memory_bytes()
    estimates=estimate_resources(shape,nnz,forward_nnz,config)
    if estimates["estimated_cpu_bytes"]>ram*0.75:
        raise MemoryError(f"Stage B RAM preflight failed: estimate={estimates['estimated_cpu_bytes']}, available={ram}")
    gpu=cuda_info() if device!="cpu" and frozen_backend!="cpu" else dict(available=False,free_bytes=0)
    requested=frozen_backend or device
    backend="cpu";reason=None;preflight=None
    if requested in ("auto","cuda"):
        if not gpu["available"]:
            reason="CUDA unavailable"
        elif estimates["estimated_gpu_bytes"]>gpu["free_bytes"]*0.70:
            reason="CUDA memory preflight failed"
        else:
            try:
                preflight=cuda_preflight(config.dtype)
                backend="cuda"
            except (RuntimeError,ImportError,OSError) as exc:
                reason=f"CUDA sparse preflight failed: {type(exc).__name__}: {exc}"
        if requested=="cuda" and backend!="cuda":
            raise RuntimeError(reason or "Frozen CUDA backend unavailable")
    audit_policy=audit_device
    audit_reason=None
    if backend!="cuda":
        if audit_device=="cuda":
            raise RuntimeError("CUDA resident audit requires CUDA factorization")
        audit_policy="cpu"
        audit_reason="CPU factorization"
    elif audit_device!="cpu" and estimates["estimated_gpu_audit_bytes"]>gpu["free_bytes"]*0.70:
        if audit_device=="cuda":
            raise MemoryError("FP64 resident audit exceeds CUDA memory preflight")
        audit_policy="cpu"
        audit_reason="FP64 audit memory preflight; use CPU audit"
    enabled=False
    pipeline_reason=None
    if pipeline=="off":
        pipeline_reason="explicitly disabled"
    elif backend!="cuda":
        pipeline_reason="CPU solver uses sequential execution"
    elif len(config.betas)<2:
        pipeline_reason="only one beta"
    elif workers<3:
        pipeline_reason="requires at least three CPU slots"
    elif estimates["estimated_pipeline_cpu_bytes"]>ram*0.75:
        pipeline_reason="pipeline RAM preflight failed"
    else:
        enabled=True
    if pipeline=="on" and not enabled:
        raise RuntimeError("Requested pipeline unavailable: "+str(pipeline_reason))
    prep_threads=min(8,max(1,(workers-1)//3)) if enabled else min(8,workers)
    post_threads=max(1,workers-1-prep_threads) if enabled else workers
    return dict(backend=backend,requested_device=device,threads=workers,
                available_cpus=cpus,available_ram_bytes=ram,estimates=estimates,
                gpu=gpu,cuda_preflight=preflight,auto_cpu_reason=reason,
                requested_audit_device=audit_device,audit_policy=audit_policy,
                audit_policy_reason=audit_reason,requested_pipeline=pipeline,
                pipeline_enabled=enabled,pipeline_reason=pipeline_reason,
                prep_threads=prep_threads,post_threads=post_threads)


def _code_contract(backend):
    directory=Path(__file__).parent
    paths=[directory/n for n in ("svd.py","svd_config.py","svd_input.py",
                                 "svd_geometry.py","svd_runner.py","svd_pipeline.py","artifacts.py")]
    versions=dict(python=f"{sys.version_info.major}.{sys.version_info.minor}",
                  numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                  duckdb=importlib.metadata.version("duckdb"))
    if backend=="cuda":
        import torch
        versions.update(torch=str(torch.__version__),cuda=torch.version.cuda)
    return dict(revision=_git_revision(),implementation_sha256=fingerprint({p.name:sha(p) for p in paths}),
                versions=versions)


def _rss_peak_bytes():
    try:
        import resource
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if platform.system()=="Darwin" else value*1024)
    except (ImportError,AttributeError):
        return None


def _reference_sample(M):
    """Select a nonempty training-derived submatrix without fitting."""
    row_n=np.diff(M.indptr)
    col_n=np.bincount(M.indices,minlength=M.shape[1])
    rows=np.argsort(-row_n,kind="stable")[:min(128,M.shape[0])]
    cols=np.argsort(-col_n,kind="stable")[:min(128,M.shape[1])]
    row_slice=M[rows]
    tiny=row_slice[:,cols].tocsr()
    selection="global_degree"
    if not tiny.nnz and M.nnz:
        # High-degree rows and high-degree columns can lie in disjoint
        # bipartite rectangles. An empty intersection is not a failed SVD.
        local_n=np.bincount(row_slice.indices,minlength=M.shape[1])
        cols=np.argsort(-local_n,kind="stable")[:min(128,M.shape[1])]
        tiny=row_slice[:,cols].tocsr()
        selection="selected_row_support_fallback"
    if not tiny.nnz:
        raise ValueError("Training reference submatrix is empty")
    return tiny,selection


def _submatrix_reference(M,config,backend,threads,*,sample=None,cuda_singular=None):
    """Independent exact CPU reference; CUDA work stays on the owner thread."""
    tiny,selection=_reference_sample(M) if sample is None else sample
    ref=np.linalg.svd(tiny.toarray().astype(np.float64),compute_uv=False)
    k=min(16,int(np.sum(ref>ref[0]*config.rank_rtol)))
    if k<1:
        raise ValueError("No reference singular values")
    U,s,Vt=cpu_randomized(tiny,k,max(tiny.shape),0,config.seed,threads)
    cpu_err=float(np.linalg.norm(s.astype(np.float64)-ref[:k])/np.linalg.norm(ref[:k]))
    cuda_err=None
    if backend=="cuda":
        if cuda_singular is None:
            (_,values,_),_=cuda_randomized(tiny,k,max(tiny.shape),0,config.seed)
        else:
            values=cuda_singular[:k]
        cuda_err=float(np.linalg.norm(values.astype(np.float64)-ref[:k])/np.linalg.norm(ref[:k]))
    tol=1e-4 if config.dtype=="float32" else 1e-9
    if cpu_err>tol or (cuda_err is not None and cuda_err>tol):
        raise ValueError("Training submatrix numerical reference failed")
    return dict(shape=list(tiny.shape),nnz=int(tiny.nnz),rank=k,selection=selection,
                cpu_relative_singular_error=cpu_err,cuda_relative_singular_error=cuda_err,
                tolerance=tol,scope="small exact CPU reference, not full-matrix CPU/CUDA equivalence")


def _stage_id(identity,stage,key=None):
    return fingerprint([identity,stage,key])


def _expected_paths(contract):
    paths={"input"}
    for beta in contract["science"]["betas"]:
        key=beta_key(beta)
        paths.update((f"ppmi/{key}",f"factors/{key}",f"embeddings/{key}"))
    return paths


def verify_b(output):
    output=Path(output)
    marker=read_json(output/"COMPLETED")
    manifest=read_json(output/"manifest.json")
    contract=read_json(output/"experiment.json")
    report=read_json(output/"report.json")
    if (marker["manifest_sha256"]!=sha(output/"manifest.json")
            or manifest["identity"]!=fingerprint(contract)
            or manifest["experiment_sha256"]!=sha(output/"experiment.json")
            or manifest["report_sha256"]!=sha(output/"report.json")
            or report["identity"]!=manifest["identity"]
            or contract.get("schema")!="vector-stage-b-v1"
            or set(manifest["stages"])!=_expected_paths(contract)):
        raise ValueError("Stage B run manifest/identity mismatch")
    for path,entry in manifest["stages"].items():
        if sha(output/path/"manifest.json")!=entry["manifest_sha256"]:
            raise ValueError("Stage B stage manifest mismatch")
        verify_stage(output/path,entry["identity"])
    return report


def load_variant(output,beta,rank,alpha):
    """Load any available configured rank/alpha from verified factors, no refit."""
    output=Path(output)
    report=verify_b(output)
    key=beta_key(beta)
    config=read_json(output/"experiment.json")["science"]
    if beta not in config["betas"] or rank not in config["ranks"] or alpha not in config["alphas"]:
        raise ValueError("Variant not in frozen experiment grid")
    if not report["variants"][key]["factor_audit"]["numerical_pass"]:
        raise ValueError("Factorization did not pass numerical gate")
    with np.load(output/"factors"/key/"svd_factors.npz",allow_pickle=False) as f:
        U,s,Vt=f["U"],f["s"],f["Vt"]
    with np.load(output/"ppmi"/key/"support.npz",allow_pickle=False) as f:
        return export_embedding(U,s,Vt,rank,alpha,f["row_supported"],f["col_supported"])


def run_stage_b(stage_a,output,*,stage_a_drive=None,input_cache=None,drive_run_dir=None,
                config=SVDConfig(),device="auto",threads="auto",resume=False,
                audit_device="auto",pipeline="auto"):
    if not isinstance(config,SVDConfig):
        raise TypeError("Expected SVDConfig")
    output=Path(output).resolve()
    cache=Path(input_cache or output.parent/"stage-a-input-cache").resolve()
    for other in (stage_a,stage_a_drive,cache,drive_run_dir):
        if other is not None and not _disjoint(output,other):
            raise ValueError("Stage B output must be disjoint from inputs/cache/Drive output")
    if drive_run_dir is not None:
        for other in (stage_a,stage_a_drive,cache):
            if other is not None and not _disjoint(drive_run_dir,other):
                raise ValueError("Stage B Drive output must be disjoint from Stage A")
    root,source=prepare_a_input(stage_a,stage_a_drive,cache)
    if not _disjoint(output,root):
        raise ValueError("Stage B output overlaps Stage A")
    a=source["report"]
    ma=a["matrix"]
    n=int(ma["matrix_size"])
    with ExitStack() as stack:
        stack.enter_context(local_writer(output))
        sync=None
        if drive_run_dir is not None:
            sync=JointDriveSync(output,drive_run_dir)
            stack.enter_context(_drive_writer(sync.drive))
            latest=sync.latest()
            if latest is not None:
                if not resume:
                    raise FileExistsError("Stage B Drive run exists; use --resume")
                if not output.exists() or not any(output.iterdir()):
                    sync.restore()
                elif (not (output/"experiment.json").is_file()
                      or sha(output/"experiment.json")!=latest["experiment_sha256"]):
                    raise ValueError("Stage B local/Drive experiment mismatch")
                elif latest["complete"] and not (output/"COMPLETED").is_file():
                    raise ValueError("Drive run complete; restore to empty local output")
        existing=None
        if output.exists() and any(output.iterdir()):
            if not resume:
                raise FileExistsError("Stage B run exists; use --resume")
            existing=read_json(output/"experiment.json")
            if (existing["source"]!=source or existing["science"]!=config.scientific_contract()
                    or existing["schema"]!="vector-stage-b-v1"
                    or existing.get("requested_audit_device")!=audit_device
                    or device!="auto" and existing["backend"]!=device):
                raise ValueError("Stage B scientific identity changed; use a new RUN_ID")
            if (output/"COMPLETED").is_file():
                report=verify_b(output)
                if sync is not None:
                    sync.publish({"stage":"verified_completed"})
                return report
        runtime=runtime_plan((n,n),ma["symmetric_nnz"],ma["forward_nnz"],config,threads,device,
                             existing["backend"] if existing else None,
                             audit_device=audit_device,pipeline=pipeline)
        backend=runtime["backend"]
        contract=dict(schema="vector-stage-b-v1",science=config.scientific_contract(),
                      source=source,backend=backend,requested_audit_device=audit_device,code=_code_contract(backend),
                      scope="train-only; no held-out fitting or hierarchy tests")
        if existing and existing!=contract:
            raise ValueError("Stage B code/numerical environment changed; use a new RUN_ID")
        identity=fingerprint(contract)
        output.mkdir(parents=True,exist_ok=True)
        if not existing:
            write_json(output/"experiment.json",contract)
        if shutil.disk_usage(output).free < runtime["estimates"]["estimated_disk_bytes"]:
            raise OSError("Insufficient SSD for Stage B artifacts")
        history_path=output/"runtime_history.json"
        history=read_json(history_path) if history_path.exists() else []
        history.append(dict(time_unix=time.time(),**runtime))
        write_json(history_path,history)
        (output/"FAILED.json").unlink(missing_ok=True)
        print(f"[vector B] {n:,} x {n:,}; {ma['symmetric_nnz']:,} entries; "
              f"backend={backend}; audit={runtime['audit_policy']}; "
              f"pipeline={runtime['pipeline_enabled']}; threads={runtime['threads']}",flush=True)
        stages={"input":_stage_id(identity,"input")}
        for beta in config.betas:
            key=beta_key(beta)
            for name in ("ppmi","factors","embeddings"):
                stages[name+"/"+key]=_stage_id(identity,name,key)
        publish_lock=threading.Lock()
        def checkpoint(stage,key=None):
            # One publisher at a time; no directory commit during snapshot scan.
            with publish_lock:
                event=dict(stage=stage,beta=key)
                write_json(output/"progress.json",event)
                if sync is not None:
                    sync.publish(event)
        def stage(name,key=None):
            relative=name if key is None else name+"/"+key
            return output/relative,stages[relative]
        started=time.monotonic()
        try:
            X,rows,cols,freq=load_stage_a(root,source)
            target,sid=stage("input")
            if target.exists():
                verify_stage(target,sid)
            else:
                with stage_directory(target,sid) as (work,meta):
                    shutil.copyfile(root/"vocabulary/vocabulary.parquet",work/"vocabulary.parquet")
                    shutil.copyfile(root/"corpus/splits.parquet",work/"splits.parquet")
                    np.save(work/"train_frequency.npy",freq,allow_pickle=False)
                    write_json(work/"stage_a_reference.json",source)
                    meta.update(matrix_size=n,source_x_sha256=source["x_sha256"])
                    if sha(work/"vocabulary.parquet")!=source["vocabulary_sha256"] or sha(work/"splits.parquet")!=source["splits_sha256"]:
                        raise ValueError("Stage A input changed during copying")
            checkpoint("input")
            def prepare(beta):
                key=beta_key(beta)
                target,sid=stage("ppmi",key)
                if target.exists():
                    p_audit=verify_stage(target,sid)["metadata"]
                    M=sparse.load_npz(target/"ppmi.npz")
                    with np.load(target/"support.npz",allow_pickle=False) as f:
                        row_ok,col_ok=f["row_supported"],f["col_supported"]
                else:
                    with publish_stage(target,sid,publish_lock) as (work,meta):
                        t=time.monotonic()
                        M,row_ok,col_ok,p_audit=ppmi_csr(X,beta,config.shift,config.dtype,
                                                         workers=runtime["prep_threads"])
                        p_audit["wall_seconds"]=time.monotonic()-t
                        sparse.save_npz(work/"ppmi.npz",M)
                        np.savez(work/"support.npz",row_supported=row_ok,col_supported=col_ok)
                        meta.update(p_audit)
                print(f"[PPMI {beta}] nnz={M.nnz:,}; zero rows={p_audit['zero_rows']}",flush=True)
                checkpoint("ppmi",key)
                return dict(beta=beta,key=key,M=M,row_ok=row_ok,col_ok=col_ok,p_audit=p_audit)

            def compute(task):
                # The only stage allowed to call CUDA. Return host arrays,
                # never device tensors, to the CPU finalizer.
                M,key=task["M"],task["key"]
                if not M.nnz:
                    return task
                target,sid=stage("factors",key)
                if target.exists():
                    task["factor"]=verify_stage(target,sid)["metadata"]
                    with np.load(target/"svd_factors.npz",allow_pickle=False) as f:
                        task["U"],task["s"],task["Vt"]=f["U"],f["s"],f["Vt"]
                    task["cached_factor"]=True
                else:
                    sample=_reference_sample(M)
                    cuda_singular=None
                    if backend=="cuda":
                        tiny,_=sample
                        # Full tiny sketch for comparison with exact CPU
                        # reference in finish(); CPU rank filtering happens there.
                        (_,cuda_singular,_),_=cuda_randomized(
                            tiny,min(16,*tiny.shape),max(tiny.shape),0,config.seed)
                    U,s,Vt,fit=compute_svd(M,config,backend,runtime["post_threads"],
                                           audit_policy=runtime["audit_policy"])
                    task.update(U=U,s=s,Vt=Vt,fit=fit,reference_sample=sample,
                                cuda_reference_singular=cuda_singular,cached_factor=False)
                return task

            def finish(task):
                beta,key=task["beta"],task["key"]
                M,row_ok,col_ok,p_audit=task["M"],task["row_ok"],task["col_ok"],task["p_audit"]
                if not M.nnz:
                    factor=dict(numerical_pass=False,skipped=True,rank=0,reason="no_positive_ppmi")
                    e_audit=dict(primary_available=False,reason="no_positive_ppmi",valid_words=0)
                    grid=dict(variants=[dict(rank=d,alpha=alpha,available=False,reason="no_positive_ppmi")
                                        for d in config.ranks for alpha in config.alphas])
                    for name,metadata,filename,payload in (
                            ("factors",factor,"skip.json",factor),
                            ("embeddings",e_audit,"grid_audit.json",grid)):
                        target,sid=stage(name,key)
                        if target.exists():
                            if verify_stage(target,sid)["metadata"]!=metadata:
                                raise ValueError("Empty-PPMI stage metadata mismatch")
                        else:
                            with publish_stage(target,sid,publish_lock) as (work,meta):
                                write_json(work/filename,payload)
                                meta.update(metadata)
                        checkpoint(name,key)
                    return key,dict(beta=beta,ppmi=p_audit,factor_audit=factor,
                                     primary_embedding=e_audit,ranks_energy_fraction={},
                                     available_ranks=[],grid_audit=grid["variants"])
                U,s,Vt=task["U"],task["s"],task["Vt"]
                target,sid=stage("factors",key)
                if task["cached_factor"]:
                    factor=task["factor"]
                else:
                    # Independent CPU dense SVD of the small reference;
                    # full CPU audit or sampled CPU triplet check runs here,
                    # overlapped with the next CUDA fit.
                    reference=_submatrix_reference(M,config,backend,runtime["post_threads"],
                        sample=task["reference_sample"],cuda_singular=task["cuda_reference_singular"])
                    U,s,Vt,factor=finish_svd(M,U,s,Vt,task["fit"],config,runtime["post_threads"])
                    factor["exact_reference"]=reference
                    factor["cpu_peak_rss_bytes"]=_rss_peak_bytes()
                    if not factor["numerical_pass"]:
                        write_json(output/"numerical_failure.json",dict(beta=beta,audit=factor))
                        raise ValueError("SVD numerical gate failed; inspect numerical_failure.json; new config/run may be needed")
                    with publish_stage(target,sid,publish_lock) as (work,meta):
                        np.savez(work/"svd_factors.npz",U=U,s=s,Vt=Vt)
                        np.save(work/"singular_values.npy",s,allow_pickle=False)
                        meta.update(factor)
                if not factor["numerical_pass"]:
                    raise ValueError("Stored SVD numerical gate failed")
                print(f"[SVD {beta}] rank={len(s)}; backend={factor['device']}; "
                      f"audit={factor['audit_backend']}; "
                      f"residual={max(factor['left_residual'],factor['right_residual']):.5g}",flush=True)
                checkpoint("factors",key)
                # The current sparse matrix is no longer needed by the worker.
                del M
                task.pop("M",None)
                target,sid=stage("embeddings",key)
                if target.exists():
                    e_audit=verify_stage(target,sid)["metadata"]
                    grid=read_json(target/"grid_audit.json")
                else:
                    with publish_stage(target,sid,publish_lock) as (work,meta):
                        if len(s)<config.primary_rank:
                            e_audit=dict(primary_available=False,reason="insufficient_numerical_rank",
                                         requested_primary_rank=config.primary_rank)
                            grid=dict(variants=[dict(rank=d,alpha=alpha,available=d<=len(s))
                                                for d in config.ranks for alpha in config.alphas])
                        else:
                            emb=export_embedding(U,s,Vt,config.primary_rank,config.primary_alpha,row_ok,col_ok)
                            e_audit=audit_primary(emb,freq)
                            e_audit.update(primary_available=True,rank=config.primary_rank,alpha=config.primary_alpha)
                            grid=audit_grid(U,s,Vt,row_ok,emb,config,runtime["post_threads"])
                            for name,value in emb.items():
                                np.save(work/(name+".npy"),value,allow_pickle=False)
                            del emb
                        write_json(work/"grid_audit.json",grid)
                        meta.update(e_audit)
                checkpoint("embeddings",key)
                ranks_energy={str(d):float(np.dot(s[:d].astype(np.float64),s[:d].astype(np.float64))
                                        /factor["frobenius_squared"]) for d in config.ranks if d<=len(s)}
                return key,dict(beta=beta,ppmi=p_audit,factor_audit=factor,primary_embedding=e_audit,
                                 ranks_energy_fraction=ranks_energy,available_ranks=[d for d in config.ranks if d<=len(s)],
                                 grid_audit=grid["variants"])

            pairs,pipeline_report=run_pipeline(config.betas,prepare,compute,finish,
                                                runtime["pipeline_enabled"])
            result=dict(pairs)
            pipeline_report.update(requested=runtime["requested_pipeline"],
                                   disabled_reason=runtime["pipeline_reason"],
                                   prep_threads=runtime["prep_threads"],post_threads=runtime["post_threads"])
            if verify_a_projection(root)!=source:
                raise ValueError("Stage A source changed during Stage B")
            if all(v["ppmi"]["nnz"]==0 for v in result.values()):
                status="no_positive_ppmi"
            else:
                status="prepared" if all(v["primary_embedding"]["primary_available"] and
                    v["primary_embedding"]["valid_words"]>1 for v in result.values()) else "rank_or_coverage_insufficient"
            report=dict(schema="vector-stage-b-report-v1",identity=identity,
                        stage_a_identity=source["stage_a_identity"],matrix_shape=[n,n],
                        backend=backend,source_verification_scope=source["verification_scope"],
                        variants=result,pipeline=pipeline_report,data_status=status,evidence_status="not_tested",
                        wall_seconds=time.monotonic()-started,cpu_peak_rss_bytes=_rss_peak_bytes(),
                        note="Stage B numerical preparation only; no hierarchy, dynamics or held-out prediction")
            write_json(output/"report.json",report)
            if set(stages)!=_expected_paths(contract):
                raise ValueError("Stage B stage inventory incomplete")
            write_json(output/"manifest.json",dict(identity=identity,
                       experiment_sha256=sha(output/"experiment.json"),report_sha256=sha(output/"report.json"),
                       stages={p:dict(identity=i,manifest_sha256=sha(output/p/"manifest.json"))
                               for p,i in sorted(stages.items())}))
            write_json(output/"COMPLETED",dict(manifest_sha256=sha(output/"manifest.json")))
            verified=verify_b(output)
            checkpoint("COMPLETED")
            return verified
        except BaseException as exc:
            write_json(output/"FAILED.json",dict(error_type=type(exc).__name__,message=str(exc)))
            if sync is not None:
                sync.publish({"stage":"failed"})
            raise
