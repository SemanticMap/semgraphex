"""Stage A orchestration with bounded processes, immutable identity and Drive resume."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import scipy

from .artifacts import (fingerprint, sha, read_json, write_json, verify_stage,
                        local_writer)
from .config import CountConfig
from .corpus import (audit_catalogue, split_documents, export_corpus,
                     normalize_document, build_vocabulary)
from .counts import expected_pairs, cuda_info, count_document, aggregate_train, unique_pairs
from ..hypothesis.runner import _available_cpus, _available_memory_bytes, _git_revision
from ..text_joint_drive import JointDriveSync, _drive_writer


def resource_plan(workers="auto", device="auto", chunk_pairs=500_000):
    if device not in ("auto","cpu","cuda"):
        raise ValueError("Invalid backend")
    if type(chunk_pairs) is not int or chunk_pairs<1:
        raise ValueError("Invalid chunk_pairs")
    cpus=_available_cpus()
    available=_available_memory_bytes()
    if available<512*2**20:
        raise MemoryError("At least 512 MiB available RAM required")
    requested=cpus if workers=="auto" else int(workers)
    if requested<1:
        raise ValueError("workers must be positive")
    # Leave headroom for Python, mmap pages, SQL spill and the CUDA owner.
    workers=max(1,min(requested,cpus,int(available*0.55)//(512*2**20)))
    sql_mb=max(128,min(1024,int(available*0.4/workers/2**20)))
    aggregate_mb=max(128,min(4096,int(available*0.25/2**20)))
    gpu=cuda_info() if device!="cpu" else dict(available=False,free_bytes=0)
    if device=="cuda" and not gpu["available"]:
        raise RuntimeError("CUDA requested but unavailable")
    # Integer sort workspace is implementation-dependent; reserve 128 bytes
    # per pair and a large VRAM margin. No allocation proportional to V^2.
    if gpu["available"]:
        chunk_pairs=min(chunk_pairs,max(1,int(gpu["free_bytes"]*0.35)//128))
    chunk_pairs=min(chunk_pairs,max(1,sql_mb*2**20//256))
    if gpu["available"]:
        fixture=np.array([0,2,1,-1,0,2,2,1,0],dtype=np.int64)
        for lag in (1,3):
            cpu=list(unique_pairs(fixture,lag,3,4,"cpu"))
            gpu_result=list(unique_pairs(fixture,lag,3,4,"cuda"))
            if len(cpu)!=len(gpu_result) or any(not np.array_equal(a,b) or not np.array_equal(c,d)
                    for (a,c,_),(b,d,_) in zip(cpu,gpu_result)):
                raise RuntimeError("CUDA integer pair reduction differs from CPU reference")
        gpu["integer_parity_preflight"]=True
    return dict(cpus=cpus,available_ram_bytes=available,workers=workers,
                worker_sql_mb=sql_mb,aggregate_sql_mb=aggregate_mb,
                csr_budget_bytes=int(available*0.5),chunk_pairs=chunk_pairs,
                gpu=gpu,requested_device=device,aggregate_threads=cpus)


def _code_contract():
    import duckdb
    directory=Path(__file__).parent
    dependencies=[directory.parent/n for n in ("text_lexical.py","text_corpus_catalog.py",
                   "text_independent_graph.py","text_joint_colab.py","text_joint_drive.py")]
    paths=sorted(directory.glob("*.py"))+dependencies
    return dict(revision=_git_revision(),
                implementation_sha256=fingerprint({p.name:sha(p) for p in paths}),
                python=f"{sys.version_info.major}.{sys.version_info.minor}",
                duckdb=duckdb.__version__,numpy=np.__version__,scipy=scipy.__version__)


def _disjoint(a,b):
    a,b=Path(a).resolve(),Path(b).resolve()
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def _doc_dir(output,kind,d):
    return output/kind/fingerprint(d["document_key"])


def _run_jobs(function, jobs, workers, done, gpu_jobs=()):
    """Bound CPU processes; a single parent CUDA owner overlaps CPU jobs.

    Do not initialize CUDA in workers. Spawn is deliberate, not fork.
    """
    if not jobs:
        for j in gpu_jobs:
            done(function(j))
        return
    if workers==1 and not gpu_jobs:
        for job in jobs:
            done(function(job))
        return
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),
                             mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(function,j) for j in jobs]
        try:
            for job in gpu_jobs:
                done(function(job))
            for future in as_completed(futures):
                done(future.result())
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def run_stage_a(catalogue, output, *, config=CountConfig(), groups=None,
                workers="auto", device="auto", chunk_pairs=500_000,
                gpu_min_pairs=1_000_000, max_candidate_pairs=2_000_000_000,
                max_nnz=50_000_000, checkpoint_every=5, resume=False,
                drive_run_dir=None):
    """Run/resume exact corpus preparation; no SVD or held-out fitting."""
    if not isinstance(config,CountConfig):
        raise TypeError("Expected CountConfig")
    for value in (gpu_min_pairs,max_candidate_pairs,max_nnz,checkpoint_every):
        if type(value) is not int or value<1:
            raise ValueError("Execution budgets must be positive")
    catalogue=Path(catalogue).resolve(strict=True)
    output=Path(output).resolve()
    docs,roots,source=audit_catalogue(catalogue)
    if not _disjoint(output,catalogue) or any(not _disjoint(output,r) for r in roots):
        raise ValueError("Outputs must be outside source/cat paths")
    if drive_run_dir is not None and (not _disjoint(drive_run_dir,catalogue)
            or any(not _disjoint(drive_run_dir,r) for r in roots)):
        raise ValueError("Drive results must be outside source/cat paths")
    splits=split_documents(docs,config.fractions,config.seed,groups)
    split_by_key={s["document_key"]:s["split"] for s in splits}
    train=[d for d in docs if split_by_key[d["document_key"]]=="train"]
    primary_pairs=sum(expected_pairs(d["word_count"],config.window) for d in train)
    all_pairs=sum(expected_pairs(d["word_count"],config.max_lag) for d in train)
    if all_pairs>max_candidate_pairs:
        raise ValueError(f"Exact candidate pair budget exceeded: {all_pairs} > {max_candidate_pairs}; no clipping")
    if primary_pairs>np.iinfo(np.int64).max//2:
        raise OverflowError("Symmetric mass would overflow int64")
    contract=dict(schema="vector-stage-a-v1",science=config.scientific_contract(),
                  sources=source,splits=splits,code=_code_contract())
    identity=fingerprint(contract)
    runtime=resource_plan(workers,device,chunk_pairs)
    split_summary={name:dict(documents=sum(s["split"]==name for s in splits),
                             groups=len({s["group_id"] for s in splits if s["split"]==name}),
                             tokens=sum(s["word_count"] for s in splits if s["split"]==name))
                   for name in ("train","validation","test")}
    audit=dict(source_sha256=fingerprint(source),catalogue_sha256=sha(catalogue),
               documents=len(docs),tokens=sum(d["word_count"] for d in docs),
               archive_states={state:sum(d["archived_graph_state"]==state for d in docs)
                               for state in sorted({d["archived_graph_state"] for d in docs})},
               verified_scope="text, occurrences, assertions; not expanded edge archives",
               grouping="explicit supplied group map; otherwise exact text hash",
               split_summary=split_summary,raw_primary_train_pairs=primary_pairs,
               raw_max_lag_train_pairs=all_pairs)
    print(f"[vector A] {len(docs)} docs, {len(train)} train, {all_pairs:,} exact lag pairs; "
          f"{runtime['workers']} processes; GPU={runtime['gpu']['available']}",flush=True)
    with ExitStack() as stack:
        stack.enter_context(local_writer(output))
        sync=None
        if drive_run_dir is not None:
            sync=JointDriveSync(output,drive_run_dir)
            stack.enter_context(_drive_writer(sync.drive))
            latest=sync.latest()
            if latest is not None:
                if not resume:
                    raise FileExistsError("Drive run exists; use --resume")
                if not output.exists() or not any(output.iterdir()):
                    sync.restore()
                elif (not (output/"experiment.json").is_file()
                      or sha(output/"experiment.json")!=latest["experiment_sha256"]):
                    raise ValueError("Local/Drive experiment identity mismatch")
                elif latest["complete"] and not (output/"COMPLETED").is_file():
                    raise ValueError("Drive run complete; restore to an empty local output")
        if output.exists() and any(output.iterdir()):
            if not resume:
                raise FileExistsError("Run exists; use --resume")
            if read_json(output/"experiment.json")!=contract:
                raise ValueError("Run scientific identity changed; use a new RUN_ID")
        else:
            output.mkdir(parents=True,exist_ok=True)
            write_json(output/"experiment.json",contract)
        if (output/"COMPLETED").exists():
            report=verify_run(output)
            if sync is not None:
                sync.publish({"stage":"verified_completed"})
            return report
        # The source and runtime contract are frozen separately. Historical
        # resource reports are retained; CPU/CUDA integer parity permits resume.
        history_path=output/"runtime_history.json"
        history=read_json(history_path) if history_path.exists() else []
        history.append(dict(time_unix=time.time(),**runtime))
        write_json(history_path,history)
        corpus_id=fingerprint([identity,"corpus"])
        export_corpus(output/"corpus",corpus_id,docs,splits,audit,runtime["aggregate_sql_mb"])
        def checkpoint(stage, completed=None,total=None):
            event=dict(stage=stage,completed=completed,total=total)
            write_json(output/"progress.json",event)
            if sync is not None:
                sync.publish(event)
        checkpoint("corpus")
        # Each worker publishes a complete doc directory. On resume hashes
        # are checked before skipping; no private token data travels in IPC.
        token_ids={d["document_key"]:fingerprint([identity,"tokens",d["document_key"],
                     d["sources"]["occurrences.parquet"]["sha256"]]) for d in docs}
        token_jobs=[]
        normalized=0
        for d in docs:
            target=_doc_dir(output,"tokens",d)
            key=token_ids[d["document_key"]]
            if target.exists():
                verify_stage(target,key)
                normalized+=1
            else:
                token_jobs.append((d,str(target),key,runtime["worker_sql_mb"]))
        def token_done(meta):
            nonlocal normalized
            normalized+=1
            print(f"[tokens] {normalized}/{len(docs)}",flush=True)
            if normalized%checkpoint_every==0 or normalized==len(docs):
                checkpoint("tokens",normalized,len(docs))
        _run_jobs(normalize_document,token_jobs,runtime["workers"],token_done)
        checkpoint("tokens",len(docs),len(docs))
        vocab_id=fingerprint([identity,"vocabulary",[token_ids[d["document_key"]] for d in train]])
        vocab=output/"vocabulary"/"vocabulary.parquet"
        stats=build_vocabulary(output/"vocabulary",vocab_id,
                [_doc_dir(output,"tokens",d)/"frequencies.parquet" for d in train],
                config.min_count,runtime["aggregate_sql_mb"],runtime["aggregate_threads"])
        if stats["train_tokens"]!=split_summary["train"]["tokens"]:
            raise ValueError("Train vocabulary mass mismatch")
        checkpoint("vocabulary")
        # Count only train. Held-out normalized tokens remain available for
        # later frozen evaluation, without held-out co-occurrence statistics.
        count_ids={d["document_key"]:fingerprint([identity,"counts",token_ids[d["document_key"]],
                       vocab_id,config.max_lag]) for d in train}
        cpu_jobs=[];gpu_jobs=[];counted=0
        for d in train:
            target=_doc_dir(output,"counts",d)
            key=count_ids[d["document_key"]]
            if target.exists():
                verify_stage(target,key)
                counted+=1
                continue
            use_gpu=(runtime["gpu"]["available"] and
                      (device=="cuda" or expected_pairs(d["word_count"],config.max_lag)>=gpu_min_pairs))
            backend=("cuda" if device=="cuda" else "auto") if use_gpu else "cpu"
            job=(d,str(_doc_dir(output,"tokens",d)/"tokens.parquet"),str(vocab),
                 stats["types"],str(target),key,config.max_lag,runtime["chunk_pairs"],
                 runtime["worker_sql_mb"],backend)
            (gpu_jobs if use_gpu else cpu_jobs).append(job)
        remaining=sum(expected_pairs(j[0]["word_count"],config.max_lag)
                      for j in cpu_jobs+gpu_jobs)
        # Sorted integer shards and SQL spill require disk; no silent prefix.
        # This is a conservative preflight, not a promise of peak usage.
        if shutil.disk_usage(output).free < remaining*24+128*2**20:
            raise OSError("Insufficient scratch for exact lag shards; increase disk or choose a new explicit cohort")
        def count_done(meta):
            nonlocal counted
            counted+=1
            print(f"[counts] {counted}/{len(train)}; pairs={meta['pairs']:,}; "
                  f"backends={meta['backend_pairs']}",flush=True)
            if counted%checkpoint_every==0 or counted==len(train):
                checkpoint("counts",counted,len(train))
        # Reserve one CPU slot for the CUDA owner when CPU and GPU jobs overlap.
        cpu_workers=max(1,runtime["workers"]-int(bool(gpu_jobs)))
        _run_jobs(count_document,cpu_jobs,cpu_workers,count_done,gpu_jobs)
        checkpoint("counts",len(train),len(train))
        backend_pairs={}
        per_lag=[0]*config.max_lag
        for d in train:
            target=_doc_dir(output,"counts",d)
            m=verify_stage(target,count_ids[d["document_key"]])
            for k,n in m["metadata"]["backend_pairs"].items():
                backend_pairs[k]=backend_pairs.get(k,0)+n
            for i,n in enumerate(m["metadata"]["lag_totals"]):
                per_lag[i]+=n
        if sum(per_lag)!=all_pairs or sum(per_lag[:config.window])!=primary_pairs:
            raise ValueError("Corpus lag mass mismatch")
        matrix_id=fingerprint([identity,"matrix",vocab_id,
                               [count_ids[d["document_key"]] for d in train]])
        matrix=aggregate_train(output/"matrices",matrix_id,
                  [_doc_dir(output,"counts",d)/"lag_counts.parquet" for d in train],
                  vocab,stats["eligible_types"],config.window,primary_pairs,
                  max_nnz,runtime["csr_budget_bytes"],runtime["aggregate_sql_mb"],
                  runtime["aggregate_threads"])
        checkpoint("matrices")
        # Reverify immutable compact sources after processing.
        _,_,final_source=audit_catalogue(catalogue)
        if final_source!=source:
            raise ValueError("Source changed during run")
        stages={"corpus":corpus_id,"vocabulary":vocab_id,"matrices":matrix_id}
        stages.update({_doc_dir(output,"tokens",d).relative_to(output).as_posix():
                       token_ids[d["document_key"]] for d in docs})
        stages.update({_doc_dir(output,"counts",d).relative_to(output).as_posix():
                       count_ids[d["document_key"]] for d in train})
        report=dict(schema="vector-stage-a-report-v1",identity=identity,
                    split_summary=split_summary,vocabulary=stats,matrix=matrix,
                    documents=len(docs),train_documents=len(train),lag_totals=per_lag,
                    backend_pairs=backend_pairs,raw_counts_train_only=True,
                    data_status="prepared" if matrix["eligible_forward_pairs"] else "no_eligible_pairs",
                    evidence_status="not_tested",
                    note="Stage A only: no SVD, hierarchy or held-out evaluation")
        write_json(output/"report.json",report)
        write_json(output/"manifest.json",dict(identity=identity,
                    experiment_sha256=sha(output/"experiment.json"),report_sha256=sha(output/"report.json"),
                    stages={p:dict(identity=i,manifest_sha256=sha(output/p/"manifest.json"))
                            for p,i in sorted(stages.items())}))
        write_json(output/"COMPLETED",dict(manifest_sha256=sha(output/"manifest.json")))
        verified=verify_run(output)
        checkpoint("COMPLETED",len(stages),len(stages))
        return verified


def verify_run(output):
    """Verify every declared stage and final contract, including completed resumes."""
    output=Path(output)
    marker=read_json(output/"COMPLETED")
    manifest=read_json(output/"manifest.json")
    if marker["manifest_sha256"]!=sha(output/"manifest.json"):
        raise ValueError("Run completion hash mismatch")
    if (manifest["experiment_sha256"]!=sha(output/"experiment.json")
            or manifest["report_sha256"]!=sha(output/"report.json")):
        raise ValueError("Run contract/report hash mismatch")
    contract=read_json(output/"experiment.json")
    report=read_json(output/"report.json")
    if manifest["identity"]!=fingerprint(contract) or report["identity"]!=manifest["identity"]:
        raise ValueError("Run identity mismatch")
    expected={"corpus","vocabulary","matrices"}
    expected.update("tokens/"+fingerprint(d["document_key"]) for d in contract["sources"]["documents"])
    expected.update("counts/"+fingerprint(d["document_key"]) for d in contract["splits"] if d["split"]=="train")
    if set(manifest["stages"])!=expected:
        raise ValueError("Run stage inventory mismatch")
    for path,entry in manifest["stages"].items():
        if sha(output/path/"manifest.json")!=entry["manifest_sha256"]:
            raise ValueError("Stage manifest hash mismatch")
        verify_stage(output/path,entry["identity"])
    return report
