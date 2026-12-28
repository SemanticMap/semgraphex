"""Stage C pilot: verified common support, Wishart, graph-tool, matching.

No null ensembles, held-out model selection, dynamics or self-similarity
claims. All results are private local/Drive experiment artifacts.
"""
from contextlib import ExitStack
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import numpy as np
from scipy import sparse
import scipy
import sklearn
from sklearn.metrics import adjusted_rand_score

from .artifacts import fingerprint,sha,read_json,write_json,verify_stage,stage_directory,local_writer
from .hierarchy_config import HierarchyConfig,variant_key
from .hierarchy_input import prepare_inputs,load_vocabulary,read_word_variant,weak_projection_diagnostics
from .geometry import exact_knn,union_affinity,text_graph
from .partitions import noise_singletons,recursive_wishart,wishart_sweep,direct_lineages,block_statistics
from .hierarchy_export import export_population,export_analysis
from .svd_config import beta_key
from .svd_input import verify_a_projection
from .svd_runner import verify_b
from .svd_pipeline import publish_stage
from .counts import cuda_info
from . import sbm
from ..hypothesis.runner import _available_cpus,_available_memory_bytes,_git_revision
from ..text_joint_drive import JointDriveSync,_drive_writer


def _disjoint(a,b):
    a,b=Path(a).resolve(),Path(b).resolve()
    return not(a.is_relative_to(b) or b.is_relative_to(a))


def _graph_specs(config):
    if not config.nsbm:
        return []
    variants=config.keys if config.nsbm_all_geometry else [config.primary_key]
    result=[dict(name="text",stage="text",edge_file="edges.npy",directed=True)]
    for key in variants:
        ks=config.graph_ks if config.nsbm_all_geometry else (config.primary_graph_k,)
        for k in ks:
            result.append(dict(name=f"{key}_k{k}",stage=f"geometry/{key}",
                               edge_file=f"edges_k{k}.npy",directed=False,k=k,variant=key))
    return result


def _stage_names(config):
    names=["population","text","analysis"]
    for key in config.keys:
        names += [f"geometry/{key}",f"wishart/{key}"]
    for g in _graph_specs(config):
        for kind in ("flat","nested"):
            for seed in range(config.seed,config.seed+config.restarts):
                names.append(f"sbm/{g['name']}/{kind}_{seed}")
    return sorted(names)


def _environment_contract(backend,gt):
    root=Path(__file__).parent
    filenames=("hierarchy_config.py","hierarchy_input.py","geometry.py","partitions.py",
               "compare.py","semantics.py","sbm.py","sbm_worker.py","hierarchy_export.py",
               "hierarchy_runner.py","hierarchy_cli.py","artifacts.py","svd_input.py",
               "svd_runner.py","svd.py","svd_pipeline.py")
    paths=[root/name for name in filenames]+[root.parent/"wishart_cluster.py",
                                            root.parent/"text_joint_drive.py"]
    versions=dict(python=f"{sys.version_info.major}.{sys.version_info.minor}",numpy=np.__version__,
                  scipy=scipy.__version__,sklearn=sklearn.__version__,
                  duckdb=importlib.metadata.version("duckdb"),graph_tool=gt)
    if backend=="cuda":
        import torch
        versions.update(torch=str(torch.__version__),cuda=torch.version.cuda)
    return dict(revision=_git_revision(),implementation_sha256=fingerprint({p.name:sha(p) for p in paths}),
                versions=versions)


def verify_c(output):
    output=Path(output)
    marker=read_json(output/"COMPLETED")
    manifest=read_json(output/"manifest.json")
    contract=read_json(output/"experiment.json")
    report=read_json(output/"report.json")
    if (marker["manifest_sha256"]!=sha(output/"manifest.json")
            or manifest["identity"]!=fingerprint(contract)
            or manifest["experiment_sha256"]!=sha(output/"experiment.json")
            or manifest["report_sha256"]!=sha(output/"report.json")
            or report["identity"]!=manifest["identity"] or contract["schema"]!="vector-stage-c-v1"
            or set(manifest["stages"])!=set(contract["expected_stages"])):
        raise ValueError("Stage C root manifest mismatch")
    for name,entry in manifest["stages"].items():
        p=output/name
        if sha(p/"manifest.json")!=entry["manifest_sha256"]:
            raise ValueError("Stage C stage manifest mismatch")
        verify_stage(p,entry["identity"])
    return report


def runtime_plan(source,config,threads,device,batch_size,sbm_workers):
    cpus=_available_cpus()
    threads=cpus if threads=="auto" else int(threads)
    if threads<1 or type(batch_size) is not int or batch_size<1:
        raise ValueError("Invalid CPU/tile resources")
    threads=min(cpus,threads)
    ram=_available_memory_bytes()
    ma=source["stage_a"]["report"]["matrix"]
    n=ma["matrix_size"]
    width=max(v[1] for v in config.variants)
    # Includes A validation, retained C/X, dense variant arrays, exact kNN
    # output, comparison and private export temporaries. No dense N^2.
    estimate=max(64*(ma["symmetric_nnz"]+ma["forward_nnz"]),
                 48*(ma["symmetric_nnz"]+ma["forward_nnz"])+64*n*width)+256*2**20
    if estimate>ram*.8:
        raise MemoryError(f"Stage C RAM preflight failed: estimated {estimate}, available {ram}")
    budget=max(32*n,min(512*2**20,int((ram-estimate)*.45)))
    if budget>ram-estimate:
        raise MemoryError("Insufficient tile workspace")
    gpu=cuda_info() if device!="cpu" else dict(available=False,free_bytes=0)
    if device not in ("auto","cpu","cuda"):
        raise ValueError("Invalid kNN device")
    if device=="cuda" and not gpu["available"]:
        raise RuntimeError("CUDA kNN requested but no GPU available")
    backend="cuda" if gpu["available"] and device!="cpu" else "cpu"
    if backend=="cuda" and int(gpu["free_bytes"])<4*n*width+32*n+128*2**20:
        if device=="cuda":
            raise MemoryError("Insufficient free VRAM for exact kNN")
        backend="cpu"
    gpu_budget=min(4*2**30,int(gpu.get("free_bytes",0)*.35)) if backend=="cuda" else 0
    # CPU-only exact sparse/dense query tiles remain bounded. Wishart workers
    # are spawn processes mapping the same neighbor arrays, not forked CUDA.
    wishart_workers=max(1,min(threads,len(config.wishart_ks),max(1,int((ram-estimate)*.5)//(256*2**20))))
    return dict(backend=backend,requested_device=device,threads=threads,available_cpus=cpus,
                available_ram_bytes=ram,estimated_cpu_bytes=int(estimate),tile_budget_bytes=int(budget),
                gpu_tile_budget_bytes=int(gpu_budget),
                query_batch_size=batch_size,wishart_workers=wishart_workers,sbm_workers=sbm_workers,gpu=gpu,
                sql_memory_mb=max(128,min(2048,int(ram*.15/2**20))))


def _save_wishart(work,key,geom,unit,freq,config,runtime,neighbors):
    direct=wishart_sweep(geom/"indices.npy",geom/"distances.npy",config,runtime["wishart_workers"])
    arrays={};direct_meta=[];recurse={}
    for k,(raw,meta) in direct.items():
        arrays[f"direct_{k}_raw"]=raw
        arrays[f"direct_{k}_full"]=noise_singletons(raw)
        direct_meta.append(meta)
    if unit is not None:
        for mode in config.recursive_modes:
            result=recursive_wishart(unit,freq,direct[config.primary_wishart_k][0],config,mode,neighbors)
            native_radii=[]
            for i,(level,raw) in enumerate(zip(result["levels"],result["raw_levels"])):
                arrays[f"{mode}_level_{i}"]=level;arrays[f"{mode}_raw_{i}"]=raw
                stats=block_statistics(unit,level,freq)
                for field in ("mass","token_mass","centroid_norm","rms_radius"):
                    arrays[f"{mode}_{field}_{i}"]=stats[field]
                native_radii.append(float(np.sqrt(np.average(stats["rms_radius"]**2,weights=stats["mass"]))))
            for i,parent in enumerate(result["parents"]):
                arrays[f"{mode}_parent_{i}"]=parent
            recurse[mode]=dict(level_count=len(result["levels"]),
                        blocks_by_level=[int(x.max())+1 for x in result["levels"]],
                        steps=result["steps"],stop_reason=result["stop_reason"],native_rms_radius_by_level=native_radii,
                        nested_by_construction=True)
    np.savez(work/"partitions.npz",**arrays)
    return dict(direct=direct_meta,recursive=recurse,
                raw_sparse_control=unit is None,variant=key,
                note="k sweep independent; recursion starts at primary k, noise promoted to singletons")


def _load_wishart(stage,key,meta,unit,config):
    families={};lineages=[]
    with np.load(stage/"partitions.npz",allow_pickle=False) as p:
        raw=[p[f"direct_{k}_raw"] for k in config.wishart_ks]
        levels=[p[f"direct_{k}_full"] for k in config.wishart_ks]
        families[f"wishart_{key}_direct"]=dict(levels=levels,raw=raw,nested=False,
                                               scales=[f"k{k}" for k in config.wishart_ks])
        for i,(a,b) in enumerate(zip(raw,raw[1:])):
            lineages.append((key,config.wishart_ks[i],config.wishart_ks[i+1],direct_lineages(a,b,unit)))
        for mode,info in meta["recursive"].items():
            levels=[p[f"{mode}_level_{i}"] for i in range(info["level_count"])]
            raw=[p[f"{mode}_raw_{i}"] for i in range(info["level_count"])]
            families[f"wishart_{key}_{mode}"]=dict(levels=levels,raw=raw,nested=True,
                                                  scales=[f"L{i}" for i in range(len(levels))])
    return families,lineages


def run_stage_c(stage_a,stage_b,output,*,stage_a_drive=None,stage_b_drive=None,input_cache=None,
                drive_run_dir=None,config=HierarchyConfig(),device="auto",threads="auto",
                batch_size=256,sbm_workers="auto",graph_tool_command=None,fit_timeout=0,
                max_sbm_edges=20_000_000,max_sparse_work=50_000_000_000,resume=False):
    if not isinstance(config,HierarchyConfig):
        raise TypeError("Expected HierarchyConfig")
    if any(type(x) is not int or x<1 for x in (max_sbm_edges,max_sparse_work)) or fit_timeout<0:
        raise ValueError("Invalid execution budgets")
    output=Path(output).resolve()
    cache=Path(input_cache or output.parent/"stage-c-input-cache").resolve()
    inputs=[p for p in (stage_a,stage_b,stage_a_drive,stage_b_drive) if p is not None]
    for p in [*inputs,cache,drive_run_dir]:
        if p is not None and not _disjoint(output,p):
            raise ValueError("Stage C output must be disjoint from all inputs/cache")
    if any(not _disjoint(cache,p) for p in inputs) or (drive_run_dir is not None and
            any(not _disjoint(drive_run_dir,p) for p in [*inputs,cache])):
        raise ValueError("Stage C cache/Drive output overlaps input")
    a,b,source=prepare_inputs(stage_a,stage_a_drive,stage_b,stage_b_drive,cache,config)
    if not all(_disjoint(output,p) for p in (a,b)):
        raise ValueError("Stage C output overlaps verified inputs")
    expected=_stage_names(config)
    command=list(graph_tool_command or [sys.executable])
    with ExitStack() as stack:
        stack.enter_context(local_writer(output))
        sync=None
        if drive_run_dir is not None:
            sync=JointDriveSync(output,drive_run_dir)
            stack.enter_context(_drive_writer(sync.drive))
            latest=sync.latest()
            if latest is not None:
                if not resume:
                    raise FileExistsError("Stage C Drive run exists; use --resume")
                if not output.exists() or not any(output.iterdir()):
                    sync.restore()
                elif (not (output/"experiment.json").is_file() or
                      sha(output/"experiment.json")!=latest["experiment_sha256"]):
                    raise ValueError("Stage C local/Drive identity mismatch")
                elif latest["complete"] and not (output/"COMPLETED").is_file():
                    raise ValueError("Drive run complete; restore to empty local output")
        existing=None
        if output.exists() and any(output.iterdir()):
            if not resume:
                raise FileExistsError("Stage C run exists; use --resume")
            existing=read_json(output/"experiment.json")
            if (existing["source"]!=source or existing["science"]!=config.contract()
                    or existing.get("schema")!="vector-stage-c-v1"
                    or device!="auto" and existing["backend"]!=device):
                raise ValueError("Stage C identity changed; use a new RUN_ID")
            if (output/"COMPLETED").is_file():
                report=verify_c(output)
                if sync is not None:
                    sync.publish({"stage":"verified_completed"})
                return report
        runtime=runtime_plan(source,config,threads,existing["backend"] if existing else device,batch_size,sbm_workers)
        backend=runtime["backend"]
        gt=sbm.probe(command) if config.nsbm else None
        contract=dict(schema="vector-stage-c-v1",science=config.contract(),source=source,
                      backend=backend,code=_environment_contract(backend,gt),expected_stages=expected)
        if existing and existing!=contract:
            raise ValueError("Stage C code/backend/versions changed; use a new RUN_ID")
        identity=fingerprint(contract)
        output.mkdir(parents=True,exist_ok=True)
        if not existing:
            write_json(output/"experiment.json",contract)
        # Conservative disk guard for several geometry graph variants, dense
        # features, edge arrays, Parquet memberships and checkpoint metadata.
        n=source["stage_a"]["report"]["matrix"]["matrix_size"]
        edges=source["stage_a"]["report"]["matrix"]["forward_nnz"]
        disk=128*edges+len(config.keys)*n*(max(v[1] for v in config.variants)*4+
             32*sum(config.graph_ks)+16*config.max_k+128*config.max_levels)+256*2**20
        if shutil.disk_usage(output).free<disk:
            raise OSError("Insufficient Stage C scratch disk budget")
        runtime["estimated_disk_bytes"]=int(disk)
        history_path=output/"runtime_history.json"
        history=read_json(history_path) if history_path.exists() else []
        history.append(dict(time_unix=time.time(),**runtime))
        write_json(history_path,history)
        (output/"FAILED.json").unlink(missing_ok=True)
        lock=threading.Lock()
        stages={name:fingerprint([identity,name]) for name in expected}
        def verify(name):
            return verify_stage(output/name,stages[name])["metadata"]
        def publish(name):
            return publish_stage(output/name,stages[name],lock)
        def checkpoint(name):
            with lock:
                write_json(output/"progress.json",dict(stage=name))
                if sync is not None:
                    sync.publish({"stage":name})
        def neighbors(x,k,dev=backend):
            return exact_knn(x,k,device=dev,threads=runtime["threads"],batch_size=runtime["query_batch_size"],
                            memory_bytes=runtime["gpu_tile_budget_bytes"] if dev=="cuda" else runtime["tile_budget_bytes"],seed=config.seed,
                            parity_queries=config.parity_queries,min_recall=config.parity_min_recall,
                            atol=config.parity_atol)
        started=time.monotonic()
        try:
            X,C,records,frequency=load_vocabulary(a,source["stage_a"])
            # Fixed common support across all configured variants, before
            # fitting any partitions. Original matrix IDs never change.
            masks={};norms={};quality={}
            for variant in config.variants:
                key=variant_key(*variant)
                unit,norm,valid,q=read_word_variant(b,variant,config.near_zero_rtol)
                masks[key]=valid;norms[key]=norm;quality[key]=q
                del unit
            if config.raw_ppmi:
                M=sparse.load_npz(b/"ppmi"/beta_key(config.primary[0])/"ppmi.npz")
                norms["raw_ppmi"]=np.sqrt(np.asarray(M.astype(np.float64).power(2).sum(axis=1)).ravel())
                masks["raw_ppmi"]=norms["raw_ppmi"]>0
                quality["raw_ppmi"]=dict(valid=int(masks["raw_ppmi"].sum()),scope="positive row norm")
                del M
            common=np.logical_and.reduce(list(masks.values()))
            ids=np.flatnonzero(common).astype(np.int64)
            if len(ids)<=config.max_k or len(ids)<config.min_shared or len(ids)/n<config.min_common_coverage:
                raise ValueError("Insufficient common reliable population; no silent change of k/cohort")
            freq=frequency[ids]
            population=dict(original_types=n,common_types=len(ids),excluded_types=int(n-len(ids)),
                common_type_coverage=float(len(ids)/n),common_token_coverage=float(freq.sum()/frequency.sum()),
                common_tokens=int(freq.sum()),eligible_train_tokens=int(frequency.sum()),
                excluded=[dict(matrix_id=int(i),lemma=records[i][2],train_count=int(frequency[i]))
                          for i in np.flatnonzero(~common)[:100]],
                excluded_list_truncated=bool((~common).sum()>100),variants=quality)
            if (output/"population").exists():
                p=verify("population")
                if not np.array_equal(np.load(output/"population/matrix_ids.npy",allow_pickle=False),ids):
                    raise ValueError("Common mask changed")
            else:
                with publish("population") as (work,meta):
                    np.save(work/"matrix_ids.npy",ids,allow_pickle=False)
                    export_population(work,records,masks,norms,ids,config.keys,frequency,
                                      runtime["threads"],runtime["sql_memory_mb"])
                    # Reuse the existing factors for row-wise diagnostics. Only
                    # the primary rank/alpha for each configured beta is audited.
                    weak={}
                    for variant in config.variants:
                        if variant[1:]==config.primary[1:]:
                            key=variant_key(*variant)
                            weak[key]=weak_projection_diagnostics(b,variant,norms[key],masks[key],records)
                    write_json(work/"weak_projection_diagnostics.json",weak)
                    meta.update(population)
            checkpoint("population")
            print(f"[C] common={len(ids):,}/{n:,}; backend={backend}; CPU={runtime['threads']}",flush=True)
            if (output/"text").exists():
                text_meta=verify("text")
            else:
                with publish("text") as (work,meta):
                    A,W,text_meta=text_graph(C,ids)
                    sparse.save_npz(work/"binary.npz",A)
                    sparse.save_npz(work/"forward.npz",W)
                    if config.nsbm:
                        sbm.write_edge_list(work/"edges.npy",A,True)
                    meta.update(text_meta)
                    del A,W
            checkpoint("text")
            del C
            geometry_reports={};wishart_reports={}
            for key in config.keys:
                if key=="raw_ppmi":
                    full=sparse.load_npz(b/"ppmi"/beta_key(config.primary[0])/"ppmi.npz")
                    features=full[ids].tocsr()
                    degree=np.bincount(features.indices,minlength=features.shape[1]).astype(np.float64)
                    estimate_work=float(degree@degree)
                    if estimate_work>max_sparse_work:
                        raise ValueError(f"Requested raw PPMI control exceeds sparse product budget: {estimate_work:.0f}")
                    unit=None;dev="cpu"
                    del full
                else:
                    variant=next(v for v in config.variants if variant_key(*v)==key)
                    full,_,valid,_=read_word_variant(b,variant,config.near_zero_rtol)
                    if not np.all(valid[ids]):
                        raise ValueError("Selected common IDs invalid in variant")
                    unit=np.ascontiguousarray(full[ids]);features=unit;dev=backend
                    del full
                name=f"geometry/{key}"
                if (output/name).exists():
                    gmeta=verify(name)
                else:
                    with publish(name) as (work,meta):
                        ii,dd,kmeta=neighbors(features,config.max_k,dev)
                        np.save(work/"indices.npy",ii,allow_pickle=False)
                        np.save(work/"distances.npy",dd,allow_pickle=False)
                        if unit is not None:
                            np.save(work/"unit.npy",unit,allow_pickle=False)
                        graphs={}
                        for k in config.graph_ks:
                            affinity,heat,g=union_affinity(ii,dd,k,config.heat_bandwidth,config.neighbor_rule)
                            sparse.save_npz(work/f"affinity_k{k}.npz",affinity)
                            if heat is not None:
                                sparse.save_npz(work/f"heat_k{k}.npz",heat)
                            if any(x["stage"]==name and x.get("k")==k for x in _graph_specs(config)):
                                if sbm.write_edge_list(work/f"edges_k{k}.npy",affinity,False)!=g["edges"]:
                                    raise ValueError("Undirected edge conservation")
                            graphs[str(k)]=g
                            del affinity,heat
                        gmeta=dict(knn=kmeta,graphs=graphs,variant=key)
                        meta.update(gmeta)
                        del ii,dd
                geometry_reports[key]=gmeta
                checkpoint(name)
                wname=f"wishart/{key}"
                if (output/wname).exists():
                    wmeta=verify(wname)
                else:
                    with publish(wname) as (work,meta):
                        wmeta=_save_wishart(work,key,output/name,unit,freq,config,runtime,neighbors)
                        meta.update(wmeta)
                wishart_reports[key]=wmeta
                checkpoint(wname)
                print(f"[C] {key}: "+str({x["k"]:x["clusters"] for x in wmeta["direct"]}),flush=True)
                del features,unit
            # Construct CPU restarts only after releasing GPU-stage intermediates.
            # No CUDA contexts in graph-tool workers, no oversubscribed fits.
            graphs=[]
            for g in _graph_specs(config):
                m=text_meta if g["directed"] else geometry_reports[g["variant"]]["graphs"][str(g["k"])]
                path=output/g["stage"]/g["edge_file"]
                graph=dict(g,path=path,sha256=sha(path),vertices=len(ids),edges=int(m["edges"]))
                if graph["edges"]>max_sbm_edges or graph["edges"]==0:
                    raise ValueError(f"SBM graph {g['name']} exceeds edge budget or is empty; no clipping")
                graphs.append(graph)
            sbm_reports={};sbm_plan=None
            if graphs:
                jobs=[]
                for graph in graphs:
                    for kind in ("flat","nested"):
                        for seed in range(config.seed,config.seed+config.restarts):
                            name=f"sbm/{graph['name']}/{kind}_{seed}"
                            if (output/name).exists():
                                verify(name)
                            else:
                                jobs.append((name,graph,kind,seed))
                if jobs:
                    sbm_plan=sbm.worker_plan(runtime["threads"],_available_memory_bytes(),
                                             graphs,config.restarts,sbm_workers)
                    def run_one(job):
                        name,graph,kind,seed=job
                        with publish(name) as (work,meta):
                            fit=sbm.fit_subprocess(command,graph,kind,seed,sbm_plan["threads_per_fit"],
                                                   work,timeout=fit_timeout or None)
                            if fit["graph_tool_version"]!=gt["graph_tool_version"]:
                                raise ValueError("graph-tool version differs from frozen probe")
                            meta.update(fit)
                        return name
                    def done(name):
                        checkpoint(name);print("[SBM]",name,flush=True)
                    sbm.execute_jobs(jobs,run_one,done,sbm_plan["workers"])
                for graph in graphs:
                    by_kind={kind:[verify(f"sbm/{graph['name']}/{kind}_{seed}")
                                 for seed in range(config.seed,config.seed+config.restarts)]
                             for kind in ("flat","nested")}
                    s=sbm.summarize_fits(by_kind["flat"],by_kind["nested"])
                    for kind,best in (("flat",s["flat_best"]),("nested",s["nested_best"])):
                        levels=[sbm.load_levels(output/f"sbm/{graph['name']}/{kind}_{m['seed']}")[0]
                                for m in by_kind[kind]]
                        ari=[float(adjusted_rand_score(x,y)) for i,x in enumerate(levels) for y in levels[i+1:]]
                        s[kind+"_restart_ari_median"]=float(np.median(ari)) if ari else None
                    sbm_reports[graph["name"]]=s
            if (output/"analysis").exists():
                analysis=verify("analysis")
            else:
                with publish("analysis") as (work,meta):
                    families={};lineages=[]
                    for key in config.keys:
                        u=np.load(output/f"geometry/{key}/unit.npy",mmap_mode="r") if key!="raw_ppmi" else None
                        f,l=_load_wishart(output/f"wishart/{key}",key,wishart_reports[key],u,config)
                        families.update(f);lineages.extend(l)
                        del u
                    for name,s in sbm_reports.items():
                        for kind,best in (("flat",s["flat_best"]),("nested",s["nested_best"])):
                            levels=sbm.load_levels(output/f"sbm/{name}/{kind}_{best['seed']}")
                            families[f"sbm_{name}_{kind}"]=dict(levels=levels,raw=levels,
                                nested=kind=="nested",scales=[f"L{i}" for i in range(len(levels))])
                    u=np.load(output/f"geometry/{config.primary_key}/unit.npy",mmap_mode="r")
                    analysis=export_analysis(work,families,ids,freq,records,X,u,lineages,config,
                                             runtime["threads"],runtime["sql_memory_mb"])
                    meta.update(analysis)
            checkpoint("analysis")
            if verify_a_projection(a)!=source["stage_a"] or sha(b/"manifest.json")!=source["stage_b_manifest_sha256"] or verify_b(b)["identity"]!=source["stage_b_identity"]:
                raise ValueError("Stage A/B inputs changed during C")
            report=dict(schema="vector-stage-c-report-v1",identity=identity,
                        stage_a_identity=source["stage_a"]["stage_a_identity"],stage_b_identity=source["stage_b_identity"],
                        population=population,geometry=geometry_reports,wishart=wishart_reports,
                        text_graph=text_meta,sbm=sbm_reports,sbm_execution=sbm_plan,analysis=analysis,
                        backend=backend,wall_seconds=time.monotonic()-started,
                        data_status="pilot_prepared",evidence_status="not_tested",
                        scope="train-only exploratory; no nulls, held-out prediction or self-similarity")
            write_json(output/"report.json",report)
            for name in expected:
                verify(name)
            write_json(output/"manifest.json",dict(identity=identity,
                experiment_sha256=sha(output/"experiment.json"),report_sha256=sha(output/"report.json"),
                stages={name:dict(identity=stages[name],manifest_sha256=sha(output/name/"manifest.json"))
                        for name in expected}))
            write_json(output/"COMPLETED",dict(manifest_sha256=sha(output/"manifest.json")))
            checked=verify_c(output)
            checkpoint("COMPLETED")
            return checked
        except BaseException as exc:
            write_json(output/"FAILED.json",dict(error_type=type(exc).__name__,message=str(exc)))
            if sync is not None:
                with lock:
                    sync.publish({"stage":"failed"})
            raise
