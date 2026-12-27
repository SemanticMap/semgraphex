"""CPU graph-tool adapter with independent subprocess restarts and memory guards."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy import sparse
from .artifacts import sha,read_json
from .partitions import canonical,checked_parent

WORKER=Path(__file__).with_name("sbm_worker.py")


def write_edge_list(path,A,directed):
    if not sparse.isspmatrix_csr(A) or A.shape[0]!=A.shape[1] or not A.has_canonical_format:
        raise ValueError("Graph must be canonical square CSR")
    if directed:
        B=A
    else:
        if np.any(A.diagonal()) or (A!=A.T).nnz:
            raise ValueError("Geometry graph must be loopless and symmetric")
        B=sparse.triu(A,k=1,format="csr")
        B.sort_indices()
    n=B.shape[0]
    arr=np.lib.format.open_memmap(path,mode="w+",dtype=np.int32 if n<2**31 else np.int64,
                                  shape=(B.nnz,2))
    for start in range(0,n,4096):
        end=min(start+4096,n)
        lo,hi=int(B.indptr[start]),int(B.indptr[end])
        arr[lo:hi,0]=np.repeat(np.arange(start,end),np.diff(B.indptr[start:end+1]))
        arr[lo:hi,1]=B.indices[lo:hi]
    arr.flush()
    del arr
    return int(B.nnz)


def _environment(threads):
    env=os.environ.copy()
    # Conda/apt Python must not import packages from the Colab interpreter.
    for key in ("PYTHONPATH","PYTHONHOME","PYTHONUSERBASE"):
        env.pop(key,None)
    env.update(PYTHONNOUSERSITE="1",OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    return env


def probe(command):
    if not command or not all(isinstance(x,str) and x for x in command):
        raise ValueError("graph-tool command must be a nonempty argv array")
    proc=subprocess.run([*command,str(WORKER),"--probe"],env=_environment(1),
                        text=True,capture_output=True,timeout=120)
    if proc.returncode:
        raise RuntimeError("graph-tool unavailable; use --graph-tool-command-json or --no-nsbm: "+proc.stderr[-4000:])
    result=json.loads(proc.stdout.strip().splitlines()[-1])
    if not result.get("graph_tool_imported"):
        raise ValueError("Invalid graph-tool probe")
    return result


def worker_plan(cpus,ram_bytes,graphs,restarts,requested_workers):
    if not graphs:
        raise ValueError("No SBM graphs")
    # Conservative guard, not measured graph-tool peak. Largest task limits
    # concurrency; never silently subsample the graph to fit the budget.
    max_bytes=max(512*2**20+256*g["edges"]+4096*g["vertices"] for g in graphs)
    available=int(ram_bytes*.65)
    if max_bytes>available:
        raise MemoryError(f"SBM fit exceeds RAM guard: estimated {max_bytes}, available {available}")
    requested=cpus if requested_workers=="auto" else int(requested_workers)
    if requested<1:
        raise ValueError("Invalid SBM workers")
    jobs=len(graphs)*2*restarts
    workers=max(1,min(cpus,requested,jobs,available//max_bytes))
    return dict(workers=workers,threads_per_fit=max(1,cpus//workers),
                estimated_max_worker_bytes=int(max_bytes),available_ram_bytes=int(ram_bytes),
                jobs=jobs,execution="independent graph-tool subprocesses; CPU/OpenMP")


def fit_subprocess(command,graph,kind,seed,threads,work,timeout=None):
    if graph["edges"]==0:
        raise ValueError("No edges for requested SBM graph")
    args=[*command,str(WORKER),"--edges",str(graph["path"]),
          "--vertices",str(graph["vertices"]),"--kind",kind,"--seed",str(seed),
          "--threads",str(threads),"--output",str(work)]
    if graph["directed"]:
        args.append("--directed")
    # Stream to a file rather than retaining unbounded native logs in RAM.
    with (work/"worker.log").open("w",encoding="utf-8") as log:
        proc=subprocess.run(args,env=_environment(threads),stdout=log,stderr=subprocess.STDOUT,
                            timeout=timeout,check=False)
    if proc.returncode:
        with (work/"worker.log").open("rb") as f:
            f.seek(max(0,(work/"worker.log").stat().st_size-6000))
            tail=f.read().decode("utf-8",errors="replace")
        raise RuntimeError(f"graph-tool subprocess failed ({proc.returncode}): {tail}")
    meta=read_json(work/"fit.json")
    if any(meta[key]!=value for key,value in dict(kind=kind,seed=seed,vertices=graph["vertices"],
                    edges=graph["edges"],directed=graph["directed"]).items()):
        raise ValueError("SBM fit output identity mismatch")
    levels=load_levels(work)
    if meta["blocks_by_level"]!=[int(x.max())+1 for x in levels] or any(len(x)!=graph["vertices"] for x in levels):
        raise ValueError("SBM fit output partition mismatch")
    meta["graph_edge_list_sha256"]=graph["sha256"]
    return meta


def load_levels(path):
    with np.load(Path(path)/"levels.npz",allow_pickle=False) as f:
        levels=[canonical(f[f"level_{i}"]) for i in range(len(f.files))]
    for a,b in zip(levels,levels[1:]):
        checked_parent(a,b)
    return levels


def execute_jobs(jobs,run_one,on_complete,workers):
    """Bounded real subprocess jobs; checkpoint from owner after completion."""
    if workers==1:
        for j in jobs:
            on_complete(run_one(j))
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_one,j) for j in jobs]
        try:
            for future in as_completed(futures):
                on_complete(future.result())
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def summarize_fits(flat,nested):
    if not flat or len(flat)!=len(nested):
        raise ValueError("Equal model restart budget required")
    flat=sorted(flat,key=lambda m:(m["mdl_bits"],m["seed"]))
    nested=sorted(nested,key=lambda m:(m["mdl_bits"],m["seed"]))
    a,b=flat[0],nested[0]
    if (a["vertices"]!=b["vertices"] or a["edges"]!=b["edges"] or a["directed"]!=b["directed"]
            or a["graph_edge_list_sha256"]!=b["graph_edge_list_sha256"]):
        raise ValueError("Cannot compare MDL from different graphs")
    delta=float(a["mdl_bits"]-b["mdl_bits"])
    return dict(flat_best=a,nested_best=b,flat_restarts=flat,nested_restarts=nested,
                delta_mdl_bits=delta,delta_mdl_bits_per_edge=delta/a["edges"],
                delta_mdl_fraction=delta/a["mdl_bits"] if a["mdl_bits"] else None,
                scope="same binary graph, in-sample exploratory; no nulls or held-out claim")
