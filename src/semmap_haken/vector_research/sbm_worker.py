"""Standalone graph-tool CPU worker.

Run with a separate graph-tool Python interpreter, without installing Torch,
DuckDB or semmap_haken there. The parent supplies a verified binary edge list.
"""
import argparse
import inspect
import json
import math
from pathlib import Path
import sys
import time
import numpy as np


def compact(a):
    a=np.asarray(a,dtype=np.int64)
    if a.ndim!=1 or not len(a) or np.any(a<0):
        raise ValueError("Invalid graph-tool partition")
    return np.unique(a,return_inverse=True)[1].astype(np.int64)


def compose(raw,n):
    """Nested get_bs() entries index previous RAW blocks, not compact labels."""
    result=[]
    prev=None
    for entry in raw:
        x=np.asarray(entry.a if hasattr(entry,"a") else entry,dtype=np.int64)
        if x.ndim!=1 or np.any(x<0):
            raise ValueError("Invalid nested parent mapping")
        if prev is None:
            current=x
        else:
            if len(x)<=int(prev.max()):
                raise ValueError("Graph-tool parent index out of bounds")
            current=x[prev]
        if current.shape!=(n,):
            raise ValueError("Nested partition does not map to original vertices")
        labels=compact(current)
        if not result or not np.array_equal(result[-1],labels):
            if result and len(np.unique(labels))>=len(np.unique(result[-1])):
                # Same partition up to relabeling: skip no-change levels.
                left=result[-1]
                lo=np.full(int(left.max())+1,n,np.int64);hi=np.full_like(lo,-1)
                np.minimum.at(lo,left,labels);np.maximum.at(hi,left,labels)
                if np.array_equal(lo,hi) and len(np.unique(labels))==len(lo):
                    prev=current
                    continue
                raise ValueError("Invalid hierarchy: blocks do not coarsen")
            result.append(labels)
        prev=current
        if int(labels.max())==0:
            break
    if not result:
        raise ValueError("No fitted partitions")
    for a,b in zip(result,result[1:]):
        lo=np.full(int(a.max())+1,n,np.int64);hi=np.full_like(lo,-1)
        np.minimum.at(lo,a,b);np.maximum.at(hi,a,b)
        if not np.array_equal(lo,hi):
            raise ValueError("Non-nested graph-tool partition")
    return result


def build_graph(gt,path,n,directed):
    edges=np.load(path,mmap_mode="r",allow_pickle=False)
    if edges.ndim!=2 or edges.shape[1]!=2 or not np.issubdtype(edges.dtype,np.integer):
        raise ValueError("Invalid edge-list array")
    if n<2 or not len(edges):
        raise ValueError("SBM requires a nonempty graph")
    g=gt.Graph(directed=directed)
    g.add_vertex(n)
    previous=-1
    for start in range(0,len(edges),250_000):
        part=np.asarray(edges[start:start+250_000],dtype=np.int64)
        if np.any(part<0) or np.any(part>=n):
            raise ValueError("Edge endpoint out of range")
        if not directed and np.any(part[:,0]>=part[:,1]):
            raise ValueError("Undirected edges must appear once with u<v")
        key=part[:,0]*n+part[:,1]
        if key[0]<=previous or np.any(np.diff(key)<=0):
            raise ValueError("Edges must be unique and sorted")
        previous=int(key[-1])
        g.add_edge_list(part)
    if int(g.num_vertices())!=n or int(g.num_edges())!=len(edges) or bool(g.is_directed())!=directed:
        raise ValueError("graph-tool changed the input topology")
    return g


def fit(path,n,directed,kind,seed,threads):
    import graph_tool.all as gt
    started=time.monotonic()
    gt.seed_rng(seed)
    if hasattr(gt,"openmp_enabled") and gt.openmp_enabled():
        gt.openmp_set_num_threads(threads)
    g=build_graph(gt,path,n,directed)
    args={"deg_corr":True}
    if kind=="flat":
        state=gt.minimize_blockmodel_dl(g,state=gt.BlockState,state_args=args)
        levels=[compact(state.get_blocks().a)]
    elif kind=="nested":
        # Match the public constructor contracts used by the existing H1
        # adapter for graph-tool 2.59 and >=2.98.
        modern="base_state" in inspect.signature(gt.minimize_nested_blockmodel_dl).parameters
        if modern:
            state=gt.minimize_nested_blockmodel_dl(g,base_state=gt.BlockState,base_state_args=args)
        else:
            state=gt.minimize_nested_blockmodel_dl(g,state_args={"base_type":gt.BlockState,"state_args":args})
        levels=compose(state.get_bs(),n)
    else:
        raise ValueError("Unknown model")
    bits=float(state.entropy()/math.log(2))
    if not math.isfinite(bits) or any(x.shape!=(n,) for x in levels):
        raise ValueError("Invalid fitted model")
    meta=dict(kind=kind,seed=seed,threads=threads,directed=directed,
              vertices=n,edges=int(g.num_edges()),mdl_bits=bits,
              blocks_by_level=[int(x.max())+1 for x in levels],
              nontrivial_levels=sum(1<int(x.max())+1<n for x in levels),
              graph_tool_version=str(getattr(gt,"__version__","unknown")),
              model="single-layer binary degree-corrected BlockState",
              weights_modelled=False,wall_seconds=time.monotonic()-started)
    return levels,meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--probe",action="store_true")
    p.add_argument("--edges")
    p.add_argument("--vertices",type=int)
    p.add_argument("--directed",action="store_true")
    p.add_argument("--kind",choices=("flat","nested"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--output")
    a=p.parse_args()
    if a.probe:
        import graph_tool.all as gt
        g=gt.Graph(directed=False);g.add_vertex(2);g.add_edge(0,1)
        print(json.dumps(dict(graph_tool_version=str(getattr(gt,"__version__","unknown")),
                              python=sys.version.split()[0],numpy=np.__version__,
                              graph_tool_imported=True)))
        return
    levels,meta=fit(a.edges,a.vertices,a.directed,a.kind,a.seed,a.threads)
    output=Path(a.output)
    np.savez(output/"levels.npz",**{f"level_{i}":x for i,x in enumerate(levels)})
    (output/"fit.json").write_text(json.dumps(meta,sort_keys=True,allow_nan=False),encoding="utf-8")
    print(json.dumps(meta,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
