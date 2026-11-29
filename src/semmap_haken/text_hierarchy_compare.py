"""Hierarchy comparison and bounded multiscale diagnostics for joint text runs.

Compare original identities, not arbitrary block IDs or ordinal levels.
Self-similarity is assessed by separate structural, kernel and linear
dynamic channels. Conditional partition permutations are NOT re-fitted
network nulls; p-sampled refits are orchestrated in text_joint_experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import adjusted_rand_score, mutual_info_score

from .hypothesis.selfsim_metrics import motif_profile, dynamics
from .hypothesis.statistics import empirical_upper_tail, holm_adjust
from .hypothesis.runner import _valid_task, _load_graph, _sha_bytes


@dataclass(frozen=True)
class Hierarchy:
    nodes: tuple[str, ...]
    levels: tuple[np.ndarray, ...]


def _canonical(labels):
    values = np.asarray(labels)
    if values.ndim != 1 or not np.issubdtype(values.dtype,np.integer) or np.any(values<0):
        raise ValueError("Invalid partition labels")
    _,first,inv = np.unique(values,return_index=True,return_inverse=True)
    remap = np.empty(len(first),dtype=np.int64)
    remap[np.argsort(first)] = np.arange(len(first))
    return remap[inv]


def checked_hierarchy(nodes, levels):
    """Check original-vertex coverage and nesting in O(N log N) per level."""
    nodes = tuple(nodes)
    if len(set(nodes))!=len(nodes):
        raise ValueError("Duplicate original vertex identities")
    previous = None
    result = []
    for level in levels:
        labels = _canonical(level)
        if labels.shape != (len(nodes),):
            raise ValueError("Partition does not cover original vertex set")
        if previous is not None and len(nodes):
            low = np.full(int(previous.max())+1,len(nodes),dtype=np.int64)
            high = np.full_like(low,-1)
            np.minimum.at(low,previous,labels)
            np.maximum.at(high,previous,labels)
            if np.any(low!=high):
                raise ValueError("Hierarchy levels are not nested")
        if previous is None or not np.array_equal(previous,labels):
            result.append(labels)
        previous = labels
    if not result:
        raise ValueError("No hierarchy levels")
    return Hierarchy(nodes,tuple(result))


def load_wishart_hierarchy(path, *, expected_nodes=None):
    """Read memberships published by the existing Wishart runner."""
    root = Path(path)
    if not (root/"COMPLETED").is_file() or not (root/"hierarchy.json").is_file():
        raise ValueError("Wishart hierarchy has not completed")
    files = sorted(root.glob("level_*/membership.json"),
                   key=lambda p:int(p.parent.name.split("_")[1]))
    if not files:
        raise ValueError("Missing Wishart memberships")
    numbers = [int(p.parent.name.split("_")[1]) for p in files]
    if numbers != list(range(len(numbers))):
        raise ValueError("Missing intermediate Wishart membership level")
    nodes = tuple(expected_nodes) if expected_nodes is not None else None
    levels = []
    for file in files:
        membership = json.loads(file.read_text())
        if nodes is None:
            nodes = tuple(sorted(x for row in membership.values()
                                 for x in row["original_concepts"]))
        index = {x:i for i,x in enumerate(nodes)}
        labels = np.full(len(nodes),-1,dtype=np.int64)
        for block, row in sorted(membership.items(),key=lambda x:int(x[0])):
            for node in row["original_concepts"]:
                if node not in index or labels[index[node]]>=0:
                    raise ValueError("Unexpected/duplicate Wishart original vertex")
                labels[index[node]]=int(block)
        if np.any(labels<0):
            raise ValueError("Missing Wishart original vertex")
        levels.append(labels)
    return checked_hierarchy(nodes,levels)


def load_nsbm_hierarchy(path):
    """Read the selected minimum-MDL nSBM fit, not the last restart."""
    root = Path(path)
    if not (root/"COMPLETED").is_file():
        raise ValueError("nSBM hierarchy has not completed")
    report=json.loads((root/"report.json").read_text())
    selected=report["fits"]["nested-DC-SBM"]
    winners=[]
    for p in sorted((root/"tasks").glob("real-nested_DC_SBM-*.json")):
        meta=json.loads(p.read_text())
        if (meta["kind"]=="nested-DC-SBM" and meta["seed"]==selected["seed"]
                and float(meta["mdl_bits"])==float(selected["best_mdl_bits"])):
            winners.append((p,meta))
    if len(winners)!=1:
        raise ValueError("Cannot identify unique selected nSBM restart")
    p,meta=winners[0]
    if not _valid_task(p,p.with_suffix(".npz"),task_key=p.stem):
        raise ValueError("Selected nSBM task checksum failed")
    train=_load_graph(root/"data"/"train")
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as arrays:
        levels=[arrays[f"p{i}"] for i in range(meta["levels"])]
    return checked_hierarchy(train.node_ids,levels)


def informative(hierarchy, indices=None):
    n=len(hierarchy.nodes) if indices is None else len(indices)
    result=[]
    last=None
    for level,p in enumerate(hierarchy.levels):
        q=_canonical(p if indices is None else p[indices])
        blocks=int(q.max())+1 if len(q) else 0
        if not 1<blocks<n:
            continue
        if last is None or not np.array_equal(last,q):
            result.append((level,blocks,q))
        last=q
    return result


def _alignment_keys(nodes, lexical_alignment):
    """Optional exact lexical match AFTER fitting, never infer word senses."""
    keys={}
    ambiguous=set()
    for i,node in enumerate(nodes):
        if lexical_alignment and node.startswith("urn:semmap:lexeme:"):
            key="/c/en/"+unquote(node[len("urn:semmap:lexeme:"):]).replace(" ","_")
        else:
            key=node
        if key in keys:
            ambiguous.add(key)
        keys[key]=i
    return {k:v for k,v in keys.items() if k not in ambiguous}


def _vi(a,b):
    n=len(a)
    def entropy(x):
        p=np.bincount(x)/n
        p=p[p>0]
        return -float(np.sum(p*np.log(p)))
    vi=max(0.0,entropy(a)+entropy(b)-2*float(mutual_info_score(a,b)))
    return vi,float(vi/np.log(n)) if n>1 else 0.


def compare_hierarchies(left,right,*,min_shared=10,lexical_alignment=False):
    """All informative level pairs, with scale matching independent of ARI.

    Compare only shared original IDs. Closest scale is chosen by log block
    count, not by maximizing agreement; the full matrix is also retained.
    No significance claim is made from the maximum ARI.
    """
    if min_shared<2:
        raise ValueError("min_shared must be at least two")
    a,b=_alignment_keys(left.nodes,lexical_alignment),_alignment_keys(right.nodes,lexical_alignment)
    shared=sorted(set(a)&set(b))
    result={"shared_vertices":len(shared),"left_vertices":len(left.nodes),
            "right_vertices":len(right.nodes),
            "left_coverage":len(shared)/max(1,len(left.nodes)),
            "right_coverage":len(shared)/max(1,len(right.nodes)),
            "alignment":"exact lexical label only, not word sense" if lexical_alignment else
                        "identical original vertex IDs"}
    if len(shared)<min_shared:
        return {**result,"status":"inconclusive","reason":"insufficient shared vertices",
                "all_pairs":[],"scale_matches":[]}
    la=informative(left,np.array([a[k] for k in shared]))
    lb=informative(right,np.array([b[k] for k in shared]))
    pairs=[]
    for i,ni,p in la:
        for j,nj,q in lb:
            vi,nvi=_vi(p,q)
            pairs.append({"left_level":i,"right_level":j,"left_blocks":ni,
                          "right_blocks":nj,"ari":float(adjusted_rand_score(p,q)),
                          "vi_nats":vi,"normalized_vi":nvi})
    if not pairs:
        return {**result,"status":"inconclusive","reason":"no informative levels on intersection",
                "all_pairs":[],"scale_matches":[]}
    matches=[]
    for i,_,_ in la:
        match=min((p for p in pairs if p["left_level"]==i),
                  key=lambda p:(abs(np.log(p["left_blocks"]/p["right_blocks"])),p["right_level"]))
        matches.append(match)
    return {**result,"status":"descriptive","all_pairs":pairs,
            "scale_matches":matches,
            "scale_matched_mean_ari":float(np.mean([x["ari"] for x in matches])),
            "scale_matched_mean_normalized_vi":float(np.mean([x["normalized_vi"] for x in matches])),
            "matching_policy":"closest log block count; may match same right level more than once"}


def _adjacency(graph, labels):
    n=int(labels.max())+1 if len(labels) else 0
    return sparse.csr_matrix((np.ones(graph.edge_count,dtype=np.int64),
                             (labels[graph.source],labels[graph.target])),shape=(n,n))


def _metric_rows(graph, levels, *, seed, motif_samples, pair_samples, slow_modes):
    """Sparse directed support profiles + finite typed kernel + linear dynamics."""
    rng=np.random.default_rng(seed)
    n=graph.vertex_count
    total=np.bincount(graph.relation,minlength=len(graph.relation_names))
    su,sv=rng.integers(n,size=(2,pair_samples))
    sr=rng.choice(len(total),size=pair_samples,p=total/total.sum())
    rows,logrates=[],[]
    for i,labels in enumerate(levels):
        blocks=int(labels.max())+1
        masses=np.bincount(labels,minlength=blocks)
        adj=_adjacency(graph,labels)
        internal=int(adj.diagonal().sum())
        adj.setdiag(0);adj.eliminate_zeros()
        adj.data[:]=1
        profile=motif_profile(adj,seed=seed,samples=motif_samples)
        rates=np.zeros(pair_samples,dtype=float)
        # One sparse quotient per relation, never allocate R * blocks^2.
        for rel in np.unique(sr):
            chosen=graph.relation==rel
            sel=np.flatnonzero(sr==rel)
            c=sparse.csr_matrix(
                (np.ones(np.count_nonzero(chosen),dtype=np.int64),
                 (labels[graph.source[chosen]],labels[graph.target[chosen]])),
                shape=(blocks,blocks))
            u,v=labels[su[sel]],labels[sv[sel]]
            count=np.asarray(c[u,v]).ravel()
            rates[sel]=count/(masses[u].astype(float)*masses[v])/(total[rel]/float(n*n))
        logrates.append(np.log1p(rates))
        rows.append({"scale":i,"blocks":blocks,"internal_fraction":internal/graph.edge_count,
                     "support_density":float(adj.nnz/max(1,blocks*(blocks-1))),
                     "motifs":profile})
    adjacent=[]
    bins=np.linspace(0,np.log1p(200),26)
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        x,y=a["motifs"]["motif_distribution"],b["motifs"]["motif_distribution"]
        h1=np.histogram(np.clip(logrates[i],bins[0],bins[-1]),bins=bins)[0]+1e-6
        h2=np.histogram(np.clip(logrates[i+1],bins[0],bins[-1]),bins=bins)[0]+1e-6
        adjacent.append({"fine_blocks":a["blocks"],"coarse_blocks":b["blocks"],
                         "motif_js":float(jensenshannon(x,y,base=2)**2) if x and y else None,
                         "kernel_js":float(jensenshannon(h1,h2,base=2)**2),
                         "kernel_log_rmse":float(np.sqrt(np.mean((logrates[i]-logrates[i+1])**2)))})
    try:
        # Use the same linear symmetric diffusion reference as existing work.
        # The identity level is not a meaningful coarse dynamical test.
        dynamic=dynamics(graph,levels[1:],slow_modes=slow_modes) if len(levels)>1 else None
    except (ArpackNoConvergence,np.linalg.LinAlgError) as exc:
        dynamic={"status":"inconclusive","reason":type(exc).__name__}
    return {"levels":rows,"adjacent":adjacent,"dynamics":dynamic}


def _conditional_permutation(graph,levels,seed):
    """Degree-bin permutation shared across levels preserves ALL block sizes/nesting."""
    rng=np.random.default_rng(seed)
    n=graph.vertex_count
    inn=np.bincount(graph.target,minlength=n)
    out=np.bincount(graph.source,minlength=n)
    key=np.minimum(6,np.floor(np.log2(inn+1)).astype(int))*7+np.minimum(
        6,np.floor(np.log2(out+1)).astype(int))
    perm=np.arange(n)
    for group in np.unique(key):
        where=np.flatnonzero(key==group)
        perm[where]=rng.permutation(where)
    return [levels[0]]+[p[perm] for p in levels[1:]]


def _scores(metrics):
    # First transition is original -> first informative level; the remaining
    # transitions are comparisons between genuinely distinct coarse scales.
    adjacent=metrics["adjacent"][1:]
    def average(key):
        v=[x[key] for x in adjacent if x[key] is not None]
        return -float(np.mean(v)) if v else None
    d=(metrics.get("dynamics") or {}).get("levels",[])
    overlaps=[r["slow_subspace_overlap"] for r in d if r["slow_subspace_overlap"] is not None]
    return {"negative_motif_js":average("motif_js"),
            "negative_kernel_js":average("kernel_js"),
            "slow_subspace_overlap":float(np.mean(overlaps)) if overlaps else None}


def self_similarity_report(graph,hierarchy,*,seed=42,motif_samples=512,
                           pair_samples=2048,slow_modes=4,null_replicates=0,
                           max_vertices=20_000,max_edges=200_000):
    """Descriptive channels, optionally calibrated against conditional permutations.

    Finite kernel diagnostics use all vertex-pair exposure, not a fitted
    observation-adjusted W. They are NOT posterior predictive likelihood.
    """
    if (motif_samples<1 or pair_samples<1 or slow_modes<1 or null_replicates<0
            or max_vertices<1 or max_edges<1):
        raise ValueError("Invalid self-similarity budget")
    if tuple(graph.node_ids)!=hierarchy.nodes:
        raise ValueError("Self-similarity graph/partition identities differ")
    levels=informative(hierarchy)
    base={"informative_levels":len(levels),"vertices":graph.vertex_count,
          "assertions":graph.edge_count,
          "kernel_scope":"finite typed count intensity on all original vertex pairs; not exposure-corrected W",
          "dynamic_scope":"linear symmetric diffusion, not nonlinear Haken slaving",
          "null_scope":"conditional degree-bin partition permutations, not independent network refits",
          "seed":seed,"motif_samples":motif_samples,"pair_samples":pair_samples,
          "requested_nulls":null_replicates}
    if graph.vertex_count>max_vertices or graph.edge_count>max_edges:
        return {**base,"status":"skipped_budget"}
    if graph.vertex_count<2 or not graph.edge_count or not levels:
        return {**base,"status":"inconclusive","reason":"no informative coarse levels"}
    labels=[np.arange(graph.vertex_count,dtype=np.int64)]+[p for _,_,p in levels]
    opts={"seed":seed,"motif_samples":motif_samples,"pair_samples":pair_samples,"slow_modes":slow_modes}
    observed=_metric_rows(graph,labels,**opts)
    scores=_scores(observed)
    controls={k:[] for k in scores}
    if len(levels)>=2:
        for r in range(null_replicates):
            permuted=_conditional_permutation(graph,labels,seed+1009*(r+1))
            result=_scores(_metric_rows(graph,permuted,**opts))
            for k,value in result.items():
                controls[k].append(value)
    significance={}
    for k,value in scores.items():
        valid=[x for x in controls[k] if x is not None and np.isfinite(x)]
        significance[k]=(empirical_upper_tail(value,valid)
                         if value is not None and null_replicates>0 and
                         len(valid)==null_replicates else None)
    available=[k for k,v in significance.items() if v is not None]
    if available:
        adjusted=holm_adjust([significance[k]["p_value"] for k in available])
        for k,p in zip(available,adjusted):
            significance[k]["holm_within_method"]=p
    return {**base,"status":"descriptive" if len(levels)>=2 else "inconclusive",
            "reason":None if len(levels)>=2 else "fewer than two informative coarse levels",
            "metrics":observed,"scores":scores,"conditional_nulls":controls,
            "conditional_significance":significance,
            "warning":"No automatic verdict of self-similarity; cross-task multiplicity and independent refits required"}
