"""Joint verified ConceptNet / independent text hierarchy experiments.

One graph at a time; no implicit clipping. Both methods fit the identical
training split. Refit each requested sampling/position control separately.
Optional Drive snapshots publish only at quiescent checkpoints.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import tempfile

from .text_corpus import sha256, _literal
from .text_corpus_catalog import open_verified_catalogue, verify_catalogue_sources
from .text_joint_views import _load_verified_graph, CorpusGraphInput
from .text_independent_graph import _load_verified_text_graph
from .hypothesis.graph import p_sample
from .hypothesis.observation import ObservationSupport
from .hypothesis.runner import (H1Config, run_h1, _sha_bytes, _git_revision,
                                _json_atomic, _available_memory_bytes, _available_cpus,
                                _load_graph, _save_graph)
from .hypothesis.splits import split_graph
from .text_wishart_adapter import prepare_typed_wishart
from .wishart_config import load_wishart_options, load_dictionary_options, load_colab_options
from .wishart_hierarchy import run_wishart_hierarchy
from .text_hierarchy_compare import (load_wishart_hierarchy, load_nsbm_hierarchy,
                                     compare_hierarchies, self_similarity_report)


def _task_id(spec):
    base="global" if spec["document_key"] is None else hashlib.sha256(
        spec["document_key"].encode()).hexdigest()
    if spec["network"]=="conceptnet" and spec["p"] is None:
        return base
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    return base+"__"+spec["network"]+"_"+digest


def _sample(item,p,seed):
    if p is None:
        return item
    g=p_sample(item.graph,p=p,seed=seed)
    index={v:i for i,v in enumerate(item.graph.node_ids)}
    selected=[index[v] for v in g.node_ids]
    old=item.support
    def subset(values):
        return None if values is None else tuple(values[i] for i in selected)
    support=ObservationSupport(eligible=subset(old.eligible),positions=subset(old.positions),
                               max_distance=old.max_distance,document_masks=subset(old.document_masks),
                               allow_self=old.allow_self,simple_edges=old.simple_edges)
    return CorpusGraphInput(g,support,{
        **item.source_contract,"p_sampling":{"p":p,"seed":seed,"remove_isolates":True},
        "parent_graph_sha256":_sha_bytes(item.graph),
        "observation_support_sha256":support.fingerprint()})


def _task_specs(keys,scope,network,windows,shuffle_seeds,probabilities,sample_seeds):
    docs=([None] if scope in ("global","both") else [])+(
        keys if scope in ("documents","both") else [])
    kinds=[]
    if network in ("conceptnet","both"):
        kinds.append(("conceptnet",None,None))
    if network in ("text","both"):
        kinds.extend(("text",w,s) for w in windows for s in (None,*shuffle_seeds))
    samples=[(None,None)]+[(p,s) for p in probabilities for s in sample_seeds]
    return [{"document_key":d,"network":kind,"window_tokens":w,"shuffle_seed":s,
             "p":p,"sample_seed":seed}
            for d in docs for kind,w,s in kinds for p,seed in samples]


def run_joint(catalogue,output,*,wishart_config=None,method="both",scope="global",
              document_keys=(),global_document_keys=(),network="conceptnet",
              text_windows=(5,),text_shuffle_seeds=(),sample_probabilities=(),
              sample_seeds=(42,),max_candidate_pairs=50_000_000,
              max_vertices=100_000,max_edges=1_000_000,h1_config=None,device=None,
              resume=False,checkpoint_hook=None,min_shared=10,selfsim_nulls=0,
              diagnostics_max_vertices=20_000,diagnostics_max_edges=200_000,
              max_comparisons=1000,compare_all_documents=False,
              sql_threads=4,sql_memory_limit="2GB"):
    if method not in ("both","wishart","nsbm") or scope not in ("global","documents","both"):
        raise ValueError("Invalid method or scope")
    if network not in ("conceptnet","text","both"):
        raise ValueError("Invalid graph network")
    if method!="nsbm" and wishart_config is None:
        raise ValueError("Wishart configuration required")
    if document_keys and scope=="global":
        raise ValueError("Document keys require documents/both scope")
    if global_document_keys and scope=="documents":
        raise ValueError("Global cohort requires global/both scope")
    if any(type(w) is not int or not 1<=w<=4096 for w in text_windows) or not text_windows:
        raise ValueError("Invalid text windows")
    if any(type(s) is not int or not 0<=s<2**63 for s in (*text_shuffle_seeds,*sample_seeds)):
        raise ValueError("Invalid control seed")
    if any(not math.isfinite(p) or not 0<p<1 for p in sample_probabilities):
        raise ValueError("p-sampling probabilities must be in (0,1)")
    if sample_probabilities and not sample_seeds:
        raise ValueError("p-sampling requires at least one seed")
    if (min_shared<2 or selfsim_nulls<0 or max_comparisons<1 or
            min(max_vertices,max_edges,max_candidate_pairs,
                diagnostics_max_vertices,diagnostics_max_edges)<1):
        raise ValueError("Invalid experiment budgets")
    if type(sql_threads) is not int or sql_threads<1 or not sql_memory_limit:
        raise ValueError("Invalid SQL resource budget")
    h1_config=h1_config or H1Config(restarts=2,null_replicates=0)
    catalogue=Path(catalogue).resolve(strict=True)
    output=Path(output).resolve()
    if catalogue.is_relative_to(output):
        raise ValueError("Catalogue must be outside research output")
    # Read-only catalogue settings are connection-local, not inherited from
    # catalogue construction. Keep temporary lexical aggregation on local
    # scratch and close DuckDB before deleting its spill directory.
    with tempfile.TemporaryDirectory(prefix="semmap-joint-sql-") as scratch, open_verified_catalogue(catalogue) as db:
        db.execute(f"SET threads={min(sql_threads,_available_cpus())}")
        db.execute("SET memory_limit="+_literal(sql_memory_limit))
        db.execute("SET temp_directory="+_literal(scratch))
        if any(output.is_relative_to(Path(r[0])) for r in db.execute("SELECT root FROM runs").fetchall()):
            raise ValueError("Research output must be outside source corpora")
        output.parent.mkdir(parents=True,exist_ok=True)
        lock=output.with_name(output.name+".joint.lock")
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.close(fd)
        try:
            all_keys=[x[0] for x in db.execute(
                "SELECT document_key FROM documents_all ORDER BY document_key").fetchall()]
            keys=sorted(set(document_keys)) if document_keys else all_keys
            cohort=sorted(set(global_document_keys)) if global_document_keys else all_keys
            if not set(keys+cohort)<=set(all_keys):
                raise ValueError("Unknown selected document_key")
            tasks=_task_specs(keys,scope,network,sorted(set(text_windows)),
                              sorted(set(text_shuffle_seeds)),
                              sorted(set(sample_probabilities)),sorted(set(sample_seeds)))
            contract={"schema":"joint-concept-experiment-v2","catalogue_sha256":sha256(catalogue),
                      "method":method,"scope":scope,"document_keys":keys,
                      "global_document_keys":cohort,"tasks":tasks,
                      "max_vertices":max_vertices,"max_edges":max_edges,
                      "max_candidate_pairs":max_candidate_pairs,"h1_config":asdict(h1_config),
                      "sql_resources":{"threads":sql_threads,"memory_limit":sql_memory_limit},
                      "device":device,"wishart_config_sha256":sha256(Path(wishart_config)) if wishart_config else None,
                      "revision":_git_revision(),
                      "weight_semantics":"unit typed assertion/pair presence; lexical frequencies not modelled",
                      "wishart_fit_scope":"same H1 training split" if method=="both" else "full graph",
                      "comparison":{"min_shared":min_shared,"max_comparisons":max_comparisons,
                                    "compare_all_documents":compare_all_documents},
                      "diagnostics":{"null_replicates":selfsim_nulls,"max_vertices":diagnostics_max_vertices,
                                     "max_edges":diagnostics_max_edges}}
            return _execute(db,catalogue,output,contract,wishart_config,h1_config,resume,checkpoint_hook)
        finally:
            lock.unlink(missing_ok=True)


def _execute(db,catalogue,output,contract,wishart_config,h1_config,resume,hook):
    def checkpoint(stage,**extra):
        if hook is not None:
            hook({"stage":stage,**extra})
    path=output/"experiment.json"
    if resume:
        if not path.is_file() or json.loads(path.read_text())!=contract:
            raise ValueError("Joint RESUME contract mismatch")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(output)
        output.mkdir(parents=True,exist_ok=True)
        _json_atomic(path,contract)
    if resume and (output/"COMPLETED").is_file() and (output/"report.json").is_file():
        checkpoint("joint_completed")
        return json.loads((output/"report.json").read_text())
    checkpoint("joint_contract_committed")
    reports=[]
    tasks=contract["tasks"]
    method=contract["method"]
    for i,spec in enumerate(tasks):
        task_id=_task_id(spec)
        root=output/task_id
        root.mkdir(exist_ok=True)
        print(f"[joint] {i+1}/{len(tasks)} {task_id} {spec['network']}",flush=True)
        # Task report is a commit marker for all method outputs and diagnostics.
        # Completed tasks are not loaded, fitted or re-diagnosed on RESUME.
        done=root/"task_report.json"
        if resume and done.is_file():
            report=json.loads(done.read_text())
            if report["spec"]!=spec:
                raise ValueError("Completed task contract mismatch")
        else:
            report=_run_task(db,root,spec,contract,wishart_config,h1_config,resume,
                             lambda event:checkpoint("model_checkpoint",task=task_id,event=event))
            report.update(document_key=spec["document_key"],task=task_id,spec=spec)
            _json_atomic(done,report)
        reports.append(report)
        _json_atomic(output/"progress.json",{"completed":i+1,"total":len(tasks),"reports":reports})
        checkpoint("task_committed",completed=i+1,total=len(tasks),task=task_id)
    comparison=_compare_tasks(output,reports,contract["comparison"])
    _json_atomic(output/"comparison.json",comparison)
    verify_catalogue_sources(db)
    if sha256(catalogue)!=contract["catalogue_sha256"]:
        raise ValueError("Catalogue changed during experiment")
    result={"tasks":reports,"contract":contract,"comparison":"comparison.json"}
    _json_atomic(output/"report.json",result)
    (output/"COMPLETED").write_text("complete\n")
    checkpoint("joint_completed",completed=len(tasks),total=len(tasks))
    return result


def _run_task(db,root,spec,contract,wishart_config,h1_config,resume,checkpoint):
    key=spec["document_key"]
    cohort=() if key is not None else contract["global_document_keys"]
    params=dict(document_key=key,corpus_document_keys=cohort,max_vertices=contract["max_vertices"],
                max_edges=contract["max_edges"])
    try:
        if spec["network"]=="conceptnet":
            item=_load_verified_graph(db,contract["catalogue_sha256"],**params)
        else:
            item=_load_verified_text_graph(db,contract["catalogue_sha256"],**params,
                window=spec["window_tokens"],shuffle_seed=spec["shuffle_seed"],
                max_candidate_pairs=contract["max_candidate_pairs"])
    except ValueError as exc:
        if "exceeds budget:" not in str(exc):
            raise
        return {"status":"skipped_budget","reason":str(exc)}
    item=_sample(item,spec["p"],spec["sample_seed"])
    g=item.graph
    report={"vertices":g.vertex_count,"assertions":g.edge_count,
            "source_document_keys":item.source_contract["document_keys"]}
    if g.vertex_count<2 or not g.edge_count:
        return {**report,"status":"skipped_empty"}
    identity={**item.source_contract,"graph_sha256":_sha_bytes(g)}
    ip=root/"input.json"
    if ip.exists() and json.loads(ip.read_text())!=identity:
        raise ValueError("Joint graph identity mismatch")
    _json_atomic(ip,identity)
    method=contract["method"]
    split=split_graph(g,seed=h1_config.seed,train_fraction=h1_config.train_fraction,
                      validation_fraction=h1_config.validation_fraction) if method in ("both","nsbm") else None
    fit_graph=split.train if method in ("both","nsbm") else g
    # Save the independent lexical graph, even in Wishart-only mode.
    # Compact unique lexical edges + actual pair counts, not expanded pairs.
    if spec["network"]=="text":
        _save_graph(g,root/"lexical_graph")
    checkpoint({"stage":"graph_input_committed"})
    if method in ("both","nsbm"):
        target=root/"nsbm"
        if split.test.edge_count==0 or split.train.edge_count==0:
            report["nsbm"]={"status":"inconclusive","reason":"too few held-out/train assertions"}
        else:
            try:
                ans=run_h1(g,target,config=h1_config,source_contract=identity,support=item.support,
                           resume=resume and (target/"manifest.json").is_file(),
                           checkpoint_hook=lambda _p,event:checkpoint(event))
                report["nsbm"]={"status":ans["status"],"report":str(target/"report.json")}
            except MemoryError as exc:
                report["nsbm"]={"status":"skipped_ram","reason":str(exc)}
    if method in ("both","wishart"):
        target=root/"wishart"
        if not fit_graph.edge_count:
            report["wishart"]={"status":"skipped_empty_train"}
        else:
            wi=root/"wishart_input.json"
            wishart_identity={"graph_sha256":_sha_bytes(fit_graph),
                              "fit_scope":contract["wishart_fit_scope"],"vertices":fit_graph.vertex_count,
                              "assertions":fit_graph.edge_count,"source_graph_sha256":identity["graph_sha256"]}
            if wi.exists() and json.loads(wi.read_text())!=wishart_identity:
                raise ValueError("Wishart input identity mismatch")
            _json_atomic(wi,wishart_identity)
            if resume and (target/"COMPLETED").is_file():
                if not (target/"hierarchy.json").is_file():
                    raise ValueError("Completed Wishart run is missing report")
                report["wishart"]={"status":"complete","output":str(target),"input":wishart_identity}
            else:
                estimate=max(250_000_000,512*fit_graph.edge_count+4096*fit_graph.vertex_count)
                if estimate>_available_memory_bytes()*.5:
                    report["wishart"]={"status":"skipped_ram","estimated_bytes":estimate}
                else:
                    prepared,layers=prepare_typed_wishart(fit_graph)
                    execution=load_colab_options(wishart_config)
                    execution=replace(execution,cpu_workers=min(execution.cpu_workers,_available_cpus()))
                    if contract["device"] is not None:
                        execution=replace(execution,device=contract["device"])
                    has_checkpoint=any(target.glob("checkpoints/level_*/manifest.json"))
                    result=run_wishart_hierarchy(
                        prepared,directed=True,initial_relation_layers=layers,
                        options=load_wishart_options(wishart_config),
                        dictionary_options=load_dictionary_options(wishart_config),
                        execution_options=execution,output_dir=target,
                        checkpoint_input_hash=wishart_identity["graph_sha256"],
                        checkpoint_code_revision=contract["revision"],
                        resume=resume and has_checkpoint,
                        checkpoint_hook=lambda _p,event:checkpoint(event))
                    report["wishart"]={"status":"complete","output":str(target),
                                       "input":wishart_identity,"summary":result.to_dict()}
                    checkpoint({"stage":"wishart_completed"})
    # The H1 winner is fit ONLY on train; Wishart uses the same graph in
    # method=both. Never compute hierarchy-conditioned diagnostics on test.
    hierarchies={}
    if (root/"nsbm"/"COMPLETED").is_file():
        actual=_load_graph(root/"nsbm"/"data"/"train")
        if _sha_bytes(actual)!=_sha_bytes(fit_graph):
            raise ValueError("nSBM training graph identity mismatch")
        hierarchies["nsbm"]=load_nsbm_hierarchy(root/"nsbm")
    if (root/"wishart"/"COMPLETED").is_file():
        hierarchies["wishart"]=load_wishart_hierarchy(root/"wishart",expected_nodes=fit_graph.node_ids)
    diagnostics={name:self_similarity_report(fit_graph,hierarchy,seed=h1_config.seed,
                                             **contract["diagnostics"])
                 for name,hierarchy in hierarchies.items()}
    _json_atomic(root/"self_similarity.json",diagnostics)
    report["self_similarity"]="self_similarity.json"
    report["hierarchy_methods"]=sorted(hierarchies)
    if len(hierarchies)==2:
        compare=compare_hierarchies(hierarchies["wishart"],hierarchies["nsbm"],
                                   min_shared=contract["comparison"]["min_shared"])
        _json_atomic(root/"hierarchy_comparison.json",compare)
        report["hierarchy_comparison"]="hierarchy_comparison.json"
    report["status"]="processed"
    return report


def _compare_tasks(output,reports,options):
    """Compare global/local, window scales, controls and independently refit p-samples.

    Use a bounded cache of original-vertex partitions, not complete graph
    copies. No cherry-picked subset if the requested comparison budget fails.
    """
    eligible=[r for r in reports if r.get("hierarchy_methods")]
    def shape(spec):
        return tuple(spec[k] for k in ("network","window_tokens","shuffle_seed","p","sample_seed"))
    @lru_cache(maxsize=8)
    def load(task,method):
        root=output/task
        return (load_nsbm_hierarchy(root/"nsbm") if method=="nsbm"
                else load_wishart_hierarchy(root/"wishart"))
    def classify(a,b):
        x,y=a["spec"],b["spec"]
        d,e=x["document_key"],y["document_key"]
        if shape(x)==shape(y) and d!=e:
            if d is None or e is None:
                return "global_local"
            if options["compare_all_documents"]:
                return "local_local"
        if d!=e:
            return None
        if x["network"]!=y["network"]:
            if (x["shuffle_seed"] is None and y["shuffle_seed"] is None and
                    x["p"] is None and y["p"] is None):
                return "cross_network_lexical_alignment"
            return None
        if x["window_tokens"]==y["window_tokens"] and x["shuffle_seed"]==y["shuffle_seed"]:
            if (x["p"] is None)!=(y["p"] is None):
                return "p_sample_refit"
        if x["p"] is None and y["p"] is None:
            if x["window_tokens"]==y["window_tokens"] and (x["shuffle_seed"] is None)!=(y["shuffle_seed"] is None):
                return "position_shuffle_refit"
            if x["window_tokens"]!=y["window_tokens"] and x["shuffle_seed"] is None and y["shuffle_seed"] is None:
                return "window_scale_refit"
        return None
    # Count before materializing any comparison result; no silent truncation.
    count=0
    for a,b in combinations(eligible,2):
        if classify(a,b):
            count+=len(set(a["hierarchy_methods"])&set(b["hierarchy_methods"]))
            if count>options["max_comparisons"]:
                return {"status":"skipped_budget","max_comparisons":options["max_comparisons"],
                        "requested_at_least":count,"pairs":[]}
    pairs=[]
    for a,b in combinations(eligible,2):
        kind=classify(a,b)
        if kind is None:
            continue
        overlap=len(set(a["source_document_keys"])&set(b["source_document_keys"]))
        for method in sorted(set(a["hierarchy_methods"])&set(b["hierarchy_methods"])):
            result=compare_hierarchies(load(a["task"],method),load(b["task"],method),
                                       min_shared=options["min_shared"],
                                       lexical_alignment=kind=="cross_network_lexical_alignment")
            pairs.append({"left_task":a["task"],"right_task":b["task"],"method":method,
                          "kind":kind,"shared_source_documents":overlap,
                          "disjoint_document_cohorts":overlap==0,
                          "comparison":result})
    return {"status":"descriptive","pairs":pairs,
            "warning":"Agreement is not a significance test. Global/local overlap and nested p-samples are dependent; disjoint cohorts test hierarchy transfer, not held-out link prediction."}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--drive-run-dir",type=Path)
    p.add_argument("--wishart-config",type=Path)
    p.add_argument("--method",choices=("both","nsbm","wishart"),default="both")
    p.add_argument("--scope",choices=("global","documents","both"),default="global")
    p.add_argument("--network",choices=("conceptnet","text","both"),default="conceptnet")
    p.add_argument("--document-key",action="append",default=[])
    p.add_argument("--global-document-key",action="append",default=[])
    p.add_argument("--text-window",action="append",type=int)
    p.add_argument("--text-shuffle-seed",action="append",type=int,default=[])
    p.add_argument("--sample-p",action="append",type=float,default=[])
    p.add_argument("--sample-seed",action="append",type=int)
    p.add_argument("--max-candidate-pairs",type=int,default=50_000_000)
    p.add_argument("--sql-threads",type=int,default=4)
    p.add_argument("--sql-memory-limit",default="2GB")
    p.add_argument("--max-vertices",type=int,default=100_000)
    p.add_argument("--max-edges",type=int,default=1_000_000)
    p.add_argument("--restarts",type=int,default=2)
    p.add_argument("--nulls",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--min-restart-ari",type=float,default=.5)
    p.add_argument("--support-null-attempts",type=int,default=8)
    p.add_argument("--device",choices=("auto","cpu","cuda"))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--min-shared",type=int,default=10)
    p.add_argument("--selfsim-nulls",type=int,default=0)
    p.add_argument("--diagnostics-max-vertices",type=int,default=20_000)
    p.add_argument("--diagnostics-max-edges",type=int,default=200_000)
    p.add_argument("--max-comparisons",type=int,default=1000)
    p.add_argument("--compare-all-documents",action="store_true")
    a=p.parse_args(argv)
    kwargs=dict(wishart_config=a.wishart_config,method=a.method,scope=a.scope,
                document_keys=a.document_key,global_document_keys=a.global_document_key,
                network=a.network,text_windows=a.text_window or (5,),text_shuffle_seeds=a.text_shuffle_seed,
                sample_probabilities=a.sample_p,sample_seeds=a.sample_seed or (42,),
                max_candidate_pairs=a.max_candidate_pairs,max_vertices=a.max_vertices,max_edges=a.max_edges,
                h1_config=H1Config(restarts=a.restarts,null_replicates=a.nulls,workers=a.workers,
                                   min_restart_ari=a.min_restart_ari,support_null_attempts=a.support_null_attempts),
                device=a.device,resume=a.resume,min_shared=a.min_shared,selfsim_nulls=a.selfsim_nulls,
                diagnostics_max_vertices=a.diagnostics_max_vertices,diagnostics_max_edges=a.diagnostics_max_edges,
                max_comparisons=a.max_comparisons,compare_all_documents=a.compare_all_documents,
                sql_threads=a.sql_threads,sql_memory_limit=a.sql_memory_limit)
    if a.drive_run_dir is not None:
        from .text_joint_drive import run_joint_drive
        result=run_joint_drive(a.catalogue,a.output,drive_run_dir=a.drive_run_dir,**kwargs)
    else:
        result=run_joint(a.catalogue,a.output,**kwargs)
    print(json.dumps({"tasks":len(result["tasks"]),"output":str(a.output)},ensure_ascii=False))


if __name__=="__main__":
    main()
