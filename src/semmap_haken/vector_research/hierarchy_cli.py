"""Stage C CLI. No work on corpus or Stage B factors is repeated."""
import argparse
import json
import os

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key,"1")

from .hierarchy_config import HierarchyConfig
from .hierarchy_runner import run_stage_c,verify_c


def variant(value):
    try:
        b,d,a=value.split(":")
        return float(b),int(d),float(a)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Variant must be beta:rank:alpha") from exc


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-a")
    p.add_argument("--stage-a-drive")
    p.add_argument("--stage-b")
    p.add_argument("--stage-b-drive")
    p.add_argument("--input-cache")
    p.add_argument("--output",required=True)
    p.add_argument("--drive-run-dir")
    p.add_argument("--profile",choices=("core","sensitivity"),default="core")
    p.add_argument("--variant",type=variant,action="append")
    p.add_argument("--primary",type=variant,default=(.75,100,.5))
    p.add_argument("--near-zero-rtol",type=float,default=1e-6)
    p.add_argument("--graph-ks",type=int,nargs="+",default=(10,20,40))
    p.add_argument("--primary-graph-k",type=int,default=20)
    p.add_argument("--neighbor-rule",choices=("union","mutual"),default="union")
    p.add_argument("--wishart-ks",type=int,nargs="+",default=(2,3,4,5))
    p.add_argument("--primary-wishart-k",type=int,default=3)
    p.add_argument("--significance",type=float,default=.1)
    p.add_argument("--min-cluster-size",type=int,default=2)
    p.add_argument("--min-cluster-mass",type=int,default=2)
    p.add_argument("--max-levels",type=int,default=8)
    p.add_argument("--heat-bandwidth",type=float)
    p.add_argument("--raw-ppmi",action="store_true")
    p.add_argument("--no-nsbm",action="store_true")
    p.add_argument("--nsbm-all-geometry",action="store_true")
    p.add_argument("--restarts",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--match-ratio",type=float,default=1.2)
    p.add_argument("--max-ami-pairs",type=int,default=500_000)
    p.add_argument("--max-cards-per-level",type=int,default=20)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--threads",default="auto")
    p.add_argument("--batch-size",type=int,default=1024)
    p.add_argument("--sbm-workers",default="auto")
    p.add_argument("--graph-tool-command-json")
    p.add_argument("--fit-timeout",type=int,default=0)
    p.add_argument("--max-sbm-edges",type=int,default=20_000_000)
    p.add_argument("--max-sparse-work",type=int,default=50_000_000_000)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args(argv)
    if a.verify_only:
        report=verify_c(a.output)
    else:
        if not(a.stage_a or a.stage_a_drive) or not(a.stage_b or a.stage_b_drive):
            p.error("Both verified Stage A and B required")
        variants=a.variant or [a.primary,(1.,100,.5)]
        if not a.variant and a.profile=="sensitivity":
            variants += [(.75,d,.5) for d in (10,25,50,200,300)]+[(.75,100,x) for x in (0.,1.)]
        variants=tuple(dict.fromkeys(variants))
        c=HierarchyConfig(variants=variants,primary=a.primary,near_zero_rtol=a.near_zero_rtol,
            graph_ks=tuple(sorted(set(a.graph_ks))),primary_graph_k=a.primary_graph_k,neighbor_rule=a.neighbor_rule,
            wishart_ks=tuple(sorted(set(a.wishart_ks))),primary_wishart_k=a.primary_wishart_k,
            significance=a.significance,min_cluster_size=a.min_cluster_size,min_cluster_mass=a.min_cluster_mass,
            max_levels=a.max_levels,heat_bandwidth=a.heat_bandwidth,raw_ppmi=a.raw_ppmi,nsbm=not a.no_nsbm,
            nsbm_all_geometry=a.nsbm_all_geometry,restarts=a.restarts,seed=a.seed,match_ratio=a.match_ratio,
            max_ami_pairs=a.max_ami_pairs,max_cards_per_level=a.max_cards_per_level)
        command=json.loads(a.graph_tool_command_json) if a.graph_tool_command_json else None
        if command is not None and (not isinstance(command,list) or not all(isinstance(x,str) for x in command)):
            p.error("--graph-tool-command-json must be a JSON argv list")
        report=run_stage_c(a.stage_a,a.stage_b,a.output,stage_a_drive=a.stage_a_drive,
            stage_b_drive=a.stage_b_drive,input_cache=a.input_cache,drive_run_dir=a.drive_run_dir,
            config=c,device=a.device,threads=a.threads,batch_size=a.batch_size,sbm_workers=a.sbm_workers,
            graph_tool_command=command,fit_timeout=a.fit_timeout,max_sbm_edges=a.max_sbm_edges,
            max_sparse_work=a.max_sparse_work,resume=a.resume)
    summary={k:report[k] for k in ("data_status","evidence_status","backend","wall_seconds","population","text_graph")}
    summary["wishart"]={key:dict(direct=[{k:m[k] for k in ("k","clusters","noise","clustered")} for m in v["direct"]],
        recursive={mode:dict(blocks_by_level=m["blocks_by_level"],native_rms_radius_by_level=m["native_rms_radius_by_level"],stop_reason=m["stop_reason"])
                   for mode,m in v["recursive"].items()}) for key,v in report["wishart"].items()}
    summary["sbm"]={key:dict(delta_mdl_bits=v["delta_mdl_bits"],delta_mdl_bits_per_edge=v["delta_mdl_bits_per_edge"],
        flat_blocks=v["flat_best"]["blocks_by_level"],nested_blocks=v["nested_best"]["blocks_by_level"],
        flat_restart_ari_median=v["flat_restart_ari_median"],nested_restart_ari_median=v["nested_restart_ari_median"])
        for key,v in report["sbm"].items()}
    summary["analysis"]={k:v for k,v in report["analysis"].items() if k!="levels"}
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
