"""Stage A command-line entrypoint, suitable for Colab subprocess execution."""
import argparse
import json
import os
from pathlib import Path

# Spawned processes must not multiply BLAS/OpenMP thread counts.
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name,"1")

from .artifacts import fingerprint, read_json
from .config import CountConfig
from .runner import run_stage_a, verify_run, resource_plan, _disjoint


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--catalogue")
    source.add_argument("--corpus",action="append",help="Published corpus root; repeat for disjoint compatible roots")
    parser.add_argument("--output",required=True)
    parser.add_argument("--work-root",default="/content/semmap-vector-stage-a")
    parser.add_argument("--drive-run-dir")
    parser.add_argument("--groups-json",help="Optional mapping document_key -> document group (near duplicates etc.)")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--window",type=int,default=5)
    parser.add_argument("--max-lag",type=int,default=20)
    parser.add_argument("--min-count",type=int,default=5)
    parser.add_argument("--fractions",type=float,nargs=3,default=(0.6,0.2,0.2))
    parser.add_argument("--workers",default="auto")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--chunk-pairs",type=int,default=500_000)
    parser.add_argument("--gpu-min-pairs",type=int,default=1_000_000)
    parser.add_argument("--max-candidate-pairs",type=int,default=2_000_000_000)
    parser.add_argument("--max-nnz",type=int,default=50_000_000)
    parser.add_argument("--checkpoint-every",type=int,default=5)
    parser.add_argument("--allow-missing-root-marker",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Resume matching run or start a new one")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args(argv)
    if args.verify_only:
        print(json.dumps(verify_run(args.output),ensure_ascii=False,indent=2))
        return
    if not (args.catalogue or args.corpus):
        parser.error("--catalogue or --corpus required unless --verify-only")
    config=CountConfig(seed=args.seed,fractions=tuple(args.fractions),min_count=args.min_count,
                       window=args.window,max_lag=args.max_lag)
    resources=resource_plan(args.workers,args.device,args.chunk_pairs)
    catalogue=args.catalogue
    if args.corpus:
        from ..text_joint_colab import stage_compact_corpora
        from ..text_corpus_catalog import build_catalogue,open_verified_catalogue
        work=Path(args.work_root).resolve()
        output=Path(args.output).resolve()
        if args.drive_run_dir and not _disjoint(work,args.drive_run_dir):
            raise ValueError("Local work must be separate from Drive results")
        if any(not _disjoint(p,r) for p in (work,output,args.drive_run_dir)
               if p is not None for r in args.corpus):
            raise ValueError("Work/results must be disjoint from original source roots")
        roots,identities=stage_compact_corpora(args.corpus,work/"sources",
                workers=resources["cpus"],allow_missing_root_marker=args.allow_missing_root_marker)
        key=fingerprint([{k:v for k,v in x.items() if k not in ("source","local_root")}
                         for x in identities])
        catalogue=work/"catalogues"/(key+".duckdb")
        if not catalogue.exists():
            build_catalogue(roots,catalogue,threads=resources["aggregate_threads"],
                            memory_limit=f"{resources['aggregate_sql_mb']}MB",
                            scratch=work/"catalogue-spill")
        with open_verified_catalogue(catalogue) as db:
            registered={Path(row[0]).resolve() for row in db.execute("SELECT root FROM runs").fetchall()}
            if registered!={Path(r).resolve() for r in roots}:
                raise ValueError("Catalogue source mismatch")
    groups=read_json(args.groups_json) if args.groups_json else None
    report=run_stage_a(catalogue,args.output,config=config,groups=groups,
              workers=args.workers,device=args.device,chunk_pairs=args.chunk_pairs,
              gpu_min_pairs=args.gpu_min_pairs,max_candidate_pairs=args.max_candidate_pairs,
              max_nnz=args.max_nnz,checkpoint_every=args.checkpoint_every,
              resume=args.resume,drive_run_dir=args.drive_run_dir)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
