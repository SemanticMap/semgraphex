"""CLI for Stage B; use a verified Stage A local or Drive snapshot."""
import argparse
import json

from .svd_config import SVDConfig
from .svd_runner import run_stage_b,verify_b


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-a")
    p.add_argument("--stage-a-drive")
    p.add_argument("--input-cache")
    p.add_argument("--output",required=True)
    p.add_argument("--drive-run-dir")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--betas",type=float,nargs="+",default=(.75,1.))
    p.add_argument("--shift",type=float,default=1.)
    p.add_argument("--rank-max",type=int,default=300)
    p.add_argument("--primary-rank",type=int,default=100)
    p.add_argument("--ranks",type=int,nargs="+",default=(10,25,50,100,200,300))
    p.add_argument("--alphas",type=float,nargs="+",default=(0.,.5,1.))
    p.add_argument("--primary-alpha",type=float,default=.5)
    p.add_argument("--oversampling",type=int,default=20)
    p.add_argument("--n-iter",type=int,default=7)
    p.add_argument("--dtype",choices=("float32","float64"),default="float32")
    p.add_argument("--rank-rtol",type=float,default=1e-6)
    p.add_argument("--residual-tol",type=float,default=.10)
    p.add_argument("--mode-residual-tol",type=float,default=.25)
    p.add_argument("--orthogonality-tol",type=float,default=5e-4)
    p.add_argument("--threads",default="auto")
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--audit-device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--pipeline",choices=("auto","on","off"),default="auto")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args(argv)
    if a.verify_only:
        print(json.dumps(verify_b(a.output),ensure_ascii=False,indent=2))
        return
    if not (a.stage_a or a.stage_a_drive):
        p.error("--stage-a or --stage-a-drive required")
    c=SVDConfig(seed=a.seed,betas=tuple(a.betas),shift=a.shift,rank_max=a.rank_max,
                primary_rank=a.primary_rank,ranks=tuple(a.ranks),alphas=tuple(a.alphas),
                primary_alpha=a.primary_alpha,oversampling=a.oversampling,n_iter=a.n_iter,
                dtype=a.dtype,rank_rtol=a.rank_rtol,residual_tol=a.residual_tol,
                mode_residual_tol=a.mode_residual_tol,orthogonality_tol=a.orthogonality_tol)
    report=run_stage_b(a.stage_a,a.output,stage_a_drive=a.stage_a_drive,
            input_cache=a.input_cache,drive_run_dir=a.drive_run_dir,config=c,
            device=a.device,threads=a.threads,resume=a.resume,
            audit_device=a.audit_device,pipeline=a.pipeline)
    summary=dict(data_status=report["data_status"],evidence_status=report["evidence_status"],
                 matrix_shape=report["matrix_shape"],backend=report["backend"],pipeline=report.get("pipeline"),
                 wall_seconds=report["wall_seconds"],cpu_peak_rss_bytes=report["cpu_peak_rss_bytes"],
                 variants={key:dict(ppmi=v["ppmi"],primary_embedding=v["primary_embedding"],
                    factor_audit={k:x for k,x in v["factor_audit"].items() if not k.startswith("per_mode_")},
                    ranks_energy_fraction=v["ranks_energy_fraction"],available_ranks=v["available_ranks"])
                    for key,v in report["variants"].items()})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
