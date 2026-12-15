"""Local-first Colab launcher for the joint text-corpus research experiment.

Stages only the verified compact corpus sources, freezes the launch contract
and resource configuration, and delegates model execution and durable
checkpoints to the existing joint runner. No model is implemented here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .text_corpus import sha256
from .text_research import audit_corpus
from .text_corpus_catalog import build_catalogue, open_verified_catalogue
from .hypothesis.runner import (_available_cpus, _available_memory_bytes,
                                _git_revision, _json_atomic, H1Config)
from .text_joint_drive import run_joint_drive, _drive_writer

PROFILES = {
    # Diagnostic pilots, not evidence of statistical significance.
    "PILOT": dict(local_documents=3, global_documents=3, windows=[5],
                  shuffles=[], probabilities=[], sample_seeds=[42],
                  restarts=2, nulls=0, selfsim_nulls=0, candidate_limit=5000,
                  max_levels=4),
    "MULTISCALE": dict(local_documents=10, global_documents=0, windows=[5,20],
                       shuffles=[42], probabilities=[.5], sample_seeds=[42],
                       restarts=3, nulls=0, selfsim_nulls=0, candidate_limit=10000,
                       max_levels=6),
    "CORPUS": dict(local_documents=0, global_documents=0, windows=[5,20],
                   shuffles=[], probabilities=[], sample_seeds=[42],
                   restarts=3, nulls=0, selfsim_nulls=0, candidate_limit=10000,
                   max_levels=6),
    # Use global-only scope for this expensive profile when appropriate.
    "VALIDATION": dict(local_documents=3, global_documents=3, windows=[5],
                       shuffles=[], probabilities=[], sample_seeds=[42],
                       restarts=10, nulls=99, selfsim_nulls=19,
                       candidate_limit=10000, max_levels=6),
}


def _copy_verified(src, dst, digest):
    src, dst = Path(src), Path(dst)
    if dst.is_file() and sha256(dst)==digest:
        return 0
    dst.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix="."+dst.name+".",suffix=".part",dir=dst.parent)
    os.close(fd)
    partial=Path(name)
    try:
        shutil.copyfile(src,partial)
        if sha256(partial)!=digest:
            raise ValueError(f"Source checksum mismatch: {src}")
        os.replace(partial,dst)
        return dst.stat().st_size
    finally:
        partial.unlink(missing_ok=True)


def _compact_manifest(source, *, allow_missing_root_marker):
    """Validate the entire declared cohort before staging any file.

    A missing root marker is recoverable only for a complete manifest.
    The original archive is never published or modified by this reader.
    """
    published = (source/"COMPLETED").is_file()
    if not published and not allow_missing_root_marker:
        raise ValueError(f"Corpus not published (missing COMPLETED): {source}")
    run_bytes = (source/"run.json").read_bytes()
    manifest_bytes = (source/"manifest.json").read_bytes()
    run_hash = hashlib.sha256(run_bytes).hexdigest()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    run = json.loads(run_bytes)
    manifest = json.loads(manifest_bytes)
    if manifest.get("run_sha256") != run_hash:
        raise ValueError(f"Corpus run.json hash mismatch: {source}")
    rows = manifest.get("documents")
    if not isinstance(rows,list) or not rows:
        raise ValueError(f"Corpus has no declared documents: {source}")
    if sorted((r["identity"] for r in rows),key=lambda d:d["doc_id"]) != sorted(
            run["contract"]["documents"],key=lambda d:d["doc_id"]):
        raise ValueError(f"Published documents differ from run contract: {source}")
    ids, keys, texts = set(), set(), set()
    for entry in rows:
        identity = entry["identity"]
        doc_id, key = identity["doc_id"], identity["key"]
        if (not isinstance(doc_id,str) or not doc_id or
                key != hashlib.sha256(doc_id.encode("utf-8")).hexdigest()):
            raise ValueError(f"Invalid or unsafe document key: {source}")
        text_hash = identity["text_sha256"]
        if doc_id in ids or key in keys or text_hash in texts:
            raise ValueError(f"Duplicate document identity or content: {doc_id}")
        ids.add(doc_id)
        keys.add(key)
        texts.add(text_hash)
        if entry["checksums"].get("text.txt") != text_hash:
            raise ValueError(f"Text identity mismatch: {doc_id}")
    if sum(r["edge_count"] for r in rows) != manifest["edge_count"]:
        raise ValueError("Corpus edge count disagrees with document manifests")
    return manifest, run_hash, manifest_hash, published


def stage_compact_corpora(corpora, staging, *, workers=4, reserve_bytes=2**30,
                          allow_missing_root_marker=False):
    """Stable content-keyed local paths, safe across a lost Colab runtime.

    Keep original manifests unmodified. Raw archived edge files are NOT
    staged. These compact mirrors support the joint catalogue, not legacy
    archive readers that expect every original Parquet file. With explicit
    opt-in, a complete but unpublished root manifest can be recovered into
    a verified local compact mirror. Per-document completion markers are
    still mandatory. The original source is read-only.
    """
    if type(allow_missing_root_marker) is not bool:
        raise ValueError("allow_missing_root_marker must be boolean")
    if workers<1 or reserve_bytes<0:
        raise ValueError("Invalid staging resources")
    staging=Path(staging).resolve()
    staging.mkdir(parents=True,exist_ok=True)
    jobs=[]
    roots=[]
    identities=[]
    publications=[]
    seen=set()
    for source in sorted({Path(x).resolve(strict=True) for x in corpora}):
        if staging.is_relative_to(source) or source.is_relative_to(staging):
            raise ValueError("Staging and original corpus roots must be disjoint")
        manifest,run_hash,manifest_hash,published = _compact_manifest(
            source,allow_missing_root_marker=allow_missing_root_marker)
        if not published:
            print(f"[stage] Root COMPLETED missing: {source}; "
                  f"checking all {len(manifest['documents'])} compact documents",flush=True)
        if run_hash in seen:
            raise ValueError("Duplicate corpus run")
        seen.add(run_hash)
        root=staging/(run_hash+"-"+manifest_hash[:24])
        roots.append(root)
        identities.append(dict(source=str(source),run_sha256=run_hash,
                               manifest_sha256=manifest_hash,local_root=str(root),
                               source_root_marker_present=published,
                               verification_scope="compact_research_sources_only"))
        # Copy per-document sources before publishing the root marker.
        for entry in manifest["documents"]:
            key=entry["identity"]["key"]
            a,b=source/"documents"/key,root/"documents"/key
            if not (a/"COMPLETED").is_file():
                raise ValueError(f"Unpublished source document: {a}")
            payload=json.loads((a/"manifest.json").read_text())
            if payload!=entry:
                raise ValueError(f"Source manifest changed: {a}")
            files=[("manifest.json",sha256(a/"manifest.json")),
                   ("COMPLETED",sha256(a/"COMPLETED"))]
            for name in ("occurrences.parquet","assertions.parquet","text.txt"):
                digest=entry["checksums"].get(name)
                if digest is None:
                    raise ValueError(f"Missing compact research source {a/name}")
                files.append((name,digest))
            jobs.append((a,b,files))
        publications.append((source,root,run_hash,manifest_hash,
                             sha256(source/"COMPLETED") if published else None))
    if not roots:
        raise ValueError("No published corpora selected")
    # Conservative disk preflight, without inspecting huge archive parts.
    required=sum((a/name).stat().st_size for a,b,files in jobs
                 for name,_ in files if not (b/name).is_file()
                 or (b/name).stat().st_size!=(a/name).stat().st_size)
    if shutil.disk_usage(staging).free<required+reserve_bytes:
        raise OSError(f"Insufficient local scratch: need at least {required+reserve_bytes} bytes")
    def copy_document(job):
        a,b,files=job
        total=0
        # The document completion marker is written last.
        for name,digest in sorted(files,key=lambda x:x[0]=="COMPLETED"):
            total+=_copy_verified(a/name,b/name,digest)
        return total
    copied=0
    with ThreadPoolExecutor(max_workers=min(workers,max(1,len(jobs)))) as pool:
        futures=[pool.submit(copy_document,j) for j in jobs]
        for i,future in enumerate(as_completed(futures),1):
            copied+=future.result()
            if i==len(jobs) or i%10==0:
                print(f"[stage] {i}/{len(jobs)} documents; copied {copied/2**20:.1f} MiB",
                      flush=True)
    for source,root,run_hash,manifest_hash,marker_hash in publications:
        if sha256(source/"run.json")!=run_hash or sha256(source/"manifest.json")!=manifest_hash:
            raise ValueError(f"Source manifest changed during staging: {source}")
        _copy_verified(source/"run.json",root/"run.json",run_hash)
        _copy_verified(source/"manifest.json",root/"manifest.json",manifest_hash)
        # This marker belongs to the compact LOCAL mirror, not the original
        # edge archive. Remove it if the full compact audit fails.
        marker=root/"COMPLETED"
        try:
            if marker_hash is None:
                _json_atomic(marker,{"scope":"compact_research_sources_only",
                                     "source_root_marker_present":False,
                                     "run_sha256":run_hash,
                                     "manifest_sha256":manifest_hash})
            else:
                _copy_verified(source/"COMPLETED",marker,marker_hash)
            result=audit_corpus(root,verify=True,research_sources_only=True)
        except BaseException:
            marker.unlink(missing_ok=True)
            raise
        if marker_hash is None:
            print(f"[stage] Recovered verified compact corpus: "
                  f"{result['total_documents']} documents; original unchanged",flush=True)
    return roots,identities


def resource_plan(*,cpus,available_bytes,gpu_free_bytes,max_vertices,device):
    """Conservative starting budget; existing fitters enforce their own caps."""
    if cpus<1 or available_bytes<2**30 or max_vertices<1:
        raise ValueError("Insufficient/invalid CPU or RAM resources")
    if device not in ("cpu","cuda"):
        raise ValueError("Use explicit cpu or cuda")
    if device=="cuda" and gpu_free_bytes<2**30:
        raise RuntimeError("CUDA preflight: less than 1 GiB of free VRAM")
    # DuckDB threads share a memory budget. Wishart's Python/CSR/VF2 workers
    # are limited by RAM; graph-tool separately computes per-fit RAM and OMP.
    sql_mb=max(256,min(12000,int(available_bytes*.30/10**6)))
    sql_threads=max(1,min(cpus,sql_mb//256))
    wishart_workers=max(1,min(cpus,available_bytes//(768*2**20)))
    # Bound query tiles against the entire requested node budget, including
    # GPU stable-sort temporary buffers, rather than assuming T4/L4 size.
    batch=128
    if device=="cuda":
        raw=max(1,min(2048,int(gpu_free_bytes*.12/max(1,32*max_vertices))))
        batch=(raw//32)*32 if raw>=32 else raw
    return dict(cpu_available=int(cpus),h1_workers=int(cpus),
                wishart_workers=int(wishart_workers),sql_threads=int(sql_threads),
                sql_memory_limit=f"{sql_mb}MB",gpu_batch_size=int(batch),device=device)


def select_documents(rows,limit):
    """Length-stratified deterministic pilot selection (not a random corpus)."""
    ordered=sorted(rows,key=lambda x:(int(x[1]),x[0]))
    if limit==0 or limit>=len(ordered):
        return sorted(x[0] for x in ordered)
    if limit<1 or not ordered:
        raise ValueError("Invalid document cohort limit")
    if limit==1:
        return [ordered[len(ordered)//2][0]]
    return sorted(ordered[round(i*(len(ordered)-1)/(limit-1))][0]
                  for i in range(limit))


def _settings(raw):
    s=dict(raw)
    if not re.fullmatch(r"[A-Za-z0-9_-]+",s["run_id"]):
        raise ValueError("Use a simple nonempty RUN_ID")
    if s["profile"] not in PROFILES:
        raise ValueError("Unknown profile")
    if s["method"] not in ("both","nsbm","wishart") or s["network"] not in ("both","conceptnet","text"):
        raise ValueError("Invalid method/network")
    if s["scope"] not in ("global","documents","both"):
        raise ValueError("Invalid scope")
    if s["device"] not in ("cpu","cuda"):
        raise ValueError("Use explicit CPU or CUDA")
    if type(s.get("allow_missing_root_marker",False)) is not bool:
        raise ValueError("allow_missing_root_marker must be boolean")
    for field in ("max_vertices","max_edges","max_candidate_pairs","max_comparisons"):
        if type(s[field]) is not int or s[field]<1:
            raise ValueError(f"Invalid {field}")
    return s


def _paths(s):
    work=Path(s["work_root"]).resolve()
    drive=Path(s["drive_root"]).resolve()
    run_id=s["run_id"]
    return (work,drive/"runs"/run_id,drive/"launchers"/run_id/"launch.json",
            work/"catalogues"/(run_id+".duckdb"),work/"runs"/run_id)


def _runtime(s):
    gpu=0
    if s["device"]=="cuda" and s["method"]!="nsbm":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required but unavailable in experiment environment")
        # Actual CUDA sparse/dense backend is PyTorch; run a real operation.
        a=torch.tensor([[1.,2.],[3.,4.]],device="cuda")
        if not torch.allclose(a@a,torch.tensor([[7.,10.],[15.,22.]],device="cuda")):
            raise RuntimeError("CUDA matrix multiply check failed")
        torch.cuda.synchronize()
        gpu=int(torch.cuda.mem_get_info()[0])
    device=s["device"] if s["method"]!="nsbm" else "cpu"
    return resource_plan(cpus=_available_cpus(),available_bytes=_available_memory_bytes(),
                         gpu_free_bytes=gpu,max_vertices=s["max_vertices"],device=device)


def prepare(raw):
    """Stage input and commit a frozen launch plan; no fitting."""
    import yaml
    from .text_joint_experiment import _task_specs
    s=_settings(raw)
    work,remote,launch_path,catalogue,output=_paths(s)
    work.mkdir(parents=True,exist_ok=True)
    for source in map(lambda x:Path(x).resolve(),s["corpora"]):
        if (remote.is_relative_to(source) or launch_path.is_relative_to(source)
                or source.is_relative_to(remote)):
            raise ValueError("Research results must be outside original corpus roots")
    if work.is_relative_to(Path(s["drive_root"]).resolve()):
        raise ValueError("Local scratch must be outside Drive result storage")
    roots,source_identity=stage_compact_corpora(
        s["corpora"],work/"sources",workers=min(6,_available_cpus()),
        allow_missing_root_marker=s.get("allow_missing_root_marker",False))
    request={"settings":s,"revision":_git_revision(),"sources":source_identity}
    runtime=_runtime(s)
    # This directory is reserved for the existing Drive snapshot writer.
    # A launcher manifest lives separately, not inside the run directory.
    with _drive_writer(remote):
        existing=json.loads(launch_path.read_text()) if launch_path.is_file() else None
        if existing and existing["request"]!=request:
            raise ValueError("RUN_ID launch contract changed; use a new RUN_ID")
        if not existing and (remote/"LATEST.json").is_file():
            raise ValueError("Existing experiment has no matching launcher contract")
        remote_cat=remote/"catalogue.duckdb"
        if remote_cat.is_file():
            digest=sha256(remote_cat)
            if catalogue.is_file() and sha256(catalogue)!=digest:
                raise ValueError("Local catalogue differs from Drive; move it aside before restore")
            _copy_verified(remote_cat,catalogue,digest)
        elif not catalogue.is_file():
            build_catalogue(roots,catalogue,threads=runtime["sql_threads"],
                            memory_limit=runtime["sql_memory_limit"],scratch=work/"spill")
        with open_verified_catalogue(catalogue) as db:
            registered={str(Path(r[0]).resolve()) for r in db.execute("SELECT root FROM runs").fetchall()}
            if registered!={str(x) for x in roots}:
                raise ValueError("Catalogue source cohort differs from selected compact corpora")
            rows=db.execute("SELECT document_key,word_count FROM documents_all").fetchall()
            summary=json.loads(db.execute("SELECT summary_json FROM catalogue_metadata").fetchone()[0])
        digest=sha256(catalogue)
        if existing:
            if digest!=existing["catalogue_sha256"]:
                raise ValueError("Catalogue differs from frozen launch plan")
            plan=existing
        else:
            overrides=s.get("overrides",{})
            if not set(overrides)<=set(PROFILES[s["profile"]]):
                raise ValueError("Unknown profile override")
            profile={**PROFILES[s["profile"]],**overrides}
            for field in ("windows","shuffles","probabilities","sample_seeds"):
                profile[field]=sorted(set(profile[field]))
            H1Config(restarts=int(profile["restarts"]),null_replicates=int(profile["nulls"]),
                     workers=runtime["h1_workers"])
            if not profile["windows"] or not all(type(w) is int and 1<=w<=4096 for w in profile["windows"]):
                raise ValueError("Invalid text windows")
            if not all(0<p<1 for p in profile["probabilities"]):
                raise ValueError("Invalid p-sampling probability")
            if profile["probabilities"] and not profile["sample_seeds"]:
                raise ValueError("Missing p-sampling seeds")
            if any(type(seed) is not int or not 0<=seed<2**63 for seed in
                   profile["shuffles"]+profile["sample_seeds"]):
                raise ValueError("Invalid seed")
            if int(profile["selfsim_nulls"])<0 or int(profile["candidate_limit"])<1 or int(profile["max_levels"])<1:
                raise ValueError("Invalid profile budget")
            local=select_documents(rows,int(profile["local_documents"]))
            cohort=select_documents(rows,int(profile["global_documents"]))
            tasks=_task_specs(local,s["scope"],s["network"],profile["windows"],
                              profile["shuffles"],profile["probabilities"],profile["sample_seeds"])
            fits=(len(tasks)*3*int(profile["restarts"])*(1+2*int(profile["nulls"]))
                  if s["method"] in ("nsbm","both") else 0)
            if fits>2000 and not s.get("allow_large_run",False):
                raise ValueError(f"Up to {fits} model fits; explicitly enable allow_large_run or reduce scope")
            config={"wishart":{"metric":"typed_wl","radius":1,"max_ego_nodes":48,
                               "candidate_limit":int(profile["candidate_limit"]),
                               "max_levels":int(profile["max_levels"]),"aggregation":"sum",
                               "random_seed":1729},
                    "dictionary":{"enabled":True,"frequency_scan":"full",
                                  "frequency_scan_batch_size":2000,
                                  "codec":{"emit_transition_archives":False}},
                    "colab":{"device":runtime["device"],"cpu_workers":runtime["wishart_workers"],
                             "gpu_batch_size":runtime["gpu_batch_size"],"min_gpu_types":1,
                             "checkpoint_every_levels":1}}
            plan={"schema":"joint-colab-launch-v1","request":request,"catalogue_sha256":digest,
                  "catalogue_summary":summary,"profile":profile,"resources":runtime,
                  "local_document_keys":local,"global_document_keys":cohort,
                  "wishart_yaml":yaml.safe_dump(config,sort_keys=True),
                  "planned_tasks":len(tasks),"maximum_h1_fits":fits}
        if not remote_cat.is_file():
            _copy_verified(catalogue,remote_cat,digest)
        if not existing:
            launch_path.parent.mkdir(parents=True,exist_ok=True)
            _json_atomic(launch_path,plan)
    print(json.dumps({k:plan[k] for k in ("catalogue_summary","resources","planned_tasks","maximum_h1_fits")},
                     ensure_ascii=False,indent=2),flush=True)
    return plan


def run(raw,*,mode="AUTO"):
    """Use the exact prepared contract; restore automatically on a new VM."""
    s=_settings(raw)
    work,remote,launch_path,catalogue,output=_paths(s)
    plan=json.loads(launch_path.read_text())
    if plan["request"]["settings"]!=s or plan["request"]["revision"]!=_git_revision():
        raise ValueError("Prepared launch settings/revision changed")
    resources=plan["resources"]
    runtime=_runtime(s)
    if s["method"]!="nsbm" and runtime["cpu_available"]<resources["wishart_workers"]:
        raise RuntimeError("RESUME requires at least the frozen Wishart CPU-worker budget; use a larger runtime")
    if runtime["device"]!=resources["device"]:
        raise RuntimeError("RESUME numerical device differs from launch plan")
    frozen_sql_mb=int(resources["sql_memory_limit"].removesuffix("MB"))
    if frozen_sql_mb*10**6>_available_memory_bytes()*.6:
        raise MemoryError("Not enough available RAM for the frozen SQL budget")
    if sha256(catalogue)!=plan["catalogue_sha256"]:
        raise ValueError("Prepared catalogue checksum differs")
    config=work/"launchers"/s["run_id"]/"wishart.yaml"
    config.parent.mkdir(parents=True,exist_ok=True)
    config.write_text(plan["wishart_yaml"],encoding="utf-8")
    profile=plan["profile"]
    h1=H1Config(restarts=int(profile["restarts"]),null_replicates=int(profile["nulls"]),
                workers=resources["h1_workers"])
    has_run=(remote/"LATEST.json").is_file() or (output/"experiment.json").is_file()
    if mode=="NEW" and has_run:
        raise ValueError("Experiment exists; use AUTO or RESUME")
    if mode=="RESUME" and not has_run:
        raise ValueError("No existing experiment to resume; use AUTO")
    return run_joint_drive(catalogue,output,drive_run_dir=remote,resume=has_run,
        wishart_config=config,method=s["method"],scope=s["scope"],network=s["network"],
        document_keys=plan["local_document_keys"] if s["scope"]!="global" else (),
        global_document_keys=plan["global_document_keys"] if s["scope"]!="documents" else (),
        text_windows=tuple(profile["windows"]),text_shuffle_seeds=tuple(profile["shuffles"]),
        sample_probabilities=tuple(profile["probabilities"]),sample_seeds=tuple(profile["sample_seeds"]),
        max_vertices=s["max_vertices"],max_edges=s["max_edges"],
        max_candidate_pairs=s["max_candidate_pairs"],h1_config=h1,
        device=resources["device"],selfsim_nulls=int(profile["selfsim_nulls"]),
        diagnostics_max_vertices=s.get("diagnostics_max_vertices",20000),
        diagnostics_max_edges=s.get("diagnostics_max_edges",200000),
        max_comparisons=s["max_comparisons"],sql_threads=resources["sql_threads"],
        sql_memory_limit=resources["sql_memory_limit"])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run"))
    p.add_argument("--settings",type=Path,required=True)
    p.add_argument("--mode",choices=("AUTO","NEW","RESUME"),default="AUTO")
    args=p.parse_args(argv)
    s=json.loads(args.settings.read_text())
    if args.command=="prepare":
        prepare(s)
    else:
        result=run(s,mode=args.mode)
        print(f"[colab] processed {len(result['tasks'])} tasks",flush=True)


if __name__=="__main__":
    main()
