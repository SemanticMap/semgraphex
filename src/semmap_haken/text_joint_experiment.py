"""Run Wishart and/or H1 on the same verified catalogue concept graph.

A bounded, serial pilot driver (one graph at a time). Existing algorithms
retain their own checkpoints. No implicit edge truncation, no new model.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from .text_corpus import sha256
from .text_corpus_catalog import open_verified_catalogue
from .text_joint_views import load_corpus_research_input
from .hypothesis.runner import H1Config, run_h1, _sha_bytes, _git_revision, _json_atomic
from .text_wishart_adapter import prepare_typed_wishart
from .wishart_config import load_wishart_options, load_dictionary_options, load_colab_options
from .wishart_hierarchy import run_wishart_hierarchy


def run_joint(catalogue, output, *, wishart_config=None, method="both",
              scope="global", document_keys=(), max_vertices=100_000,
              max_edges=1_000_000, h1_config=None, device=None, resume=False):
    if method not in ("both", "wishart", "nsbm") or scope not in ("global", "documents", "both"):
        raise ValueError("Invalid method or scope")
    if method != "nsbm" and wishart_config is None:
        raise ValueError("Wishart configuration required")
    if document_keys and scope == "global":
        raise ValueError("Document keys require documents/both scope")
    h1_config = h1_config or H1Config(restarts=2, null_replicates=0)
    catalogue = Path(catalogue).resolve(strict=True)
    output = Path(output).resolve()
    with open_verified_catalogue(catalogue) as db:
        keys = [x[0] for x in db.execute(
            "SELECT document_key FROM documents_all ORDER BY document_key"
        ).fetchall()]
    if document_keys:
        if not set(document_keys) <= set(keys):
            raise ValueError("Unknown selected document_key")
        keys = sorted(set(document_keys))
    tasks = ([None] if scope in ("global", "both") else []) + (
        keys if scope in ("documents", "both") else [])
    revision = _git_revision()
    contract = {
        "schema": "joint-concept-experiment-v1",
        "catalogue_sha256": sha256(catalogue),
        "method": method, "scope": scope, "document_keys": tasks,
        "max_vertices": max_vertices, "max_edges": max_edges,
        "h1_config": asdict(h1_config), "device": device,
        "wishart_config_sha256": sha256(Path(wishart_config)) if wishart_config else None,
        "revision": revision,
        "weight_semantics": "directed unique assertion multiplicities for both methods",
    }
    path = output / "experiment.json"
    if resume:
        if not path.is_file() or json.loads(path.read_text()) != contract:
            raise ValueError("Joint RESUME contract mismatch")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(output)
        output.mkdir(parents=True, exist_ok=True)
        _json_atomic(path, contract)
    progress_path = output / "progress.json"
    reports = []
    for i, key in enumerate(tasks):
        task_id = "global" if key is None else hashlib.sha256(key.encode()).hexdigest()
        root = output / task_id
        root.mkdir(exist_ok=True)
        report = {"document_key": key, "task": task_id}
        print(f"[joint] {i+1}/{len(tasks)} {task_id}", flush=True)
        try:
            item = load_corpus_research_input(catalogue, document_key=key,
                                             max_vertices=max_vertices, max_edges=max_edges)
        except ValueError as exc:
            # Oversize is a recorded skip. Integrity and other failures are fatal.
            if "exceeds budget:" not in str(exc):
                raise
            report.update(status="skipped_budget", reason=str(exc))
            reports.append(report)
            _json_atomic(progress_path, {"completed": i+1, "total": len(tasks), "reports": reports})
            continue
        graph = item.graph
        report.update(vertices=graph.vertex_count, assertions=graph.edge_count)
        if graph.vertex_count < 2 or graph.edge_count == 0:
            report.update(status="skipped_empty")
        else:
            identity = {**item.source_contract, "graph_sha256": _sha_bytes(graph)}
            ip = root / "input.json"
            if ip.exists():
                if json.loads(ip.read_text()) != identity:
                    raise ValueError("Joint graph identity mismatch")
            else:
                _json_atomic(ip, identity)
            if method in ("both", "nsbm"):
                target = root / "nsbm"
                if graph.edge_count < 2:
                    report["nsbm"] = {"status": "inconclusive", "reason": "too few assertions"}
                else:
                    try:
                        ans = run_h1(graph, target, config=h1_config,
                                     source_contract=identity, support=item.support,
                                     resume=resume and (target / "manifest.json").is_file())
                        report["nsbm"] = {"status": ans["status"], "report": str(target / "report.json")}
                    except MemoryError as exc:
                        report["nsbm"] = {"status": "skipped_ram", "reason": str(exc)}
                    except ValueError as exc:
                        if "no held-out test edges" not in str(exc):
                            raise
                        report["nsbm"] = {"status": "inconclusive", "reason": str(exc)}
            if method in ("both", "wishart"):
                target = root / "wishart"
                if resume and (target / "COMPLETED").is_file():
                    report["wishart"] = {"status": "complete", "output": str(target)}
                else:
                    prepared, layers = prepare_typed_wishart(graph)
                    execution = load_colab_options(wishart_config)
                    if device is not None:
                        execution = replace(execution, device=device)
                    result = run_wishart_hierarchy(
                        prepared, directed=True, initial_relation_layers=layers,
                        options=load_wishart_options(wishart_config),
                        dictionary_options=load_dictionary_options(wishart_config),
                        execution_options=execution, output_dir=target,
                        checkpoint_input_hash=identity["graph_sha256"],
                        checkpoint_code_revision=revision,
                        resume=resume and target.is_dir() and any(target.iterdir()),
                    )
                    report["wishart"] = {"status": "complete", "output": str(target),
                                         "summary": result.to_dict()}
            report["status"] = "processed"
        reports.append(report)
        _json_atomic(progress_path, {"completed": i+1, "total": len(tasks), "reports": reports})
    _json_atomic(output / "report.json", {"tasks": reports, "contract": contract})
    return {"tasks": reports, "contract": contract}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wishart-config", type=Path)
    p.add_argument("--method", choices=("both", "nsbm", "wishart"), default="both")
    p.add_argument("--scope", choices=("global", "documents", "both"), default="global")
    p.add_argument("--document-key", action="append", default=[])
    p.add_argument("--max-vertices", type=int, default=100_000)
    p.add_argument("--max-edges", type=int, default=1_000_000)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--nulls", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    result = run_joint(args.catalogue, args.output, wishart_config=args.wishart_config,
                       method=args.method, scope=args.scope, document_keys=args.document_key,
                       max_vertices=args.max_vertices, max_edges=args.max_edges,
                       h1_config=H1Config(restarts=args.restarts, null_replicates=args.nulls,
                                          workers=args.workers),
                       device=args.device, resume=args.resume)
    print(json.dumps({"tasks": len(result["tasks"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
