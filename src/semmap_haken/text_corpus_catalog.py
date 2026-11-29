"""Persistent DuckDB catalogue over immutable, published text corpus Parquet.

Only the original occurrence and assertion sources are required for exact
corpus aggregation. Archived (possibly prefix-capped) edges are registered
but never scanned or used to infer missing edges.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

from .text_corpus import _literal, sha256
from .text_research import audit_corpus
from .text_joint_views import build_joint_views, catalogue_summary


def _compatibility(contract):
    """Strict default: only pool the same observed relation and word model."""
    options = contract["options"]
    model = options.get("spacy_model")
    packages = contract["packages"]
    return {
        "schema_version": contract["schema_version"],
        "database_sha256": contract["database_sha256"],
        "relations": sorted(set(
            r if r.startswith("/r/") else "/r/" + r
            for r in options.get("relations", [])
        )),
        "mapping_code_sha256": contract["code_sha256"]["text_conceptnet.py"],
        "conceptnet_local_version": packages["conceptnet-local"],
        "spacy_model": model,
        "spacy_version": packages.get("spacy") if model else None,
        "spacy_model_version": packages.get(model) if model else None,
        # Chunk boundaries can change POS/lemmatization. Storage-only edge
        # caps/partition sizes and worker counts are intentionally excluded.
        "tokenizer_chunk_chars": (
            options.get("chunk_chars", 100_000)
            if model and options.get("chunked_graph") else None
        ),
        "language": "en",
    }


def _collect(roots):
    runs, documents, files = [], [], []
    run_ids, text_hashes = set(), set()
    compatibility = None
    for root in sorted({Path(p).resolve(strict=True) for p in roots}):
        audit = audit_corpus(root, verify=False)
        run_id = audit["run_sha256"]
        if run_id in run_ids:
            raise ValueError(f"Duplicate corpus run: {root}")
        run_ids.add(run_id)
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        contract = run["contract"]
        signature = _compatibility(contract)
        if compatibility is None:
            compatibility = signature
        elif compatibility != signature:
            fields = sorted(k for k in signature if signature[k] != compatibility[k])
            raise ValueError(f"Incompatible corpus run {root}; fields: {fields}")
        manifest_path = root / "manifest.json"
        manifest_hash = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sorted((r["identity"] for r in manifest["documents"]),
                  key=lambda r: r["doc_id"]) != sorted(
                      contract["documents"], key=lambda r: r["doc_id"]):
            raise ValueError(f"Published documents differ from run contract: {root}")
        runs.append((run_id, str(root), manifest_hash,
                     signature["database_sha256"],
                     json.dumps(signature, sort_keys=True)))
        by_id = {r["doc_id"]: r for r in audit["documents"]}
        for entry in manifest["documents"]:
            identity = entry["identity"]
            doc_id = identity["doc_id"]
            row = by_id[doc_id]
            text_hash = identity["text_sha256"]
            if identity["language"] != "en":
                raise ValueError(f"Unsupported language: {doc_id}")
            if text_hash in text_hashes:
                raise ValueError(f"Duplicate text content: {doc_id}; select one copy")
            text_hashes.add(text_hash)
            folder = root / "documents" / row["key"]
            if not (folder / "COMPLETED").is_file():
                raise ValueError(f"Unpublished document: {doc_id}")
            # Only verify files actually used by research. No full scans of
            # 150M-edge archives, which may be capped and are not our input.
            checksums = entry["checksums"]
            if checksums.get("text.txt") != text_hash:
                raise ValueError(f"Text identity mismatch: {doc_id}")
            for name in ("occurrences.parquet", "assertions.parquet"):
                path = folder / name
                if sha256(path) != checksums[name]:
                    raise ValueError(f"Checksum mismatch: {path}")
            doc_key = run_id + ":" + row["key"]
            documents.append((
                doc_key, run_id, doc_id, text_hash, identity["language"],
                identity.get("topic"), row["state"], row["word_count"],
                row["mapped_words"], entry["assertion_count"],
                row["stored_edges"], row["expected_edges"], row["omitted_edges"],
            ))
            for name, digest in sorted(checksums.items()):
                if not name.endswith(".parquet"):
                    continue
                if Path(name).name != name:
                    raise ValueError(f"Unsafe Parquet filename: {name}")
                path = folder / name
                files.append((doc_key, name, str(path.resolve()), digest,
                              name in ("occurrences.parquet", "assertions.parquet")))
        if sha256(manifest_path) != manifest_hash or sha256(root / "run.json") != run_id:
            raise ValueError(f"Source manifest changed during catalogue build: {root}")
        print(f"[catalogue] {root}: {len(manifest['documents'])} documents", flush=True)
    if not documents:
        raise ValueError("No published documents")
    return runs, documents, files


def build_catalogue(corpora, output, *, threads=4, memory_limit="2GB",
                    scratch=None):
    """Publish a new immutable catalogue; never overwrite source or output.

    Absolute external Parquet paths are intentional. Move/rebuild the catalogue
    if sources move. Only compact derived tables are materialized.
    """
    import duckdb
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be positive")
    roots = [Path(p).resolve(strict=True) for p in corpora]
    destination = Path(output).resolve()
    if not roots or destination.suffix != ".duckdb":
        raise ValueError("Provide corpus roots and an output .duckdb file")
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate corpus root")
    if destination.exists():
        raise FileExistsError(destination)
    if any(destination.is_relative_to(root) for root in roots):
        raise ValueError("Output must be outside the immutable source corpus roots")
    runs, documents, files = _collect(roots)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reserve publication lock; never replace a previously published output.
    lock = destination.with_name(destination.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(prefix=".joint-catalogue-", dir=destination.parent) as tmp:
            staged = Path(tmp) / "catalogue.duckdb"
            db = duckdb.connect(str(staged))
            try:
                db.execute(f"SET threads={threads}")
                db.execute("SET memory_limit=" + _literal(memory_limit))
                if scratch is not None:
                    spill = Path(scratch).resolve()
                    if any(spill.is_relative_to(root) for root in roots):
                        raise ValueError("Scratch must be outside the source corpus roots")
                    spill.mkdir(parents=True, exist_ok=True)
                    db.execute("SET temp_directory=" + _literal(str(spill)))
                db.execute("""CREATE TABLE runs (
                    run_id VARCHAR PRIMARY KEY, root VARCHAR, manifest_sha256 VARCHAR,
                    database_sha256 VARCHAR, compatibility_json VARCHAR)""")
                db.executemany("INSERT INTO runs VALUES (?,?,?,?,?)", runs)
                db.execute("""CREATE TABLE documents_all (
                    document_key VARCHAR PRIMARY KEY, run_id VARCHAR, doc_id VARCHAR,
                    text_sha256 VARCHAR UNIQUE, language VARCHAR, topic VARCHAR,
                    archived_graph_state VARCHAR, word_count BIGINT, mapped_words BIGINT,
                    assertion_count BIGINT, stored_edges BIGINT,
                    expected_edges HUGEINT, omitted_edges HUGEINT)""")
                db.executemany("INSERT INTO documents_all VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", documents)
                db.execute("""CREATE TABLE parquet_files (
                    document_key VARCHAR, file_name VARCHAR, path VARCHAR UNIQUE,
                    sha256 VARCHAR, verified_research_source BOOLEAN)""")
                db.executemany("INSERT INTO parquet_files VALUES (?,?,?,?,?)", files)
                build_joint_views(db)
                summary = catalogue_summary(db)
                db.execute("CREATE TABLE catalogue_metadata (schema_version INTEGER, summary_json VARCHAR)")
                db.execute("INSERT INTO catalogue_metadata VALUES (1, ?)",
                           [json.dumps(summary, sort_keys=True)])
                db.execute("CHECKPOINT")
            finally:
                db.close()
            # Source files are immutable by contract. Recheck the small
            # publication metadata before publishing the derived snapshot.
            for run_id, root, manifest_hash, *_ in runs:
                if (sha256(Path(root) / "run.json") != run_id or
                    sha256(Path(root) / "manifest.json") != manifest_hash or
                    not (Path(root) / "COMPLETED").is_file()):
                    raise ValueError(f"Source changed during build: {root}")
            # Recheck the actual compact research inputs, not merely their
            # manifests, so a change during SQL scans cannot be published.
            for _, name, path, digest, used in files:
                if used and sha256(Path(path)) != digest:
                    raise ValueError(f"Research source changed during build: {path}")
            if destination.exists():
                raise FileExistsError(destination)
            os.replace(staged, destination)
        return {"output": str(destination), **summary}
    finally:
        lock.unlink(missing_ok=True)


def verify_catalogue_sources(db):
    """Check the external sources against the immutable catalogue registry.

    Do not scan capped edge archives. A moved or changed source is a hard
    error for research queries; a materialized snapshot can be inspected
    separately with an explicitly unchecked read-only DuckDB connection.
    """
    for root, run_id, manifest_hash in db.execute(
        "SELECT root, run_id, manifest_sha256 FROM runs ORDER BY run_id"
    ).fetchall():
        root = Path(root)
        if (not (root / "COMPLETED").is_file() or
                sha256(root / "run.json") != run_id or
                sha256(root / "manifest.json") != manifest_hash):
            raise ValueError(f"Catalogue source contract changed: {root}")
    for path, digest in db.execute(
        "SELECT path, sha256 FROM parquet_files WHERE verified_research_source ORDER BY path"
    ).fetchall():
        source = Path(path)
        if not (source.parent / "COMPLETED").is_file():
            raise ValueError(f"Catalogue document is no longer published: {source.parent}")
        if sha256(source) != digest:
            raise ValueError(f"Catalogue research source checksum mismatch: {path}")


@contextmanager
def open_verified_catalogue(path):
    """Open read-only and verify all registered research sources."""
    import duckdb
    with duckdb.connect(str(path), read_only=True) as db:
        if db.execute("SELECT schema_version FROM catalogue_metadata").fetchone() != (1,):
            raise ValueError("Unsupported joint catalogue schema")
        verify_catalogue_sources(db)
        yield db


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="append", required=True, type=Path,
                        help="Published corpus root; repeat for multiple runs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build_catalogue(
        args.corpus, args.output, threads=args.threads,
        memory_limit=args.memory_limit, scratch=args.scratch,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
