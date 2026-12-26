"""Verified catalogue, document groups, normalized positions and train vocabulary."""
from collections import Counter
import math
from pathlib import Path
import time

from .artifacts import sha, fingerprint, stage_directory, verify_stage, write_json
from ..text_lexical import NORMALIZED_WORD_SQL, lexeme_uri


def audit_catalogue(catalogue):
    from ..text_corpus_catalog import open_verified_catalogue
    with open_verified_catalogue(catalogue) as db:
        roots = [r[0] for r in db.execute("SELECT root FROM runs ORDER BY run_id").fetchall()]
        cur = db.execute("""SELECT document_key, run_id, doc_id, text_sha256, language,
            topic, archived_graph_state, word_count, mapped_words, assertion_count,
            stored_edges, expected_edges, omitted_edges
            FROM documents_all ORDER BY document_key""")
        names = [x[0] for x in cur.description]
        docs = [dict(zip(names, row)) for row in cur.fetchall()]
        files = {}
        for key, name, path, digest in db.execute("""SELECT document_key,file_name,path,sha256
            FROM parquet_files WHERE verified_research_source ORDER BY document_key,file_name""").fetchall():
            if name in files.setdefault(key, {}):
                raise ValueError("Duplicate compact source")
            files[key][name] = dict(path=path, sha256=digest)
        runs = [dict(run_id=a, manifest_sha256=b, database_sha256=c)
                for a,b,c in db.execute("SELECT run_id,manifest_sha256,database_sha256 FROM runs ORDER BY run_id").fetchall()]
    for d in docs:
        source = files.get(d["document_key"], {})
        if set(source) != {"occurrences.parquet", "assertions.parquet"}:
            raise ValueError("Incomplete compact source registry")
        text = Path(source["occurrences.parquet"]["path"]).parent / "text.txt"
        if sha(text) != d["text_sha256"]:
            raise ValueError(f"Source text checksum mismatch: {text}")
        if d["word_count"] < 0:
            raise ValueError("Negative document length")
        d["sources"] = source
    if not docs or len({d["text_sha256"] for d in docs}) != len(docs):
        raise ValueError("Empty or duplicate document cohort")
    if set(files) != {d["document_key"] for d in docs}:
        raise ValueError("File/document registry mismatch")
    # Physical paths and catalogue file layout need not survive VM loss.
    identity = dict(runs=runs, documents=[
        {**{k:v for k,v in d.items() if k != "sources"},
         "sources": {k:v["sha256"] for k,v in d["sources"].items()}}
        for d in docs])
    return docs, roots, identity


def split_documents(docs, fractions, seed, groups=None):
    """Stable grouped split. An explicit mapping can group near duplicates."""
    groups = {} if groups is None else dict(groups)
    keys = {d["document_key"] for d in docs}
    if set(groups) - keys or any(not isinstance(v,str) or not v for v in groups.values()):
        raise ValueError("Invalid document group mapping")
    members = {}
    seen_text = {}
    for d in docs:
        key, digest = d["document_key"], d["text_sha256"]
        group = groups.get(key, "text:" + digest)
        if digest in seen_text and seen_text[digest] != group:
            raise ValueError("Duplicate text assigned to different groups")
        seen_text[digest] = group
        members.setdefault(group, []).append(d)
    active = [i for i,f in enumerate(fractions) if f > 0]
    n = len(members)
    if n < len(active):
        raise ValueError("Too few independent document groups for requested split")
    # Largest remainder with a guaranteed group per requested split.
    ideal = [n*f for f in fractions]
    sizes = [max(1, math.floor(ideal[i])) if i in active else 0 for i in range(3)]
    while sum(sizes) > n:
        i = max((i for i in active if sizes[i]>1), key=lambda i:(sizes[i]-ideal[i],-i))
        sizes[i] -= 1
    while sum(sizes) < n:
        i = max(active, key=lambda i:(ideal[i]-sizes[i],-i))
        sizes[i] += 1
    order = sorted(members, key=lambda g:(fingerprint([seed,g]),g))
    out = []
    offset = 0
    for name, size in zip(("train","validation","test"), sizes):
        for group in order[offset:offset+size]:
            for d in members[group]:
                out.append(dict(document_key=d["document_key"], group_id=group,
                                split=name, word_count=d["word_count"]))
        offset += size
    return sorted(out, key=lambda x:x["document_key"])


def sql_literal(s):
    return "'" + str(s).replace("'", "''") + "'"


def sql_connect(memory_mb, threads=1, scratch=None):
    import duckdb
    db = duckdb.connect(":memory:")
    db.execute(f"SET threads={int(threads)}")
    db.execute("SET memory_limit=" + sql_literal(f"{int(memory_mb)}MB"))
    if scratch is not None:
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        db.execute("SET temp_directory=" + sql_literal(scratch))
    return db


def copy_query(db, query, path):
    db.execute("COPY (" + query + ") TO " + sql_literal(path) + " (FORMAT PARQUET, COMPRESSION ZSTD)")


def normalize_document(job):
    """Spawn-safe worker, only local compact files. Preserve all word positions."""
    d, target, identity, memory_mb = job
    target = Path(target)
    if target.exists():
        return verify_stage(target, identity)["metadata"]
    started = time.monotonic()
    source = d["sources"]["occurrences.parquet"]
    with stage_directory(target, identity) as (work, metadata):
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("Occurrence source changed before normalization")
        with sql_connect(memory_mb, scratch=work.parent / "spill") as db:
            db.execute(f"""CREATE TEMP TABLE tokens AS
                SELECT occurrence_id,
                    row_number() OVER (ORDER BY occurrence_id)-1 AS pos,
                    {NORMALIZED_WORD_SQL} AS word
                FROM read_parquet(?) o""", [source["path"]])
            total, unique_ids, bad = db.execute("""SELECT count(*),count(DISTINCT occurrence_id),
                count(*) FILTER (WHERE word IS NULL OR word='' OR occurrence_id IS NULL)
                FROM tokens""").fetchone()
            if total != d["word_count"] or unique_ids != total or bad:
                raise ValueError("Invalid original token positions or lexical identities")
            copy_query(db, "SELECT pos,word FROM tokens ORDER BY pos", work / "tokens.parquet")
            copy_query(db, "SELECT word,count(*)::BIGINT AS n FROM tokens GROUP BY word ORDER BY word",
                       work / "frequencies.parquet")
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("Occurrence source changed during normalization")
        metadata.update(document_key=d["document_key"], tokens=total,
                        backend="duckdb_cpu", wall_seconds=time.monotonic()-started)
    return metadata


def export_corpus(target, identity, docs, splits, audit, memory_mb):
    if Path(target).exists():
        return verify_stage(target, identity)
    with stage_directory(target, identity) as (work, meta):
        with sql_connect(memory_mb, scratch=work.parent / "spill") as db:
            db.execute("""CREATE TABLE docs(document_key VARCHAR, run_id VARCHAR, doc_id VARCHAR,
                text_sha256 VARCHAR, language VARCHAR, topic VARCHAR, archived_graph_state VARCHAR,
                word_count BIGINT, mapped_words BIGINT, assertion_count BIGINT,
                stored_edges BIGINT, expected_edges HUGEINT, omitted_edges HUGEINT,
                occurrence_sha256 VARCHAR, assertion_sha256 VARCHAR)""")
            db.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
                tuple(d[k] for k in ("document_key","run_id","doc_id","text_sha256","language","topic",
                    "archived_graph_state","word_count","mapped_words","assertion_count","stored_edges",
                    "expected_edges","omitted_edges")) +
                (d["sources"]["occurrences.parquet"]["sha256"],d["sources"]["assertions.parquet"]["sha256"])
                for d in docs])
            db.execute("""CREATE TABLE splits(document_key VARCHAR, group_id VARCHAR,
                split VARCHAR, word_count BIGINT)""")
            db.executemany("INSERT INTO splits VALUES (?,?,?,?)", [
                (s["document_key"],s["group_id"],s["split"],s["word_count"]) for s in splits])
            copy_query(db, "SELECT * FROM docs ORDER BY document_key", work / "documents.parquet")
            copy_query(db, "SELECT * FROM splits ORDER BY document_key", work / "splits.parquet")
        write_json(work / "corpus_audit.json", audit)
        meta.update(documents=len(docs), groups=len({s["group_id"] for s in splits}))
    return verify_stage(target, identity)


def build_vocabulary(target, identity, train_frequency_files, min_count, memory_mb, threads):
    if Path(target).exists():
        return verify_stage(target, identity)["metadata"]
    if not train_frequency_files:
        raise ValueError("No training documents")
    with stage_directory(target, identity) as (work, meta):
        with sql_connect(memory_mb, threads, work.parent / "spill") as db:
            db.create_function("lexical_uri", lexeme_uri, ["VARCHAR"], "VARCHAR")
            db.execute("""CREATE TEMP TABLE frequencies AS
                SELECT word, sum(n)::BIGINT AS train_count, count(*)::BIGINT AS train_doc_freq
                FROM read_parquet(?) GROUP BY word""", [list(map(str,train_frequency_files))])
            db.execute("""CREATE TEMP TABLE vocab AS WITH base AS (
                SELECT word, train_count, train_doc_freq, train_count>=? AS eligible
                FROM frequencies)
                SELECT (row_number() OVER (ORDER BY word)-1)::BIGINT AS term_id,
                    lexical_uri(word) AS lexeme_uri, word AS lemma,
                    train_count, train_doc_freq, eligible,
                    CASE WHEN eligible THEN (sum(eligible::BIGINT) OVER
                        (ORDER BY word ROWS UNBOUNDED PRECEDING)-1)::BIGINT END AS matrix_id,
                    CASE WHEN eligible THEN NULL ELSE 'min_count' END AS exclusion_reason
                FROM base""", [min_count])
            total, eligible, tokens, eligible_tokens = db.execute("""SELECT count(*),
                count(*) FILTER (WHERE eligible),coalesce(sum(train_count),0),
                coalesce(sum(train_count) FILTER (WHERE eligible),0) FROM vocab""").fetchone()
            if not total or not eligible:
                raise ValueError("No eligible train vocabulary; revise min_count with a new run")
            copy_query(db, "SELECT * FROM vocab ORDER BY term_id", work / "vocabulary.parquet")
        meta.update(types=total, eligible_types=eligible, train_tokens=tokens,
                    eligible_train_tokens=eligible_tokens, min_count=min_count)
    return meta
