"""Atomic, checksummed stage directories. Never accept a marker alone."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".", suffix=".tmp", delete=False) as f:
        name = f.name
        try:
            json.dump(value, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_stage(path, identity):
    path = Path(path)
    if not path.is_dir() or not (path / "COMPLETED").is_file():
        raise ValueError(f"Incomplete stage: {path}")
    manifest = read_json(path / "manifest.json")
    if manifest.get("identity") != identity:
        raise ValueError(f"Stage identity mismatch: {path}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Empty stage manifest: {path}")
    actual = {p.name for p in path.iterdir()}
    if actual != set(files) | {"manifest.json", "COMPLETED"}:
        raise ValueError(f"Stage file inventory mismatch: {path}")
    if (path / "COMPLETED").read_text().strip() != sha(path / "manifest.json"):
        raise ValueError(f"Invalid completion marker: {path}")
    for name, digest in files.items():
        p = path / name
        if Path(name).name != name or p.is_symlink() or not p.is_file() or sha(p) != digest:
            raise ValueError(f"Corrupt stage artifact: {p}")
    return manifest


@contextmanager
def stage_directory(target, identity):
    """Caller writes only flat output files and fills the returned metadata."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=target.parent) as temp:
        temp = Path(temp)
        work = temp / "publish"
        work.mkdir()
        metadata = {}
        yield work, metadata
        files = {p.name: sha(p) for p in sorted(work.iterdir())
                 if p.is_file() and not p.is_symlink()}
        if not files or len(files) != len(list(work.iterdir())):
            raise ValueError("Stage must contain flat regular files")
        write_json(work / "manifest.json", dict(identity=identity, files=files, metadata=metadata))
        (work / "COMPLETED").write_text(sha(work / "manifest.json") + "\n")
        verify_stage(work, identity)
        if target.exists():
            raise FileExistsError(target)
        os.replace(work, target)


@contextmanager
def local_writer(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / ("." + output.name + ".writer.lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)
