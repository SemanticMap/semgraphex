"""Crash-consistent, content-addressed Drive snapshots of joint experiments.

Use only a trusted run directory: existing Wishart checkpoints contain pickle.
Writers publish at quiescent model/level boundaries; an immutable blob store
and a manifest committed last avoid invalidating the previous snapshot on
interruption. No copying of the massive original Parquet archives.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

from .text_corpus import sha256
from .wishart_colab import _atomic_copy
from .hypothesis.runner import _json_atomic

SCHEMA = "joint-drive-snapshot-v1"


class JointDriveSync:
    def __init__(self, local, drive):
        self.local = Path(local).resolve()
        self.drive = Path(drive).resolve()
        if self.local.is_relative_to(self.drive) or self.drive.is_relative_to(self.local):
            raise ValueError("Local and Drive result directories must be disjoint")
        self.cache = {}
        self.verified_blobs = set()

    def latest(self):
        path = self.drive / "LATEST.json"
        if not path.exists():
            return None
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("schema") != SCHEMA or not isinstance(obj.get("files"), dict):
            raise ValueError("Unknown Drive snapshot format")
        return obj

    def _blob(self, digest):
        if (not isinstance(digest,str) or len(digest)!=64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid snapshot digest")
        return self.drive/"blobs"/digest[:2]/digest

    @staticmethod
    def _relative(name):
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or not p.parts:
            raise ValueError("Unsafe snapshot path")
        return p

    def publish(self, event):
        contract = self.local/"experiment.json"
        if not contract.is_file():
            raise ValueError("No experiment contract to publish")
        identity = sha256(contract)
        previous = self.latest()
        if previous is not None and previous["experiment_sha256"] != identity:
            raise ValueError("Drive experiment identity mismatch")
        if previous is not None and previous["complete"] and not (self.local/"COMPLETED").is_file():
            raise ValueError("Refusing to replace completed Drive snapshot with partial run")
        entries = {}
        for file in sorted(self.local.rglob("*")):
            if file.is_symlink() or not file.is_file():
                continue
            relative = file.relative_to(self.local)
            if any(part.startswith(".") or part.endswith((".tmp",".part"))
                   for part in relative.parts):
                continue
            stat = file.stat()
            key = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
            cached = self.cache.get(str(relative))
            digest = cached[1] if cached and cached[0]==key else sha256(file)
            self.cache[str(relative)] = (key,digest)
            blob = self._blob(digest)
            if digest not in self.verified_blobs:
                if not blob.is_file():
                    _atomic_copy(file,blob)
                if blob.stat().st_size != stat.st_size or sha256(blob)!=digest:
                    raise ValueError(f"Drive blob checksum mismatch: {blob}")
                self.verified_blobs.add(digest)
            entries[relative.as_posix()] = {"sha256":digest,"size":stat.st_size}
        if entries.get("experiment.json",{}).get("sha256") != identity:
            raise ValueError("Experiment contract changed during snapshot")
        payload = {"schema":SCHEMA,"experiment_sha256":identity,
                   "complete":"COMPLETED" in entries,"event":dict(event),
                   "files":entries}
        # Atomically publish the authoritative pointer only after payloads.
        # Older blobs remain available even if a newer publication fails.
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp)/"LATEST.json"
            _json_atomic(manifest,payload)
            _atomic_copy(manifest,self.drive/"LATEST.json")
        print(f"[drive] checkpoint {event.get('stage')} ({len(entries)} files)",flush=True)
        return payload

    def restore(self):
        snapshot = self.latest()
        if snapshot is None:
            raise ValueError("No committed Drive snapshot")
        if self.local.exists() and any(self.local.iterdir()):
            raise ValueError("Restore requires an absent or empty local output")
        entries = snapshot["files"]
        if entries.get("experiment.json",{}).get("sha256") != snapshot["experiment_sha256"]:
            raise ValueError("Drive snapshot contract mismatch")
        if snapshot["complete"] != ("COMPLETED" in entries):
            raise ValueError("Drive completion marker mismatch")
        self.local.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".joint-restore-",dir=self.local.parent) as tmp:
            staged = Path(tmp)/"run"
            staged.mkdir()
            for name,meta in sorted(entries.items()):
                relative = self._relative(name)
                blob = self._blob(meta["sha256"])
                if blob.stat().st_size != meta["size"] or sha256(blob)!=meta["sha256"]:
                    raise ValueError(f"Corrupt checkpoint blob: {blob}")
                _atomic_copy(blob,staged/relative)
            if self.local.exists():
                self.local.rmdir()
            os.replace(staged,self.local)
        return snapshot


@contextmanager
def _drive_writer(drive):
    drive.mkdir(parents=True,exist_ok=True)
    lock = drive/"WRITER.lock"
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w") as stream:
        stream.write(str(os.getpid())+"\n")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def run_joint_drive(catalogue,output,*,drive_run_dir,resume=False,**kwargs):
    """Stage/restore a closed catalogue and snapshot an ordinary joint run."""
    from .text_corpus_catalog import open_verified_catalogue
    from .text_joint_experiment import run_joint
    catalogue = Path(catalogue).resolve()
    sync = JointDriveSync(output,drive_run_dir)
    remote_catalogue = sync.drive/"catalogue.duckdb"
    source = catalogue if catalogue.is_file() else remote_catalogue
    if not source.is_file():
        raise FileNotFoundError(source)
    if catalogue.is_relative_to(sync.local) or catalogue.is_relative_to(sync.drive):
        raise ValueError("Catalogue path must be outside result directories")
    with open_verified_catalogue(source) as db:
        roots = [Path(row[0]).resolve() for row in db.execute("SELECT root FROM runs").fetchall()]
        if any(sync.local.is_relative_to(r) or sync.drive.is_relative_to(r)
               for r in roots):
            raise ValueError("Result directories must be outside source corpora")
    with _drive_writer(sync.drive):
        latest = sync.latest()
        if not resume and latest is not None:
            raise FileExistsError("Drive experiment already exists; use --resume")
        if not resume and any(p.name not in ("WRITER.lock","catalogue.duckdb","blobs")
                              for p in sync.drive.iterdir()):
            raise ValueError("Drive directory is not a new experiment")
        if remote_catalogue.is_file():
            if catalogue.is_file() and sha256(remote_catalogue)!=sha256(catalogue):
                raise ValueError("Drive catalogue checksum differs from local catalogue")
            if not catalogue.is_file():
                _atomic_copy(remote_catalogue,catalogue)
        else:
            if latest is not None:
                raise ValueError("Committed snapshot has no catalogue")
            _atomic_copy(catalogue,remote_catalogue)
        if latest is not None:
            # The catalogue is part of the scientific identity, not merely
            # an external file with a coincidentally matching name.
            contract_blob = sync._blob(latest["experiment_sha256"])
            if sha256(contract_blob)!=latest["experiment_sha256"]:
                raise ValueError("Drive experiment contract checksum mismatch")
            contract = json.loads(contract_blob.read_text())
            if contract["catalogue_sha256"]!=sha256(catalogue):
                raise ValueError("Catalogue differs from committed experiment")
        if resume and latest is not None:
            if not sync.local.exists() or not any(sync.local.iterdir()):
                sync.restore()
            elif sha256(sync.local/"experiment.json")!=latest["experiment_sha256"]:
                raise ValueError("Local experiment differs from Drive")
            elif latest["complete"] and not (sync.local/"COMPLETED").is_file():
                raise ValueError("Drive has a completed run; restore to empty local output")
        local_resume = bool(resume and (sync.local/"experiment.json").is_file())
        return run_joint(catalogue,sync.local,resume=local_resume,
                         checkpoint_hook=sync.publish,**kwargs)
