"""Bounded three-stage CPU/GPU pipeline; compute always runs on caller thread."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import time

from .artifacts import stage_directory


@contextmanager
def publish_stage(target,identity,lock):
    """Prepare a checksummed directory privately; serialize visible publication.

    The same lock is held during Drive snapshot enumeration and publication,
    so no snapshot can see a half-published stage. Existing Stage A format
    remains unchanged.
    """
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pipeline-",dir=target.parent) as temp:
        private=Path(temp)/"stage"
        with stage_directory(private,identity) as result:
            yield result
        with lock:
            if target.exists():
                raise FileExistsError(target)
            os.replace(private,target)


def run_pipeline(items,prepare,compute,finish,enabled):
    """One preparation future and one finishing future; never submit all betas.

    A single caller owns CUDA. A previous CPU result may overlap the current
    fit and next preparation. On errors the executor joins workers before
    control returns to the caller's FAILED/checkpoint handling.
    """
    items=list(items)
    started=time.monotonic()
    trace=[]
    lock=threading.Lock()

    def timed(stage,i,fn,arg):
        t=time.monotonic()
        try:
            return fn(arg)
        finally:
            end=time.monotonic()
            with lock:
                trace.append(dict(stage=stage,index=i,start_seconds=t-started,
                                  end_seconds=end-started,wall_seconds=end-t))

    results=[]
    if not enabled or len(items)<2:
        for i,item in enumerate(items):
            p=timed("prepare",i,prepare,item)
            c=timed("compute",i,compute,p)
            results.append(timed("finish",i,finish,c))
            del p,c
    else:
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix="ppmi-prep") as pp, \
             ThreadPoolExecutor(max_workers=1,thread_name_prefix="svd-post") as fp:
            pending=pp.submit(timed,"prepare",0,prepare,items[0])
            previous=None
            try:
                for i,item in enumerate(items):
                    p=pending.result()
                    pending=None
                    if previous is not None and previous.done():
                        results.append(previous.result())
                        previous=None
                    if i+1<len(items):
                        pending=pp.submit(timed,"prepare",i+1,prepare,items[i+1])
                    c=timed("compute",i,compute,p)
                    # Backpressure: at most one previous result on CPU.
                    if previous is not None:
                        results.append(previous.result())
                    previous=fp.submit(timed,"finish",i,finish,c)
                    del p,c
                if previous is not None:
                    results.append(previous.result())
            except BaseException:
                if pending is not None:
                    pending.cancel()
                if previous is not None:
                    previous.cancel()
                raise
    trace.sort(key=lambda t:(t["start_seconds"],t["index"],t["stage"]))
    # Measure overlap as the union of CPU intervals intersecting compute.
    intersections=[]
    for gpu in (x for x in trace if x["stage"]=="compute"):
        for cpu in (x for x in trace if x["stage"]!="compute"):
            a=max(gpu["start_seconds"],cpu["start_seconds"])
            b=min(gpu["end_seconds"],cpu["end_seconds"])
            if b>a:
                intersections.append((a,b))
    merged=[]
    for a,b in sorted(intersections):
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    return results,dict(enabled=bool(enabled and len(items)>1),queue_capacity_per_cpu_stage=1,
                        compute_cpu_overlap_seconds=sum(b-a for a,b in merged),
                        wall_seconds=time.monotonic()-started,trace=trace)
