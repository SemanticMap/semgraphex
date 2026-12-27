"""Direct Wishart sweep and genuinely nested original-mass centroid coarsening."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time
import numpy as np
from ..wishart_cluster import wishart_cluster


def canonical(labels):
    labels=np.asarray(labels,dtype=np.int64)
    if labels.ndim!=1 or not len(labels) or np.any(labels<0):
        raise ValueError("A full partition needs nonnegative labels")
    _,inv=np.unique(labels,return_inverse=True)
    return inv.astype(np.int64)


def noise_singletons(raw):
    raw=np.asarray(raw,dtype=np.int64)
    if raw.ndim!=1 or not len(raw) or np.any(raw< -1):
        raise ValueError("Invalid raw Wishart labels")
    labels=raw.copy()
    noise=np.flatnonzero(raw<0)
    labels[noise]=int(raw.max())+1+np.arange(len(noise))
    return canonical(labels)


def checked_parent(child,parent):
    child=canonical(child);parent=canonical(parent)
    if len(child)!=len(parent):
        raise ValueError("Partition population mismatch")
    B=int(child.max())+1
    lo=np.full(B,len(parent),dtype=np.int64);hi=np.full(B,-1,dtype=np.int64)
    np.minimum.at(lo,child,parent);np.maximum.at(hi,child,parent)
    if not np.array_equal(lo,hi):
        raise ValueError("Not a nested hierarchy")
    return lo


def block_statistics(unit,labels,frequency):
    labels=canonical(labels)
    n=len(labels)
    if unit.shape[0]!=n or frequency.shape!=(n,):
        raise ValueError("Block population mismatch")
    B=int(labels.max())+1
    mass=np.bincount(labels,minlength=B).astype(np.int64)
    sums=np.zeros((B,unit.shape[1]),dtype=np.float64)
    # Accumulate original normalized vectors, not normalized child centroids.
    np.add.at(sums,labels,unit)
    token_mass=np.zeros(B,dtype=np.int64)
    np.add.at(token_mass,labels,frequency)
    sq=np.einsum("ij,ij->i",unit,unit,dtype=np.float64)
    squared_mass=np.bincount(labels,weights=sq,minlength=B)
    centroids=sums/mass[:,None]
    norm=np.linalg.norm(centroids,axis=1)
    rms=np.sqrt(np.maximum(0.,squared_mass/mass-norm**2))
    if mass.sum()!=n or token_mass.sum()!=frequency.sum():
        raise ValueError("Original mass not conserved")
    return dict(mass=mass,sums=sums,token_mass=token_mass,centroids=centroids,
                centroid_norm=norm,rms_radius=rms)


def direct_wishart(indices,distances,k,significance,min_size,min_mass):
    if k>indices.shape[1]:
        raise ValueError("Requested k not computed")
    result=wishart_cluster(indices[:,:k],distances[:,:k],
                           significance=significance,min_cluster_size=min_size,
                           min_cluster_mass=min_mass)
    raw=result.labels
    return raw,dict(k=k,clusters=result.cluster_count,
                    noise=int((raw<0).sum()),clustered=int((raw>=0).sum()),
                    cluster_sizes=result.cluster_sizes,
                    kth_radius_quantiles=np.quantile(result.kth_radius,[0,.25,.5,.75,1]).tolist(),
                    density_proxy="-log(chord radius); original unit masses")


def _direct_job(args):
    i,d,k,h,ms,mm=args
    start=time.monotonic()
    raw,meta=direct_wishart(np.load(i,mmap_mode="r",allow_pickle=False),
                          np.load(d,mmap_mode="r",allow_pickle=False),k,h,ms,mm)
    meta["wall_seconds"]=time.monotonic()-start
    return k,raw,meta


def wishart_sweep(indices_path,distances_path,config,workers):
    jobs=[(str(indices_path),str(distances_path),k,config.significance,
           config.min_cluster_size,config.min_cluster_mass) for k in config.wishart_ks]
    workers=min(max(1,workers),len(jobs))
    if workers==1:
        results=list(map(_direct_job,jobs))
    else:
        # The GPU owner is never forked. Each child maps the same read-only
        # on-disk neighbors; only O(N) labels are returned.
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
            results=list(pool.map(_direct_job,jobs))
    return {k:(raw,meta) for k,raw,meta in results}


def recursive_wishart(unit,frequency,initial_raw,config,mode,neighbors):
    """Return original-member levels, raw flags, actual parents and stop reason."""
    if mode not in ("weighted","unweighted"):
        raise ValueError("Invalid recursive mode")
    raw=np.asarray(initial_raw,dtype=np.int64)
    first=noise_singletons(raw)
    levels=[first];raw_levels=[raw.copy()];parents=[];steps=[]
    stop="max_levels"
    for level in range(1,config.max_levels):
        child=levels[-1]
        stats=block_statistics(unit,child,frequency)
        n_blocks=len(stats["mass"])
        if n_blocks<=2:
            stop="at_most_two_objects";break
        if level==1 and n_blocks==len(child):
            stop="no_initial_merge";break
        valid=np.flatnonzero(stats["centroid_norm"]>config.zero_centroid_tol)
        if len(valid)<=config.primary_wishart_k:
            stop="insufficient_valid_centroids";break
        directions=stats["centroids"][valid]/stats["centroid_norm"][valid,None]
        ii,dd,kmeta=neighbors(directions.astype(np.float32),config.primary_wishart_k)
        # Weighted mode uses actual density ordering; log(mass)-log(radius)
        # is a declared operational proxy, not a d-dimensional KDE.
        weights=stats["mass"][valid].astype(np.float64) if mode=="weighted" else None
        fit=wishart_cluster(ii,dd,significance=config.significance,
                           min_cluster_size=config.min_cluster_size,
                           sample_weights=weights,
                           min_cluster_mass=config.min_cluster_mass,
                           weighted_density_order=(mode=="weighted"))
        parent_raw=np.full(n_blocks,-1,dtype=np.int64)
        parent_raw[valid]=fit.labels
        mapping=noise_singletons(parent_raw)
        if len(np.unique(mapping))>=n_blocks:
            stop="no_accepted_merge";break
        full=canonical(mapping[child])
        p=checked_parent(child,full)
        levels.append(full)
        raw_levels.append(parent_raw[child])
        parents.append(p)
        steps.append(dict(level=level,children=n_blocks,parents=int(full.max())+1,
                          accepted_clusters=fit.cluster_count,
                          noise_children=int((parent_raw<0).sum()),
                          zero_centroids=int(n_blocks-len(valid)),
                          knn=kmeta,mode=mode))
    return dict(levels=levels,raw_levels=raw_levels,parents=parents,steps=steps,
                stop_reason=stop,nested_by_construction=True)


def direct_lineages(left,right,unit=None):
    """Overlap edges between independently fitted k values, NOT parent links."""
    left=np.asarray(left);right=np.asarray(right)
    if left.shape!=right.shape or left.ndim!=1:
        raise ValueError("Lineage population mismatch")
    lmax=int(left.max())+1;rmax=int(right.max())+1
    if not lmax or not rmax:
        return []
    ls=np.bincount(left[left>=0],minlength=lmax)
    rs=np.bincount(right[right>=0],minlength=rmax)
    valid=(left>=0)&(right>=0)
    packed=left[valid].astype(np.int64)*rmax+right[valid]
    keys,counts=np.unique(packed,return_counts=True)
    li=keys//rmax;ri=keys%rmax
    split=np.bincount(li,minlength=lmax);merge=np.bincount(ri,minlength=rmax)
    drift=None
    if unit is not None:
        a=np.zeros((lmax,unit.shape[1]),np.float64)
        b=np.zeros((rmax,unit.shape[1]),np.float64)
        np.add.at(a,left[left>=0],unit[left>=0]);np.add.at(b,right[right>=0],unit[right>=0])
        an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(b,axis=1)
        # Work per overlap edge to bound the feature temporary.
        drift=np.full(len(keys),np.nan)
        for start in range(0,len(keys),4096):
            end=min(start+4096,len(keys))
            x,y=li[start:end],ri[start:end]
            denom=an[x]*bn[y];ok=denom>0
            v=np.zeros(len(x));v[ok]=np.einsum("ij,ij->i",a[x[ok]],b[y[ok]])/denom[ok]
            drift[start:end][ok]=1-np.clip(v[ok],-1,1)
    out=[]
    for t,(i,j,c) in enumerate(zip(li,ri,counts)):
        out.append(dict(left_block=int(i),right_block=int(j),intersection=int(c),
                        left_size=int(ls[i]),right_size=int(rs[j]),
                        jaccard=float(c/(ls[i]+rs[j]-c)),
                        left_fraction=float(c/ls[i]),right_fraction=float(c/rs[j]),
                        split_degree=int(split[i]),merge_degree=int(merge[j]),
                        centroid_cosine_distance=None if drift is None or not np.isfinite(drift[t]) else float(drift[t])))
    return out
