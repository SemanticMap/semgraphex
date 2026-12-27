"""Pilot matched-granularity comparison; independent sweeps are not levels."""
import math
import numpy as np
from sklearn.metrics import adjusted_rand_score,adjusted_mutual_info_score
from .partitions import canonical


def entropy(labels,weights=None):
    labels=canonical(labels)
    counts=np.bincount(labels,weights=weights)
    p=counts[counts>0]/counts.sum()
    return float(-np.sum(p*np.log(p)))


def effective_blocks(labels,weights=None):
    return math.exp(entropy(labels,weights))


def _vi(a,b,weights=None):
    a=canonical(a);b=canonical(b)
    if len(a)!=len(b):
        raise ValueError("Comparison population mismatch")
    B=int(b.max())+1
    _,inv=np.unique(a*B+b,return_inverse=True)
    joint=np.bincount(inv,weights=weights)
    p=joint[joint>0]/joint.sum()
    h_joint=float(-np.sum(p*np.log(p)))
    return max(0.,(2*h_joint-entropy(a,weights)-entropy(b,weights))/math.log(2))


def compare_labels(a,b,freq,max_ami_pairs):
    a=canonical(a);b=canonical(b)
    if a.shape!=b.shape or freq.shape!=a.shape:
        raise ValueError("Comparison alignment")
    A=int(a.max())+1;B=int(b.max())+1
    ami=None
    if A*B<=max_ami_pairs:
        ami=float(adjusted_mutual_info_score(a,b,average_method="arithmetic"))
    return dict(ari=float(adjusted_rand_score(a,b)),ami=ami,
                ami_status="computed" if ami is not None else "skipped_pair_budget",
                vi_bits=_vi(a,b),token_weighted_vi_bits=_vi(a,b,freq.astype(np.float64)),
                left_blocks=A,right_blocks=B,left_effective=effective_blocks(a),right_effective=effective_blocks(b),
                left_token_effective=effective_blocks(a,freq.astype(np.float64)),
                right_token_effective=effective_blocks(b,freq.astype(np.float64)))


def _informative(labels):
    B=len(np.unique(labels))
    return 1<B<len(labels)


def match_families(left,right,freq,config,seed):
    """One match per informative left partition; no forced same-index match."""
    result=[]
    rng=np.random.default_rng(seed)
    candidates=[(j,math.log(effective_blocks(b))) for j,b in enumerate(right) if _informative(b)]
    for i,a in enumerate(left):
        if not _informative(a):
            continue
        row=dict(left_level=i,right_level=None,status="unmatched_granularity",
                 left_effective=effective_blocks(a))
        if candidates and len(a)>=config.min_shared:
            target=math.log(row["left_effective"])
            j,delta=min(candidates,key=lambda x:(abs(x[1]-target),x[0]))
            row.update(nearest_right_level=j,effective_ratio=math.exp(abs(delta-target)))
            if abs(delta-target)<=math.log(config.match_ratio)+1e-12:
                b=right[j]
                row.update(right_level=j,status="matched",
                           **compare_labels(a,b,freq,config.max_ami_pairs))
                # One same-size random partition is an exploratory baseline,
                # not an empirical p-value or a null ensemble.
                random_b=rng.permutation(b)
                row["size_matched_random_ari"]=float(adjusted_rand_score(a,random_b))
                row["size_matched_random_vi_bits"]=_vi(a,random_b)
        result.append(row)
    return result
