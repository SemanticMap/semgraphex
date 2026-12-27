"""Descriptive block cards on train counts; labels are never used in fitting."""
import numpy as np
from .partitions import canonical,block_statistics


def level_cards(unit,labels,freq,records,X,ids,max_cards):
    """Primary fixed geometry radii and observed count-context enrichment."""
    labels=canonical(labels)
    stats=block_statistics(unit,labels,freq)
    mass=stats["mass"];token=stats["token_mass"]
    groups=np.argsort(labels,kind="stable")
    offsets=np.concatenate(([0],np.cumsum(mass)))
    # X retains all eligible context columns. Global context baseline is
    # computed over exactly the common source population.
    ref=np.asarray(X[ids].sum(axis=0)).ravel().astype(np.float64)
    ref_total=float(ref.sum())
    cards=[]
    order=np.lexsort((np.arange(len(mass)),-mass))[:max_cards]
    for b in order:
        members=groups[offsets[b]:offsets[b+1]]
        norm=stats["centroid_norm"][b]
        if norm>0:
            sim=unit[members]@(stats["centroids"][b]/norm)
            closest=members[np.lexsort((ids[members],-sim))[:8]]
        else:
            closest=np.array([],dtype=np.int64)
        frequent=members[np.lexsort((ids[members],-freq[members]))[:8]]
        context=np.asarray(X[ids[members]].sum(axis=0)).ravel().astype(np.float64)
        ctotal=float(context.sum())
        contexts=[]
        if ctotal>0 and ref_total>0:
            possible=np.flatnonzero((context>=5)&(ref>0))
            lift=np.log(context[possible]/ctotal)-np.log(ref[possible]/ref_total)
            top=np.lexsort((possible,-context[possible],-lift))[:8]
            contexts=[dict(matrix_id=int(possible[i]),lemma=records[possible[i]][2],
                           count=int(context[possible[i]]),log_enrichment=float(lift[i])) for i in top]
        cards.append(dict(block=int(b),type_mass=int(mass[b]),token_mass=int(token[b]),
                          radius=float(stats["rms_radius"][b]),centroid_norm=float(norm),
                          representatives=[dict(matrix_id=int(ids[i]),lemma=records[ids[i]][2]) for i in closest],
                          frequent=[dict(matrix_id=int(ids[i]),lemma=records[ids[i]][2],train_count=int(freq[i])) for i in frequent],
                          enriched_contexts=contexts))
    return dict(block_count=len(mass),type_mass=int(mass.sum()),token_mass=int(token.sum()),
                rms_radius=float(np.sqrt(np.average(stats["rms_radius"]**2,weights=mass))),
                block_size_quantiles=np.quantile(mass,[0,.25,.5,.75,1]).tolist(),
                cards=cards,card_limit=max_cards,
                context_scope="train observed symmetric counts; log enrichment, count>=5; not semantic significance")
