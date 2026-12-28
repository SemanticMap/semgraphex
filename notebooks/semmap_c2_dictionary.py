#!/usr/bin/env python3
"""Append-only Stage C2 pilot for SemMap Colab 26.

Read verified Stage C; do not fit SVD, kNN, Wishart or SBM. Exact dictionary
of small connected parent-local child graphs. Codec scope: loopless binary
quotient support + parent/ID maps, NOT original weighted/text graph. Controls
rewire the starting support preserving degree, with the hierarchy frozen.
Requires Python >=3.10, numpy, scipy, networkx (already used by Colab 26).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import warnings
import zipfile

# A separate process, not the existing Colab kernel; avoid nested BLAS pools.
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np
import scipy
from scipy import sparse
import networkx as nx

SCHEMA = 'semmap-c2-dictionary-pilot-v2'
MODES = ('baseline', 'separate', 'separate_matched', 'shared')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def fingerprint(obj):
    return hashlib.sha256(json_bytes(obj)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def disjoint(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def verified_inputs(root, graph, start_level):
    """Verify Stage C root and the three selected files against its manifests."""
    root = Path(root).resolve()
    marker, man, exp, report = (read_json(root / name) for name in
                                ('COMPLETED', 'manifest.json', 'experiment.json', 'report.json'))
    require(marker['manifest_sha256'] == sha(root/'manifest.json'), 'Stage C root marker mismatch')
    require(man['experiment_sha256'] == sha(root/'experiment.json') and
            man['report_sha256'] == sha(root/'report.json') and
            man['identity'] == fingerprint(exp) == report['identity'] and
            exp['schema'] == 'vector-stage-c-v1' and
            set(man['stages']) == set(exp['expected_stages']), 'Stage C manifest mismatch')
    require(report.get('data_status') == 'pilot_prepared', 'Stage C is not prepared')
    sci = exp['science']
    def key_number(x):
        return format(float(x), '.12g').replace('.', 'p')
    beta, rank, alpha = sci['primary']
    variant = f'b{key_number(beta)}_d{rank}_a{key_number(alpha)}'
    k = sci['primary_graph_k']
    graph_key = 'text' if graph == 'text' else f'{variant}_k{k}'
    fit = report['sbm'][graph_key]['nested_best']
    directed = graph == 'text'
    require(fit['directed'] == directed, 'Unexpected graph direction')
    seed = int(fit['seed'])
    paths = ['population/matrix_ids.npy',
             'text/binary.npz' if directed else f'geometry/{variant}/affinity_k{k}.npz',
             f'sbm/{graph_key}/nested_{seed}/levels.npz']
    source_hashes = {}
    for rel in paths:
        stage, filename = rel.rsplit('/', 1)
        folder = root/stage
        entry = man['stages'][stage]
        stage_man = read_json(folder/'manifest.json')
        mhash = sha(folder/'manifest.json')
        require(mhash == entry['manifest_sha256'] and
                (folder/'COMPLETED').read_text().strip() == mhash and
                stage_man['identity'] == entry['identity'], 'Stage manifest mismatch: '+stage)
        digest = sha(root/rel)
        require(digest == stage_man['files'][filename], 'Artifact checksum mismatch: '+rel)
        source_hashes[rel] = digest
    ids = np.load(root/paths[0], allow_pickle=False)
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and
            len(ids) == report['population']['common_types'] and
            np.all(np.diff(ids) > 0), 'Invalid original matrix ID registry')
    ids = np.asarray(ids, dtype=np.int64)
    A = sparse.load_npz(root/paths[1]).tocsr()
    A.check_format(full_check=True)
    require(A.shape == (len(ids),len(ids)) and A.has_canonical_format and
            np.all(A.data == 1), 'Expected original canonical binary graph')
    if not directed:
        require((A != A.T).nnz == 0 and not A.diagonal().any(), 'Invalid undirected kNN graph')
    loops = int(np.count_nonzero(A.diagonal()))
    original_edges = int(A.nnz if directed else A.nnz//2)
    require(original_edges == fit['edges'] and fit['vertices'] == len(ids), 'Graph/nSBM counts mismatch')
    with np.load(root/paths[2], allow_pickle=False) as f:
        require(set(f.files) == {f'level_{i}' for i in range(len(f.files))}, 'Unexpected level inventory')
        levels = [np.asarray(f[f'level_{i}']) for i in range(len(f.files))]
    for i, labels in enumerate(levels):
        require(labels.shape == ids.shape and np.issubdtype(labels.dtype, np.integer) and
                np.all(labels >= 0), 'Invalid hierarchy label array')
        labels = labels.astype(np.int64)
        require(np.array_equal(np.unique(labels), np.arange(labels.max()+1)), 'Noncompact block IDs')
        levels[i] = labels
    blocks = [int(x.max()+1) for x in levels]
    require(blocks == fit['blocks_by_level'], 'Saved nSBM hierarchy counts mismatch')
    require(-1 <= start_level < len(levels)-1, 'Choose a start level before the last level')
    all_labels = [np.arange(len(ids), dtype=np.int64)] + levels
    maps = [parent_map(x,y) for x,y in zip(all_labels, all_labels[1:])]
    A = support(A)
    # Only the selected start support enters the archive and null ensemble.
    start_idx = start_level+1
    start_map = all_labels[start_idx]
    if start_idx:
        A = quotient(A, start_map)
    names = (['micro']+[f'L{i}' for i in range(len(levels))])[start_idx:]
    info = dict(stage_c_identity=report['identity'], stage_c_manifest_sha256=sha(root/'manifest.json'),
                selected_file_sha256=source_hashes, selected_graph=graph_key, seed=seed,
                directed=directed, original_vertices=len(ids), original_binary_edges=original_edges,
                original_self_pairs_excluded_from_support=loops, nSBM_blocks=blocks,
                start_level=start_level, level_names=names,
                verification_scope='Stage C root plus exact hashes of three used artifacts')
    return A, maps[start_idx:], ids, start_map, info


def support(A):
    A = A.tocsr(copy=True)
    A.sum_duplicates(); A.setdiag(0); A.eliminate_zeros(); A.sort_indices()
    A.data = np.ones(A.nnz,dtype=np.uint8)
    return A


def parent_map(child, parent):
    n = int(child.max()+1)
    lo = np.full(n, len(parent), dtype=np.int64)
    hi = np.full(n, -1, dtype=np.int64)
    np.minimum.at(lo,child,parent); np.maximum.at(hi,child,parent)
    require(np.array_equal(lo,hi) and np.all(lo >= 0), 'Partitions are not nested')
    require(np.array_equal(np.unique(lo), np.arange(lo.max()+1)), 'Invalid parent IDs')
    return lo


def quotient(A, p):
    n = len(p); m = int(p.max()+1)
    require(A.shape == (n,n), 'Parent map/adjacency mismatch')
    P = sparse.csr_matrix((np.ones(n,dtype=np.int64),(np.arange(n),p)),shape=(n,m))
    # int64 before aggregation: uint8 would overflow on large blocks.
    return support((P.T @ A.astype(np.int64) @ P).tocsr())


def hierarchy(A, maps):
    graphs=[A]
    for p in maps:
        graphs.append(quotient(graphs[-1],p))
    return graphs


def edges(A, directed):
    B = A.tocoo() if directed else sparse.triu(A,k=1,format='coo')
    n = A.shape[0]
    return np.sort(B.row.astype(np.uint64)*np.uint64(n)+B.col.astype(np.uint64))


def members(p):
    order = np.argsort(p,kind='stable')
    offsets = np.r_[0,np.cumsum(np.bincount(p))]
    return order, offsets


class Catalogue:
    """WL is only a bucket filter; VF2 supplies exact shape and port placement."""
    def __init__(self,directed):
        self.directed=directed
        self.buckets=defaultdict(list)
        self.graphs=[]; self.rules=[]
    def intern(self,g):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            h = nx.weisfeiler_lehman_graph_hash(g,iterations=3)
        bucket = (len(g),g.number_of_edges(),h)
        matcher = nx.algorithms.isomorphism.DiGraphMatcher if self.directed else nx.algorithms.isomorphism.GraphMatcher
        for rid in self.buckets[bucket]:
            match=matcher(self.graphs[rid],g)
            if match.is_isomorphic():
                return rid,[int(match.mapping[i]) for i in range(len(g))]
        rid=len(self.rules)
        self.buckets[bucket].append(rid); self.graphs.append(g)
        pair = sorted((int(u),int(v)) if self.directed else (int(min(u,v)),int(max(u,v))) for u,v in g.edges())
        self.rules.append(dict(n=len(g),edges=pair))
        return rid,list(range(len(g)))


def census(graphs,maps,names,directed,min_size,max_size):
    cat=Catalogue(directed); occurrences=[]; stats=[]
    prior=Counter(); first_dictionary=set(); counts=[]; eligible_later=0; reused_later=0; any_later=0; connected_later=0; frozen_later=0
    for i,p in enumerate(maps):
        A=graphs[i]; order,offsets=members(p); sizes=np.diff(offsets)
        eligible=np.flatnonzero((sizes>=min_size)&(sizes<=max_size))
        rows=[]; internal=0
        for block in eligible:
            nodes=order[offsets[block]:offsets[block+1]]
            # Only a tiny induced subgraph is dense, never the vocabulary graph.
            small=A[nodes][:,nodes].toarray()
            g=nx.from_numpy_array(small,create_using=nx.DiGraph if directed else nx.Graph)
            connected=nx.is_weakly_connected(g) if directed else nx.is_connected(g)
            if not connected:
                continue
            rid,perm=cat.intern(g)
            rows.append((int(block),rid,perm))
            internal += g.number_of_edges()
        current=Counter(rid for _,rid,_ in rows)
        repeat=sum(c for c in current.values() if c>=2)
        any_prev=sum(c for rid,c in current.items() if prior[rid]>0)
        learned_prev=sum(c for rid,c in current.items() if prior[rid]>=2)
        frozen_prev=sum(c for rid,c in current.items() if rid in first_dictionary)
        learned_edges=sum(c*len(cat.rules[rid]['edges']) for rid,c in current.items() if prior[rid]>=2)
        n_edges=int(A.nnz if directed else A.nnz//2)
        if i:
            eligible_later+=len(eligible); reused_later+=learned_prev
            any_later+=any_prev; connected_later+=len(rows); frozen_later+=frozen_prev
        stats.append(dict(transition=f'{names[i]}->{names[i+1]}', child_vertices=int(A.shape[0]),
                          edges=n_edges,parent_groups=int(len(sizes)),small_groups=int(len(eligible)),
                          groups_below_min=int((sizes<min_size).sum()),groups_above_max=int((sizes>max_size).sum()),
                          connected_figures=len(rows),dictionary_types=len(current),
                          repeated_within=repeat,reused_from_earlier=any_prev,
                          reused_from_prior_repeated=learned_prev,
                          reused_from_frozen_first=frozen_prev,
                          frozen_transfer_fraction_all_small=(frozen_prev/len(eligible) if i and len(eligible) else None),
                          transfer_fraction_all_small=(learned_prev/len(eligible) if i and len(eligible) else None),
                          transfer_fraction_connected=(learned_prev/len(rows) if i and rows else None),
                          figure_internal_edges=int(internal),reused_internal_edges=int(learned_edges),
                          figure_edge_coverage=(internal/n_edges if n_edges else None)))
        if i==0: first_dictionary={rid for rid,c in current.items() if c>=2}
        prior.update(current); counts.append(current); occurrences.append(rows)
    by_type=[]
    for rid,rule in enumerate(cat.rules):
        freq=[c.get(rid,0) for c in counts]
        by_type.append(dict(symbol_id=rid,nodes=rule['n'],edges=len(rule['edges']),
                            occurrences=sum(freq),levels_present=sum(x>0 for x in freq),
                            first_transition=next(i for i,x in enumerate(freq) if x),
                            per_transition=freq,prototype_edges=rule['edges']))
    summary=dict(transfer_score=(reused_later/eligible_later if eligible_later else None),
                 any_prior_transfer=(any_later/eligible_later if eligible_later else None),
                 connected_only_transfer=(reused_later/connected_later if connected_later else None),
                 frozen_first_transfer=(frozen_later/eligible_later if eligible_later else None),
                 frozen_first_types=len(first_dictionary),frozen_first_reused_figures=frozen_later,
                 later_small_groups=eligible_later,later_connected_figures=connected_later,
                 later_reused_figures=reused_later,total_types=len(cat.rules),
                 informative_transitions=sum(r['connected_figures']>0 for r in stats),
                 cross_level_types=sum(t['levels_present']>=2 for t in by_type),
                 types_on_three_or_more_levels=sum(t['levels_present']>=3 for t in by_type))
    return cat.rules,occurrences,counts,stats,by_type,summary


# Compact, reversible archive: unsigned varint delta-coded sorted edges.
# Parent maps identify occurrence member IDs. A permutation binds each
# prototype vertex to one actual child vertex; all other edges are residual.
def put_uint(buf,x):
    x=int(x)
    require(0<=x<2**64,'Invalid unsigned integer')
    while x>=128:
        buf.append((x&127)|128); x >>= 7
    buf.append(x)


def get_uint(data,pos):
    x=0; shift=0
    while pos<len(data) and shift<70:
        b=data[pos]; pos+=1; x|=(b&127)<<shift
        if b<128:
            require(x<2**64,'Varint overflow')
            return x,pos
        shift+=7
    raise ValueError('Truncated or oversized varint')


def pack_edges(keys):
    out=bytearray(); last=0
    for x in keys:
        v=int(x); put_uint(out,v-last); last=v
    return bytes(out)


def unpack_edges(data):
    out=[]; pos=0; last=0
    while pos<len(data):
        delta,pos=get_uint(data,pos); last+=delta; out.append(last)
    return np.array(out,dtype=np.uint64)


def np_bytes(a):
    b=io.BytesIO(); np.save(b,a,allow_pickle=False); return b.getvalue()


def add_zip(z,name,data):
    # Stable archive bytes on repeated execution of the same experiment.
    info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
    info.compress_type=zipfile.ZIP_DEFLATED
    z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def occurrence_edges(rule,group,perm,n,directed):
    require(rule['n']==len(group)==len(perm) and sorted(perm)==list(range(len(group))), 'Invalid occurrence binding')
    placed=group[np.array(perm,dtype=np.int64)]
    result=[]
    for a,b in rule['edges']:
        u,v=int(placed[a]),int(placed[b])
        if not directed and u>v: u,v=v,u
        require(u!=v,'Unexpected loop in prototype')
        result.append(u*n+v)
    return result


def make_archive(path, mode, graphs,maps,ids,start_map,names,directed,rules,occ,counts):
    require(mode in MODES,'Unknown archive mode')
    total=Counter()
    for c in counts: total.update(c)
    shared_ids=sorted(r for r,c in total.items() if c>=2)
    chosen=[]
    for i in range(len(graphs)):
        rows=occ[i] if i<len(occ) else []
        if mode=='baseline': picked=[]
        elif mode=='separate': picked=[r for r in rows if counts[i][r[1]]>=2] if rows else []
        else: picked=[r for r in rows if total[r[1]]>=2]
        chosen.append(picked)
    local_ids=[sorted({row[1] for row in rows}) for rows in chosen]
    if mode=='shared':
        definitions=[rules[r] for r in shared_ids]
        rule_ids=[shared_ids]*len(graphs)
    else:
        definitions=[[rules[r] for r in block] for block in local_ids]
        rule_ids=local_ids
    meta=dict(schema='c2-support-archive-v1',mode=mode,directed=directed,
              levels=names,sizes=[A.shape[0] for A in graphs],
              scope='all selected loopless binary quotient levels and ID/parent maps')
    encoded_edges=0; num_occ=0; residual_edges=0
    with zipfile.ZipFile(path,'w') as z:
        add_zip(z,'meta.json',json_bytes(meta))
        add_zip(z,'matrix_ids.npy',np_bytes(ids))
        add_zip(z,'start_map.npy',np_bytes(start_map))
        add_zip(z,'rules.json',json_bytes(definitions))
        for i,A in enumerate(graphs):
            keys=edges(A,directed); consumed=[]; data=bytearray()
            if i<len(maps):
                p=maps[i]; order,offsets=members(p)
                add_zip(z,f'{i}/parent.npy',np_bytes(p))
                remap={r:j for j,r in enumerate(rule_ids[i])}
                for block,rid,perm in chosen[i]:
                    group=order[offsets[block]:offsets[block+1]]
                    consumed.extend(occurrence_edges(rules[rid],group,perm,A.shape[0],directed))
                    put_uint(data,block); put_uint(data,remap[rid]); data.extend(perm)
            used=np.sort(np.array(consumed,dtype=np.uint64))
            require(len(used)==len(np.unique(used)), 'Overlapping dictionary occurrences')
            residual=np.setdiff1d(keys,used,assume_unique=True)
            require(len(residual)+len(used)==len(keys), 'Dictionary consumed an absent edge')
            add_zip(z,f'{i}/residual.bin',pack_edges(residual)); add_zip(z,f'{i}/occurrences.bin',bytes(data))
            encoded_edges+=len(used); residual_edges+=len(residual); num_occ+=len(chosen[i])
    check_archive(path,graphs,maps,ids,start_map,directed)
    return dict(bytes=Path(path).stat().st_size,exact=True,occurrences=num_occ,
                internal_edges_encoded=encoded_edges,residual_edges=residual_edges,
                rule_definitions=(len(definitions) if mode=='shared' else sum(map(len,definitions))))


def check_archive(path,graphs,maps,ids,start_map,directed):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'ZIP CRC failure')
        meta=json.loads(z.read('meta.json')); definitions=json.loads(z.read('rules.json'))
        require(meta['directed']==directed and meta['sizes']==[A.shape[0] for A in graphs],'Archive graph metadata mismatch')
        def arr(name): return np.load(io.BytesIO(z.read(name)),allow_pickle=False)
        require(np.array_equal(arr('matrix_ids.npy'),ids) and np.array_equal(arr('start_map.npy'),start_map),'Archive ID mapping mismatch')
        previous=None; previous_parent=None
        for i,A in enumerate(graphs):
            rules=definitions if meta['mode']=='shared' else definitions[i]
            residual=unpack_edges(z.read(f'{i}/residual.bin'))
            data=z.read(f'{i}/occurrences.bin'); pos=0; decoded=[]; blocks=set()
            if i<len(maps):
                p=arr(f'{i}/parent.npy'); require(np.array_equal(p,maps[i]),'Archive parent mapping mismatch')
                order,offsets=members(p)
                while pos<len(data):
                    block,pos=get_uint(data,pos); rid,pos=get_uint(data,pos)
                    require(block<len(offsets)-1 and block not in blocks and rid<len(rules),'Invalid occurrence record')
                    blocks.add(block); rule=rules[rid]; size=rule['n']
                    perm=list(data[pos:pos+size]); pos+=size
                    group=order[offsets[block]:offsets[block+1]]
                    decoded.extend(occurrence_edges(rule,group,perm,A.shape[0],directed))
            else: require(not data,'Occurrence without parent level')
            got=np.sort(np.r_[residual,np.array(decoded,dtype=np.uint64)])
            require(np.array_equal(got,edges(A,directed)),f'Exact decode failed at level {i}')
            n=A.shape[0]
            src,dst=np.divmod(got.astype(np.int64),n)
            if not directed: src,dst=np.r_[src,dst],np.r_[dst,src]
            decoded_A=sparse.csr_matrix((np.ones(len(src),dtype=np.uint8),(src,dst)),shape=(n,n))
            if previous is not None:
                require((quotient(previous,previous_parent)!=decoded_A).nnz==0,
                        f'Decoded hierarchy contraction mismatch at level {i}')
            previous=decoded_A
            previous_parent=p if i<len(maps) else None


def experiment_on(A,maps,ids,start_map,names,directed,config,archive_dir):
    graphs=hierarchy(A,maps)
    rules,occ,counts,stats,symbols,summary=census(graphs,maps,names,directed,config['min_size'],config['max_size'])
    archive_dir=Path(archive_dir); archive_dir.mkdir(parents=True,exist_ok=True)
    archives={mode:make_archive(archive_dir/f'{mode}.zip',mode,graphs,maps,ids,start_map,names,directed,rules,occ,counts) for mode in MODES}
    base=archives['baseline']['bytes']; shared=archives['shared']['bytes']
    summary.update(shared_gain_vs_baseline_pct=100*(base-shared)/base,
                   shared_gain_vs_separate_pct=100*(archives['separate']['bytes']-shared)/archives['separate']['bytes'],
                   shared_gain_vs_matched_pct=100*(archives['separate_matched']['bytes']-shared)/archives['separate_matched']['bytes'])
    return dict(summary=summary,transitions=stats,symbols=symbols,archives=archives)


def rewire(A,directed,seed,swaps_per_edge):
    """Degree-preserving simple double-edge swaps on the frozen start graph."""
    n=A.shape[0]; original=edges(A,directed); current=original.tolist(); known=set(current); rng=random.Random(seed)
    m=len(current); target=int(swaps_per_edge*m); cap=max(1000,30*target)
    done=attempts=0
    if m>=2:
        while done<target and attempts<cap:
            attempts+=1; i=rng.randrange(m); j=rng.randrange(m-1); j+=j>=i
            x,y=current[i],current[j]; a,b=divmod(x,n); c,d=divmod(y,n)
            if not directed:
                if rng.getrandbits(1): a,b=b,a
                if rng.getrandbits(1): c,d=d,c
            if len({a,b,c,d})!=4: continue
            u,v=a,d; w,t=c,b
            if not directed:
                if u>v: u,v=v,u
                if w>t: w,t=t,w
            z=u*n+v; q=w*n+t
            if z==q or z in known or q in known: continue
            known.remove(x); known.remove(y); known.add(z); known.add(q)
            current[i]=z; current[j]=q; done+=1
    arr=np.array(sorted(known),dtype=np.int64); u,v=np.divmod(arr,n)
    if not directed: u,v=np.r_[u,v],np.r_[v,u]
    B=sparse.csr_matrix((np.ones(len(u),dtype=np.uint8),(u,v)),shape=A.shape)
    require(np.array_equal(np.diff(B.indptr),np.diff(A.indptr)) and
            np.array_equal(np.asarray(B.sum(axis=0)),np.asarray(A.sum(axis=0))) and B.nnz==A.nnz,
            'Degree-preserving null invariant failed')
    changed=1-len(set(map(int,original)) & known)/m if m else 0.
    valid=bool(m>=2 and done==target and target>0 and changed>0)
    return B,dict(requested_swaps=target,accepted_swaps=done,attempts=attempts,
                  edge_change_fraction=changed,degree_preserved=True,valid=valid,
                  reason=None if valid else 'Insufficient successful swaps or no changed edges')


_WORK=None

def init_worker(A,maps,ids,start_map,names,directed,config):
    global _WORK
    _WORK=(A,maps,ids,start_map,names,directed,config)


def null_job(index):
    A,maps,ids,start_map,names,directed,config=_WORK
    seed=config['seed']+100003+index
    B,diagnostics=rewire(A,directed,seed,config['swaps_per_edge'])
    row=dict(replicate=index,seed=seed,diagnostics=diagnostics,metrics=None)
    if diagnostics['valid']:
        with tempfile.TemporaryDirectory(prefix='c2-null-') as tmp:
            r=experiment_on(B,maps,ids,start_map,names,directed,config,tmp)
        row['metrics']=r['summary']
    return row


def available_workers(requested,base_edges,n):
    cpus=os.cpu_count() or 1
    if hasattr(os,'sched_getaffinity'): cpus=min(cpus,len(os.sched_getaffinity(0)))
    try:
        q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max': cpus=min(cpus,max(1,int(q)//int(p)))
    except (OSError,ValueError): pass
    # Guard for Python sets, CSR copies, quotient construction and archive data.
    estimated=256*2**20+400*base_edges+512*n
    available=None
    try:
        import psutil
        available=psutil.virtual_memory().available
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit!='max': available=min(available,int(limit)-int(Path('/sys/fs/cgroup/memory.current').read_text()))
    except (ImportError,OSError,ValueError): pass
    if available is not None:
        require(estimated<=available*.65,'Insufficient available RAM for one null worker; use start-level 0')
        cpus=min(cpus,max(1,int(available*.65)//estimated))
    else: cpus=min(cpus,1)
    return max(1,min(cpus,requested)),estimated


@contextmanager
def local_lock(path):
    import fcntl
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e: raise RuntimeError('Another local C2 process owns this run') from e
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)


def atomic_copy(src,dst):
    src,dst=Path(src),Path(dst); dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        require(sha(src)==sha(dst),'Immutable checkpoint differs: '+str(dst))
        return
    fd,tmp=tempfile.mkstemp(prefix='.',suffix='.part',dir=dst.parent); os.close(fd)
    try:
        shutil.copyfile(src,tmp)
        require(sha(src)==sha(tmp),'Copied artifact checksum mismatch')
        os.replace(tmp,dst)
    finally: Path(tmp).unlink(missing_ok=True)


class Checkpoints:
    def __init__(self,local,remote):
        self.local=Path(local); self.remote=Path(remote) if remote else None
        self.local.mkdir(parents=True,exist_ok=True)
        if self.remote: self.remote.mkdir(parents=True,exist_ok=True)
    def restore(self,name):
        p=self.local/name; q=self.remote/name if self.remote else None
        if q is not None and q.exists(): atomic_copy(q,p)
        if p.exists():
            if q is not None: atomic_copy(p,q)
            return p
        return None
    def file(self,name,src):
        p=self.local/name; atomic_copy(src,p)
        if self.remote: atomic_copy(p,self.remote/name)
        return p
    def write(self,name,data):
        with tempfile.TemporaryDirectory(prefix='c2-checkpoint-') as t:
            src=Path(t)/'data'; src.write_bytes(data); return self.file(name,src)
    def json(self,name,obj): return self.write(name,json_bytes(obj)+b'\n')
    def get_envelope(self,name,identity):
        p=self.restore(name)
        if p is None: return None
        env=read_json(p)
        require(env['identity']==identity and env['sha256']==fingerprint(env['payload']),'Invalid checkpoint: '+name)
        return env['payload']
    def envelope(self,name,identity,payload):
        return self.json(name,dict(identity=identity,sha256=fingerprint(payload),payload=payload))


def csv_bytes(rows):
    if not rows: return b''
    fields=list(dict.fromkeys(k for row in rows for k in row))
    stream=io.StringIO(); w=csv.DictWriter(stream,fieldnames=fields); w.writeheader()
    for row in rows:
        w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    return stream.getvalue().encode('utf-8')


def p_upper(observed,rows,key,requested):
    values=[r['metrics'][key] for r in rows if r['diagnostics']['valid'] and r['metrics'] is not None and r['metrics'][key] is not None]
    result=dict(valid_replicates=len(values),requested=requested,observed=observed,
                null_mean=float(np.mean(values)) if values else None,
                null_median=float(np.median(values)) if values else None,
                null_quantiles=np.quantile(values,[.05,.95]).tolist() if values else None,
                p_upper=None)
    if requested>0 and len(values)==requested and observed is not None:
        result['p_upper']=(1+sum(x>=observed for x in values))/(1+len(values))
    return result


def run(args):
    source=Path(args.stage_c).resolve(); out=Path(args.output).resolve()
    remote=Path(args.drive_run_dir).resolve() if args.drive_run_dir else None
    require(disjoint(source,out) and (remote is None or disjoint(source,remote) and disjoint(out,remote)),
            'C2 outputs must be outside Stage C and disjoint from each other')
    require(3<=args.min_size<=args.max_size<=8 and args.nulls>=0 and args.swaps_per_edge>=1 and args.workers>=1 and
            0<=args.seed<2**31 and args.max_start_edges>0,'Invalid pilot parameters')
    with local_lock(out.parent/('.'+out.name+'.lock')):
        A,maps,ids,start_map,source_info=verified_inputs(source,args.graph,args.start_level)
        directed=source_info['directed']; names=source_info['level_names']; m=int(A.nnz if directed else A.nnz//2)
        require(m<=args.max_start_edges,'Starting support exceeds declared edge budget; choose start-level 0')
        config=dict(min_size=args.min_size,max_size=args.max_size,nulls=args.nulls,swaps_per_edge=args.swaps_per_edge,seed=args.seed,
                    primary_statistic='prior-repeat transfer / all size-eligible parent groups after first transition',
                    secondary_frozen_statistic='first-transition repeated dictionary reused without expansion on later transitions',
                    occurrence_policy='entire connected induced parent groups; prior rule learned after >=2 occurrences',
                    null='degree-preserving start-support double-edge swap; fixed hierarchy',scope='loopless binary support only')
        contract=dict(schema=SCHEMA,source=source_info,science=config,script_sha256=sha(__file__),
                      versions=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
        identity=fingerprint(contract); cp=Checkpoints(out,remote)
        old=cp.restore('experiment.json')
        if old is not None: require(read_json(old)==contract,'Different experiment contract: use a new C2 RUN_ID')
        else: cp.json('experiment.json',contract)
        # Completed run is still checked against immutable source and output hashes.
        marker=cp.restore('COMPLETED')
        if marker is not None:
            manifest=cp.restore('manifest.json')
            require(manifest is not None and read_json(marker)['manifest_sha256']==sha(manifest),'C2 completion marker mismatch')
            man=read_json(manifest); require(man['identity']==identity,'C2 completed identity mismatch')
            for name,digest in man['files'].items():
                p=cp.restore(name); require(p is not None and sha(p)==digest,'C2 completed artifact corrupt: '+name)
            print('Verified existing C2 results:',out,flush=True); return read_json(out/'report.json')
        print(f'[C2] {source_info["selected_graph"]} seed={source_info["seed"]}; {names}; start vertices={A.shape[0]:,}, edges={m:,}',flush=True)
        observed=cp.get_envelope('observed.json',identity)
        if observed is None:
            t=time.monotonic()
            with tempfile.TemporaryDirectory(prefix='c2-observed-') as tmp:
                observed=experiment_on(A,maps,ids,start_map,names,directed,config,tmp)
                for mode in MODES:
                    p=cp.file(f'archives/{mode}.zip',Path(tmp)/f'{mode}.zip')
                    observed['archives'][mode]['sha256']=sha(p)
            cp.envelope('observed.json',identity,observed)
            print('[C2] observed census and exact archive checks:',round(time.monotonic()-t,2),'s',flush=True)
        for mode,meta in observed['archives'].items():
            p=cp.restore(f'archives/{mode}.zip')
            require(p is not None and sha(p)==meta['sha256'] and p.stat().st_size==meta['bytes'],'Observed archive corrupt')
        rows={}; pending=[]
        for i in range(args.nulls):
            row=cp.get_envelope(f'nulls/degree_{i:04d}.json',identity)
            if row is None: pending.append(i)
            else: require(row['replicate']==i,'Null checkpoint replicate mismatch'); rows[i]=row
        def complete(row):
            i=row['replicate']; cp.envelope(f'nulls/degree_{i:04d}.json',identity,row); rows[i]=row
            print(f'[C2] null {len(rows)}/{args.nulls}: replicate={i}, valid={row["diagnostics"]["valid"]}',flush=True)
        if pending:
            workers,estimate=available_workers(min(args.workers,len(pending)),m,A.shape[0])
            print(f'[C2] CPU workers={workers}; estimated per-worker RAM={estimate/2**20:.1f} MiB',flush=True)
            initargs=(A,maps,ids,start_map,names,directed,config)
            if workers==1:
                init_worker(*initargs)
                for i in pending: complete(null_job(i))
            else:
                with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=initargs) as pool:
                    # At most 2*workers queued at once. Results checkpointed individually.
                    from concurrent.futures import wait,FIRST_COMPLETED
                    todo=iter(pending); active={}
                    for i in list(pending[:2*workers]):
                        j=next(todo); active[pool.submit(null_job,j)]=j
                    while active:
                        done,_=wait(active,return_when=FIRST_COMPLETED)
                        for f in done:
                            active.pop(f); complete(f.result())
                            j=next(todo,None)
                            if j is not None: active[pool.submit(null_job,j)]=j
        ordered=[rows[i] for i in range(args.nulls)]
        summary=observed['summary']
        tests={k:p_upper(summary[k],ordered,k,args.nulls) for k in ('transfer_score','frozen_first_transfer','shared_gain_vs_baseline_pct','shared_gain_vs_separate_pct','shared_gain_vs_matched_pct')}
        result=dict(schema=SCHEMA,identity=identity,source=source_info,science=config,
                    data_status='pilot_completed' if all(r['diagnostics']['valid'] for r in ordered) else 'pilot_completed_with_invalid_nulls',
                    evidence_status='exploratory_not_confirmatory',summary=summary,transitions=observed['transitions'],
                    archives=observed['archives'],degree_null_tests=tests,
                    limitations=['fixed hierarchy conditional null, not full pipeline refit',
                                 'degree invariants checked; mixing not established',
                                 'motif repetition may reflect density, small-graph type counts or parent-size distribution',
                                 'archive decodes loopless binary quotient supports, not original weighted graph, loops or full recursive grammar',
                                 'conditional nulls are exploratory; secondary metrics unadjusted; no confirmation claim'])
        cp.write('transitions.csv',csv_bytes(observed['transitions']))
        cp.write('symbols.csv',csv_bytes(observed['symbols']))
        cp.write('nulls.csv',csv_bytes([dict(replicate=r['replicate'],seed=r['seed'],**r['diagnostics'],**(r['metrics'] or {})) for r in ordered]))
        cp.json('report.json',result)
        filenames=['experiment.json','observed.json','transitions.csv','symbols.csv','nulls.csv','report.json']+[f'archives/{mode}.zip' for mode in MODES]+[f'nulls/degree_{i:04d}.json' for i in range(args.nulls)]
        manifest=dict(identity=identity,files={name:sha(out/name) for name in filenames})
        p=cp.json('manifest.json',manifest)
        # Verify all result artifacts prior to publishing any completion marker.
        for name,digest in manifest['files'].items(): require(sha(out/name)==digest,'Final C2 artifact changed')
        cp.json('COMPLETED',dict(manifest_sha256=sha(p)))
        print('Verified C2 results:',out,flush=True)
        print(json.dumps(dict(summary=summary,degree_null_tests=tests),ensure_ascii=False,indent=2),flush=True)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-c',required=True); p.add_argument('--output',required=True)
    p.add_argument('--drive-run-dir'); p.add_argument('--graph',choices=('geometry','text'),default='geometry')
    p.add_argument('--start-level',type=int,default=0,help='0 = first nSBM partition; -1 = original lexical graph')
    p.add_argument('--min-size',type=int,default=3); p.add_argument('--max-size',type=int,default=8)
    p.add_argument('--nulls',type=int,default=19); p.add_argument('--swaps-per-edge',type=int,default=2)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-start-edges',type=int,default=2_000_000)
    run(p.parse_args())


if __name__=='__main__': main()
