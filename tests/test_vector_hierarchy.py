"""Stage C numerical, graph, nesting and comparison regressions."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse
from semmap_haken.vector_research.hierarchy_config import HierarchyConfig,variant_key
from semmap_haken.vector_research.hierarchy_input import read_word_variant
from semmap_haken.vector_research.geometry import exact_knn,normalize_dense,union_affinity,text_graph
from semmap_haken.vector_research.partitions import (
    canonical,noise_singletons,checked_parent,block_statistics,direct_wishart,
    recursive_wishart,direct_lineages)
from semmap_haken.vector_research.compare import effective_blocks,compare_labels,match_families
from semmap_haken.vector_research.sbm import write_edge_list,summarize_fits
from semmap_haken.vector_research.sbm_worker import compose
from semmap_haken.vector_research.counts import cuda_info


def test_common_mask_rejects_near_zero_without_mutating_factors(tmp_path):
    b=tmp_path/"factors/beta_0p75";b.mkdir(parents=True)
    p=tmp_path/"ppmi/beta_0p75";p.mkdir(parents=True)
    U=np.array([[1.,0.],[1e-17,0.],[0,2.],[0,1.],[0,0.]])
    np.savez(b/"svd_factors.npz",U=U,s=np.array([4.,1.]),Vt=np.eye(2))
    np.savez(p/"support.npz",row_supported=np.array([1,1,1,0,1],bool))
    E,norm,mask,meta=read_word_variant(tmp_path,(.75,2,.5),1e-6)
    assert mask.tolist()==[True,False,True,False,False]
    assert not E[~mask].any()
    assert meta["near_zero"]==2
    assert np.allclose(np.linalg.norm(E[mask],axis=1),1)
    assert norm[1]==pytest.approx(2e-17)
    with np.load(b/"svd_factors.npz") as f:
        assert np.array_equal(f["U"],U)


def test_tiled_exact_knn_stable_ties_and_union():
    x=np.array([[1,0],[1,0],[1,0],[0,1],[0,-1],[-1,0]],np.float32)
    i,d,meta=exact_knn(x,2,batch_size=2,threads=1)
    u=normalize_dense(x).astype(np.float64)
    scores=u@u.T
    np.fill_diagonal(scores,-np.inf)
    ref=np.argsort(-scores,axis=1,kind="stable")[:,:2]
    assert np.array_equal(i,ref)
    assert np.allclose(d,np.sqrt(2*(1-np.take_along_axis(scores,ref,axis=1))))
    assert meta["distance_kind"]=="chord"
    assert meta["parity"]["strict_recall"]==1.
    A,H,g=union_affinity(i,d,2,heat_bandwidth=.8)
    assert not A.diagonal().any()
    assert (A!=A.T).nnz==0
    assert g["edges"]==A.nnz//2
    assert (H!=H.T).nnz==0
    assert np.all(H.data>0)
    assert g["reciprocity"]<=1
    mutual,_,gm=union_affinity(i,d,2,rule="mutual")
    assert gm["edges"]<=g["edges"] and (mutual!=mutual.T).nnz==0
    assert gm["arcs"]==g["arcs"]
    with pytest.raises(ValueError):
        exact_knn(np.r_[x,[[0,0]]],2)


def test_sparse_control_matches_dense_without_full_feature_densification(monkeypatch):
    x=np.random.default_rng(42).uniform(size=(31,19)).astype(np.float32)
    x[x<.7]=0
    x[:,0]+=1
    expected,d0,_=exact_knn(x,3,batch_size=4)
    original=sparse.csr_matrix.toarray
    def bounded(self,*args,**kwargs):
        assert self.shape!=x.shape
        assert self.shape[0]<=8
        return original(self,*args,**kwargs)
    monkeypatch.setattr(sparse.csr_matrix,"toarray",bounded)
    got,d,_=exact_knn(sparse.csr_matrix(x),3,batch_size=4)
    assert np.array_equal(got,expected)
    assert np.allclose(d,d0,atol=1e-6)


def test_cuda_knn_real_parity_when_available():
    if not cuda_info()["available"]:
        pytest.skip("CUDA hardware unavailable")
    x=np.random.default_rng(1).normal(size=(129,20)).astype(np.float32)
    x[1:3]=x[0]
    i,d,a=exact_knn(x,8,device="cuda",batch_size=9)
    j,e,b=exact_knn(x,8,device="cpu",batch_size=9)
    assert a["device"]=="cuda" and a["parity"]["tie_aware_recall"]>=.95
    assert np.allclose(d,e,atol=1e-3)
    assert np.all(i!=np.arange(len(x))[:,None])


def test_nested_mass_noise_and_independent_lineages():
    unit=np.array([[1,0],[-1,0],[0,1],[0,1],[1,0],[1,0]],np.float32)
    freq=np.array([4,3,7,9,2,1])
    raw=np.array([0,0,1,1,-1,-1])
    child=noise_singletons(raw)
    assert child[4]!=child[5]
    stats=block_statistics(unit,child,freq)
    assert stats["mass"].sum()==6 and stats["token_mass"].sum()==26
    assert stats["centroid_norm"][0]==0 and stats["rms_radius"][0]==1
    parent=canonical(np.array([0,0,1,1,1,2]))
    assert len(checked_parent(child,parent))==4
    with pytest.raises(ValueError,match="nested"):
        checked_parent(child,np.array([0,1,0,1,2,2]))
    cfg=HierarchyConfig(variants=((.75,2,.5),),primary=(.75,2,.5),
        graph_ks=(1,),primary_graph_k=1,wishart_ks=(1,),primary_wishart_k=1,
        min_shared=2,max_levels=3,nsbm=False)
    fit=recursive_wishart(unit,freq,raw,cfg,"weighted",
                          lambda z,k:exact_knn(z,k,batch_size=2))
    for a,b in zip(fit["levels"],fit["levels"][1:]):
        checked_parent(a,b)
        assert len(np.unique(b))<len(np.unique(a))
        assert b[0]==b[1]
        assert not np.any(b[2:]==b[0])  # zero centroid is never forced to merge
    line=direct_lineages(np.array([0,0,1,1,-1]),np.array([0,1,0,1,2]),unit[:5])
    assert len(line)==4 and all(x["intersection"]==1 and x["jaccard"]==pytest.approx(1/3) for x in line)
    assert all(x["split_degree"]==2 and x["merge_degree"]==2 for x in line)


def test_level_matching_and_ami_budget():
    cfg=HierarchyConfig(min_shared=2,max_ami_pairs=1)
    a=np.array([0,0,0,1,1,1])
    b=np.array([4,4,4,7,7,7])
    freq=np.arange(1,7)
    stats=compare_labels(a,b,freq,1)
    assert stats["ari"]==1 and stats["vi_bits"]==pytest.approx(0)
    assert stats["ami"] is None and stats["ami_status"]=="skipped_pair_budget"
    match=match_families([a],[np.array([0,1,2,3,4,5]),b],freq,cfg,42)
    assert match[0]["right_level"]==1
    no=match_families([a],[np.array([0,0,1,1,2,2])],freq,cfg,42)
    assert no[0]["status"]=="unmatched_granularity"


def test_directed_counts_and_undirected_edge_list(tmp_path):
    C=sparse.csr_matrix(np.array([[2,1,0],[0,0,3],[0,1,0]],dtype=np.int64))
    A,W,g=text_graph(C,np.array([0,1,2]))
    assert g["loops"]==1 and g["edges"]==4 and W.sum()==7
    path=tmp_path/"directed.npy"
    assert write_edge_list(path,A,True)==4
    assert np.load(path).tolist()==[[0,0],[0,1],[1,2],[2,1]]
    B=sparse.csr_matrix(np.array([[0,1,1],[1,0,1],[1,1,0]],np.uint8))
    assert write_edge_list(tmp_path/"undirected.npy",B,False)==3
    assert np.load(tmp_path/"undirected.npy").tolist()==[[0,1],[0,2],[1,2]]
    with pytest.raises(ValueError):
        write_edge_list(tmp_path/"bad.npy",A,False)


def test_sbm_compose_and_mdl_graph_guard():
    levels=compose([np.array([3,3,1,1,4,4]),np.array([0,1,0,1,2]),np.array([0,0,0])],6)
    assert [len(np.unique(a)) for a in levels]==[3,2,1]
    a=dict(vertices=6,edges=7,directed=False,graph_edge_list_sha256="hash",mdl_bits=100.,seed=42)
    b=dict(a,mdl_bits=90.)
    assert summarize_fits([a],[b])["delta_mdl_bits"]==10
    with pytest.raises(ValueError,match="different graphs"):
        summarize_fits([a],[dict(b,directed=True)])
