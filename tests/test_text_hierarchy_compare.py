"""Independent hierarchy metrics and interruption-safe Drive snapshots."""
import json
import numpy as np
import pytest

from semmap_haken.hypothesis.graph import TypedGraph
from semmap_haken.hypothesis.observation import ObservationSupport
from semmap_haken.text_hierarchy_compare import (checked_hierarchy,compare_hierarchies,
                                                  self_similarity_report)
from semmap_haken.text_joint_drive import JointDriveSync
from semmap_haken.text_independent_graph import lexeme_uri


def test_hierarchy_uses_original_ids_not_numeric_order():
    nodes=tuple("abcdefgh")
    left=checked_hierarchy(nodes,[[0,0,1,1,2,2,3,3],[0,0,0,0,1,1,1,1]])
    ix=[5,4,0,1,7,6,2,3]
    right=checked_hierarchy(tuple(nodes[i] for i in ix),
                            [np.array([17,17,8,8,6,6,2,2])[ix],
                             np.array([3,3,3,3,9,9,9,9])[ix]])
    result=compare_hierarchies(left,right,min_shared=4)
    assert result["shared_vertices"]==8
    assert result["scale_matched_mean_ari"]==pytest.approx(1)
    assert result["scale_matched_mean_normalized_vi"]==pytest.approx(0,abs=1e-12)
    with pytest.raises(ValueError,match="not nested"):
        checked_hierarchy(tuple("abcd"),[[0,0,1,1],[0,1,0,1]])


def test_cross_network_alignment_is_posthoc_lexical_only():
    words=("cat","dog","bird","mouse")
    a=checked_hierarchy(tuple(lexeme_uri(w) for w in words),[[0,0,1,1]])
    b=checked_hierarchy(tuple("/c/en/"+w for w in words),[[1,1,0,0]])
    assert compare_hierarchies(a,b,min_shared=2)["shared_vertices"]==0
    result=compare_hierarchies(a,b,min_shared=2,lexical_alignment=True)
    assert result["shared_vertices"]==4
    assert result["scale_matched_mean_ari"]==1


def test_sparse_multiscale_diagnostics_do_not_claim_automatic_confirmation():
    n=12
    edges=[(u,v) for u in range(n) for v in range(n)
           if u!=v and (u//3==v//3 or (v-u)%n==1)]
    graph=TypedGraph(tuple(map(str,range(n))),("/r/a",),
                     np.array([u for u,v in edges],dtype=np.int64),
                     np.array([v for u,v in edges],dtype=np.int64),
                     np.zeros(len(edges),dtype=np.int32),np.ones(len(edges)),
                     tuple(map(str,range(len(edges)))))
    h=checked_hierarchy(graph.node_ids,[np.arange(n)//3,np.arange(n)//6])
    report=self_similarity_report(graph,h,seed=7,motif_samples=20,pair_samples=50,
                                  slow_modes=2,null_replicates=2)
    assert report["status"]=="descriptive"
    assert report["informative_levels"]==2
    assert len(report["metrics"]["adjacent"])==2
    assert len(report["conditional_nulls"]["negative_kernel_js"])==2
    assert report["conditional_significance"]["negative_kernel_js"]["controls"]==2
    assert all(0<=row["kernel_js"]<=1 for row in report["metrics"]["adjacent"])
    assert self_similarity_report(graph,h,max_edges=1)["status"]=="skipped_budget"
    one=checked_hierarchy(graph.node_ids,[np.arange(n)//3])
    assert self_similarity_report(graph,one,null_replicates=2)["status"]=="inconclusive"


def test_simple_lexical_support_rejects_parallel_null_edges():
    g=TypedGraph(("a","b"),("r",),np.array([0,0]),np.array([1,1]),
                 np.array([0,0]),np.ones(2),("x","y"))
    assert ObservationSupport((True,True)).accepts(g)
    assert not ObservationSupport((True,True),simple_edges=True).accepts(g)


def test_drive_snapshot_interrupted_publication_preserves_previous(tmp_path,monkeypatch):
    import semmap_haken.text_joint_drive as module
    local,drive=tmp_path/"local",tmp_path/"drive"
    local.mkdir()
    (local/"experiment.json").write_text('{"schema":"test"}')
    (local/"progress.json").write_text('{"completed":1}')
    sync=JointDriveSync(local,drive)
    old=sync.publish({"stage":"first"})
    (local/"progress.json").write_text('{"completed":2}')
    (local/"uncommitted.tmp").write_text("do not copy")
    copy=module._atomic_copy
    def fail_pointer(src,dst):
        if dst.name=="LATEST.json":
            raise OSError("simulated interruption")
        return copy(src,dst)
    monkeypatch.setattr(module,"_atomic_copy",fail_pointer)
    with pytest.raises(OSError,match="interruption"):
        sync.publish({"stage":"second"})
    assert sync.latest()==old
    monkeypatch.setattr(module,"_atomic_copy",copy)
    restored=tmp_path/"restored"
    JointDriveSync(restored,drive).restore()
    assert json.loads((restored/"progress.json").read_text())=={"completed":1}
    new=sync.publish({"stage":"second"})
    assert "uncommitted.tmp" not in new["files"]
    corrupt=sync._blob(new["files"]["progress.json"]["sha256"])
    corrupt.write_bytes(b"bad")
    failed=tmp_path/"failed"
    with pytest.raises(ValueError,match="Corrupt checkpoint"):
        JointDriveSync(failed,drive).restore()
    assert not failed.exists()
