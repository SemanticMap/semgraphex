"""Real graph-tool adapter test, including API version and edge count."""
import os
import numpy as np
import pytest
from scipy import sparse
from semmap_haken.vector_research import sbm
from semmap_haken.vector_research.artifacts import sha


def test_actual_graph_tool_directed_and_undirected(tmp_path):
    python=os.environ.get("TEST_GRAPH_TOOL_PYTHON")
    if not python:
        pytest.skip("Mandatory graph-tool CI job sets TEST_GRAPH_TOOL_PYTHON")
    version=sbm.probe([python])
    assert version["graph_tool_imported"]
    rng=np.random.default_rng(8)
    n=48
    groups=np.arange(n)//12
    a=(rng.random((n,n))<np.where(groups[:,None]==groups[None,:],.8,.025))
    np.fill_diagonal(a,False)
    for directed in (False,True):
        b=a.copy()
        if not directed:
            b=b|b.T
        else:
            b[0,0]=True
        p=tmp_path/("directed.npy" if directed else "undirected.npy")
        edges=sbm.write_edge_list(p,sparse.csr_matrix(b.astype(np.uint8)),directed)
        g=dict(path=p,sha256=sha(p),vertices=n,edges=edges,directed=directed)
        fits={}
        for kind in ("flat","nested"):
            dest=tmp_path/f"{directed}-{kind}";dest.mkdir()
            fits[kind]=sbm.fit_subprocess([python],g,kind,42,1,dest,timeout=180)
            assert fits[kind]["edges"]==edges
            assert np.isfinite(fits[kind]["mdl_bits"])
        assert np.isfinite(sbm.summarize_fits([fits["flat"]],[fits["nested"]])["delta_mdl_bits"])
