"""Convert the shared typed assertion graph into Wishart's sparse layers.

By default every distinct assertion contributes one unit, matching the
directed typed multigraph seen by H1. Numeric ConceptNet weights, support and
occurrence counts are separate quantities, not interchangeable.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .graph_build import PreparedGraph
from .hypothesis.graph import TypedGraph


def prepare_typed_wishart(graph: TypedGraph, *, directed=True):
    """Return PreparedGraph plus relation CSR, with no selected_edges copies."""
    shape = (graph.vertex_count, graph.vertex_count)
    adjacency = sparse.csr_matrix(shape, dtype=np.float64)
    layers = {}
    uri_by_name = {}
    histogram = {}
    for i, uri in enumerate(graph.relation_names):
        name = uri.rsplit("/", 1)[-1]
        if not name or name in uri_by_name:
            raise ValueError("Relation names collide after URI normalization")
        uri_by_name[name] = uri
        chosen = graph.relation == i
        s, t = graph.source[chosen], graph.target[chosen]
        layer = sparse.csr_matrix(
            (np.ones(len(s), dtype=np.float64), (s,t)), shape=shape)
        if not directed:
            layer = (layer + layer.T - sparse.diags(layer.diagonal())).tocsr()
        layer.sum_duplicates()
        layer.sort_indices()
        layer.eliminate_zeros()
        layers[name] = layer
        histogram[name] = int(len(s))
        adjacency = adjacency + layer
    adjacency = adjacency.tocsr()
    adjacency.sort_indices()
    loops = int(np.count_nonzero(adjacency.diagonal()))
    report = {
        "node_count": graph.vertex_count,
        "edge_count": int(adjacency.nnz if directed else
                          (adjacency.nnz-loops)//2+loops),
        "adjacency_nnz": int(adjacency.nnz),
        "assertion_count": graph.edge_count,
        "self_loop_count": loops,
        "self_loop_policy": "include",
        "relation_histogram": histogram,
        "relation_uris": uri_by_name,
        "directed": bool(directed),
        "weight_transform": "unit per unique assertion; aggregate multiplicity",
        "symmetrization": "none" if directed else "sum directed contributions once",
        "source_graph": "complete selected concept projection",
        "provenance": "retained in source TypedGraph and verified catalogue",
        "selected_edges_materialized": False,
    }
    return PreparedGraph(adjacency, graph.node_ids, report), layers
