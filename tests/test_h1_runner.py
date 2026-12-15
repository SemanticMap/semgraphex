"""End-to-end H1 task graph and resume contracts; injected test backend only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from semmap_haken.conceptnet import Assertion
from semmap_haken.hypothesis.graph import TypedGraph
from semmap_haken.hypothesis.runner import H1Config, run_h1


def fixture_graph() -> TypedGraph:
    records = []
    for i in range(30):
        u, v = f"/c/en/n{i}", f"/c/en/n{(i+2)%30}"
        records.append(Assertion(f"/a/{i}", "/r/IsA" if i%2 else "/r/RelatedTo",
                                 u, v, 1., None, None, None))
    return TypedGraph.from_assertions(records)


def test_checkpoint_resume_and_config_guard(tmp_path: Path):
    graph = fixture_graph()
    calls = []
    def fake_fit(g, *, kind, seed, threads):
        calls.append((kind, seed))
        labels = [i%2 for i in range(g.vertex_count)]
        return {"kind": kind, "seed": seed,
                "mdl_bits": {"SBM": 120., "DC-SBM": 100., "nested-DC-SBM": 80.}[kind],
                "partitions": [labels, [0]*g.vertex_count] if kind == "nested-DC-SBM" else [labels],
                "blocks_by_level": [2, 1] if kind == "nested-DC-SBM" else [2],
                "threads": threads}
    def fake_flat(g, p, *, seed):
        from semmap_haken.hypothesis.nulls import stub_matching_null
        return stub_matching_null(g, seed=seed)
    cfg = H1Config(seed=71, restarts=2, null_replicates=2, workers=1, negatives=6,
                   bootstrap_repetitions=20)
    result = run_h1(graph, tmp_path/"research", config=cfg,
                    fit_fn=fake_fit, flat_sampler=fake_flat)
    assert (tmp_path/"research"/"COMPLETED").exists()
    assert len(calls) == 3 * 2 * (1 + 2*2)
    assert result["fit_counts"]["real"] == 6
    assert result["fit_counts"]["null"] == 24
    assert result["status"] in ("inconclusive", "not_supported", "supported")
    assert set(result["nulls"]) == {"configuration", "conditional_flat_dc_sbm"}
    assert result["decision"]["status"] != "supported"  # only two controls
    first_count = len(calls)
    second = run_h1(graph, tmp_path/"research", config=cfg, resume=True,
                    fit_fn=fake_fit, flat_sampler=fake_flat)
    assert len(calls) == first_count
    assert second["fit_counts"] == result["fit_counts"]
    with pytest.raises(ValueError, match="configuration|manifest"):
        run_h1(graph, tmp_path/"research", config=H1Config(
            seed=72, restarts=2, null_replicates=2, workers=1, negatives=6,
            bootstrap_repetitions=20), resume=True, fit_fn=fake_fit, flat_sampler=fake_flat)


def test_resume_rechecks_graph_identity(tmp_path: Path):
    g = fixture_graph()
    def fake_fit(g, *, kind, seed, threads):
        return {"kind": kind, "seed": seed, "mdl_bits": 10.,
                "partitions": [[i%2 for i in range(g.vertex_count)]],
                "blocks_by_level": [2]}
    def fake_flat(g, p, *, seed):
        from semmap_haken.hypothesis.nulls import stub_matching_null
        return stub_matching_null(g, seed=seed)
    cfg = H1Config(seed=1, restarts=1, null_replicates=0, workers=1, negatives=2,
                   bootstrap_repetitions=20)
    run_h1(g, tmp_path/"run", config=cfg, fit_fn=fake_fit, flat_sampler=fake_flat)
    changed = g.edge_subset(np.arange(g.edge_count) != 0)
    with pytest.raises(ValueError, match="graph|manifest|identity"):
        run_h1(changed, tmp_path/"run", config=cfg, resume=True,
               fit_fn=fake_fit, flat_sampler=fake_flat)



def test_resume_recomputes_only_failed_fit(tmp_path: Path):
    graph = fixture_graph()
    state = {"calls": 0, "fail": True}
    def flaky_backend(g, *, kind, seed, threads):
        state["calls"] += 1
        if state["fail"] and state["calls"] == 3:
            raise RuntimeError("simulated Colab runtime loss")
        return {"kind": kind, "seed": seed,
                "mdl_bits": {"SBM": 10., "DC-SBM": 9., "nested-DC-SBM": 8.}[kind],
                "partitions": [[i%2 for i in range(g.vertex_count)]],
                "blocks_by_level": [2]}
    config = H1Config(seed=1, restarts=2, null_replicates=0, workers=1,
                      negatives=3, bootstrap_repetitions=20)
    path = tmp_path/"interrupted"
    with pytest.raises(RuntimeError, match="simulated"):
        run_h1(graph, path, config=config, fit_fn=flaky_backend)
    assert (path / "manifest.json").exists()
    assert not (path / "COMPLETED").exists()
    assert len(list((path / "tasks").glob("*.json"))) == 2
    state["fail"] = False
    report = run_h1(graph, path, config=config, resume=True, fit_fn=flaky_backend)
    assert report["fit_counts"]["real"] == 6
    assert state["calls"] == 7  # two cached, one failed, four retried
    assert (path / "COMPLETED").exists()



def test_resource_budget_respects_cpu_and_ram_even_with_explicit_workers(monkeypatch):
    from semmap_haken.hypothesis import runner
    monkeypatch.setattr(runner, "_available_cpus", lambda: 8)
    monkeypatch.setattr(runner, "_available_memory_bytes", lambda: 600_000_000)
    workers, threads = runner._worker_budget(32, vertices=100, edges=200, tasks=50)
    assert workers == 1 and threads == 8
    monkeypatch.setattr(runner, "_available_memory_bytes", lambda: 20_000_000_000)
    assert runner._worker_budget("auto", vertices=100, edges=200, tasks=50) == (8, 1)
    assert runner._worker_budget(2, vertices=100, edges=200, tasks=50) == (2, 4)


def test_resource_budget_rejects_even_one_fit_if_ram_is_insufficient(monkeypatch):
    from semmap_haken.hypothesis import runner
    monkeypatch.setattr(runner, "_available_memory_bytes", lambda: 100_000_000)
    with pytest.raises(MemoryError, match="Insufficient RAM"):
        runner._worker_budget(1, vertices=100, edges=100, tasks=3)


def test_supported_verdict_requires_restart_stability(tmp_path, monkeypatch):
    from semmap_haken.hypothesis import runner
    g = fixture_graph()
    def fake_fit(graph, *, kind, seed, threads):
        return {"kind": kind, "seed": seed, "mdl_bits": 100.,
                "partitions": [[i % 3 for i in range(graph.vertex_count)]],
                "blocks_by_level": [3]}
    monkeypatch.setattr(runner, "h1_verdict", lambda **kwargs: {"status": "supported"})
    result = run_h1(g, tmp_path/"unstable", config=H1Config(
        restarts=1, null_replicates=0, bootstrap_repetitions=20, workers=1),
        fit_fn=fake_fit)
    assert result["status"] == "inconclusive"
    assert result["decision"]["reason"] == "insufficient restart stability"


def test_runner_never_reports_pvalue_for_exhausted_support(tmp_path, monkeypatch):
    from semmap_haken.hypothesis import runner
    from semmap_haken.hypothesis.observation import ObservationSupport
    from dataclasses import replace
    g = fixture_graph()
    support = ObservationSupport(tuple(True for _ in g.node_ids), allow_self=False)
    def invalid_null(graph, *, seed):
        return replace(graph, target=graph.source.copy()), {"seed": seed}
    monkeypatch.setattr(runner, "stub_matching_null", invalid_null)
    def invalid_flat(graph, partition, *, seed):
        return invalid_null(graph, seed=seed)
    def fake_fit(graph, *, kind, seed, threads):
        return {"kind": kind, "seed": seed, "mdl_bits": 10.,
                "partitions": [[i%3 for i in range(graph.vertex_count)]],
                "blocks_by_level": [3]}
    report = run_h1(g, tmp_path/"conditioned", config=H1Config(
        restarts=1, null_replicates=1, workers=1, bootstrap_repetitions=20,
        support_null_attempts=1), fit_fn=fake_fit, flat_sampler=invalid_flat,
        support=support)
    assert report["status"] == "inconclusive"
    assert report["fit_counts"]["null"] == 0
    assert all(v["significance"] is None and v["support_failure"]
               for v in report["nulls"].values())
