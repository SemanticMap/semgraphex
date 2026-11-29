"""Regression tests for the admissible observation space."""
import numpy as np
from semmap_haken.hypothesis.graph import TypedGraph
from semmap_haken.hypothesis.observation import ObservationSupport
from semmap_haken.hypothesis.nulls import conditional_support_null
from semmap_haken.hypothesis.predict import ranking_metrics
from semmap_haken.hypothesis.hierarchy_validation import _informative_levels


def graph(edges):
    return TypedGraph(tuple("abcde"), ("r",),
                      np.array([a for a,b in edges], dtype=np.int64),
                      np.array([b for a,b in edges], dtype=np.int64),
                      np.zeros(len(edges), dtype=np.int32),
                      np.ones(len(edges)), tuple(str(i) for i in range(len(edges))))


def test_distance_window_excludes_impossible_negatives():
    known = graph([(0,1),(0,2)])
    train = known.edge_subset(np.array([True,False]))
    test = known.edge_subset(np.array([False,True]))
    support = ObservationSupport((True,)*5, (0,5,8,100,200), 10,
                                 allow_self=False)
    assert set(support.candidate_pool(0)) == {1,2}
    scores = ranking_metrics(train, test, np.zeros(5, dtype=int),
                             seed=1, negatives=4, degree_corrected=False,
                             known=known, support=support)
    assert scores["queries"] == 0 and scores["mrr"] is None


def test_rejection_conditioning_never_returns_an_invalid_null():
    support = ObservationSupport((True,)*5, (0,5,8,100,200), 10,
                                 allow_self=False)
    invalid, valid = graph([(0,3)]), graph([(0,1)])
    seen = []
    def generator(seed):
        seen.append(seed)
        return (invalid if len(seen)==1 else valid), {"seed": seed}
    result, info = conditional_support_null(generator, seed=3, support=support)
    assert result is valid and info["support_attempts"] == 2
    result, info = conditional_support_null(lambda seed: (invalid, {}),
                                           seed=3, support=support, max_attempts=2)
    assert result is None and info["status"] == "inconclusive"


def test_equivalent_partition_label_permutations_count_once():
    levels = _informative_levels([[0,0,1,1], [7,7,3,3], [0,0,0,0]], 4)
    assert len(levels) == 1
