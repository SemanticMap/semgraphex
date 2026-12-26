from dataclasses import FrozenInstanceError
import pytest

from semmap_haken.vector_research.config import CountConfig
from semmap_haken.vector_research.corpus import split_documents


def docs():
    return [dict(document_key=str(i),text_sha256=f"hash{i}",word_count=i+1) for i in range(10)]


def test_group_split_deterministic_disjoint():
    rows=docs()
    groups={"0":"series","1":"series"}
    a=split_documents(rows,(.6,.2,.2),42,groups)
    b=split_documents(list(reversed(rows)),(.6,.2,.2),42,groups)
    assert a==b
    assert len(a)==10
    by_group={}
    for s in a:
        by_group.setdefault(s["group_id"],set()).add(s["split"])
    assert all(len(v)==1 for v in by_group.values())
    assert {s["split"] for s in a}=={"train","validation","test"}
    assert len({s["document_key"] for s in a})==10
    assert next(s["split"] for s in a if s["document_key"]=="0")==next(
        s["split"] for s in a if s["document_key"]=="1")


def test_small_groups_and_config():
    with pytest.raises(ValueError):
        split_documents(docs()[:2],(.6,.2,.2),42)
    assert split_documents(docs()[:1],(1,0,0),42)[0]["split"]=="train"
    with pytest.raises(ValueError):
        split_documents(docs(),(.6,.2,.2),42,{"unknown":"group"})
    with pytest.raises(ValueError):
        CountConfig(window=21,max_lag=20)
    with pytest.raises(FrozenInstanceError):
        CountConfig().window=4
