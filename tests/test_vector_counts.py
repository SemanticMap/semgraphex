from collections import Counter
import numpy as np
import pytest
from semmap_haken.vector_research.counts import expected_pairs, unique_pairs, cuda_info


def counts(ids,lag,size,chunk,device="cpu"):
    c=Counter()
    for keys,values,backend in unique_pairs(np.asarray(ids,dtype=np.int64),lag,size,chunk,device):
        for k,n in zip(keys,values):
            c[int(k)//size,int(k)%size]+=int(n)
    return c


def test_reference_fixture_and_chunk_halo():
    result=Counter()
    for doc in ([0,1,0],[1,2]):
        for lag in (1,2):
            result.update(counts(doc,lag,3,1))
    assert result=={(0,1):1,(1,0):1,(0,0):1,(1,2):1}
    C=np.zeros((3,3),dtype=np.int64)
    for (i,j),n in result.items():
        C[i,j]=n
    X=C+C.T
    assert X.tolist()==[[2,2,0],[2,0,1],[0,1,0]]
    assert X.sum()==8
    assert X.sum(axis=1).tolist()==[4,3,1]
    assert expected_pairs(3,2)+expected_pairs(2,2)==4


def test_oov_does_not_close_gap_and_bad_ids():
    assert not counts([0,-1,0],1,2,1)
    assert counts([0,-1,0],2,2,1)=={(0,0):1}
    assert not counts([],5,2,2)
    assert expected_pairs(0,20)==0
    assert expected_pairs(2,20)==1
    with pytest.raises(ValueError):
        counts([0,2],1,2,1)
    with pytest.raises(ValueError):
        counts([0,1],1,2**32,1)


def test_random_exact_vs_brute():
    rng=np.random.default_rng(42)
    for n in (1,2,101):
        a=rng.integers(-1,7,size=n)
        for lag in (1,2,5,20):
            ref=Counter((int(i),int(j)) for i,j in zip(a,a[lag:]) if i>=0 and j>=0)
            for chunk in (1,7,1000):
                assert counts(a,lag,7,chunk)==ref


def test_cuda_exact_parity_when_available():
    if not cuda_info()["available"]:
        pytest.skip("CUDA hardware unavailable")
    a=np.random.default_rng(123).integers(-1,32,8193)
    for lag in (1,5,20):
        assert counts(a,lag,32,1000,"cuda")==counts(a,lag,32,1000,"cpu")
