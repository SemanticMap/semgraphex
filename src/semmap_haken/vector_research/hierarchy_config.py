"""Frozen Stage C pilot settings. No confirmatory inference or test selection."""
from dataclasses import asdict, dataclass
import math


def variant_key(beta,rank,alpha):
    def f(x): return format(float(x),".12g").replace(".","p")
    return f"b{f(beta)}_d{rank}_a{f(alpha)}"


@dataclass(frozen=True)
class HierarchyConfig:
    variants: tuple[tuple[float,int,float], ...] = ((.75,100,.5),(1.,100,.5))
    primary: tuple[float,int,float] = (.75,100,.5)
    near_zero_rtol: float = 1e-6
    graph_ks: tuple[int,...] = (10,20,40)
    primary_graph_k: int = 20
    neighbor_rule: str = "union"
    wishart_ks: tuple[int,...] = (2,3,4,5)
    primary_wishart_k: int = 3
    significance: float = .1
    min_cluster_size: int = 2
    min_cluster_mass: int = 2
    recursive_modes: tuple[str,...] = ("weighted","unweighted")
    max_levels: int = 8
    zero_centroid_tol: float = 1e-12
    heat_bandwidth: float | None = None
    raw_ppmi: bool = False
    nsbm: bool = True
    nsbm_all_geometry: bool = False
    restarts: int = 3
    seed: int = 42
    match_ratio: float = 1.2
    min_shared: int = 10
    min_common_coverage: float = .8
    max_ami_pairs: int = 500_000
    max_cards_per_level: int = 20
    parity_queries: int = 32
    parity_min_recall: float = .95
    parity_atol: float = 2e-6

    def __post_init__(self):
        if not self.variants or self.primary not in self.variants or len(set(self.variants))!=len(self.variants):
            raise ValueError("Require unique variants and a configured primary")
        for b,d,a in self.variants:
            if not (math.isfinite(b) and 0<b<=1 and type(d) is int and d>0 and math.isfinite(a) and 0<=a<=1):
                raise ValueError("Invalid beta/rank/alpha")
        if len({variant_key(*v) for v in self.variants})!=len(self.variants):
            raise ValueError("Variant key collision")
        for grid,primary in ((self.graph_ks,self.primary_graph_k),(self.wishart_ks,self.primary_wishart_k)):
            if (not grid or tuple(sorted(set(grid)))!=grid or primary not in grid
                    or any(type(k) is not int or k<1 for k in grid)):
                raise ValueError("Require sorted positive unique k grid and configured primary")
        if self.neighbor_rule not in ("union","mutual"):
            raise ValueError("Invalid graph neighbor rule")
        if not self.recursive_modes or len(set(self.recursive_modes))!=len(self.recursive_modes) or not set(self.recursive_modes)<= {"weighted","unweighted"}:
            raise ValueError("Invalid recursive Wishart modes")
        for x in (self.min_cluster_size,self.min_cluster_mass,self.max_levels,self.restarts,
                  self.min_shared,self.max_ami_pairs,self.max_cards_per_level,self.parity_queries):
            if type(x) is not int or x<1:
                raise ValueError("Invalid positive pilot setting")
        if self.min_cluster_size<2 or type(self.seed) is not int or not 0<=self.seed<2**31-self.restarts:
            raise ValueError("Invalid min_cluster_size or seed")
        if any(not math.isfinite(x) or not 0<x<1 for x in
               (self.near_zero_rtol,self.zero_centroid_tol,self.parity_atol)):
            raise ValueError("Invalid numerical tolerance")
        if not math.isfinite(self.significance) or self.significance<0:
            raise ValueError("Invalid Wishart significance")
        if not math.isfinite(self.match_ratio) or self.match_ratio<=1:
            raise ValueError("match_ratio must exceed 1")
        if not 0<self.min_common_coverage<=1 or not 0<self.parity_min_recall<=1:
            raise ValueError("Invalid coverage/recall criterion")
        if self.heat_bandwidth is not None and (not math.isfinite(self.heat_bandwidth) or self.heat_bandwidth<=0):
            raise ValueError("Invalid heat bandwidth")
        if any(type(x) is not bool for x in (self.raw_ppmi,self.nsbm,self.nsbm_all_geometry)):
            raise ValueError("Invalid boolean settings")

    @property
    def max_k(self):
        return max(self.graph_ks+self.wishart_ks)

    @property
    def keys(self):
        return [variant_key(*v) for v in self.variants]+(["raw_ppmi"] if self.raw_ppmi else [])

    @property
    def primary_key(self):
        return variant_key(*self.primary)

    def contract(self):
        c=asdict(self)
        for k in ("variants","primary","graph_ks","wishart_ks","recursive_modes"):
            c[k]=[list(v) if isinstance(v,tuple) else v for v in c[k]]
        c.update(schema="vector-hierarchy-config-v1",metric="unit-vector Euclidean chord",
                 graph=f"binary unordered {self.neighbor_rule} kNN; optional heat sensitivity",
                 population="intersection of selected rank/alpha/beta reliability masks",
                 evidence="train-only exploratory; no null inference")
        return c
