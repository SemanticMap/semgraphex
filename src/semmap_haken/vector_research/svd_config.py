"""Frozen numerical settings for Stage B; no held-out model selection."""
from dataclasses import asdict, dataclass
import math


def beta_key(beta):
    return "beta_" + format(float(beta), ".12g").replace(".", "p")


@dataclass(frozen=True)
class SVDConfig:
    seed: int = 42
    betas: tuple[float, ...] = (0.75, 1.0)
    shift: float = 1.0
    rank_max: int = 300
    primary_rank: int = 100
    ranks: tuple[int, ...] = (10, 25, 50, 100, 200, 300)
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0)
    primary_alpha: float = 0.5
    oversampling: int = 20
    n_iter: int = 7
    dtype: str = "float32"
    rank_rtol: float = 1e-6
    residual_tol: float = 0.10
    mode_residual_tol: float = 0.25
    orthogonality_tol: float = 5e-4
    audit_sample: int = 1024
    audit_queries: int = 64
    audit_k: int = 10

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid SVD seed")
        ints = (self.rank_max, self.primary_rank, self.oversampling, self.audit_sample,
                self.audit_queries, self.audit_k)
        if any(type(x) is not int or x < 1 for x in ints):
            raise ValueError("Rank and audit dimensions must be positive integers")
        if type(self.n_iter) is not int or self.n_iter < 0:
            raise ValueError("n_iter must be a nonnegative integer")
        if (not self.betas or len(set(self.betas)) != len(self.betas)
                or len({beta_key(b) for b in self.betas}) != len(self.betas)
                or any(not math.isfinite(b) or not 0 < b <= 1 for b in self.betas)):
            raise ValueError("Require unique context exponents in (0,1]")
        if not math.isfinite(self.shift) or self.shift < 1:
            raise ValueError("PPMI shift must be finite and >=1 (implicit zeros stay zero)")
        if (not self.ranks or len(set(self.ranks)) != len(self.ranks)
                or self.primary_rank not in self.ranks
                or any(type(d) is not int or not 1 <= d <= self.rank_max for d in self.ranks)):
            raise ValueError("Invalid rank grid")
        if (not self.alphas or len(set(self.alphas)) != len(self.alphas)
                or self.primary_alpha not in self.alphas
                or any(not math.isfinite(a) or not 0 <= a <= 1 for a in self.alphas)):
            raise ValueError("Invalid singular-value weighting grid")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("Use float32 or float64")
        for t in (self.rank_rtol, self.residual_tol, self.mode_residual_tol, self.orthogonality_tol):
            if not math.isfinite(t) or not 0 < t < 1:
                raise ValueError("Numerical tolerances must be in (0,1)")

    def scientific_contract(self):
        result = asdict(self)
        for k in ("betas", "ranks", "alphas"):
            result[k] = list(result[k])
        result.update(transform="observed PPMI; natural log; implicit zeros", schema="vector-svd-v1")
        return result
