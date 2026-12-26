"""Scientific settings are immutable; execution resources may vary on resume."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CountConfig:
    seed: int = 42
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    min_count: int = 5
    window: int = 5
    max_lag: int = 20

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid split seed")
        if (len(self.fractions) != 3 or any(not math.isfinite(x) or x < 0
                for x in self.fractions) or self.fractions[0] <= 0
                or not math.isclose(sum(self.fractions), 1.0, abs_tol=1e-12)):
            raise ValueError("Invalid train/validation/test fractions")
        for value in (self.min_count, self.window, self.max_lag):
            if type(value) is not int or value < 1:
                raise ValueError("Counts/window parameters must be positive integers")
        if not self.window <= self.max_lag <= 4096:
            raise ValueError("Require window <= max_lag <= 4096")

    def scientific_contract(self):
        return dict(seed=self.seed, fractions=list(self.fractions),
                    min_count=self.min_count, window=self.window,
                    max_lag=self.max_lag, context="forward unit-count; symmetric X=C+C.T",
                    lexical_identity="legacy NFC lowercase lemma/fallback surface",
                    boundary="document; dense original occurrence_id rank",
                    vocabulary="train-only; retain all train types and eligible matrix ids",
                    schema="vector-counts-v1")
