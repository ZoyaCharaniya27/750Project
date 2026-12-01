"""Bootstrap confidence intervals and a paired McNemar test (stdlib only)."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple


def bootstrap_ci(values: Sequence[float], resamples: int = 1000,
                 confidence: float = 0.95, seed: int = 1234) -> Tuple[float, float, float]:
    vals = [float(v) for v in values if v is not None and v == v]
    n = len(vals)
    if n == 0:
        nan = float("nan")
        return nan, nan, nan
    mean = sum(vals) / n
    if n == 1:
        return mean, vals[0], vals[0]
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = max(0, min(int((1 - confidence) / 2 * resamples), resamples - 1))
    hi = max(0, min(int((1 + confidence) / 2 * resamples) - 1, resamples - 1))
    return mean, means[lo], means[hi]


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Tuple[int, int, Optional[float]]:
    if len(correct_a) != len(correct_b):
        raise ValueError("paired inputs must be the same length")
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if (not a) and bb)
    n = b + c
    if n == 0:
        return b, c, None
    stat = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(stat / 2.0)) if stat > 0 else 1.0
    return b, c, p
