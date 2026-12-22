"""Cost-constrained independent Bernoulli designs, with a zero-change control variate."""

import math
import random
from collections.abc import Mapping


def design(costs: Mapping[str, int], q: Mapping[str, float], fraction=0.40, minimum=0.10):
    if not costs or costs.keys() != q.keys() or not 0 < minimum <= fraction <= 1:
        raise ValueError("invalid sampling population or bounds")
    if any(type(c) is not int or c < 0 for c in costs.values()):
        raise ValueError("costs must be nonnegative integer token counts")
    if any(type(p) not in (float, int) or not 0 <= p <= 1 for p in q.values()):
        raise ValueError("invalid flip probability")
    c = {i: max(1, costs[i]) for i in sorted(costs)}
    w = {i: math.sqrt(max(q[i], 0.01) / c[i]) for i in c}
    target = fraction * sum(c.values())

    def inclusion(lam, i):
        return min(1.0, max(minimum, lam * w[i]))

    lo, hi = 0.0, 1 / min(w.values())
    for _ in range(80):
        mid = (lo + hi) / 2
        if math.fsum(c[i] * inclusion(mid, i) for i in c) < target:
            lo = mid
        else:
            hi = mid
    return {i: inclusion(hi, i) for i in c}


def draw(pi, seed):
    rand = random.Random(seed)
    return [i for i in sorted(pi) if rand.random() < pi[i]]


def estimate(before, sampled, pi):
    if before.keys() != pi.keys() or not sampled.keys() <= before.keys():
        raise ValueError("unknown or missing task")
    if any(x not in (0, 1) for x in [*before.values(), *sampled.values()]):
        raise ValueError("only binary rewards are supported")
    if not all(0 < p <= 1 for p in pi.values()):
        raise ValueError("invalid inclusion probability")
    return math.fsum((sampled[i] - before[i]) / pi[i] for i in sorted(sampled))


def should_complete(before, sampled, pi):
    return len(sampled) < len(before) and (not sampled or estimate(before, sampled, pi) > 0)


def improved(before, after):
    return before.keys() == after.keys() and sum(after.values()) > sum(before.values())
