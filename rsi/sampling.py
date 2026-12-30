"""Cost-constrained independent Bernoulli designs, with a zero-change control variate."""

import math
import random
from collections.abc import Mapping

SEARCH_REPEATS = 2
SCORES = (0.0, 0.5, 1.0)
MIN_SECOND_MOMENT = 0.01
TARGET_COST_FRACTION = 0.40
OURS_COST_EXPONENT = 0.1


def valid_score(value):
    return type(value) in (int, float) and value in SCORES


def normalize_distribution(values, repeats=SEARCH_REPEATS):
    """Index k is the probability of k successes in the configured number of attempts."""
    if repeats not in (1, 2) or not isinstance(values, list) or len(values) != repeats + 1:
        raise ValueError(f"expected {repeats + 1} success-count probabilities for each task")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in values):
        raise ValueError("probabilities must be numbers in [0,1]")
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-3):
        raise ValueError("probabilities must sum to one")
    return [x / total for x in values]


def second_moment(parent_score, probabilities, repeats=SEARCH_REPEATS):
    """Predicted E[(B-A)^2 | observed A, evidence, edit] for the zero-change estimator."""
    if not valid_score(parent_score):
        raise ValueError("invalid parent score")
    pmf = normalize_distribution(probabilities, repeats)
    if repeats == 1:
        if parent_score not in (0, 1):
            raise ValueError("one attempt requires a binary parent score")
        # For binary rewards the squared difference is exactly the flip indicator.
        return pmf[1 - int(parent_score)]
    return math.fsum(p * (b - parent_score) ** 2 for b, p in zip(SCORES, pmf, strict=True))


def weights(costs: Mapping[str, int], moments: Mapping[str, float], *, alpha=0.5):
    if not 0 <= alpha <= 0.5:
        raise ValueError("cost exponent must be in [0, 0.5]")
    if not costs or costs.keys() != moments.keys():
        raise ValueError("missing cost or second moment")
    if any(type(c) is not int or c <= 0 for c in costs.values()):
        raise ValueError("task costs must be positive integer token counts")
    if any(type(x) not in (float, int) or not 0 <= x <= 1 for x in moments.values()):
        raise ValueError("invalid second moment")
    if alpha == 0.5:  # Preserve the original arithmetic for the legacy no-stop control.
        return {i: math.sqrt(max(moments[i], MIN_SECOND_MOMENT) / costs[i]) for i in sorted(costs)}
    return {
        i: math.sqrt(max(moments[i], MIN_SECOND_MOMENT)) / costs[i] ** alpha for i in sorted(costs)
    }


def design(
    costs: Mapping[str, int],
    moments: Mapping[str, float],
    fraction=TARGET_COST_FRACTION,
    minimum=0.10,
    *,
    alpha=0.5,
):
    if not 0 < minimum <= fraction <= 1:
        raise ValueError("invalid sampling population or bounds")
    w = weights(costs, moments, alpha=alpha)
    target = fraction * sum(costs.values())

    def inclusion(lam, i):
        return min(1.0, max(minimum, lam * w[i]))

    lo, hi = 0.0, 1 / min(w.values())
    for _ in range(80):
        mid = (lo + hi) / 2
        if math.fsum(costs[i] * inclusion(mid, i) for i in w) < target:
            lo = mid
        else:
            hi = mid
    return {i: inclusion(hi, i) for i in w}


def draw(pi, seed):
    rand = random.Random(seed)
    return [i for i in sorted(pi) if rand.random() < pi[i]]


def estimate(before, sampled, pi):
    if before.keys() != pi.keys() or not sampled.keys() <= before.keys():
        raise ValueError("unknown or missing task")
    if not all(valid_score(x) for x in [*before.values(), *sampled.values()]):
        raise ValueError("expected scores in {0, 0.5, 1}")
    if not all(type(p) in (int, float) and 0 < p <= 1 for p in pi.values()):
        raise ValueError("invalid inclusion probability")
    return math.fsum((sampled[i] - before[i]) / pi[i] for i in sorted(sampled))


def should_complete(before, sampled, pi):
    return len(sampled) < len(before) and (not sampled or estimate(before, sampled, pi) > 0)


def improved(before, after):
    return before.keys() == after.keys() and sum(after.values()) > sum(before.values())
