"""Exact first-step partitions; see docs/reproducibility.md for their proofs.

Every input is represented with its exact multiplicity. There is no sampling.
The method is restricted to permutation-invariant digit maps and the unpadded
reverse-difference map, for which the partition equivalence is explicit.
"""
from collections import Counter
from functools import reduce
from math import factorial, prod

from .operations import DigitMap, digits, from_digits, operation
from .dynamics import trace, summarize

MULTISET_FIRST = {"sort_asc", "sort_desc", "digit_sum", "digit_product",
                  "digit_product_nonzero", "digit_gcd", "digit_xor",
                  "digit_pow2", "digit_pow3", "digit_pow4", "digit_pow5",
                  "digit_factorial_sum", "narcissistic_step", "kaprekar_step"}


def _compositions(total, size):
    if size == 1:
        yield (total,)
    else:
        for n in range(total + 1):
            for rest in _compositions(total - n, size - 1):
                yield (n,) + rest


def first_step_histogram(f: DigitMap, k: int, exclude_repdigits=False) -> Counter:
    """Histogram of f(n) on positive k-digit inputs; includes ALL pipeline steps."""
    b = f.base
    if not isinstance(k, int) or k < 1:
        raise ValueError("digit length must be positive")
    if f.width is not None and f.width != k:
        raise ValueError("partition requires fixed width equal to input digit length")
    hist = Counter()
    first = f.steps[0]
    if first in MULTISET_FIRST:
        for counts in _compositions(k, b):
            # All k-digit permutations minus those beginning with zero.
            weight = factorial(k - 1) * (k - counts[0]) // prod(factorial(c) for c in counts)
            if weight == 0 or (exclude_repdigits and k in counts):
                continue
            ds = [d for d, count in enumerate(counts) for _ in range(count)]
            # Put a nonzero digit first to obtain a representative integer.
            j = next(i for i, d in enumerate(ds) if d)
            ds[0], ds[j] = ds[j], ds[0]
            hist[f(from_digits(ds, b))] += weight
    elif first == "truc_1089" and f.width is None:
        differences = Counter({0: 1})
        for i in range(k // 2):
            coefficient = b ** (k - 1 - i) - b ** i
            pairs = Counter(a - z for a in range(1 if i == 0 else 0, b) for z in range(b))
            combined = Counter()
            for value, count in differences.items():
                for delta, multiplicity in pairs.items():
                    combined[value + delta * coefficient] += count * multiplicity
            differences = combined
        middle_choices = (b - 1 if k == 1 else b) if k % 2 else 1
        for difference, weight in differences.items():
            d = abs(difference)
            value = d + from_digits(digits(d, b)[::-1], b)
            for step in f.steps[1:]:
                value = operation(step, value, b, None)
            hist[value] += weight * middle_choices
        if exclude_repdigits:
            hist[f(from_digits([1] * k, b))] -= b - 1
        hist += Counter()  # Remove zero multiplicities.
    else:
        raise ValueError("no proved first-step partition for this pipeline")
    expected = (b - 1) * b ** (k - 1) - ((b - 1) if exclude_repdigits else 0)
    if sum(hist.values()) != expected:
        raise AssertionError("partition weights do not cover the domain")
    return hist


def partition_census(f: DigitMap, k: int, exclude_repdigits=False, max_steps=200):
    """Exact basins; trace f(n) then allow the initial transition in the budget.

    Partitions cannot in general aggregate first-repeat times. They therefore
    refuse incomplete classifications rather than reporting biased budget data.
    No convergence-time statistics are produced by this method.
    """
    hist = first_step_histogram(f, k, exclude_repdigits)
    counts = Counter()
    cache = {}
    for value, weight in hist.items():
        outcome = trace(f, value, max_steps - 1, cache=cache)
        if outcome.cycle is None:
            raise ValueError("partition trajectory unresolved; use direct census or raise budget")
        counts[outcome.cycle] += weight
    lo, hi = f.base ** (k - 1), f.base ** k
    fixed = [cyc[0] for cyc in counts if len(cyc) == 1 and lo <= cyc[0] < hi
             and not (exclude_repdigits and len(set(digits(cyc[0], f.base))) == 1)]
    return summarize(counts, {}, sum(hist.values()), specification=f.specification(),
                     domain={"lower_inclusive": lo, "upper_exclusive": hi,
                             "digit_length": k, "exclude_repdigits": exclude_repdigits},
                     mode="exact_first_step_partition", max_steps=max_steps,
                     fixed_points_in_domain=fixed)
