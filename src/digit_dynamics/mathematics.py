"""Explicit formulas and finite searches; their proofs are in Paper A.

These functions compute objects. They do not infer proof status from tests.
"""
from math import comb
from .operations import DigitMap, digits, from_digits, _integer
from .partitions import _compositions


def trick_family(base: int, length: int) -> int:
    digits(0, base)
    _integer(length, "length")
    if base < 3 or length < 5:
        raise ValueError("family requires base >= 3 and length >= 5")
    return base * (base + 1) * (base ** (length - 3) - 1)


def nonprimitive_fixed_point(base: int, gap: int = 0) -> int:
    digits(0, base)
    _integer(gap, "gap")
    if base < 3 or gap < 0:
        raise ValueError("requires base >= 3 and gap >= 0")
    A = (base - 1) * (base + 1) ** 2
    return base * A * (base ** (gap + 4) + 1)


def armstrong_feasibility_bound(base: int) -> int:
    """Largest k satisfying a necessary size inequality, NOT an existence test."""
    digits(0, base)
    best = 0
    k = 1
    while True:
        possible = k * (base - 1) ** k >= base ** (k - 1)
        if possible:
            best = k
        # Ratio of consecutive feasibility ratios is (k+1)(b-1)/(kb) < 1
        # for k >= b. Once false in that range it stays false.
        elif k >= base:
            return best
        k += 1


def kaprekar_fixed_points(base: int, length: int) -> dict:
    """All positive length-digit fixed points, via complete multiset enumeration.

    K(n) depends only on the multiset. Thus every fixed point is among the
    images of these multisets. Check each candidate against K once more.
    Natural and fixed-length K agree on a single step from length digits.
    """
    digits(0, base)
    _integer(length, "length")
    if length < 1:
        raise ValueError("requires base >= 2 and length >= 1")
    K = DigitMap(("kaprekar_step",), base)
    found = set()
    total = 0
    for counts in _compositions(length, base):
        total += 1
        ds = [d for d, count in enumerate(counts) for _ in range(count)]
        candidate = from_digits(reversed(ds), base) - from_digits(ds, base)
        if base ** (length - 1) <= candidate < base ** length and K(candidate) == candidate:
            found.add(candidate)
    assert total == comb(length + base - 1, length)
    return {"base": base, "digit_length": length, "multisets_checked": total,
            "positive_fixed_points": sorted(found), "method": "complete_multiset_images"}
