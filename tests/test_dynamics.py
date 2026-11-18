from collections import Counter
import pytest

from digit_dynamics import DigitMap, canonical_cycle, census, trace, result_hash


def reference_census(f, starts, limit=200):
    """Independent uncached orbit enumeration; no production tracing helpers."""
    out = Counter()
    unresolved = 0
    for start in starts:
        history = []
        n = start
        for t in range(limit + 1):
            if n in history:
                cyc = history[history.index(n):]
                rotations = [tuple(cyc[i:] + cyc[:i]) for i in range(len(cyc))]
                out[min(rotations)] += 1
                break
            if t == limit:
                unresolved += 1
                break
            history.append(n)
            n = f(n)
    return out, unresolved


def test_cycle_rotation_keeps_orientation():
    assert canonical_cycle([5, 1, 3]) == (1, 3, 5)
    assert canonical_cycle([3, 5, 1]) == (1, 3, 5)
    assert canonical_cycle([1, 5, 3]) != (1, 3, 5)


def test_reverse_counts_cycles_once():
    r = census(DigitMap(("reverse",)), range(10, 100))
    assert r["num_attractors"] == 54
    assert len(r["fixed_points_in_domain"]) == 9
    assert sum(a["count"] for a in r["attractors"]) == 90
    assert any(a["cycle"] == [12, 21] and a["count"] == 2 for a in r["attractors"])


def test_zero_not_assumed_absorbing():
    r = trace(DigitMap(("complement",)), 99)
    assert r.cycle == (0, 9)
    assert r.entry_steps == 1
    assert trace(DigitMap(("digit_factorial_sum",)), 0).cycle == (1,)


def test_outside_domain_fixed_points_separate():
    r = census(DigitMap(("digit_sum",)), range(10, 100))
    assert r["fixed_points_in_domain"] == []
    assert len(r["attractors"]) == 9


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 5, 15])
def test_cache_matches_first_repeat_budget(limit):
    f = lambda n: [1, 2, 0, 2, 3, 4][n]
    expected, unresolved = reference_census(f, range(6), limit)
    got = census(f, range(6), max_steps=limit)
    assert {tuple(a["cycle"]): a["count"] for a in got["attractors"]} == expected
    assert sum(got["unresolved"].values()) == unresolved
    backwards = census(f, reversed(range(6)), max_steps=limit)
    assert backwards["attractors"] == got["attractors"]


def test_unresolved_is_not_an_attractor():
    r = census(lambda n: n + 1, range(3), max_steps=4)
    assert r["unresolved"] == {"iteration_limit": 3}
    assert r["num_attractors"] == 0
    assert r["basin_entropy_bits"] is None
    assert r["dominant_basin_fraction"] is None


def test_value_limit_and_domain_escape():
    assert trace(lambda n: n * 10, 1, max_value=500).reason == "value_limit"
    r = census(DigitMap(("digit_pow4",), width=2), [99])
    assert r["unresolved"] == {"domain_escape": 1}


def test_hash_covers_exact_policy_not_derived_floats():
    r = census(DigitMap(("reverse",)), range(10, 100), domain={"range": [10, 100]})
    h = result_hash(r)
    assert result_hash(dict(r, basin_entropy_bits=0)) == h
    assert result_hash(dict(r, max_steps=201)) != h
    assert result_hash(dict(r, num_inputs=91)) != h


@pytest.mark.parametrize("steps", [("kaprekar_step",), ("truc_1089",),
                                  ("digit_pow2",), ("complement",),
                                  ("kaprekar_step", "swap_ends")])
def test_census_matches_independent_graph_enumeration(steps):
    f = DigitMap(steps)
    expected, unresolved = reference_census(f, range(100, 1000))
    r = census(f, range(100, 1000))
    assert {tuple(a["cycle"]): a["count"] for a in r["attractors"]} == expected
    assert sum(r["unresolved"].values()) == unresolved

