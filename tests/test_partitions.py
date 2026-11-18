from collections import Counter
import pytest

from digit_dynamics import DigitMap, census
from digit_dynamics.partitions import first_step_histogram, partition_census


@pytest.mark.parametrize("base,k", [(2, 4), (3, 3), (5, 3), (10, 3), (10, 4)])
@pytest.mark.parametrize("steps", [("digit_pow4", "truc_1089"),
                                  ("truc_1089", "digit_pow4"),
                                  ("kaprekar_step", "swap_ends")])
@pytest.mark.parametrize("exclude", [False, True])
def test_weighted_partition_matches_every_start(base, k, steps, exclude):
    f = DigitMap(steps, base)
    def rep(n):
        ds = []
        while n:
            n, d = divmod(n, base)
            ds.append(d)
        return len(set(ds)) == 1
    starts = [n for n in range(base**(k-1), base**k) if not (exclude and rep(n))]
    assert first_step_histogram(f, k, exclude) == Counter(f(n) for n in starts)


@pytest.mark.parametrize("steps,width", [(('digit_pow4', 'truc_1089'), None),
                                        (('truc_1089', 'digit_pow4'), None),
                                        (('kaprekar_step',), None),
                                        (('kaprekar_step',), 4)])
def test_partition_basins_match_direct_census(steps, width):
    f = DigitMap(steps, width=width)
    weighted = partition_census(f, 4)
    direct = census(f, range(1000, 10000))
    assert weighted['attractors'] == direct['attractors']
    assert weighted['fixed_points_in_domain'] == direct['fixed_points_in_domain']
    assert weighted['basin_entropy_bits'] == direct['basin_entropy_bits']


def test_partition_does_not_invent_a_reduction():
    with pytest.raises(ValueError, match='no proved'):
        first_step_histogram(DigitMap(('reverse',)), 3)
    with pytest.raises(ValueError, match='unresolved'):
        partition_census(DigitMap(('digit_pow2',)), 3, max_steps=1)

