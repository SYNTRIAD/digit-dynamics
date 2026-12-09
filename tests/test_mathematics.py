from math import comb
import pytest
from digit_dynamics import DigitMap, digits


@pytest.mark.parametrize('base', [3, 4, 5, 7, 10, 16])
def test_reverse_complement_count_and_width_difference(base):
    for half in [1, 2]:
        lo, hi = base**(2*half-1), base**(2*half)
        f = DigitMap(('complement', 'reverse'), base)
        fixed = DigitMap(('complement', 'reverse'), base, 2*half)
        assert sum(f(n) == n for n in range(lo, hi)) == (base-2)*base**(half-1)
        assert sum(fixed(n) == n for n in range(lo, hi)) == (base-1)*base**(half-1)


@pytest.mark.parametrize('base', [3, 4, 5, 7, 10, 16, 36])
def test_generalized_family_and_nonuniqueness(base):
    f = DigitMap(('truc_1089',), base)
    for k in range(5, 21):
        n = base*(base+1)*(base**(k-3)-1)
        assert len(digits(n, base)) == k
        assert f(n) == n
    A = (base-1)*(base+1)**2
    for gap in range(5):
        x = A*(base**(gap+4)+1)
        assert DigitMap(('reverse',), base)(x) == (base-1)*x
        n = base*x
        primitive = base*(base+1)*(base**(gap+6)-1)
        assert n != primitive
        assert len(digits(n, base)) == gap+9
        assert f(n) == n


@pytest.mark.parametrize('base,k', [(3, 3), (5, 3), (10, 2), (10, 3), (10, 4)])
def test_projection_fixed_point_set(base, k):
    f = DigitMap(('digit_sum', 'reverse'), base, k)
    assert [n for n in range(1, base**k) if f(n) == n] == [d*base**(k-1) for d in range(1, base)]


def test_refuted_historical_claims_have_actual_witnesses():
    rc = DigitMap(('complement', 'reverse'))
    assert rc(81) == DigitMap(('sort_desc',))(81) == 81
    assert DigitMap(('reverse',))(11) == 11 and 11 % 9 != 0
    assert DigitMap(('complement', 'reverse'), 3)(13) == 13
    assert DigitMap(('complement', 'sort_desc'))(1089) == 9810
    ds = DigitMap(('digit_sum',))
    assert ds(10**20+1) == ds(ds(10**20+1)) == 2
    assert ds(DigitMap(('digit_pow4',))(2)) > ds(2)


@pytest.mark.parametrize('base,k', [(2, 1), (10, 1), (3, 2), (5, 3), (10, 2), (10, 3)])
def test_elementary_counts(base, k):
    lo, hi = base**(k-1), base**k
    assert sum(DigitMap(('sort_desc',), base)(n) == n for n in range(lo, hi)) == comb(k+base-1, k)-1
    assert sum(DigitMap(('reverse',), base)(n) == n for n in range(lo, hi)) == (base-1)*base**((k-1)//2)


def test_bound_does_not_assert_existence():
    from digit_dynamics.mathematics import armstrong_feasibility_bound
    assert armstrong_feasibility_bound(10) == 60
    assert armstrong_feasibility_bound(2) == 2
    assert all(DigitMap(('narcissistic_step',), 2)(n) != n for n in [2, 3])
    n = 4338281769391370
    assert DigitMap(('narcissistic_step',))(n) == n


def test_kaprekar_complete_multiset_images():
    from digit_dynamics.mathematics import kaprekar_fixed_points
    expected = {3: [495], 4: [6174], 5: [], 6: [549945, 631764], 7: []}
    for k, fixed in expected.items():
        assert kaprekar_fixed_points(10, k)['positive_fixed_points'] == fixed


@pytest.mark.parametrize('base', [True, 1, 2.5])
def test_formula_helpers_reject_invalid_base(base):
    from digit_dynamics.mathematics import armstrong_feasibility_bound, trick_family
    with pytest.raises(ValueError):
        armstrong_feasibility_bound(base)
    with pytest.raises(ValueError):
        trick_family(base, 5)
