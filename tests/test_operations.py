import math
import pytest

from digit_dynamics import DigitMap, DomainEscape, digits, from_digits, OPERATIONS


@pytest.mark.parametrize("base", [2, 3, 5, 10, 16, 36])
def test_conversion_against_positional_arithmetic(base):
    for n in [0, 1, base - 1, base, base**3 + 2, 98765]:
        ds = digits(n, base)
        assert sum(d * base**i for i, d in enumerate(reversed(ds))) == n
        assert from_digits(ds, base) == n
        assert digits(n, base, len(ds) + 2) == (0, 0) + ds


@pytest.mark.parametrize("n,base,width", [(-1, 10, None), (1, 1, None),
                                        (True, 10, None), (1, 10, 0), (1, 10, -1)])
def test_invalid_digit_inputs(n, base, width):
    with pytest.raises(ValueError):
        digits(n, base, width)


def test_fixed_width_not_integer_padding():
    variable = DigitMap(("digit_sum", "reverse"))
    fixed = DigitMap(("digit_sum", "reverse"), width=2)
    assert variable(10) == 1
    assert fixed(10) == 10
    with pytest.raises(DomainEscape):
        DigitMap(("add_reverse",), width=2)(99)
    with pytest.raises(DomainEscape):
        fixed(100)


def test_kaprekar_width_survives_next_call():
    variable = DigitMap(("kaprekar_step",))
    fixed = DigitMap(("kaprekar_step",), width=4)
    assert variable(2111) == fixed(2111) == 999
    assert variable(999) == 0
    assert fixed(999) == 8991


def test_product_zero_policy_explicit():
    assert DigitMap(("digit_product",))(102) == 0
    assert DigitMap(("digit_product_nonzero",))(102) == 2
    assert DigitMap(("digit_product_nonzero",))(0) == 1
    assert DigitMap(("digit_product",), width=3)(12) == 0


@pytest.mark.parametrize("name,n,expected", [
    ("reverse", 1200, 21), ("complement", 0, 9),
    ("sort_asc", 3021, 123), ("sort_desc", 3021, 3210),
    ("rotate_left", 120, 201), ("rotate_right", 120, 12),
    ("swap_ends", 1234, 4231), ("digit_sum", 990, 18),
    ("digit_gcd", 240, 2), ("digit_xor", 123, 0),
    ("digit_pow2", 19, 82), ("digit_pow3", 153, 153),
    ("digit_pow4", 1634, 1634), ("digit_pow5", 4150, 4150),
    ("digit_factorial_sum", 0, 1), ("narcissistic_step", 9474, 9474),
    ("kaprekar_step", 6174, 6174), ("truc_1089", 10890, 10890),
    ("add_reverse", 12, 33), ("sub_reverse", 12, 9), ("collatz_step", 7, 22),
])
def test_operation_reference_cases(name, n, expected):
    assert DigitMap((name,))(n) == expected


def test_pipeline_rejects_unsupported_or_empty_names():
    for steps in [(), ("unknown",), ("digit_pow9",)]:
        with pytest.raises(ValueError):
            DigitMap(steps)
    assert DigitMap.parse(" digit_sum |> reverse ").steps == ("digit_sum", "reverse")

