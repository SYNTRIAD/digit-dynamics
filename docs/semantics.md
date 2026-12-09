# Semantics

Every current result specifies the map, base, input measure and width convention. The supported implementation is semantics version 3.0; the archived prototypes used different and sometimes inconsistent conventions.

## Integer and string models

Natural-width maps read the shortest base-`b` representation at **every operation**. Zero has the representation `[0]`. Leading zeros disappear when digits become an integer. Thus reversal sends `1200` to `21`, and natural complement sends `0` to `b-1`. No general absorbing-zero convention applies.

Fixed-width maps render every operation input using exactly `width` digits. The state space is `0 <= n < b**width`. Width is a property of the map, retained on its next call; it is not an attribute of the resulting integer. Outputs outside that space raise `DomainEscape`. There is no implicit truncation or reduction modulo a power of the base.

```python
from digit_dynamics import DigitMap

natural = DigitMap(("digit_sum", "reverse"))
fixed = DigitMap(("digit_sum", "reverse"), width=2)
assert natural(10) == 1
assert fixed(10) == 10

K = DigitMap(("kaprekar_step",))
K4 = DigitMap(("kaprekar_step",), width=4)
assert K(2111) == K4(2111) == 999
assert K(999) == 0
assert K4(999) == 8991
```

The positive `k`-digit input set is `[b**(k-1), b**k)`. It is a starting domain, not necessarily a forward-invariant state space. A reachable fixed point may lie outside it. The result field `fixed_points_in_domain` distinguishes those cases from all reachable attractors.

## Operations and composition

`DigitMap` applies its tuple of operation names from left to right. `DigitMap.parse` accepts the same order with `|>` separators. Bases are integers at least two; inputs are nonnegative integers. Negative inputs and booleans are rejected.

| Operation | Definition |
|---|---|
| `reverse`, `rotate_left`, `rotate_right`, `swap_ends` | Rearrange the represented digits, then interpret as an integer. |
| `sort_asc`, `sort_desc` | Sort the represented digits; these are generally many-to-one maps. |
| `complement` | Replace each digit `d` by `b-1-d`. |
| `digit_sum` | Sum the represented digits. |
| `digit_product` | Product of all represented digits, including zeros. |
| `digit_product_nonzero` | Historical nonzero-digit product; the empty product is one, including for input zero. |
| `digit_gcd`, `digit_xor` | GCD or bitwise XOR of the digits; an all-zero GCD is zero. |
| `digit_pow2` through `digit_pow5` | Sum the indicated powers of each represented digit. |
| `digit_factorial_sum` | Sum digit factorials; `0! = 1`. |
| `narcissistic_step` | Sum digit powers with exponent equal to represented length, including a specified fixed width. |
| `kaprekar_step` | Descending-sorted integer minus ascending-sorted integer. |
| `truc_1089` | `d + reverse(d)`, where `d = abs(n - reverse(n))`; both reversals follow the selected width convention. A393794 uses natural width. |
| `add_reverse`, `sub_reverse` | `n + reverse(n)` or `abs(n - reverse(n))`. |
| `collatz_step` | `n//2` for even `n`, otherwise `3*n+1`; independent of base. |

Natural-width `digit_product` now has its conventional zero behavior; the original zero-skipping behavior has an explicit name. Version 3 does not carry forward the prototype's unsupported contractivity and modular-invariance labels. Its complete historical API is archived rather than silently emulated.

## Orbits and statistics

A periodic orbit is identified by cyclic rotation, placing its smallest member first while preserving transition order. A fixed point is a cycle of period one. One cycle contributes one basin even if different starts first repeat at different phases.

`trace` returns the cycle, entry distance and first-repeat transition count. Its budget counts transitions to the first repeated state: entry distance plus period. A resolved cache preserves that criterion. Domain escapes, a supplied value limit and iteration limits produce explicit unresolved outcomes. A census does not report complete dominance or entropy when any input remains unresolved.

For completely classified, uniformly weighted distinct starts, the dominant basin fraction is the largest cycle basin divided by the number of starts. Basin entropy is the Shannon entropy of those cycle weights in bits. The canonical experiments use distinct input integers. Weighted reductions report basin counts, not convergence-time estimates.

See [Paper A](../papers/paper_A.pdf) for the mathematical arguments and [Paper B](../papers/paper_B.pdf) for basin definitions and partition proofs.
