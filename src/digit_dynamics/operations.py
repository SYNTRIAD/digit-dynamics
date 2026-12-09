"""Nonnegative integer digit maps, with optional explicit fixed width.

Variable width is recomputed at EVERY operation. Fixed width renders EVERY
operation input in that width and rejects outputs outside [0, base**width).
No operation silently truncates, wraps, pads an integer persistently, or
asserts a digit-sum/monotonicity property.
"""
from dataclasses import dataclass
from functools import reduce
from math import factorial, gcd, prod
from operator import xor

SEMANTICS_VERSION = "3.0"
OPERATIONS = (
    "reverse", "sort_asc", "sort_desc", "rotate_left", "rotate_right",
    "swap_ends", "digit_sum", "digit_product", "digit_product_nonzero",
    "digit_gcd", "digit_xor", "digit_pow2", "digit_pow3", "digit_pow4",
    "digit_pow5", "digit_factorial_sum", "narcissistic_step", "complement",
    "kaprekar_step", "truc_1089", "add_reverse", "sub_reverse", "collatz_step",
)


class DomainEscape(ValueError):
    """An explicitly fixed-width computation leaves its state space."""


def _integer(n: int, name: str = "n") -> None:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def digits(n: int, base: int = 10, width: int | None = None) -> tuple[int, ...]:
    _integer(n)
    _integer(base, "base")
    if base < 2:
        raise ValueError("base must be at least 2")
    if width is not None:
        _integer(width, "width")
        if width < 1:
            raise ValueError("width must be positive")
        if n >= base ** width:
            raise DomainEscape(f"{n} does not fit width {width} in base {base}")
    ds = []
    while n:
        n, d = divmod(n, base)
        ds.append(d)
    ds = list(reversed(ds or [0]))
    if width is not None:
        ds = [0] * (width - len(ds)) + ds
    return tuple(ds)


def from_digits(ds, base: int = 10) -> int:
    _integer(base, "base")
    if base < 2:
        raise ValueError("base must be at least 2")
    n = 0
    for d in ds:
        _integer(d, "digit")
        if d >= base:
            raise ValueError(f"digit {d} is invalid in base {base}")
        n = base * n + d
    return n


def operation(name: str, n: int, base: int, width: int | None) -> int:
    ds = digits(n, base, width)
    build = lambda x: from_digits(x, base)
    rev = lambda x: from_digits(digits(x, base, width)[::-1], base)
    if name == "reverse":
        out = build(ds[::-1])
    elif name == "sort_asc":
        out = build(sorted(ds))
    elif name == "sort_desc":
        out = build(sorted(ds, reverse=True))
    elif name == "rotate_left":
        out = build(ds[1:] + ds[:1])
    elif name == "rotate_right":
        out = build(ds[-1:] + ds[:-1])
    elif name == "swap_ends":
        out = build((ds[-1],) + ds[1:-1] + (ds[0],)) if len(ds) > 1 else n
    elif name == "digit_sum":
        out = sum(ds)
    elif name == "digit_product":
        out = prod(ds)
    elif name == "digit_product_nonzero":
        out = prod(d for d in ds if d)
    elif name == "digit_gcd":
        out = reduce(gcd, ds, 0)
    elif name == "digit_xor":
        out = reduce(xor, ds, 0)
    elif name.startswith("digit_pow"):
        out = sum(d ** int(name[-1]) for d in ds)
    elif name == "digit_factorial_sum":
        out = sum(factorial(d) for d in ds)
    elif name == "narcissistic_step":
        out = sum(d ** len(ds) for d in ds)
    elif name == "complement":
        out = build(base - 1 - d for d in ds)
    elif name == "kaprekar_step":
        out = build(sorted(ds, reverse=True)) - build(sorted(ds))
    elif name == "truc_1089":
        diff = abs(n - build(ds[::-1]))
        out = diff + rev(diff)
    elif name == "add_reverse":
        out = n + build(ds[::-1])
    elif name == "sub_reverse":
        out = abs(n - build(ds[::-1]))
    elif name == "collatz_step":
        out = n // 2 if n % 2 == 0 else 3 * n + 1
    else:
        raise ValueError(f"unknown operation {name!r}")
    if width is not None and out >= base ** width:
        raise DomainEscape(f"{name} output {out} leaves width {width} in base {base}")
    return out


@dataclass(frozen=True)
class DigitMap:
    steps: tuple[str, ...]
    base: int = 10
    width: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps or any(s not in OPERATIONS for s in self.steps):
            raise ValueError("steps must be a nonempty tuple of registered operation names")
        digits(0, self.base, self.width)

    @classmethod
    def parse(cls, text: str, base: int = 10, width: int | None = None):
        return cls(tuple(s.strip() for s in text.split("|>")), base, width)

    def __call__(self, n: int) -> int:
        for step in self.steps:
            n = operation(step, n, self.base, self.width)
        return n

    def specification(self) -> dict:
        return {"semantics_version": SEMANTICS_VERSION, "steps": list(self.steps),
                "base": self.base, "width": self.width,
                "width_policy": "reject_escape" if self.width else "variable"}

