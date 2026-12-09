"""Audited digit-operation semantics. See docs/semantics.md."""

from .operations import DigitMap, DomainEscape, digits, from_digits, OPERATIONS
from .dynamics import census, trace, canonical_cycle, result_hash

__version__ = "3.0.0"
__all__ = ["DigitMap", "DomainEscape", "digits", "from_digits", "OPERATIONS",
           "census", "trace", "canonical_cycle", "result_hash"]

