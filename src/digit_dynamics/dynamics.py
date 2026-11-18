"""Exact functional-graph census with explicit unresolved trajectories.

A cache stores only identified cycles and exact distances to them. The budget
means transitions to the FIRST repeat (distance + period), so using a cache
does not change which starts are resolved under a given transition budget.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math

from .operations import DomainEscape


def canonical_cycle(cycle) -> tuple[int, ...]:
    cycle = tuple(cycle)
    if not cycle or len(set(cycle)) != len(cycle):
        raise ValueError("cycle must contain distinct states")
    i = cycle.index(min(cycle))
    return cycle[i:] + cycle[:i]


@dataclass(frozen=True)
class Orbit:
    cycle: tuple[int, ...] | None
    entry_steps: int | None
    transitions: int
    reason: str | None = None


def trace(f, start: int, max_steps: int = 200, max_value: int | None = None,
          *, cache: dict | None = None, cache_ceiling: int = 100_000) -> Orbit:
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise ValueError("start must be a nonnegative integer")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if max_value is not None and (not isinstance(max_value, int) or max_value < 0):
        raise ValueError("max_value must be nonnegative")
    seen = {}
    path = []
    n = start
    cache = {} if cache is None else cache
    for t in range(max_steps + 1):
        if max_value is not None and n > max_value:
            return Orbit(None, None, t, "value_limit")
        if n in seen:
            i = seen[n]
            cyc = canonical_cycle(path[i:])
            for v in path[i:]:
                if v <= cache_ceiling:
                    cache[v] = (cyc, 0)
            distance = 0
            for v in reversed(path[:i]):
                distance += 1
                if v <= cache_ceiling:
                    cache[v] = (cyc, distance)
            return Orbit(cyc, i, t)
        if n in cache:
            cyc, distance = cache[n]
            needed = t + distance + len(cyc)
            if needed > max_steps:
                return Orbit(None, None, max_steps, "iteration_limit")
            for v in reversed(path):
                distance += 1
                if v <= cache_ceiling:
                    cache[v] = (cyc, distance)
            return Orbit(cyc, t + cache[n][1], needed)
        if t == max_steps:
            return Orbit(None, None, t, "iteration_limit")
        seen[n] = t
        path.append(n)
        try:
            n = f(n)
        except DomainEscape:
            return Orbit(None, None, t + 1, "domain_escape")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("map must return nonnegative integers")
    raise AssertionError("unreachable")


def summarize(counts, unresolved, total, *, specification, domain, mode,
              max_steps=200, max_value=None, fixed_points_in_domain=None):
    classified = sum(counts.values())
    if classified + sum(unresolved.values()) != total:
        raise ValueError("classification does not account for every input")
    complete = classified == total
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values()) if complete and total else None
    dominant = max(counts.values(), default=0)
    return {
        "schema_version": "3.0", "map": specification, "domain": domain,
        "mode": mode, "max_steps": max_steps, "max_value": max_value,
        "num_inputs": total, "classified": classified,
        "unresolved": dict(sorted(unresolved.items())), "complete": complete,
        "attractors": [{"cycle": list(cyc), "period": len(cyc), "count": counts[cyc]}
                       for cyc in sorted(counts)],
        "num_attractors": len(counts),
        "fixed_points_in_domain": sorted(fixed_points_in_domain or []),
        "dominant_basin_fraction": dominant / total if complete and total else None,
        "basin_entropy_bits": entropy,
    }


def census(f, starts, *, max_steps=200, max_value=None, domain=None) -> dict:
    counts = Counter()
    unresolved = Counter()
    fixed = set()
    cache = {}
    total = 0
    for n in starts:
        total += 1
        outcome = trace(f, n, max_steps, max_value, cache=cache)
        if outcome.cycle is None:
            unresolved[outcome.reason] += 1
        else:
            counts[outcome.cycle] += 1
            if outcome.cycle == (n,):
                fixed.add(n)
    specification = f.specification() if hasattr(f, "specification") else {"name": "caller_supplied"}
    return summarize(counts, unresolved, total, specification=specification,
                     domain=domain, mode="direct_enumeration", max_steps=max_steps,
                     max_value=max_value, fixed_points_in_domain=fixed)


def result_hash(result: dict) -> str:
    """Hash exact results and policy; exclude platform-dependent derived floats."""
    exact = {k: v for k, v in result.items()
             if k not in {"basin_entropy_bits", "dominant_basin_fraction", "sha256"}}
    return hashlib.sha256(json.dumps(exact, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()

