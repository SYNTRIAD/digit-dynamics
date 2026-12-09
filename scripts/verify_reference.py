"""Independent decimal reference enumeration and small finite-map witnesses.

Only the comparison harness imports the production package. Reference maps
use decimal strings and their own uncached orbit algorithm; no production
digit conversion, tracing, cycle identification or partition logic is reused.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digit_dynamics import DigitMap
from digit_dynamics.partitions import partition_census


def reference_map(steps, width=None):
    def f(n):
        for name in steps:
            s = str(n) if width is None else str(n).zfill(width)
            if name == "reverse":
                n = int(s[::-1])
            elif name == "complement":
                n = int("".join(str(9-int(c)) for c in s))
            elif name == "digit_pow4":
                n = sum(int(c)**4 for c in s)
            elif name == "kaprekar_step":
                n = int("".join(sorted(s, reverse=True))) - int("".join(sorted(s)))
            elif name == "sort_asc":
                n = int("".join(sorted(s)))
            elif name == "swap_ends":
                n = int(s[-1] + s[1:-1] + s[0]) if len(s) > 1 else n
            elif name == "truc_1089":
                d = abs(n-int(s[::-1]))
                t = str(d) if width is None else str(d).zfill(width)
                n = d + int(t[::-1])
            else:
                raise ValueError(name)
        return n
    return f


def reference_counts(f, starts):
    counts = Counter()
    maximum_entry = 0
    for start in starts:
        history = []
        n = start
        for _ in range(201):
            if n in history:
                i = history.index(n)
                cycle = history[i:]
                key = min(tuple(cycle[j:] + cycle[:j]) for j in range(len(cycle)))
                counts[key] += 1
                maximum_entry = max(maximum_entry, i)
                break
            history.append(n)
            n = f(n)
        else:
            raise AssertionError("reference trajectory unresolved")
    return counts, maximum_entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("review/direct_verification.json"))
    args = parser.parse_args()
    checks = []
    steps_list = [("truc_1089", "digit_pow4"), ("digit_pow4", "truc_1089"),
                  ("truc_1089", "digit_pow4", "digit_pow4", "truc_1089"),
                  ("kaprekar_step", "swap_ends"),
                  ("kaprekar_step", "sort_asc", "truc_1089", "kaprekar_step")]
    for steps in steps_list:
        for k in [3, 4, 5]:
            f = reference_map(steps)
            counts, max_entry = reference_counts(f, range(10**(k-1), 10**k))
            r = partition_census(DigitMap(steps), k)
            actual = {tuple(a["cycle"]): a["count"] for a in r["attractors"]}
            assert counts == actual, (steps, k, counts, actual)
            checks.append({"steps": list(steps), "k": k, "inputs": 9*10**(k-1),
                           "match": True, "max_entry_steps": max_entry})
    for width in [None, 3, 4]:
        k = width or 4
        starts = [n for n in range(10**(k-1), 10**k) if len(set(str(n))) > 1]
        counts, max_entry = reference_counts(reference_map(("kaprekar_step",), width), starts)
        r = partition_census(DigitMap(("kaprekar_step",), width=width), k, True)
        assert counts == {tuple(a["cycle"]): a["count"] for a in r["attractors"]}
        if width == 4:
            assert counts == {(6174,): 8991} and max_entry == 7
        checks.append({"steps": ["kaprekar_step"], "width": width, "k": k,
                       "inputs": len(starts), "exclude_repdigits": True,
                       "match": True, "max_entry_steps": max_entry})
    # A counterexample satisfying the literal finite self-map hypotheses.
    f = [0, 0, 1]
    g = [1, 2, 2]
    h = [g[f[n]] for n in range(3)]
    assert reference_counts(lambda n: f[n], range(3))[0] == {(0,): 3}
    assert reference_counts(lambda n: g[n], range(3))[0] == {(2,): 3}
    assert reference_counts(lambda n: h[n], range(3))[0] == {(1,): 2, (2,): 1}
    result = {"reference_method": "independent decimal strings, uncached first-repeat enumeration",
              "checks": checks, "closed_finite_map_counterexample": {"f": f, "g": g, "g_after_f": h},
              "reference_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(checks)} independent direct censuses agree; closed finite-map counterexample verified.")


if __name__ == "__main__":
    main()
