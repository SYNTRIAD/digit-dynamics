# Digit dynamics

Digit dynamics studies fixed points and periodic orbits of maps built from operations on integer digits. This repository contains explicit mathematical definitions, research notes, a small Python implementation, and reproducible finite-domain counts. It began as AI-assisted exploratory research and subsequently provided a starting point for the broader AXIOM work.

The November 2026 reassessment replaces the original proof-status labels and five-disjoint-families presentation with individually documented arguments, corrections, and exact computations. Original material remains available in a [byte-preserving historical snapshot](archive/2026-11-18/README.md).

## Results and corrections

- For the **unpadded** base-`b` trick map, `b*(b+1)*(b**(k-3)-1)` is a fixed point for `b >= 3`, `k >= 5`. The decimal formula is associated with [OEIS A393794](https://oeis.org/A393794).
- Reverse multiples produce additional fixed points. The former uniqueness conjecture is false: both `108910890` and `109999890` are nine-digit fixed points. The revised proof constructs distinct examples at every length from nine onward. Jingwen Fan independently published the same disproof ([doi:10.5281/zenodo.24647793](https://doi.org/10.5281/zenodo.24647793)). A correction to A393794 is pending as an OEIS draft.
- Fixed-width strings and natural-width integers give different dynamics. The implementation and proofs specify the convention for each result.
- Exact weighted partitions reproduce finite-domain basin counts, including the original two large fixed-point basins over `1000..9999999`. Cycle identities and entropy have been corrected. An independent direct enumerator checks smaller domains.

See [results](docs/results.md), [corrections](docs/corrections.md), and the [claim register](review/claims.json) for precise status and scope. The full fixed-point classification of the unpadded trick map has not been established here.

## Run the computations

Requires Python 3.11 or later. The library uses only the standard library; the test extra installs pytest. Run in a virtual environment from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce.py --out repro_out
python scripts/verify_reference.py
```

The reproducibility command rebuilds all 35 reviewed domain results and the manuscript tables. These are exact counts using proved input partitions, rather than a new GPU benchmark. [Reproduction instructions](docs/reproducibility.md) explain domain coverage, the independent checks, hashes, and manuscript builds.

```python
from digit_dynamics import DigitMap, trace

T = DigitMap(("truc_1089",))
assert T(108910890) == 108910890
assert trace(DigitMap(("complement",)), 99).cycle == (0, 9)
```

## Papers and documentation

- [Paper A](papers/paper_A.pdf): *Fixed Points of Digit Maps: Explicit Width Conventions and Reverse-Multiple Families* ([source](papers/paper_A.tex)).
- [Paper B](papers/paper_B.pdf): *Attractor Basins of Digit Pipelines: Corrected Definitions and Exact Finite-Domain Counts*, a technical correction and reproduction note ([source](papers/paper_B.tex)).
- [Documentation](docs/README.md): semantics, results, reproduction, methodology, and references.
- [Architecture](ARCHITECTURE.md), [review report](review/REPORT.md), and [historical archive](archive/2026-11-18/README.md).
- [Nederlandse introductie](README-NL.md).

## Related OEIS contributions

A393794 is the direct digit-dynamics connection. Later work includes the knot-coloring entries [A394222](https://oeis.org/A394222) and [A394223](https://oeis.org/A394223), an annotation of [A203648](https://oeis.org/A203648), and graph-based entries [A395933](https://oeis.org/A395933) and [A395029](https://oeis.org/A395029). A395029 is approved, correcting the old README. These contributions have different scopes and histories; the [dated contribution register](review/oeis.json) records them. OEIS acceptance does not establish the papers' other claims or a comparative effectiveness gain from the research method.

## Citation and license

Cite the specific revised note and repository commit used. Manuscript author: Remco Havenaar. AI assistance is described factually in [methodology](docs/methodology.md). The notes provide mathematical arguments and computational checks; no proof-assistant certification or external peer-review outcome is claimed.

MIT license; see [LICENSE](LICENSE).
