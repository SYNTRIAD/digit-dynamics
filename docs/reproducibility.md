# Reproduction

The reviewed runtime requires Python 3.11 or later and uses only the standard library. Tests use the pinned pytest extra. The validated environment and actual checks are in the [review report](../review/REPORT.md).

## Install and test

Create a virtual environment using `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The equivalent editable install is `python -m pip install -e ".[test]"`. The runtime has no NumPy, Numba, GPU or model-service dependency. Legacy M0-M4 imports and command-line switches are not the supported version-3 API; original sources remain in the archive.

## Rebuild exact results

```bash
python scripts/reproduce.py --out repro_out
python scripts/verify_reference.py --out repro_out/direct_verification.json
python scripts/check_repository.py
```

The first command rebuilds all 35 experiment records, algebraic checks, four LaTeX tables and their manifest. Its exact-result and manifest bytes should agree with the checked-in [reviewed output](../data/reviewed/manifest.json) in the validated environment. `run_environment.json` records invocation details and elapsed time separately and is not expected to be byte-identical.

The direct reference command separately enumerates 18 decimal domains with independently implemented string operations and uncached orbit tracing. It compares complete cycle basins with the production weighted results. This includes all 90,000 five-digit starts for the composition counterexample and all 8,991 four-digit non-repdigit starts for persistent-width Kaprekar convergence.

## Experiment coverage

| Maps | Positive digit lengths | Exclusions | Method |
|---|---|---|---|
| `digit_pow4 -> truc_1089` and its reversed order | 3 through 7 | None | Exact first-step partitions. |
| Composite `T -> Q4 -> Q4 -> T`, `K -> swap`, `K -> sort_asc -> T -> K` | 3 through 6 | None | Exact first-step partitions. |
| Natural and fixed-width Kaprekar separately | 3 through 7 | Repdigits | Exact first-step partitions. |
| Reversal, complement and width-two `digit_sum -> reverse` | Two-digit starts | None | Direct enumeration. |

All reviewed basin records are fully classified. Domains are lower-inclusive, upper-exclusive; natural width is the default unless the record specifies fixed width. Every record gives exact integer basin sizes, cycle order, input count, exclusions, policy and hash. Input domains can overlap across experiments and their sizes must not be added as a count of distinct tested integers.

The separate mathematical-check file records formula tests in bases 3, 4, 5, 7, 10, 16 and 36, lengths 5 through 20, and additional nonprimitive examples at lengths 9 through 13. It also records integer feasibility bounds and complete Kaprekar fixed-point searches at decimal lengths 3 through 7. General proofs are in Paper A; these finite checks are not their substitutes.

## Why the reductions are exact

If the first operation depends only on a digit multiset with counts `c_0,...,c_(b-1)`, the number of positive `k`-digit orderings is `(k-1)!*(k-c_0)/product(c_d!)`. One representative determines the first output of the entire pipeline; the exact weight is then assigned to the reached cycle.

For an unpadded trick as first operation, pair digits at opposite positions. Their contribution to `n-reverse(n)` is `(a-z)*(b**(k-1-i)-b**i)`. Convolving these signed differences with their exact multiplicities enumerates every input. The leading digit is nonzero; an odd middle digit supplies its number of choices. The trick output and remaining pipeline depend only on that signed difference. [Paper B](../papers/paper_B.pdf) gives the derivation.

Every histogram is checked to sum to the full input-domain size. Unsupported first operations have no partition shortcut. Unresolved weighted trajectories cause an error; the routine does not infer an attractor or finite convergence time from a limit. Direct tracing separately reports unresolved counts and reasons.

## Hashes and provenance

`manifest.json` binds generated data and tables to source-file SHA-256 hashes. Individual result hashes cover the exact map specification, policy, domain, cycle identities and counts. They exclude derived entropy and dominance floats. File hashes still identify the actual distributed bytes, including those floats. A different logarithm implementation may change a derived floating-point byte and hence a file hash without changing an exact basin count; investigate the structured counts before treating that as a mathematical discrepancy.

The baseline ZIP has a separate [file-by-file manifest](../review/baseline_manifest.json). Original hashes are preserved as historical records rather than made to match new runs. Neither kind of hash proves mathematical correctness or external review.

## Build and inspect papers

Install a LaTeX distribution providing `pdflatex`, AMS packages, `booktabs`, `geometry` and `hyperref`, then run:

```bash
python scripts/build_papers.py
```

The build reads the generated tables, compiles each source twice, and rejects unresolved citations/references and overfull boxes. For visual review, render the PDFs with Poppler's `pdftoppm`; the November revision's pages were inspected after rendering. Different TeX distributions may produce different PDF bytes; the mathematical result files are the reproducibility authority for the tables.
