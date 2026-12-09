# Corrections to the original release

Date: 18 November 2026. The original files are preserved byte for byte in the [baseline snapshot](../archive/2026-11-18/README.md). Revised manuscripts retain the public `papers/paper_A` and `papers/paper_B` paths, carry a new date and title, and state their corrected scope.

## Mathematical corrections

| Original statement | Disposition and evidence |
|---|---|
| Four or five pairwise disjoint infinite families. | Withdrawn. `81` belongs to reverse-complement and descending-sort sets; `11` to palindrome and descending-sort sets. The listed `1089*m`, `m=1..9`, set is finite. |
| Complement-invariant multiset implies the stated sorting/complement fixed point. | Withdrawn. `1089 -> 8910 -> 9810` under complement then descending sort. |
| The formula term is the unique trick fixed point of every length. | Refuted. Both `108910890` and `109999890` are nine-digit fixed points. Paper A constructs distinct examples at every length from nine onward in all bases `b >= 3`. |
| Formula-family separation follows because its multiset is never complement-closed. | Proof corrected. `109890` has a complement-closed multiset; first/last digit constraints establish the relevant literal separation. |
| The A001232 connection uses `n_k=10*u_(k-4)`. | Corrected to `n_k=10*u_(k-3)`, with `u_m=11*(10**m-1)`, `m>=2`. |
| Repunits excluded for every base at least three. | Corrected: base-three repunits are fixed; exclusion holds for bases at least four. |
| The Armstrong feasibility bound is an attained maximum. | Corrected to a necessary bound. Its value 60 in base ten does not establish a 60-digit solution. The separate README logarithmic bound was invalid and is removed. |
| Nonincrease of digit sum guarantees periodicity without further conditions. | Corrected: periodicity needs a finite invariant state space or another boundedness argument. Global component inequalities also need a common invariant space. |
| Any expansive component rules out a nonincreasing composite. | Withdrawn: fixed-width complement composed with itself is identity. |
| The additive escape-fraction composition lemma. | Withdrawn. The revised note supplies a closed three-state counterexample and exact digit-pipeline counts. |
| Digit powers are digit-sum-contractive and have one basin. | Withdrawn. `digit_pow4(2)=16` increases digit sum; digit squares have a nontrivial cycle in addition to fixed point one. |
| Generic sublinear growth, universal entropy dichotomy and supporting model endorsements. | Removed from current findings. Definitions or evidence did not support these claims. |

## Computational and reporting corrections

Natural width and fixed width are now separate maps. In particular, the classical Kaprekar convergence claim uses persistent width four. The old implementation converted padded digits back to integers and then forgot that width.

Cycle phases are consolidated into one basin while preserving the cycle's transition order. On reversal of two-digit starts, 54 attractors replace the old reported 90. For the pooled Kaprekar/swap data, eight cycle attractors replace 21 reported endpoints. Reaching zero is no longer treated as universal proof of a fixed point. Unresolved trajectories are not attractors.

The two large historical trick/power basin counts are reproduced. Their former appendix hashes instead pointed to smaller-domain records. Reviewed tables are generated from the same JSON as the result manifest. The old source, data, hashes and audits remain in the snapshot; they have not been rewritten to appear consistent retrospectively.

The aggregate assurance of nine proved theorems and twelve formal proofs is retired. Current claims name their proof or finite check individually. Some original tests checked the presence of labels rather than the mathematical assertion; the replacement suite tests concrete semantics and independent reference cases.

## OEIS and scope

[A393794](https://oeis.org/A393794) records the formula family. Its published version, checked on 9 December 2026, still contains the refuted uniqueness conjecture and the original name "Fixed points of the 1089-trick map". A correction is pending as an OEIS draft: on 29 November 2026 the name was changed to the formula `a(n) = 110*(10^(n+1) - 1)`, the first comment was restricted to the exhaustively verified range `n = 1..4`, and the counterexample `108910890` was added as an example. The draft has not yet been approved. The revised manuscript makes clear that the formula is a subfamily rather than a complete enumeration.

Jingwen Fan independently disproved the uniqueness conjecture on 29 November 2026, with the same counterexample `108910890` and the same infinite family: `10890*(10^(n-1) + 1)` equals this repository's `M_(10,n-5)`. Fan also proves that `10*k` is a fixed point for every `k` in A001232 and reports an exhaustive search up to `10**9 - 1` and a Lean 4 formalization ([GitHub](https://github.com/study8677/obscure-conjectures/tree/main/oeis-a393794-1089-fixed-points), [Zenodo DOI 10.5281/zenodo.24647793](https://doi.org/10.5281/zenodo.24647793)). The correction in this repository dates from 18 November 2026 and was made independently. That earlier date is not a priority claim: the disproof already follows from the cross-reference to A001232 in the original entry. The OEIS draft credits Fan.

[A395029](https://oeis.org/A395029) is approved, correcting the old in-review status. A203648 is an annotation of an existing entry with an earlier trefoil-coloring observation. The [contribution register](../review/oeis.json) separates the direct digit result from later knot and graph work and records source-access limitations. No claim is made that all these entries validate the same research method.

Detailed original statements and dispositions are in [claims.json](../review/claims.json). The complete [83-statement prototype knowledge inventory](../review/legacy_knowledge_inventory.json) links reviewed components to current claims. Other statements remain historical and unverified; the inventory does not serve as a proof source.
