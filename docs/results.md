# Results and evidence

The revised [Paper A](../papers/paper_A.pdf) supplies mathematical arguments; [Paper B](../papers/paper_B.pdf) is a technical correction and reproduction note. [claims.json](../review/claims.json) records original statements, current status, scope, evidence and disposition. None of the arguments has been checked in a proof assistant or externally peer reviewed as part of this revision.

## Mathematical arguments retained or added

| Result | Scope | Claim IDs |
|---|---|---|
| `b*(b+1)*(b**(k-3)-1)` is fixed under the unpadded trick map. | `b >= 3`, `k >= 5`. | A-TRICK, A-GENERAL |
| If `reverse_b(x) = (b-1)*x`, then `b*x` is trick-fixed. Concatenated reverse-multiple blocks give additional examples at every length from nine onward. | `b >= 3`; no completeness claim. | A-REVERSE-LIFT, A-UNIQUE |
| Natural reverse-complement has `(b-2)*b**(h-1)` positive `2h`-digit fixed points. Fixed width changes the coefficient to `b-1`. | `b >= 3`, `h >= 1`; odd lengths treated separately. | A-SYM, A-ODD |
| Fixed-width digit sum followed by reversal has `b-1` positive fixed points, plus zero. | Width `k >= 1`, `b >= 2`. | M-PROJECTED-COUNT |
| Descending-sort and palindrome counts; complement-multiset identity; corrected repunit, size-bound and descent statements. | Explicit conditions in Paper A; elementary results, no priority claim. | A-SORTCOUNT, A-PALCOUNT, A-MULTISET, A-BOUND, A-DESCENT |

In decimal, `108910890` and the formula term `109999890` are distinct nine-digit trick fixed points. The original all-length uniqueness conjecture, also present in the A393794 comments when consulted, is false. Jingwen Fan independently gave the same counterexample and family on 29 November 2026 (see [references](references.md)). A correction to A393794 is pending as an OEIS draft. The formula entry remains useful as a defined subfamily. The entire fixed-point set has not been classified here.

## Exact finite computations

[experiments.json](../data/reviewed/experiments.json) contains 35 fully classified input-domain results. The largest individual domain has 9,000,000 starts. Exact weighted partitions represent every input with integer multiplicity; these are not sampled estimates or new GPU measurements.

| Natural-width pipeline | Pooled input domain | Largest cycle basin | Attractors |
|---|---|---:|---:|
| `digit_pow4 -> truc_1089` | `1000..9999999` | 9,658,952 / 9,999,000 | 2 |
| `truc_1089 -> digit_pow4` | `1000..9999999` | 9,967,731 / 9,999,000 | 2 |
| `kaprekar_step -> swap_ends` | `1000..999999` | 841,894 / 999,000 | 8 |
| `kaprekar_step -> sort_asc -> truc_1089 -> kaprekar_step` | `1000..999999` | 998,718 / 999,000 | 2 |

The first two historical basin counts are reproduced. The swap pipeline's dominant basin belongs to a seven-cycle; its phases previously appeared as separate attractors. The composition lemma is refuted both by closed three-state maps and by independently enumerated five-digit pipelines.

Complete multiset-image search gives the known positive decimal Kaprekar fixed-point sets `{495}`, `{6174}`, `{}`, `{549945,631764}`, `{}` at lengths 3 through 7. Natural and fixed-width Kaprekar basins differ. Independent direct enumeration establishes the classical fixed-width four-digit result on all 8,991 non-repdigit starts, including maximum entry distance seven.

See [reproduction](reproducibility.md) for exact domains and cross-checks. [Corrections](corrections.md) separates withdrawn statements from the retained results; [references](references.md) identifies related work.
