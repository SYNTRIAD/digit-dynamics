# Reassessment report

Review date: 18 November 2026. Baseline: `99cc274024f080fc8df26adc52440ce199f21df9`. Branch: `review/2026-11-reassessment`.

Status: all nine execution phases completed and validated.

## Outcome and scope

The repository has been rebuilt around explicit digit maps, individually stated mathematical arguments and exact finite-input counts. The original two-paper narrative is replaced by a revised mathematical note and a technical correction/reproduction note. Original file paths for both papers remain in use with explicit version dates. The historical tree is preserved as a 243-file byte-preserving snapshot.

This is a substantive scientific correction, not a typographical refresh. The former five-disjoint-families claim and additive composition lemma are withdrawn. The formula family associated with A393794 remains valid, while its all-length uniqueness conjecture is refuted.

## Retained results and new correction

- Paper A proves the formula family `b*(b+1)*(b**(k-3)-1)` for `b>=3`, `k>=5`, by lifting reverse multiples. It also gives width-dependent reverse-complement counts, the fixed-width digit-sum/reversal result and corrected elementary supporting statements.
- Nonprimitive reverse multiples provide additional trick fixed points at every length from nine onward. In decimal, `108910890` is an additional fixed point beside the formula term `109999890`. This was not identified in the initial diagnosis. The revised proof gives an infinite counterexample construction.
- The full unpadded trick fixed-point set is not classified here. The formula entry is treated as a subfamily. No OEIS mutation was made during this review. Addendum, 9 December 2026: Jingwen Fan independently disproved the conjecture on 29 November 2026 with the same counterexample and family. A correction to A393794 that credits Fan was proposed the same day and is pending as an OEIS draft.
- All four historical target fixed-point counts are reproduced. The first two large-domain counts are 9,658,952 and 9,967,731 out of 9,999,000 starts; the other targets have counts 8,923 and 998,718 out of 999,000. A separate comparison record distinguishes those target basins from the largest cycle basin. The earlier criticism concerned their hash/evidence correspondence and theoretical interpretation; it does not imply those two counts were wrong.
- The natural-width Kaprekar/swap pooled census has eight cycle attractors, with a dominant seven-cycle basin of 841,894 out of 999,000. The earlier endpoint histogram split phases and reported 21 attractors.
- A closed three-state counterexample satisfies the literal composition-lemma hypotheses and refutes its conclusion. Independently enumerated digit pipelines give a second counterexample.

## Claim coverage

The register covers 51 substantive main claims from the manuscripts, central README and methodology narrative. The full 83-statement prototype knowledge inventory is preserved separately, with links to reviewed components. Unadopted assertions remain historical and unverified; none of the old labels is imported as proof.

| Status | Count |
|---|---:|
| checked_finite_domain | 4 |
| conjectured | 1 |
| definition | 1 |
| historical_unverified | 4 |
| proved | 14 |
| refuted | 24 |
| unresolved | 3 |

The `proved` status means a stated mathematical argument in the revised manuscript. It does not mean a proof-assistant run, external peer review or a test-derived proof. Definitions are a separate record type. Original compound claims are split where a valid formula and an invalid interpretation need different dispositions.

## Implementation and evidence

Version 3 replaces the old M0-M4/prototype API with a small standard-library package. Natural and fixed width are explicit, zero is not automatically absorbing, cycle orientation is retained, and unresolved trajectories are counted separately. Product-with-zeros and the legacy nonzero-digit product have separate names. Runtime metadata makes no unverified contractivity or modular claims.

The evidence suite produces 35 fully classified domain results, with exact integer weights and generated manuscript tables. Full original input ranges are covered by justified first-step partitions; the new run is not a GPU re-benchmark. Eighteen independent direct decimal censuses match, including all five-digit inputs for the displayed composition counterexample and all four-digit non-repdigit inputs for fixed-width Kaprekar convergence. The maximum entry distance for the latter is seven.

The public test suite now checks semantic counterexamples, partition coverage, independent cycle enumeration, width persistence, unresolved handling, formula witnesses and complete finite Kaprekar searches. The old 452 passing non-exhaustive tests were not a sufficient correctness criterion: some verified labels rather than assertions. They remain in the archive.

Line endings are fixed to LF for source and generated text so the source-bound manifests survive a clean checkout. Exact result hashes exclude derived floating-point entropy/dominance; complete file hashes still identify their actual bytes.

## Documentation and history

The English README is 498 words. The current technical route consists of semantics, results, reproduction, methodology, corrections and references, plus an index. Historic EN/NL pages are short compatibility redirects, while duplicate code trees, reflections and old papers live in the baseline ZIP. The plan and operational dossier live under `review/`, apart from the main reading route.

The old root data files remain as explicitly labeled historical artifacts for provenance and old links. The separately scoped cellular-automata checker still passes its quick verification. No private AXIOM source or design document has been copied into the public repository.

The manuscript author remains Remco Havenaar. AI use is reported factually in methodology. No co-author trailers have been added to the commits.

## Sources and interpretation

The revised notes cite primary reverse-multiple work (Sloane 2014; Kendrick 2015), established Kaprekar work (Kay and Downes-Ward 2022), Dahl's January 2026 basin study and the August 2026 revision by Chen, Ono, Schwartz and Thakur. The source register gives links and relevance. Unverified Berger1992 and Winter2020 citations were removed without asserting that those works do not exist.

The six named OEIS contributions have separate scope and attribution records. A395029 is approved; A203648 is an annotation with an earlier trefoil interpretation. Some direct OEIS requests returned HTTP 403, so indexed primary material was used and access limits are recorded. The current excerpt for A395933 did not expose its terminal status; its old approved status is reported as historical rather than newly certified.

## Final checks

The committed scientific tree was tested from a clean detached checkout in a newly created Python 3.11 environment. All seven command groups passed: installation, 119 current tests, exact reproduction, independent reference enumeration, repository integrity/link checks, manuscript rebuilds and the separate cellular-automata quick checker.

All generated exact data files, four LaTeX tables and the source-bound manifest match the distributed files byte for byte. The independent reference evidence is also byte-identical. The archive's 243 file hashes, all 35 experiment records, claim labels and the local Markdown links pass their checks.

Both manuscripts are four pages. They compile twice with no unresolved citations/references or overfull boxes. All eight Poppler-rendered pages were inspected for clipping, overlap, missing glyphs and readability. Source/table/PDF hashes identify the reviewed artifacts; metadata lists Remco Havenaar as sole author. No co-author commit trailers are present.

The machine-readable record is [validation.json](validation.json), with its exact source commit, commands, environment, evidence hashes and outcomes. Conventional arguments have not been promoted to external or proof-assistant certification.

## Remaining limits

- The complete fixed-point classification of the unpadded trick map is not supplied.
- Written proofs have not been checked by Lean/Coq or independently peer reviewed in this revision.
- No controlled study of model or orchestration effectiveness was run. Historical speedup and retrospective phase scores are not treated as measured effects.
- Historical GPU throughput, full interaction logs and the old random conjecture-selection experiments were not re-benchmarked or reconstructed.
- Finite basin profiles do not establish asymptotic universality or a generic composition law.
- Targeted source verification does not settle mathematical priority.
- Compatibility for historical scientific reading is preserved through the archive and redirects; the prototype programming API is intentionally superseded by version 3.

## Documentation reduction

The original three documentation trees contained 64 Markdown files and approximately 113,693 words. The current `docs/` reading route contains 22 files including compatibility redirects and approximately 4,060 words, a reduction of 96.4%. The operational plan and review dossier are counted separately. The current English README is 498 words.
