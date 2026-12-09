# Research review progress

Baseline: `99cc274024f080fc8df26adc52440ce199f21df9`. Branch: `review/2026-11-reassessment`.

## Decisions

- 2026-11-18: preserve the original tracked tree as a byte-preserving ZIP and hash manifest.
- 2026-11-18: no co-authorship statements or co-author commit trailers; retain Remco Havenaar as manuscript author. AI assistance is described factually in methodology.
- 2026-11-18: replace the unreliable prototype runtime with a small audited package for the retained mathematical objects; preserve all original runtime code in the snapshot. The historical M0-M4 API is not retained as a supported API.

## Phases

| Phase | Status | Evidence |
|---|---|---|
| 0 Baseline | complete | baseline_manifest.json, baseline_links.json, archive/2026-11-18/baseline.zip |
| 1 Claims and sources | complete | claims.json (51), sources.json, oeis.json, legacy_knowledge_inventory.json (83) |
| 2 Semantics | complete | docs/semantics.md, revised Paper A |
| 3 Runtime | complete | digit_dynamics package, 119 tests, independent reference checker |
| 4 Mathematics | complete | revised proofs, refutations and open statuses in claim register |
| 5 Experiments | complete | 35 exact results, 18 independent censuses, manifest |
| 6 Documentation | complete | six core pages, index, READMEs, archive and compatibility redirects |
| 7 Manuscripts | complete | two 4-page PDFs, two-pass builds, all eight rendered pages visually checked |
| 8 Final checks | complete | validation.json: clean install, 119 tests, exact byte reproduction, independent evidence, builds and links |

## Completion

All phases are complete. The scientific source tree at `2066ac41678557a863ae5f7f69f2af0a1d070072` was validated from a clean detached worktree in an isolated Python environment. The final local commit adds only completion status and review metadata. See REPORT.md and validation.json.

## Executed checks

- Editable installation via requirements.txt in the clean environment.
- Current suite: 119 passing tests.
- 35 exact domain results and generated tables reproduced byte for byte.
- 18 independently implemented direct censuses reproduced byte for byte.
- Archive: all 243 file hashes verified.
- Repository links, claims, authorship and result/source hashes verified.
- Both 4-page manuscripts rebuilt without unresolved references or overfull boxes.
- All eight rendered pages inspected; PDF/source/table hashes recorded.
- Separate historical cellular-automata quick checker passed.
