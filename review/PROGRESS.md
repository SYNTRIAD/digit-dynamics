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
| 1 Claims and sources | in progress | claims.json and sources.json to follow |
| 2 Semantics | pending | |
| 3 Runtime | pending | |
| 4 Mathematics | pending | |
| 5 Experiments | pending | |
| 6 Documentation | pending | |
| 7 Manuscripts | pending | |
| 8 Final checks | pending | |

## Resume

Next: establish the claim register and sources, then implement explicit variable-width and fixed-width semantics with independent tests.
