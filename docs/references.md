# References and related work

Sources were checked on 18 November 2026. [sources.json](../review/sources.json) records bibliographic details, relevance and access limitations. This is targeted verification, not an exhaustive priority search.

- N. J. A. Sloane, [2178 And All That](https://arxiv.org/abs/1307.0453), *Fibonacci Quarterly* 52 (2014), 99-120: reverse multiples, Young graphs and counting methods.
- L. H. Kendrick, [Young Graphs: 1089 et al.](https://cs.uwaterloo.ca/journals/JIS/VOL18/Kendrick/ken1.html), *Journal of Integer Sequences* 18 (2015), Article 15.9.7: established reverse-multiple structure. The revised construction uses that established mathematical setting.
- Anthony Kay and Katrina Downes-Ward, [Fixed Points and Cycles of the Kaprekar Transformation: 1. Odd Bases](https://cs.uwaterloo.ca/journals/JIS/VOL25/Kay/kay5.html), *Journal of Integer Sequences* 25 (2022), Article 22.6.7.
- Christoph D. Dahl, [Coarse-Grained Drift Fields and Attractor-Basin Entropy in Kaprekar's Routine](https://www.mdpi.com/1099-4300/28/1/92), *Entropy* 28 (2026), Article 92, published 12 January 2026: fixed-width basin analysis at lengths three through six, relevant to the revised empirical note.
- Jingwen Fan, [Disproof of the 1089-trick fixed-point uniqueness conjecture](https://github.com/study8677/obscure-conjectures/tree/main/oeis-a393794-1089-fixed-points), November 2026, archived as [doi:10.5281/zenodo.24647793](https://doi.org/10.5281/zenodo.24647793): an independent disproof of the A393794 uniqueness conjecture with an exhaustive search and a Lean 4 proof. It was not available for the 18 November review and was added on 9 December 2026.
- Evan Chen, Ken Ono, Richard E. Schwartz and Dinesh S. Thakur, [Four-digit Kaprekar dynamics in odd bases](https://arxiv.org/abs/2606.20439), version 3, 11 August 2026: current structural work with accompanying Lean/mathlib formalizations.

The relevant OEIS records are [A001232](https://oeis.org/A001232) (reverse multiples by nine), [A393794](https://oeis.org/A393794) (the formula family), [A099009](https://oeis.org/A099009) (Kaprekar-map fixed points), and [A005188](https://oeis.org/A005188) (narcissistic numbers). A099009 is not restricted to six-digit values. See the [correction notice](corrections.md) for the uniqueness issue at A393794.

For AI-method context, [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) concerns proofs accepted by a formal checker, and [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) describes generator/evaluator search. Neither source supplies a performance comparison for this repository's historical workflow.

The original Berger1992 and Winter2020 references were not verified in the targeted search and were removed from the revised bibliography. That does not establish their nonexistence. Other legacy bibliographic details were also not carried forward without verification. Primary sources above replace the earlier broad novelty framing.
