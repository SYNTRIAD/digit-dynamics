# Methodology and limitations

The work began with human-directed, AI-assisted exploration of digit-operation pipelines. Historical documents identify DeepSeek, Manus and Claude/Cascade in reasoning, implementation and review roles. Their detailed model versions, prompts, budgets and complete interaction logs are not consistently recoverable, so this revision does not reconstruct them as a controlled experiment.

The present reassessment used an AI coding assistant to inspect source material, search primary literature, derive counterexamples and proofs, implement explicit maps, and revise the text. The environment exposed Codex as the assistant; no external multi-model comparison was run. Mathematical arguments are printed in the manuscripts. Exact computations and a separately implemented decimal reference checker support the finite results. This is software-level independence of implementations, not independent human peer review.

## Evidence policy

Claims are recorded separately from the exploratory program. The [register](../review/claims.json) uses `proved`, `checked_finite_domain`, `conjectured`, `refuted`, `unresolved`, and `historical_unverified`, with definitions identified by their own type. A proved claim names its mathematical argument; a finite check names its complete domain and procedure. No test pass, model endorsement, knowledge-base label or content hash automatically promotes a claim to a theorem.

The current package executes maps and counts results. It does not invoke language models at runtime, learn a proof strategy, or certify arbitrary generated statements. The old proof-skeleton generator could label an incorrect modular claim complete; it has been removed from the supported runtime and preserved for historical inspection.

Source hashes, result hashes and archive manifests support identification and reproduction. They do not establish that a definition matches a manuscript, that a program is correct, or that a mathematical inference follows. Independent implementations, explicit hypotheses, counterexamples and readable arguments address those distinct questions.

## What the method has established

It produced concrete mathematical objects and a reproducible record of their analysis. It also generated incorrect conjectures, unsupported proof labels and overconfident assessments. The correction register preserves those failures rather than counting only successful outputs. The new calculations reproduce some historical measurements and correct others.

The repository contains no matched-budget comparison establishing that role orchestration, P↔V terminology or a particular model improves scientific yield. Historical fourfold-speedup estimates and retrospective oscillation scores are archived as interpretations. They are not measured effect sizes.

A future method evaluation would require a fixed task distribution, independently checked answers, equal resource accounting, repeat runs and explicit false-positive rates. Such an evaluation is a separate research project; this revision reports no result from it. Modern generator/evaluator systems and formal-mathematics work provide useful context, with sources recorded in [the source register](../review/sources.json).

## Limits

- The unpadded trick map's full fixed-point classification is not established. Formula-family membership is proved; all-length uniqueness has been refuted.
- Finite basin counts apply to their specified starting measure, width and operations. They do not prove an asymptotic limit or a universal compositional rule.
- Some historical GPU logs, selection procedures and full research sessions cannot be independently reconstructed from the supplied artifacts. Their original performance claims have not been re-benchmarked.
- The current calculations use exact integer weights and finite state tracing. Derived entropy values use floating-point logarithms; per-result hashes exclude those derived floats.
- Primary-source verification was targeted. Novelty is not asserted merely because a result was not found in this search. Some OEIS direct requests were blocked; indexed primary content and access limits are recorded.
- The revised proofs are conventional written arguments. No Lean/Coq verification, external peer-review acceptance or comparative model benchmark is claimed.

The historical archive remains available to study the actual development process. Current readers should use the [semantics](semantics.md), [results](results.md) and [reproduction instructions](reproducibility.md).
