# Architecture

The supported runtime is the `digit_dynamics` package under `src/`. Version 3 replaces the historical M0-M4/prototype API; its previous implementations and tests are preserved in the [baseline archive](archive/2026-11-18/README.md).

| Module | Responsibility |
|---|---|
| `operations.py` | Base conversion, explicit width policy, registered operations, immutable pipeline specification. |
| `dynamics.py` | First-repeat tracing, rotation-normalized cycles, unresolved outcomes, exact basin counts and result hashes. |
| `partitions.py` | Two justified first-step reductions with exact integer multiplicities. |
| `mathematics.py` | Formula evaluation, necessary feasibility bounds and complete Kaprekar multiset-image search. |

The runtime has no language-model calls, learned scoring system or automatic proof-status promotion. Formula functions compute objects; the mathematical arguments are in Paper A. The claim register records the assessment separately.

`reproduce.py` generates reviewed JSON and manuscript tables from exact counts. `verify_reference.py` independently implements the retained decimal maps with strings and enumerates orbits without the production cache or partition code. `check_repository.py` checks file integrity, references and consistency. The test suite is confined to `tests/` and does not collect archived prototypes.

A pipeline's specification contains operation order, base, width and semantics version. Per-result hashes cover the exact output and computational policies. The manifest binds those results and tables to the implementation's source hashes. Invocation environment and runtime are recorded separately; they are not mathematical evidence.

All supported maps take nonnegative integers. A fixed-width result outside its declared state space is an explicit escape; unbounded or unresolved trajectories remain unclassified. Natural-width trajectories can reach cycles outside their input range. See [semantics](docs/semantics.md) and [reproduction](docs/reproducibility.md).

The [cellular-automata](cellular-automata/README.md) directory is a separately identified historical application with its own standalone checker. This reassessment does not merge private AXIOM code or claims into the digit runtime.
