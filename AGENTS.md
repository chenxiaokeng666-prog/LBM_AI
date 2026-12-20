# AGENTS.md

Instructions for AI coding agents working in this repository.
These rules are mandatory; exceptions only by explicit instruction from the owner.
Human contributors may ignore this file.

## Orientation

LBM_AI is a pure-NumPy 2D lattice Boltzmann framework (D2Q9 lattice, BGK
collision, package `lbm-ai`, MIT, Python >= 3.10, matplotlib optional). The
goal is a flexible playground for exploring LBM: a minimal, reusable core
(equilibrium, collision, streaming, macroscopic observables) freely
combinable with different lattices, collision operators, and boundary
conditions, with flow scenarios as interchangeable case modules driven by
a single runner and CLI.

Before editing, read [STRUCTURE.md](STRUCTURE.md) for the module layout,
the fixed architecture, the simulation/BC/case/runner contracts and the
framework conventions, and [PHYSICS.md](PHYSICS.md) for the mathematics
behind the solver. Per-case default parameters live in each case's
`Config`, which is the source of truth.

## Coding rules

1. **Do not rename variables.** Existing names are part of the API.
2. **Keep changes minimal.** Every edit focuses narrowly on the task at hand;
   no drive-by refactors.
3. **Comment every line.** Each line carries a short one-line comment
   explaining its purpose or mechanism, independent of the current configuration.
4. **Comments must never reference hardcoded numbers.** Parameter values, grid
   sizes, step counts and tolerances can change at any time; describe the meaning
   and role of a parameter instead of quoting values.
5. **Structural consistency across variants.** Implementations of the same
   concept (collision operators, dimensions, case modules) mirror each other's
   structure.
6. **Keep the test suite light and minimal.** It should consist of a few tests
   checking the most relevant properties. Tests always come from real scenarios,
   and are never adapted to fix the outcome.
7. **Be concise, not cryptic.** Code is as short as possible while readable.
8. **Do not change the core structure.** The overall architecture
   (core / simulation / runner / cases / CLI) is fixed.
9. **Report mistakes and potential improvements** to the user rather than fixing
   them, unless the fix is explicitly part of the task.
10. **Exceptions only by explicit instruction.** If in doubt whether a rule
    applies, ask first.
