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

1. **Keep changes minimal.** Every edit focuses narrowly on the task at hand;
   no drive-by refactors.
2. **Do not change the core structure.** The overall architecture
   (core / simulation / runner / cases / CLI) is fixed.
3. **Keep variants consistent where appropriate.** Implementations of the same
   concept should follow shared structure where practical, while preserving
   differences required by their behavior or contracts.
4. **Be concise, not cryptic.** Prefer concise, readable code that honors
   documented inputs and contracts. Keep required validation, but avoid
   defensive checks for unsupported or purely hypothetical cases. Create
   helpers when they meaningfully improve clarity or reuse; do not add them
   solely for minor efficiency gains.
5. **Use clear, useful comments.** Explain non-obvious code and, where relevant,
   its connection to the underlying physics. Keep comments concise, a few lines
   at most. Longer explanations belong in [STRUCTURE.md](STRUCTURE.md) or
   [PHYSICS.md](PHYSICS.md); refer to those rather than duplicating derivations.
   Avoid hardcoded numbers in comments; describe parameter meanings and roles
   instead.
6. **Follow the testing guidance** in the [Testing](#testing) chapter.
7. **Report mistakes and potential improvements** to the user rather than fixing
   them, unless the fix is explicitly part of the task.

## Testing

Tests should verify the package's core functionality and important contracts,
not attempt to cover every detail or catch every possible mistake. Keep the
suite focused on a few relevant behaviors grounded in real scenarios rather
than turning it into a comprehensive test package. Do not change expected
outcomes just to make a test pass; check the implementation against the real
scenario and documented behavior.

Before creating a PR, run the relevant existing tests and any focused checks
needed to verify code changes. Do not add permanent tests to the test suite for
those changes. Use existing tests or temporary tests/scripts, and remove any
temporary test files or artifacts after verification.
