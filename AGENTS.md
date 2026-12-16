# AGENTS.md — `order-domain`

Crate-local operating guide for `order-domain` (shared rules live in root
`AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)
- **Public measurements:** `BENCHMARKS.md`; git-ignored `bench-records/` holds captures

## Closed Public Module Surface (`A1`, `A2`)

- `bounds` — `CheckMask`, `OrderTable<F>`, `OrderKind`
- `semigroup` — `NumericalSemigroup`, `AperyTerm<F>`, `AperyRelations<F>`, `DecompositionStep<F>`, `SemigroupAlgebra<F>`
- `quotient` — `MonomialGrid<R>`, `GroebnerBasis<F, R>`, `Reduction<'a, F>`, `AffineQuotient<F, R>`
- `eval` — `EvaluationTable<F>`
- `error` — `Error` (`#[non_exhaustive]`)
- `params` — `Limits`
- `internals` — feature-gated (`internals`) unstable surface (`K5`)
