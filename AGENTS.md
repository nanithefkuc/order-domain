# AGENTS.md — `order-domain`

Crate-local operating guide for `order-domain` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Public measurements:** `BENCHMARKS.md`; git-ignored `bench-records/` holds captures
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`order-domain` owns the time-invariant algebraic and combinatorial structures
for algebraic-geometry and multivariate order-domain codes over any
`fgf::FieldBuffer` finite field (`no_std` + `alloc`, `#![forbid(unsafe_code)]`):
check masks and Feng–Rao order tables (`bounds`), numerical semigroups and
Apéry module algebras (`semigroup`), multivariate monomial grids, Gröbner bases,
FGLM conversion, and affine quotients (`quotient`), and 32-byte-pitched
evaluation tables (`eval`). Field arithmetic comes from `fgf`, dense linear
algebra for FGLM from `gfm::dense`, and monomial orders / sparse polynomials
from `poly-ring`. Never re-host lower-crate arithmetic or write `unsafe` SIMD.

Run all build, test, and benchmark commands on a remote compute node (`U1`):

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host
  tests, `TIERS` sweep, or fail-closed strict sweep (`ORDER_DOMAIN_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check
  (`lint`, `doc`, `doc-stable`, `deps`, `features`, `miri`, `coverage`,
  `coverage-html`, `api`, `msrv`, `cross`, `package`, `publish-dry`, `release`).
- `just api-update` — regenerate committed `api/` inventory (authorized API changes only).
- `just bench <mode> [ARGS]` — Criterion target `order_domain` (pin to
  `ETALE_CORE` under `etale-bench` per `B2`).

## Closed Public Module Surface (`A1`, `A2`)

Every stable item has one canonical path; root re-exports and globs outside
`internals` are forbidden.

| Module | Public surface |
| --- | --- |
| `bounds` | `CheckMask`, `OrderTable<F>`, `OrderKind` |
| `semigroup` | `NumericalSemigroup`, `AperyTerm<F>`, `AperyRelations<F>`, `DecompositionStep<F>`, `SemigroupAlgebra<F>` |
| `quotient` | `MonomialGrid<R>`, `GroebnerBasis<F, R>`, `Reduction<'a, F>`, `AffineQuotient<F, R>`, `fglm_convert`, `reed_muller_check_mask`, `hyperbolic_check_mask` |
| `eval` | `EvaluationTable<F>` |
| `error` | `Error` (`#[non_exhaustive]`, 10 variants) |
| `params` | `Limits`, `DEFAULT_MAX_HORIZON`, `DEFAULT_MAX_RELATIONS`, `DEFAULT_MAX_WORKSPACE_BYTES` |
| `internals` | Feature-gated (`internals`) unstable facade (`K5`): `Backend`, `EVALUATION_ROW_ALIGN_BYTES`, `active_backend`, `active_backend_for`, `active_tier_name`, `active_tier_name_for`, `brute_force_semigroup_nu` |

Private implementation module: `geometry`. `src/lib.rs` and public facades
declare submodules and re-exports only. No backend names, tier lists, or
thresholds appear in stable APIs (`A2`).

## Error Classification (`A3`)

Every fallible API returns `error::Error`:

| Variant | Condition |
| --- | --- |
| `GeometryOverflow { resource }` | Byte count, index, exponent sum, or buffer layout overflows `usize` / `u32` / `isize` |
| `ReserveFailed { bytes }` | Fallible heap reservation (`try_reserve*`) failed |
| `ResourceLimit { resource, required, limit }` | Demand exceeds caller-configured `Limits` ceiling (`horizon`, `relations`, `workspace bytes`) |
| `InvalidSemigroup { reason }` | Empty/zero/non-coprime generators or out-of-range Apéry residue / zero horizon |
| `InvalidOrder { reason }` | Zero weight in `MonomialOrder::Weighted`, non-downward-closed grid, or missing divisor |
| `InvalidRelation { reason }` | Missing/duplicate/non-associative Apéry or CSR relation, invalid reduced basis, or horizon miss |
| `InvalidOrderTable { reason }` | Non-row-monotone table, duplicate row order, zero/missing witness, bad CSR or expansion order |
| `InvalidCheckMask { reason }` | Check index `>= horizon` or horizon too small for target Feng–Rao distance |
| `InvalidEvaluationTable { reason }` | Empty/ragged rows, insufficient rows, or point evaluations violating Apéry/ideal/order relations |
| `NotZeroDimensional` | Ideal quotient has infinite vector-space dimension (lacks pure univariate leading power per axis) |

Contract violations (`E3` — out-of-bounds indices on `nongap`, `cell_expansion`,
`basis_row`, `eval_at`, `monomial`, `nu`, `anti_diagonal_pairs`,
`relation_terms`, `multiply_basis`; `CheckMask::horizon() != grid.len()`;
`reduce_exponent` outside precomputed frontier) panic naming the operation.

## Feature Matrix

`Cargo.toml` dependencies use three-component SemVer caret floors (`fgf`,
`gfm`, `poly-ring`; dev-only `criterion`) with zero `=` pins (`U4`).

| Feature | Effect |
| --- | --- |
| `default` | Enables `std` and `simd` |
| `std` | Forwards `*/std` to `fgf`, `gfm`, and `poly-ring`; without defaults, `#![no_std]` + `alloc` |
| `simd` | Implies `std`; forwards `*/simd` to dependencies |
| `simd512` | Implies `simd`; forwards `*/simd512` to dependencies |
| `internals` | Exposes `pub mod internals` (`K5`); activates no dependencies; no stability promise |

## Domain Invariants & Quality Gates

- **Safety & allocator testing (`K1`):** `src/` and `benches/` enforce
  `#![forbid(unsafe_code)]`; `tests/alloc_failures.rs` carries the sole
  per-item `#[allow(unsafe_code)]` (`FailingAllocator`) documented in `UNSAFE.md`.
- **Alignment & layout:** `EvaluationTable` keeps a 32-byte-aligned backing
  region, 32-byte-pitched basis-major rows (`pitch_bytes() % 32 == 0`), and
  zeroed pitch padding bytes for `fgf::ops` SIMD gather/dot kernels.
- **Orders & algebra:** `MonomialOrder::Weighted` strictly rejects zero weights;
  `AperyRelations` verifies associativity over all triples; `SemigroupAlgebra`
  verifies commuting generators in general CSR mode; `AffineQuotient` fast path
  ($x_k^q - x_k$) and general CSR path agree identically.
- **Tiers, coverage & hygiene:** `TIERS="v3_gfni_crypto v3 v2 scalar"` on x86
  (else `scalar`), `COV_MIN=95`, `COV_EMULATED_TIERS="v3_gfni_crypto"`,
  `MIRI=""`. Keep timings out of prose/commits (`B5`) and host aliases or local
  paths out of repos (`U2`, `U3`).
