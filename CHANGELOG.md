# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-21

### Changed

- Replaced repeated full matrix rebuilds and `Ple::decompose` calls in
  `quotient::fglm_convert` with an incremental forward-triangular echelon basis
  and back-substitution while preserving exact algebraic outputs and `Limits`
  checks (#1).
- Reused reduction and LCM scratch buffers across S-polynomial constructions,
  divisions, interreduction, and frontier/multiplication-table builds in
  `quotient::GroebnerBasis`, `quotient::AffineQuotient`, and
  `quotient::fglm_convert`, keeping the ordered basis cached throughout
  Buchberger construction without re-converting `SparsePolynomial` vectors per
  step (#1).
- Built CSR `bounds::OrderTable` buffers incrementally using commutativity in
  `from_semigroup_with_shape` and `from_quotient_with_shape` without redundant
  validation, sorting, or copy passes while preserving exact CSR layout (#1).
- Batched row packing, in-table row reuse, a single-split multiplicity-1 loop,
  aligned scratch slabs, and unit-coefficient offset gathers in
  `eval::EvaluationTable` over contiguous 32-byte-pitched rows while preserving
  32-byte alignment and zeroed pitch padding bytes (#1).
- Populated initial paired native benchmark results in `BENCHMARKS.md` (#1).

## [0.1.0] - 2026-12-16

### Added

- Order-bound primitives in `bounds`: contiguous and sparse non-contiguous
  `CheckMask` bitsets, validated well-behaving and weakly well-behaving
  `OrderTable` (`OrderKind`) constructions from cells, CSR slices,
  `SemigroupAlgebra`, and `AffineQuotient`, and dual Feng–Rao order-bound
  distance `feng_rao_distance`.
- One-point order-domain algebra in `semigroup`: coprime `NumericalSemigroup`
  invariants (Apéry set, genus, conductor, Frobenius number, nongaps, `nu`,
  `order_bound`, and `improved_check_mask`), associative `AperyRelations`
  (`AperyTerm`), and `SemigroupAlgebra` (`DecompositionStep`) supporting both
  Apéry module multiplication and general generator CSR form (`to_general_algebra`).
- Multivariate order-domain algebra in `quotient`: downward-closed
  `MonomialGrid` (`Lex`, `GradedLex`, positive `Weighted`) with anti-diagonal
  pair tables, `reed_muller_check_mask` and `hyperbolic_check_mask`, reduced
  `GroebnerBasis` via Buchberger's algorithm, `fglm_convert` backed by
  `gfm::dense`, and `AffineQuotient` (`Reduction`) supporting both the
  $x_k^q - x_k$ fast path and general CSR normal-form reductions.
- Packed 32-byte-aligned, 32-byte-pitched basis-major `EvaluationTable` in `eval`
  over any `fgf::FieldBuffer` finite field with constructors `from_rows`,
  `from_apery_values`, `from_affine_points`, and `from_order_table`.
- Typed `error::Error` (`#[non_exhaustive]`, 10 variants), resource budget
  ceilings in `params::Limits`, feature-gated `internals` backend/oracle hooks,
  `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]` library guarantees, and
  integration test, allocation-failure, Criterion benchmark, and `just`
  validation suites (`UNSAFE.md`, `BENCHMARKS.md`).
