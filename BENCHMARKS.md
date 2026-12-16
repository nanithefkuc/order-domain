# Benchmarks

## How to Read These Results
- Direction: lower latency (`ns/op`) is better.
- Geometry & accounting: benchmarks measure public API construction, order
  conversion, order-table building, and evaluation-table packing across finite
  fields (`GF(2^2)`, `GF(2^3)`, `GF(2^4)`, `GF(2^8)`, `Mersenne31`,
  `Goldilocks`). Input fixtures, curve coordinates, and one warmup validation pass
  execute outside Criterion's timed loop.
- Reproduction: run 3-round interleaved sessions under `etale-bench` pinned to
  `ETALE_CORE` via `just bench save order_domain` and
  `just bench compare order_domain` (passing Criterion options after `--`, e.g.,
  `-- --warm-up-time 1 --measurement-time 2 --sample-size 30`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| *(pending baseline run)* | — | — | — | — | 0.1.0 |

## Workloads (`benches/order_domain.rs`)

*(Native paired measurements pending initial baseline run on the compute nodes.)*

| Group | Benchmark | Field / Curve | Operation |
| --- | --- | --- | --- |
| `semigroup/apery` | `hermitian_q4/apery_relations_new` | `GF(16)`, `<4, 5>` | `AperyRelations::new` |
| `semigroup/apery` | `hermitian_q4/multiply_terms` | `GF(16)`, `<4, 5>` | `AperyRelations::multiply_terms` |
| `semigroup/apery` | `hermitian_q4/multiply_basis_apery` | `GF(16)`, `<4, 5>` | `SemigroupAlgebra::multiply_basis` (Apéry path) |
| `semigroup/apery` | `hermitian_q4/multiply_basis_csr` | `GF(16)`, `<4, 5>` | `SemigroupAlgebra::multiply_basis` (CSR path) |
| `semigroup/apery` | `suzuki_q8/apery_relations_new` | `GF(8)`, `<8, 10, 12, 13>` | `AperyRelations::new` |
| `quotient` | `fglm_convert/gf256_2d_dim16_weighted_to_lex` | `GF(256)`, 2D dim-16 | `fglm_convert` (`Weighted` -> `Lex`) |
| `quotient` | `fglm_convert/gf4_3d_dim12_gradedlex_to_lex` | `GF(4)`, 3D dim-12 | `fglm_convert` (`GradedLex` -> `Lex`) |
| `quotient` | `affine_quotient/from_groebner_hermitian_gf16_dim64` | `GF(16)`, Hermitian dim-64 | `AffineQuotient::from_groebner` |
| `quotient` | `affine_quotient/multiply_basis_csr_dim64` | `GF(16)`, Hermitian dim-64 | `AffineQuotient::multiply_basis` (CSR) |
| `quotient` | `affine_quotient/multiply_basis_fast_gf4_2d` | `GF(4)^2` | `AffineQuotient::multiply_basis` ($x_k^q - x_k$) |
| `bounds/order_table` | `from_semigroup/hermitian_q4_h32_apery` | `GF(16)`, `<4, 5>`, `M=32` | `OrderTable::from_semigroup` (Apéry) |
| `bounds/order_table` | `from_semigroup/hermitian_q4_h32_csr` | `GF(16)`, `<4, 5>`, `M=32` | `OrderTable::from_semigroup` (CSR) |
| `bounds/order_table` | `from_semigroup/suzuki_q8_h32_apery` | `GF(8)`, `<8, 10, 12, 13>`, `M=32` | `OrderTable::from_semigroup` |
| `bounds/order_table` | `feng_rao_distance/hermitian_q4_h32` | `GF(16)`, `<4, 5>`, `M=32` | `OrderTable::feng_rao_distance` |
| `eval/apery_values_curves` | `hermitian_q4_gf16_32x64` | `GF(16)`, 32x64 | `EvaluationTable::from_apery_values` |
| `eval/apery_values_curves` | `suzuki_q8_gf8_32x64` | `GF(8)`, 32x64 | `EvaluationTable::from_apery_values` |
| `eval/apery_values_rs` | `rs_gf256_32x64` | `GF(256)`, 32x64 | `EvaluationTable::from_apery_values` |
| `eval/apery_values_rs` | `rs_mersenne31_32x64` | `Mersenne31`, 32x64 | `EvaluationTable::from_apery_values` |
| `eval/apery_values_rs` | `rs_goldilocks_32x64` | `Goldilocks`, 32x64 | `EvaluationTable::from_apery_values` |

## Competitor Matrix

No direct non-copyleft Rust, C, or C++ competitor library was found covering
generic-field numerical semigroup Apéry algebras, Feng–Rao order tables,
FGLM basis conversion, and 32-byte-pitched finite-field evaluation tables
together. Zero copyleft source code, APIs, calling conventions, or binaries exist
in this repository (`U5`, `B4`).

## Unstable Cells

*(None — initial baseline measurements pending.)*

## Caveats & Measurement Details

- Benchmark execution must acquire the target host's exclusive benchmark CPU
  lock via `etale-bench` (`taskset -c "$ETALE_CORE"`) with `setarch -R` for
  paired A/B comparisons (`B1`–`B3`).
- `scripts/bench.sh` builds with `--all-features` and passes `--save-baseline before`
  or `--baseline before` to `benches/order_domain.rs`.
- Each benchmark checks `fgf::backend_for::<F>()` and verifies algebraic
  postconditions during warmup before entering Criterion's measurement loop.
