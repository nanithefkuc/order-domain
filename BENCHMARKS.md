# Benchmarks

## How to Read These Results
- Host order: `Willow Cove / Golden Cove` (`-` means not measured).
- Direction: lower latency (`ns/op`) is better.
- Units appear in column headers; data cells report 3-round medians only.
- Geometry & accounting: benchmarks measure public API construction, order
  conversion, order-table building, and evaluation-table packing across finite
  fields (`GF(2^2)`, `GF(2^3)`, `GF(2^4)`, `GF(2^8)`, `Mersenne31`,
  `Goldilocks`). Input fixtures, curve coordinates, and one warmup validation pass
  execute outside Criterion's timed loop.
- Reproduction: run 3-round interleaved sessions under `etale-bench` pinned to
  `ETALE_CORE` with `RAYON_NUM_THREADS=1` and `setarch -R` via
  `just bench save order_domain` and `just bench compare order_domain` (passing
  Criterion options after `--`, e.g.,
  `-- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 30 --noplot`).

## Hosts & Provenance

| Host | CPU Model | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Willow Cove | Intel Core i5-1135G7 | `v4x` | Linux 7.2.7 | `rustc 1.100.1` | `5fa32d6` (base) vs Issue #1 (cand) |
| Golden Cove | Intel Core i7-12700K | `v3_gfni_crypto` | Linux 7.2.6 | `rustc 1.100.1` | `5fa32d6` (base) vs Issue #1 (cand) |

Resolved `fgf` backends reported during warmup:
- Willow Cove: `GF(2^8)` = `V4x`, `Mersenne31` = `V4x`, `Goldilocks` = `V4x`,
  `GF(2^2)` / `GF(2^3)` / `GF(2^4)` = `Scalar`.
- Golden Cove: `GF(2^8)` = `V3GfniCrypto`, `Mersenne31` = `V3`,
  `Goldilocks` = `V3`, `GF(2^2)` / `GF(2^3)` / `GF(2^4)` = `Scalar`.

## Workloads (`benches/order_domain.rs`)

Paired same-session interleaved 3-round medians (`Willow Cove / Golden Cove`):

| Group | Operation | Field / Curve | Base (`ns/op`) | Candidate (`ns/op`) |
| --- | --- | --- | ---: | ---: |
| `semigroup/apery` | `hermitian_q4/apery_relations_new` | `GF(16)`, `<4, 5>` | 2893.0 / 1426.9 | 2886.6 / 1377.4 |
| `semigroup/apery` | `hermitian_q4/multiply_terms` | `GF(16)`, `<4, 5>` | 496.1 / 229.3 | 494.2 / 228.9 |
| `semigroup/apery` | `hermitian_q4/multiply_basis_apery` | `GF(16)`, `<4, 5>` | 34.1 / 20.1 | 34.0 / 20.1 |
| `semigroup/apery` | `hermitian_q4/multiply_basis_csr` | `GF(16)`, `<4, 5>` | 651.4 / 326.5 | 654.5 / 330.6 |
| `semigroup/apery` | `suzuki_q8/apery_relations_new` [^2] | `GF(8)`, `<8, 10, 12, 13>` | 46570.0 / 23651.1 | 45166.1 / 24154.6 |
| `quotient` | `fglm_convert/gf256_2d_dim16_weighted_to_lex` | `GF(256)`, 2D dim-16 | 23324.1 / 12137.3 | 6013.9 / 3187.7 |
| `quotient` | `fglm_convert/gf4_3d_dim12_gradedlex_to_lex` | `GF(4)`, 3D dim-12 | 23656.1 / 11943.0 | 9778.8 / 5041.9 |
| `quotient` | `affine_quotient/from_groebner_hermitian_gf16_dim64` | `GF(16)`, Hermitian dim-64 | 360568.5 / 196922.2 | 358969.5 / 199020.5 |
| `quotient` | `affine_quotient/multiply_basis_csr_dim64` | `GF(16)`, Hermitian dim-64 | 40.8 / 17.1 | 40.9 / 17.1 |
| `quotient` | `affine_quotient/multiply_basis_fast_gf4_2d` | `GF(4)^2` | 23.0 / 10.1 | 23.0 / 10.1 |
| `bounds/order_table` | `from_semigroup/hermitian_q4_h32_apery` | `GF(16)`, `<4, 5>`, `M=32` | 30634.9 / 16983.8 | 14080.1 / 7559.4 |
| `bounds/order_table` | `from_semigroup/hermitian_q4_h32_csr` | `GF(16)`, `<4, 5>`, `M=32` | 160983.5 / 80538.3 | 81616.1 / 42711.9 |
| `bounds/order_table` | `from_semigroup/suzuki_q8_h32_apery` | `GF(8)`, `<8, 10, 12, 13>`, `M=32` | 26822.3 / 14463.0 | 11086.7 / 6013.6 |
| `bounds/order_table` | `feng_rao_distance/hermitian_q4_h32` [^1] | `GF(16)`, `<4, 5>`, `M=32` | 49.9 / 25.1 | 54.9 / 33.0 |
| `eval/apery_values_curves` | `hermitian_q4_gf16_32x64` | `GF(16)`, 32x64 | 47358.0 / 22146.5 | 46398.0 / 21632.2 |
| `eval/apery_values_curves` | `suzuki_q8_gf8_32x64` | `GF(8)`, 32x64 | 35196.3 / 18061.7 | 24538.1 / 11876.2 |
| `eval/apery_values_rs` | `rs_gf256_32x64` | `GF(256)`, 32x64 | 513.7 / 245.0 | 443.3 / 207.5 |
| `eval/apery_values_rs` | `rs_mersenne31_32x64` | `Mersenne31`, 32x64 | 717.7 / 443.7 | 651.4 / 392.5 |
| `eval/apery_values_rs` | `rs_goldilocks_32x64` | `Goldilocks`, 32x64 | 1743.8 / 1528.1 | 1658.2 / 1465.9 |

## Competitor Matrix

No direct non-copyleft Rust, C, or C++ competitor library was found covering
generic-field numerical semigroup Apéry algebras, Feng–Rao order tables,
FGLM basis conversion, and 32-byte-pitched finite-field evaluation tables
together. Zero copyleft source code, APIs, calling conventions, or binaries exist
in this repository (`U5`, `B4`).

## Unstable Cells

| Benchmark | Host(s) | Observation |
| --- | --- | --- |
| `bounds/order_table` `feng_rao_distance/hermitian_q4_h32` [^1] | Willow Cove, Golden Cove | Untouched function with byte-identical instructions; Golden Cove loop header shifted from `0x00` to `0x20` mod 64 (2 vs 3 64-byte decode windows) between base and candidate binaries, and Willow Cove base rounds varied across levels. |
| `semigroup/apery` `suzuki_q8/apery_relations_new` [^2] | Golden Cove | Untouched `src/semigroup/apery.rs`; candidate/base ratio varied across repeated builds in the same binary-layout sweep. |

## Caveats & Measurement Details

- Benchmark sessions acquired the target host's exclusive benchmark CPU lock
  via `etale-bench` (`taskset -c "$ETALE_CORE"`) with `RAYON_NUM_THREADS=1` and
  `setarch -R` for paired interleaved A/B rounds (`B1`–`B3`).
- Three interleaved base/candidate rounds (`0.5 s` warmup, `1.0 s` measurement,
  `30` samples per round, `--noplot`) were executed per host; table values are
  medians of the three per-round Criterion medians.
- `scripts/bench.sh` builds with `--all-features` and passes `--save-baseline before`
  or `--baseline before` to `benches/order_domain.rs`.
- Each benchmark checks `fgf::backend_for::<F>()` and verifies algebraic
  postconditions during warmup before entering Criterion's measurement loop.
- [^1]: Placement-sensitive untouched hot loop (byte-identical disassembly).
- [^2]: Untouched `src/semigroup/apery.rs`; sensitive to cross-binary code layout.
