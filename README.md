> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# `order-domain`

Layer 2 order-domain structures over finite fields for algebraic coding and
Gröbner-basis decoding in `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.

`order-domain` composes [`fgf`](https://github.com/nanithefkuc/fgf) finite-field
buffers, [`gfm`](https://github.com/nanithefkuc/gfm) dense linear algebra, and
[`poly-ring`](https://github.com/nanithefkuc/poly-ring) multivariate monomial
orders and arithmetic across four core modules:

- **`bounds`:** Bitset and sorted-index known-syndrome [`CheckMask`](src/bounds/check_mask.rs)
  (supporting sparse and improved checks), general well-behaving and weakly
  well-behaving [`OrderTable`](src/bounds/order_table.rs)s (`OrderKind`), and
  exact dual Feng–Rao order-bound distance calculation.
- **`semigroup`:** Coprime [`NumericalSemigroup`](src/semigroup/numerical.rs)s
  (Apéry sets, genus, conductor, Frobenius number, nongaps, `ν(γ)`, improved
  check masks), associative [`AperyRelations`](src/semigroup/apery.rs) over an
  `Fq[x]`-module basis, and [`SemigroupAlgebra`](src/semigroup/algebra.rs)
  supporting both the Apéry fast path and general generator CSR tables.
- **`quotient`:** Downward-closed [`MonomialGrid`](src/quotient/grid.rs)s
  with anti-diagonal pair tables and Reed–Muller / hyperbolic check masks,
  reduced [`GroebnerBasis`](src/quotient/groebner.rs) via Buchberger's algorithm,
  [`fglm_convert`](src/quotient/fglm.rs) backed by `gfm::dense`, and
  [`AffineQuotient`](src/quotient/affine.rs) supporting both the $x_k^q - x_k$
  fast path and general CSR normal-form reduction.
- **`eval`:** 32-byte-aligned, 32-byte-pitched basis-major
  [`EvaluationTable`](src/eval/table.rs) over any `fgf::FieldBuffer`, with
  validated constructors from raw rows, Apéry generator evaluations, affine
  variety points, and general order tables.

All fallible constructors respect caller-configured [`Limits`](src/params.rs)
(`max_horizon`, `max_relations`, `max_workspace_bytes`) and return typed
[`Error`](src/error.rs) values.

## Installation

The minimum supported Rust version is **1.93** (edition 2024):

```toml
[dependencies]
order-domain = "0.1.0"
fgf = "4.5.0"
poly-ring = "2.4.0"
```

For portable `#![no_std]` + `alloc` builds without `std` or SIMD dispatch:

```toml
[dependencies]
order-domain = { version = "0.1.0", default-features = false }
fgf = { version = "4.5.0", default-features = false, features = ["alloc"] }
poly-ring = { version = "2.4.0", default-features = false }
```

## Examples

### Numerical semigroups, Apéry algebras, and Feng–Rao bounds

```rust
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem, FiniteField};
use order_domain::bounds::{OrderKind, OrderTable};
use order_domain::params::Limits;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

type Gf4 = FiniteField<2, 2, Polynomial<7>>;

let limits = Limits::default();
// Hermitian curve y^2 + y = x^3 over GF(4): semigroup <2, 3>.
let sg = NumericalSemigroup::new(&[2, 3], 8, limits)?;
assert_eq!(sg.genus(), 1);
assert_eq!(sg.conductor(), 2);

let one = Elem::<Gf4>::ONE;
let rels = AperyRelations::new(
    &sg,
    &[(1, 1, &[AperyTerm::new(0, 3, one), AperyTerm::new(1, 0, one)])],
    limits,
)?;
let alg = SemigroupAlgebra::from_apery(sg.clone(), rels, limits)?;
let table = OrderTable::from_semigroup(&alg, limits)?;
assert_eq!(table.kind(), OrderKind::WellBehaving);

let mask = sg.improved_check_mask(8, 3, limits)?;
assert!(table.feng_rao_distance(&mask) >= 3);
# Ok::<(), order_domain::error::Error>(())
```

### Multivariate affine quotients, FGLM conversion, and evaluation tables

```rust
use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis, fglm_convert};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type F5 = FiniteField<5, 1, Residue>;

let limits = Limits::default();
let four = Elem::<F5>::from_residue(4).unwrap();
// Ideal I = <x^2 - 1, y - x> in F_5[x, y].
let g0 = SparsePolynomial::<F5, 2>::from_terms(vec![
    Term { exponents: MultiIndex::new([2, 0]), coefficient: Elem::ONE },
    Term { exponents: MultiIndex::new([0, 0]), coefficient: four },
]);
let g1 = SparsePolynomial::<F5, 2>::from_terms(vec![
    Term { exponents: MultiIndex::new([0, 1]), coefficient: Elem::ONE },
    Term { exponents: MultiIndex::new([1, 0]), coefficient: four },
]);

let gb_grlex = GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], limits)?;
let gb_lex = fglm_convert(&gb_grlex, MonomialOrder::Lex, limits)?;
let quotient = AffineQuotient::from_groebner(gb_lex, limits)?;

let points = [[Elem::ONE, Elem::ONE], [four, four]];
let eval = EvaluationTable::from_affine_points(&quotient, &points, limits)?;
assert_eq!(eval.basis_count(), 2);
assert_eq!(eval.point_count(), 2);
assert_eq!(eval.pitch_bytes() % 32, 0);
# Ok::<(), order_domain::error::Error>(())
```

## Features

| Feature | Effect |
| --- | --- |
| `default` (`std`, `simd`) | Standard-library support and runtime-dispatched SIMD kernels via dependencies |
| `std` | Forwards `std` support to `fgf`, `gfm`, and `poly-ring` |
| `simd` | Implies `std`; enables SIMD kernels in `fgf`, `gfm`, and `poly-ring` |
| `simd512` | Implies `simd`; forwards 512-bit SIMD support across dependencies |
| `internals` | Exposes unstable backend inspection and oracle helpers in `internals`; no stability promise |

Without default features, the crate compiles cleanly under `#![no_std]` + `alloc`.

## Safety, Testing, and Benchmarks

- **Safety:** `src/` and `benches/` enforce `#![forbid(unsafe_code)]`; test-only
  allocator failure injection in `tests/alloc_failures.rs` is documented in
  [UNSAFE.md](UNSAFE.md).
- **Benchmarks:** Criterion benchmarks in `benches/order_domain.rs` and
  reproduction instructions live in [BENCHMARKS.md](BENCHMARKS.md).
- **Validation:** See `just --list` (`just validate lint`, `just validate features`,
  `just test tiers`, `just test tiers-strict`).

## License

MIT — see [LICENSE](LICENSE).
