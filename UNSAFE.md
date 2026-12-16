# `order-domain` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root
([`src/lib.rs`](src/lib.rs)) and owns zero `unsafe`: all finite-field vector
operations are delegated to `fgf`, dense linear algebra for FGLM conversion
lives in `gfm`, and sparse multivariate polynomials and monomial orders come from
`poly-ring`. Benchmark targets in `benches/` (`order_domain`) also enforce
`#![forbid(unsafe_code)]`.

The sole `unsafe` residue in the repository is the trait-mandated `GlobalAlloc`
surface of the test-only failure injector in `tests/alloc_failures.rs`. It
carries a per-item `#[allow(unsafe_code)]` with adjacent `SINCE–THUS` safety
proofs, forwards unchanged pointers and layouts to `std::alloc::System`, uses
thread-local `FAIL_AFTER` gating so sibling tests are unaffected, and disables
failure injection while unwinding (`std::thread::panicking()`) so assertion
failures remain visible. Any new `unsafe` requires a per-item
`#[allow(unsafe_code)]`, a `SINCE–THUS` proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/alloc_failures.rs`: `FailingAllocator` (`GlobalAlloc`) | Test-only refusal gate for `try_reserve*` (`Error::ReserveFailed`) propagation and leak-free drop of partially initialized structures. Refuses only when the thread-local gate reaches `0` and never while unwinding; otherwise forwards unchanged pointers and layouts to `std::alloc::System`. |

`MIRI` is empty (`MIRI=""` in `scripts/common.sh`): the library owns no `unsafe`,
so `just validate miri` reports and skips.
