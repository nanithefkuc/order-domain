//! Order-domain structures over finite fields for algebraic coding and
//! Gröbner-basis decoding.
//!
//! `order-domain` owns the time-invariant algebraic and combinatorial
//! structures consumed by decoding engines:
//!
//! - [`bounds`] — non-contiguous known-syndrome [`bounds::CheckMask`] bitsets,
//!   general well-behaving and weakly well-behaving [`bounds::OrderTable`]s,
//!   and exact Feng–Rao order distance calculation.
//! - [`semigroup`] — numerical semigroups [`semigroup::NumericalSemigroup`],
//!   pairwise [`semigroup::AperyRelations`], and [`semigroup::SemigroupAlgebra`]
//!   $\mathbb{F}_q[x]$-module tables.
//! - [`quotient`] — multivariate [`quotient::MonomialGrid`], reduced
//!   Gröbner bases and FGLM conversion ([`quotient::GroebnerBasis`]), and
//!   affine quotient reductions ([`quotient::AffineQuotient`]).
//! - [`eval`] — 32-byte-pitched basis-major [`eval::EvaluationTable`] over
//!   any [`fgf::FieldBuffer`] finite field.
//!
//! All library code is `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`,
//! composing `fgf`, `gfm`, and `poly-ring` without re-implementing finite-field
//! kernels or dense linear algebra.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod geometry;

pub mod bounds;
pub mod error;
pub mod eval;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod params;
pub mod quotient;
pub mod semigroup;
