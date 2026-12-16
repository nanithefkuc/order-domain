//! Numerical semigroups and Apéry `Fq[x]`-module algebras.
//!
//! This module provides time-invariant structural descriptors for one-point
//! algebraic-geometry order domains whose value semigroup is a numerical
//! semigroup `Γ ⊆ ℕ₀`:
//!
//! - [`NumericalSemigroup`] — validated generator set, Apéry set, Frobenius
//!   number, genus, conductor, bidirectional nongap tables, exact order-bound
//!   pair counts `ν(γ)`, dual Feng–Rao distances, and improved check masks.
//! - [`AperyTerm`] and [`AperyRelations`] — canonical pairwise expansions
//!   `ψ_{r1} · ψ_{r2} = Σ c · x^{k3} · ψ_{r3}` over an Apéry module basis
//!   with leading terms first and verified associativity.
//! - [`DecompositionStep`] and [`SemigroupAlgebra`] — multiplicative structure
//!   supporting both the compact Apéry module presentation and general sparse
//!   generator CSR tables with one-step decompositions and normal-form
//!   multiplication.

mod algebra;
mod apery;
mod numerical;

pub use algebra::{DecompositionStep, SemigroupAlgebra};
pub use apery::{AperyRelations, AperyTerm};
pub use numerical::NumericalSemigroup;
