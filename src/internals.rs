//! Unstable internal verification and backend inspection hooks for `order-domain`.
//!
//! This facade is gated on the `internals` feature, changes reachability only,
//! and carries no `SemVer` compatibility guarantee (`K5`). Production consumers
//! should rely exclusively on the stable modules (`bounds`, `semigroup`,
//! `quotient`, `eval`, `params`, and `error`).

pub use fgf::Backend;
use fgf::FieldBuffer;

use crate::semigroup::NumericalSemigroup;

/// Required row base and pitch alignment in bytes for [`crate::eval::EvaluationTable`].
pub const EVALUATION_ROW_ALIGN_BYTES: usize = 32;

/// Returns the process-wide finite-field SIMD [`Backend`] resolved by `fgf`.
#[inline]
#[must_use]
pub fn active_backend() -> Backend {
    fgf::backend()
}

/// Returns the resolved [`Backend`] serving bulk row operations for finite field `F`.
#[inline]
#[must_use]
pub fn active_backend_for<F: FieldBuffer>() -> Backend {
    fgf::backend_for::<F>()
}

/// Returns the stable identifier string of [`active_backend`].
#[inline]
#[must_use]
pub fn active_tier_name() -> &'static str {
    fgf::backend().name()
}

/// Returns the stable identifier string of [`active_backend_for`].
#[inline]
#[must_use]
pub fn active_tier_name_for<F: FieldBuffer>() -> &'static str {
    fgf::backend_for::<F>().name()
}

/// Independent brute-force reference oracle for `ν(value) = |{(α, β) ∈ Γ² : α + β == value}|`.
#[must_use]
pub fn brute_force_semigroup_nu(semigroup: &NumericalSemigroup, value: usize) -> usize {
    (0..=value)
        .filter(|&u| semigroup.contains(u) && semigroup.contains(value - u))
        .count()
}
