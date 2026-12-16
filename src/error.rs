//! Typed error definitions for `order-domain`.

use core::error::Error as CoreError;
use core::fmt;

/// Failure returned by `order-domain` construction, validation, or bound queries.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A byte count, index, monomial count, or buffer layout overflows `usize`.
    GeometryOverflow {
        /// Static description of the overflowing resource.
        resource: &'static str,
    },
    /// Heap buffer reservation failed for `bytes`.
    ReserveFailed {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// Demand exceeded a configured [`crate::params::Limits`] bound.
    ResourceLimit {
        /// Name of the bounded resource.
        resource: &'static str,
        /// Required amount for the operation.
        required: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// Numerical semigroup generators or structure failed validation.
    InvalidSemigroup {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// Monomial ordering or grid structure failed validation.
    InvalidOrder {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// Multiplicative relation or Apéry expansion failed consistency or order checks.
    InvalidRelation {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// General order table failed row/column monotonicity or expansion invariants.
    InvalidOrderTable {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// Known-syndrome [`crate::bounds::CheckMask`] is malformed or incompatible.
    InvalidCheckMask {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// [`crate::eval::EvaluationTable`] geometry, alignment, or relation check failed.
    InvalidEvaluationTable {
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// Ideal quotient has infinite vector-space dimension (no pure univariate power leading term per variable).
    NotZeroDimensional,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { resource } => {
                write!(formatter, "geometry overflow computing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(formatter, "failed to reserve {bytes} bytes")
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => {
                write!(
                    formatter,
                    "{resource} requires {required}, exceeding configured limit {limit}"
                )
            }
            Self::InvalidSemigroup { reason } => write!(formatter, "invalid semigroup: {reason}"),
            Self::InvalidOrder { reason } => write!(formatter, "invalid monomial order: {reason}"),
            Self::InvalidRelation { reason } => {
                write!(formatter, "invalid algebra relation: {reason}")
            }
            Self::InvalidOrderTable { reason } => {
                write!(formatter, "invalid order table: {reason}")
            }
            Self::InvalidCheckMask { reason } => write!(formatter, "invalid check mask: {reason}"),
            Self::InvalidEvaluationTable { reason } => {
                write!(formatter, "invalid evaluation table: {reason}")
            }
            Self::NotZeroDimensional => {
                write!(formatter, "ideal quotient is not zero-dimensional")
            }
        }
    }
}

impl CoreError for Error {}

#[cfg(test)]
mod tests {
    use alloc::format;

    use super::Error;

    #[test]
    fn error_display_covers_all_variants() {
        let cases = [
            Error::GeometryOverflow { resource: "bytes" },
            Error::ReserveFailed { bytes: 1024 },
            Error::ResourceLimit {
                resource: "horizon",
                required: 100,
                limit: 64,
            },
            Error::InvalidSemigroup {
                reason: "empty generators",
            },
            Error::InvalidOrder {
                reason: "zero weight",
            },
            Error::InvalidRelation {
                reason: "non-associative",
            },
            Error::InvalidOrderTable {
                reason: "not row-monotone",
            },
            Error::InvalidCheckMask {
                reason: "out of range",
            },
            Error::InvalidEvaluationTable {
                reason: "row mismatch",
            },
            Error::NotZeroDimensional,
        ];
        for err in cases {
            assert!(!format!("{err}").is_empty());
        }
    }
}
