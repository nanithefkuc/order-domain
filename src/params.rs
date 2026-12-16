//! Resource limits gating structure construction in `order-domain`.

use crate::error::Error;

/// Default maximum syndrome/basis horizon supported without explicit override.
pub const DEFAULT_MAX_HORIZON: usize = 65_536;
/// Default maximum relation/pair entries stored without explicit override.
pub const DEFAULT_MAX_RELATIONS: usize = 1_048_576;
/// Default maximum byte budget for workspace matrices and packed tables.
pub const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Resource ceilings gating buffer allocation, Gröbner reduction, and relation storage.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    max_horizon: usize,
    max_relations: usize,
    max_workspace_bytes: usize,
}

impl Limits {
    /// Construct explicit resource ceilings for `order-domain` operations.
    #[must_use]
    pub const fn new(max_horizon: usize, max_relations: usize, max_workspace_bytes: usize) -> Self {
        Self {
            max_horizon,
            max_relations,
            max_workspace_bytes,
        }
    }

    /// Maximum allowed horizon / basis element count.
    #[must_use]
    pub const fn max_horizon(&self) -> usize {
        self.max_horizon
    }

    /// Maximum allowed relation / CSR entry count.
    #[must_use]
    pub const fn max_relations(&self) -> usize {
        self.max_relations
    }

    /// Maximum allowed heap allocation in bytes for workspace and table buffers.
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }

    /// Override `max_horizon`, returning the updated limits.
    #[must_use]
    pub const fn with_max_horizon(mut self, max_horizon: usize) -> Self {
        self.max_horizon = max_horizon;
        self
    }

    /// Override `max_relations`, returning the updated limits.
    #[must_use]
    pub const fn with_max_relations(mut self, max_relations: usize) -> Self {
        self.max_relations = max_relations;
        self
    }

    /// Override `max_workspace_bytes`, returning the updated limits.
    #[must_use]
    pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    pub(crate) const fn check_horizon(&self, required: usize) -> Result<(), Error> {
        if required > self.max_horizon {
            Err(Error::ResourceLimit {
                resource: "horizon",
                required,
                limit: self.max_horizon,
            })
        } else {
            Ok(())
        }
    }

    pub(crate) const fn check_relations(&self, required: usize) -> Result<(), Error> {
        if required > self.max_relations {
            Err(Error::ResourceLimit {
                resource: "relations",
                required,
                limit: self.max_relations,
            })
        } else {
            Ok(())
        }
    }

    pub(crate) const fn check_workspace_bytes(&self, required: usize) -> Result<(), Error> {
        if required > self.max_workspace_bytes {
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                required,
                limit: self.max_workspace_bytes,
            })
        } else {
            Ok(())
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_HORIZON,
            DEFAULT_MAX_RELATIONS,
            DEFAULT_MAX_WORKSPACE_BYTES,
        )
    }
}
