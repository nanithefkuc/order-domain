//! Known-syndrome index sets for contiguous and non-contiguous check masks.

use alloc::vec::Vec;

use crate::error::Error;
use crate::geometry::{try_vec_with_elem, try_reserve_vec};

/// Bitset and sorted index list of known syndrome positions in `0..horizon`.
///
/// Supports both contiguous checks (`0..horizon`, as in Reed–Solomon and
/// standard one-point AG codes) and sparse non-contiguous checks (as in
/// hyperbolic codes and Feng–Rao improved codes $\tilde{C}(d)$).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckMask {
    horizon: usize,
    words: Vec<u64>,
    indices: Vec<usize>,
}

impl CheckMask {
    /// Construct an empty check mask with horizon zero.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            horizon: 0,
            words: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Construct a contiguous check mask marking every index in `0..horizon` known.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if storage cannot be allocated.
    pub fn contiguous(horizon: usize) -> Result<Self, Error> {
        let word_count = horizon.div_ceil(64);
        let mut words = try_vec_with_elem(u64::MAX, word_count, "check mask words")?;
        let rem = horizon & 63;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1_u64 << rem) - 1;
            }
        }
        let mut indices = try_reserve_vec(horizon, "check mask indices")?;
        for idx in 0..horizon {
            indices.push(idx);
        }
        Ok(Self {
            horizon,
            words,
            indices,
        })
    }

    /// Construct a check mask over `0..horizon` from arbitrary known indices.
    ///
    /// Duplicate indices are coalesced; stored [`Self::known_indices`] are
    /// strictly ascending.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCheckMask`] if any index satisfies `index >= horizon`,
    /// or [`Error::ReserveFailed`] / [`Error::GeometryOverflow`] on OOM.
    pub fn from_indices(horizon: usize, raw_indices: &[usize]) -> Result<Self, Error> {
        let word_count = horizon.div_ceil(64);
        let mut words = try_vec_with_elem(0_u64, word_count, "check mask words")?;
        let mut unique = 0_usize;
        for &idx in raw_indices {
            if idx >= horizon {
                return Err(Error::InvalidCheckMask {
                    reason: "check index exceeds horizon",
                });
            }
            let w = &mut words[idx >> 6];
            let bit = 1_u64 << (idx & 63);
            if (*w & bit) == 0 {
                *w |= bit;
                unique += 1;
            }
        }
        let mut indices = try_reserve_vec(unique, "check mask indices")?;
        for (word_idx, &word) in words.iter().enumerate() {
            let mut bits = word;
            let base = word_idx << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                indices.push(base + tz);
                bits &= bits - 1;
            }
        }
        Ok(Self {
            horizon,
            words,
            indices,
        })
    }

    /// Construct a check mask from a boolean indicator slice of length `horizon`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] / [`Error::GeometryOverflow`] if storage cannot be allocated.
    pub fn from_mask(mask: &[bool]) -> Result<Self, Error> {
        let horizon = mask.len();
        let word_count = horizon.div_ceil(64);
        let mut words = try_vec_with_elem(0_u64, word_count, "check mask words")?;
        let mut count = 0_usize;
        for (idx, &known) in mask.iter().enumerate() {
            if known {
                words[idx >> 6] |= 1_u64 << (idx & 63);
                count += 1;
            }
        }
        let mut indices = try_reserve_vec(count, "check mask indices")?;
        for (idx, &known) in mask.iter().enumerate() {
            if known {
                indices.push(idx);
            }
        }
        Ok(Self {
            horizon,
            words,
            indices,
        })
    }

    /// Exclusive ambient index horizon of this mask (`0..horizon`).
    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.horizon
    }

    /// Number of known positions in [`Self::known_indices`].
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.indices.len()
    }

    /// Whether zero positions are marked known.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns `true` iff `index < self.horizon()` and `index` is marked known.
    #[must_use]
    pub fn contains(&self, index: usize) -> bool {
        if index >= self.horizon {
            return false;
        }
        (self.words[index >> 6] >> (index & 63)) & 1 != 0
    }

    /// Strictly ascending list of known positions in `0..horizon`.
    #[must_use]
    pub fn known_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Largest known position, or `None` when [`Self::is_empty`] is `true`.
    #[must_use]
    pub fn max_known_index(&self) -> Option<usize> {
        self.indices.last().copied()
    }

    /// Raw packed 64-bit word slice covering `0..horizon`.
    #[allow(dead_code)]
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::CheckMask;
    use crate::error::Error;

    #[test]
    fn empty_contiguous_and_sparse_masks() {
        let e = CheckMask::empty();
        assert_eq!(e.horizon(), 0);
        assert_eq!(e.check_count(), 0);
        assert!(e.is_empty());
        assert!(!e.contains(0));
        assert_eq!(e.max_known_index(), None);

        let c = CheckMask::contiguous(65).expect("contiguous");
        assert_eq!(c.horizon(), 65);
        assert_eq!(c.check_count(), 65);
        assert!(c.contains(0));
        assert!(c.contains(64));
        assert!(!c.contains(65));
        assert_eq!(c.max_known_index(), Some(64));

        let s = CheckMask::from_indices(10, &[7, 2, 7, 0]).expect("sparse");
        assert_eq!(s.known_indices(), &[0, 2, 7]);
        assert!(s.contains(2));
        assert!(!s.contains(3));
        assert_eq!(s.max_known_index(), Some(7));

        let m = CheckMask::from_mask(&[false, true, false, true]).expect("mask");
        assert_eq!(m.horizon(), 4);
        assert_eq!(m.known_indices(), &[1, 3]);

        assert!(matches!(
            CheckMask::from_indices(4, &[4]),
            Err(Error::InvalidCheckMask { .. })
        ));
    }
}
