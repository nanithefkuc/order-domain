//! Multivariate downward-closed monomial grids and Feng–Rao check masks.

use alloc::vec::Vec;
use core::mem::size_of;

use poly_ring::poly::{MonomialOrder, MultiIndex};

use crate::bounds::CheckMask;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_extend_exact, try_reserve_vec};
use crate::params::Limits;

/// Validates a monomial order for use in `order-domain`.
///
/// Rejects [`MonomialOrder::Weighted`] whenever any coordinate weight is zero.
pub(crate) fn validate_order<const R: usize>(order: &MonomialOrder<R>) -> Result<(), Error> {
    if let MonomialOrder::Weighted(weights) = order
        && weights.contains(&0)
    {
        return Err(Error::InvalidOrder {
            reason: "weighted monomial order requires strictly positive weights",
        });
    }
    Ok(())
}

/// Pushes `item` onto `vec`, growing capacity fallibly without exceeding `max_cap`.
pub(crate) fn try_push_capped<T>(
    vec: &mut Vec<T>,
    item: T,
    max_cap: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if vec.len() >= max_cap {
        return Err(Error::ResourceLimit {
            resource: "horizon",
            required: vec.len().saturating_add(1),
            limit: max_cap,
        });
    }
    if vec.len() == vec.capacity() {
        let remaining = max_cap - vec.len();
        let grow = vec.len().max(16).min(remaining);
        try_extend_exact(vec, grow, resource)?;
    }
    vec.push(item);
    Ok(())
}

/// Pushes `item` onto `vec` using fallible capacity growth.
pub(crate) fn try_push_fallible<T>(
    vec: &mut Vec<T>,
    item: T,
    resource: &'static str,
) -> Result<(), Error> {
    if vec.len() == vec.capacity() {
        let grow = vec.len().max(16);
        try_extend_exact(vec, grow, resource)?;
    }
    vec.push(item);
    Ok(())
}

/// Finite downward-closed set of monomials in `R` variables sorted by a [`MonomialOrder`].
///
/// Owns precomputed order-bound counts `nu(gamma) = prod_k (gamma[k] + 1)`
/// and anti-diagonal decomposition pairs `(i, j)` satisfying
/// `monomial(i) + monomial(j) == monomial(idx)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonomialGrid<const R: usize> {
    order: MonomialOrder<R>,
    monomials: Vec<MultiIndex<R>>,
    nu_values: Vec<usize>,
    pair_offsets: Vec<usize>,
    pairs: Vec<(u32, u32)>,
}

impl<const R: usize> MonomialGrid<R> {
    /// Construct the full finite box `0..=max_exponents[k]` across all `R` variables,
    /// sorted ascending under `order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` is [`MonomialOrder::Weighted`] with any
    /// zero weight, [`Error::GeometryOverflow`] if counts or byte sizes overflow,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, or [`Error::ReserveFailed`] on OOM.
    pub fn from_box(
        order: MonomialOrder<R>,
        max_exponents: [usize; R],
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_order(&order)?;
        let mut count = 1_usize;
        for &bound in &max_exponents {
            let axis_len = checked_add(bound, 1, "monomial box axis")?;
            count = checked_mul(count, axis_len, "monomial box size")?;
        }
        limits.check_horizon(count)?;
        let mut monomials = try_reserve_vec(count, "monomial box")?;
        if R == 0 {
            monomials.push(MultiIndex::new([0; R]));
        } else {
            let mut cur = [0_usize; R];
            loop {
                monomials.push(MultiIndex::new(cur));
                if !advance_odometer(&mut cur, &max_exponents) {
                    break;
                }
            }
        }
        Self::from_validated(order, monomials, limits, false)
    }

    /// Construct a graded downward-closed grid `{ u : |u|_1 <= max_total_degree }`
    /// optionally bounded per axis by `max_exponents`, sorted ascending under `order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` has any zero weight,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// arithmetic overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn graded(
        order: MonomialOrder<R>,
        max_total_degree: usize,
        max_exponents: Option<[usize; R]>,
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_order(&order)?;
        let mut monomials = Vec::new();
        let mut cur = [0_usize; R];
        gen_graded::<R>(
            0,
            max_total_degree,
            max_exponents.as_ref(),
            &mut cur,
            &mut monomials,
            limits.max_horizon(),
        )?;
        Self::from_validated(order, monomials, limits, false)
    }

    /// Construct a positively weighted grid `{ u : weights · u <= max_weighted_degree }`
    /// optionally bounded per axis by `max_exponents`, sorted ascending under
    /// [`MonomialOrder::Weighted`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if any weight is zero,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// arithmetic overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn weighted(
        weights: [usize; R],
        max_weighted_degree: usize,
        max_exponents: Option<[usize; R]>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let order = MonomialOrder::Weighted(weights);
        validate_order(&order)?;
        let mut monomials = Vec::new();
        let mut cur = [0_usize; R];
        gen_weighted::<R>(
            0,
            max_weighted_degree,
            &weights,
            max_exponents.as_ref(),
            &mut cur,
            &mut monomials,
            limits.max_horizon(),
        )?;
        Self::from_validated(order, monomials, limits, false)
    }

    /// Construct a grid from an arbitrary finite downward-closed set of monomials,
    /// coalescing duplicates and sorting ascending under `order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` has any zero weight or `monomials` is
    /// not downward-closed, [`Error::ResourceLimit`] if `limits` are exceeded,
    /// [`Error::GeometryOverflow`] on overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn from_monomials(
        order: MonomialOrder<R>,
        monomials: &[MultiIndex<R>],
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_order(&order)?;
        let mut cloned = try_reserve_vec(monomials.len(), "monomial grid items")?;
        cloned.extend_from_slice(monomials);
        Self::from_validated(order, cloned, limits, true)
    }

    fn from_validated(
        order: MonomialOrder<R>,
        mut monomials: Vec<MultiIndex<R>>,
        limits: Limits,
        verify_downward_closed: bool,
    ) -> Result<Self, Error> {
        monomials.sort_by(|a, b| order.compare(a, b));
        monomials.dedup();
        let len = monomials.len();
        limits.check_horizon(len)?;
        if u32::try_from(len).is_err() {
            return Err(Error::GeometryOverflow {
                resource: "monomial grid u32 index",
            });
        }

        if verify_downward_closed {
            for exp in &monomials {
                for axis in 0..R {
                    let val = exp.exponents()[axis];
                    if val > 0 {
                        let mut pred = *exp.exponents();
                        pred[axis] = val - 1;
                        let pred_idx = MultiIndex::new(pred);
                        if monomials
                            .binary_search_by(|probe| order.compare(probe, &pred_idx))
                            .is_err()
                        {
                            return Err(Error::InvalidOrder {
                                reason: "monomial grid is not downward-closed",
                            });
                        }
                    }
                }
            }
        }

        let mut nu_values = try_reserve_vec(len, "monomial grid nu values")?;
        let mut total_pairs = 0_usize;
        for exp in &monomials {
            let nu = compute_nu(exp)?;
            nu_values.push(nu);
            total_pairs = checked_add(total_pairs, nu, "monomial grid total pairs")?;
        }
        limits.check_relations(total_pairs)?;

        let monomials_bytes = checked_mul(len, size_of::<MultiIndex<R>>(), "monomial grid bytes")?;
        let nu_bytes = checked_mul(len, size_of::<usize>(), "monomial grid nu bytes")?;
        let offsets_len = checked_add(len, 1, "monomial grid pair offset count")?;
        let offsets_bytes = checked_mul(
            offsets_len,
            size_of::<usize>(),
            "monomial grid offset bytes",
        )?;
        let pairs_bytes = checked_mul(
            total_pairs,
            size_of::<(u32, u32)>(),
            "monomial grid pair bytes",
        )?;
        let total_bytes = checked_add(
            checked_add(monomials_bytes, nu_bytes, "monomial grid bytes")?,
            checked_add(offsets_bytes, pairs_bytes, "monomial grid bytes")?,
            "monomial grid total bytes",
        )?;
        limits.check_workspace_bytes(total_bytes)?;

        let PairTable {
            offsets: pair_offsets,
            pairs,
        } = build_anti_diagonal_pairs(&order, &monomials, offsets_len, total_pairs)?;

        Ok(Self {
            order,
            monomials,
            nu_values,
            pair_offsets,
            pairs,
        })
    }

    pub(crate) fn heap_bytes(&self) -> Result<usize, Error> {
        let len = self.monomials.len();
        let m_bytes = checked_mul(len, size_of::<MultiIndex<R>>(), "monomial grid bytes")?;
        let nu_bytes = checked_mul(len, size_of::<usize>(), "monomial grid nu bytes")?;
        let off_bytes = checked_mul(
            self.pair_offsets.len(),
            size_of::<usize>(),
            "monomial grid offset bytes",
        )?;
        let pair_bytes = checked_mul(
            self.pairs.len(),
            size_of::<(u32, u32)>(),
            "monomial grid pair bytes",
        )?;
        checked_add(
            checked_add(m_bytes, nu_bytes, "monomial grid bytes")?,
            checked_add(off_bytes, pair_bytes, "monomial grid bytes")?,
            "monomial grid total bytes",
        )
    }

    /// Monomial ordering governing this grid.
    #[must_use]
    pub const fn order(&self) -> &MonomialOrder<R> {
        &self.order
    }

    /// Number of monomials in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.monomials.len()
    }

    /// Returns `true` when the grid contains zero monomials.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.monomials.is_empty()
    }

    /// Returns the monomial at `idx` in sorted order.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    #[must_use]
    #[track_caller]
    pub fn monomial(&self, idx: usize) -> &MultiIndex<R> {
        assert!(
            idx < self.monomials.len(),
            "MonomialGrid::monomial: index {idx} out of bounds for grid of length {}",
            self.monomials.len()
        );
        &self.monomials[idx]
    }

    /// Full slice of monomials sorted ascending under [`Self::order`].
    #[must_use]
    pub fn monomials(&self) -> &[MultiIndex<R>] {
        &self.monomials
    }

    /// Binary-searches the grid for `monomial` under [`Self::order`].
    #[must_use]
    pub fn index_of(&self, monomial: &MultiIndex<R>) -> Option<usize> {
        self.monomials
            .binary_search_by(|probe| self.order.compare(probe, monomial))
            .ok()
    }

    /// Order-bound count `nu(gamma) = prod_k (gamma[k] + 1)` of `monomial(idx)`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    #[must_use]
    #[track_caller]
    pub fn nu(&self, idx: usize) -> usize {
        assert!(
            idx < self.nu_values.len(),
            "MonomialGrid::nu: index {idx} out of bounds for grid of length {}",
            self.nu_values.len()
        );
        self.nu_values[idx]
    }

    /// All ordered pairs `(i, j)` in the grid such that `monomial(i) + monomial(j) == monomial(idx)`.
    ///
    /// Pairs are sorted ascending by `(i, j)`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    #[must_use]
    #[track_caller]
    pub fn anti_diagonal_pairs(&self, idx: usize) -> &[(u32, u32)] {
        assert!(
            idx < self.monomials.len(),
            "MonomialGrid::anti_diagonal_pairs: index {idx} out of bounds for grid of length {}",
            self.monomials.len()
        );
        &self.pairs[self.pair_offsets[idx]..self.pair_offsets[idx + 1]]
    }

    /// Exact Feng–Rao order distance $d_{\text{FR}}(\mathcal{K}) = \min_{i \notin \mathcal{K}} \nu(i)$
    /// over `0..self.len()`.
    ///
    /// When every position in a non-empty grid is marked known, returns `self.len() + 1`
    /// (the trivial zero-codeword bound strictly exceeding all grid $\nu$ values); when the
    /// grid itself is empty, returns `0`.
    ///
    /// # Panics
    ///
    /// Panics if `checks.horizon() != self.len()`.
    #[must_use]
    #[track_caller]
    pub fn feng_rao_distance(&self, checks: &CheckMask) -> usize {
        assert_eq!(
            checks.horizon(),
            self.len(),
            "MonomialGrid::feng_rao_distance: check mask horizon {} does not match grid length {}",
            checks.horizon(),
            self.len()
        );
        if self.is_empty() {
            return 0;
        }
        let mut best = usize::MAX;
        for (idx, &nu) in self.nu_values.iter().enumerate() {
            if !checks.contains(idx) {
                best = best.min(nu);
            }
        }
        if best == usize::MAX {
            self.len().saturating_add(1)
        } else {
            best
        }
    }

    /// Build a Reed–Muller parity-check mask marking every monomial with total degree
    /// `<= max_check_degree` known.
    ///
    /// For `RM_q(r, R)` over a box grid `[0, q - 1]^R`, the dual check-degree bound is
    /// `max_check_degree = R * (q - 1) - 1 - r` (with empty mask when `r >= R * (q - 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if mask storage cannot be allocated.
    pub fn reed_muller_check_mask(&self, max_check_degree: usize) -> Result<CheckMask, Error> {
        reed_muller_check_mask(self, max_check_degree)
    }

    /// Build a hyperbolic parity-check mask marking every monomial with
    /// `nu(alpha) = prod_k (alpha[k] + 1) < target_distance` known.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if mask storage cannot be allocated.
    pub fn hyperbolic_check_mask(&self, target_distance: usize) -> Result<CheckMask, Error> {
        hyperbolic_check_mask(self, target_distance)
    }
}

/// Build a Reed–Muller parity-check mask on `grid` marking every monomial with total degree
/// `<= max_check_degree` known.
///
/// For `RM_q(r, R)` over `[0, q - 1]^R`, pass `max_check_degree = R * (q - 1) - 1 - r`
/// (or an empty [`CheckMask`] when `r >= R * (q - 1)`).
///
/// # Errors
///
/// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if mask storage cannot be allocated.
pub fn reed_muller_check_mask<const R: usize>(
    grid: &MonomialGrid<R>,
    max_check_degree: usize,
) -> Result<CheckMask, Error> {
    let limit = max_check_degree as u128;
    let mut indices = Vec::new();
    for (idx, exp) in grid.monomials().iter().enumerate() {
        if exp.total_degree() <= limit {
            try_push_fallible(&mut indices, idx, "reed-muller check mask indices")?;
        }
    }
    CheckMask::from_indices(grid.len(), &indices)
}

/// Build a hyperbolic parity-check mask on `grid` marking every monomial with
/// `nu(alpha) = prod_k (alpha[k] + 1) < target_distance` known.
///
/// # Errors
///
/// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if mask storage cannot be allocated.
pub fn hyperbolic_check_mask<const R: usize>(
    grid: &MonomialGrid<R>,
    target_distance: usize,
) -> Result<CheckMask, Error> {
    let mut indices = Vec::new();
    for idx in 0..grid.len() {
        if grid.nu(idx) < target_distance {
            try_push_fallible(&mut indices, idx, "hyperbolic check mask indices")?;
        }
    }
    CheckMask::from_indices(grid.len(), &indices)
}

fn lookup_u32<const R: usize>(
    order: &MonomialOrder<R>,
    monomials: &[MultiIndex<R>],
    target: &MultiIndex<R>,
) -> Result<u32, Error> {
    let idx = monomials
        .binary_search_by(|probe| order.compare(probe, target))
        .map_err(|_| Error::InvalidOrder {
            reason: "monomial grid is not downward-closed",
        })?;
    u32::try_from(idx).map_err(|_| Error::GeometryOverflow {
        resource: "monomial grid u32 index",
    })
}

struct PairTable {
    offsets: Vec<usize>,
    pairs: Vec<(u32, u32)>,
}

fn build_anti_diagonal_pairs<const R: usize>(
    order: &MonomialOrder<R>,
    monomials: &[MultiIndex<R>],
    offsets_len: usize,
    total_pairs: usize,
) -> Result<PairTable, Error> {
    let mut pair_offsets = try_reserve_vec(offsets_len, "monomial grid pair offsets")?;
    let mut pairs = try_reserve_vec(total_pairs, "monomial grid anti-diagonal pairs")?;

    for gamma in monomials {
        let start = pairs.len();
        pair_offsets.push(start);
        if R == 0 {
            pairs.push((0, 0));
        } else {
            let gamma_exps = gamma.exponents();
            let mut alpha = [0_usize; R];
            loop {
                let mut beta = [0_usize; R];
                for axis in 0..R {
                    beta[axis] = gamma_exps[axis] - alpha[axis];
                }
                let i = lookup_u32(order, monomials, &MultiIndex::new(alpha))?;
                let j = lookup_u32(order, monomials, &MultiIndex::new(beta))?;
                pairs.push((i, j));
                if !advance_odometer(&mut alpha, gamma_exps) {
                    break;
                }
            }
            pairs[start..].sort_unstable();
        }
    }
    pair_offsets.push(pairs.len());
    Ok(PairTable {
        offsets: pair_offsets,
        pairs,
    })
}

fn compute_nu<const R: usize>(exp: &MultiIndex<R>) -> Result<usize, Error> {
    let mut nu = 1_usize;
    for &e in exp.exponents() {
        let factor = checked_add(e, 1, "monomial nu factor")?;
        nu = checked_mul(nu, factor, "monomial nu product")?;
    }
    Ok(nu)
}

fn advance_odometer<const R: usize>(cur: &mut [usize; R], bounds: &[usize; R]) -> bool {
    for axis in (0..R).rev() {
        if cur[axis] < bounds[axis] {
            cur[axis] += 1;
            return true;
        }
        cur[axis] = 0;
    }
    false
}

fn gen_graded<const R: usize>(
    axis: usize,
    remaining: usize,
    caps: Option<&[usize; R]>,
    cur: &mut [usize; R],
    out: &mut Vec<MultiIndex<R>>,
    max_horizon: usize,
) -> Result<(), Error> {
    if axis == R {
        return try_push_capped(
            out,
            MultiIndex::new(*cur),
            max_horizon,
            "graded monomial grid",
        );
    }
    let max_e = match caps {
        Some(bounds) => remaining.min(bounds[axis]),
        None => remaining,
    };
    for val in 0..=max_e {
        cur[axis] = val;
        gen_graded(axis + 1, remaining - val, caps, cur, out, max_horizon)?;
    }
    cur[axis] = 0;
    Ok(())
}

fn gen_weighted<const R: usize>(
    axis: usize,
    remaining_weight: usize,
    weights: &[usize; R],
    caps: Option<&[usize; R]>,
    cur: &mut [usize; R],
    out: &mut Vec<MultiIndex<R>>,
    max_horizon: usize,
) -> Result<(), Error> {
    if axis == R {
        return try_push_capped(
            out,
            MultiIndex::new(*cur),
            max_horizon,
            "weighted monomial grid",
        );
    }
    let weight = weights[axis];
    let mut max_e = remaining_weight / weight;
    if let Some(bounds) = caps {
        max_e = max_e.min(bounds[axis]);
    }
    for val in 0..=max_e {
        cur[axis] = val;
        gen_weighted(
            axis + 1,
            remaining_weight - val * weight,
            weights,
            caps,
            cur,
            out,
            max_horizon,
        )?;
    }
    cur[axis] = 0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use poly_ring::poly::{MonomialOrder, MultiIndex};

    use super::{MonomialGrid, hyperbolic_check_mask, reed_muller_check_mask};
    use crate::bounds::CheckMask;
    use crate::error::Error;
    use crate::params::Limits;

    #[test]
    fn zero_weight_is_rejected_everywhere() {
        let limits = Limits::default();
        assert!(matches!(
            MonomialGrid::from_box(MonomialOrder::Weighted([1, 0]), [2, 2], limits),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            MonomialGrid::graded(MonomialOrder::Weighted([0, 2]), 2, None, limits),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            MonomialGrid::weighted([2, 0, 1], 4, None, limits),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            MonomialGrid::from_monomials(
                MonomialOrder::Weighted([0, 1]),
                &[MultiIndex::new([0, 0])],
                limits
            ),
            Err(Error::InvalidOrder { .. })
        ));
    }

    #[test]
    fn weighted_grid_orders_and_anti_diagonal_pairs() {
        let grid = MonomialGrid::weighted([2, 3], 6, None, Limits::default()).expect("weighted");
        assert!(!grid.is_empty());
        // Weights: [0,0]=0, [1,0]=2, [0,1]=3, [2,0]=4, [1,1]=5, [3,0]=6, [0,2]=6.
        // Note [0,2] > [3,0] under poly-ring tie-break (larger Y wins).
        assert_eq!(grid.len(), 7);
        assert_eq!(grid.monomial(0), &MultiIndex::new([0, 0]));
        assert_eq!(grid.monomial(5), &MultiIndex::new([3, 0]));
        assert_eq!(grid.monomial(6), &MultiIndex::new([0, 2]));
        assert_eq!(grid.index_of(&MultiIndex::new([1, 1])), Some(4));
        assert_eq!(grid.index_of(&MultiIndex::new([0, 3])), None);
        assert_eq!(grid.nu(4), 4);
        assert_eq!(grid.anti_diagonal_pairs(4).len(), 4);
        for &(i, j) in grid.anti_diagonal_pairs(4) {
            let sum = grid
                .monomial(i as usize)
                .checked_add(grid.monomial(j as usize));
            assert_eq!(sum.as_ref(), Some(grid.monomial(4)));
        }
    }

    #[test]
    fn non_downward_closed_monomial_set_is_rejected() {
        let err = MonomialGrid::from_monomials(
            MonomialOrder::GradedLex,
            &[MultiIndex::new([0, 0]), MultiIndex::new([2, 0])],
            Limits::default(),
        );
        assert!(matches!(err, Err(Error::InvalidOrder { .. })));
    }

    #[test]
    fn reed_muller_and_hyperbolic_masks_match_feng_rao_distances() {
        // RM_2(1, 4): q=2, R=4, r=1 => check degree <= 4*1 - 1 - 1 = 2, d_FR = 8.
        let rm_grid =
            MonomialGrid::from_box(MonomialOrder::GradedLex, [1, 1, 1, 1], Limits::default())
                .expect("rm box");
        let rm_mask = reed_muller_check_mask(&rm_grid, 2).expect("rm mask");
        assert_eq!(rm_mask.check_count(), 11);
        assert_eq!(rm_grid.feng_rao_distance(&rm_mask), 8);
        assert_eq!(rm_grid.reed_muller_check_mask(2).expect("method"), rm_mask);

        // 2D hyperbolic over GF(4): [0, 3]^2, target d = 8.
        let hyp_grid = MonomialGrid::from_box(MonomialOrder::GradedLex, [3, 3], Limits::default())
            .expect("hyp box");
        let hyp_mask = hyperbolic_check_mask(&hyp_grid, 8).expect("hyp mask");
        assert_eq!(hyp_grid.feng_rao_distance(&hyp_mask), 8);
        assert_eq!(hyp_grid.hyperbolic_check_mask(8).expect("method"), hyp_mask);
        // Check that (3, 1) has nu = 4 * 2 = 8 (unknown), whereas (2, 1) has nu = 3 * 2 = 6 (known).
        let idx_3_1 = hyp_grid.index_of(&MultiIndex::new([3, 1])).expect("3,1");
        let idx_2_1 = hyp_grid.index_of(&MultiIndex::new([2, 1])).expect("2,1");
        assert!(!hyp_mask.contains(idx_3_1));
        assert!(hyp_mask.contains(idx_2_1));

        // Empty mask => d_FR = 1; all known => len + 1.
        let empty = CheckMask::from_indices(hyp_grid.len(), &[]).expect("empty");
        assert_eq!(hyp_grid.feng_rao_distance(&empty), 1);
        let full = CheckMask::contiguous(hyp_grid.len()).expect("full");
        assert_eq!(hyp_grid.feng_rao_distance(&full), hyp_grid.len() + 1);
    }

    #[test]
    fn limits_reject_oversized_grids() {
        let small_horizon = Limits::default().with_max_horizon(5);
        assert!(matches!(
            MonomialGrid::from_box(MonomialOrder::Lex, [2, 2], small_horizon),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));
        assert!(matches!(
            MonomialGrid::graded(MonomialOrder::<2>::GradedLex, 3, None, small_horizon),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));

        let small_rels = Limits::default().with_max_relations(10);
        assert!(matches!(
            MonomialGrid::from_box(MonomialOrder::GradedLex, [2, 2], small_rels),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));

        let tiny_bytes = Limits::default().with_max_workspace_bytes(16);
        assert!(matches!(
            MonomialGrid::from_box(MonomialOrder::GradedLex, [1, 1], tiny_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));

        // Huge box overflows usize.
        assert!(matches!(
            MonomialGrid::from_box(MonomialOrder::Lex, [usize::MAX, 1], Limits::default()),
            Err(Error::GeometryOverflow { .. })
        ));
    }

    #[test]
    fn graded_with_caps_and_dedup_from_monomials() {
        let g = MonomialGrid::graded(MonomialOrder::GradedLex, 3, Some([2, 1]), Limits::default())
            .expect("capped graded");
        // [0,0], [0,1], [1,0], [1,1], [2,0], [2,1] => 6 monomials.
        assert_eq!(g.len(), 6);

        let w = MonomialGrid::weighted([1, 2], 3, Some([2, 1]), Limits::default())
            .expect("capped weighted");
        assert_eq!(w.len(), 5);

        // Deduplicates and sorts unsorted input.
        let mons = [
            MultiIndex::new([0, 1]),
            MultiIndex::new([0, 0]),
            MultiIndex::new([0, 1]),
            MultiIndex::new([1, 0]),
        ];
        let dedup = MonomialGrid::from_monomials(MonomialOrder::Lex, &mons, Limits::default())
            .expect("dedup");
        assert_eq!(dedup.len(), 3);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn monomial_oob_panics() {
        let g = MonomialGrid::from_box(MonomialOrder::Lex, [1], Limits::default()).expect("box");
        let _ = g.monomial(2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn nu_oob_panics() {
        let g = MonomialGrid::from_box(MonomialOrder::Lex, [1], Limits::default()).expect("box");
        let _ = g.nu(2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn pairs_oob_panics() {
        let g = MonomialGrid::from_box(MonomialOrder::Lex, [1], Limits::default()).expect("box");
        let _ = g.anti_diagonal_pairs(2);
    }

    #[test]
    #[should_panic(expected = "does not match grid length")]
    fn feng_rao_distance_mismatched_horizon_panics() {
        let g = MonomialGrid::from_box(MonomialOrder::Lex, [1], Limits::default()).expect("box");
        let mask = CheckMask::contiguous(3).expect("mask");
        let _ = g.feng_rao_distance(&mask);
    }

    #[test]
    fn zero_variable_constant_ring_grid() {
        let grid = MonomialGrid::from_box(MonomialOrder::Weighted([]), [], Limits::default())
            .expect("R=0");
        assert_eq!(grid.len(), 1);
        assert_eq!(grid.nu(0), 1);
        assert_eq!(grid.anti_diagonal_pairs(0), &[(0, 0)]);

        let empty_grid =
            MonomialGrid::<2>::from_monomials(MonomialOrder::Lex, &[], Limits::default())
                .expect("empty");
        assert!(empty_grid.is_empty());
        assert_eq!(empty_grid.feng_rao_distance(&CheckMask::empty()), 0);
    }
}
