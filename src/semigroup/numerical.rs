//! Numerical semigroups, Apéry sets, and one-point Feng–Rao distance bounds.

use alloc::vec::Vec;
use core::mem::size_of;

use crate::bounds::CheckMask;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec, try_vec_with_elem};
use crate::params::Limits;

const GAP_SENTINEL: usize = usize::MAX;
const DENSE_BELOW_CONDUCTOR_MULT: usize = 8;
const DENSE_BELOW_CONDUCTOR_MIN: usize = 512;

/// A numerical semigroup `Γ ⊆ ℕ₀` with coprime generators.
///
/// Stores the minimal generating set, Apéry set modulo the multiplicity
/// `m₁ = γ₁` (or `[0]` when `1 ∈ Γ`), exact genus `g`, conductor `c ≤ 2g`,
/// and tabulated nongaps `γ₀ < γ₁ < ... < γ_{M-1}` up to `horizon_count`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericalSemigroup {
    generators: Vec<usize>,
    multiplicity: usize,
    genus: usize,
    conductor: usize,
    apery: Vec<usize>,
    horizon_count: usize,
    nongaps: Vec<usize>,
    dense_below_conductor: Vec<usize>,
}

struct NongapCursor<'a> {
    sg: &'a NumericalSemigroup,
    idx: usize,
    val: usize,
}

impl<'a> NongapCursor<'a> {
    const fn new(sg: &'a NumericalSemigroup) -> Self {
        Self { sg, idx: 0, val: 0 }
    }

    fn next_nongap(&mut self) -> usize {
        let idx = self.idx;
        let val = if idx < self.sg.nongaps.len() {
            self.sg.nongaps[idx]
        } else if idx == 0 {
            0
        } else if let Some(after_c) = idx.checked_sub(self.sg.conductor - self.sg.genus) {
            self.sg.conductor + after_c
        } else {
            let mut candidate = self.val + 1;
            while !self.sg.contains(candidate) {
                candidate += 1;
            }
            candidate
        };
        self.val = val;
        self.idx = idx + 1;
        val
    }
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn validate_and_sort_positive(generators: &[usize], limits: Limits) -> Result<Vec<usize>, Error> {
    if generators.is_empty() {
        return Err(Error::InvalidSemigroup {
            reason: "empty generator list",
        });
    }
    let positive_count = generators.iter().filter(|&&g| g != 0).count();
    if positive_count == 0 {
        return Err(Error::InvalidSemigroup {
            reason: "all generators are zero",
        });
    }
    let bytes = checked_mul(positive_count, size_of::<usize>(), "semigroup generators")?;
    limits.check_workspace_bytes(bytes)?;
    let mut pos = try_reserve_vec(positive_count, "semigroup generators")?;
    for &g in generators {
        if g != 0 {
            pos.push(g);
        }
    }
    pos.sort_unstable();
    pos.dedup();
    let mut overall_gcd = 0_usize;
    for &g in &pos {
        overall_gcd = gcd(overall_gcd, g);
    }
    if overall_gcd != 1 {
        return Err(Error::InvalidSemigroup {
            reason: "generators are not coprime (gcd != 1)",
        });
    }
    Ok(pos)
}

fn compute_apery_and_minimal(
    sorted_positive: &[usize],
    limits: Limits,
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let multiplicity = sorted_positive[0];
    let apery_bytes = checked_mul(multiplicity, size_of::<usize>(), "apery set")?;
    limits.check_workspace_bytes(apery_bytes)?;

    let mut apery = try_vec_with_elem(usize::MAX, multiplicity, "apery set")?;
    apery[0] = 0;

    let mut minimal = try_reserve_vec(sorted_positive.len(), "minimal generators")?;
    minimal.push(multiplicity);

    for &d in &sorted_positive[1..] {
        if d >= apery[d % multiplicity] {
            continue;
        }
        minimal.push(d);

        let step_gcd = gcd(multiplicity, d);
        let cycle_len = multiplicity / step_gcd;
        for start in 0..step_gcd {
            let mut min_pos = start;
            let mut min_val = apery[start];
            let mut cur = start;
            for _ in 1..cycle_len {
                cur = (cur + d) % multiplicity;
                if apery[cur] < min_val {
                    min_val = apery[cur];
                    min_pos = cur;
                }
            }
            if min_val == usize::MAX {
                continue;
            }
            let mut pos = min_pos;
            for _ in 0..cycle_len {
                let next = (pos + d) % multiplicity;
                let cur_val = apery[pos];
                if cur_val != usize::MAX {
                    let cand = checked_add(cur_val, d, "apery element")?;
                    if cand < apery[next] {
                        apery[next] = cand;
                    }
                }
                pos = next;
            }
        }
    }

    Ok((apery, minimal))
}

fn build_nongaps(
    apery: &[usize],
    multiplicity: usize,
    genus: usize,
    conductor: usize,
    horizon_count: usize,
) -> Result<Vec<usize>, Error> {
    let mut nongaps = try_reserve_vec(horizon_count, "semigroup nongaps")?;
    if horizon_count == 0 {
        return Ok(nongaps);
    }
    let c_index = conductor - genus;
    if horizon_count > c_index {
        let last_idx = horizon_count - 1;
        let _ = checked_add(last_idx, genus, "semigroup nongap")?;
    }
    let mut cur = 0_usize;
    for idx in 0..horizon_count {
        if idx >= c_index {
            nongaps.push(idx + genus);
        } else {
            while cur < apery[cur % multiplicity] {
                cur += 1;
            }
            nongaps.push(cur);
            cur += 1;
        }
    }
    Ok(nongaps)
}

impl NumericalSemigroup {
    /// Construct a numerical semigroup from coprime generators, tabulating the
    /// first `horizon_count` nongaps `γ₀ < γ₁ < ... < γ_{M-1}`.
    ///
    /// Zero entries in `generators` are ignored so long as at least one positive
    /// generator is present and the positive generators satisfy `gcd == 1`.
    /// Redundant generators are pruned to the unique minimal generating set.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidSemigroup`] if `generators` is empty, contains only zeros,
    ///   or has positive `gcd != 1`.
    /// - [`Error::ResourceLimit`] if `horizon_count` exceeds `limits.max_horizon()`
    ///   or required buffers exceed `limits.max_workspace_bytes()`.
    /// - [`Error::GeometryOverflow`] if any Apéry element, genus, or nongap
    ///   exceeds `usize::MAX`.
    /// - [`Error::ReserveFailed`] on allocation failure.
    pub fn new(generators: &[usize], horizon_count: usize, limits: Limits) -> Result<Self, Error> {
        limits.check_horizon(horizon_count)?;
        let sorted_positive = validate_and_sort_positive(generators, limits)?;
        let (apery, minimal_generators) = compute_apery_and_minimal(&sorted_positive, limits)?;
        let multiplicity = minimal_generators[0];

        let mut genus = 0_usize;
        let mut max_apery = 0_usize;
        for (r, &a_r) in apery.iter().enumerate() {
            debug_assert!(a_r != usize::MAX);
            genus = checked_add(genus, (a_r - r) / multiplicity, "semigroup genus")?;
            if a_r > max_apery {
                max_apery = a_r;
            }
        }
        let conductor = if multiplicity == 1 {
            0
        } else {
            max_apery - multiplicity + 1
        };

        let gen_bytes = checked_mul(
            minimal_generators.len(),
            size_of::<usize>(),
            "minimal generators",
        )?;
        let apery_bytes = checked_mul(multiplicity, size_of::<usize>(), "apery set")?;
        let nongap_bytes = checked_mul(horizon_count, size_of::<usize>(), "semigroup nongaps")?;
        let base_bytes = checked_add(
            checked_add(gen_bytes, apery_bytes, "semigroup workspace")?,
            nongap_bytes,
            "semigroup workspace",
        )?;
        limits.check_workspace_bytes(base_bytes)?;

        let nongaps = build_nongaps(&apery, multiplicity, genus, conductor, horizon_count)?;

        let dense_below_conductor =
            Self::build_dense_below_conductor(&nongaps, conductor, base_bytes, limits)?;

        Ok(Self {
            generators: minimal_generators,
            multiplicity,
            genus,
            conductor,
            apery,
            horizon_count,
            nongaps,
            dense_below_conductor,
        })
    }

    /// Construct a numerical semigroup with `horizon_count` spanning up to the
    /// conductor (inclusive), i.e., `conductor - genus + 1` nongaps.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`] if validation fails or the
    /// conductor-sized horizon exceeds `limits`.
    pub fn from_generators(generators: &[usize], limits: Limits) -> Result<Self, Error> {
        let sorted_positive = validate_and_sort_positive(generators, limits)?;
        let (apery, minimal_generators) = compute_apery_and_minimal(&sorted_positive, limits)?;
        let multiplicity = minimal_generators[0];

        let mut genus = 0_usize;
        let mut max_apery = 0_usize;
        for (r, &a_r) in apery.iter().enumerate() {
            genus = checked_add(genus, (a_r - r) / multiplicity, "semigroup genus")?;
            if a_r > max_apery {
                max_apery = a_r;
            }
        }
        let conductor = if multiplicity == 1 {
            0
        } else {
            max_apery - multiplicity + 1
        };
        let horizon_count = checked_add(conductor - genus, 1, "conductor horizon")?;
        Self::new(generators, horizon_count, limits)
    }

    fn build_dense_below_conductor(
        nongaps: &[usize],
        conductor: usize,
        base_bytes: usize,
        limits: Limits,
    ) -> Result<Vec<usize>, Error> {
        let Some(&max_nongap) = nongaps.last() else {
            return Ok(Vec::new());
        };
        let dense_len = conductor.min(max_nongap.saturating_add(1));
        let dense_cap = nongaps
            .len()
            .saturating_mul(DENSE_BELOW_CONDUCTOR_MULT)
            .max(DENSE_BELOW_CONDUCTOR_MIN);
        if dense_len == 0 || dense_len > dense_cap {
            return Ok(Vec::new());
        }
        let Ok(dense_bytes) = checked_mul(dense_len, size_of::<usize>(), "semigroup index table")
        else {
            return Ok(Vec::new());
        };
        let Ok(total_bytes) = checked_add(base_bytes, dense_bytes, "semigroup workspace") else {
            return Ok(Vec::new());
        };
        if limits.check_workspace_bytes(total_bytes).is_err() {
            return Ok(Vec::new());
        }
        let mut dense = try_vec_with_elem(GAP_SENTINEL, dense_len, "semigroup index table")?;
        for (idx, &val) in nongaps.iter().enumerate() {
            if val < dense_len {
                dense[val] = idx;
            } else {
                break;
            }
        }
        Ok(dense)
    }

    /// Minimal positive generators of `Γ` in strictly ascending order.
    #[must_use]
    pub fn generators(&self) -> &[usize] {
        &self.generators
    }

    /// Multiplicity `m₁` of `Γ` (smallest positive generator; `1` when `Γ = ℕ₀`).
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// Genus `g = |ℕ₀ \ Γ|` (number of gaps).
    #[must_use]
    pub const fn genus(&self) -> usize {
        self.genus
    }

    /// Conductor `c = min { m ∈ ℕ₀ : ∀ m' ≥ m, m' ∈ Γ }`.
    #[must_use]
    pub const fn conductor(&self) -> usize {
        self.conductor
    }

    /// Frobenius number `max(ℕ₀ \ Γ)`, or `None` when `Γ = ℕ₀` (`m₁ == 1`).
    #[must_use]
    pub const fn frobenius_number(&self) -> Option<usize> {
        if self.multiplicity == 1 {
            None
        } else {
            Some(self.conductor - 1)
        }
    }

    /// Apéry set `Ap(Γ, m₁) = (a₀, ..., a_{m₁ - 1})` where
    /// `aᵣ = min(Γ ∩ (r + m₁·ℕ₀))`.
    #[must_use]
    pub fn apery_set(&self) -> &[usize] {
        &self.apery
    }

    /// Number of tabulated basis nongaps `M`.
    #[must_use]
    pub const fn horizon_count(&self) -> usize {
        self.horizon_count
    }

    /// Tabulated nongaps `γ₀ < ... < γ_{M-1}` of length [`Self::horizon_count`].
    #[must_use]
    pub fn nongaps(&self) -> &[usize] {
        &self.nongaps
    }

    /// Returns the `idx`-th nongap `γ_{idx}` within [`Self::horizon_count`].
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.horizon_count()`.
    #[must_use]
    #[track_caller]
    pub fn nongap(&self, idx: usize) -> usize {
        assert!(
            idx < self.horizon_count,
            "NumericalSemigroup::nongap: index {idx} out of horizon {}",
            self.horizon_count
        );
        self.nongaps[idx]
    }

    /// Returns `Some(idx)` when `value` lies in `Γ` and within the
    /// tabulated horizon `0..self.horizon_count()`, or `None` otherwise.
    #[must_use]
    pub fn index_of(&self, value: usize) -> Option<usize> {
        if self.horizon_count == 0 || !self.contains(value) {
            return None;
        }
        let max_nongap = self.nongaps[self.horizon_count - 1];
        if value > max_nongap {
            return None;
        }
        if value >= self.conductor {
            return Some(value - self.genus);
        }
        if let Some(&slot) = self.dense_below_conductor.get(value) {
            return (slot != GAP_SENTINEL).then_some(slot);
        }
        self.nongaps.binary_search(&value).ok()
    }

    /// Returns `true` iff `value` belongs to the numerical semigroup `Γ`.
    #[must_use]
    pub fn contains(&self, value: usize) -> bool {
        value >= self.apery[value % self.multiplicity]
    }

    /// Decomposes `value` as `aᵣ + k · m₁` in the Apéry representation, returning
    /// `Some((r, k))` iff `self.contains(value)`.
    #[must_use]
    pub fn apery_decompose(&self, value: usize) -> Option<(usize, usize)> {
        let r = value % self.multiplicity;
        let a_r = self.apery[r];
        value
            .checked_sub(a_r)
            .map(|rem| (r, rem / self.multiplicity))
    }

    /// Composes `a_{residue} + x_power · m₁`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSemigroup`] if `residue >= self.multiplicity()` or
    /// [`Error::GeometryOverflow`] if the resulting value overflows `usize`.
    pub fn apery_compose(&self, residue: usize, x_power: usize) -> Result<usize, Error> {
        if residue >= self.multiplicity {
            return Err(Error::InvalidSemigroup {
                reason: "apery residue exceeds multiplicity",
            });
        }
        let shift = checked_mul(x_power, self.multiplicity, "apery shift")?;
        checked_add(self.apery[residue], shift, "apery composed value")
    }

    /// Returns all elements `γ ∈ Γ` with `γ ≤ max_value`
    /// in strictly ascending order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] if the element count or buffer bytes exceed
    /// `limits`, [`Error::GeometryOverflow`] on size overflow, or
    /// [`Error::ReserveFailed`] on allocation failure.
    pub fn elements_up_to(&self, max_value: usize, limits: Limits) -> Result<Vec<usize>, Error> {
        let count = if max_value >= self.conductor {
            let after = max_value - self.genus;
            checked_add(after, 1, "semigroup elements")?
        } else {
            let mut total = 0_usize;
            for &a_r in &self.apery {
                if a_r <= max_value {
                    let class_count = (max_value - a_r) / self.multiplicity + 1;
                    total = checked_add(total, class_count, "semigroup elements")?;
                }
            }
            total
        };
        limits.check_horizon(count)?;
        let bytes = checked_mul(count, size_of::<usize>(), "semigroup elements")?;
        limits.check_workspace_bytes(bytes)?;

        let mut elements = try_reserve_vec(count, "semigroup elements")?;
        if max_value >= self.conductor || max_value / self.multiplicity <= self.multiplicity {
            for &a_r in &self.apery {
                if a_r <= max_value {
                    let mut val = a_r;
                    elements.push(val);
                    while max_value - val >= self.multiplicity {
                        val += self.multiplicity;
                        elements.push(val);
                    }
                }
            }
            elements.sort_unstable();
        } else {
            for val in 0..=max_value {
                if self.contains(val) {
                    elements.push(val);
                }
            }
        }
        Ok(elements)
    }

    /// Order-bound pair count `ν(s) = |{ (α, β) ∈ Γ² : α + β = s }|`.
    ///
    /// Returns `0` when `s ∉ Γ`.
    #[must_use]
    pub fn nu(&self, value: usize) -> usize {
        if !self.contains(value) {
            return 0;
        }
        let m1 = self.multiplicity;
        let s_mod = value % m1;
        let mut total = 0_usize;
        for r in 0..m1 {
            let rp = if s_mod >= r {
                s_mod - r
            } else {
                m1 - (r - s_mod)
            };
            if let Some(rem) = value
                .checked_sub(self.apery[r])
                .and_then(|v| v.checked_sub(self.apery[rp]))
            {
                total = total.saturating_add(rem / m1 + 1);
            }
        }
        total
    }

    /// Dual Feng–Rao order distance
    /// `d_FR(K) = min { ν(γᵢ) : i ∈ ℕ₀ \ K }`
    /// for a known-syndrome [`CheckMask`].
    #[must_use]
    pub fn feng_rao_distance(&self, checks: &CheckMask) -> usize {
        let mut cursor = NongapCursor::new(self);
        let horizon = checks.horizon();
        let mut d_min = usize::MAX;
        for idx in 0..horizon {
            let gamma = cursor.next_nongap();
            if !checks.contains(idx) {
                let n = self.nu(gamma);
                if n < d_min {
                    d_min = n;
                    if d_min == 1 {
                        return 1;
                    }
                }
            }
        }
        let first_after = cursor.next_nongap();
        d_min = d_min.min(self.nu(first_after));
        if d_min <= 2 && first_after > 0 {
            return d_min;
        }
        self.scan_min_nu_from(&mut cursor, first_after, d_min)
    }

    /// Classical one-point Feng–Rao order bound
    /// `min { ν(γ) : γ ∈ Γ, γ ≥ min_unknown_order }`.
    #[must_use]
    pub fn order_bound(&self, min_unknown_order: usize) -> usize {
        if min_unknown_order == 0 {
            return 1;
        }
        let mut cursor = NongapCursor::new(self);
        let mut gamma = cursor.next_nongap();
        while gamma < min_unknown_order {
            gamma = cursor.next_nongap();
        }
        let d_min = self.nu(gamma);
        if d_min <= 2 {
            return d_min;
        }
        self.scan_min_nu_from(&mut cursor, gamma, d_min)
    }

    fn scan_min_nu_from(
        &self,
        cursor: &mut NongapCursor<'_>,
        mut gamma: usize,
        mut d_min: usize,
    ) -> usize {
        let two_g = self.genus.saturating_mul(2);
        let mut stop_val = d_min.saturating_add(two_g).saturating_sub(1);
        while gamma < stop_val {
            gamma = cursor.next_nongap();
            let n = self.nu(gamma);
            if n < d_min {
                d_min = n;
                if d_min <= 2 {
                    return d_min;
                }
                stop_val = d_min.saturating_add(two_g).saturating_sub(1);
            }
        }
        d_min
    }

    /// Construct the Feng–Rao improved check mask
    /// `K_FR(d) = { i ∈ 0..horizon : ν(γᵢ) < min_distance }`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::ResourceLimit`] if `horizon` or mask storage exceeds `limits`.
    /// - [`Error::InvalidCheckMask`] if some index `i >= horizon` has
    ///   `ν(γᵢ) < min_distance` so `horizon` cannot achieve `min_distance`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on size overflow or OOM.
    pub fn improved_check_mask(
        &self,
        horizon: usize,
        min_distance: usize,
        limits: Limits,
    ) -> Result<CheckMask, Error> {
        limits.check_horizon(horizon)?;
        let word_count = horizon.div_ceil(64);
        let words_bytes = checked_mul(word_count, size_of::<u64>(), "check mask words")?;
        limits.check_workspace_bytes(words_bytes)?;

        if min_distance <= 1 {
            return CheckMask::from_indices(horizon, &[]);
        }

        let mut cursor = NongapCursor::new(self);
        let mut indices = Vec::new();
        for idx in 0..horizon {
            let gamma = cursor.next_nongap();
            if self.nu(gamma) < min_distance {
                let next_count = checked_add(indices.len(), 1, "check mask indices")?;
                let idx_bytes = checked_mul(next_count, size_of::<usize>(), "check mask indices")?;
                let total_bytes = checked_add(words_bytes, idx_bytes, "check mask bytes")?;
                limits.check_workspace_bytes(total_bytes)?;
                indices
                    .try_reserve(1)
                    .map_err(|_| Error::ReserveFailed { bytes: total_bytes })?;
                indices.push(idx);
            }
        }

        let mut gamma = cursor.next_nongap();
        if self.nu(gamma) < min_distance {
            return Err(Error::InvalidCheckMask {
                reason: "horizon too small to achieve target Feng-Rao distance",
            });
        }
        // Since nu(gamma) >= min_distance and nu(gamma) <= gamma + 1,
        // stop_val <= gamma + 2*genus, so at most 2*genus elements are scanned.
        let two_g = self.genus.saturating_mul(2);
        let stop_val = min_distance.saturating_add(two_g).saturating_sub(1);
        while gamma < stop_val {
            gamma = cursor.next_nongap();
            if self.nu(gamma) < min_distance {
                return Err(Error::InvalidCheckMask {
                    reason: "horizon too small to achieve target Feng-Rao distance",
                });
            }
        }

        CheckMask::from_indices(horizon, &indices)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::NumericalSemigroup;
    use crate::bounds::CheckMask;
    use crate::error::Error;
    use crate::params::Limits;

    fn brute_force_elements(gens: &[usize], max_val: usize) -> Vec<usize> {
        let mut reachable = vec![false; max_val + 1];
        reachable[0] = true;
        for v in 0..=max_val {
            if reachable[v] {
                for &g in gens {
                    if g > 0 && v + g <= max_val {
                        reachable[v + g] = true;
                    }
                }
            }
        }
        reachable
            .into_iter()
            .enumerate()
            .filter_map(|(v, ok)| ok.then_some(v))
            .collect()
    }

    fn brute_force_nu(sg: &NumericalSemigroup, s: usize) -> usize {
        (0..=s)
            .filter(|&u| sg.contains(u) && sg.contains(s - u))
            .count()
    }

    fn brute_force_fr(sg: &NumericalSemigroup, checks: &CheckMask) -> usize {
        let limit = sg.conductor() + 64;
        let elems = sg.elements_up_to(limit, Limits::default()).expect("elems");
        elems
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| !checks.contains(*idx))
            .map(|(_, val)| sg.nu(val))
            .min()
            .expect("infinite unknown nongaps")
    }

    #[test]
    fn rejects_invalid_generators() {
        let limits = Limits::default();
        assert!(matches!(
            NumericalSemigroup::new(&[], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            NumericalSemigroup::new(&[0], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            NumericalSemigroup::new(&[0, 0, 0], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            NumericalSemigroup::new(&[4, 6], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            NumericalSemigroup::new(&[6, 10, 14], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            NumericalSemigroup::new(&[0, 4, 6], 8, limits),
            Err(Error::InvalidSemigroup { .. })
        ));
    }

    #[test]
    fn canonical_semigroup_invariants_and_apery_sets() {
        let limits = Limits::default();

        // <1> (Reed-Solomon)
        let rs = NumericalSemigroup::new(&[1, 0, 5], 10, limits).expect("rs");
        assert_eq!(rs.generators(), &[1]);
        assert_eq!(rs.multiplicity(), 1);
        assert_eq!(rs.genus(), 0);
        assert_eq!(rs.conductor(), 0);
        assert_eq!(rs.frobenius_number(), None);
        assert_eq!(rs.apery_set(), &[0]);
        assert_eq!(rs.nongaps(), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(rs.index_of(9), Some(9));
        assert_eq!(rs.index_of(10), None);

        // <3, 4>
        let s34 = NumericalSemigroup::from_generators(&[3, 4], limits).expect("3,4");
        assert_eq!(s34.generators(), &[3, 4]);
        assert_eq!(s34.multiplicity(), 3);
        assert_eq!(s34.apery_set(), &[0, 4, 8]);
        assert_eq!(s34.frobenius_number(), Some(5));
        assert_eq!(s34.conductor(), 6);
        assert_eq!(s34.genus(), 3);
        assert_eq!(s34.nongaps(), &[0, 3, 4, 6]);

        // <4, 6, 9> with redundant generators and zero
        let s469 = NumericalSemigroup::new(&[0, 9, 4, 8, 6, 12], 12, limits).expect("4,6,9");
        assert_eq!(s469.generators(), &[4, 6, 9]);
        assert_eq!(s469.multiplicity(), 4);
        assert_eq!(s469.apery_set(), &[0, 9, 6, 15]);
        assert_eq!(s469.frobenius_number(), Some(11));
        assert_eq!(s469.conductor(), 12);
        assert_eq!(s469.genus(), 6);
        assert_eq!(s469.nongaps(), &[0, 4, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17]);
        for (idx, &val) in s469.nongaps().iter().enumerate() {
            assert_eq!(s469.nongap(idx), val);
            assert_eq!(s469.index_of(val), Some(idx));
            let (r, k) = s469.apery_decompose(val).expect("in semigroup");
            assert_eq!(s469.apery_compose(r, k).expect("compose"), val);
        }
        for gap in [1, 2, 3, 5, 7, 11] {
            assert!(!s469.contains(gap));
            assert_eq!(s469.index_of(gap), None);
            assert_eq!(s469.apery_decompose(gap), None);
            assert_eq!(s469.nu(gap), 0);
        }
        assert_eq!(s469.index_of(18), None);

        // Hermitian q_0 = 4: <4, 5>
        let h4 = NumericalSemigroup::new(&[4, 5], 16, limits).expect("4,5");
        assert_eq!(h4.apery_set(), &[0, 5, 10, 15]);
        assert_eq!(h4.genus(), 6);
        assert_eq!(h4.conductor(), 12);
        assert_eq!(h4.frobenius_number(), Some(11));

        // Suzuki q_0 = 8: <8, 10, 12, 13>
        let suzuki = NumericalSemigroup::new(&[8, 10, 12, 13], 30, limits).expect("suzuki");
        assert_eq!(suzuki.multiplicity(), 8);
        assert_eq!(suzuki.genus(), 14);
        assert_eq!(
            suzuki.elements_up_to(40, limits).expect("elems"),
            brute_force_elements(&[8, 10, 12, 13], 40)
        );
    }

    #[test]
    fn two_generator_sylvester_identities() {
        let limits = Limits::default();
        for (a, b) in [(2, 3), (2, 7), (3, 5), (4, 5), (5, 7), (7, 11), (8, 9)] {
            let sg = NumericalSemigroup::new(&[a, b], 25, limits).expect("coprime pair");
            assert_eq!(sg.multiplicity(), a);
            assert_eq!(sg.frobenius_number(), Some(a * b - a - b));
            assert_eq!(sg.conductor(), (a - 1) * (b - 1));
            assert_eq!(sg.genus(), (a - 1) * (b - 1) / 2);
            assert_eq!(
                sg.elements_up_to(a * b + 10, limits).expect("elems"),
                brute_force_elements(&[a, b], a * b + 10)
            );
        }
    }

    #[test]
    fn nu_and_feng_rao_match_brute_force() {
        let limits = Limits::default();
        let cases: [&[usize]; 7] = [
            &[1],
            &[2, 3],
            &[2, 7],
            &[3, 4],
            &[4, 5],
            &[4, 6, 9],
            &[6, 10, 15],
        ];
        for gens in cases {
            let sg = NumericalSemigroup::new(gens, 30, limits).expect("sg");
            for s in 0..=60 {
                assert_eq!(sg.nu(s), brute_force_nu(&sg, s), "nu({s}) for {gens:?}");
            }
            assert_eq!(sg.feng_rao_distance(&CheckMask::empty()), 1);
            assert_eq!(sg.order_bound(0), 1);
            for h in 0..=18 {
                let cont = CheckMask::contiguous(h).expect("contiguous");
                assert_eq!(
                    sg.feng_rao_distance(&cont),
                    brute_force_fr(&sg, &cont),
                    "contiguous({h}) for {gens:?}"
                );
                if h > 0 {
                    let order = sg.nongap(h);
                    assert_eq!(sg.order_bound(order), brute_force_fr(&sg, &cont));
                }
            }
            let sparse = CheckMask::from_indices(12, &[0, 1, 2, 3, 4, 5, 6, 9]).expect("sparse");
            assert_eq!(sg.feng_rao_distance(&sparse), brute_force_fr(&sg, &sparse));
        }

        // Specific check: Hermitian q_0 = 4 improved AG code \tilde{C}(5)
        let h4 = NumericalSemigroup::new(&[4, 5], 12, limits).expect("4,5");
        let mask5 = h4.improved_check_mask(10, 5, limits).expect("mask5");
        // Skips index 7 (13) and index 8 (14), keeps index 9 (15)
        assert_eq!(mask5.known_indices(), &[0, 1, 2, 3, 4, 5, 6, 9]);
        assert_eq!(h4.feng_rao_distance(&mask5), 5);
        assert_eq!(brute_force_fr(&h4, &mask5), 5);

        let mask0 = h4.improved_check_mask(5, 0, limits).expect("d=0");
        assert!(mask0.is_empty());
        let mask1 = h4.improved_check_mask(5, 1, limits).expect("d=1");
        assert!(mask1.is_empty());

        assert!(matches!(
            h4.improved_check_mask(9, 5, limits),
            Err(Error::InvalidCheckMask { .. })
        ));
        assert!(matches!(
            h4.improved_check_mask(8, 5, limits),
            Err(Error::InvalidCheckMask { .. })
        ));
    }

    #[test]
    fn limits_zero_horizon_and_sparse_fallback() {
        let tight_horizon = Limits::new(4, 100, 1024 * 1024);
        assert!(matches!(
            NumericalSemigroup::new(&[4, 5], 5, tight_horizon),
            Err(Error::ResourceLimit {
                resource: "horizon",
                required: 5,
                limit: 4
            })
        ));
        let sg_small = NumericalSemigroup::new(&[4, 6, 9], 0, Limits::default()).expect("zero h");
        assert_eq!(sg_small.horizon_count(), 0);
        assert_eq!(sg_small.index_of(0), None);
        assert_eq!(sg_small.feng_rao_distance(&CheckMask::empty()), 1);
        assert_eq!(
            sg_small.feng_rao_distance(&CheckMask::contiguous(4).expect("c4")),
            2
        );

        let tight_bytes = Limits::new(100, 100, 16);
        assert!(matches!(
            NumericalSemigroup::new(&[4, 5], 10, tight_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));

        let sg = NumericalSemigroup::new(&[100, 101], 3, Limits::default()).expect("sparse");
        assert_eq!(sg.nongaps(), &[0, 100, 101]);
        assert_eq!(sg.index_of(101), Some(2));
        assert_eq!(sg.index_of(102), None);
        assert!(matches!(
            sg.apery_compose(100, 0),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            sg.apery_compose(0, usize::MAX),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            sg.elements_up_to(usize::MAX, Limits::default()),
            Err(Error::GeometryOverflow { .. } | Error::ResourceLimit { .. })
        ));
        // Exercise sparse elements_up_to branch (max_value < conductor and max_value / m1 > m1)
        let sg_sparse = NumericalSemigroup::new(&[3, 100], 5, Limits::default()).expect("3,100");
        // conductor for <3, 100>: apery = [0, 100, 200], c = 198.
        // max_value = 30 (< 198), 30 / 3 = 10 (> 3).
        assert_eq!(
            sg_sparse
                .elements_up_to(30, Limits::default())
                .expect("sparse elems"),
            brute_force_elements(&[3, 100], 30)
        );
        // Exercise dense_below_conductor fallback when dense table is skipped due to tight bytes
        let tight_for_dense = Limits::new(100, 100, (4 + 4 + 20) * core::mem::size_of::<usize>());
        let sg_no_dense =
            NumericalSemigroup::new(&[4, 6, 9], 10, tight_for_dense).expect("no dense");
        assert_eq!(sg_no_dense.index_of(6), Some(2));
        assert_eq!(sg_no_dense.index_of(12), Some(6));
        assert_eq!(sg_no_dense.index_of(5), None);
        assert_eq!(
            sg_no_dense.order_bound(12),
            brute_force_fr(&sg_no_dense, &CheckMask::contiguous(6).expect("c6"))
        );
        assert_eq!(sg_no_dense.order_bound(4), 2);
        assert!(matches!(
            sg.improved_check_mask(100, 3, Limits::new(100, 100, 16)),
            Err(Error::ResourceLimit { .. })
        ));
        assert!(matches!(
            sg.improved_check_mask(101, 3, Limits::new(100, 100, 100_000)),
            Err(Error::ResourceLimit { .. })
        ));
    }
}
