//! Canonical Apéry `Fq[x]`-module generator products and associativity checks.

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, Field, FieldElem};

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec, try_vec_with_elem};
use crate::params::Limits;

use super::numerical::NumericalSemigroup;

/// One term `coeff * x^{x_power} * ψ_{residue}` in an Apéry expansion.
///
/// Represents an element of pole order `a_{residue} + x_power · m₁`
/// in the `Fq[x]`-module basis `φ_{idx(aᵣ + k · m₁)} = x^k · ψᵣ`.
#[derive(Clone, Copy, Debug)]
pub struct AperyTerm<F: Field> {
    /// Residue class index `r ∈ 0..m₁` selecting Apéry generator `ψᵣ`.
    pub residue: usize,
    /// Exponent `k` of `x`, shifting pole order by `k · m₁`.
    pub x_power: usize,
    /// Scalar coefficient in the finite field `F`.
    pub coeff: Elem<F>,
}

impl<F: Field> PartialEq for AperyTerm<F> {
    fn eq(&self, other: &Self) -> bool {
        self.residue == other.residue && self.x_power == other.x_power && self.coeff == other.coeff
    }
}

impl<F: Field> Eq for AperyTerm<F> {}

impl<F: Field> AperyTerm<F> {
    /// Construct a new Apéry expansion term.
    #[must_use]
    pub const fn new(residue: usize, x_power: usize, coeff: Elem<F>) -> Self {
        Self {
            residue,
            x_power,
            coeff,
        }
    }

    /// Residue class index `r ∈ 0..m₁`.
    #[must_use]
    pub const fn residue(&self) -> usize {
        self.residue
    }

    /// Exponent `k` of `x`.
    #[must_use]
    pub const fn x_power(&self) -> usize {
        self.x_power
    }

    /// Scalar field coefficient.
    #[must_use]
    pub const fn coeff(&self) -> Elem<F> {
        self.coeff
    }
}

/// Pairwise Apéry generator multiplication table for a numerical semigroup.
///
/// Stores the `m₁(m₁ - 1)/2` expansions
/// `ψ_{r1} · ψ_{r2} = Σ (r3, k3, c) · x^{k3} · ψ_{r3}` for
/// `1 ≤ r1 ≤ r2 < m₁` in compressed sparse row format, with the unique
/// nonzero leading term at order `a_{r1} + a_{r2}` placed first in every
/// expansion and trailing terms ordered by strictly descending pole order.
#[derive(Clone, Debug)]
pub struct AperyRelations<F: Field> {
    multiplicity: usize,
    apery_set: Vec<usize>,
    pair_offsets: Vec<usize>,
    terms: Vec<AperyTerm<F>>,
    identity_terms: Vec<AperyTerm<F>>,
}

impl<F: Field> PartialEq for AperyRelations<F> {
    fn eq(&self, other: &Self) -> bool {
        self.multiplicity == other.multiplicity
            && self.apery_set == other.apery_set
            && self.pair_offsets == other.pair_offsets
            && self.terms == other.terms
    }
}

impl<F: Field> Eq for AperyRelations<F> {}

type PackedAperyCsr<F> = (Vec<usize>, Vec<AperyTerm<F>>, Vec<AperyTerm<F>>);
const fn pair_slot(multiplicity: usize, r1: usize, r2: usize) -> usize {
    let m = multiplicity - 1;
    let i = r1 - 1;
    let j = r2 - 1;
    let total = m * (m + 1) / 2;
    let rem = (m - i) * (m - i + 1) / 2;
    total - rem + (j - i)
}

fn term_order<F: Field>(
    apery_set: &[usize],
    multiplicity: usize,
    term: &AperyTerm<F>,
) -> Result<usize, Error> {
    let shift = checked_mul(term.x_power, multiplicity, "apery term order")?;
    checked_add(apery_set[term.residue], shift, "apery term order")
}

fn normalize_apery_terms<F: Field>(
    apery_set: &[usize],
    multiplicity: usize,
    raw: &[AperyTerm<F>],
    max_order: Option<usize>,
) -> Result<Vec<AperyTerm<F>>, Error> {
    let mut work = try_reserve_vec(raw.len(), "apery normalized terms")?;
    for &term in raw {
        if term.residue >= multiplicity {
            return Err(Error::InvalidRelation {
                reason: "apery residue index exceeds multiplicity",
            });
        }
        let order = term_order(apery_set, multiplicity, &term)?;
        if let Some(limit) = max_order
            && order > limit
        {
            return Err(Error::InvalidRelation {
                reason: "apery term exceeds product order",
            });
        }
        if !term.coeff.is_zero() {
            work.push(term);
        }
    }
    work.sort_unstable_by(|a, b| a.residue.cmp(&b.residue).then(a.x_power.cmp(&b.x_power)));
    let mut kept = 0_usize;
    for read in 0..work.len() {
        let cur = work[read];
        if kept > 0
            && work[kept - 1].residue == cur.residue
            && work[kept - 1].x_power == cur.x_power
        {
            work[kept - 1].coeff = work[kept - 1].coeff.add(cur.coeff);
        } else {
            work[kept] = cur;
            kept += 1;
        }
    }
    work.truncate(kept);
    work.retain(|t| !t.coeff.is_zero());
    // Distinct (residue, x_power) pairs map injectively to apery[residue] + x_power * m_1.
    work.sort_unstable_by(|a, b| {
        let ord_a = apery_set[a.residue] + a.x_power * multiplicity;
        let ord_b = apery_set[b.residue] + b.x_power * multiplicity;
        ord_b.cmp(&ord_a)
    });
    Ok(work)
}

impl<F: Field> AperyRelations<F> {
    /// Validate and construct pairwise Apéry generator expansions for `semigroup`.
    ///
    /// `relations` must supply every unordered nontrivial pair `(r1, r2)` with
    /// `1 ≤ r1 ≤ r2 < m₁` exactly once (swapped pairs `(r2, r1)` are
    /// normalized and rejected if duplicated; optional identity pairs `(0, r)` are
    /// accepted iff they equal `1 · x^0 · ψᵣ`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidRelation`] if any residue is out of range, any pair is
    ///   missing or duplicated, any expansion exceeds `a_{r1} + a_{r2}` or lacks
    ///   a nonzero leading term at order `a_{r1} + a_{r2}`, or any triple
    ///   violates associativity `(ψₐ · ψ_b) · ψ_c == ψₐ · (ψ_b · ψ_c)`.
    /// - [`Error::ResourceLimit`] if relation counts or table bytes exceed `limits`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on overflow or OOM.
    pub fn new(
        semigroup: &NumericalSemigroup,
        relations: &[(usize, usize, &[AperyTerm<F>])],
        limits: Limits,
    ) -> Result<Self, Error> {
        let multiplicity = semigroup.multiplicity();
        let apery = semigroup.apery_set();
        let pair_count = checked_mul(multiplicity, multiplicity - 1, "apery pair count")? / 2;
        limits.check_relations(pair_count)?;

        let fixed_bytes = checked_add(
            checked_mul(multiplicity, size_of::<usize>(), "apery set")?,
            checked_add(
                checked_mul(pair_count + 1, size_of::<usize>(), "apery offsets")?,
                checked_mul(
                    multiplicity,
                    size_of::<AperyTerm<F>>(),
                    "apery identity terms",
                )?,
                "apery workspace",
            )?,
            "apery workspace",
        )?;
        limits.check_workspace_bytes(fixed_bytes)?;

        let mut seen_identity = try_vec_with_elem(false, multiplicity, "apery identity flags")?;
        let mut seen = try_vec_with_elem(false, pair_count, "apery pair flags")?;
        let mut per_pair: Vec<Vec<AperyTerm<F>>> = try_reserve_vec(pair_count, "apery pairs")?;
        for _ in 0..pair_count {
            per_pair.push(Vec::new());
        }

        let mut total_terms = 0_usize;
        for &(raw_r1, raw_r2, raw_terms) in relations {
            if raw_r1 >= multiplicity || raw_r2 >= multiplicity {
                return Err(Error::InvalidRelation {
                    reason: "apery pair index exceeds multiplicity",
                });
            }
            let (r1, r2) = if raw_r1 <= raw_r2 {
                (raw_r1, raw_r2)
            } else {
                (raw_r2, raw_r1)
            };
            if r1 == 0 {
                if seen_identity[r2] {
                    return Err(Error::InvalidRelation {
                        reason: "duplicate identity apery pair",
                    });
                }
                seen_identity[r2] = true;
                let norm = normalize_apery_terms(apery, multiplicity, raw_terms, Some(apery[r2]))?;
                if norm.len() != 1
                    || norm[0].residue != r2
                    || norm[0].x_power != 0
                    || !norm[0].coeff.is_one()
                {
                    return Err(Error::InvalidRelation {
                        reason: "psi_0 must act as multiplicative identity",
                    });
                }
                continue;
            }
            let slot = pair_slot(multiplicity, r1, r2);
            if seen[slot] {
                return Err(Error::InvalidRelation {
                    reason: "duplicate apery pair",
                });
            }
            seen[slot] = true;

            let target_order = checked_add(apery[r1], apery[r2], "apery product order")?;
            let norm = normalize_apery_terms(apery, multiplicity, raw_terms, Some(target_order))?;
            if norm.is_empty() || term_order(apery, multiplicity, &norm[0])? != target_order {
                return Err(Error::InvalidRelation {
                    reason: "missing or zero leading term in apery relation",
                });
            }
            total_terms = checked_add(total_terms, norm.len(), "apery total terms")?;
            limits.check_relations(total_terms)?;
            per_pair[slot] = norm;
        }

        if seen.iter().any(|&present| !present) {
            return Err(Error::InvalidRelation {
                reason: "missing apery pair relation",
            });
        }

        let term_bytes = checked_mul(total_terms, size_of::<AperyTerm<F>>(), "apery terms")?;
        let total_bytes = checked_add(fixed_bytes, term_bytes, "apery workspace")?;
        limits.check_workspace_bytes(total_bytes)?;

        let mut apery_copy = try_reserve_vec(multiplicity, "apery set")?;
        apery_copy.extend_from_slice(apery);
        let (pair_offsets, terms, identity_terms) =
            Self::pack_csr(multiplicity, &per_pair, total_terms)?;

        let built = Self {
            multiplicity,
            apery_set: apery_copy,
            pair_offsets,
            terms,
            identity_terms,
        };
        built.verify_associativity()?;
        Ok(built)
    }

    fn pack_csr(
        multiplicity: usize,
        per_pair: &[Vec<AperyTerm<F>>],
        total_terms: usize,
    ) -> Result<PackedAperyCsr<F>, Error> {
        let mut pair_offsets = try_reserve_vec(per_pair.len() + 1, "apery offsets")?;
        let mut terms = try_reserve_vec(total_terms, "apery terms")?;
        pair_offsets.push(0);
        for slot_terms in per_pair {
            terms.extend_from_slice(slot_terms);
            pair_offsets.push(terms.len());
        }
        let mut identity_terms = try_reserve_vec(multiplicity, "apery identity terms")?;
        for r in 0..multiplicity {
            identity_terms.push(AperyTerm::new(r, 0, Elem::<F>::ONE));
        }
        Ok((pair_offsets, terms, identity_terms))
    }

    fn verify_associativity(&self) -> Result<(), Error> {
        let m1 = self.multiplicity;
        if m1 <= 1 {
            return Ok(());
        }
        let mut ab_c = Vec::new();
        let mut a_bc = Vec::new();
        let mut b_ac = Vec::new();
        for a in 1..m1 {
            for b in a..m1 {
                let ab = self.relation_terms(a, b);
                for c in b..m1 {
                    self.mul_poly_by_psi_into(ab, c, &mut ab_c)?;
                    let bc = self.relation_terms(b, c);
                    self.mul_poly_by_psi_into(bc, a, &mut a_bc)?;
                    if ab_c != a_bc {
                        return Err(Error::InvalidRelation {
                            reason: "non-associative apery relations",
                        });
                    }
                    if a < b && b < c {
                        let ac = self.relation_terms(a, c);
                        self.mul_poly_by_psi_into(ac, b, &mut b_ac)?;
                        if ab_c != b_ac {
                            return Err(Error::InvalidRelation {
                                reason: "non-associative apery relations",
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn mul_poly_by_psi_into(
        &self,
        poly: &[AperyTerm<F>],
        psi_residue: usize,
        out: &mut Vec<AperyTerm<F>>,
    ) -> Result<(), Error> {
        out.clear();
        for &term in poly {
            if term.coeff.is_zero() {
                continue;
            }
            let expansion = self.relation_terms(term.residue, psi_residue);
            for &sub in expansion {
                let x_power = checked_add(term.x_power, sub.x_power, "apery x power")?;
                let _ = term_order(
                    &self.apery_set,
                    self.multiplicity,
                    &AperyTerm::new(sub.residue, x_power, Elem::<F>::ONE),
                )?;
                let coeff = term.coeff.mul(sub.coeff);
                if !coeff.is_zero() {
                    out.try_reserve(1).map_err(|_| Error::ReserveFailed {
                        bytes: size_of::<AperyTerm<F>>(),
                    })?;
                    out.push(AperyTerm::new(sub.residue, x_power, coeff));
                }
            }
        }
        let normalized = normalize_apery_terms(&self.apery_set, self.multiplicity, out, None)?;
        out.clear();
        out.try_reserve(normalized.len())
            .map_err(|_| Error::ReserveFailed {
                bytes: normalized.len() * size_of::<AperyTerm<F>>(),
            })?;
        out.extend_from_slice(&normalized);
        Ok(())
    }

    /// Multiplicity `m₁` of the underlying semigroup.
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// Number of stored nontrivial unordered pairs `m₁(m₁ - 1) / 2`.
    #[must_use]
    pub const fn pair_count(&self) -> usize {
        self.multiplicity * self.multiplicity.saturating_sub(1) / 2
    }

    /// Total number of nonzero terms stored across all `m₁(m₁ - 1) / 2` expansions.
    #[must_use]
    pub fn total_terms(&self) -> usize {
        self.terms.len()
    }

    /// Copy of the semigroup's Apéry set `(a₀, ..., a_{m₁ - 1})`.
    #[must_use]
    pub fn apery_set(&self) -> &[usize] {
        &self.apery_set
    }

    /// Returns the expansion of `ψ_{r1} · ψ_{r2}` for any
    /// `0 ≤ r1, r2 < m₁`, with the leading term at index `0`.
    ///
    /// # Panics
    ///
    /// Panics if `r1 >= self.multiplicity()` or `r2 >= self.multiplicity()`.
    #[must_use]
    #[track_caller]
    pub fn relation_terms(&self, r1: usize, r2: usize) -> &[AperyTerm<F>] {
        assert!(
            r1 < self.multiplicity && r2 < self.multiplicity,
            "AperyRelations::relation_terms: residue ({r1}, {r2}) out of range {}",
            self.multiplicity
        );
        let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
        if lo == 0 {
            return &self.identity_terms[hi..=hi];
        }
        let slot = pair_slot(self.multiplicity, lo, hi);
        let start = self.pair_offsets[slot];
        let end = self.pair_offsets[slot + 1];
        &self.terms[start..end]
    }

    /// Non-panicking lookup returning the expansion of `ψ_{r1} · ψ_{r2}`,
    /// or `None` when either residue exceeds `self.multiplicity()`.
    #[must_use]
    pub fn get(&self, r1: usize, r2: usize) -> Option<&[AperyTerm<F>]> {
        if r1 >= self.multiplicity || r2 >= self.multiplicity {
            return None;
        }
        Some(self.relation_terms(r1, r2))
    }

    /// Leading term of `ψ_{r1} · ψ_{r2}`, or `None` when either
    /// residue exceeds `self.multiplicity()`.
    #[must_use]
    pub fn leading_term(&self, r1: usize, r2: usize) -> Option<AperyTerm<F>> {
        self.get(r1, r2).map(|terms| terms[0])
    }

    /// Multiply two `Fq[x]`-module linear combinations of Apéry terms
    /// into canonical descending-order normal form.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRelation`] if any input residue is at or above
    /// `self.multiplicity()`, [`Error::GeometryOverflow`] on exponent or pole-order
    /// overflow, or [`Error::ReserveFailed`] on allocation failure.
    pub fn multiply_terms(
        &self,
        lhs: &[AperyTerm<F>],
        rhs: &[AperyTerm<F>],
    ) -> Result<Vec<AperyTerm<F>>, Error> {
        for term in lhs.iter().chain(rhs.iter()) {
            if term.residue >= self.multiplicity {
                return Err(Error::InvalidRelation {
                    reason: "apery residue index exceeds multiplicity",
                });
            }
        }
        let max_raw = checked_mul(lhs.len(), rhs.len(), "apery product count")?;
        let mut raw = try_reserve_vec(max_raw, "apery product raw terms")?;
        for &a in lhs {
            if a.coeff.is_zero() {
                continue;
            }
            for &b in rhs {
                if b.coeff.is_zero() {
                    continue;
                }
                let k_ab = checked_add(a.x_power, b.x_power, "apery x power")?;
                let coeff_ab = a.coeff.mul(b.coeff);
                for &t in self.relation_terms(a.residue, b.residue) {
                    let x_power = checked_add(k_ab, t.x_power, "apery x power")?;
                    let coeff = coeff_ab.mul(t.coeff);
                    if !coeff.is_zero() {
                        let candidate = AperyTerm::new(t.residue, x_power, coeff);
                        let _ = term_order(&self.apery_set, self.multiplicity, &candidate)?;
                        raw.try_reserve(1).map_err(|_| Error::ReserveFailed {
                            bytes: size_of::<AperyTerm<F>>(),
                        })?;
                        raw.push(candidate);
                    }
                }
            }
        }
        normalize_apery_terms(&self.apery_set, self.multiplicity, &raw, None)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use fgf::binary::Polynomial;
    use fgf::{Elem, Field, FieldElem, FiniteField};

    use super::{AperyRelations, AperyTerm};
    use crate::error::Error;
    use crate::params::Limits;
    use crate::semigroup::NumericalSemigroup;

    type Gf3 = FiniteField<3, 1>;
    type Gf7 = FiniteField<7, 1>;
    type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

    fn c<F: Field>(residue_val: u64) -> Elem<F> {
        Elem::<F>::from_residue(residue_val).expect("residue")
    }

    #[test]
    fn hermitian_q3_odd_characteristic_and_associativity() {
        let limits = Limits::default();
        // y^3 + y = x^4 over GF(3): m1 = 3, a = [0, 4, 8], psi_1 = y, psi_2 = y^2
        let sg = NumericalSemigroup::new(&[3, 4], 12, limits).expect("sg");
        let one = Elem::<Gf3>::ONE;
        let neg_one = one.neg();
        let rels = AperyRelations::<Gf3>::new(
            &sg,
            &[
                // Swap order (2, 1) and include explicit identity (0, 1) to exercise normalization
                (0, 1, &[AperyTerm::new(1, 0, one)]),
                (1, 1, &[AperyTerm::new(2, 0, one)]),
                (
                    2,
                    1,
                    &[AperyTerm::new(1, 0, neg_one), AperyTerm::new(0, 4, one)],
                ),
                (
                    2,
                    2,
                    &[AperyTerm::new(1, 4, one), AperyTerm::new(2, 0, neg_one)],
                ),
            ],
            limits,
        )
        .expect("hermitian q=3");

        assert_eq!(rels.multiplicity(), 3);
        assert_eq!(rels.pair_count(), 3);
        assert_eq!(rels.total_terms(), 5);
        // Leading term at (1, 2) must be x^4 * psi_0 first, then -psi_1
        assert_eq!(
            rels.relation_terms(1, 2),
            &[AperyTerm::new(0, 4, one), AperyTerm::new(1, 0, neg_one)]
        );
        assert_eq!(rels.leading_term(2, 2), Some(AperyTerm::new(1, 4, one)));
        assert_eq!(rels.get(0, 2), Some(&[AperyTerm::new(2, 0, one)][..]));
        assert_eq!(rels.get(3, 0), None);

        // Check (psi_1 + psi_2)^3 = psi_1^3 + psi_2^3 in char 3!
        let sum = [AperyTerm::new(1, 0, one), AperyTerm::new(2, 0, one)];
        assert_eq!(sum[0].residue(), 1);
        assert_eq!(sum[0].x_power(), 0);
        assert_eq!(sum[0].coeff(), one);
        let sq = rels.multiply_terms(&sum, &sum).expect("sq");
        let cube = rels.multiply_terms(&sq, &sum).expect("cube");
        assert_eq!(rels, rels.clone());
        let p1_3 = rels
            .multiply_terms(&[AperyTerm::new(1, 0, one)], rels.relation_terms(1, 1))
            .expect("y^3");
        let p2_3 = rels
            .multiply_terms(&[AperyTerm::new(2, 0, one)], rels.relation_terms(2, 2))
            .expect("y^6");
        // y^3 + y^6: y^3 = x^4 - y, y^6 = (x^4 - y)^2 = x^8 - 2x^4 y + y^2 = x^8 + x^4 y + y^2
        // Sum = x^8 + x^4 y + x^4 + y^2 - y
        assert_eq!(
            cube,
            vec![
                AperyTerm::new(0, 8, one),
                AperyTerm::new(1, 4, one),
                AperyTerm::new(0, 4, one),
                AperyTerm::new(2, 0, one),
                AperyTerm::new(1, 0, neg_one),
            ]
        );
        // Check cube == p1_3 + p2_3
        let mut combined = p1_3;
        combined.extend_from_slice(&p2_3);
        // Multiply by 1 to normalize sum
        let sum_cubes = rels
            .multiply_terms(&combined, &[AperyTerm::new(0, 0, one)])
            .expect("norm");
        assert_eq!(cube, sum_cubes);
    }

    #[test]
    fn hermitian_q4_binary_and_scaled_469() {
        let limits = Limits::default();
        // Binary Hermitian q0 = 4: y^4 + y = x^5 over GF(16)
        let sg45 = NumericalSemigroup::new(&[4, 5], 16, limits).expect("4,5");
        let one = Elem::<Gf16>::ONE;
        let alpha = Elem::<Gf16>::from_raw(2);
        let rels_bin = AperyRelations::<Gf16>::new(
            &sg45,
            &[
                (1, 1, &[AperyTerm::new(2, 0, one)]),
                (1, 2, &[AperyTerm::new(3, 0, one)]),
                (
                    1,
                    3,
                    &[AperyTerm::new(0, 5, one), AperyTerm::new(1, 0, one)],
                ),
                (
                    2,
                    2,
                    &[AperyTerm::new(0, 5, one), AperyTerm::new(1, 0, one)],
                ),
                (
                    2,
                    3,
                    &[AperyTerm::new(1, 5, one), AperyTerm::new(2, 0, one)],
                ),
                (
                    3,
                    3,
                    &[AperyTerm::new(2, 5, one), AperyTerm::new(3, 0, one)],
                ),
            ],
            limits,
        )
        .expect("hermitian q=4");
        assert_eq!(rels_bin.pair_count(), 6);
        let prod = rels_bin
            .multiply_terms(
                &[
                    AperyTerm::new(2, 1, alpha),
                    AperyTerm::new(0, 0, Elem::<Gf16>::ZERO),
                ],
                &[
                    AperyTerm::new(3, 2, alpha),
                    AperyTerm::new(1, 0, Elem::<Gf16>::ZERO),
                ],
            )
            .expect("mul");
        assert_eq!(
            prod,
            vec![
                AperyTerm::new(1, 8, alpha.square()),
                AperyTerm::new(2, 3, alpha.square()),
            ]
        );

        // <4, 6, 9> over GF(7) with scaled Apéry generators:
        // x = t^4, psi_1 = 2 t^9, psi_2 = 3 t^6, psi_3 = 5 t^{15}
        let sg469 = NumericalSemigroup::new(&[4, 6, 9], 12, limits).expect("4,6,9");
        let c1 = c::<Gf7>(2);
        let c2 = c::<Gf7>(3);
        let c3 = c::<Gf7>(5);
        let inv_c1 = c1.inv();
        let inv_c2 = c2.inv();
        let inv_c3 = c3.inv();
        let rels_469 = AperyRelations::<Gf7>::new(
            &sg469,
            &[
                // psi_1^2 = 4 t^{18} = 4 x^3 (psi_2 / 3)
                (1, 1, &[AperyTerm::new(2, 3, c1.mul(c1).mul(inv_c2))]),
                // psi_1 psi_2 = 6 t^{15} = 6 (psi_3 / 5)
                (1, 2, &[AperyTerm::new(3, 0, c1.mul(c2).mul(inv_c3))]),
                // psi_1 psi_3 = 10 t^{24} = 10 x^6
                (1, 3, &[AperyTerm::new(0, 6, c1.mul(c3))]),
                // psi_2^2 = 9 t^{12} = 9 x^3
                (2, 2, &[AperyTerm::new(0, 3, c2.mul(c2))]),
                // psi_2 psi_3 = 15 t^{21} = 15 x^3 (psi_1 / 2)
                (2, 3, &[AperyTerm::new(1, 3, c2.mul(c3).mul(inv_c1))]),
                // psi_3^2 = 25 t^{30} = 25 x^6 (psi_2 / 3)
                (3, 3, &[AperyTerm::new(2, 6, c3.mul(c3).mul(inv_c2))]),
            ],
            limits,
        )
        .expect("scaled 4,6,9");
        assert_ne!(
            rels_469.leading_term(1, 2).expect("lead").coeff,
            Elem::<Gf7>::ONE
        );
    }

    #[test]
    fn rejects_invalid_non_associative_and_limit_exceeded_apery_relations() {
        let limits = Limits::default();
        let sg = NumericalSemigroup::new(&[3, 4], 10, limits).expect("3,4");
        let one = Elem::<Gf3>::ONE;
        let two = c::<Gf3>(2);

        // Missing pair
        assert!(matches!(
            AperyRelations::<Gf3>::new(&sg, &[(1, 1, &[AperyTerm::new(2, 0, one)])], limits),
            Err(Error::InvalidRelation { .. })
        ));

        // Duplicate pair
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Out-of-range pair index
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (3, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Out-of-range residue in terms
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (1, 1, &[AperyTerm::new(3, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Term exceeds product order
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (1, 1, &[AperyTerm::new(2, 1, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Missing / cancelling leading term
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (
                        1,
                        1,
                        &[
                            AperyTerm::new(2, 0, one),
                            AperyTerm::new(2, 0, two),
                            AperyTerm::new(1, 0, one),
                        ]
                    ),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
    }

    #[test]
    fn rejects_non_associative_identity_and_limit_apery_relations() {
        let limits = Limits::default();
        let sg = NumericalSemigroup::new(&[3, 4], 10, limits).expect("3,4");
        let one = Elem::<Gf3>::ONE;

        // Invalid identity pair (0, 1) and duplicate (0, 1)
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (0, 1, &[AperyTerm::new(1, 0, c::<Gf3>(2))]),
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (0, 1, &[AperyTerm::new(1, 0, one)]),
                    (0, 1, &[AperyTerm::new(1, 0, one)]),
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Non-associative: psi_1^2 = psi_2, psi_1 psi_2 = x^4, psi_2^2 = x^4 psi_1 + psi_1 (breaks associativity!)
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (
                        2,
                        2,
                        &[AperyTerm::new(1, 4, one), AperyTerm::new(1, 0, one)]
                    ),
                ],
                limits,
            ),
            Err(Error::InvalidRelation {
                reason: "non-associative apery relations"
            })
        ));
    }

    #[test]
    fn rejects_non_associative_distinct_triple_and_limits() {
        let limits = Limits::default();
        let sg = NumericalSemigroup::new(&[3, 4], 10, limits).expect("3,4");
        let one = Elem::<Gf3>::ONE;

        // Non-associative distinct triple (1, 2, 3) on m1 = 4
        let sg45 = NumericalSemigroup::new(&[4, 5], 12, limits).expect("4,5");
        let g16_one = Elem::<Gf16>::ONE;
        assert!(matches!(
            AperyRelations::<Gf16>::new(
                &sg45,
                &[
                    (1, 1, &[AperyTerm::new(2, 0, g16_one)]),
                    (1, 2, &[AperyTerm::new(3, 0, g16_one)]),
                    (
                        1,
                        3,
                        &[AperyTerm::new(0, 5, g16_one), AperyTerm::new(1, 0, g16_one)],
                    ),
                    (
                        2,
                        2,
                        &[AperyTerm::new(0, 5, g16_one), AperyTerm::new(2, 0, g16_one)],
                    ),
                    (
                        2,
                        3,
                        &[AperyTerm::new(1, 5, g16_one), AperyTerm::new(2, 0, g16_one)],
                    ),
                    (
                        3,
                        3,
                        &[AperyTerm::new(2, 5, g16_one), AperyTerm::new(3, 0, g16_one)],
                    ),
                ],
                limits,
            ),
            Err(Error::InvalidRelation {
                reason: "non-associative apery relations"
            })
        ));

        // Limits max_relations
        let tight_rel = Limits::new(100, 2, 1024 * 1024);
        assert!(matches!(
            AperyRelations::<Gf3>::new(
                &sg,
                &[
                    (1, 1, &[AperyTerm::new(2, 0, one)]),
                    (1, 2, &[AperyTerm::new(0, 4, one)]),
                    (2, 2, &[AperyTerm::new(1, 4, one)]),
                ],
                tight_rel,
            ),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));

        // Trivial <1> semigroup has 0 pairs
        let rs = NumericalSemigroup::new(&[1], 4, limits).expect("rs");
        let rs_rels = AperyRelations::<Gf3>::new(&rs, &[], limits).expect("rs rels");
        assert_eq!(rs_rels.pair_count(), 0);
        assert_eq!(rs_rels.total_terms(), 0);
        assert_eq!(rs_rels.relation_terms(0, 0), &[AperyTerm::new(0, 0, one)]);
        assert!(matches!(
            rs_rels.multiply_terms(&[AperyTerm::new(1, 0, one)], &[AperyTerm::new(0, 0, one)]),
            Err(Error::InvalidRelation { .. })
        ));
    }
}
