//! Multivariate polynomial division and reduced Gröbner bases via Buchberger's algorithm.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

use super::grid::{MonomialGrid, try_push_fallible, validate_order};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_extend_exact, try_reserve_vec};
use crate::params::Limits;

/// Reusable scratch buffers across S-polynomial constructions and divisions.
pub(crate) struct ReduceScratch<F: FieldBuffer, const R: usize> {
    cur: Vec<Term<F, R>>,
    next: Vec<Term<F, R>>,
    rem: Vec<Term<F, R>>,
}

impl<F: FieldBuffer, const R: usize> ReduceScratch<F, R> {
    pub(crate) const fn new() -> Self {
        Self {
            cur: Vec::new(),
            next: Vec::new(),
            rem: Vec::new(),
        }
    }
}

/// Internal sparse polynomial with terms strictly descending under a [`MonomialOrder`].
#[derive(Clone, Debug)]
pub(crate) struct OrderedPoly<F: FieldBuffer, const R: usize> {
    pub(crate) terms: Vec<Term<F, R>>,
}

impl<F: FieldBuffer, const R: usize> OrderedPoly<F, R> {
    pub(crate) fn from_sparse(
        order: &MonomialOrder<R>,
        poly: &SparsePolynomial<F, R>,
    ) -> Result<Self, Error> {
        let src = poly.terms();
        let mut terms = try_reserve_vec(src.len(), "ordered polynomial terms")?;
        for &term in src {
            if !term.coefficient.is_zero() {
                terms.push(term);
            }
        }
        terms.sort_by(|a, b| order.compare(&b.exponents, &a.exponents));
        Ok(Self { terms })
    }

    pub(crate) fn lm(&self) -> MultiIndex<R> {
        self.terms[0].exponents
    }

    pub(crate) fn lc(&self) -> Elem<F> {
        self.terms[0].coefficient
    }

    pub(crate) fn make_monic(&mut self) -> Result<(), Error> {
        let Some(first) = self.terms.first() else {
            return Ok(());
        };
        let lc = first.coefficient;
        if lc.is_zero() {
            return Err(Error::InvalidRelation {
                reason: "zero leading coefficient",
            });
        }
        if !lc.is_one() {
            let inv = lc.inv();
            for term in &mut self.terms {
                term.coefficient = term.coefficient.mul(inv);
            }
        }
        Ok(())
    }

    fn spolynomial_into(
        f: &Self,
        g: &Self,
        order: &MonomialOrder<R>,
        max_terms: usize,
        out: &mut Vec<Term<F, R>>,
    ) -> Result<(), Error> {
        let lcm = exponent_lcm(&f.lm(), &g.lm());
        let shift_f = lcm.checked_sub(&f.lm()).ok_or(Error::GeometryOverflow {
            resource: "S-polynomial shift",
        })?;
        let shift_g = lcm.checked_sub(&g.lm()).ok_or(Error::GeometryOverflow {
            resource: "S-polynomial shift",
        })?;
        merge_shifted_sub_into(
            &f.terms[1..],
            Some(&shift_f),
            Elem::<F>::ONE,
            &g.terms[1..],
            Some(&shift_g),
            Elem::<F>::ONE,
            order,
            max_terms,
            out,
        )
    }
}

fn shift_exponent<const R: usize>(
    exp: MultiIndex<R>,
    shift: Option<&MultiIndex<R>>,
) -> Result<MultiIndex<R>, Error> {
    match shift {
        Some(s) => exp.checked_add(s).ok_or(Error::GeometryOverflow {
            resource: "monomial exponent sum",
        }),
        None => Ok(exp),
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_shifted_sub_into<F: FieldBuffer, const R: usize>(
    left: &[Term<F, R>],
    left_shift: Option<&MultiIndex<R>>,
    left_scale: Elem<F>,
    right: &[Term<F, R>],
    right_shift: Option<&MultiIndex<R>>,
    right_scale: Elem<F>,
    order: &MonomialOrder<R>,
    max_terms: usize,
    out: &mut Vec<Term<F, R>>,
) -> Result<(), Error> {
    let cap = checked_add(left.len(), right.len(), "polynomial merge terms")?;
    if cap > max_terms {
        return Err(Error::ResourceLimit {
            resource: "relations",
            required: cap,
            limit: max_terms,
        });
    }
    out.clear();
    if out.capacity() < cap {
        try_extend_exact(out, cap, "merged polynomial terms")?;
    }
    let mut i = 0_usize;
    let mut j = 0_usize;

    while i < left.len() && j < right.len() {
        let l_exp = shift_exponent(left[i].exponents, left_shift)?;
        let r_exp = shift_exponent(right[j].exponents, right_shift)?;
        match order.compare(&l_exp, &r_exp) {
            Ordering::Greater => {
                let coeff = left[i].coefficient.mul(left_scale);
                if !coeff.is_zero() {
                    out.push(Term {
                        exponents: l_exp,
                        coefficient: coeff,
                    });
                }
                i += 1;
            }
            Ordering::Less => {
                let coeff = right[j].coefficient.mul(right_scale).neg();
                if !coeff.is_zero() {
                    out.push(Term {
                        exponents: r_exp,
                        coefficient: coeff,
                    });
                }
                j += 1;
            }
            Ordering::Equal => {
                let coeff = left[i]
                    .coefficient
                    .mul(left_scale)
                    .sub(right[j].coefficient.mul(right_scale));
                if !coeff.is_zero() {
                    out.push(Term {
                        exponents: l_exp,
                        coefficient: coeff,
                    });
                }
                i += 1;
                j += 1;
            }
        }
    }

    for term in &left[i..] {
        let coeff = term.coefficient.mul(left_scale);
        if !coeff.is_zero() {
            out.push(Term {
                exponents: shift_exponent(term.exponents, left_shift)?,
                coefficient: coeff,
            });
        }
    }
    for term in &right[j..] {
        let coeff = term.coefficient.mul(right_scale).neg();
        if !coeff.is_zero() {
            out.push(Term {
                exponents: shift_exponent(term.exponents, right_shift)?,
                coefficient: coeff,
            });
        }
    }

    Ok(())
}

/// Reduces `scratch.cur` modulo `basis` (optionally skipping `skip_idx`), storing the
/// canonical remainder in `scratch.rem` and reusing `scratch.next` across division steps.
fn reduce_scratch<F: FieldBuffer, const R: usize>(
    basis: &[OrderedPoly<F, R>],
    skip_idx: Option<usize>,
    order: &MonomialOrder<R>,
    max_terms: usize,
    scratch: &mut ReduceScratch<F, R>,
) -> Result<(), Error> {
    scratch.rem.clear();
    let mut head = 0_usize;
    while head < scratch.cur.len() {
        let lt = scratch.cur[head];
        let mut divisor: Option<(&OrderedPoly<F, R>, MultiIndex<R>)> = None;
        for (idx, g) in basis.iter().enumerate() {
            if skip_idx == Some(idx) {
                continue;
            }
            if let Some(shift) = lt.exponents.checked_sub(&g.lm()) {
                divisor = Some((g, shift));
                break;
            }
        }
        if let Some((g, shift)) = divisor {
            let scale = if g.lc().is_one() {
                lt.coefficient
            } else {
                let g_lc = g.lc();
                if g_lc.is_zero() {
                    return Err(Error::InvalidRelation {
                        reason: "zero leading coefficient in divisor",
                    });
                }
                lt.coefficient.mul(g_lc.inv())
            };
            merge_shifted_sub_into(
                &scratch.cur[head + 1..],
                None,
                Elem::<F>::ONE,
                &g.terms[1..],
                Some(&shift),
                scale,
                order,
                max_terms,
                &mut scratch.next,
            )?;
            core::mem::swap(&mut scratch.cur, &mut scratch.next);
            head = 0;
        } else {
            if scratch.rem.len() >= max_terms {
                return Err(Error::ResourceLimit {
                    resource: "relations",
                    required: scratch.rem.len().saturating_add(1),
                    limit: max_terms,
                });
            }
            try_push_fallible(&mut scratch.rem, lt, "normal form remainder")?;
            head += 1;
        }
    }
    Ok(())
}

fn clone_terms<F: FieldBuffer, const R: usize>(
    src: &[Term<F, R>],
    resource: &'static str,
) -> Result<Vec<Term<F, R>>, Error> {
    let mut dst = try_reserve_vec(src.len(), resource)?;
    dst.extend_from_slice(src);
    Ok(dst)
}

#[must_use]
fn exponent_lcm<const R: usize>(a: &MultiIndex<R>, b: &MultiIndex<R>) -> MultiIndex<R> {
    let mut lcm = [0_usize; R];
    for (slot, (&x, &y)) in lcm.iter_mut().zip(a.exponents().iter().zip(b.exponents())) {
        *slot = x.max(y);
    }
    MultiIndex::new(lcm)
}

#[must_use]
pub(crate) fn divides<const R: usize>(divisor: &MultiIndex<R>, target: &MultiIndex<R>) -> bool {
    divisor
        .exponents()
        .iter()
        .zip(target.exponents())
        .all(|(&d, &t)| d <= t)
}

#[must_use]
fn are_coprime<const R: usize>(a: &MultiIndex<R>, b: &MultiIndex<R>) -> bool {
    a.exponents()
        .iter()
        .zip(b.exponents())
        .all(|(&x, &y)| x == 0 || y == 0)
}

#[derive(Clone, Debug)]
struct CriticalPair<const R: usize> {
    i: usize,
    j: usize,
    lcm: MultiIndex<R>,
}

/// Reduced Gröbner basis of a polynomial ideal in `F_q[x_0, ..., x_{R-1}]`
/// under a fixed [`MonomialOrder`].
///
/// Every stored polynomial is nonzero, monic under [`Self::order`], and interreduced:
/// no term of any basis element is divisible by the leading monomial of any other basis
/// element. Basis elements are ordered strictly ascending by leading monomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroebnerBasis<F: FieldBuffer, const R: usize> {
    order: MonomialOrder<R>,
    basis: Vec<SparsePolynomial<F, R>>,
    leading_monomials: Vec<MultiIndex<R>>,
}

impl<F: FieldBuffer, const R: usize> GroebnerBasis<F, R> {
    /// Compute the unique reduced Gröbner basis of the ideal generated by `generators`
    /// under `order` via Buchberger's algorithm with Gebauer–Möller criteria.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` has any zero weight,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// exponent or byte overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn from_generators(
        order: MonomialOrder<R>,
        generators: &[SparsePolynomial<F, R>],
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_order(&order)?;

        let mut initial = try_reserve_vec(generators.len(), "groebner initial generators")?;
        for gen_poly in generators {
            if !gen_poly.is_zero() {
                let mut ordered = OrderedPoly::from_sparse(&order, gen_poly)?;
                ordered.make_monic()?;
                initial.push(ordered);
            }
        }

        // Sort initial generators ascending by leading monomial so smaller divisors come first.
        initial.sort_by(|a, b| order.compare(&a.lm(), &b.lm()));

        let mut work_basis: Vec<OrderedPoly<F, R>> = Vec::new();
        let mut pairs: Vec<CriticalPair<R>> = Vec::new();
        let mut lcms: Vec<MultiIndex<R>> = Vec::new();
        let mut scratch = ReduceScratch::new();
        let max_terms = limits.max_relations();

        for mut gen_poly in initial {
            core::mem::swap(&mut scratch.cur, &mut gen_poly.terms);
            reduce_scratch(&work_basis, None, &order, max_terms, &mut scratch)?;
            if scratch.rem.is_empty() {
                continue;
            }
            let mut h = OrderedPoly {
                terms: clone_terms(&scratch.rem, "groebner basis term")?,
            };
            h.make_monic()?;
            if h.lm() == MultiIndex::new([0; R]) {
                return Self::from_final_ordered_owned(order, alloc::vec![h], limits);
            }
            update_basis_and_pairs(&mut work_basis, &mut pairs, &mut lcms, h, &order, limits)?;
        }

        while let Some(pair) = pairs.pop() {
            OrderedPoly::spolynomial_into(
                &work_basis[pair.i],
                &work_basis[pair.j],
                &order,
                max_terms,
                &mut scratch.cur,
            )?;
            reduce_scratch(&work_basis, None, &order, max_terms, &mut scratch)?;
            if scratch.rem.is_empty() {
                continue;
            }
            let mut h = OrderedPoly {
                terms: clone_terms(&scratch.rem, "groebner basis term")?,
            };
            h.make_monic()?;
            if h.lm() == MultiIndex::new([0; R]) {
                return Self::from_final_ordered_owned(order, alloc::vec![h], limits);
            }
            update_basis_and_pairs(&mut work_basis, &mut pairs, &mut lcms, h, &order, limits)?;
        }

        let interreduced = minimalize_and_interreduce(work_basis, &order, max_terms, &mut scratch)?;
        Self::from_final_ordered_owned(order, interreduced, limits)
    }

    /// Validate and wrap an already-reduced Gröbner basis under `order`.
    ///
    /// Verifies that every element is nonzero and monic, that no leading monomial divides
    /// any term of another basis element, and that every non-coprime S-polynomial reduces
    /// to zero modulo `basis`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` has any zero weight,
    /// [`Error::InvalidRelation`] if `basis` is not a valid reduced Gröbner basis,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn from_reduced(
        order: MonomialOrder<R>,
        basis: &[SparsePolynomial<F, R>],
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_order(&order)?;

        let mut ordered = try_reserve_vec(basis.len(), "validated reduced basis")?;
        for poly in basis {
            if poly.is_zero() {
                return Err(Error::InvalidRelation {
                    reason: "reduced Gröbner basis cannot contain zero polynomial",
                });
            }
            let op = OrderedPoly::from_sparse(&order, poly)?;
            if !op.lc().is_one() {
                return Err(Error::InvalidRelation {
                    reason: "reduced Gröbner basis polynomial must be monic",
                });
            }
            ordered.push(op);
        }
        ordered.sort_by(|a, b| order.compare(&a.lm(), &b.lm()));

        for i in 0..ordered.len() {
            let lm_i = ordered[i].lm();
            for (j, g_j) in ordered.iter().enumerate() {
                if i == j {
                    continue;
                }
                if g_j.terms.iter().any(|t| divides(&lm_i, &t.exponents)) {
                    return Err(Error::InvalidRelation {
                        reason: "basis is not minimal and interreduced",
                    });
                }
            }
        }

        let max_terms = limits.max_relations();
        let mut scratch = ReduceScratch::new();
        for i in 0..ordered.len() {
            for j in (i + 1)..ordered.len() {
                if are_coprime(&ordered[i].lm(), &ordered[j].lm()) {
                    continue;
                }
                OrderedPoly::spolynomial_into(
                    &ordered[i],
                    &ordered[j],
                    &order,
                    max_terms,
                    &mut scratch.cur,
                )?;
                reduce_scratch(&ordered, None, &order, max_terms, &mut scratch)?;
                if !scratch.rem.is_empty() {
                    return Err(Error::InvalidRelation {
                        reason: "S-polynomial does not reduce to zero",
                    });
                }
            }
        }

        Self::from_final_ordered_owned(order, ordered, limits)
    }

    pub(crate) fn from_final_ordered_owned(
        order: MonomialOrder<R>,
        ordered: Vec<OrderedPoly<F, R>>,
        limits: Limits,
    ) -> Result<Self, Error> {
        limits.check_horizon(ordered.len())?;

        let mut total_terms = 0_usize;
        for op in &ordered {
            total_terms = checked_add(total_terms, op.terms.len(), "groebner basis terms")?;
        }
        limits.check_relations(total_terms)?;

        let poly_vec_bytes = checked_mul(
            ordered.len(),
            size_of::<SparsePolynomial<F, R>>(),
            "groebner basis bytes",
        )?;
        let lm_bytes = checked_mul(
            ordered.len(),
            size_of::<MultiIndex<R>>(),
            "groebner leading monomial bytes",
        )?;
        let term_bytes = checked_mul(total_terms, size_of::<Term<F, R>>(), "groebner term bytes")?;
        let total_bytes = checked_add(
            checked_add(poly_vec_bytes, lm_bytes, "groebner basis bytes")?,
            term_bytes,
            "groebner basis total bytes",
        )?;
        limits.check_workspace_bytes(total_bytes)?;

        let mut basis = try_reserve_vec(ordered.len(), "groebner basis polynomials")?;
        let mut leading_monomials = try_reserve_vec(ordered.len(), "groebner leading monomials")?;
        for op in ordered {
            leading_monomials.push(op.lm());
            basis.push(SparsePolynomial::from_terms(op.terms));
        }

        Ok(Self {
            order,
            basis,
            leading_monomials,
        })
    }

    /// Monomial ordering governing this Gröbner basis.
    #[must_use]
    pub const fn order(&self) -> &MonomialOrder<R> {
        &self.order
    }

    /// Reduced basis polynomials sorted ascending by leading monomial under [`Self::order`].
    #[must_use]
    pub fn basis(&self) -> &[SparsePolynomial<F, R>] {
        &self.basis
    }

    /// Number of polynomials in the reduced basis.
    #[must_use]
    pub fn len(&self) -> usize {
        self.basis.len()
    }

    /// Returns `true` iff the basis is empty (the zero ideal `(0)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.basis.is_empty()
    }

    /// Returns `true` iff this is the unit ideal `(1)`.
    #[must_use]
    pub fn is_unit(&self) -> bool {
        self.leading_monomials.len() == 1 && self.leading_monomials[0] == MultiIndex::new([0; R])
    }

    /// Leading monomials of [`Self::basis`] in matching order.
    #[must_use]
    pub fn leading_monomials(&self) -> &[MultiIndex<R>] {
        &self.leading_monomials
    }

    /// Returns `true` iff `F_q[x_0, ..., x_{R-1}] / I` is finite-dimensional.
    ///
    /// By the Finiteness Theorem, a non-unit ideal is zero-dimensional iff every coordinate
    /// `k in 0..R` appears as a pure univariate power `x_k^{d_k}` (`d_k >= 1`) among the
    /// basis leading monomials. The unit ideal `(1)` is zero-dimensional with dimension 0.
    #[must_use]
    pub fn is_zero_dimensional(&self) -> bool {
        if self.is_unit() {
            return true;
        }
        for axis in 0..R {
            let has_pure_power = self.leading_monomials.iter().any(|lm| {
                let exps = lm.exponents();
                exps[axis] > 0 && exps.iter().enumerate().all(|(k, &v)| k == axis || v == 0)
            });
            if !has_pure_power {
                return false;
            }
        }
        true
    }

    /// Enumerate all standard monomials $\Delta(I)$ (complement of $\langle \operatorname{LM}(I) \rangle$)
    /// sorted ascending under [`Self::order`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotZeroDimensional`] if the quotient has infinite dimension,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, or [`Error::ReserveFailed`] on OOM.
    pub fn standard_monomials(&self, limits: Limits) -> Result<Vec<MultiIndex<R>>, Error> {
        if !self.is_zero_dimensional() {
            return Err(Error::NotZeroDimensional);
        }
        if self.is_unit() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut cur = [0_usize; R];
        collect_standard_monomials(
            0,
            &self.leading_monomials,
            &mut cur,
            &mut out,
            limits.max_horizon(),
        )?;
        out.sort_by(|a, b| self.order.compare(a, b));
        let bytes = checked_mul(out.len(), size_of::<MultiIndex<R>>(), "standard monomials")?;
        limits.check_workspace_bytes(bytes)?;
        Ok(out)
    }

    /// Construct a [`MonomialGrid`] over the standard monomials $\Delta(I)$ of this
    /// zero-dimensional ideal.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotZeroDimensional`] if the ideal is not zero-dimensional, or
    /// any grid/limit validation error from [`MonomialGrid::from_monomials`].
    pub fn quotient_grid(&self, limits: Limits) -> Result<MonomialGrid<R>, Error> {
        let std_mons = self.standard_monomials(limits)?;
        MonomialGrid::from_monomials(self.order, &std_mons, limits)
    }

    /// Reduce `poly` to its unique canonical normal form modulo this Gröbner basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if intermediate exponents overflow or
    /// [`Error::ReserveFailed`] on OOM.
    pub fn reduce(&self, poly: &SparsePolynomial<F, R>) -> Result<SparsePolynomial<F, R>, Error> {
        if poly.is_zero() || self.is_empty() {
            return Ok(poly.clone());
        }
        if self.is_unit() {
            return Ok(SparsePolynomial::zero());
        }
        let ordered_basis = self.to_ordered_basis()?;
        let op = OrderedPoly::from_sparse(&self.order, poly)?;
        let mut scratch = ReduceScratch::new();
        scratch.cur = op.terms;
        reduce_scratch(&ordered_basis, None, &self.order, usize::MAX, &mut scratch)?;
        Ok(SparsePolynomial::from_terms(scratch.rem))
    }

    /// Reduce the single monomial $x^{\text{exponents}}$ to its canonical normal form modulo
    /// this Gröbner basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] on exponent overflow or [`Error::ReserveFailed`] on OOM.
    pub fn reduce_monomial(
        &self,
        exponents: &MultiIndex<R>,
    ) -> Result<SparsePolynomial<F, R>, Error> {
        if self.is_unit() {
            return Ok(SparsePolynomial::zero());
        }
        let mut terms = try_reserve_vec(1, "single monomial term")?;
        terms.push(Term {
            exponents: *exponents,
            coefficient: Elem::<F>::ONE,
        });
        if self.is_empty() {
            return Ok(SparsePolynomial::from_terms(terms));
        }
        let ordered_basis = self.to_ordered_basis()?;
        let mut scratch = ReduceScratch::new();
        scratch.cur = terms;
        reduce_scratch(&ordered_basis, None, &self.order, usize::MAX, &mut scratch)?;
        Ok(SparsePolynomial::from_terms(scratch.rem))
    }

    pub(crate) fn to_ordered_basis(&self) -> Result<Vec<OrderedPoly<F, R>>, Error> {
        let mut ordered = try_reserve_vec(self.basis.len(), "ordered groebner basis")?;
        for poly in &self.basis {
            ordered.push(OrderedPoly::from_sparse(&self.order, poly)?);
        }
        Ok(ordered)
    }

    pub(crate) fn reduce_monomial_with_scratch<'a>(
        &self,
        exponents: &MultiIndex<R>,
        ordered_basis: &[OrderedPoly<F, R>],
        scratch: &'a mut ReduceScratch<F, R>,
    ) -> Result<&'a [Term<F, R>], Error> {
        scratch.rem.clear();
        if self.is_unit() {
            return Ok(&scratch.rem);
        }
        scratch.cur.clear();
        if scratch.cur.capacity() == 0 {
            try_extend_exact(&mut scratch.cur, 1, "single monomial term")?;
        }
        scratch.cur.push(Term {
            exponents: *exponents,
            coefficient: Elem::<F>::ONE,
        });
        if self.is_empty() {
            core::mem::swap(&mut scratch.rem, &mut scratch.cur);
            return Ok(&scratch.rem);
        }
        reduce_scratch(ordered_basis, None, &self.order, usize::MAX, scratch)?;
        Ok(&scratch.rem)
    }
}

fn minimalize_and_interreduce<F: FieldBuffer, const R: usize>(
    work_basis: Vec<OrderedPoly<F, R>>,
    order: &MonomialOrder<R>,
    max_terms: usize,
    scratch: &mut ReduceScratch<F, R>,
) -> Result<Vec<OrderedPoly<F, R>>, Error> {
    let mut keep = try_reserve_vec(work_basis.len(), "minimal groebner mask")?;
    for idx in 0..work_basis.len() {
        let lm_i = work_basis[idx].lm();
        let dominated = (0..work_basis.len()).any(|other| {
            if other == idx {
                return false;
            }
            let lm_other = work_basis[other].lm();
            if lm_other == lm_i {
                other < idx
            } else {
                divides(&lm_other, &lm_i)
            }
        });
        keep.push(!dominated);
    }

    let mut minimal = Vec::new();
    for (poly, kept) in work_basis.into_iter().zip(keep) {
        if kept {
            try_push_fallible(&mut minimal, poly, "minimal groebner basis")?;
        }
    }

    let mut interreduced = try_reserve_vec(minimal.len(), "interreduced groebner basis")?;
    for idx in 0..minimal.len() {
        scratch.cur.clear();
        if scratch.cur.capacity() < minimal[idx].terms.len() {
            try_extend_exact(
                &mut scratch.cur,
                minimal[idx].terms.len(),
                "interreduction input",
            )?;
        }
        scratch.cur.extend_from_slice(&minimal[idx].terms);
        reduce_scratch(&minimal, Some(idx), order, max_terms, scratch)?;
        let mut reduced = OrderedPoly {
            terms: clone_terms(&scratch.rem, "interreduced polynomial terms")?,
        };
        reduced.make_monic()?;
        interreduced.push(reduced);
    }

    for idx in 0..interreduced.len() {
        core::mem::swap(&mut interreduced[idx].terms, &mut scratch.cur);
        reduce_scratch(&interreduced, Some(idx), order, max_terms, scratch)?;
        core::mem::swap(&mut interreduced[idx].terms, &mut scratch.rem);
        interreduced[idx].make_monic()?;
    }

    interreduced.sort_by(|a, b| order.compare(&a.lm(), &b.lm()));
    Ok(interreduced)
}

fn update_basis_and_pairs<F: FieldBuffer, const R: usize>(
    basis: &mut Vec<OrderedPoly<F, R>>,
    pairs: &mut Vec<CriticalPair<R>>,
    lcms: &mut Vec<MultiIndex<R>>,
    h: OrderedPoly<F, R>,
    order: &MonomialOrder<R>,
    limits: Limits,
) -> Result<(), Error> {
    let t = basis.len();
    let m_t = h.lm();

    // Gebauer-Möller Criterion B: drop old pairs (i, j) whose lcm is strictly covered via t.
    pairs.retain(|pair| {
        if !divides(&m_t, &pair.lcm) {
            return true;
        }
        let lcm_left = exponent_lcm(&basis[pair.i].lm(), &m_t);
        let lcm_right = exponent_lcm(&basis[pair.j].lm(), &m_t);
        lcm_left == pair.lcm || lcm_right == pair.lcm
    });

    // Candidate new pairs (i, t) for 0 <= i < t.
    lcms.clear();
    if lcms.capacity() < t {
        try_extend_exact(lcms, t, "buchberger candidate lcms")?;
    }
    for g_i in basis.iter() {
        lcms.push(exponent_lcm(&g_i.lm(), &m_t));
    }

    // Criteria M and F applied before Criterion T (disjointness must still kill larger LCMs!).
    for i in 0..t {
        let lcm_i = lcms[i];
        let killed = (0..t).any(|k| {
            if k == i {
                return false;
            }
            let lcm_k = lcms[k];
            if !divides(&lcm_k, &lcm_i) {
                return false;
            }
            lcm_k != lcm_i || k < i
        });
        if killed {
            continue;
        }
        // Criterion T: coprime leading monomials always reduce to zero.
        if are_coprime(&basis[i].lm(), &m_t) {
            continue;
        }
        if pairs.len() >= limits.max_relations() {
            return Err(Error::ResourceLimit {
                resource: "relations",
                required: pairs.len().saturating_add(1),
                limit: limits.max_relations(),
            });
        }
        try_push_fallible(
            pairs,
            CriticalPair {
                i,
                j: t,
                lcm: lcm_i,
            },
            "buchberger pair queue",
        )?;
    }

    try_push_fallible(basis, h, "buchberger working basis")?;

    // Check intermediate workspace byte budget.
    let basis_terms: usize = basis.iter().map(|p| p.terms.len()).sum();
    let basis_bytes = checked_mul(
        basis_terms,
        size_of::<Term<F, R>>(),
        "buchberger working basis bytes",
    )?;
    let pair_bytes = checked_mul(
        pairs.len(),
        size_of::<CriticalPair<R>>(),
        "buchberger pair bytes",
    )?;
    limits.check_workspace_bytes(checked_add(
        basis_bytes,
        pair_bytes,
        "buchberger workspace bytes",
    )?)?;

    // Sort descending by LCM so `.pop()` processes the smallest LCM next (normal strategy).
    pairs.sort_by(|a, b| {
        order
            .compare(&b.lcm, &a.lcm)
            .then_with(|| (b.j, b.i).cmp(&(a.j, a.i)))
    });
    Ok(())
}

fn collect_standard_monomials<const R: usize>(
    axis: usize,
    leading_monomials: &[MultiIndex<R>],
    cur: &mut [usize; R],
    out: &mut Vec<MultiIndex<R>>,
    max_horizon: usize,
) -> Result<(), Error> {
    if axis == R {
        return super::grid::try_push_capped(
            out,
            MultiIndex::new(*cur),
            max_horizon,
            "standard monomials",
        );
    }
    for exp in 0.. {
        cur[axis] = exp;
        let probe = MultiIndex::new(*cur);
        // Since cur[axis + 1..] are all 0, any divisor of `probe` is also a divisor of all
        // extensions with cur[axis] >= exp and arbitrary cur[axis + 1..].
        if leading_monomials.iter().any(|lm| divides(lm, &probe)) {
            break;
        }
        collect_standard_monomials(axis + 1, leading_monomials, cur, out, max_horizon)?;
    }
    cur[axis] = 0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use fgf::binary::{AES, Polynomial as BinPoly};
    use fgf::{Elem, FiniteField};
    use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

    use super::GroebnerBasis;
    use crate::error::Error;
    use crate::params::Limits;

    type F7 = FiniteField<7, 1>;
    type Gf16 = FiniteField<2, 4, BinPoly<0x13>>;
    type Gf256 = FiniteField<2, 8, BinPoly<AES>>;

    fn poly<F: fgf::FieldBuffer, const R: usize>(
        pairs: &[([usize; R], Elem<F>)],
    ) -> SparsePolynomial<F, R> {
        let terms = pairs
            .iter()
            .map(|&(exp, coeff)| Term {
                exponents: MultiIndex::new(exp),
                coefficient: coeff,
            })
            .collect();
        SparsePolynomial::from_terms(terms)
    }

    fn f7(v: u64) -> Elem<F7> {
        Elem::<F7>::from_residue(v).expect("residue")
    }

    #[test]
    fn buchberger_s_polynomials_and_interreduction_over_prime_field() {
        // I = <x^2 + y^2 - 1, x*y - 2> over F_7 under GradedLex (x > y).
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);

        let gb = GroebnerBasis::from_generators(
            MonomialOrder::GradedLex,
            &[g0.clone(), g1.clone()],
            Limits::default(),
        )
        .expect("gb");
        assert!(gb.is_zero_dimensional());
        assert!(!gb.is_unit());
        // Reduced basis has leading monomials x*y, x^2, y^3.
        assert_eq!(
            gb.leading_monomials(),
            &[
                MultiIndex::new([1, 1]),
                MultiIndex::new([2, 0]),
                MultiIndex::new([0, 3]),
            ]
        );
        // Generators must reduce to 0.
        assert!(gb.reduce(&g0).expect("r0").is_zero());
        assert!(gb.reduce(&g1).expect("r1").is_zero());

        // Validate via from_reduced as well.
        let validated =
            GroebnerBasis::from_reduced(MonomialOrder::GradedLex, gb.basis(), Limits::default())
                .expect("from_reduced");
        assert_eq!(validated, gb);

        let std_mons = gb.standard_monomials(Limits::default()).expect("std mons");
        assert_eq!(
            std_mons,
            vec![
                MultiIndex::new([0, 0]),
                MultiIndex::new([0, 1]),
                MultiIndex::new([1, 0]),
                MultiIndex::new([0, 2]),
            ]
        );

        // Reduce x^3: x*(x^2) = x*(1 - y^2) = x - x*y^2 = x - y*(x*y) = x - 2y.
        let x3 = MultiIndex::new([3, 0]);
        let rem = gb.reduce_monomial(&x3).expect("rem x^3");
        assert_eq!(rem, poly::<F7, 2>(&[([1, 0], f7(1)), ([0, 1], f7(5))]));
    }

    #[test]
    fn non_zero_dimensional_ideals_are_detected_and_rejected() {
        // I = <x^2 - y> in 2 variables: infinite quotient dimension.
        let curve = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 1], f7(6))]);
        let gb =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[curve], Limits::default())
                .expect("curve gb");
        assert!(!gb.is_zero_dimensional());
        assert!(matches!(
            gb.standard_monomials(Limits::default()),
            Err(Error::NotZeroDimensional)
        ));
        assert!(matches!(
            gb.quotient_grid(Limits::default()),
            Err(Error::NotZeroDimensional)
        ));

        // Zero ideal in 2 variables is also not zero-dimensional.
        let zero_gb = GroebnerBasis::<F7, 2>::from_generators(
            MonomialOrder::Lex,
            &[SparsePolynomial::zero()],
            Limits::default(),
        )
        .expect("zero gb");
        assert!(zero_gb.is_empty());
        assert!(!zero_gb.is_zero_dimensional());
    }

    #[test]
    fn unit_ideal_and_invalid_reduced_basis_checks() {
        // <x - 1, x - 2> = <1>.
        let p1 = poly::<F7, 2>(&[([1, 0], f7(1)), ([0, 0], f7(6))]);
        let p2 = poly::<F7, 2>(&[([1, 0], f7(1)), ([0, 0], f7(5))]);
        let unit = GroebnerBasis::from_generators(
            MonomialOrder::Lex,
            &[p1.clone(), p2.clone()],
            Limits::default(),
        )
        .expect("unit");
        assert!(unit.is_unit());
        assert!(unit.is_zero_dimensional());
        assert_eq!(
            unit.standard_monomials(Limits::default()).expect("empty"),
            []
        );
        assert!(unit.reduce(&p1).expect("reduce").is_zero());
        assert!(
            unit.reduce_monomial(&MultiIndex::new([1, 0]))
                .expect("reduce_mon")
                .is_zero()
        );

        // Reject zero poly, non-monic, unreduced, and non-Groebner in from_reduced.
        assert!(matches!(
            GroebnerBasis::<F7, 2>::from_reduced(
                MonomialOrder::Lex,
                &[SparsePolynomial::zero()],
                Limits::default()
            ),
            Err(Error::InvalidRelation { .. })
        ));
        let non_monic = poly::<F7, 2>(&[([1, 0], f7(2))]);
        assert!(matches!(
            GroebnerBasis::from_reduced(MonomialOrder::Lex, &[non_monic], Limits::default()),
            Err(Error::InvalidRelation { .. })
        ));
        // Unreduced tail: {x - 1, y + x}.
        let u0 = poly::<F7, 2>(&[([1, 0], f7(1)), ([0, 0], f7(6))]);
        let u1 = poly::<F7, 2>(&[([0, 1], f7(1)), ([1, 0], f7(1))]);
        assert!(matches!(
            GroebnerBasis::from_reduced(MonomialOrder::GradedLex, &[u0, u1], Limits::default()),
            Err(Error::InvalidRelation { .. })
        ));
        // Not a Groebner basis: {x^2 - y, x*y - 2} misses y^3 + 2x - y.
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);
        assert!(matches!(
            GroebnerBasis::from_reduced(MonomialOrder::GradedLex, &[g0, g1], Limits::default()),
            Err(Error::InvalidRelation { .. })
        ));
    }

    #[test]
    fn binary_hermitian_groebner_and_zero_weight_rejection() {
        assert!(matches!(
            GroebnerBasis::<Gf256, 2>::from_generators(
                MonomialOrder::Weighted([0, 4]),
                &[],
                Limits::default()
            ),
            Err(Error::InvalidOrder { .. })
        ));

        // Hermitian curve over GF(16): y^4 + y - x^5 = 0, x^16 - x = 0, y^16 - y = 0.
        // Weighted([4, 5]): w(y^4)=20 == w(x^5)=20, tie-breaker picks y^4.
        let one = Elem::<Gf16>::ONE;
        let curve = poly::<Gf16, 2>(&[([0, 4], one), ([0, 1], one), ([5, 0], one)]);
        let fx = poly::<Gf16, 2>(&[([16, 0], one), ([1, 0], one)]);
        let fy = poly::<Gf16, 2>(&[([0, 16], one), ([0, 1], one)]);
        let gb = GroebnerBasis::from_generators(
            MonomialOrder::Weighted([4, 5]),
            &[curve, fx, fy],
            Limits::default(),
        )
        .expect("hermitian");
        assert!(gb.is_zero_dimensional());
        assert_eq!(gb.len(), 2);
        let grid = gb.quotient_grid(Limits::default()).expect("grid");
        assert_eq!(grid.len(), 64);
    }

    #[test]
    fn limits_reject_oversized_groebner_basis() {
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);
        let small = Limits::default().with_max_horizon(2);
        assert!(matches!(
            GroebnerBasis::from_generators(
                MonomialOrder::GradedLex,
                &[g0.clone(), g1.clone()],
                small
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));
        let small_rels = Limits::default().with_max_relations(3);
        assert!(matches!(
            GroebnerBasis::from_generators(
                MonomialOrder::GradedLex,
                &[g0.clone(), g1.clone()],
                small_rels
            ),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));
        let small_bytes = Limits::default().with_max_workspace_bytes(16);
        assert!(matches!(
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], small_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));
    }

    #[test]
    fn zero_variable_and_non_monic_generators() {
        let z0 =
            GroebnerBasis::<F7, 0>::from_generators(MonomialOrder::Lex, &[], Limits::default())
                .expect("z0");
        assert!(z0.is_zero_dimensional());
        assert_eq!(
            z0.standard_monomials(Limits::default()).expect("1").len(),
            1
        );
        assert_eq!(
            z0.reduce_monomial(&MultiIndex::new([])).expect("red"),
            poly::<F7, 0>(&[([], f7(1))])
        );

        let c2 = poly::<F7, 0>(&[([], f7(3))]);
        let u0 =
            GroebnerBasis::<F7, 0>::from_generators(MonomialOrder::Lex, &[c2], Limits::default())
                .expect("u0");
        assert!(u0.is_unit());

        // Non-monic generators normalize properly.
        let p = poly::<F7, 2>(&[([2, 0], f7(3)), ([0, 0], f7(4))]); // 3 x^2 + 4 = 0 => x^2 + 6 = 0
        let q = poly::<F7, 2>(&[([0, 2], f7(5)), ([0, 0], f7(2))]); // 5 y^2 + 2 = 0 => y^2 + 6 = 0
        let gb =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[p, q], Limits::default())
                .expect("non-monic");
        assert_eq!(
            gb.basis()[0],
            poly::<F7, 2>(&[([0, 2], f7(1)), ([0, 0], f7(6))])
        );
        assert_eq!(
            gb.basis()[1],
            poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 0], f7(6))])
        );
    }
}
