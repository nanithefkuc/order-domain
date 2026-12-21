//! Affine quotient algebras, fast field-equation reduction, and CSR normal forms.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{MonomialOrder, MultiIndex};

use super::grid::{MonomialGrid, validate_order};
use super::groebner::{GroebnerBasis, ReduceScratch};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec};
use crate::params::Limits;

/// Result of reducing a monomial $x^{\alpha}$ modulo an [`AffineQuotient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction<'a, F: FieldBuffer> {
    /// Single-term reduction `coeff * grid.monomial(index)` (covers standard basis
    /// monomials, the `x_k^q == x_k` fast path, and single-term normal forms).
    Monomial(u32, Elem<F>),
    /// Sparse normal-form linear combination `(basis_index, coeff)` with nonzero
    /// coefficients, strictly ascending `basis_index` (empty slice when reducing to zero),
    /// and every `grid.monomial(basis_index as usize)` strictly less than the input
    /// exponent under `grid.order()`.
    LinearCombination(&'a [(u32, Elem<F>)]),
}

impl<F: FieldBuffer> Reduction<'_, F> {
    /// Returns `true` when the normal form is identically zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Monomial(_, coeff) => coeff.is_zero(),
            Self::LinearCombination(terms) => terms.is_empty(),
        }
    }
}

/// Zero-dimensional affine quotient algebra `F_q[x_0, ..., x_{R-1}] / I`.
///
/// Supports both:
/// - **Fast field-equation mode** (`I = <x_0^q - x_0, ..., x_{R-1}^q - x_{R-1}>`),
///   reducing every exponent coordinate `e_k >= q` in `O(1)` via
///   `1 + ((e_k - 1) % (q - 1))` with zero CSR allocation.
/// - **General zero-dimensional mode** constructed from a reduced [`GroebnerBasis`],
///   storing precomputed CSR normal-form reductions across all pairwise products of
///   standard monomials, minimal exterior frontier shifts, and optional caller frontier
///   monomials.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineQuotient<F: FieldBuffer, const R: usize> {
    grid: MonomialGrid<R>,
    field_degree_cap: Option<usize>,
    groebner: Option<GroebnerBasis<F, R>>,
    frontier_exponents: Vec<MultiIndex<R>>,
    csr_offsets: Vec<usize>,
    csr_terms: Vec<(u32, Elem<F>)>,
}

impl<F: FieldBuffer, const R: usize> AffineQuotient<F, R> {
    /// Construct the pure field-equation quotient `F_q[x_0, ..., x_{R-1}] /
    /// (x_0^q - x_0, ..., x_{R-1}^q - x_{R-1})` under `order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order` has any zero weight,
    /// [`Error::GeometryOverflow`] if `F::ORDER` or $q^R$ overflows `usize`,
    /// [`Error::ResourceLimit`] if the grid exceeds `limits`, or [`Error::ReserveFailed`]
    /// on OOM.
    pub fn field_equations(order: MonomialOrder<R>, limits: Limits) -> Result<Self, Error> {
        validate_order(&order)?;
        let q = usize::try_from(F::ORDER).map_err(|_| Error::GeometryOverflow {
            resource: "field order",
        })?;
        if q < 2 {
            return Err(Error::InvalidRelation {
                reason: "field order must be at least two",
            });
        }
        let max_exponents = [q - 1; R];
        let grid = MonomialGrid::from_box(order, max_exponents, limits)?;
        Ok(Self {
            grid,
            field_degree_cap: Some(q),
            groebner: None,
            frontier_exponents: Vec::new(),
            csr_offsets: Vec::new(),
            csr_terms: Vec::new(),
        })
    }

    /// Construct a general affine quotient from a zero-dimensional reduced
    /// [`GroebnerBasis`], precomputing CSR normal forms for all pairwise basis products
    /// `b_i + b_j` and minimal exterior shifts `b_i + e_k`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotZeroDimensional`] if `basis` is not zero-dimensional,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// exponent or byte overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn from_groebner(basis: GroebnerBasis<F, R>, limits: Limits) -> Result<Self, Error> {
        Self::from_groebner_with_frontier(basis, &[], limits)
    }

    /// Construct a general affine quotient from a zero-dimensional reduced
    /// [`GroebnerBasis`], precomputing CSR normal forms across pairwise basis products,
    /// immediate exterior shifts, and additional `extra_frontier` monomials.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotZeroDimensional`] if `basis` is not zero-dimensional,
    /// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
    /// exponent or byte overflow, or [`Error::ReserveFailed`] on OOM.
    pub fn from_groebner_with_frontier(
        basis: GroebnerBasis<F, R>,
        extra_frontier: &[MultiIndex<R>],
        limits: Limits,
    ) -> Result<Self, Error> {
        if !basis.is_zero_dimensional() {
            return Err(Error::NotZeroDimensional);
        }

        let grid = basis.quotient_grid(limits)?;
        let frontier_exponents =
            collect_frontier_exponents(&grid, extra_frontier, limits.max_relations())?;
        let CsrTable {
            offsets: csr_offsets,
            terms: csr_terms,
        } = build_csr_table(&basis, &grid, &frontier_exponents, limits)?;

        Ok(Self {
            grid,
            field_degree_cap: None,
            groebner: Some(basis),
            frontier_exponents,
            csr_offsets,
            csr_terms,
        })
    }

    /// Standard monomial grid $\Delta(I)$ forming the vector-space basis of this quotient.
    #[must_use]
    pub const fn grid(&self) -> &MonomialGrid<R> {
        &self.grid
    }

    /// Returns `Some(q)` when this quotient uses the pure field-equation fast path
    /// `x_k^q == x_k` with `q = F::ORDER`, or `None` for general ideal quotients.
    #[must_use]
    pub const fn field_degree_cap(&self) -> Option<usize> {
        self.field_degree_cap
    }

    /// Underlying reduced Gröbner basis when constructed via [`Self::from_groebner`] or
    /// [`Self::from_groebner_with_frontier`], or `None` for pure field equations.
    #[must_use]
    pub const fn groebner_basis(&self) -> Option<&GroebnerBasis<F, R>> {
        self.groebner.as_ref()
    }

    /// Number of precomputed non-basis frontier monomials stored in the CSR table.
    #[must_use]
    pub fn csr_entry_count(&self) -> usize {
        self.frontier_exponents.len()
    }

    /// Total number of nonzero `(basis_index, coeff)` pairs stored in the CSR reduction table.
    #[must_use]
    pub fn csr_term_count(&self) -> usize {
        self.csr_terms.len()
    }

    /// Sorted slice of precomputed non-basis frontier exponents in CSR order.
    #[must_use]
    pub fn frontier_exponents(&self) -> &[MultiIndex<R>] {
        &self.frontier_exponents
    }

    /// Returns `true` if `point` in $\mathbb{F}_q^R$ lies in the vanishing set $V(I)$.
    #[must_use]
    pub fn satisfies_point(&self, point: &[Elem<F>; R]) -> bool {
        match &self.groebner {
            None => true,
            Some(gb) => gb.basis().iter().all(|g| g.evaluate(point).is_zero()),
        }
    }

    /// Fallibly reduce `exp` to a linear combination of standard basis monomials,
    /// returning `None` if `exp` lies outside both [`Self::grid`] and the precomputed CSR
    /// frontier on a general ideal quotient.
    #[must_use]
    pub fn try_reduce_exponent(&self, exp: &MultiIndex<R>) -> Option<Reduction<'_, F>> {
        if let Some(q) = self.field_degree_cap {
            let mut reduced = [0_usize; R];
            for (axis, &val) in exp.exponents().iter().enumerate() {
                reduced[axis] = if val < q {
                    val
                } else {
                    1 + ((val - 1) % (q - 1))
                };
            }
            let idx = self.grid.index_of(&MultiIndex::new(reduced))?;
            let idx_u32 = u32::try_from(idx).ok()?;
            return Some(Reduction::Monomial(idx_u32, Elem::<F>::ONE));
        }

        if let Some(idx) = self.grid.index_of(exp) {
            let idx_u32 = u32::try_from(idx).ok()?;
            return Some(Reduction::Monomial(idx_u32, Elem::<F>::ONE));
        }

        let pos = self
            .frontier_exponents
            .binary_search_by(|probe| probe.exponents().cmp(exp.exponents()))
            .ok()?;
        let terms = &self.csr_terms[self.csr_offsets[pos]..self.csr_offsets[pos + 1]];
        if terms.len() == 1 {
            Some(Reduction::Monomial(terms[0].0, terms[0].1))
        } else {
            Some(Reduction::LinearCombination(terms))
        }
    }

    /// Reduce `exp` to its canonical normal form in the quotient basis [`Self::grid`].
    ///
    /// # Panics
    ///
    /// Panics if `exp` lies outside [`Self::grid`] and the precomputed CSR frontier on a
    /// general ideal quotient.
    #[must_use]
    #[track_caller]
    pub fn reduce_exponent(&self, exp: &MultiIndex<R>) -> Reduction<'_, F> {
        self.try_reduce_exponent(exp).unwrap_or_else(|| {
            panic!(
                "AffineQuotient::reduce_exponent: exponent {:?} is outside precomputed frontier",
                exp.exponents()
            )
        })
    }

    /// Reduce the basis product `grid.monomial(i) + grid.monomial(j)` in this quotient.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.grid().len()`, `j >= self.grid().len()`, or the exponent sum
    /// overflows `usize`.
    #[must_use]
    #[track_caller]
    pub fn multiply_basis(&self, i: usize, j: usize) -> Reduction<'_, F> {
        let len = self.grid.len();
        assert!(
            i < len && j < len,
            "AffineQuotient::multiply_basis: indices ({i}, {j}) out of bounds for basis length {len}"
        );
        let sum = self
            .grid
            .monomial(i)
            .checked_add(self.grid.monomial(j))
            .expect("AffineQuotient::multiply_basis: basis exponent sum overflow");
        self.reduce_exponent(&sum)
    }
}

fn collect_frontier_exponents<const R: usize>(
    grid: &MonomialGrid<R>,
    extra_frontier: &[MultiIndex<R>],
    max_relations: usize,
) -> Result<Vec<MultiIndex<R>>, Error> {
    let mut target_set: BTreeSet<[usize; R]> = BTreeSet::new();

    if grid.is_empty() {
        insert_bounded(&mut target_set, [0; R], max_relations)?;
    } else {
        let n = grid.len();
        for i in 0..n {
            let m_i = grid.monomial(i);
            for axis in 0..R {
                let mut step = [0_usize; R];
                step[axis] = 1;
                let shifted =
                    m_i.checked_add(&MultiIndex::new(step))
                        .ok_or(Error::GeometryOverflow {
                            resource: "quotient frontier shift",
                        })?;
                if grid.index_of(&shifted).is_none() {
                    insert_bounded(&mut target_set, *shifted.exponents(), max_relations)?;
                }
            }
            for j in i..n {
                let sum = m_i
                    .checked_add(grid.monomial(j))
                    .ok_or(Error::GeometryOverflow {
                        resource: "quotient product exponent",
                    })?;
                if grid.index_of(&sum).is_none() {
                    insert_bounded(&mut target_set, *sum.exponents(), max_relations)?;
                }
            }
        }
    }

    for m in extra_frontier {
        if grid.index_of(m).is_none() {
            insert_bounded(&mut target_set, *m.exponents(), max_relations)?;
        }
    }

    let mut frontier_exponents = try_reserve_vec(target_set.len(), "affine frontier exponents")?;
    for exps in target_set {
        frontier_exponents.push(MultiIndex::new(exps));
    }
    Ok(frontier_exponents)
}

struct CsrTable<F: FieldBuffer> {
    offsets: Vec<usize>,
    terms: Vec<(u32, Elem<F>)>,
}

fn build_csr_table<F: FieldBuffer, const R: usize>(
    basis: &GroebnerBasis<F, R>,
    grid: &MonomialGrid<R>,
    frontier_exponents: &[MultiIndex<R>],
    limits: Limits,
) -> Result<CsrTable<F>, Error> {
    let ordered_basis = basis.to_ordered_basis()?;
    let offsets_len = checked_add(frontier_exponents.len(), 1, "affine csr offsets")?;
    let mut csr_offsets = try_reserve_vec(offsets_len, "affine csr offsets")?;
    let mut csr_terms: Vec<(u32, Elem<F>)> = Vec::new();
    let mut scratch = ReduceScratch::new();

    for exp in frontier_exponents {
        csr_offsets.push(csr_terms.len());
        let rem_terms = basis.reduce_monomial_with_scratch(exp, &ordered_basis, &mut scratch)?;
        // `rem_terms` is strictly descending under `grid.order()`; iterating in reverse
        // stores basis indices strictly ascending.
        for term in rem_terms.iter().rev() {
            debug_assert!(
                grid.order().compare(&term.exponents, exp).is_lt(),
                "normal-form term must be strictly smaller than input exponent"
            );
            let idx = grid
                .index_of(&term.exponents)
                .ok_or(Error::InvalidRelation {
                    reason: "normal form contains monomial outside quotient basis",
                })?;
            let idx_u32 = u32::try_from(idx).map_err(|_| Error::GeometryOverflow {
                resource: "affine quotient basis index",
            })?;
            if csr_terms.len() >= limits.max_relations() {
                return Err(Error::ResourceLimit {
                    resource: "relations",
                    required: csr_terms.len().saturating_add(1),
                    limit: limits.max_relations(),
                });
            }
            super::grid::try_push_fallible(
                &mut csr_terms,
                (idx_u32, term.coefficient),
                "affine csr terms",
            )?;
        }
    }
    csr_offsets.push(csr_terms.len());

    let frontier_bytes = checked_mul(
        frontier_exponents.len(),
        size_of::<MultiIndex<R>>(),
        "affine frontier bytes",
    )?;
    let offset_bytes = checked_mul(
        csr_offsets.len(),
        size_of::<usize>(),
        "affine csr offset bytes",
    )?;
    let term_bytes = checked_mul(
        csr_terms.len(),
        size_of::<(u32, Elem<F>)>(),
        "affine csr term bytes",
    )?;
    let csr_bytes = checked_add(
        checked_add(frontier_bytes, offset_bytes, "affine csr bytes")?,
        term_bytes,
        "affine csr bytes",
    )?;
    let total_bytes = checked_add(grid.heap_bytes()?, csr_bytes, "affine total bytes")?;
    limits.check_workspace_bytes(total_bytes)?;

    Ok(CsrTable {
        offsets: csr_offsets,
        terms: csr_terms,
    })
}

fn insert_bounded<const R: usize>(
    set: &mut BTreeSet<[usize; R]>,
    key: [usize; R],
    max_relations: usize,
) -> Result<(), Error> {
    if set.contains(&key) {
        return Ok(());
    }
    if set.len() >= max_relations {
        return Err(Error::ResourceLimit {
            resource: "relations",
            required: set.len().saturating_add(1),
            limit: max_relations,
        });
    }
    set.insert(key);
    Ok(())
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinPoly, Rijndael64};
    use fgf::extension::Extension;
    use fgf::{Elem, FiniteField};
    use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

    use super::{AffineQuotient, Reduction};
    use crate::error::Error;
    use crate::params::Limits;
    use crate::quotient::groebner::GroebnerBasis;

    type F2 = FiniteField<2, 1>;
    type F3 = FiniteField<3, 1>;
    type F7 = FiniteField<7, 1>;
    type Gf4 = FiniteField<2, 2, BinPoly<7>>;
    type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;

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
    fn field_equations_fast_path_reduces_arbitrary_exponents() {
        // F_2^4 (RM_2(r, 4)): x_k^2 == x_k.
        let q2 =
            AffineQuotient::<F2, 4>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("f2^4");
        assert_eq!(q2.field_degree_cap(), Some(2));
        assert_eq!(q2.grid().len(), 16);
        assert!(q2.groebner_basis().is_none());
        assert_eq!(q2.csr_entry_count(), 0);
        assert!(q2.satisfies_point(&[Elem::ONE, Elem::ZERO, Elem::ONE, Elem::ZERO]));

        // Frontier corner (2, 0, 0, 0) reduces to (1, 0, 0, 0) with coeff 1.
        let idx_1000 = q2
            .grid()
            .index_of(&MultiIndex::new([1, 0, 0, 0]))
            .expect("1000");
        assert_eq!(
            q2.reduce_exponent(&MultiIndex::new([2, 0, 0, 0])),
            Reduction::Monomial(u32::try_from(idx_1000).expect("u32"), Elem::ONE)
        );
        assert_eq!(
            q2.reduce_exponent(&MultiIndex::new([5, 0, 3, 0])),
            Reduction::Monomial(
                u32::try_from(
                    q2.grid()
                        .index_of(&MultiIndex::new([1, 0, 1, 0]))
                        .expect("1010")
                )
                .expect("u32"),
                Elem::ONE
            )
        );

        // F_3^2: x_k^3 == x_k, x_k^4 == x_k^2, x_k^5 == x_k.
        let q3 =
            AffineQuotient::<F3, 2>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("f3^2");
        assert_eq!(q3.field_degree_cap(), Some(3));
        assert_eq!(q3.grid().len(), 9);
        let idx_12 = q3.grid().index_of(&MultiIndex::new([1, 2])).expect("1,2");
        let idx_21 = q3.grid().index_of(&MultiIndex::new([2, 1])).expect("2,1");
        assert_eq!(
            q3.reduce_exponent(&MultiIndex::new([3, 4])),
            Reduction::Monomial(u32::try_from(idx_12).expect("u32"), Elem::ONE)
        );
        assert_eq!(
            q3.reduce_exponent(&MultiIndex::new([4, 5])),
            Reduction::Monomial(u32::try_from(idx_21).expect("u32"), Elem::ONE)
        );
        assert!(!q3.reduce_exponent(&MultiIndex::new([0, 0])).is_zero());

        // GF(4)^2: q = 4, frontier 2q - 1 = 7 -> 1 + (7 - 1) % 3 = 1.
        let q4 = AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::Lex, Limits::default())
            .expect("gf4^2");
        assert_eq!(q4.field_degree_cap(), Some(4));
        let idx_13 = q4.grid().index_of(&MultiIndex::new([1, 3])).expect("1,3");
        assert_eq!(
            q4.reduce_exponent(&MultiIndex::new([7, 6])),
            Reduction::Monomial(u32::try_from(idx_13).expect("u32"), Elem::ONE)
        );
    }

    #[test]
    fn field_equations_rejects_huge_field_order_and_zero_weights() {
        assert!(matches!(
            AffineQuotient::<Gf64, 1>::field_equations(MonomialOrder::Lex, Limits::default()),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            AffineQuotient::<FiniteField<2, 8, BinPoly<AES>>, 2>::field_equations(
                MonomialOrder::GradedLex,
                Limits::default()
            ),
            Err(Error::ResourceLimit { .. })
        ));
        assert!(matches!(
            AffineQuotient::<F2, 2>::field_equations(
                MonomialOrder::Weighted([1, 0]),
                Limits::default()
            ),
            Err(Error::InvalidOrder { .. })
        ));
    }

    #[test]
    fn general_groebner_affine_quotient_csr_reductions() {
        // I = <x^2 + y^2 - 1, x*y - 2> over F_7 under GradedLex.
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);
        let gb =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], Limits::default())
                .expect("gb");

        let extra = [MultiIndex::new([3, 0])];
        let quotient =
            AffineQuotient::from_groebner_with_frontier(gb, &extra, Limits::default()).expect("aq");
        assert_eq!(quotient.field_degree_cap(), None);
        assert!(quotient.groebner_basis().is_some());
        assert_eq!(quotient.grid().len(), 4);
        assert!(quotient.csr_entry_count() > 0);
        assert!(quotient.csr_term_count() > 0);
        assert_ne!(quotient.frontier_exponents(), []);

        // Check a valid point on the variety over F_7:
        // x=2, y=1 => x*y = 2, 2^2 + 1^2 = 5 != 1;
        // x=3, y=3 => x*y = 9 = 2, 3^2 + 3^2 = 18 = 4 != 1;
        // Check satisfies_point rejects non-solutions and accepts actual solutions if any.
        assert!(!quotient.satisfies_point(&[f7(2), f7(1)]));

        // Standard monomials: [0,0], [0,1], [1,0], [0,2].
        let i00 = quotient
            .grid()
            .index_of(&MultiIndex::new([0, 0]))
            .expect("00");
        let i01 = quotient
            .grid()
            .index_of(&MultiIndex::new([0, 1]))
            .expect("01");
        let i10 = quotient
            .grid()
            .index_of(&MultiIndex::new([1, 0]))
            .expect("10");
        let i02 = quotient
            .grid()
            .index_of(&MultiIndex::new([0, 2]))
            .expect("02");

        // Basis element reduction returns Monomial(idx, ONE); x*y = 2 returns Monomial(i00, 2).
        assert_eq!(
            quotient.reduce_exponent(&MultiIndex::new([0, 2])),
            Reduction::Monomial(u32::try_from(i02).expect("u32"), f7(1))
        );
        assert_eq!(
            quotient.reduce_exponent(&MultiIndex::new([1, 1])),
            Reduction::Monomial(u32::try_from(i00).expect("u32"), f7(2))
        );

        // x^2 = 1 - y^2 -> [0,0] with coeff 1, [0,2] with coeff 6 (= -1 mod 7).
        assert_eq!(
            quotient.reduce_exponent(&MultiIndex::new([2, 0])),
            Reduction::LinearCombination(&[
                (u32::try_from(i00).expect("u32"), f7(1)),
                (u32::try_from(i02).expect("u32"), f7(6)),
            ])
        );

        // multiply_basis([1,0], [1,0]) matches reduce_exponent([2,0]).
        assert_eq!(
            quotient.multiply_basis(i10, i10),
            quotient.reduce_exponent(&MultiIndex::new([2, 0]))
        );

        // Extra frontier x^3 = x - 2y = x + 5y.
        assert_eq!(
            quotient.reduce_exponent(&MultiIndex::new([3, 0])),
            Reduction::LinearCombination(&[
                (u32::try_from(i01).expect("u32"), f7(5)),
                (u32::try_from(i10).expect("u32"), f7(1)),
            ])
        );

        // Far-out unprecomputed exponent returns None from try_reduce_exponent.
        assert_eq!(
            quotient.try_reduce_exponent(&MultiIndex::new([10, 10])),
            None
        );
    }

    #[test]
    fn affine_quotient_handles_zero_reduction_unit_ideal_and_rejects_infinite_dim() {
        // Non-zero-dimensional ideal rejected.
        let curve = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 1], f7(6))]);
        let gb_inf =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[curve], Limits::default())
                .expect("inf");
        assert!(matches!(
            AffineQuotient::from_groebner(gb_inf, Limits::default()),
            Err(Error::NotZeroDimensional)
        ));

        // I = <x^2, y^2>: x^2 reduces to 0 (empty LinearCombination).
        let x2 = poly::<F7, 2>(&[([2, 0], f7(1))]);
        let y2 = poly::<F7, 2>(&[([0, 2], f7(1))]);
        let gb_nil =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[x2, y2], Limits::default())
                .expect("nil");
        let q_nil = AffineQuotient::from_groebner(gb_nil, Limits::default()).expect("q_nil");
        let red_x2 = q_nil.reduce_exponent(&MultiIndex::new([2, 0]));
        assert_eq!(red_x2, Reduction::LinearCombination(&[]));
        assert!(red_x2.is_zero());
        assert!(q_nil.satisfies_point(&[f7(0), f7(0)]));
        assert!(!q_nil.satisfies_point(&[f7(1), f7(0)]));

        // Unit ideal (1).
        let one = poly::<F7, 2>(&[([0, 0], f7(1))]);
        let gb_unit = GroebnerBasis::from_reduced(MonomialOrder::Lex, &[one], Limits::default())
            .expect("unit");
        let q_unit = AffineQuotient::from_groebner(gb_unit, Limits::default()).expect("q_unit");
        assert!(q_unit.grid().is_empty());
        assert!(q_unit.reduce_exponent(&MultiIndex::new([0, 0])).is_zero());
        assert!(!q_unit.satisfies_point(&[f7(0), f7(0)]));
    }

    #[test]
    fn affine_quotient_limits_reject_excess_csr_relations() {
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);
        let gb =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], Limits::default())
                .expect("gb");

        // Tight relation limit (grid uses 8 anti-diagonal pairs; 8 rejects CSR terms with extra frontier,
        // while 4 rejects the grid itself).
        let tight_grid_rel = Limits::default().with_max_relations(4);
        assert!(matches!(
            AffineQuotient::from_groebner(gb.clone(), tight_grid_rel),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));
        // Test insert_bounded hitting frontier limit (max_relations = 8 allows 8 grid pairs,
        // and 5 default frontier entries + 4 extra entries hits limit 8 inside collect_frontier_exponents).
        let tight_frontier_set = Limits::default().with_max_relations(8);
        assert!(matches!(
            AffineQuotient::from_groebner_with_frontier(
                gb.clone(),
                &[
                    MultiIndex::new([3, 0]),
                    MultiIndex::new([4, 0]),
                    MultiIndex::new([5, 0]),
                    MultiIndex::new([6, 0]),
                ],
                tight_frontier_set
            ),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));
        let tight_csr_rel = Limits::default().with_max_relations(8);
        assert!(matches!(
            AffineQuotient::from_groebner_with_frontier(
                gb.clone(),
                &[MultiIndex::new([3, 0])],
                tight_csr_rel
            ),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));

        // Combined grid + CSR bytes exceed 250 bytes even though grid alone fits.
        let tight_bytes = Limits::default().with_max_workspace_bytes(250);
        assert!(matches!(
            AffineQuotient::from_groebner(gb, tight_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));
    }

    #[test]
    fn affine_quotient_hermitian_gf16_and_point_check() {
        type Gf16 = FiniteField<2, 4, BinPoly<0x13>>;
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
        let aq = AffineQuotient::from_groebner(gb, Limits::default()).expect("aq");
        assert_eq!(aq.grid().len(), 64);
        // (0, 0) and (0, 1) lie on y^4 + y = x^5; (1, 0) does not.
        assert!(aq.satisfies_point(&[Elem::ZERO, Elem::ZERO]));
        assert!(aq.satisfies_point(&[Elem::ZERO, Elem::ONE]));
        assert!(!aq.satisfies_point(&[Elem::ONE, Elem::ZERO]));
        // y^4 reduces to y + x^5 -> 2-term LinearCombination.
        assert!(matches!(
            aq.reduce_exponent(&MultiIndex::new([0, 4])),
            Reduction::LinearCombination(terms) if terms.len() == 2
        ));
    }

    #[test]
    #[should_panic(expected = "outside precomputed frontier")]
    fn reduce_exponent_outside_frontier_panics() {
        let x2 = poly::<F7, 2>(&[([2, 0], f7(1))]);
        let y2 = poly::<F7, 2>(&[([0, 2], f7(1))]);
        let gb =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[x2, y2], Limits::default())
                .expect("nil");
        let aq = AffineQuotient::from_groebner(gb, Limits::default()).expect("aq");
        let _ = aq.reduce_exponent(&MultiIndex::new([10, 10]));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn multiply_basis_oob_panics() {
        let aq = AffineQuotient::<F2, 2>::field_equations(MonomialOrder::Lex, Limits::default())
            .expect("f2^2");
        let _ = aq.multiply_basis(0, 4);
    }
}
