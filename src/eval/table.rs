//! 32-byte-pitched basis-major [`EvaluationTable`] implementation and
//! internal row/relation-validation primitives.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use poly_ring::poly::MultiIndex;

use crate::bounds::OrderTable;
use crate::error::Error;
use crate::geometry::{align_up, checked_add, checked_mul, try_reserve_vec, try_vec_with_elem};
use crate::params::Limits;
use crate::quotient::AffineQuotient;
use crate::semigroup::SemigroupAlgebra;

/// Row base and pitch alignment in bytes (`256`-bit SIMD vector width).
pub(crate) const ALIGN: usize = 32;

/// Stack chunk size for offset/slice gather folds without heap allocation.
const GATHER_CHUNK_LEN: usize = 16;

/// Packed 32-byte-pitched basis-major evaluation matrix
/// `Phi[basis, point] = phi_basis(P_point)` over `F`.
///
/// Basis row `i` stores `point_count` field elements at `i * pitch_bytes()` in
/// canonical little-endian byte order (`point_count * F::BYTES` live bytes),
/// followed by zero padding up to `pitch_bytes()` (a multiple of `32`). The
/// backing region starts on a 32-byte boundary, allowing SIMD gather and dot
/// kernels to operate across every basis row without per-row realignment.
pub struct EvaluationTable<F: FieldBuffer> {
    buf: Vec<u8>,
    offset: usize,
    basis_count: usize,
    point_count: usize,
    pitch_bytes: usize,
    _field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> EvaluationTable<F> {
    /// Constructs an evaluation table from basis-major evaluation rows.
    ///
    /// Each element of `rows` supplies the evaluations of one basis function
    /// across the ordered evaluation point set `0..point_count`. All rows must
    /// be non-empty and share the same point count.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidEvaluationTable`] if `rows` is empty, has zero
    ///   evaluation points, or contains ragged rows of mismatched lengths.
    /// - [`Error::ResourceLimit`] if `rows.len()` exceeds
    ///   [`Limits::max_horizon`] or the required pitched buffer exceeds
    ///   [`Limits::max_workspace_bytes`].
    /// - [`Error::GeometryOverflow`] if byte sizes or alignment overflow
    ///   `usize`/`isize`.
    /// - [`Error::ReserveFailed`] if the backing buffer cannot be allocated.
    pub fn from_rows(rows: &[&[Elem<F>]], limits: Limits) -> Result<Self, Error> {
        Self::from_rows_slices(rows, limits)
    }

    /// Number of basis function rows stored in the table.
    #[must_use]
    pub const fn basis_count(&self) -> usize {
        self.basis_count
    }

    /// Number of evaluation points (columns) per basis row.
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.point_count
    }

    /// Pitched byte stride between consecutive basis rows.
    ///
    /// Always at least `point_count() * F::BYTES` and a multiple of `32`.
    #[must_use]
    pub const fn pitch_bytes(&self) -> usize {
        self.pitch_bytes
    }

    /// 32-byte-aligned, 32-byte-pitched backing byte slice spanning
    /// `basis_count() * pitch_bytes()` bytes.
    #[must_use]
    pub fn region(&self) -> &[u8] {
        let len = self.basis_count * self.pitch_bytes;
        &self.buf[self.offset..self.offset + len]
    }

    /// Live packed byte slice for `basis` (`point_count() * F::BYTES` bytes).
    ///
    /// The returned slice begins on a 32-byte boundary and excludes trailing
    /// pitch padding bytes.
    ///
    /// # Panics
    ///
    /// Panics if `basis >= self.basis_count()`.
    #[must_use]
    #[track_caller]
    pub fn basis_row(&self, basis: usize) -> &[u8] {
        assert!(
            basis < self.basis_count,
            "EvaluationTable::basis_row: basis index {basis} out of bounds for {} basis rows",
            self.basis_count,
        );
        let start = basis * self.pitch_bytes;
        &self.region()[start..start + self.live_bytes()]
    }

    /// Returns the decoded field evaluation `Phi[basis, point]`.
    ///
    /// # Panics
    ///
    /// Panics if `basis >= self.basis_count()` or `point >= self.point_count()`.
    #[must_use]
    #[track_caller]
    pub fn eval_at(&self, basis: usize, point: usize) -> Elem<F> {
        assert!(
            basis < self.basis_count && point < self.point_count,
            "EvaluationTable::eval_at: index ({basis}, {point}) out of bounds for {}x{}",
            self.basis_count,
            self.point_count,
        );
        let start = basis * self.pitch_bytes + point * F::BYTES;
        F::decode(&self.region()[start..start + F::BYTES])
    }

    /// Construct and validate an evaluation table for an Apéry-presented
    /// [`SemigroupAlgebra`] from point evaluations of `x` and the `m₁ - 1`
    /// non-trivial Apéry generators `ψ₁, ..., ψ_{m₁ - 1}`.
    ///
    /// Since `a₀ = 0` corresponds to constant basis function `ψ₀ = 1`, `psi_values`
    /// must contain exactly `semigroup.multiplicity() - 1` slices (empty slice for
    /// `m₁ = 1`). All pairwise Apéry relations in `algebra.apery_relations()` are
    /// verified across every evaluation point.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidEvaluationTable`] if `algebra` has no Apéry relations,
    ///   `x_values` is empty, `psi_values.len() != m₁ - 1`, any row length does
    ///   not match `x_values.len()`, or point values violate an Apéry relation.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] if horizon/memory bounds fail.
    pub fn from_apery_values(
        algebra: &SemigroupAlgebra<F>,
        x_values: &[Elem<F>],
        psi_values: &[&[Elem<F>]],
        limits: Limits,
    ) -> Result<Self, Error> {
        let Some(apery) = algebra.apery_relations() else {
            return Err(Error::InvalidEvaluationTable {
                reason: "semigroup algebra does not provide Apery relations",
            });
        };
        let sg = algebra.semigroup();
        let m1 = sg.multiplicity();
        if psi_values.len() != m1 - 1 {
            return Err(Error::InvalidEvaluationTable {
                reason: "psi_values length must equal multiplicity - 1",
            });
        }
        let point_count = x_values.len();
        if point_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one evaluation point",
            });
        }
        for row in psi_values {
            if row.len() != point_count {
                return Err(Error::InvalidEvaluationTable {
                    reason: "ragged evaluation table rows: point count mismatch",
                });
            }
        }

        let basis_count = algebra.horizon_count();
        let mut table = Self::allocate_zeroed(basis_count, point_count, limits)?;
        if m1 == 1 {
            table.fill_basis_row_constant(0, Elem::<F>::ONE);
            if basis_count > 1 {
                table.fill_basis_row(1, x_values);
                for u in 2..basis_count {
                    table.mul_row_from_earlier_into(u, u - 1, 1);
                }
            }
            return Ok(table);
        }

        let x_table_idx = sg.index_of(m1).filter(|&idx| idx < basis_count);
        for u in 0..basis_count {
            if u == 0 {
                table.fill_basis_row_constant(0, Elem::<F>::ONE);
                continue;
            }
            let gamma = sg.nongap(u);
            let (residue, x_power) =
                sg.apery_decompose(gamma)
                    .ok_or(Error::InvalidEvaluationTable {
                        reason: "semigroup nongap failed Apery decomposition",
                    })?;
            if x_power == 0 {
                table.fill_basis_row(u, psi_values[residue - 1]);
            } else if residue == 0 && x_power == 1 {
                table.fill_basis_row(u, x_values);
            } else {
                let prev_val = checked_add(
                    sg.apery_set()[residue],
                    checked_mul(x_power - 1, m1, "apery basis shift")?,
                    "apery basis value",
                )?;
                let prev_idx = sg.index_of(prev_val).filter(|&idx| idx < u).ok_or(
                    Error::InvalidEvaluationTable {
                        reason: "missing predecessor row in Apery basis",
                    },
                )?;
                let x_idx =
                    x_table_idx
                        .filter(|&idx| idx < u)
                        .ok_or(Error::InvalidEvaluationTable {
                            reason: "missing x basis row in Apery basis",
                        })?;
                table.mul_row_from_earlier_into(u, prev_idx, x_idx);
            }
        }

        table.verify_apery_relations(algebra, apery, x_table_idx, x_values, psi_values)?;

        Ok(table)
    }

    fn verify_apery_relations(
        &self,
        algebra: &SemigroupAlgebra<F>,
        apery: &crate::semigroup::AperyRelations<F>,
        x_table_idx: Option<usize>,
        x_values: &[Elem<F>],
        psi_values: &[&[Elem<F>]],
    ) -> Result<(), Error> {
        let sg = algebra.semigroup();
        let m1 = sg.multiplicity();
        let basis_count = self.basis_count;
        let live = self.live_bytes();
        let pitch = self.pitch_bytes;

        // Allocate one contiguous 32-byte-aligned, 32-byte-pitched scratch slab:
        // [0]: lhs, [1]: rhs, [2]: term, [3]: tmp, followed optionally by packed x
        // and any Apéry generators not already present in `self`.
        let (slab_rows, x_slab_row, psi_slots, psi_slab_rows, mut slab_buf) =
            self.alloc_apery_slab(sg, m1, x_table_idx, x_values, psi_values)?;
        let slab_region_bytes = slab_rows * pitch;
        let slab_off = aligned_offset(&slab_buf);
        let slab = &mut slab_buf[slab_off..slab_off + slab_region_bytes];

        let (work, packed_ro) = slab.split_at_mut(4 * pitch);
        let (lhs_slot, rest) = work.split_at_mut(pitch);
        let (rhs_slot, rest) = rest.split_at_mut(pitch);
        let (term_slot, tmp_slot) = rest.split_at_mut(pitch);
        let lhs_buf = &mut lhs_slot[..live];
        let rhs_buf = &mut rhs_slot[..live];
        let term_buf = &mut term_slot[..live];
        let tmp_buf = &mut tmp_slot[..live];

        let ro_row = |table_idx: Option<usize>, slab_row: Option<usize>| -> &[u8] {
            if let Some(idx) = table_idx {
                self.basis_row(idx)
            } else {
                let slot = slab_row.expect("slab slot assigned for out-of-table row") - 4;
                let start = slot * pitch;
                &packed_ro[start..start + live]
            }
        };
        let x_buf = ro_row(x_table_idx, x_slab_row);

        let mut in_table_terms: Vec<(usize, Elem<F>)> = Vec::new();
        let mut out_terms: Vec<(usize, usize, Elem<F>)> = Vec::new();
        reserve_apery_term_buffers(apery, m1, &mut in_table_terms, &mut out_terms)?;

        for r1 in 1..m1 {
            let r1_buf = ro_row(psi_slots[r1], psi_slab_rows[r1]);
            for r2 in r1..m1 {
                let r2_buf = ro_row(psi_slots[r2], psi_slab_rows[r2]);
                ops::mul_elementwise_into::<F>(lhs_buf, r1_buf, r2_buf);

                in_table_terms.clear();
                out_terms.clear();
                for &term in apery.relation_terms(r1, r2) {
                    let shift = checked_mul(term.x_power(), m1, "apery relation order")?;
                    let val =
                        checked_add(sg.apery_set()[term.residue()], shift, "apery term order")?;
                    if let Some(basis_idx) = sg.index_of(val)
                        && basis_idx < basis_count
                    {
                        in_table_terms.push((basis_idx, term.coeff()));
                    } else {
                        out_terms.push((term.residue(), term.x_power(), term.coeff()));
                    }
                }

                if in_table_terms.is_empty() {
                    rhs_buf.fill(0);
                } else {
                    self.fold_terms_into(rhs_buf, &in_table_terms);
                }
                for &(residue, x_power, coeff) in &out_terms {
                    let psi_row =
                        (residue != 0).then(|| ro_row(psi_slots[residue], psi_slab_rows[residue]));
                    let direct_row = if x_power == 0 {
                        psi_row
                    } else if residue == 0 {
                        x_power
                            .checked_mul(m1)
                            .and_then(|v| sg.index_of(v))
                            .filter(|&i| i < basis_count)
                            .map(|i| self.basis_row(i))
                    } else {
                        None
                    };
                    let src_row = if let Some(row) = direct_row {
                        row
                    } else {
                        eval_apery_term_packed_into::<F>(
                            term_buf,
                            tmp_buf,
                            self,
                            sg,
                            m1,
                            basis_count,
                            x_buf,
                            psi_row,
                            x_power,
                        );
                        &*term_buf
                    };
                    if coeff.is_one() {
                        ops::add_assign::<F>(rhs_buf, src_row);
                    } else {
                        ops::mul_add::<F>(rhs_buf, coeff, src_row);
                    }
                }
                if !ops::is_equal::<F>(lhs_buf, rhs_buf) {
                    return Err(Error::InvalidEvaluationTable {
                        reason: "evaluations violate Apery algebra relations",
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn alloc_apery_slab(
        &self,
        sg: &crate::semigroup::NumericalSemigroup,
        m1: usize,
        x_table_idx: Option<usize>,
        x_values: &[Elem<F>],
        psi_values: &[&[Elem<F>]],
    ) -> Result<
        (
            usize,
            Option<usize>,
            Vec<Option<usize>>,
            Vec<Option<usize>>,
            Vec<u8>,
        ),
        Error,
    > {
        let basis_count = self.basis_count;
        let live = self.live_bytes();
        let pitch = self.pitch_bytes;
        let mut psi_slots: Vec<Option<usize>> =
            try_vec_with_elem(None, m1, "evaluation table psi slots")?;
        let mut slab_rows = 4_usize;
        let x_slab_row = if x_table_idx.is_none() {
            let slot = slab_rows;
            slab_rows = checked_add(slab_rows, 1, "evaluation table scratch rows")?;
            Some(slot)
        } else {
            None
        };
        let mut psi_slab_rows: Vec<Option<usize>> =
            try_vec_with_elem(None, m1, "evaluation table psi slab slots")?;
        for r in 1..m1 {
            if let Some(idx) = sg.index_of(sg.apery_set()[r]).filter(|&i| i < basis_count) {
                psi_slots[r] = Some(idx);
            } else {
                psi_slab_rows[r] = Some(slab_rows);
                slab_rows = checked_add(slab_rows, 1, "evaluation table scratch rows")?;
            }
        }

        let slab_region_bytes = checked_mul(slab_rows, pitch, "evaluation table scratch bytes")?;
        let slab_backing_bytes = checked_add(
            slab_region_bytes,
            ALIGN - 1,
            "evaluation table scratch backing bytes",
        )?;
        let mut slab_buf =
            try_vec_with_elem(0_u8, slab_backing_bytes, "evaluation table scratch slab")?;
        let slab_off = aligned_offset(&slab_buf);
        let slab = &mut slab_buf[slab_off..slab_off + slab_region_bytes];

        if let Some(slot) = x_slab_row {
            let start = slot * pitch;
            ops::pack::<F>(&mut slab[start..start + live], x_values);
        }
        for r in 1..m1 {
            if let Some(slot) = psi_slab_rows[r] {
                let start = slot * pitch;
                ops::pack::<F>(&mut slab[start..start + live], psi_values[r - 1]);
            }
        }
        Ok((slab_rows, x_slab_row, psi_slots, psi_slab_rows, slab_buf))
    }

    /// Construct an evaluation table by evaluating an [`AffineQuotient`] monomial
    /// basis at `points` in `F^R`.
    ///
    /// Whenever `quotient` carries a [`crate::quotient::GroebnerBasis`], every
    /// point is verified to vanish on all ideal generators before populating rows.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidEvaluationTable`] if `points` is empty, `quotient.grid()`
    ///   is empty, or any point does not satisfy the quotient ideal.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] if horizon/memory bounds fail.
    pub fn from_affine_points<const R: usize>(
        quotient: &AffineQuotient<F, R>,
        points: &[[Elem<F>; R]],
        limits: Limits,
    ) -> Result<Self, Error> {
        let point_count = points.len();
        if point_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one evaluation point",
            });
        }
        let grid = quotient.grid();
        let basis_count = grid.len();
        if basis_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "quotient grid must contain at least one basis monomial",
            });
        }
        for pt in points {
            if !quotient.satisfies_point(pt) {
                return Err(Error::InvalidEvaluationTable {
                    reason: "evaluation point does not satisfy quotient ideal",
                });
            }
        }

        let mut table = Self::allocate_zeroed(basis_count, point_count, limits)?;
        let live = table.live_bytes();
        let pitch = table.pitch_bytes;

        let mut axis_rows: [Option<usize>; R] = [None; R];
        let mut coord_elems = try_reserve_vec(point_count, "evaluation table coord scalars")?;
        for b in 0..basis_count {
            let exps = grid.monomial(b).exponents();
            let nnz = exps.iter().filter(|&&e| e > 0).count();
            if nnz == 1
                && let Some((axis, &val)) = exps.iter().enumerate().find(|&(_, &e)| e > 0)
                && val == 1
            {
                axis_rows[axis] = Some(b);
            }
        }
        let mut slab_count = 0_usize;
        let mut axis_slab: [Option<usize>; R] = [None; R];
        for axis in 0..R {
            if axis_rows[axis].is_none() {
                axis_slab[axis] = Some(slab_count);
                slab_count += 1;
            }
        }
        let slab_region_bytes = checked_mul(slab_count, pitch, "evaluation table coord bytes")?;
        let slab_backing_bytes = if slab_count == 0 {
            0
        } else {
            checked_add(
                slab_region_bytes,
                ALIGN - 1,
                "evaluation table coord backing bytes",
            )?
        };
        let mut coord_slab =
            try_vec_with_elem(0_u8, slab_backing_bytes, "evaluation table coordinate slab")?;
        let slab_off = if slab_count == 0 {
            0
        } else {
            aligned_offset(&coord_slab)
        };
        let slab = &mut coord_slab[slab_off..slab_off + slab_region_bytes];

        for axis in 0..R {
            coord_elems.clear();
            for pt in points {
                coord_elems.push(pt[axis]);
            }
            if let Some(row_idx) = axis_rows[axis] {
                table.fill_basis_row(row_idx, &coord_elems);
            } else if let Some(slot) = axis_slab[axis] {
                let start = slot * pitch;
                ops::pack::<F>(&mut slab[start..start + live], &coord_elems);
            }
        }

        for b in 0..basis_count {
            let exps = grid.monomial(b).exponents();
            let Some((axis, &val)) = exps.iter().enumerate().find(|&(_, &e)| e > 0) else {
                table.fill_basis_row_constant(b, Elem::<F>::ONE);
                continue;
            };
            if val == 1 && exps.iter().enumerate().all(|(k, &e)| k == axis || e == 0) {
                continue;
            }
            let mut pred_exps = *exps;
            pred_exps[axis] = val - 1;
            let pred_idx = grid
                .index_of(&MultiIndex::new(pred_exps))
                .filter(|&idx| idx < b)
                .ok_or(Error::InvalidOrder {
                    reason: "monomial grid lacks order-preceding divisor",
                })?;
            if let Some(axis_idx) = axis_rows[axis] {
                table.mul_basis_rows_into(b, pred_idx, axis_idx);
            } else if let Some(slot) = axis_slab[axis] {
                let start = slot * pitch;
                table.mul_row_with_buf_into(b, pred_idx, &slab[start..start + live]);
            }
        }

        Ok(table)
    }

    /// Construct an evaluation table from basis evaluation rows and verify every
    /// multiplicative cell expansion in `table`.
    ///
    /// Requires `rows.len() >= table.row_count().max(table.col_count())` and that
    /// every leading or expansion basis index referenced by a defined cell of
    /// `table` lies within `0..rows.len()`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidEvaluationTable`] if `rows` are malformed, do not cover
    ///   `table`'s referenced basis rows, or fail any defined product identity
    ///   `row[i] * row[j] == lead * row[l(i, j)] + sum c * row[v]`.
    /// - [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    ///   [`Error::ReserveFailed`] on budget or allocation failure.
    pub fn from_order_table(
        table: &OrderTable<F>,
        rows: &[&[Elem<F>]],
        limits: Limits,
    ) -> Result<Self, Error> {
        let eval = Self::from_rows(rows, limits)?;
        let required_rows = table.row_count().max(table.col_count());
        if eval.basis_count < required_rows {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table has fewer basis rows than order table",
            });
        }

        let live = eval.live_bytes();
        let pitch = eval.pitch_bytes;
        let scratch_region_bytes = checked_mul(2, pitch, "evaluation table scratch bytes")?;
        let scratch_backing_bytes = checked_add(
            scratch_region_bytes,
            ALIGN - 1,
            "evaluation table scratch backing bytes",
        )?;
        let mut scratch_buf =
            try_vec_with_elem(0_u8, scratch_backing_bytes, "evaluation table scratch rows")?;
        let scratch_off = aligned_offset(&scratch_buf);
        let (lhs_slot, rhs_slot) =
            scratch_buf[scratch_off..scratch_off + scratch_region_bytes].split_at_mut(pitch);
        let scratch_lhs = &mut lhs_slot[..live];
        let scratch_rhs = &mut rhs_slot[..live];
        let mut terms: Vec<(usize, Elem<F>)> = Vec::new();

        for i in 0..table.row_count() {
            for j in 0..table.col_count() {
                let Some(order) = table.cell_order(i, j) else {
                    continue;
                };
                if order >= eval.basis_count {
                    return Err(Error::InvalidEvaluationTable {
                        reason: "evaluation table lacks leading basis row",
                    });
                }
                let (lead, lower) = table.cell_expansion(i, j);
                terms.clear();
                let needed = lower.len() + 1;
                if terms.capacity() < needed {
                    let additional = needed - terms.capacity();
                    terms
                        .try_reserve(additional)
                        .map_err(|_| Error::ReserveFailed {
                            bytes: needed * core::mem::size_of::<(usize, Elem<F>)>(),
                        })?;
                }
                for &(idx_u32, coeff) in lower {
                    let idx = idx_u32 as usize;
                    if idx >= eval.basis_count {
                        return Err(Error::InvalidEvaluationTable {
                            reason: "evaluation table lacks expansion basis row",
                        });
                    }
                    terms.push((idx, coeff));
                }
                terms.push((order, lead));
                eval.check_product_matches_terms(i, j, &terms, scratch_lhs, scratch_rhs)?;
            }
        }

        Ok(eval)
    }

    /// Validates non-empty rectangular row shape and returns `(basis_count, point_count)`.
    pub(crate) fn validate_rows_shape<R: AsRef<[Elem<F>]>>(
        rows: &[R],
    ) -> Result<(usize, usize), Error> {
        let Some(first) = rows.first() else {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one basis row",
            });
        };
        let point_count = first.as_ref().len();
        if point_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one evaluation point",
            });
        }
        for row in &rows[1..] {
            if row.as_ref().len() != point_count {
                return Err(Error::InvalidEvaluationTable {
                    reason: "basis rows have inconsistent lengths",
                });
            }
        }
        Ok((rows.len(), point_count))
    }

    /// Allocates a 32-byte-aligned, zero-initialized evaluation table of shape
    /// `basis_count x point_count` subject to `limits`.
    pub(crate) fn allocate_zeroed(
        basis_count: usize,
        point_count: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        if basis_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one basis row",
            });
        }
        if point_count == 0 {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluation table must contain at least one evaluation point",
            });
        }
        limits.check_horizon(basis_count)?;

        let live_bytes = checked_mul(point_count, F::BYTES, "evaluation table row bytes")?;
        let pitch_bytes = align_up(live_bytes, ALIGN, "evaluation table row pitch")?;
        let region_bytes = checked_mul(basis_count, pitch_bytes, "evaluation table region bytes")?;
        let backing_bytes = checked_add(region_bytes, ALIGN - 1, "evaluation table backing bytes")?;
        if isize::try_from(backing_bytes).is_err() {
            return Err(Error::GeometryOverflow {
                resource: "evaluation table backing bytes",
            });
        }
        limits.check_workspace_bytes(region_bytes)?;

        let buf = try_vec_with_elem(0_u8, backing_bytes, "evaluation table buffer")?;
        let offset = aligned_offset(&buf);
        Ok(Self {
            buf,
            offset,
            basis_count,
            point_count,
            pitch_bytes,
            _field: PhantomData,
        })
    }

    /// Builds an [`EvaluationTable`] from generic row slices after shape, limit,
    /// and geometry checks.
    pub(crate) fn from_rows_slices<R: AsRef<[Elem<F>]>>(
        rows: &[R],
        limits: Limits,
    ) -> Result<Self, Error> {
        let (basis_count, point_count) = Self::validate_rows_shape(rows)?;
        let mut table = Self::allocate_zeroed(basis_count, point_count, limits)?;
        for (basis, row) in rows.iter().enumerate() {
            table.fill_basis_row(basis, row.as_ref());
        }
        Ok(table)
    }

    /// Live byte width of a single basis row (`point_count * F::BYTES`).
    pub(crate) const fn live_bytes(&self) -> usize {
        self.point_count * F::BYTES
    }

    /// Mutable borrow of the live bytes of `basis`, keeping pitch padding untouched.
    #[track_caller]
    pub(crate) fn basis_row_mut(&mut self, basis: usize) -> &mut [u8] {
        assert!(
            basis < self.basis_count,
            "EvaluationTable::basis_row_mut: basis index {basis} out of bounds for {} basis rows",
            self.basis_count,
        );
        let start = self.offset + basis * self.pitch_bytes;
        let live = self.live_bytes();
        &mut self.buf[start..start + live]
    }

    /// Encodes `values` into basis row `basis`.
    #[track_caller]
    pub(crate) fn fill_basis_row(&mut self, basis: usize, values: &[Elem<F>]) {
        assert!(
            basis < self.basis_count,
            "EvaluationTable::fill_basis_row: basis index {basis} out of bounds for {} basis rows",
            self.basis_count,
        );
        assert_eq!(
            values.len(),
            self.point_count,
            "EvaluationTable::fill_basis_row: got {} values for {} points",
            values.len(),
            self.point_count,
        );
        ops::pack::<F>(self.basis_row_mut(basis), values);
    }

    /// Broadcasts one constant field element across all points of row `basis`.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn fill_basis_row_constant(&mut self, basis: usize, value: Elem<F>) {
        assert!(
            basis < self.basis_count,
            "EvaluationTable::fill_basis_row_constant: basis index {basis} out of bounds for {} basis rows",
            self.basis_count,
        );
        let row = self.basis_row_mut(basis);
        if F::BYTES == 1 {
            let mut byte = [0_u8; 1];
            F::encode(&mut byte, value);
            row.fill(byte[0]);
            return;
        }
        for chunk in row.chunks_exact_mut(F::BYTES) {
            F::encode(chunk, value);
        }
    }

    /// Writes a single element `value` at `(basis, point)`.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn set_eval(&mut self, basis: usize, point: usize, value: Elem<F>) {
        assert!(
            basis < self.basis_count && point < self.point_count,
            "EvaluationTable::set_eval: index ({basis}, {point}) out of bounds for {}x{}",
            self.basis_count,
            self.point_count,
        );
        let start = self.offset + basis * self.pitch_bytes + point * F::BYTES;
        F::encode(&mut self.buf[start..start + F::BYTES], value);
    }

    /// Computes `row[dst] = row[lhs] * row[rhs]` elementwise without allocating.
    ///
    /// Supports `lhs == rhs` (squaring into a distinct destination row); `dst`
    /// must differ from both `lhs` and `rhs`.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn mul_basis_rows_into(&mut self, dst: usize, lhs: usize, rhs: usize) {
        assert!(
            dst < self.basis_count && lhs < self.basis_count && rhs < self.basis_count,
            "EvaluationTable::mul_basis_rows_into: indices ({dst}, {lhs}, {rhs}) out of bounds for {} basis rows",
            self.basis_count,
        );
        assert!(
            dst != lhs && dst != rhs,
            "EvaluationTable::mul_basis_rows_into: destination {dst} must differ from sources ({lhs}, {rhs})",
        );

        let pitch = self.pitch_bytes;
        let live = self.live_bytes();
        let region_len = self.basis_count * pitch;
        let region = &mut self.buf[self.offset..self.offset + region_len];

        if lhs == rhs {
            if dst < lhs {
                let (left, right) = region.split_at_mut(lhs * pitch);
                let dst_row = &mut left[dst * pitch..dst * pitch + live];
                let src_row = &right[..live];
                ops::mul_elementwise_into::<F>(dst_row, src_row, src_row);
            } else {
                let (left, right) = region.split_at_mut(dst * pitch);
                let src_row = &left[lhs * pitch..lhs * pitch + live];
                let dst_row = &mut right[..live];
                ops::mul_elementwise_into::<F>(dst_row, src_row, src_row);
            }
            return;
        }

        let (lo_src, hi_src) = if lhs < rhs { (lhs, rhs) } else { (rhs, lhs) };
        if dst < lo_src {
            let (left, right) = region.split_at_mut(lo_src * pitch);
            let dst_row = &mut left[dst * pitch..dst * pitch + live];
            let lo_row = &right[..live];
            let hi_off = (hi_src - lo_src) * pitch;
            let hi_row = &right[hi_off..hi_off + live];
            let (lhs_row, rhs_row) = if lhs < rhs {
                (lo_row, hi_row)
            } else {
                (hi_row, lo_row)
            };
            ops::mul_elementwise_into::<F>(dst_row, lhs_row, rhs_row);
        } else if dst > hi_src {
            let (left, right) = region.split_at_mut(dst * pitch);
            let lo_row = &left[lo_src * pitch..lo_src * pitch + live];
            let hi_row = &left[hi_src * pitch..hi_src * pitch + live];
            let dst_row = &mut right[..live];
            let (lhs_row, rhs_row) = if lhs < rhs {
                (lo_row, hi_row)
            } else {
                (hi_row, lo_row)
            };
            ops::mul_elementwise_into::<F>(dst_row, lhs_row, rhs_row);
        } else {
            let (left, rest) = region.split_at_mut(dst * pitch);
            let (mid, right) = rest.split_at_mut((hi_src - dst) * pitch);
            let lo_row = &left[lo_src * pitch..lo_src * pitch + live];
            let dst_row = &mut mid[..live];
            let hi_row = &right[..live];
            let (lhs_row, rhs_row) = if lhs < rhs {
                (lo_row, hi_row)
            } else {
                (hi_row, lo_row)
            };
            ops::mul_elementwise_into::<F>(dst_row, lhs_row, rhs_row);
        }
    }

    /// Allocates a single live-row scratch buffer (`point_count() * F::BYTES`
    /// bytes) for relation validation.
    #[allow(dead_code)]
    pub(crate) fn alloc_row_scratch(&self) -> Result<Vec<u8>, Error> {
        try_vec_with_elem(0_u8, self.live_bytes(), "evaluation table scratch row")
    }

    /// Computes `row[dst] = row[lhs] * row[rhs]` for `lhs < dst` and `rhs < dst`
    /// (allowing `lhs == rhs`) with a single contiguous split.
    #[inline]
    #[track_caller]
    fn mul_row_from_earlier_into(&mut self, dst: usize, lhs: usize, rhs: usize) {
        assert!(
            lhs < dst && rhs < dst && dst < self.basis_count,
            "EvaluationTable::mul_row_from_earlier_into: invalid indices ({dst}, {lhs}, {rhs}) for {} basis rows",
            self.basis_count,
        );
        let pitch = self.pitch_bytes;
        let live = self.live_bytes();
        let region = &mut self.buf[self.offset..self.offset + self.basis_count * pitch];
        let (left, right) = region.split_at_mut(dst * pitch);
        let lhs_row = &left[lhs * pitch..lhs * pitch + live];
        let rhs_row = &left[rhs * pitch..rhs * pitch + live];
        ops::mul_elementwise_into::<F>(&mut right[..live], lhs_row, rhs_row);
    }

    /// Computes `row[dst] = row[src] * buf` for `src < dst`.
    #[track_caller]
    fn mul_row_with_buf_into(&mut self, dst: usize, src: usize, buf: &[u8]) {
        assert!(
            src < dst && dst < self.basis_count,
            "EvaluationTable::mul_row_with_buf_into: invalid indices ({dst}, {src}) for {} basis rows",
            self.basis_count,
        );
        let pitch = self.pitch_bytes;
        let live = self.live_bytes();
        assert_eq!(buf.len(), live, "factor buffer live byte mismatch");
        let region = &mut self.buf[self.offset..self.offset + self.basis_count * pitch];
        let (left, right) = region.split_at_mut(dst * pitch);
        let src_row = &left[src * pitch..src * pitch + live];
        let dst_row = &mut right[..live];
        ops::mul_elementwise_into::<F>(dst_row, src_row, buf);
    }

    /// Evaluates the linear combination `dst = sum((idx, c) in terms) c * row[idx]`
    /// without heap allocation.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn fold_terms_into(&self, dst: &mut [u8], terms: &[(usize, Elem<F>)]) {
        assert_eq!(
            dst.len(),
            self.live_bytes(),
            "EvaluationTable::fold_terms_into: dst is {} bytes, expected {}",
            dst.len(),
            self.live_bytes(),
        );
        for &(basis, _) in terms {
            assert!(
                basis < self.basis_count,
                "EvaluationTable::fold_terms_into: basis index {basis} out of bounds for {} basis rows",
                self.basis_count,
            );
        }
        if terms.is_empty() {
            dst.fill(0);
            return;
        }
        let max_offset = (self.basis_count - 1) * self.pitch_bytes;
        if u32::try_from(max_offset).is_ok() {
            self.fold_terms_via_offsets(dst, terms);
        } else {
            self.fold_terms_via_slices(dst, terms);
        }
    }

    #[allow(dead_code)]
    fn fold_terms_via_offsets(&self, dst: &mut [u8], terms: &[(usize, Elem<F>)]) {
        let region = self.region();
        let live = dst.len();
        let mut coeffs = [Elem::<F>::ZERO; GATHER_CHUNK_LEN];
        let mut offsets = [0_u32; GATHER_CHUNK_LEN];
        for (chunk_idx, chunk) in terms.chunks(GATHER_CHUNK_LEN).enumerate() {
            let count = chunk.len();
            let mut all_unit = true;
            for (slot, &(basis, coeff)) in chunk.iter().enumerate() {
                coeffs[slot] = coeff;
                offsets[slot] = u32::try_from(basis * self.pitch_bytes)
                    .expect("row offset verified to fit u32");
                all_unit &= coeff.is_one();
            }
            if all_unit {
                if chunk_idx == 0 {
                    let first = offsets[0] as usize;
                    dst.copy_from_slice(&region[first..first + live]);
                    if count > 1 {
                        ops::add_gather_offsets::<F>(dst, &offsets[1..count], region);
                    }
                } else {
                    ops::add_gather_offsets::<F>(dst, &offsets[..count], region);
                }
            } else if chunk_idx == 0 {
                ops::mul_into_gather_offsets::<F>(dst, &coeffs[..count], &offsets[..count], region);
            } else {
                ops::mul_add_gather_offsets::<F>(dst, &coeffs[..count], &offsets[..count], region);
            }
        }
    }

    #[allow(dead_code)]
    fn fold_terms_via_slices(&self, dst: &mut [u8], terms: &[(usize, Elem<F>)]) {
        let mut coeffs = [Elem::<F>::ZERO; GATHER_CHUNK_LEN];
        let mut rows: [&[u8]; GATHER_CHUNK_LEN] = [&[]; GATHER_CHUNK_LEN];
        for (chunk_idx, chunk) in terms.chunks(GATHER_CHUNK_LEN).enumerate() {
            let count = chunk.len();
            let mut all_unit = true;
            for (slot, &(basis, coeff)) in chunk.iter().enumerate() {
                coeffs[slot] = coeff;
                rows[slot] = self.basis_row(basis);
                all_unit &= coeff.is_one();
            }
            if all_unit {
                if chunk_idx == 0 {
                    dst.copy_from_slice(rows[0]);
                    if count > 1 {
                        ops::add_gather::<F>(dst, &rows[1..count]);
                    }
                } else {
                    ops::add_gather::<F>(dst, &rows[..count]);
                }
            } else if chunk_idx == 0 {
                ops::mul_into_gather::<F>(dst, &coeffs[..count], &rows[..count]);
            } else {
                ops::mul_add_gather::<F>(dst, &coeffs[..count], &rows[..count]);
            }
        }
    }

    /// Checks `row[lhs] * row[rhs] == sum((idx, c) in terms) c * row[idx]` across
    /// all evaluation points using caller-provided row scratch buffers.
    #[track_caller]
    pub(crate) fn check_product_matches_terms(
        &self,
        lhs: usize,
        rhs: usize,
        terms: &[(usize, Elem<F>)],
        scratch_lhs: &mut [u8],
        scratch_rhs: &mut [u8],
    ) -> Result<(), Error> {
        let live = self.live_bytes();
        assert_eq!(
            scratch_lhs.len(),
            live,
            "EvaluationTable::check_product_matches_terms: scratch_lhs length mismatch",
        );
        assert_eq!(
            scratch_rhs.len(),
            live,
            "EvaluationTable::check_product_matches_terms: scratch_rhs length mismatch",
        );
        ops::mul_elementwise_into::<F>(scratch_lhs, self.basis_row(lhs), self.basis_row(rhs));
        self.fold_terms_into(scratch_rhs, terms);
        if !ops::is_equal::<F>(scratch_lhs, scratch_rhs) {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluations violate multiplicative algebra relation",
            });
        }
        Ok(())
    }

    /// Checks `sum((idx, c) in terms) c * row[idx] == 0` across all evaluation
    /// points using a caller-provided row scratch buffer.
    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn check_terms_zero(
        &self,
        terms: &[(usize, Elem<F>)],
        scratch: &mut [u8],
    ) -> Result<(), Error> {
        self.fold_terms_into(scratch, terms);
        if !ops::is_zero::<F>(scratch) {
            return Err(Error::InvalidEvaluationTable {
                reason: "evaluations violate ideal vanishing relation",
            });
        }
        Ok(())
    }
}

fn reserve_apery_term_buffers<F: FieldBuffer>(
    apery: &crate::semigroup::AperyRelations<F>,
    m1: usize,
    in_table_terms: &mut Vec<(usize, Elem<F>)>,
    out_terms: &mut Vec<(usize, usize, Elem<F>)>,
) -> Result<(), Error> {
    let mut max_rel_len = 0_usize;
    for r1 in 1..m1 {
        for r2 in r1..m1 {
            max_rel_len = max_rel_len.max(apery.relation_terms(r1, r2).len());
        }
    }
    if max_rel_len > 0 {
        let in_bytes = checked_mul(
            max_rel_len,
            core::mem::size_of::<(usize, Elem<F>)>(),
            "evaluation table in-table terms",
        )?;
        in_table_terms
            .try_reserve_exact(max_rel_len)
            .map_err(|_| Error::ReserveFailed { bytes: in_bytes })?;
        let out_bytes = checked_mul(
            max_rel_len,
            core::mem::size_of::<(usize, usize, Elem<F>)>(),
            "evaluation table out-of-table terms",
        )?;
        out_terms
            .try_reserve_exact(max_rel_len)
            .map_err(|_| Error::ReserveFailed { bytes: out_bytes })?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_apery_term_packed_into<F: FieldBuffer>(
    dst: &mut [u8],
    tmp: &mut [u8],
    table: &EvaluationTable<F>,
    sg: &crate::semigroup::NumericalSemigroup,
    m1: usize,
    basis_count: usize,
    x_buf: &[u8],
    psi_row: Option<&[u8]>,
    x_power: usize,
) {
    if let Some(row) = psi_row {
        dst.copy_from_slice(row);
    } else if F::BYTES == 1 {
        let mut byte = [0_u8; 1];
        F::encode(&mut byte, Elem::<F>::ONE);
        dst.fill(byte[0]);
    } else {
        for chunk in dst.chunks_exact_mut(F::BYTES) {
            F::encode(chunk, Elem::<F>::ONE);
        }
    }

    let mut rem = x_power;
    while rem > 0 {
        // Jump by the largest precomputed x^k present in `table` when available.
        let mut jumped = false;
        let max_k = rem.min(sg.nongap(basis_count - 1) / m1);
        for k in (1..=max_k).rev() {
            if let Some(val) = k.checked_mul(m1)
                && let Some(idx) = sg.index_of(val)
                && idx < basis_count
            {
                ops::mul_elementwise_into::<F>(tmp, dst, table.basis_row(idx));
                dst.copy_from_slice(tmp);
                rem -= k;
                jumped = true;
                break;
            }
        }
        if !jumped {
            ops::mul_elementwise_into::<F>(tmp, dst, x_buf);
            dst.copy_from_slice(tmp);
            rem -= 1;
        }
    }
}

impl<F: FieldBuffer> Clone for EvaluationTable<F> {
    fn clone(&self) -> Self {
        let region_len = self.basis_count * self.pitch_bytes;
        let backing_len = region_len + (ALIGN - 1);
        let mut buf = vec![0_u8; backing_len];
        let offset = aligned_offset(&buf);
        buf[offset..offset + region_len].copy_from_slice(self.region());
        Self {
            buf,
            offset,
            basis_count: self.basis_count,
            point_count: self.point_count,
            pitch_bytes: self.pitch_bytes,
            _field: PhantomData,
        }
    }
}

impl<F: FieldBuffer> PartialEq for EvaluationTable<F> {
    fn eq(&self, other: &Self) -> bool {
        self.basis_count == other.basis_count
            && self.point_count == other.point_count
            && (0..self.basis_count)
                .all(|idx| ops::is_equal::<F>(self.basis_row(idx), other.basis_row(idx)))
    }
}

impl<F: FieldBuffer> Eq for EvaluationTable<F> {}

impl<F: FieldBuffer> fmt::Debug for EvaluationTable<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EvaluationTable")
            .field("field", &F::NAME)
            .field("basis_count", &self.basis_count)
            .field("point_count", &self.point_count)
            .field("pitch_bytes", &self.pitch_bytes)
            .finish_non_exhaustive()
    }
}

/// Byte offset of the first `ALIGN`-byte-aligned element inside `buf`.
fn aligned_offset(buf: &[u8]) -> usize {
    let addr = buf.as_ptr().addr();
    (ALIGN - (addr & (ALIGN - 1))) & (ALIGN - 1)
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial};
    use fgf::extension::QuadMersenne31;
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

    use super::{ALIGN, EvaluationTable};
    use crate::error::Error;
    use crate::params::Limits;

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    fn elem_from_seed<F: FieldBuffer>(seed: u64) -> Elem<F> {
        let index = u128::from(seed) % F::ORDER;
        Elem::<F>::from_index(index).expect("reduced index fits field order")
    }

    fn verify_table_round_trip<F: FieldBuffer>(basis_count: usize, point_count: usize) {
        let mut rows_storage: Vec<Vec<Elem<F>>> = Vec::with_capacity(basis_count);
        for b in 0..basis_count {
            let mut row = Vec::with_capacity(point_count);
            for p in 0..point_count {
                let seed = (b as u64)
                    .wrapping_mul(131)
                    .wrapping_add((p as u64).wrapping_mul(17))
                    .wrapping_add(1);
                row.push(elem_from_seed::<F>(seed));
            }
            rows_storage.push(row);
        }
        let row_refs: Vec<&[Elem<F>]> = rows_storage.iter().map(Vec::as_slice).collect();
        let table = EvaluationTable::<F>::from_rows(&row_refs, Limits::default())
            .expect("valid table construction");

        let live_bytes = point_count * F::BYTES;
        let expected_pitch = live_bytes.div_ceil(ALIGN) * ALIGN;

        assert_eq!(table.basis_count(), basis_count);
        assert_eq!(table.point_count(), point_count);
        assert_eq!(table.pitch_bytes(), expected_pitch);
        assert!(table.pitch_bytes().is_multiple_of(ALIGN));
        assert!(table.pitch_bytes() >= live_bytes);

        let region = table.region();
        assert_eq!(region.len(), basis_count * expected_pitch);
        assert!(region.as_ptr().addr().is_multiple_of(ALIGN));

        for (b, expected_row) in rows_storage.iter().enumerate() {
            let row_bytes = table.basis_row(b);
            assert_eq!(row_bytes.len(), live_bytes);
            assert!(row_bytes.as_ptr().addr().is_multiple_of(ALIGN));
            assert_eq!(
                row_bytes.as_ptr().addr(),
                region.as_ptr().addr() + b * expected_pitch
            );

            // Padding bytes in every pitched slot remain zero.
            let slot_start = b * expected_pitch;
            let padding = &region[slot_start + live_bytes..slot_start + expected_pitch];
            assert!(padding.iter().all(|&byte| byte == 0));

            for (p, &expected_elem) in expected_row.iter().enumerate() {
                assert_eq!(table.eval_at(b, p), expected_elem);
                let decoded = F::decode(&row_bytes[p * F::BYTES..(p + 1) * F::BYTES]);
                assert_eq!(decoded, expected_elem);
            }
        }

        let cloned = table.clone();
        assert_eq!(cloned, table);
        assert!(cloned.region().as_ptr().addr().is_multiple_of(ALIGN));
    }

    #[test]
    fn prime_and_binary_fields_round_trip_awkward_point_counts() {
        // GF(2^8): 1 byte/elem -> pitch transitions at 32 and 33 points.
        for points in [1, 7, 31, 32, 33, 63, 64, 65] {
            verify_table_round_trip::<Gf256>(5, points);
        }
        // Mersenne31: 4 bytes/elem -> pitch transitions at 8 and 9 points.
        for points in [1, 3, 7, 8, 9, 15, 16, 17] {
            verify_table_round_trip::<Mersenne31>(4, points);
        }
        // Goldilocks: 8 bytes/elem -> pitch transitions at 4 and 5 points.
        for points in [1, 2, 3, 4, 5, 7, 8, 9] {
            verify_table_round_trip::<Goldilocks>(4, points);
        }
        // QuadMersenne31: 8 bytes/elem ([re, im]) -> pitch transitions at 4 and 5 points.
        for points in [1, 2, 3, 4, 5, 7, 8, 9] {
            verify_table_round_trip::<QuadMersenne31>(4, points);
        }
    }

    #[test]
    fn empty_and_ragged_tables_are_rejected() {
        assert!(matches!(
            EvaluationTable::<Gf256>::from_rows(&[], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));
        assert!(matches!(
            EvaluationTable::<Mersenne31>::from_rows(&[&[]], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));
        assert!(matches!(
            EvaluationTable::<Goldilocks>::from_rows(&[&[], &[]], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        let r0 = [Elem::<QuadMersenne31>::ONE, Elem::<QuadMersenne31>::ZERO];
        let r1 = [Elem::<QuadMersenne31>::ONE];
        assert!(matches!(
            EvaluationTable::<QuadMersenne31>::from_rows(&[&r0, &r1], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        let r_empty: &[Elem<Gf256>] = &[];
        let r_one = [Elem::<Gf256>::ONE];
        assert!(matches!(
            EvaluationTable::<Gf256>::from_rows(&[&r_one, r_empty], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        assert!(matches!(
            EvaluationTable::<Gf256>::allocate_zeroed(0, 4, Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));
        assert!(matches!(
            EvaluationTable::<Gf256>::allocate_zeroed(4, 0, Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));
    }

    #[test]
    fn limits_and_geometry_overflow_are_enforced() {
        let r0 = [Elem::<Mersenne31>::ONE; 5]; // 5 * 4 = 20 bytes -> pitch 32
        let r1 = [Elem::<Mersenne31>::from_raw(2); 5];
        let r2 = [Elem::<Mersenne31>::from_raw(3); 5];

        let exact = Limits::default()
            .with_max_horizon(3)
            .with_max_workspace_bytes(3 * 32);
        let ok = EvaluationTable::<Mersenne31>::from_rows(&[&r0, &r1, &r2], exact)
            .expect("exact limits fit");
        assert_eq!(ok.region().len(), 96);

        let too_many_rows = Limits::default().with_max_horizon(2);
        assert!(matches!(
            EvaluationTable::<Mersenne31>::from_rows(&[&r0, &r1, &r2], too_many_rows),
            Err(Error::ResourceLimit {
                resource: "horizon",
                required: 3,
                limit: 2,
            })
        ));

        let too_few_bytes = Limits::default().with_max_workspace_bytes(95);
        assert!(matches!(
            EvaluationTable::<Mersenne31>::from_rows(&[&r0, &r1, &r2], too_few_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                required: 96,
                limit: 95,
            })
        ));

        let huge_limits = Limits::new(usize::MAX, usize::MAX, usize::MAX);
        assert!(matches!(
            EvaluationTable::<Goldilocks>::allocate_zeroed(1, usize::MAX, huge_limits),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            EvaluationTable::<Gf256>::allocate_zeroed(usize::MAX / 16, 1, huge_limits),
            Err(Error::GeometryOverflow { .. })
        ));
        let max_isize = usize::try_from(isize::MAX).expect("non-negative");
        let past_isize_rows = (max_isize / ALIGN) + 1;
        assert!(matches!(
            EvaluationTable::<Gf256>::allocate_zeroed(past_isize_rows, 1, huge_limits),
            Err(Error::GeometryOverflow {
                resource: "evaluation table backing bytes",
            })
        ));
    }

    #[test]
    fn debug_and_equality_semantics() {
        let r0 = [Elem::<Gf256>::ONE, Elem::<Gf256>::from_raw(0x53)];
        let r1 = [Elem::<Gf256>::from_raw(0xCA), Elem::<Gf256>::ZERO];
        let a = EvaluationTable::<Gf256>::from_rows(&[&r0, &r1], Limits::default()).unwrap();
        let b = EvaluationTable::<Gf256>::from_rows(&[&r0, &r1], Limits::default()).unwrap();
        let r1_diff = [Elem::<Gf256>::from_raw(0xCB), Elem::<Gf256>::ZERO];
        let c = EvaluationTable::<Gf256>::from_rows(&[&r0, &r1_diff], Limits::default()).unwrap();
        let d = EvaluationTable::<Gf256>::from_rows(&[&r0], Limits::default()).unwrap();

        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);

        let dbg = format!("{a:?}");
        assert!(dbg.contains("EvaluationTable"));
        assert!(dbg.contains("basis_count: 2"));
        assert!(dbg.contains("point_count: 2"));
        assert!(dbg.contains("pitch_bytes: 32"));
    }

    #[test]
    fn internal_helpers_mul_fold_and_relation_validation() {
        let pts = 9_usize;
        let x: Vec<Elem<Mersenne31>> = (1..=9_u32).map(Elem::<Mersenne31>::from_raw).collect();
        let y: Vec<Elem<Mersenne31>> = (10..19_u32).map(Elem::<Mersenne31>::from_raw).collect();

        let mut table = EvaluationTable::<Mersenne31>::allocate_zeroed(6, pts, Limits::default())
            .expect("allocate");
        table.fill_basis_row_constant(0, Elem::ONE);
        table.fill_basis_row(1, &x);
        table.fill_basis_row(2, &y);

        // Cover all ordering branches of mul_basis_rows_into:
        // dst > lhs == rhs (squaring)
        table.mul_basis_rows_into(3, 1, 1);
        // dst > hi_src with lhs < rhs and lhs > rhs
        table.mul_basis_rows_into(4, 1, 2);
        table.mul_basis_rows_into(5, 2, 1);

        let mut t2 = EvaluationTable::<Mersenne31>::allocate_zeroed(4, pts, Limits::default())
            .expect("allocate t2");
        t2.fill_basis_row(1, &x);
        t2.fill_basis_row(3, &y);
        // dst < lo_src (lhs < rhs and lhs > rhs)
        t2.mul_basis_rows_into(0, 1, 3);
        // lo_src < dst < hi_src (lhs < rhs and lhs > rhs)
        t2.mul_basis_rows_into(2, 3, 1);
        for p in 0..pts {
            assert_eq!(table.eval_at(3, p), x[p] * x[p]);
            assert_eq!(table.eval_at(4, p), x[p] * y[p]);
            assert_eq!(table.eval_at(5, p), x[p] * y[p]);
            assert_eq!(t2.eval_at(0, p), x[p] * y[p]);
            assert_eq!(t2.eval_at(2, p), x[p] * y[p]);
        }
        t2.mul_basis_rows_into(0, 3, 1);
        t2.mul_basis_rows_into(2, 1, 3);

        // dst < lhs == rhs
        let mut t3 = EvaluationTable::<Mersenne31>::allocate_zeroed(2, pts, Limits::default())
            .expect("allocate t3");
        t3.fill_basis_row(1, &x);
        t3.mul_basis_rows_into(0, 1, 1);
        for p in 0..pts {
            assert_eq!(t2.eval_at(0, p), x[p] * y[p]);
            assert_eq!(t2.eval_at(2, p), x[p] * y[p]);
            assert_eq!(t3.eval_at(0, p), x[p] * x[p]);
        }

        // Update row 5 element-by-element to equal 2*row[0] + 3*row[3] + 5*row[4]
        let c0 = Elem::<Mersenne31>::from_raw(2);
        let c3 = Elem::<Mersenne31>::from_raw(3);
        let c4 = Elem::<Mersenne31>::from_raw(5);
        for p in 0..pts {
            let v = c0 + c3 * (x[p] * x[p]) + c4 * (x[p] * y[p]);
            table.set_eval(5, p, v);
            assert_eq!(table.eval_at(5, p), v);
        }

        let mut scratch_lhs = table.alloc_row_scratch().expect("scratch");
        let mut scratch_rhs = table.alloc_row_scratch().expect("scratch");
        table
            .check_product_matches_terms(
                1,
                2,
                &[(4, Elem::ONE)],
                &mut scratch_lhs,
                &mut scratch_rhs,
            )
            .expect("x * y == row[4]");
        assert!(matches!(
            table.check_product_matches_terms(
                1,
                2,
                &[(3, Elem::ONE)],
                &mut scratch_lhs,
                &mut scratch_rhs
            ),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        // Check linear vanishing relation: row[5] - 2*row[0] - 3*row[3] - 5*row[4] == 0
        let zero_terms = [(5, Elem::ONE), (0, -c0), (3, -c3), (4, -c4)];
        table
            .check_terms_zero(&zero_terms, &mut scratch_lhs)
            .expect("vanishes");
        assert!(matches!(
            table.check_terms_zero(&[(5, Elem::ONE)], &mut scratch_lhs),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        // Verify fold_terms_into empty terms and multi-chunk (> 16) equivalence with slice fallback.
        let mut buf_offsets = vec![0xAA_u8; table.live_bytes()];
        table.fold_terms_into(&mut buf_offsets, &[]);
        assert!(buf_offsets.iter().all(|&b| b == 0));

        let many_terms: Vec<(usize, Elem<Mersenne31>)> = (0..20_u32)
            .map(|k| ((k as usize) % 6, Elem::<Mersenne31>::from_raw(k + 1)))
            .collect();
        let mut buf_slices = vec![0_u8; table.live_bytes()];
        table.fold_terms_into(&mut buf_offsets, &many_terms);
        table.fold_terms_via_slices(&mut buf_slices, &many_terms);
        assert!(fgf::ops::is_equal::<Mersenne31>(&buf_offsets, &buf_slices));

        // Verify all-unit multi-chunk (> 16) fold including duplicate basis indices.
        let unit_terms: Vec<(usize, Elem<Mersenne31>)> = (0..20_usize)
            .map(|k| (k % 6, Elem::<Mersenne31>::ONE))
            .collect();
        table.fold_terms_into(&mut buf_offsets, &unit_terms);
        table.fold_terms_via_slices(&mut buf_slices, &unit_terms);
        assert!(fgf::ops::is_equal::<Mersenne31>(&buf_offsets, &buf_slices));
        for p in 0..pts {
            let mut expected = Elem::<Mersenne31>::ZERO;
            for &(idx, c) in &unit_terms {
                expected += c * table.eval_at(idx, p);
            }
            assert_eq!(
                Mersenne31::decode(&buf_offsets[p * 4..(p + 1) * 4]),
                expected
            );
        }
    }

    #[test]
    fn from_apery_values_truncated_horizon_uses_aligned_slab() {
        use crate::semigroup::{NumericalSemigroup, SemigroupAlgebra};

        type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

        let HermitianSetup {
            alg,
            xs,
            psis: [y1, y2, y3],
        } = hermitian_gf16_setup();
        // Truncate to horizon = 1 so x and all psi_r fall outside `table` and use the slab.
        let sg1 = NumericalSemigroup::new(&[4, 5], 1, Limits::default()).expect("sg1");
        let alg1 = SemigroupAlgebra::from_apery(
            sg1,
            alg.apery_relations().expect("apery").clone(),
            Limits::default(),
        )
        .expect("alg1");
        let t1 = EvaluationTable::from_apery_values(
            &alg1,
            &xs,
            &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
            Limits::default(),
        )
        .expect("horizon 1 valid");
        assert_eq!(t1.basis_count(), 1);
        assert_eq!(t1.pitch_bytes() % ALIGN, 0);
        assert!(t1.region().as_ptr().addr().is_multiple_of(ALIGN));

        // Truncate to horizon = 4 (nongaps [0, 4, 5, 8]) so x and psi_1 are in-table while
        // psi_2, psi_3, and x^5 hit the slab / jump-by-precomputed-power paths.
        let sg4 = NumericalSemigroup::new(&[4, 5], 4, Limits::default()).expect("sg4");
        let alg4 = SemigroupAlgebra::from_apery(
            sg4,
            alg.apery_relations().expect("apery").clone(),
            Limits::default(),
        )
        .expect("alg4");
        let t4 = EvaluationTable::from_apery_values(
            &alg4,
            &xs,
            &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
            Limits::default(),
        )
        .expect("horizon 4 valid");
        assert_eq!(t4.basis_count(), 4);
        for p in 0..64 {
            assert_eq!(t4.eval_at(0, p), Elem::<Gf16>::ONE);
            assert_eq!(t4.eval_at(1, p), xs[p]);
            assert_eq!(t4.eval_at(2, p), y1[p]);
            assert_eq!(t4.eval_at(3, p), xs[p] * xs[p]);
        }
    }

    #[test]
    fn from_apery_values_prime_field_non_unit_coeffs() {
        use crate::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
        use fgf::prime::Residue;

        type F13 = FiniteField<13, 1, Residue>;

        // Prime-field <3, 4> over F_13 with non-unit coefficients exercises mixed gather/mul_add.
        let sg_prime = NumericalSemigroup::new(&[3, 4], 7, Limits::default()).expect("sg34");
        let e5 = Elem::<F13>::from_residue(5).expect("f13");
        let e8 = Elem::<F13>::from_residue(8).expect("f13");
        let e10 = Elem::<F13>::from_residue(10).expect("f13");
        let e11 = Elem::<F13>::from_residue(11).expect("f13");
        let e12 = Elem::<F13>::from_residue(12).expect("f13");
        let rels34 = AperyRelations::new(
            &sg_prime,
            &[
                (1, 1, &[AperyTerm::new(2, 0, e8)]),
                (1, 2, &[AperyTerm::new(0, 4, e5), AperyTerm::new(0, 1, e10)]),
                (
                    2,
                    2,
                    &[AperyTerm::new(1, 4, e12), AperyTerm::new(1, 1, e11)],
                ),
            ],
            Limits::default(),
        )
        .expect("rels34");
        let alg_prime =
            SemigroupAlgebra::from_apery(sg_prime, rels34, Limits::default()).expect("alg34");
        let mut xs13 = Vec::new();
        let mut p1 = Vec::new();
        let mut p2 = Vec::new();
        for xv in 0..13_u64 {
            let x = Elem::<F13>::from_residue(xv).expect("f13");
            let rhs = x * x * x * x + Elem::<F13>::from_residue(2).expect("f13") * x;
            for yv in 0..13_u64 {
                let y = Elem::<F13>::from_residue(yv).expect("f13");
                if y * y * y == rhs {
                    xs13.push(x);
                    p1.push(y);
                    p2.push(e5 * y * y);
                }
            }
        }
        assert_ne!(xs13.len(), 0);
        let ev13 = EvaluationTable::from_apery_values(
            &alg_prime,
            &xs13,
            &[p1.as_slice(), p2.as_slice()],
            Limits::default(),
        )
        .expect("f13 apery valid");
        let live = ev13.live_bytes();
        let pitch = ev13.pitch_bytes();
        assert_eq!(pitch % ALIGN, 0);
        for b in 0..ev13.basis_count() {
            let start = b * pitch;
            assert!(
                ev13.region()[start + live..start + pitch]
                    .iter()
                    .all(|&x| x == 0)
            );
        }
        // Also exercise horizon 2 (x^4 outside table, mixed in-table/out-of-table terms).
        let sg_prime_h2 = NumericalSemigroup::new(&[3, 4], 2, Limits::default()).expect("sg34 h2");
        let alg_prime_h2 = SemigroupAlgebra::from_apery(
            sg_prime_h2,
            alg_prime.apery_relations().expect("apery").clone(),
            Limits::default(),
        )
        .expect("alg34 h2");
        let ev13_h2 = EvaluationTable::from_apery_values(
            &alg_prime_h2,
            &xs13,
            &[p1.as_slice(), p2.as_slice()],
            Limits::default(),
        )
        .expect("f13 h2 valid");
        assert_eq!(ev13_h2.basis_count(), 2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn basis_row_panics_out_of_bounds() {
        let r0 = [Elem::<Gf256>::ONE];
        let table = EvaluationTable::<Gf256>::from_rows(&[&r0], Limits::default()).unwrap();
        let _ = table.basis_row(1);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn eval_at_panics_point_out_of_bounds() {
        let r0 = [Elem::<Gf256>::ONE];
        let table = EvaluationTable::<Gf256>::from_rows(&[&r0], Limits::default()).unwrap();
        let _ = table.eval_at(0, 1);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn eval_at_panics_basis_out_of_bounds() {
        let r0 = [Elem::<Gf256>::ONE];
        let table = EvaluationTable::<Gf256>::from_rows(&[&r0], Limits::default()).unwrap();
        let _ = table.eval_at(1, 0);
    }

    #[test]
    #[should_panic(expected = "must differ from sources")]
    fn mul_basis_rows_into_panics_on_aliased_dst() {
        let r0 = [Elem::<Gf256>::ONE, Elem::<Gf256>::ZERO];
        let r1 = [Elem::<Gf256>::ZERO, Elem::<Gf256>::ONE];
        let mut table =
            EvaluationTable::<Gf256>::from_rows(&[&r0, &r1], Limits::default()).unwrap();
        table.mul_basis_rows_into(0, 0, 1);
    }

    #[test]
    fn downstream_dot_product_and_gather_offsets_compatibility() {
        // Verify basis_row and region/pitch_bytes work directly with fgf's
        // syndrome dot_product and progressive locator gather_offsets kernels.
        let pts = 35_usize;
        let r0: Vec<Elem<Gf256>> = vec![Elem::ONE; pts];
        let r1: Vec<Elem<Gf256>> = (0..pts)
            .map(|i| {
                let raw = u8::try_from((i * 7 + 3) & 0xff).expect("masked byte");
                Elem::<Gf256>::from_raw(raw)
            })
            .collect();
        let r2: Vec<Elem<Gf256>> = r1.iter().map(|&x| x * x).collect();
        let table = EvaluationTable::<Gf256>::from_rows(&[&r0, &r1, &r2], Limits::default())
            .expect("valid table");

        // Syndrome extraction dot product against an arbitrary word.
        let word: Vec<Elem<Gf256>> = (0..pts)
            .map(|i| {
                let raw = u8::try_from((i * 13 + 5) & 0xff).expect("masked byte");
                Elem::<Gf256>::from_raw(raw)
            })
            .collect();
        let word_bytes = fgf::ops::pack_to_vec::<Gf256>(&word);
        for (basis_idx, row) in [&r0, &r1, &r2].iter().enumerate() {
            let expected: Elem<Gf256> = row.iter().zip(&word).map(|(&a, &b)| a * b).sum();
            let got = fgf::ops::dot_product::<Gf256>(table.basis_row(basis_idx), &word_bytes);
            assert_eq!(got, expected);
        }

        // Progressive locator evaluation f(x) = c0*1 + c1*x + c2*x^2 via offsets.
        let coeffs = [
            Elem::<Gf256>::from_raw(0x11),
            Elem::<Gf256>::from_raw(0x23),
            Elem::<Gf256>::from_raw(0x47),
        ];
        let pitch_u32 = u32::try_from(table.pitch_bytes()).expect("pitch fits u32");
        let offsets = [0, pitch_u32, 2 * pitch_u32];
        let mut eval_bytes = vec![0_u8; pts * Gf256::BYTES];
        fgf::ops::mul_into_gather_offsets::<Gf256>(
            &mut eval_bytes,
            &coeffs,
            &offsets,
            table.region(),
        );
        for (p, chunk) in eval_bytes
            .as_chunks::<{ Gf256::BYTES }>()
            .0
            .iter()
            .enumerate()
        {
            let expected = coeffs[0] * r0[p] + coeffs[1] * r1[p] + coeffs[2] * r2[p];
            assert_eq!(Gf256::decode(chunk), expected);
        }
    }

    struct HermitianSetup {
        alg: crate::semigroup::SemigroupAlgebra<FiniteField<2, 4, Polynomial<0x13>>>,
        xs: Vec<Elem<FiniteField<2, 4, Polynomial<0x13>>>>,
        psis: [Vec<Elem<FiniteField<2, 4, Polynomial<0x13>>>>; 3],
    }

    fn hermitian_gf16_setup() -> HermitianSetup {
        use crate::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

        type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

        let sg = NumericalSemigroup::new(&[4, 5], 12, Limits::default()).expect("sg");
        let one = Elem::<Gf16>::ONE;
        let rels = AperyRelations::new(
            &sg,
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
            Limits::default(),
        )
        .expect("rels");
        let alg = SemigroupAlgebra::from_apery(sg, rels, Limits::default()).expect("alg");

        let mut xs = Vec::new();
        let mut y1 = Vec::new();
        let mut y2 = Vec::new();
        let mut y3 = Vec::new();
        for xb in 0..16_u8 {
            let x = Elem::<Gf16>::from_raw(xb);
            let x5 = x * x * x * x * x;
            for yb in 0..16_u8 {
                let y = Elem::<Gf16>::from_raw(yb);
                let y4 = y * y * y * y;
                if y4 + y == x5 {
                    xs.push(x);
                    y1.push(y);
                    y2.push(y * y);
                    y3.push(y * y * y);
                }
            }
        }
        assert_eq!(xs.len(), 64);
        HermitianSetup {
            alg,
            xs,
            psis: [y1, y2, y3],
        }
    }

    #[test]
    fn from_apery_values_hermitian_gf16_and_rejections() {
        type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

        let HermitianSetup {
            alg,
            xs,
            psis: [y1, y2, y3],
        } = hermitian_gf16_setup();
        let sg = alg.semigroup();
        let table = EvaluationTable::from_apery_values(
            &alg,
            &xs,
            &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
            Limits::default(),
        )
        .expect("valid hermitian eval table");
        assert_eq!(table.basis_count(), 12);
        assert_eq!(table.point_count(), 64);
        assert_eq!(table.pitch_bytes() % ALIGN, 0);

        for (u, &val) in sg.nongaps().iter().enumerate() {
            let (r, k) = sg.apery_decompose(val).expect("decompose");
            for pt in 0..64 {
                let mut expected = match r {
                    0 => Elem::<Gf16>::ONE,
                    1 => y1[pt],
                    2 => y2[pt],
                    _ => y3[pt],
                };
                for _ in 0..k {
                    expected *= xs[pt];
                }
                assert_eq!(table.eval_at(u, pt), expected);
            }
        }

        // Corrupted y point violates y^4 + y = x^5 relation cleanly.
        let mut bad_y1 = y1.clone();
        bad_y1[0] += Elem::<Gf16>::ONE;
        assert!(matches!(
            EvaluationTable::from_apery_values(
                &alg,
                &xs,
                &[bad_y1.as_slice(), y2.as_slice(), y3.as_slice()],
                Limits::default(),
            ),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        // Mismatched psi_values count or missing Apery relations.
        assert!(matches!(
            EvaluationTable::from_apery_values(&alg, &xs, &[y1.as_slice()], Limits::default()),
            Err(Error::InvalidEvaluationTable { .. })
        ));
        let csr_alg = alg.to_general_algebra(Limits::default()).expect("csr");
        assert!(matches!(
            EvaluationTable::from_apery_values(
                &csr_alg,
                &xs,
                &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
                Limits::default(),
            ),
            Err(Error::InvalidEvaluationTable { .. })
        ));
    }

    #[test]
    fn from_affine_points_and_from_order_table() {
        use crate::bounds::OrderTable;
        use crate::quotient::{AffineQuotient, GroebnerBasis};
        use fgf::prime::Residue;
        use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

        type Fp5 = FiniteField<5, 1, Residue>;
        type Gf4 = FiniteField<2, 2, Polynomial<7>>;

        // GF(4)^2 full RM points via field_equations.
        let aq =
            AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("aq");
        let mut pts = Vec::new();
        for a in 0..4_u8 {
            for b in 0..4_u8 {
                pts.push([Elem::<Gf4>::from_raw(a), Elem::<Gf4>::from_raw(b)]);
            }
        }
        let rm_table =
            EvaluationTable::from_affine_points(&aq, &pts, Limits::default()).expect("rm table");
        assert_eq!(rm_table.basis_count(), 16);
        assert_eq!(rm_table.point_count(), 16);
        for (b, mono) in aq.grid().monomials().iter().enumerate() {
            let [e0, e1] = *mono.exponents();
            for (p, pt) in pts.iter().enumerate() {
                let mut val = Elem::<Gf4>::ONE;
                for _ in 0..e0 {
                    val *= pt[0];
                }
                for _ in 0..e1 {
                    val *= pt[1];
                }
                assert_eq!(rm_table.eval_at(b, p), val);
            }
        }

        // General Groebner variety rejects points not in V(I).
        let four = Elem::<Fp5>::from_residue(4).expect("f5");
        let x2_sub_1 = SparsePolynomial::<Fp5, 1>::from_terms(vec![
            Term {
                exponents: MultiIndex::new([2]),
                coefficient: Elem::<Fp5>::ONE,
            },
            Term {
                exponents: MultiIndex::new([0]),
                coefficient: four,
            },
        ]);
        let gb = GroebnerBasis::from_generators(
            MonomialOrder::GradedLex,
            &[x2_sub_1],
            Limits::default(),
        )
        .expect("gb");
        let aq_v = AffineQuotient::from_groebner(gb, Limits::default()).expect("aq_v");
        let good_pts = [[Elem::<Fp5>::ONE], [four]];
        let v_eval = EvaluationTable::from_affine_points(&aq_v, &good_pts, Limits::default())
            .expect("valid variety points");
        assert_eq!(v_eval.basis_count(), 2);
        assert!(matches!(
            EvaluationTable::from_affine_points(
                &aq_v,
                &[[Elem::<Fp5>::from_residue(2).expect("f5")]],
                Limits::default()
            ),
            Err(Error::InvalidEvaluationTable { .. })
        ));

        // from_order_table validation against a 1D quotient order table over GF(5).
        let aq1 =
            AffineQuotient::<Fp5, 1>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("aq1");
        let ot =
            OrderTable::from_quotient_with_shape(&aq1, 3, 3, 5, Limits::default()).expect("ot");
        let pts5: Vec<_> = (0..5_u64)
            .map(|x| Elem::<Fp5>::from_residue(x).expect("f5"))
            .collect();
        let row0 = vec![Elem::<Fp5>::ONE; 5];
        let row1 = pts5.clone();
        let row2: Vec<_> = pts5.iter().map(|&x| x * x).collect();
        let row3: Vec<_> = pts5.iter().map(|&x| x * x * x).collect();
        let row4: Vec<_> = pts5.iter().map(|&x| x * x * x * x).collect();
        let eval_ot = EvaluationTable::from_order_table(
            &ot,
            &[&row0, &row1, &row2, &row3, &row4],
            Limits::default(),
        )
        .expect("eval_ot");
        assert_eq!(eval_ot.basis_count(), 5);

        let mut bad_row4 = row4;
        bad_row4[0] = Elem::<Fp5>::ONE;
        assert!(matches!(
            EvaluationTable::from_order_table(
                &ot,
                &[&row0, &row1, &row2, &row3, &bad_row4],
                Limits::default(),
            ),
            Err(Error::InvalidEvaluationTable { .. })
        ));
    }
}
