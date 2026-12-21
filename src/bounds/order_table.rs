//! General order tables for well-behaving and weakly well-behaving order domains.

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::{Elem, Field, FieldBuffer, FieldElem};

use crate::bounds::CheckMask;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec, try_vec_with_elem};
use crate::params::Limits;
use crate::quotient::{AffineQuotient, Reduction};
use crate::semigroup::SemigroupAlgebra;

const ABSENT_ORDER: u32 = u32::MAX;

/// Classification of an [`OrderTable`] under the well-behaving axioms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrderKind {
    /// Strictly monotone in both row and column indices:
    /// `a < i => l(a, j) < l(i, j)` and `b < j => l(i, b) < l(i, j)`.
    WellBehaving,
    /// Strictly row-monotone (`a < i => l(a, j) < l(i, j)`) with distinct
    /// orders within each row, while strict column monotonicity fails at
    /// one or more cells.
    WeaklyWellBehaving,
}

/// Validated two-dimensional order table with sparse lower-order witness expansions.
///
/// Maps each defined pair `(i, j)` in `0..row_count x 0..col_count` to an order
/// `l(i, j) < syndrome_horizon`, a nonzero leading coefficient `c_{i, j}^{lead}`,
/// and lower-order expansion terms `(v, c_{i, j}^v)` satisfying `v < l(i, j)`.
#[derive(Clone, Debug)]
pub struct OrderTable<F: Field> {
    kind: OrderKind,
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    cell_orders: Vec<u32>,
    cell_leading: Vec<Elem<F>>,
    stage_offsets: Vec<usize>,
    stage_cells: Vec<(u32, u32)>,
    expansion_offsets: Vec<usize>,
    expansion_terms: Vec<(u32, Elem<F>)>,
    max_nu: usize,
}

impl<F: Field> PartialEq for OrderTable<F> {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.row_count == other.row_count
            && self.col_count == other.col_count
            && self.syndrome_horizon == other.syndrome_horizon
            && self.cell_orders == other.cell_orders
            && self.cell_leading == other.cell_leading
            && self.stage_offsets == other.stage_offsets
            && self.stage_cells == other.stage_cells
            && self.expansion_offsets == other.expansion_offsets
            && self.expansion_terms == other.expansion_terms
    }
}

impl<F: Field> Eq for OrderTable<F> {}

impl<F: Field> OrderTable<F> {
    /// Construct and validate an [`OrderTable`] from a row-major slice of optional
    /// cell expansions `(order, leading_coeff, lower_terms)`.
    ///
    /// Absent cells are passed as `None`. Every defined cell must carry
    /// `order < syndrome_horizon`, a nonzero leading coefficient, and
    /// lower-order terms `(v, coeff)` with `v < order` and no duplicate `v`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`] when dimensions are zero, lengths do
    /// not match, any order exceeds `syndrome_horizon`, leading witnesses are zero,
    /// lower-order terms violate `v < order` or repeat `v`, row monotonicity fails,
    /// or a row contains duplicate orders. Returns [`Error::ResourceLimit`] when
    /// `limits` is exceeded, [`Error::GeometryOverflow`] on index/byte overflow, or
    /// [`Error::ReserveFailed`] if allocation fails.
    #[allow(clippy::type_complexity)]
    pub fn from_cells(
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        cells: &[Option<(usize, Elem<F>, &[(u32, Elem<F>)])>],
        limits: Limits,
    ) -> Result<Self, Error> {
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        if cells.len() != cell_count {
            return Err(Error::InvalidOrderTable {
                reason: "cells length does not match row_count * col_count",
            });
        }

        let mut defined_count = 0_usize;
        let mut total_terms = 0_usize;
        for (order, lead, terms) in cells.iter().flatten() {
            if *order >= syndrome_horizon {
                return Err(Error::InvalidOrderTable {
                    reason: "cell order exceeds syndrome horizon",
                });
            }
            if lead.is_zero() {
                return Err(Error::InvalidOrderTable {
                    reason: "zero leading witness coefficient",
                });
            }
            for &(v, _) in *terms {
                if (v as usize) >= *order {
                    return Err(Error::InvalidOrderTable {
                        reason: "expansion term order is not strictly less than cell order",
                    });
                }
            }
            defined_count += 1;
            total_terms = checked_add(total_terms, terms.len(), "order table expansion terms")?;
        }

        check_budget::<F>(
            cell_count,
            syndrome_horizon,
            defined_count,
            total_terms,
            limits,
        )?;
        let kind = check_monotonicity_and_classify(row_count, col_count, |idx| {
            cells[idx].map(|(order, _, _)| order)
        })?;

        let mut cell_orders = try_reserve_vec(cell_count, "order table cell orders")?;
        let mut cell_leading = try_reserve_vec(cell_count, "order table leading")?;
        let mut expansion_offsets =
            try_reserve_vec(exp_offset_len, "order table expansion offsets")?;
        let mut expansion_terms = try_reserve_vec(total_terms, "order table expansion terms")?;
        let mut stage_counts =
            try_vec_with_elem(0_usize, stage_offset_len, "order table stage offsets")?;
        expansion_offsets.push(0);

        for cell in cells {
            if let Some((order, lead, terms)) = cell {
                let order_u32 = to_u32(*order, "cell order")?;
                cell_orders.push(order_u32);
                cell_leading.push(*lead);
                stage_counts[*order + 1] += 1;
                expansion_terms.extend_from_slice(terms);
                expansion_offsets.push(expansion_terms.len());
            } else {
                cell_orders.push(ABSENT_ORDER);
                cell_leading.push(Elem::<F>::ZERO);
                expansion_offsets.push(expansion_terms.len());
            }
        }

        canonicalize_expansions(&cell_orders, &expansion_offsets, &mut expansion_terms)?;
        let stage_csr = build_stage_csr_from_counts(
            row_count,
            col_count,
            syndrome_horizon,
            defined_count,
            &cell_orders,
            stage_counts,
        )?;

        Ok(Self {
            kind,
            row_count,
            col_count,
            syndrome_horizon,
            cell_orders,
            cell_leading,
            stage_offsets: stage_csr.offsets,
            stage_cells: stage_csr.cells,
            expansion_offsets,
            expansion_terms,
            max_nu: stage_csr.max_nu,
        })
    }

    /// Construct and validate an [`OrderTable`] from row-major CSR slices.
    ///
    /// `cell_orders` and `cell_leading` must each have length `row_count * col_count`,
    /// `expansion_offsets` must have length `row_count * col_count + 1` starting at `0`
    /// and ending at `expansion_terms.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`] on malformed dimensions or CSR offsets,
    /// out-of-horizon orders, missing or zero leading witnesses, absent cells carrying
    /// witnesses or terms, invalid lower-order terms, monotonicity violations, or
    /// duplicate orders within a row. Returns [`Error::ResourceLimit`] when `limits`
    /// is exceeded, [`Error::GeometryOverflow`] on overflow, or [`Error::ReserveFailed`]
    /// on OOM.
    #[allow(clippy::too_many_arguments)]
    pub fn from_csr(
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        cell_orders: &[Option<usize>],
        cell_leading: &[Option<Elem<F>>],
        expansion_offsets: &[usize],
        expansion_terms: &[(u32, Elem<F>)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        let defined_count = validate_csr_inputs(
            syndrome_horizon,
            cell_count,
            exp_offset_len,
            cell_orders,
            cell_leading,
            expansion_offsets,
            expansion_terms,
        )?;
        check_budget::<F>(
            cell_count,
            syndrome_horizon,
            defined_count,
            expansion_terms.len(),
            limits,
        )?;
        let kind = check_monotonicity_and_classify(row_count, col_count, |idx| cell_orders[idx])?;

        let (packed_orders, packed_leading) = pack_cell_arrays(cell_orders, cell_leading)?;
        let mut owned_offsets = try_reserve_vec(exp_offset_len, "order table expansion offsets")?;
        owned_offsets.extend_from_slice(expansion_offsets);
        let mut owned_terms =
            try_reserve_vec(expansion_terms.len(), "order table expansion terms")?;
        owned_terms.extend_from_slice(expansion_terms);

        canonicalize_expansions(&packed_orders, &owned_offsets, &mut owned_terms)?;
        let stage_csr = build_stage_csr(
            row_count,
            col_count,
            syndrome_horizon,
            stage_offset_len,
            defined_count,
            &packed_orders,
        )?;

        Ok(Self {
            kind,
            row_count,
            col_count,
            syndrome_horizon,
            cell_orders: packed_orders,
            cell_leading: packed_leading,
            stage_offsets: stage_csr.offsets,
            stage_cells: stage_csr.cells,
            expansion_offsets: owned_offsets,
            expansion_terms: owned_terms,
            max_nu: stage_csr.max_nu,
        })
    }

    /// Validated construction helper from owned cell/expansion CSR buffers.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn from_validated_csr(
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        cell_orders: &[Option<usize>],
        cell_leading: &[Option<Elem<F>>],
        expansion_offsets: Vec<usize>,
        mut expansion_terms: Vec<(u32, Elem<F>)>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        let defined_count = validate_csr_inputs(
            syndrome_horizon,
            cell_count,
            exp_offset_len,
            cell_orders,
            cell_leading,
            &expansion_offsets,
            &expansion_terms,
        )?;
        check_budget::<F>(
            cell_count,
            syndrome_horizon,
            defined_count,
            expansion_terms.len(),
            limits,
        )?;
        let kind = check_monotonicity_and_classify(row_count, col_count, |idx| cell_orders[idx])?;

        let (packed_orders, packed_leading) = pack_cell_arrays(cell_orders, cell_leading)?;
        canonicalize_expansions(&packed_orders, &expansion_offsets, &mut expansion_terms)?;
        let stage_csr = build_stage_csr(
            row_count,
            col_count,
            syndrome_horizon,
            stage_offset_len,
            defined_count,
            &packed_orders,
        )?;

        Ok(Self {
            kind,
            row_count,
            col_count,
            syndrome_horizon,
            cell_orders: packed_orders,
            cell_leading: packed_leading,
            stage_offsets: stage_csr.offsets,
            stage_cells: stage_csr.cells,
            expansion_offsets,
            expansion_terms,
            max_nu: stage_csr.max_nu,
        })
    }

    /// Validated construction helper from owned cell, expansion CSR, and explicit stage CSR buffers.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn from_validated_csr_with_stages(
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        cell_orders: &[Option<usize>],
        cell_leading: &[Option<Elem<F>>],
        expansion_offsets: Vec<usize>,
        mut expansion_terms: Vec<(u32, Elem<F>)>,
        stage_offsets: Vec<usize>,
        mut stage_cells: Vec<(u32, u32)>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        let defined_count = validate_csr_inputs(
            syndrome_horizon,
            cell_count,
            exp_offset_len,
            cell_orders,
            cell_leading,
            &expansion_offsets,
            &expansion_terms,
        )?;

        validate_stage_csr_header(
            stage_offset_len,
            defined_count,
            &stage_offsets,
            &stage_cells,
        )?;
        check_budget::<F>(
            cell_count,
            syndrome_horizon,
            defined_count,
            expansion_terms.len(),
            limits,
        )?;
        let kind = check_monotonicity_and_classify(row_count, col_count, |idx| cell_orders[idx])?;

        let (packed_orders, packed_leading) = pack_cell_arrays(cell_orders, cell_leading)?;
        canonicalize_expansions(&packed_orders, &expansion_offsets, &mut expansion_terms)?;
        let max_nu = validate_and_canonicalize_stage_cells(
            row_count,
            col_count,
            syndrome_horizon,
            &packed_orders,
            &stage_offsets,
            &mut stage_cells,
        )?;

        Ok(Self {
            kind,
            row_count,
            col_count,
            syndrome_horizon,
            cell_orders: packed_orders,
            cell_leading: packed_leading,
            stage_offsets,
            stage_cells,
            expansion_offsets,
            expansion_terms,
            max_nu,
        })
    }

    /// Whether the order table is strictly monotone in both rows and columns
    /// ([`OrderKind::WellBehaving`]) or strictly row-monotone only
    /// ([`OrderKind::WeaklyWellBehaving`]).
    #[must_use]
    pub const fn kind(&self) -> OrderKind {
        self.kind
    }

    /// Number of row basis elements covered by this table.
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Number of column basis elements covered by this table.
    #[must_use]
    pub const fn col_count(&self) -> usize {
        self.col_count
    }

    /// Exclusive syndrome order horizon (`0..syndrome_horizon`).
    #[must_use]
    pub const fn syndrome_horizon(&self) -> usize {
        self.syndrome_horizon
    }

    /// Exclusive syndrome order horizon (`0..horizon`), identical to [`Self::syndrome_horizon`].
    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.syndrome_horizon
    }

    /// Order `l(i, j)` of cell `(i, j)` when defined within `0..horizon()`, or `None`
    /// if `(i, j)` is out of bounds or absent.
    #[must_use]
    pub fn cell_order(&self, i: usize, j: usize) -> Option<usize> {
        if i >= self.row_count || j >= self.col_count {
            return None;
        }
        let raw = self.cell_orders[i * self.col_count + j];
        if raw == ABSENT_ORDER {
            None
        } else {
            Some(raw as usize)
        }
    }

    /// Slice of `(row, col)` pairs whose product order equals `stage`, sorted lexicographically.
    ///
    /// Returns an empty slice when `stage >= self.horizon()`.
    #[must_use]
    pub fn stage_cells(&self, stage: usize) -> &[(u32, u32)] {
        if stage >= self.syndrome_horizon {
            return &[];
        }
        &self.stage_cells[self.stage_offsets[stage]..self.stage_offsets[stage + 1]]
    }

    /// Leading nonzero witness coefficient and lower-order expansion terms `(v, coeff)`
    /// (`v < l(i, j)`) for defined cell `(i, j)`.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j)` is out of bounds or `self.cell_order(i, j)` is `None`.
    #[track_caller]
    #[must_use]
    pub fn cell_expansion(&self, i: usize, j: usize) -> (Elem<F>, &[(u32, Elem<F>)]) {
        assert!(
            i < self.row_count && j < self.col_count,
            "OrderTable::cell_expansion out of bounds: ({i}, {j}) for table {}x{}",
            self.row_count,
            self.col_count
        );
        let idx = i * self.col_count + j;
        assert!(
            self.cell_orders[idx] != ABSENT_ORDER,
            "OrderTable::cell_expansion called on absent cell ({i}, {j})"
        );
        let start = self.expansion_offsets[idx];
        let end = self.expansion_offsets[idx + 1];
        (self.cell_leading[idx], &self.expansion_terms[start..end])
    }

    /// Order-bound count `nu(order) = |{(i, j) : l(i, j) == order}|`.
    ///
    /// Returns `0` when `order >= self.horizon()`.
    #[must_use]
    pub fn nu(&self, order: usize) -> usize {
        self.stage_cells(order).len()
    }

    /// Dual Feng–Rao order-bound distance across unknown stages in `0..horizon()`:
    /// `min { nu(u) : u in 0..horizon(), !checks.contains(u) }`.
    ///
    /// When every stage in `0..horizon()` is marked known in `checks`, returns
    /// `max_u nu(u) + 1` so distance remains monotone as known checks grow.
    #[must_use]
    pub fn feng_rao_distance(&self, checks: &CheckMask) -> usize {
        let mut best: Option<usize> = None;
        for u in 0..self.syndrome_horizon {
            if !checks.contains(u) {
                let nu_u = self.nu(u);
                best = Some(match best {
                    Some(cur) => cur.min(nu_u),
                    None => nu_u,
                });
            }
        }
        best.unwrap_or_else(|| self.max_nu.saturating_add(1))
    }

    /// Construct a validated [`OrderTable`] over a [`SemigroupAlgebra`] using its
    /// full prepared horizon (`row_count = col_count = syndrome_horizon = algebra.horizon_count()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`], [`Error::InvalidRelation`],
    /// [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`]
    /// if the algebra horizon is invalid or exceeds `limits`.
    pub fn from_semigroup(algebra: &SemigroupAlgebra<F>, limits: Limits) -> Result<Self, Error> {
        let horizon = algebra.horizon_count();
        Self::from_semigroup_with_shape(algebra, horizon, horizon, horizon, limits)
    }

    /// Construct a validated [`OrderTable`] from a [`SemigroupAlgebra`] restricted
    /// to `(row_count, col_count, syndrome_horizon)` within `algebra.horizon_count()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`] if any shape dimension exceeds
    /// `algebra.horizon_count()` or is zero, [`Error::InvalidRelation`] if a
    /// product expansion lacks a valid leading term, [`Error::ResourceLimit`] if
    /// `limits` is exceeded, or [`Error::GeometryOverflow`] / [`Error::ReserveFailed`]
    /// on overflow or OOM.
    pub fn from_semigroup_with_shape(
        algebra: &SemigroupAlgebra<F>,
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let alg_horizon = algebra.horizon_count();
        if row_count > alg_horizon || col_count > alg_horizon || syndrome_horizon > alg_horizon {
            return Err(Error::InvalidOrderTable {
                reason: "order table shape exceeds semigroup algebra horizon",
            });
        }
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        check_budget::<F>(cell_count, syndrome_horizon, 0, 0, limits)?;

        let sg = algebra.semigroup();
        let mut builder = OrderTableBuilder::<F>::new(
            row_count,
            col_count,
            syndrome_horizon,
            cell_count,
            exp_offset_len,
            stage_offset_len,
        )?;
        for i in 0..row_count {
            let gamma_i = sg.nongap(i);
            let row_base = i * col_count;
            let last_nongap = sg.nongap(col_count - 1);
            let row_sum_safe = gamma_i.checked_add(last_nongap).is_some();
            let mut j = 0_usize;
            while j < col_count {
                let cell_idx = row_base + j;
                if j < i && j < row_count && i < col_count {
                    let mirrored = builder.try_mirror_cell(j * col_count + i, cell_idx, limits)?;
                    if !mirrored
                        && row_sum_safe
                        && gamma_i + sg.nongap(j) > sg.nongap(syndrome_horizon - 1)
                    {
                        builder.pad_row_absent(col_count - j);
                        break;
                    }
                    builder.push_offset();
                    j += 1;
                    continue;
                }

                let gamma_j = sg.nongap(j);
                let target_val = checked_add(gamma_i, gamma_j, "semigroup cell order")?;
                if let Some(target_idx) = sg.index_of(target_val)
                    && target_idx < syndrome_horizon
                {
                    let terms = algebra.multiply_basis(i, j)?;
                    builder.record_semigroup_cell(cell_idx, target_idx, &terms, limits)?;
                    builder.push_offset();
                    j += 1;
                } else if row_sum_safe {
                    builder.pad_row_absent(col_count - j);
                    break;
                } else {
                    builder.push_offset();
                    j += 1;
                }
            }
        }
        builder.finish(limits)
    }
}

impl<F: FieldBuffer> OrderTable<F> {
    /// Construct a validated [`OrderTable`] over the full monomial basis of an
    /// [`AffineQuotient`] (`row_count = col_count = syndrome_horizon = quotient.grid().len()`).
    ///
    /// Quotients whose full product table violates row monotonicity or leaves
    /// absent holes before defined cells are rejected with [`Error::InvalidOrderTable`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`], [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`] if the quotient
    /// does not induce a valid order table within `limits`.
    pub fn from_quotient<const R: usize>(
        quotient: &AffineQuotient<F, R>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let len = quotient.grid().len();
        Self::from_quotient_with_shape(quotient, len, len, len, limits)
    }

    /// Construct a validated [`OrderTable`] over a restricted prefix
    /// `(row_count, col_count, syndrome_horizon)` of an [`AffineQuotient`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrderTable`] if shape exceeds `quotient.grid().len()`,
    /// is zero, or violates order-table monotonicity; returns [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`] on limit or memory errors.
    pub fn from_quotient_with_shape<const R: usize>(
        quotient: &AffineQuotient<F, R>,
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let grid = quotient.grid();
        let grid_len = grid.len();
        if row_count > grid_len || col_count > grid_len || syndrome_horizon > grid_len {
            return Err(Error::InvalidOrderTable {
                reason: "order table shape exceeds quotient basis size",
            });
        }
        let (cell_count, exp_offset_len, stage_offset_len) =
            precheck_dimensions(row_count, col_count, syndrome_horizon, limits)?;
        check_budget::<F>(cell_count, syndrome_horizon, 0, 0, limits)?;

        let mut builder = OrderTableBuilder::<F>::new(
            row_count,
            col_count,
            syndrome_horizon,
            cell_count,
            exp_offset_len,
            stage_offset_len,
        )?;
        for i in 0..row_count {
            let mi = grid.monomial(i);
            let row_base = i * col_count;
            for j in 0..col_count {
                let cell_idx = row_base + j;
                if j < i && j < row_count && i < col_count {
                    let _ = builder.try_mirror_cell(j * col_count + i, cell_idx, limits)?;
                    builder.push_offset();
                    continue;
                }

                let sum = mi
                    .checked_add(grid.monomial(j))
                    .ok_or(Error::GeometryOverflow {
                        resource: "quotient cell sum",
                    })?;
                if let Some(reduction) = quotient.try_reduce_exponent(&sum) {
                    builder.record_reduction_cell(cell_idx, reduction, limits)?;
                }
                builder.push_offset();
            }
        }
        builder.finish(limits)
    }
}

struct OrderTableBuilder<F: Field> {
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    packed_orders: Vec<u32>,
    packed_leading: Vec<Elem<F>>,
    expansion_offsets: Vec<usize>,
    expansion_terms: Vec<(u32, Elem<F>)>,
    stage_counts: Vec<usize>,
    defined_count: usize,
}

impl<F: Field> OrderTableBuilder<F> {
    fn new(
        row_count: usize,
        col_count: usize,
        syndrome_horizon: usize,
        cell_count: usize,
        exp_offset_len: usize,
        stage_offset_len: usize,
    ) -> Result<Self, Error> {
        let mut expansion_offsets =
            try_reserve_vec(exp_offset_len, "order table expansion offsets")?;
        expansion_offsets.push(0);
        Ok(Self {
            row_count,
            col_count,
            syndrome_horizon,
            packed_orders: try_vec_with_elem(ABSENT_ORDER, cell_count, "order table cell orders")?,
            packed_leading: try_vec_with_elem(Elem::<F>::ZERO, cell_count, "order table leading")?,
            expansion_offsets,
            expansion_terms: Vec::new(),
            stage_counts: try_vec_with_elem(
                0_usize,
                stage_offset_len,
                "order table stage offsets",
            )?,
            defined_count: 0,
        })
    }

    fn try_mirror_cell(
        &mut self,
        mirror_idx: usize,
        cell_idx: usize,
        limits: Limits,
    ) -> Result<bool, Error> {
        let mirror_order = self.packed_orders[mirror_idx];
        if mirror_order == ABSENT_ORDER {
            return Ok(false);
        }
        let m_start = self.expansion_offsets[mirror_idx];
        let m_end = self.expansion_offsets[mirror_idx + 1];
        let mirror_len = m_end - m_start;
        self.defined_count += 1;
        let new_terms_len = checked_add(
            self.expansion_terms.len(),
            mirror_len,
            "order table expansion terms",
        )?;
        limits.check_relations(checked_add(
            self.defined_count,
            new_terms_len,
            "order table relations",
        )?)?;
        if mirror_len > 0 {
            reserve_terms(&mut self.expansion_terms, mirror_len)?;
            self.expansion_terms.extend_from_within(m_start..m_end);
        }
        self.packed_orders[cell_idx] = mirror_order;
        self.packed_leading[cell_idx] = self.packed_leading[mirror_idx];
        self.stage_counts[mirror_order as usize + 1] += 1;
        Ok(true)
    }

    fn record_semigroup_cell(
        &mut self,
        cell_idx: usize,
        target_idx: usize,
        terms: &[(usize, Elem<F>)],
        limits: Limits,
    ) -> Result<(), Error> {
        let term_start = self.expansion_terms.len();
        let mut lead_coeff: Option<Elem<F>> = None;
        for &(idx, coeff) in terms {
            if idx > target_idx {
                return Err(Error::InvalidOrderTable {
                    reason: "semigroup expansion contains term above leading order",
                });
            }
            if idx == target_idx {
                lead_coeff = Some(coeff);
            } else if !coeff.is_zero() {
                reserve_terms(&mut self.expansion_terms, 1)?;
                self.expansion_terms
                    .push((to_u32(idx, "order table expansion term")?, coeff));
            }
        }
        let Some(lead) = lead_coeff else {
            return Err(Error::InvalidOrderTable {
                reason: "semigroup expansion missing leading witness term",
            });
        };
        if lead.is_zero() {
            return Err(Error::InvalidOrderTable {
                reason: "semigroup expansion has zero leading witness",
            });
        }
        canonicalize_expansion_slice(&mut self.expansion_terms[term_start..])?;
        self.defined_count += 1;
        limits.check_relations(checked_add(
            self.defined_count,
            self.expansion_terms.len(),
            "order table relations",
        )?)?;
        self.packed_orders[cell_idx] = to_u32(target_idx, "cell order")?;
        self.packed_leading[cell_idx] = lead;
        self.stage_counts[target_idx + 1] += 1;
        Ok(())
    }

    fn push_offset(&mut self) {
        self.expansion_offsets.push(self.expansion_terms.len());
    }

    fn pad_row_absent(&mut self, remaining: usize) {
        let cur = self.expansion_terms.len();
        self.expansion_offsets
            .resize(self.expansion_offsets.len() + remaining, cur);
    }

    fn finish(self, limits: Limits) -> Result<OrderTable<F>, Error> {
        let cell_count = self.packed_orders.len();
        check_budget::<F>(
            cell_count,
            self.syndrome_horizon,
            self.defined_count,
            self.expansion_terms.len(),
            limits,
        )?;
        let kind = check_monotonicity_and_classify(self.row_count, self.col_count, |idx| {
            let raw = self.packed_orders[idx];
            (raw != ABSENT_ORDER).then_some(raw as usize)
        })?;
        let stage_csr = build_stage_csr_from_counts(
            self.row_count,
            self.col_count,
            self.syndrome_horizon,
            self.defined_count,
            &self.packed_orders,
            self.stage_counts,
        )?;

        Ok(OrderTable {
            kind,
            row_count: self.row_count,
            col_count: self.col_count,
            syndrome_horizon: self.syndrome_horizon,
            cell_orders: self.packed_orders,
            cell_leading: self.packed_leading,
            stage_offsets: stage_csr.offsets,
            stage_cells: stage_csr.cells,
            expansion_offsets: self.expansion_offsets,
            expansion_terms: self.expansion_terms,
            max_nu: stage_csr.max_nu,
        })
    }
}

impl<F: FieldBuffer> OrderTableBuilder<F> {
    fn record_reduction_cell(
        &mut self,
        cell_idx: usize,
        reduction: Reduction<'_, F>,
        limits: Limits,
    ) -> Result<(), Error> {
        match reduction {
            Reduction::Monomial(idx_u32, coeff) => {
                let idx = idx_u32 as usize;
                if !coeff.is_zero() && idx < self.syndrome_horizon {
                    self.defined_count += 1;
                    limits.check_relations(checked_add(
                        self.defined_count,
                        self.expansion_terms.len(),
                        "order table relations",
                    )?)?;
                    self.packed_orders[cell_idx] = idx_u32;
                    self.packed_leading[cell_idx] = coeff;
                    self.stage_counts[idx + 1] += 1;
                }
            }
            Reduction::LinearCombination(terms) => {
                let mut lead: Option<(usize, Elem<F>)> = None;
                for &(idx_u32, coeff) in terms {
                    if !coeff.is_zero() {
                        let idx = idx_u32 as usize;
                        match lead {
                            Some((cur, _)) if cur >= idx => {}
                            _ => lead = Some((idx, coeff)),
                        }
                    }
                }
                if let Some((lead_idx, lead_coeff)) = lead
                    && lead_idx < self.syndrome_horizon
                {
                    let term_start = self.expansion_terms.len();
                    for &(idx_u32, coeff) in terms {
                        let idx = idx_u32 as usize;
                        if idx < lead_idx && !coeff.is_zero() {
                            reserve_terms(&mut self.expansion_terms, 1)?;
                            self.expansion_terms.push((idx_u32, coeff));
                        }
                    }
                    canonicalize_expansion_slice(&mut self.expansion_terms[term_start..])?;
                    self.defined_count += 1;
                    limits.check_relations(checked_add(
                        self.defined_count,
                        self.expansion_terms.len(),
                        "order table relations",
                    )?)?;
                    self.packed_orders[cell_idx] = to_u32(lead_idx, "cell order")?;
                    self.packed_leading[cell_idx] = lead_coeff;
                    self.stage_counts[lead_idx + 1] += 1;
                }
            }
        }
        Ok(())
    }
}

fn to_u32(value: usize, resource: &'static str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::GeometryOverflow { resource })
}

fn precheck_dimensions(
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    limits: Limits,
) -> Result<(usize, usize, usize), Error> {
    if row_count == 0 {
        return Err(Error::InvalidOrderTable {
            reason: "row count must be positive",
        });
    }
    if col_count == 0 {
        return Err(Error::InvalidOrderTable {
            reason: "column count must be positive",
        });
    }
    if syndrome_horizon == 0 {
        return Err(Error::InvalidOrderTable {
            reason: "syndrome horizon must be positive",
        });
    }
    limits.check_horizon(row_count)?;
    limits.check_horizon(col_count)?;
    limits.check_horizon(syndrome_horizon)?;

    let _ = to_u32(row_count, "order table row count")?;
    let _ = to_u32(col_count, "order table column count")?;
    let _ = to_u32(syndrome_horizon, "order table syndrome horizon")?;

    let cell_count = checked_mul(row_count, col_count, "order table cells")?;
    let exp_offset_len = checked_add(cell_count, 1, "order table expansion offsets")?;
    let stage_offset_len = checked_add(syndrome_horizon, 1, "order table stage offsets")?;
    Ok((cell_count, exp_offset_len, stage_offset_len))
}

fn check_budget<F: Field>(
    cell_count: usize,
    syndrome_horizon: usize,
    defined_count: usize,
    expansion_len: usize,
    limits: Limits,
) -> Result<(), Error> {
    let total_relations = checked_add(defined_count, expansion_len, "order table relations")?;
    limits.check_relations(total_relations)?;

    let orders_bytes = checked_mul(cell_count, size_of::<u32>(), "order table cell orders")?;
    let leading_bytes = checked_mul(cell_count, size_of::<Elem<F>>(), "order table leading")?;
    let stage_off_bytes = checked_mul(
        syndrome_horizon + 1,
        size_of::<usize>(),
        "order table stage offsets",
    )?;
    let stage_cell_bytes = checked_mul(
        defined_count,
        size_of::<(u32, u32)>(),
        "order table stage cells",
    )?;
    let exp_off_bytes = checked_mul(
        cell_count + 1,
        size_of::<usize>(),
        "order table expansion offsets",
    )?;
    let exp_term_bytes = checked_mul(
        expansion_len,
        size_of::<(u32, Elem<F>)>(),
        "order table expansion terms",
    )?;

    let mut total_bytes = checked_add(orders_bytes, leading_bytes, "order table bytes")?;
    total_bytes = checked_add(total_bytes, stage_off_bytes, "order table bytes")?;
    total_bytes = checked_add(total_bytes, stage_cell_bytes, "order table bytes")?;
    total_bytes = checked_add(total_bytes, exp_off_bytes, "order table bytes")?;
    total_bytes = checked_add(total_bytes, exp_term_bytes, "order table bytes")?;
    limits.check_workspace_bytes(total_bytes)
}

fn validate_csr_inputs<F: Field>(
    syndrome_horizon: usize,
    cell_count: usize,
    exp_offset_len: usize,
    cell_orders: &[Option<usize>],
    cell_leading: &[Option<Elem<F>>],
    expansion_offsets: &[usize],
    expansion_terms: &[(u32, Elem<F>)],
) -> Result<usize, Error> {
    if cell_orders.len() != cell_count {
        return Err(Error::InvalidOrderTable {
            reason: "cell_orders length does not match row_count * col_count",
        });
    }
    if cell_leading.len() != cell_count {
        return Err(Error::InvalidOrderTable {
            reason: "cell_leading length does not match row_count * col_count",
        });
    }
    if expansion_offsets.len() != exp_offset_len {
        return Err(Error::InvalidOrderTable {
            reason: "expansion_offsets length does not match cell_count + 1",
        });
    }
    if expansion_offsets[0] != 0 {
        return Err(Error::InvalidOrderTable {
            reason: "expansion_offsets must start at zero",
        });
    }
    if expansion_offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::InvalidOrderTable {
            reason: "expansion_offsets must be non-decreasing",
        });
    }
    if expansion_offsets[cell_count] != expansion_terms.len() {
        return Err(Error::InvalidOrderTable {
            reason: "expansion_offsets terminal entry must match expansion_terms length",
        });
    }

    let mut defined_count = 0_usize;
    for idx in 0..cell_count {
        let terms = &expansion_terms[expansion_offsets[idx]..expansion_offsets[idx + 1]];
        match (cell_orders[idx], cell_leading[idx]) {
            (Some(order), Some(lead)) => {
                if order >= syndrome_horizon {
                    return Err(Error::InvalidOrderTable {
                        reason: "cell order exceeds syndrome horizon",
                    });
                }
                if lead.is_zero() {
                    return Err(Error::InvalidOrderTable {
                        reason: "zero leading witness coefficient",
                    });
                }
                for &(v, _) in terms {
                    if (v as usize) >= order {
                        return Err(Error::InvalidOrderTable {
                            reason: "expansion term order is not strictly less than cell order",
                        });
                    }
                }
                defined_count += 1;
            }
            (Some(_), None) => {
                return Err(Error::InvalidOrderTable {
                    reason: "missing leading witness coefficient",
                });
            }
            (None, Some(_)) => {
                return Err(Error::InvalidOrderTable {
                    reason: "absent cell cannot carry leading witness coefficient",
                });
            }
            (None, None) => {
                if !terms.is_empty() {
                    return Err(Error::InvalidOrderTable {
                        reason: "absent cell cannot carry expansion terms",
                    });
                }
            }
        }
    }
    Ok(defined_count)
}

fn check_monotonicity_and_classify<G>(
    row_count: usize,
    col_count: usize,
    order_at: G,
) -> Result<OrderKind, Error>
where
    G: Fn(usize) -> Option<usize>,
{
    for j in 0..col_count {
        let mut prev_order: Option<usize> = None;
        let mut saw_absent = false;
        for i in 0..row_count {
            match order_at(i * col_count + j) {
                Some(u) => {
                    if saw_absent {
                        return Err(Error::InvalidOrderTable {
                            reason: "row monotonicity violated after absent cell",
                        });
                    }
                    if let Some(prev) = prev_order
                        && u <= prev
                    {
                        return Err(Error::InvalidOrderTable {
                            reason: "table is not strictly row-monotone",
                        });
                    }
                    prev_order = Some(u);
                }
                None => {
                    saw_absent = true;
                }
            }
        }
    }

    let mut is_col_monotone = true;
    for i in 0..row_count {
        let row_base = i * col_count;
        let mut prev_order: Option<usize> = None;
        let mut saw_absent = false;
        for j in 0..col_count {
            match order_at(row_base + j) {
                Some(u) => {
                    if saw_absent {
                        is_col_monotone = false;
                        break;
                    }
                    if let Some(prev) = prev_order
                        && u <= prev
                    {
                        is_col_monotone = false;
                        break;
                    }
                    prev_order = Some(u);
                }
                None => {
                    saw_absent = true;
                }
            }
        }
        if !is_col_monotone {
            break;
        }
    }

    if is_col_monotone {
        Ok(OrderKind::WellBehaving)
    } else {
        Ok(OrderKind::WeaklyWellBehaving)
    }
}

fn pack_cell_arrays<F: Field>(
    cell_orders: &[Option<usize>],
    cell_leading: &[Option<Elem<F>>],
) -> Result<(Vec<u32>, Vec<Elem<F>>), Error> {
    let len = cell_orders.len();
    let mut orders = try_reserve_vec(len, "order table cell orders")?;
    let mut leading = try_reserve_vec(len, "order table leading")?;
    for idx in 0..len {
        match (cell_orders[idx], cell_leading[idx]) {
            (Some(order), Some(lead)) => {
                orders.push(to_u32(order, "cell order")?);
                leading.push(lead);
            }
            (None, None) => {
                orders.push(ABSENT_ORDER);
                leading.push(Elem::<F>::ZERO);
            }
            _ => unreachable!("validated cell arrays must pair Some/Some or None/None"),
        }
    }
    Ok((orders, leading))
}

fn reserve_terms<F: Field>(
    terms: &mut Vec<(u32, Elem<F>)>,
    additional: usize,
) -> Result<(), Error> {
    if terms.capacity() - terms.len() >= additional {
        return Ok(());
    }
    let bytes = checked_mul(
        additional,
        size_of::<(u32, Elem<F>)>(),
        "order table expansion terms",
    )?;
    terms
        .try_reserve(additional)
        .map_err(|_| Error::ReserveFailed { bytes })
}

fn canonicalize_expansion_slice<F: Field>(slice: &mut [(u32, Elem<F>)]) -> Result<(), Error> {
    if slice.len() > 1 {
        if slice.windows(2).all(|w| w[0].0 > w[1].0) {
            slice.reverse();
            return Ok(());
        }
        if !slice.is_sorted_by_key(|term| term.0) {
            slice.sort_unstable_by_key(|term| term.0);
        }
        if slice.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error::InvalidOrderTable {
                reason: "duplicate term order in cell expansion",
            });
        }
    }
    Ok(())
}

fn canonicalize_expansions<F: Field>(
    cell_orders: &[u32],
    expansion_offsets: &[usize],
    expansion_terms: &mut [(u32, Elem<F>)],
) -> Result<(), Error> {
    for (idx, &order) in cell_orders.iter().enumerate() {
        if order == ABSENT_ORDER {
            continue;
        }
        let slice = &mut expansion_terms[expansion_offsets[idx]..expansion_offsets[idx + 1]];
        canonicalize_expansion_slice(slice)?;
    }
    Ok(())
}

struct StageCsr {
    offsets: Vec<usize>,
    cells: Vec<(u32, u32)>,
    max_nu: usize,
}

fn build_stage_csr_from_counts(
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    defined_count: usize,
    cell_orders: &[u32],
    mut stage_offsets: Vec<usize>,
) -> Result<StageCsr, Error> {
    for u in 0..syndrome_horizon {
        stage_offsets[u + 1] += stage_offsets[u];
    }

    let mut stage_cells =
        try_vec_with_elem((0_u32, 0_u32), defined_count, "order table stage cells")?;
    for i in 0..row_count {
        let i_u32 = to_u32(i, "row index")?;
        let row_base = i * col_count;
        for j in 0..col_count {
            let raw = cell_orders[row_base + j];
            if raw != ABSENT_ORDER {
                let u = raw as usize;
                let pos = stage_offsets[u];
                stage_cells[pos] = (i_u32, to_u32(j, "column index")?);
                stage_offsets[u] = pos + 1;
            }
        }
    }

    stage_offsets.copy_within(0..syndrome_horizon, 1);
    stage_offsets[0] = 0;

    let mut max_nu = 0_usize;
    for u in 0..syndrome_horizon {
        let slice = &stage_cells[stage_offsets[u]..stage_offsets[u + 1]];
        if slice.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error::InvalidOrderTable {
                reason: "duplicate order within row",
            });
        }
        max_nu = max_nu.max(slice.len());
    }

    Ok(StageCsr {
        offsets: stage_offsets,
        cells: stage_cells,
        max_nu,
    })
}

fn build_stage_csr(
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    stage_offset_len: usize,
    defined_count: usize,
    cell_orders: &[u32],
) -> Result<StageCsr, Error> {
    let mut stage_counts =
        try_vec_with_elem(0_usize, stage_offset_len, "order table stage offsets")?;
    for &raw in cell_orders {
        if raw != ABSENT_ORDER {
            stage_counts[raw as usize + 1] += 1;
        }
    }
    build_stage_csr_from_counts(
        row_count,
        col_count,
        syndrome_horizon,
        defined_count,
        cell_orders,
        stage_counts,
    )
}

fn validate_stage_csr_header(
    stage_offset_len: usize,
    defined_count: usize,
    stage_offsets: &[usize],
    stage_cells: &[(u32, u32)],
) -> Result<(), Error> {
    if stage_offsets.len() != stage_offset_len {
        return Err(Error::InvalidOrderTable {
            reason: "stage_offsets length does not match syndrome_horizon + 1",
        });
    }
    if stage_offsets[0] != 0 {
        return Err(Error::InvalidOrderTable {
            reason: "stage_offsets must start at zero",
        });
    }
    if stage_offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::InvalidOrderTable {
            reason: "stage_offsets must be non-decreasing",
        });
    }
    if stage_offsets[stage_offset_len - 1] != stage_cells.len() {
        return Err(Error::InvalidOrderTable {
            reason: "stage_offsets terminal entry must match stage_cells length",
        });
    }
    if stage_cells.len() != defined_count {
        return Err(Error::InvalidOrderTable {
            reason: "stage_cells count does not match defined cells",
        });
    }
    Ok(())
}

fn validate_and_canonicalize_stage_cells(
    row_count: usize,
    col_count: usize,
    syndrome_horizon: usize,
    cell_orders: &[u32],
    stage_offsets: &[usize],
    stage_cells: &mut [(u32, u32)],
) -> Result<usize, Error> {
    let mut max_nu = 0_usize;
    for u in 0..syndrome_horizon {
        let slice = &mut stage_cells[stage_offsets[u]..stage_offsets[u + 1]];
        for &(r, c) in slice.iter() {
            let r_idx = r as usize;
            let c_idx = c as usize;
            if r_idx >= row_count || c_idx >= col_count {
                return Err(Error::InvalidOrderTable {
                    reason: "stage cell coordinates out of bounds",
                });
            }
            if cell_orders[r_idx * col_count + c_idx] as usize != u {
                return Err(Error::InvalidOrderTable {
                    reason: "stage cell order does not match cell_orders",
                });
            }
        }
        if !slice.is_sorted() {
            slice.sort_unstable();
        }
        if slice.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error::InvalidOrderTable {
                reason: "duplicate cell or duplicate order within row in stage CSR",
            });
        }
        max_nu = max_nu.max(slice.len());
    }
    Ok(max_nu)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem::size_of;

    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Residue;
    use fgf::{Elem, FiniteField};

    use super::{OrderKind, OrderTable};
    use crate::bounds::CheckMask;
    use crate::error::Error;
    use crate::params::Limits;

    type Gf4 = FiniteField<2, 2, Polynomial<7>>;
    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
    type F5 = FiniteField<5, 1, Residue>;

    type TestCell<'a, F> = (usize, Elem<F>, &'a [(u32, Elem<F>)]);

    #[test]
    fn well_behaving_hermitian_order_table_and_feng_rao_distance() {
        // Hermitian curve y^2 + y = x^3 over GF(4) has semigroup <2, 3> = [0, 2, 3, 4, 5, ...]
        // Basis functions: phi_0=1, phi_1=x, phi_2=y, phi_3=x^2, phi_4=xy, phi_5=x^3
        // Note: phi_2 * phi_2 = y^2 = x^3 + y = phi_5 + phi_2 (order 5 with lower term (2, 1)).
        let one = Elem::<Gf4>::ONE;
        let a = Elem::<Gf4>::from_raw(2);
        let orders_grid = [0_usize, 2, 3, 4, 5, 6];
        let mut cells: Vec<Option<TestCell<'_, Gf4>>> = Vec::new();
        let y_sq_terms: &[(u32, Elem<Gf4>)] = &[(2, one)];
        let xy_terms: &[(u32, Elem<Gf4>)] = &[(1, a)];

        for (i, &oi) in orders_grid[..4].iter().enumerate() {
            for (j, &oj) in orders_grid[..4].iter().enumerate() {
                let sum = oi + oj;
                let idx = if sum == 0 {
                    Some(0)
                } else if (2..=6).contains(&sum) {
                    Some(sum - 1)
                } else {
                    None
                };
                match idx {
                    Some(u) if i == 2 && j == 2 => cells.push(Some((u, one, y_sq_terms))),
                    Some(u) if (i == 1 && j == 2) || (i == 2 && j == 1) => {
                        cells.push(Some((u, a, xy_terms)));
                    }
                    Some(u) => cells.push(Some((u, one, &[]))),
                    None => cells.push(None),
                }
            }
        }

        let table = OrderTable::from_cells(4, 4, 6, &cells, Limits::default()).expect("valid wb");
        assert_eq!(table.kind(), OrderKind::WellBehaving);
        assert_eq!(table.row_count(), 4);
        assert_eq!(table.col_count(), 4);
        assert_eq!(table.syndrome_horizon(), 6);
        assert_eq!(table.horizon(), 6);

        assert_eq!(table.cell_order(0, 0), Some(0));
        assert_eq!(table.cell_order(2, 2), Some(5));
        assert_eq!(table.cell_order(3, 3), None);
        assert_eq!(table.cell_order(4, 0), None);
        assert_eq!(table.cell_order(0, 4), None);

        assert_eq!(table.stage_cells(0), &[(0, 0)]);
        assert_eq!(table.stage_cells(1), &[(0, 1), (1, 0)]);
        assert_eq!(table.stage_cells(2), &[(0, 2), (2, 0)]);
        assert_eq!(table.stage_cells(3), &[(0, 3), (1, 1), (3, 0)]);
        assert_eq!(table.stage_cells(4), &[(1, 2), (2, 1)]);
        assert_eq!(table.stage_cells(5), &[(1, 3), (2, 2), (3, 1)]);
        assert_eq!(table.stage_cells(6), &[]);

        assert_eq!(table.nu(0), 1);
        assert_eq!(table.nu(1), 2);
        assert_eq!(table.nu(3), 3);
        assert_eq!(table.nu(5), 3);
        assert_eq!(table.nu(99), 0);

        assert_eq!(table.cell_expansion(2, 2), (one, y_sq_terms));
        assert_eq!(table.cell_expansion(1, 2), (a, xy_terms));

        assert_eq!(table.feng_rao_distance(&CheckMask::empty()), 1);
        let c1 = CheckMask::from_indices(6, &[0]).expect("mask");
        assert_eq!(table.feng_rao_distance(&c1), 2);
        let c2 = CheckMask::from_indices(6, &[0, 1, 2]).expect("mask");
        assert_eq!(table.feng_rao_distance(&c2), 2);
        let c3 = CheckMask::from_indices(6, &[0, 1, 2, 4]).expect("mask");
        assert_eq!(table.feng_rao_distance(&c3), 3);
        let full = CheckMask::contiguous(6).expect("full mask");
        assert_eq!(table.feng_rao_distance(&full), 4);
    }

    #[test]
    fn weakly_well_behaving_non_monotone_columns_and_absent_column_prefix() {
        let two = Elem::<F5>::from_residue(2).expect("2 in F5");
        let three = Elem::<F5>::from_residue(3).expect("3 in F5");
        let four = Elem::<F5>::from_residue(4).expect("4 in F5");

        // Column 0 has [1, 2], Column 1 has [0, 1]: strictly row-monotone, not column-monotone.
        let lower_unsorted: &[(u32, Elem<F5>)] = &[(1, four), (0, three)];
        let cells = [
            Some((1, two, &[][..])),
            Some((0, three, &[])),
            Some((2, four, lower_unsorted)),
            Some((1, two, &[])),
        ];
        let table = OrderTable::from_cells(2, 2, 3, &cells, Limits::default()).expect("wwb");
        assert_eq!(table.kind(), OrderKind::WeaklyWellBehaving);
        assert_eq!(table.stage_cells(0), &[(0, 1)]);
        assert_eq!(table.stage_cells(1), &[(0, 0), (1, 1)]);
        assert_eq!(table.stage_cells(2), &[(1, 0)]);
        // Expansion terms are canonicalized by ascending basis index.
        assert_eq!(
            table.cell_expansion(1, 0),
            (four, &[(0, three), (1, four)][..])
        );

        // Column 0 starts absent (`>= horizon`), while column 1 is defined: still row-monotone WWB.
        let absent_col_cells = [None, Some((0, two, &[][..])), None, Some((1, three, &[]))];
        let absent_col =
            OrderTable::from_cells(2, 2, 2, &absent_col_cells, Limits::default()).expect("wwb2");
        assert_eq!(absent_col.kind(), OrderKind::WeaklyWellBehaving);
        assert_eq!(absent_col.cell_order(0, 0), None);
        assert_eq!(absent_col.cell_order(0, 1), Some(0));
        assert_eq!(absent_col.feng_rao_distance(&CheckMask::empty()), 1);

        // PartialEq / Eq check across identical tables constructed via `from_csr`.
        let csr = OrderTable::from_csr(
            2,
            2,
            3,
            &[Some(1), Some(0), Some(2), Some(1)],
            &[Some(two), Some(three), Some(four), Some(two)],
            &[0, 0, 0, 2, 2],
            lower_unsorted,
            Limits::default(),
        )
        .expect("csr");
        assert_eq!(table, csr);
    }

    #[test]
    fn rejects_monotonicity_and_duplicate_row_order_violations() {
        let one = Elem::<F5>::ONE;

        // Equal orders down column 0.
        let non_strict_row = [
            Some((0, one, &[][..])),
            Some((1, one, &[])),
            Some((0, one, &[])),
            Some((2, one, &[])),
        ];
        assert!(matches!(
            OrderTable::from_cells(2, 2, 3, &non_strict_row, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Decreasing orders down column 0.
        let decreasing_row = [
            Some((1, one, &[][..])),
            Some((0, one, &[])),
            Some((0, one, &[])),
            Some((2, one, &[])),
        ];
        assert!(matches!(
            OrderTable::from_cells(2, 2, 3, &decreasing_row, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Defined cell after an absent cell in the same column violates row monotonicity.
        let defined_after_absent = [None, Some((0, one, &[][..])), Some((1, one, &[])), None];
        assert!(matches!(
            OrderTable::from_cells(2, 2, 2, &defined_after_absent, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Duplicate order within the same row breaks row-distinctness.
        let dup_in_row = [
            Some((0, one, &[][..])),
            Some((0, one, &[])),
            Some((1, one, &[])),
            Some((2, one, &[])),
        ];
        assert!(matches!(
            OrderTable::from_cells(2, 2, 3, &dup_in_row, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
    }

    #[test]
    fn rejects_missing_or_zero_witnesses_and_bad_expansions() {
        let zero = Elem::<F5>::ZERO;
        let one = Elem::<F5>::ONE;

        // Zero leading witness via `from_cells`.
        let zero_lead = [Some((0, zero, &[][..]))];
        assert!(matches!(
            OrderTable::from_cells(1, 1, 1, &zero_lead, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Missing leading witness via `from_csr`.
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                1,
                &[Some(0)],
                &[None],
                &[0, 0],
                &[],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Out-of-horizon order and bad expansion term via `from_csr`.
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                1,
                &[Some(1)],
                &[Some(one)],
                &[0, 0],
                &[],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                2,
                &[Some(1)],
                &[Some(one)],
                &[0, 1],
                &[(1, one)],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                3,
                &[Some(2)],
                &[Some(one)],
                &[0, 2],
                &[(0, one), (0, one)],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Absent cell with leading witness or expansion terms via `from_csr`.
        assert!(matches!(
            OrderTable::from_csr(
                1,
                1,
                1,
                &[None],
                &[Some(one)],
                &[0, 0],
                &[],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::from_csr(
                1,
                1,
                1,
                &[None],
                &[None],
                &[0, 1],
                &[(0, one)],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Lower term order >= cell order.
        let bad_term = [Some((1, one, &[(1_u32, one)][..]))];
        assert!(matches!(
            OrderTable::from_cells(1, 1, 2, &bad_term, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Duplicate basis index in lower terms.
        let dup_term = [Some((2, one, &[(0_u32, one), (0_u32, one)][..]))];
        assert!(matches!(
            OrderTable::from_cells(1, 1, 3, &dup_term, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Order >= syndrome_horizon.
        let out_of_horizon = [Some((2, one, &[][..]))];
        assert!(matches!(
            OrderTable::from_cells(1, 1, 2, &out_of_horizon, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
    }

    #[test]
    fn validates_csr_headers_and_lengths() {
        let one = Elem::<F5>::ONE;

        // Invalid dimensions and slice lengths.
        assert!(matches!(
            OrderTable::<F5>::from_cells(0, 1, 1, &[], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_cells(1, 0, 1, &[], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_cells(1, 1, 0, &[], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_cells(2, 2, 4, &[None], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(1, 1, 1, &[], &[Some(one)], &[0, 0], &[], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(1, 1, 1, &[Some(0)], &[], &[0, 0], &[], Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                1,
                &[Some(0)],
                &[Some(one)],
                &[0],
                &[],
                Limits::default()
            ),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Malformed expansion_offsets: non-zero start, decreasing, terminal mismatch.
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                1,
                &[Some(0)],
                &[Some(one)],
                &[1, 1],
                &[],
                Limits::default()
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                2,
                2,
                &[Some(0), Some(1)],
                &[Some(one), Some(one)],
                &[0, 1, 0],
                &[],
                Limits::default()
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                1,
                1,
                &[Some(0)],
                &[Some(one)],
                &[0, 1],
                &[],
                Limits::default()
            ),
            Err(Error::InvalidOrderTable { .. })
        ));
    }

    #[test]
    fn validates_stage_csr_consistency() {
        let one = Elem::<F5>::ONE;

        // Valid `from_validated_csr` and `from_validated_csr_with_stages` (unsorted stage slice).
        let table = OrderTable::from_validated_csr(
            2,
            2,
            3,
            &[Some(0), Some(1), Some(1), Some(2)],
            &[Some(one), Some(one), Some(one), Some(one)],
            vec![0, 0, 0, 0, 1],
            vec![(0, one)],
            Limits::default(),
        )
        .expect("validated csr");
        let staged = OrderTable::from_validated_csr_with_stages(
            2,
            2,
            3,
            &[Some(0), Some(1), Some(1), Some(2)],
            &[Some(one), Some(one), Some(one), Some(one)],
            vec![0, 0, 0, 0, 1],
            vec![(0, one)],
            vec![0, 1, 3, 4],
            vec![(0, 0), (1, 0), (0, 1), (1, 1)],
            Limits::default(),
        )
        .expect("validated csr with stages");
        assert_eq!(table, staged);

        // Malformed stage CSR checks.
        let base_orders = [Some(0), Some(1), Some(1), Some(2)];
        let base_leads = [Some(one); 4];
        let bad_stage_cases = [
            (vec![0, 1, 4], vec![(0, 0), (0, 1), (1, 0), (1, 1)]),
            (vec![1, 1, 3, 4], vec![(0, 0), (0, 1), (1, 0), (1, 1)]),
            (vec![0, 2, 1, 4], vec![(0, 0), (0, 1), (1, 0), (1, 1)]),
            (vec![0, 1, 3, 3], vec![(0, 0), (0, 1), (1, 0), (1, 1)]),
            (vec![0, 1, 2, 3], vec![(0, 0), (0, 1), (1, 1)]),
            (vec![0, 1, 3, 4], vec![(0, 0), (2, 0), (1, 0), (1, 1)]),
            (vec![0, 2, 3, 4], vec![(0, 0), (0, 1), (1, 0), (1, 1)]),
            (vec![0, 1, 3, 4], vec![(0, 0), (0, 1), (0, 1), (1, 1)]),
        ];
        for (stage_offsets, stage_cells) in bad_stage_cases {
            assert!(matches!(
                OrderTable::from_validated_csr_with_stages(
                    2,
                    2,
                    3,
                    &base_orders,
                    &base_leads,
                    vec![0, 0, 0, 0, 0],
                    vec![],
                    stage_offsets,
                    stage_cells,
                    Limits::default(),
                ),
                Err(Error::InvalidOrderTable { .. })
            ));
        }

        // Duplicate order within row caught during stage CSR validation.
        assert!(matches!(
            OrderTable::from_validated_csr_with_stages(
                1,
                2,
                2,
                &[Some(0), Some(0)],
                &[Some(one), Some(one)],
                vec![0, 0, 0],
                vec![],
                vec![0, 2, 2],
                vec![(0, 0), (0, 1)],
                Limits::default(),
            ),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Well-behaving table with absent rightmost column and GF(2^8) witness.
        let g_one = Elem::<Gf8>::ONE;
        let g_alpha = Elem::<Gf8>::from_raw(0x02);
        let wb_right_absent = OrderTable::from_cells(
            2,
            2,
            3,
            &[
                Some((0, g_one, &[][..])),
                None,
                Some((1, g_alpha, &[(0, g_one)])),
                None,
            ],
            Limits::default(),
        )
        .expect("wb with absent right col");
        assert_eq!(wb_right_absent.kind(), OrderKind::WellBehaving);
        assert_eq!(wb_right_absent.cell_order(1, 0), Some(1));
        assert_eq!(wb_right_absent.cell_order(0, 1), None);
        assert_eq!(wb_right_absent.nu(2), 0);
        assert_eq!(
            wb_right_absent.feng_rao_distance(&CheckMask::from_indices(3, &[0, 1]).expect("m")),
            0
        );
    }

    #[test]
    fn enforces_limits_and_overflow_guards() {
        let one = Elem::<F5>::ONE;
        let cells = [
            Some((0, one, &[][..])),
            Some((1, one, &[])),
            Some((1, one, &[(0, one)])),
            Some((2, one, &[])),
        ];

        assert!(matches!(
            OrderTable::from_cells(2, 2, 3, &cells, Limits::default().with_max_horizon(2)),
            Err(Error::ResourceLimit {
                resource: "horizon",
                required: 3,
                limit: 2,
            })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                3,
                1,
                1,
                &[],
                &[],
                &[],
                &[],
                Limits::default().with_max_horizon(2)
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                required: 3,
                limit: 2,
            })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(
                1,
                3,
                1,
                &[],
                &[],
                &[],
                &[],
                Limits::default().with_max_horizon(2)
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                required: 3,
                limit: 2,
            })
        ));

        assert!(matches!(
            OrderTable::from_cells(2, 2, 3, &cells, Limits::default().with_max_relations(4)),
            Err(Error::ResourceLimit {
                resource: "relations",
                required: 5,
                limit: 4,
            })
        ));

        let min_bytes = 4 * size_of::<u32>()
            + 4 * size_of::<Elem<F5>>()
            + 4 * size_of::<usize>()
            + 4 * size_of::<(u32, u32)>()
            + 5 * size_of::<usize>()
            + size_of::<(u32, Elem<F5>)>();
        assert!(matches!(
            OrderTable::from_cells(
                2,
                2,
                3,
                &cells,
                Limits::default().with_max_workspace_bytes(min_bytes - 1),
            ),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));

        // Geometry overflow checks (usize multiplication and u32 bounds).
        let huge = Limits::new(usize::MAX, usize::MAX, usize::MAX);
        assert!(matches!(
            OrderTable::<F5>::from_csr(usize::MAX, 2, 1, &[], &[], &[], &[], huge),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr((u32::MAX as usize) + 1, 1, 1, &[], &[], &[], &[], huge),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            OrderTable::<F5>::from_csr(1 << 32, 1 << 32, 1, &[], &[], &[], &[], huge),
            Err(Error::GeometryOverflow { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "OrderTable::cell_expansion out of bounds")]
    fn cell_expansion_panics_out_of_bounds() {
        let one = Elem::<F5>::ONE;
        let table = OrderTable::from_cells(1, 1, 1, &[Some((0, one, &[][..]))], Limits::default())
            .expect("valid");
        let _ = table.cell_expansion(1, 0);
    }

    #[test]
    #[should_panic(expected = "OrderTable::cell_expansion called on absent cell")]
    fn cell_expansion_panics_on_absent_cell() {
        let one = Elem::<F5>::ONE;
        let table =
            OrderTable::from_cells(1, 2, 1, &[Some((0, one, &[][..])), None], Limits::default())
                .expect("valid");
        let _ = table.cell_expansion(0, 1);
    }

    #[test]
    fn from_semigroup_matches_apery_and_general_csr() {
        use crate::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

        type F13 = FiniteField<13, 1, Residue>;

        // <2, 3> over GF(4): psi_1^2 = x^3 + c * x
        let sg = NumericalSemigroup::new(&[2, 3], 6, Limits::default()).expect("sg");
        let c = Elem::<Gf4>::from_raw(2);
        let rels = AperyRelations::new(
            &sg,
            &[(
                1,
                1,
                &[
                    AperyTerm::new(0, 3, Elem::<Gf4>::ONE),
                    AperyTerm::new(0, 1, c),
                ],
            )],
            Limits::default(),
        )
        .expect("apery");
        let alg_apery =
            SemigroupAlgebra::from_apery(sg.clone(), rels, Limits::default()).expect("apery");
        let alg_csr = alg_apery
            .to_general_algebra(Limits::default())
            .expect("general csr");

        let tbl_apery =
            OrderTable::from_semigroup(&alg_apery, Limits::default()).expect("from apery");
        let tbl_csr =
            OrderTable::from_semigroup(&alg_csr, Limits::default()).expect("from general csr");
        assert_eq!(tbl_apery, tbl_csr);
        assert_eq!(tbl_apery.kind(), OrderKind::WellBehaving);
        assert_eq!(tbl_apery.row_count(), 6);
        assert_eq!(tbl_apery.col_count(), 6);
        assert_eq!(tbl_apery.syndrome_horizon(), 6);

        // nongaps: [0, 2, 3, 4, 5, 6] => index 2 (val 3) * index 2 (val 3) -> index 5 (val 6) + c * x (index 1, val 2)
        assert_eq!(tbl_apery.cell_order(2, 2), Some(5));
        assert_eq!(
            tbl_apery.cell_expansion(2, 2),
            (Elem::<Gf4>::ONE, &[(1_u32, c)][..])
        );
        for u in 0..tbl_apery.syndrome_horizon() {
            assert_eq!(tbl_apery.nu(u), sg.nu(sg.nongap(u)));
        }

        // Restricted shape check and over-horizon rejection.
        let sub = OrderTable::from_semigroup_with_shape(&alg_apery, 3, 3, 5, Limits::default())
            .expect("sub");
        assert_eq!(sub.cell_order(2, 2), None); // order 5 >= horizon 5
        assert!(matches!(
            OrderTable::from_semigroup_with_shape(&alg_apery, 7, 3, 5, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Prime-field <3, 4> over GF(13): x = phi_1 (3), psi_1 = y (4), psi_2 = 5*y^2 (8) on y^3 = x^4 + 2x.
        let sg34 = NumericalSemigroup::new(&[3, 4], 7, Limits::default()).expect("sg34");
        let e5 = Elem::<F13>::from_residue(5).expect("f13");
        let e8 = Elem::<F13>::from_residue(8).expect("f13");
        let e10 = Elem::<F13>::from_residue(10).expect("f13");
        let e11 = Elem::<F13>::from_residue(11).expect("f13");
        let e12 = Elem::<F13>::from_residue(12).expect("f13");
        let rels34 = AperyRelations::new(
            &sg34,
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
        let alg34 = SemigroupAlgebra::from_apery(sg34, rels34, Limits::default()).expect("alg34");
        let tbl34 = OrderTable::from_semigroup(&alg34, Limits::default()).expect("tbl34");
        assert_eq!(tbl34.kind(), OrderKind::WellBehaving);
    }

    #[test]
    fn from_quotient_handles_1d_curve_and_rejects_field_wraparound() {
        use crate::quotient::{AffineQuotient, GroebnerBasis};
        use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

        type F2 = FiniteField<2, 1>;

        // 1D field equations over GF(5): prefix rows/cols <= 2 stay strictly below x^5 wrap.
        let aq1 =
            AffineQuotient::<F5, 1>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("aq1");
        let tbl1 = OrderTable::from_quotient_with_shape(&aq1, 3, 3, 5, Limits::default())
            .expect("1d prefix");
        assert_eq!(tbl1.kind(), OrderKind::WellBehaving);
        assert_eq!(tbl1.cell_order(2, 2), Some(4));

        // Full GF(5) table wraps x^3 * x^2 -> x (index 1), violating row monotonicity.
        assert!(matches!(
            OrderTable::from_quotient(&aq1, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));

        // Zero-dimensional ideal with Weighted(2, 3) curve rel y^2 - x^3 - 1 = 0, x^4 - 1 = 0:
        // Restricted prefix has a well-behaving/monotone frontier cell y * y = x^3 + 1.
        let four = Elem::<F5>::from_residue(4).expect("f5");
        let x3_y2 = SparsePolynomial::<F5, 2>::from_terms(vec![
            Term {
                exponents: MultiIndex::new([0, 2]),
                coefficient: Elem::<F5>::ONE,
            },
            Term {
                exponents: MultiIndex::new([3, 0]),
                coefficient: four,
            },
            Term {
                exponents: MultiIndex::new([0, 0]),
                coefficient: four,
            },
        ]);
        let x4 = SparsePolynomial::<F5, 2>::from_terms(vec![
            Term {
                exponents: MultiIndex::new([4, 0]),
                coefficient: Elem::<F5>::ONE,
            },
            Term {
                exponents: MultiIndex::new([0, 0]),
                coefficient: four,
            },
        ]);
        let gb = GroebnerBasis::from_generators(
            MonomialOrder::Weighted([2, 3]),
            &[x3_y2, x4],
            Limits::default(),
        )
        .expect("gb");
        let aq_curve = AffineQuotient::from_groebner(gb, Limits::default()).expect("aq_curve");
        // Basis indices sorted by weight (2,3):
        // 0:(0,0)[0], 1:(1,0)[2], 2:(0,1)[3], 3:(2,0)[4], 4:(1,1)[5], 5:(3,0)[6], 6:(2,1)[7], 7:(3,1)[9]
        // 3x3 prefix uses [1, x, y] x [1, x, y]: max sum is y^2 -> x^3+1 (order 5, lower term 0), monotone!
        let tbl_curve = OrderTable::from_quotient_with_shape(&aq_curve, 3, 3, 6, Limits::default())
            .expect("curve prefix");
        assert_eq!(tbl_curve.kind(), OrderKind::WellBehaving);
        assert_eq!(tbl_curve.cell_order(2, 2), Some(5));
        assert_eq!(
            tbl_curve.cell_expansion(2, 2),
            (Elem::<F5>::ONE, &[(0_u32, Elem::<F5>::ONE)][..])
        );

        // Over-size check and bivariate GF(2)^2 wraparound rejection.
        assert!(matches!(
            OrderTable::from_quotient_with_shape(&aq1, 6, 1, 1, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
        let aq2 =
            AffineQuotient::<F2, 2>::field_equations(MonomialOrder::GradedLex, Limits::default())
                .expect("aq2");
        assert!(matches!(
            OrderTable::from_quotient(&aq2, Limits::default()),
            Err(Error::InvalidOrderTable { .. })
        ));
    }

    #[test]
    fn rectangular_semigroup_and_quotient_tables_match_bruteforce_cells() {
        use crate::quotient::AffineQuotient;
        use crate::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
        use poly_ring::poly::MonomialOrder;

        type F13 = FiniteField<13, 1, Residue>;

        let limits = Limits::default();
        let sg = NumericalSemigroup::new(&[3, 4], 10, limits).expect("sg");
        let e5 = Elem::<F13>::from_residue(5).expect("5");
        let e8 = Elem::<F13>::from_residue(8).expect("8");
        let e10 = Elem::<F13>::from_residue(10).expect("10");
        let e11 = Elem::<F13>::from_residue(11).expect("11");
        let e12 = Elem::<F13>::from_residue(12).expect("12");
        let rels = AperyRelations::new(
            &sg,
            &[
                (1, 1, &[AperyTerm::new(2, 0, e8)]),
                (1, 2, &[AperyTerm::new(0, 4, e5), AperyTerm::new(0, 1, e10)]),
                (
                    2,
                    2,
                    &[AperyTerm::new(1, 4, e12), AperyTerm::new(1, 1, e11)],
                ),
            ],
            limits,
        )
        .expect("rels");
        let alg = SemigroupAlgebra::from_apery(sg.clone(), rels, limits).expect("alg");

        for (rows, cols, horizon) in [(3, 6, 10), (6, 3, 10), (5, 5, 8), (7, 4, 9), (4, 7, 9)] {
            type OwnedCell = (usize, Elem<F13>, Vec<(u32, Elem<F13>)>);
            let got = OrderTable::from_semigroup_with_shape(&alg, rows, cols, horizon, limits)
                .expect("ot");
            let mut owned_terms: Vec<Option<OwnedCell>> = Vec::new();
            for i in 0..rows {
                for j in 0..cols {
                    let sum = sg.nongap(i) + sg.nongap(j);
                    if let Some(target_idx) = sg.index_of(sum)
                        && target_idx < horizon
                    {
                        let prod = alg.multiply_basis(i, j).expect("mul");
                        let mut lead = Elem::<F13>::ZERO;
                        let mut lower = Vec::new();
                        for (idx, coeff) in prod {
                            if idx == target_idx {
                                lead = coeff;
                            } else if !coeff.is_zero() {
                                lower.push((u32::try_from(idx).expect("u32"), coeff));
                            }
                        }
                        owned_terms.push(Some((target_idx, lead, lower)));
                    } else {
                        owned_terms.push(None);
                    }
                }
            }
            let cells: Vec<Option<TestCell<'_, F13>>> = owned_terms
                .iter()
                .map(|opt| opt.as_ref().map(|(u, l, t)| (*u, *l, t.as_slice())))
                .collect();
            let expected =
                OrderTable::from_cells(rows, cols, horizon, &cells, limits).expect("brute");
            assert_eq!(got, expected);
        }

        // Rectangular quotient table differential check (including mirror symmetry).
        let aq =
            AffineQuotient::<F5, 1>::field_equations(MonomialOrder::GradedLex, limits).expect("aq");
        for (rows, cols, horizon) in [(2, 4, 5), (4, 2, 5), (3, 3, 5)] {
            let got =
                OrderTable::from_quotient_with_shape(&aq, rows, cols, horizon, limits).expect("qt");
            let mut cells = Vec::new();
            for i in 0..rows {
                for j in 0..cols {
                    let sum = aq
                        .grid()
                        .monomial(i)
                        .checked_add(aq.grid().monomial(j))
                        .expect("sum");
                    if let Some(crate::quotient::Reduction::Monomial(idx, coeff)) =
                        aq.try_reduce_exponent(&sum)
                        && (idx as usize) < horizon
                    {
                        cells.push(Some((idx as usize, coeff, &[][..])));
                    } else {
                        cells.push(None);
                    }
                }
            }
            let expected =
                OrderTable::from_cells(rows, cols, horizon, &cells, limits).expect("brute q");
            assert_eq!(got, expected);
        }
    }
}
