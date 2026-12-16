//! Zero-dimensional Gröbner basis order conversion via FGLM, backed by `gfm::dense`.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem::size_of;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple, SolveScratch};
use poly_ring::poly::{MonomialOrder, MultiIndex, Term};

use super::grid::{try_push_fallible, validate_order};
use super::groebner::{GroebnerBasis, OrderedPoly, divides};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec};
use crate::params::Limits;

#[derive(Clone, Copy)]
struct TargetOrdKey<const R: usize> {
    exp: MultiIndex<R>,
    order: MonomialOrder<R>,
}

impl<const R: usize> PartialEq for TargetOrdKey<R> {
    fn eq(&self, other: &Self) -> bool {
        self.exp == other.exp
    }
}

impl<const R: usize> Eq for TargetOrdKey<R> {}

impl<const R: usize> PartialOrd for TargetOrdKey<R> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const R: usize> Ord for TargetOrdKey<R> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.order.compare(&self.exp, &other.exp)
    }
}

enum MulStep<F: FieldBuffer> {
    Basis(usize),
    Sparse(Vec<(usize, Elem<F>)>),
}

/// Convert a zero-dimensional reduced [`GroebnerBasis`] from its source [`MonomialOrder`]
/// to `target_order` using the FGLM algorithm over `gfm::dense::{Matrix, Ple}`.
///
/// # Errors
///
/// Returns [`Error::InvalidOrder`] if `target_order` is [`MonomialOrder::Weighted`] with
/// any zero weight, [`Error::NotZeroDimensional`] if `basis` is not zero-dimensional,
/// [`Error::ResourceLimit`] if `limits` are exceeded, [`Error::GeometryOverflow`] on
/// arithmetic or matrix capacity overflow, or [`Error::ReserveFailed`] on OOM.
pub fn fglm_convert<F: FieldBuffer, const R: usize>(
    basis: &GroebnerBasis<F, R>,
    target_order: MonomialOrder<R>,
    limits: Limits,
) -> Result<GroebnerBasis<F, R>, Error> {
    validate_order(&target_order)?;
    if !basis.is_zero_dimensional() {
        return Err(Error::NotZeroDimensional);
    }

    if basis.is_unit() {
        let unit = OrderedPoly {
            terms: vec![Term {
                exponents: MultiIndex::new([0; R]),
                coefficient: Elem::<F>::ONE,
            }],
        };
        return GroebnerBasis::from_final_ordered(target_order, &[unit], limits);
    }

    if R == 0 || *basis.order() == target_order {
        let ordered = basis.to_ordered_basis()?;
        return GroebnerBasis::from_final_ordered(target_order, &ordered, limits);
    }

    let src_std = basis.standard_monomials(limits)?;
    let dim = src_std.len();
    debug_assert!(dim >= 1);

    let mat_elems = checked_mul(dim, dim, "fglm matrix elements")?;
    let mat_bytes = checked_mul(mat_elems, F::BYTES, "fglm matrix bytes")?;
    limits.check_workspace_bytes(mat_bytes)?;

    let ordered_src = basis.to_ordered_basis()?;
    let mul_tables = build_mul_tables::<F, R>(basis, &ordered_src, &src_std, limits)?;

    let mut queue: BTreeMap<TargetOrdKey<R>, Option<(usize, usize)>> = BTreeMap::new();
    queue.insert(
        TargetOrdKey {
            exp: MultiIndex::new([0; R]),
            order: target_order,
        },
        None,
    );

    let mut target_staircase: Vec<MultiIndex<R>> = try_reserve_vec(dim, "fglm staircase")?;
    let mut staircase_vecs: Vec<Vec<Elem<F>>> = try_reserve_vec(dim, "fglm staircase vectors")?;
    let mut target_lms: Vec<MultiIndex<R>> = Vec::new();
    let mut target_ordered: Vec<OrderedPoly<F, R>> = Vec::new();

    let mut rhs = alloc_fglm_matrix(dim, 1, "fglm rhs vector")?;
    let mut ple: Option<Ple<F>> = None;
    let mut sol = alloc_fglm_matrix(1, 1, "fglm solution vector")?;
    let mut scratch = SolveScratch::<F>::new();
    let mut scratch_vec = try_reserve_vec(dim, "fglm reduction vector")?;
    scratch_vec.resize(dim, Elem::<F>::ZERO);

    while let Some((key, origin)) = queue.pop_first() {
        let u = key.exp;
        if target_lms.iter().any(|lm| divides(lm, &u)) {
            continue;
        }
        compute_normal_form_vec(origin, &mul_tables, &staircase_vecs, &mut scratch_vec);

        let is_independent = match &ple {
            None => true,
            Some(ple_ref) => {
                for (row, &val) in scratch_vec.iter().enumerate() {
                    rhs.set(row, 0, val);
                }
                if staircase_vecs.len() == dim {
                    ple_ref
                        .solve_into(&rhs, &mut sol, &mut scratch)
                        .map_err(|_| Error::InvalidRelation {
                            reason: "fglm full-rank matrix unexpectedly inconsistent",
                        })?;
                    false
                } else {
                    ple_ref.solve_into(&rhs, &mut sol, &mut scratch).is_err()
                }
            }
        };

        if is_independent {
            let s_idx = target_staircase.len();
            target_staircase.push(u);
            let mut copy = try_reserve_vec(dim, "fglm basis vector")?;
            copy.extend_from_slice(&scratch_vec);
            staircase_vecs.push(copy);

            let (next_ple, next_sol) = decompose_staircase(dim, &staircase_vecs)?;
            ple = Some(next_ple);
            sol = next_sol;
            enqueue_successors(u, s_idx, target_order, &target_lms, &mut queue)?;
        } else {
            let relation = build_relation_poly(u, &target_staircase, &sol)?;
            try_push_fallible(&mut target_lms, u, "fglm leading monomials")?;
            try_push_fallible(&mut target_ordered, relation, "fglm target basis")?;
        }
    }

    GroebnerBasis::from_final_ordered(target_order, &target_ordered, limits)
}

fn alloc_fglm_matrix<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    resource: &'static str,
) -> Result<Matrix<F>, Error> {
    Matrix::<F>::zeros(rows, cols).map_err(|_| Error::GeometryOverflow { resource })
}
fn decompose_staircase<F: FieldBuffer>(
    dim: usize,
    staircase_vecs: &[Vec<Elem<F>>],
) -> Result<(Ple<F>, Matrix<F>), Error> {
    let cols = staircase_vecs.len();
    let mut mat = alloc_fglm_matrix(dim, cols, "fglm basis matrix")?;
    for (col, vec_col) in staircase_vecs.iter().enumerate() {
        for (row, &val) in vec_col.iter().enumerate() {
            mat.set(row, col, val);
        }
    }
    let sol = alloc_fglm_matrix(cols, 1, "fglm solution vector")?;
    Ok((Ple::decompose(mat), sol))
}

fn build_relation_poly<F: FieldBuffer, const R: usize>(
    leading: MultiIndex<R>,
    staircase: &[MultiIndex<R>],
    sol: &Matrix<F>,
) -> Result<OrderedPoly<F, R>, Error> {
    let mut terms = Vec::new();
    try_push_fallible(
        &mut terms,
        Term {
            exponents: leading,
            coefficient: Elem::<F>::ONE,
        },
        "fglm polynomial terms",
    )?;
    for j in (0..staircase.len()).rev() {
        let coeff = sol.get(j, 0);
        if !coeff.is_zero() {
            try_push_fallible(
                &mut terms,
                Term {
                    exponents: staircase[j],
                    coefficient: coeff.neg(),
                },
                "fglm polynomial terms",
            )?;
        }
    }
    Ok(OrderedPoly { terms })
}

fn build_mul_tables<F: FieldBuffer, const R: usize>(
    basis: &GroebnerBasis<F, R>,
    ordered_src: &[OrderedPoly<F, R>],
    src_std: &[MultiIndex<R>],
    limits: Limits,
) -> Result<Vec<Vec<MulStep<F>>>, Error> {
    let dim = src_std.len();
    let src_order = basis.order();
    let mut tables = try_reserve_vec(R, "fglm multiplication tables")?;
    let mut total_sparse_terms = 0_usize;

    for axis in 0..R {
        let mut table = try_reserve_vec(dim, "fglm variable table")?;
        let mut unit_step = [0_usize; R];
        unit_step[axis] = 1;
        let step_exp = MultiIndex::new(unit_step);

        for m in src_std {
            let shifted = m.checked_add(&step_exp).ok_or(Error::GeometryOverflow {
                resource: "fglm shifted exponent",
            })?;
            if let Ok(idx) = src_std.binary_search_by(|probe| src_order.compare(probe, &shifted)) {
                table.push(MulStep::Basis(idx));
            } else {
                let rem = basis.reduce_monomial_with_ordered(&shifted, ordered_src)?;
                let mut sparse = try_reserve_vec(rem.terms.len(), "fglm sparse multiplication")?;
                for term in &rem.terms {
                    let idx = src_std
                        .binary_search_by(|probe| src_order.compare(probe, &term.exponents))
                        .map_err(|_| Error::InvalidRelation {
                            reason: "normal form contains non-standard monomial",
                        })?;
                    sparse.push((idx, term.coefficient));
                }
                total_sparse_terms =
                    checked_add(total_sparse_terms, sparse.len(), "fglm mul table terms")?;
                limits.check_relations(total_sparse_terms)?;
                table.push(MulStep::Sparse(sparse));
            }
        }
        tables.push(table);
    }

    let table_bytes = checked_mul(
        total_sparse_terms,
        size_of::<(usize, Elem<F>)>(),
        "fglm table bytes",
    )?;
    limits.check_workspace_bytes(table_bytes)?;
    Ok(tables)
}

fn compute_normal_form_vec<F: FieldBuffer>(
    origin: Option<(usize, usize)>,
    mul_tables: &[Vec<MulStep<F>>],
    staircase_vecs: &[Vec<Elem<F>>],
    out: &mut [Elem<F>],
) {
    out.fill(Elem::<F>::ZERO);
    let Some((s_idx, axis)) = origin else {
        // `[0; R]` is always index 0 in any downward-closed sorted standard monomial list.
        out[0] = Elem::<F>::ONE;
        return;
    };
    let parent = &staircase_vecs[s_idx];
    let table = &mul_tables[axis];
    for (col, &coeff) in parent.iter().enumerate() {
        if coeff.is_zero() {
            continue;
        }
        match &table[col] {
            MulStep::Basis(target) => {
                out[*target] = out[*target].add(coeff);
            }
            MulStep::Sparse(terms) => {
                for &(target, factor) in terms {
                    out[target] = out[target].add(coeff.mul(factor));
                }
            }
        }
    }
}

fn enqueue_successors<const R: usize>(
    u: MultiIndex<R>,
    s_idx: usize,
    order: MonomialOrder<R>,
    target_lms: &[MultiIndex<R>],
    queue: &mut BTreeMap<TargetOrdKey<R>, Option<(usize, usize)>>,
) -> Result<(), Error> {
    for axis in 0..R {
        let mut step = [0_usize; R];
        step[axis] = 1;
        let next = u
            .checked_add(&MultiIndex::new(step))
            .ok_or(Error::GeometryOverflow {
                resource: "fglm successor exponent",
            })?;
        if target_lms.iter().any(|lm| divides(lm, &next)) {
            continue;
        }
        let key = TargetOrdKey { exp: next, order };
        queue.entry(key).or_insert(Some((s_idx, axis)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinPoly};
    use fgf::{Elem, FiniteField};
    use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

    use super::fglm_convert;
    use crate::error::Error;
    use crate::params::Limits;
    use crate::quotient::groebner::GroebnerBasis;

    type F7 = FiniteField<7, 1>;
    type Gf4 = FiniteField<2, 2, BinPoly<7>>;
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
    fn fglm_lex_gradedlex_weighted_roundtrip_matches_direct_buchberger() {
        // I = <x^2 + y^2 - 1, x*y - 2> over F_7 (4-dimensional quotient).
        let g0 = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 2], f7(1)), ([0, 0], f7(6))]);
        let g1 = poly::<F7, 2>(&[([1, 1], f7(1)), ([0, 0], f7(5))]);
        let limits = Limits::default();

        let gb_grlex = GroebnerBasis::from_generators(
            MonomialOrder::GradedLex,
            &[g0.clone(), g1.clone()],
            limits,
        )
        .expect("grlex");

        // Convert GradedLex -> Lex and compare against direct Buchberger in Lex.
        let gb_lex_fglm = fglm_convert(&gb_grlex, MonomialOrder::Lex, limits).expect("fglm lex");
        let gb_lex_direct =
            GroebnerBasis::from_generators(MonomialOrder::Lex, &[g0.clone(), g1.clone()], limits)
                .expect("direct lex");
        assert_eq!(gb_lex_fglm, gb_lex_direct);

        // Convert Lex -> Weighted([2, 3]) and compare against direct Buchberger.
        let weighted_order = MonomialOrder::Weighted([2, 3]);
        let gb_w_fglm = fglm_convert(&gb_lex_fglm, weighted_order, limits).expect("fglm weighted");
        let gb_w_direct =
            GroebnerBasis::from_generators(weighted_order, &[g0, g1], limits).expect("direct w");
        assert_eq!(gb_w_fglm, gb_w_direct);

        // Convert Weighted([2, 3]) -> GradedLex round-trip.
        let gb_back =
            fglm_convert(&gb_w_fglm, MonomialOrder::GradedLex, limits).expect("roundtrip");
        assert_eq!(gb_back, gb_grlex);
    }

    #[test]
    fn fglm_3d_binary_extension_conversion() {
        // Twisted 3D ideal over GF(4):
        // x^2 + y + z = 0, y^2 + alpha*z + 1 = 0, z^3 + x + alpha = 0 (zero-dim of dim 12).
        let one = Elem::<Gf4>::ONE;
        let alpha = Elem::<Gf4>::from_raw(2);
        let p0 = poly::<Gf4, 3>(&[([2, 0, 0], one), ([0, 1, 0], one), ([0, 0, 1], one)]);
        let p1 = poly::<Gf4, 3>(&[([0, 2, 0], one), ([0, 0, 1], alpha), ([0, 0, 0], one)]);
        let p2 = poly::<Gf4, 3>(&[([0, 0, 3], one), ([1, 0, 0], one), ([0, 0, 0], alpha)]);
        let limits = Limits::default();

        let gb_grlex = GroebnerBasis::from_generators(
            MonomialOrder::GradedLex,
            &[p0.clone(), p1.clone(), p2.clone()],
            limits,
        )
        .expect("3d grlex");
        let gb_lex = fglm_convert(&gb_grlex, MonomialOrder::Lex, limits).expect("3d lex");
        let gb_lex_direct =
            GroebnerBasis::from_generators(MonomialOrder::Lex, &[p0, p1, p2], limits)
                .expect("3d direct lex");
        assert_eq!(gb_lex, gb_lex_direct);

        let gb_w = fglm_convert(&gb_lex, MonomialOrder::Weighted([3, 2, 1]), limits).expect("3d w");
        let gb_back = fglm_convert(&gb_w, MonomialOrder::GradedLex, limits).expect("3d roundtrip");
        assert_eq!(gb_back, gb_grlex);
    }

    #[test]
    fn fglm_rejects_non_zero_dim_zero_weight_and_small_limits() {
        let curve = poly::<F7, 2>(&[([2, 0], f7(1)), ([0, 1], f7(6))]);
        let gb_inf =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[curve], Limits::default())
                .expect("inf");
        assert!(matches!(
            fglm_convert(&gb_inf, MonomialOrder::Lex, Limits::default()),
            Err(Error::NotZeroDimensional)
        ));

        let g0 = poly::<Gf256, 2>(&[([2, 0], Elem::ONE), ([0, 0], Elem::ONE)]);
        let g1 = poly::<Gf256, 2>(&[([0, 2], Elem::ONE), ([0, 0], Elem::ONE)]);
        let gb_fin =
            GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0, g1], Limits::default())
                .expect("fin");
        assert!(matches!(
            fglm_convert(&gb_fin, MonomialOrder::Weighted([0, 1]), Limits::default()),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            fglm_convert(
                &gb_fin,
                MonomialOrder::Lex,
                Limits::default().with_max_horizon(3)
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));
        assert!(matches!(
            fglm_convert(
                &gb_fin,
                MonomialOrder::Lex,
                Limits::default().with_max_workspace_bytes(4)
            ),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));
    }

    #[test]
    fn fglm_unit_ideal_stays_unit() {
        let one = poly::<F7, 2>(&[([0, 0], f7(1))]);
        let gb_unit =
            GroebnerBasis::from_reduced(MonomialOrder::GradedLex, &[one], Limits::default())
                .expect("unit");
        let converted =
            fglm_convert(&gb_unit, MonomialOrder::Lex, Limits::default()).expect("conv");
        assert!(converted.is_unit());
        assert_eq!(converted.order(), &MonomialOrder::Lex);

        // Same order and zero-variable conversion.
        let same =
            fglm_convert(&gb_unit, MonomialOrder::GradedLex, Limits::default()).expect("same");
        assert_eq!(same, gb_unit);

        let gb_0 =
            GroebnerBasis::<F7, 0>::from_generators(MonomialOrder::Lex, &[], Limits::default())
                .expect("0var");
        let conv_0 =
            fglm_convert(&gb_0, MonomialOrder::GradedLex, Limits::default()).expect("conv0");
        assert!(conv_0.is_empty());
        assert_eq!(conv_0.order(), &MonomialOrder::GradedLex);
    }

    #[test]
    fn fglm_dim16_gf256_converts_between_weighted_and_lex() {
        // I = <x^4 + a*y + 1, y^4 + x + a^2> over GF(256) (dim = 16).
        let one = Elem::<Gf256>::ONE;
        let a = Elem::<Gf256>::from_raw(2);
        let a2 = a.mul(a);
        let p0 = poly::<Gf256, 2>(&[([4, 0], one), ([0, 1], a), ([0, 0], one)]);
        let p1 = poly::<Gf256, 2>(&[([0, 4], one), ([1, 0], one), ([0, 0], a2)]);
        let limits = Limits::default();

        let gb_w = GroebnerBasis::from_generators(
            MonomialOrder::Weighted([2, 3]),
            &[p0.clone(), p1.clone()],
            limits,
        )
        .expect("w");
        let gb_lex = fglm_convert(&gb_w, MonomialOrder::Lex, limits).expect("lex");
        let gb_lex_direct =
            GroebnerBasis::from_generators(MonomialOrder::Lex, &[p0, p1], limits).expect("direct");
        assert_eq!(gb_lex, gb_lex_direct);
        assert_eq!(gb_lex.standard_monomials(limits).expect("std").len(), 16);
    }
}
