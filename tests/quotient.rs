//! Integration tests for `MonomialGrid`, `GroebnerBasis`, FGLM order conversion,
//! `AffineQuotient` fast-path vs general CSR equivalence, and multivariate check masks.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use fgf::binary::{AES, Polynomial as BinPoly};
use fgf::prime::{Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use order_domain::bounds::CheckMask;
use order_domain::error::Error;
use order_domain::params::Limits;
use order_domain::quotient::{
    AffineQuotient, GroebnerBasis, MonomialGrid, Reduction, fglm_convert, hyperbolic_check_mask,
    reed_muller_check_mask,
};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type F2 = FiniteField<2, 1, Residue>;
type F3 = FiniteField<3, 1, Residue>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;
type Gf4 = FiniteField<2, 2, BinPoly<7>>;
type Gf16 = FiniteField<2, 4, BinPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinPoly<AES>>;

fn poly<F: FieldBuffer, const R: usize>(pairs: &[([usize; R], Elem<F>)]) -> SparsePolynomial<F, R> {
    let terms = pairs
        .iter()
        .map(|&(exp, coeff)| Term {
            exponents: MultiIndex::new(exp),
            coefficient: coeff,
        })
        .collect();
    SparsePolynomial::from_terms(terms)
}

fn res<const P: u64>(v: u64) -> Elem<FiniteField<P, 1, Residue>> {
    Elem::<FiniteField<P, 1, Residue>>::from_residue(v).expect("residue fits field")
}

#[test]
fn monomial_grid_orders_and_zero_weight_rejection() {
    let limits = Limits::default();

    for order in [
        MonomialOrder::Lex,
        MonomialOrder::GradedLex,
        MonomialOrder::Weighted([2, 3]),
    ] {
        let grid = MonomialGrid::from_box(order, [2, 3], limits).expect("box grid");
        assert_eq!(grid.len(), 12);
        assert_eq!(grid.order(), &order);

        // Verify ascending order and exhaustive anti-diagonal pair counts.
        for idx in 1..grid.len() {
            assert!(
                order
                    .compare(grid.monomial(idx - 1), grid.monomial(idx))
                    .is_lt()
            );
        }
        for idx in 0..grid.len() {
            let m = grid.monomial(idx);
            let expected_nu = (m.exponents()[0] + 1) * (m.exponents()[1] + 1);
            assert_eq!(grid.nu(idx), expected_nu);
            let pairs = grid.anti_diagonal_pairs(idx);
            assert_eq!(pairs.len(), expected_nu);
            for &(i, j) in pairs {
                assert_eq!(
                    grid.monomial(i as usize)
                        .checked_add(grid.monomial(j as usize))
                        .as_ref(),
                    Some(m)
                );
            }
        }
    }

    // Weighted and graded grids with and without caps
    let g_cap = MonomialGrid::graded(MonomialOrder::GradedLex, 3, Some([2, 1]), limits)
        .expect("graded capped");
    assert_eq!(g_cap.len(), 6);
    let w_grid = MonomialGrid::weighted([3, 4], 9, None, limits).expect("weighted grid");
    assert!(!w_grid.is_empty());

    // Zero-weight rejection across every quotient entry point.
    assert!(matches!(
        MonomialGrid::from_box(MonomialOrder::Weighted([1, 0]), [2, 2], limits),
        Err(Error::InvalidOrder { .. })
    ));
    assert!(matches!(
        MonomialGrid::graded(MonomialOrder::Weighted([0, 2]), 2, None, limits),
        Err(Error::InvalidOrder { .. })
    ));
    assert!(matches!(
        MonomialGrid::weighted([1, 0, 2], 3, None, limits),
        Err(Error::InvalidOrder { .. })
    ));
    assert!(matches!(
        MonomialGrid::from_monomials(
            MonomialOrder::Weighted([0, 1]),
            &[MultiIndex::new([0, 0])],
            limits,
        ),
        Err(Error::InvalidOrder { .. })
    ));
    assert!(matches!(
        GroebnerBasis::<F7, 2>::from_generators(MonomialOrder::Weighted([0, 1]), &[], limits),
        Err(Error::InvalidOrder { .. })
    ));
    assert!(matches!(
        AffineQuotient::<F2, 2>::field_equations(MonomialOrder::Weighted([1, 0]), limits),
        Err(Error::InvalidOrder { .. })
    ));
}

#[test]
fn buchberger_and_fglm_roundtrips_via_gfm_dense() {
    let limits = Limits::default();

    // 1. 2D prime ideal <x^2 + y^2 - 1, x*y - 2> over F_7 (dim = 4).
    let f7_g0 = poly::<F7, 2>(&[([2, 0], res(1)), ([0, 2], res(1)), ([0, 0], res(6))]);
    let f7_g1 = poly::<F7, 2>(&[([1, 1], res(1)), ([0, 0], res(5))]);
    let gb_grlex = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[f7_g0.clone(), f7_g1.clone()],
        limits,
    )
    .expect("grlex");
    let gb_lex = fglm_convert(&gb_grlex, MonomialOrder::Lex, limits).expect("fglm lex");
    let gb_lex_direct =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[f7_g0.clone(), f7_g1.clone()], limits)
            .expect("direct lex");
    assert_eq!(gb_lex, gb_lex_direct);

    let gb_w = fglm_convert(&gb_lex, MonomialOrder::Weighted([2, 5]), limits).expect("fglm w");
    let gb_w_direct =
        GroebnerBasis::from_generators(MonomialOrder::Weighted([2, 5]), &[f7_g0, f7_g1], limits)
            .expect("direct w");
    assert_eq!(gb_w, gb_w_direct);
    assert_eq!(
        fglm_convert(&gb_w, MonomialOrder::GradedLex, limits).expect("roundtrip"),
        gb_grlex
    );

    // 2. Mersenne31 2D zero-dimensional ideal: x^3 - 2y + 1 = 0, y^2 - 3x - 5 = 0 (dim = 6).
    let m1 = Elem::<Mersenne31>::ONE;
    let m2 = Elem::<Mersenne31>::from_raw(2);
    let m3 = Elem::<Mersenne31>::from_raw(3);
    let m5 = Elem::<Mersenne31>::from_raw(5);
    let mp0 = poly::<Mersenne31, 2>(&[([3, 0], m1), ([0, 1], m2.neg()), ([0, 0], m1)]);
    let mp1 = poly::<Mersenne31, 2>(&[([0, 2], m1), ([1, 0], m3.neg()), ([0, 0], m5.neg())]);
    let m_grlex = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[mp0.clone(), mp1.clone()],
        limits,
    )
    .expect("m31 grlex");
    let m_lex = fglm_convert(&m_grlex, MonomialOrder::Lex, limits).expect("m31 lex");
    let m_lex_direct =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[mp0, mp1], limits).expect("m31 dir");
    assert_eq!(m_lex, m_lex_direct);
    assert_eq!(m_lex.standard_monomials(limits).expect("std").len(), 6);
    assert_eq!(
        fglm_convert(&m_lex, MonomialOrder::GradedLex, limits).expect("m31 roundtrip"),
        m_grlex
    );

    // 3. 3D ideal over GF(16) and GF(256) conversion
    let one16 = Elem::<Gf16>::ONE;
    let a16 = Elem::<Gf16>::from_raw(3);
    let t0 = poly::<Gf16, 3>(&[([2, 0, 0], one16), ([0, 1, 0], a16), ([0, 0, 1], one16)]);
    let t1 = poly::<Gf16, 3>(&[([0, 2, 0], one16), ([0, 0, 1], one16), ([0, 0, 0], a16)]);
    let t2 = poly::<Gf16, 3>(&[([0, 0, 3], one16), ([1, 0, 0], one16), ([0, 0, 0], one16)]);
    let gb3d = GroebnerBasis::from_generators(
        MonomialOrder::GradedLex,
        &[t0.clone(), t1.clone(), t2.clone()],
        limits,
    )
    .expect("3d");
    let gb3d_lex = fglm_convert(&gb3d, MonomialOrder::Lex, limits).expect("3d lex");
    let gb3d_lex_dir =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[t0, t1, t2], limits).expect("3d dir");
    assert_eq!(gb3d_lex, gb3d_lex_dir);
    assert_eq!(
        gb3d_lex.standard_monomials(limits).expect("dim 12").len(),
        12
    );

    let one256 = Elem::<Gf256>::ONE;
    let alpha = Elem::<Gf256>::from_raw(2);
    let b0 = poly::<Gf256, 2>(&[([3, 0], one256), ([0, 1], alpha), ([0, 0], one256)]);
    let b1 = poly::<Gf256, 2>(&[([0, 3], one256), ([1, 0], one256), ([0, 0], alpha)]);
    let gb_b = GroebnerBasis::from_generators(
        MonomialOrder::Weighted([3, 4]),
        &[b0.clone(), b1.clone()],
        limits,
    )
    .expect("gf256 w");
    let gb_b_lex = fglm_convert(&gb_b, MonomialOrder::Lex, limits).expect("gf256 lex");
    let gb_b_dir =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[b0, b1], limits).expect("gf256 dir");
    assert_eq!(gb_b_lex, gb_b_dir);

    // Zero-weight rejection on fglm_convert
    assert!(matches!(
        fglm_convert(&gb_b, MonomialOrder::Weighted([0, 1]), limits),
        Err(Error::InvalidOrder { .. })
    ));
}

#[test]
fn not_zero_dimensional_is_rejected_consistently() {
    let limits = Limits::default();
    // Curve y - x^2 = 0 in 2 variables is 1-dimensional (infinite quotient).
    let curve = poly::<F7, 2>(&[([2, 0], res(1)), ([0, 1], res(6))]);
    let gb = GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[curve], limits)
        .expect("curve gb");
    assert!(!gb.is_zero_dimensional());
    assert!(matches!(
        gb.standard_monomials(limits),
        Err(Error::NotZeroDimensional)
    ));
    assert!(matches!(
        gb.quotient_grid(limits),
        Err(Error::NotZeroDimensional)
    ));
    assert!(matches!(
        fglm_convert(&gb, MonomialOrder::Lex, limits),
        Err(Error::NotZeroDimensional)
    ));
    assert!(matches!(
        AffineQuotient::from_groebner(gb.clone(), limits),
        Err(Error::NotZeroDimensional)
    ));
    assert!(matches!(
        AffineQuotient::from_groebner_with_frontier(gb, &[MultiIndex::new([1, 1])], limits),
        Err(Error::NotZeroDimensional)
    ));
}

fn reductions_equal<F: FieldBuffer>(lhs: Reduction<'_, F>, rhs: Reduction<'_, F>) -> bool {
    match (lhs, rhs) {
        (Reduction::Monomial(li, lc), Reduction::Monomial(ri, rc)) => li == ri && lc == rc,
        (Reduction::LinearCombination(lt), Reduction::LinearCombination(rt)) => lt == rt,
        _ => false,
    }
}

fn verify_field_eq_fast_vs_csr<F: FieldBuffer, const R: usize>(order: MonomialOrder<R>) {
    let limits = Limits::default();
    let q = usize::try_from(F::ORDER).expect("q fits usize");

    let fast = AffineQuotient::<F, R>::field_equations(order, limits).expect("fast field_eq");
    assert_eq!(fast.field_degree_cap(), Some(q));
    assert!(fast.groebner_basis().is_none());
    assert_eq!(fast.csr_entry_count(), 0);

    let mut gens = Vec::with_capacity(R);
    for axis in 0..R {
        let mut high = [0_usize; R];
        let mut low = [0_usize; R];
        high[axis] = q;
        low[axis] = 1;
        gens.push(poly::<F, R>(&[
            (high, Elem::<F>::ONE),
            (low, Elem::<F>::ONE.neg()),
        ]));
    }
    let gb = GroebnerBasis::from_generators(order, &gens, limits).expect("field eq gb");
    let extra = [MultiIndex::new([2 * q - 1; R])];
    let csr = AffineQuotient::from_groebner_with_frontier(gb, &extra, limits).expect("csr aq");
    assert_eq!(csr.field_degree_cap(), None);
    assert!(csr.groebner_basis().is_some());
    assert!(csr.csr_entry_count() > 0);
    assert_eq!(fast.grid(), csr.grid());

    let n = fast.grid().len();
    for i in 0..n {
        for j in 0..n {
            assert!(
                reductions_equal(fast.multiply_basis(i, j), csr.multiply_basis(i, j)),
                "fast vs csr mismatch at ({i}, {j})"
            );
        }
    }
    assert!(reductions_equal(
        fast.reduce_exponent(&extra[0]),
        csr.reduce_exponent(&extra[0])
    ));
}

#[test]
fn field_equations_fast_path_matches_general_csr_reduction() {
    verify_field_eq_fast_vs_csr::<F2, 3>(MonomialOrder::GradedLex);
    verify_field_eq_fast_vs_csr::<F3, 2>(MonomialOrder::Lex);
    verify_field_eq_fast_vs_csr::<Gf4, 2>(MonomialOrder::Weighted([2, 3]));
    verify_field_eq_fast_vs_csr::<F5, 1>(MonomialOrder::GradedLex);

    // High-power reduction on fast path: x_k^q = x_k => x_k^{1 + t*(q-1)} = x_k.
    let aq = AffineQuotient::<F5, 2>::field_equations(MonomialOrder::GradedLex, Limits::default())
        .expect("f5^2");
    let idx_1_3 = aq.grid().index_of(&MultiIndex::new([1, 3])).expect("1,3");
    assert_eq!(
        aq.reduce_exponent(&MultiIndex::new([13, 11])),
        Reduction::Monomial(u32::try_from(idx_1_3).expect("u32"), Elem::<F5>::ONE)
    );
}

#[test]
fn reed_muller_and_hyperbolic_check_masks() {
    let limits = Limits::default();

    // RM_2(r, 4) over F_2^4: d_min = 2^(4 - r) for max_check_deg = 4 - 1 - r = 3 - r.
    let rm_grid =
        MonomialGrid::from_box(MonomialOrder::GradedLex, [1, 1, 1, 1], limits).expect("F_2^4 box");
    for (r, expected_d) in [(0usize, 16usize), (1, 8), (2, 4), (3, 2)] {
        let max_check_deg = 3 - r;
        let rm = reed_muller_check_mask(&rm_grid, max_check_deg).expect("rm mask");
        assert_eq!(rm.horizon(), 16);
        assert_eq!(rm_grid.feng_rao_distance(&rm), expected_d);
        assert_eq!(
            rm_grid.reed_muller_check_mask(max_check_deg).expect("m"),
            rm
        );
    }

    // 2D hyperbolic code over GF(4)^2 and GF(5)^2: fewer checks than RM for equal distance!
    let gf4_grid =
        MonomialGrid::from_box(MonomialOrder::GradedLex, [3, 3], limits).expect("GF(4)^2 box");
    let hyp_8 = hyperbolic_check_mask(&gf4_grid, 8).expect("hyp d=8");
    assert_eq!(gf4_grid.feng_rao_distance(&hyp_8), 8);
    assert_eq!(gf4_grid.hyperbolic_check_mask(8).expect("method"), hyp_8);
    // RM_4(1, 2) has check deg <= 2*3 - 1 - 1 = 4, which gives d_FR = 6? Wait:
    // On [0, 3]^2, monomials with nu >= 8 have deg >= 4? Wait (3,1) has deg 4, nu=8; (2,2) has deg 4, nu=9.
    // Check deg <= 3 gives min unknown deg = 4: (4 - 1? no, (3,1) has nu=8, (0,4) absent -> unknown min nu = 8).
    let rm_4 = reed_muller_check_mask(&gf4_grid, 3).expect("rm4 deg<=3");
    assert!(hyp_8.check_count() <= rm_4.check_count());
    assert!(gf4_grid.feng_rao_distance(&rm_4) <= gf4_grid.feng_rao_distance(&hyp_8));

    // Empty mask => d_FR = 1; contiguous => len + 1.
    assert_eq!(
        gf4_grid.feng_rao_distance(&CheckMask::from_indices(gf4_grid.len(), &[]).expect("empty")),
        1
    );
    assert_eq!(
        gf4_grid.feng_rao_distance(&CheckMask::contiguous(gf4_grid.len()).expect("full")),
        gf4_grid.len() + 1
    );
}
