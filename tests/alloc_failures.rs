//! Deterministic allocation-failure injection tests verifying `Error::ReserveFailed`
//! propagation and panic/leak-free drop of partially initialized structures.

#![deny(unsafe_code)]
#![warn(clippy::pedantic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fgf::binary::{AES, Polynomial as BinPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FiniteField};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::error::Error;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits;
use order_domain::quotient::{
    AffineQuotient, GroebnerBasis, MonomialGrid, hyperbolic_check_mask, reed_muller_check_mask,
};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type Gf4 = FiniteField<2, 2, BinPoly<7>>;
type Gf256 = FiniteField<2, 8, BinPoly<AES>>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

struct FailingAllocator;

thread_local! {
    static FAIL_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let should_fail = if std::thread::panicking() {
            false
        } else {
            FAIL_AFTER.with(|rem| match rem.get() {
                Some(0) => true,
                Some(n) => {
                    rem.set(Some(n - 1));
                    false
                }
                None => false,
            })
        };
        if should_fail {
            return core::ptr::null_mut();
        }
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has nonzero size and valid
        // power-of-two alignment, and callers treat null as allocation failure.
        // THUS: Forwarding `layout` unchanged to `std::alloc::System::alloc` is sound.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::dealloc` requires `ptr` to have been allocated by
        // `Self::alloc` (which delegates all non-null allocations to `System.alloc`)
        // with the matching `layout`.
        // THUS: Forwarding `(ptr, layout)` unchanged to `std::alloc::System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static GLOBAL: FailingAllocator = FailingAllocator;

struct FailGuard;

impl Drop for FailGuard {
    fn drop(&mut self) {
        FAIL_AFTER.with(|rem| rem.set(None));
    }
}

fn with_fail_after<R>(allow_allocs: usize, f: impl FnOnce() -> R) -> R {
    FAIL_AFTER.with(|rem| rem.set(Some(allow_allocs)));
    let _guard = FailGuard;
    f()
}

fn warm_tls_and_backend<F: FieldBuffer>() {
    let _ = std::hint::black_box(fgf::backend_for::<F>());
    FAIL_AFTER.with(|rem| rem.set(None));
}

fn sweep_reserve_failed_with_setup<S, T: std::fmt::Debug>(
    label: &str,
    max_steps: usize,
    mut setup: impl FnMut() -> S,
    mut op: impl FnMut(S) -> Result<T, Error>,
) -> (usize, T) {
    for step in 0..max_steps {
        let input = setup();
        match with_fail_after(step, || op(input)) {
            Err(Error::ReserveFailed { bytes }) => {
                assert!(
                    bytes > 0,
                    "{label} step {step}: ReserveFailed reported 0 bytes"
                );
            }
            Ok(value) => {
                assert!(
                    step > 0,
                    "{label}: succeeded with 0 allowed allocations; expected >= 1 allocation"
                );
                return (step, value);
            }
            Err(other) => {
                panic!("{label} step {step}: expected ReserveFailed, got {other:?}");
            }
        }
    }
    panic!("{label}: exceeded max_steps={max_steps} without succeeding");
}

fn sweep_reserve_failed<T: std::fmt::Debug>(
    label: &str,
    max_steps: usize,
    mut op: impl FnMut() -> Result<T, Error>,
) -> (usize, T) {
    sweep_reserve_failed_with_setup(label, max_steps, || (), |()| op())
}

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

#[test]
fn check_mask_and_order_table_sweep_reserve_failed() {
    warm_tls_and_backend::<Gf4>();
    warm_tls_and_backend::<F5>();
    let limits = Limits::default();

    // CheckMask constructors
    let (_, cont) = sweep_reserve_failed("CheckMask::contiguous", 16, || CheckMask::contiguous(70));
    assert_eq!(cont.check_count(), 70);

    let (_, from_idx) = sweep_reserve_failed("CheckMask::from_indices", 16, || {
        CheckMask::from_indices(70, &[0, 3, 64, 69])
    });
    assert_eq!(from_idx.known_indices(), &[0, 3, 64, 69]);

    let bools = [true, false, true, true, false, true];
    let (_, from_m) =
        sweep_reserve_failed("CheckMask::from_mask", 16, || CheckMask::from_mask(&bools));
    assert_eq!(from_m.known_indices(), &[0, 2, 3, 5]);

    // OrderTable::from_cells and OrderTable::from_csr
    let one5 = Elem::<F5>::ONE;
    let two5 = Elem::<F5>::from_residue(2).expect("2");
    let cells = [
        Some((0, one5, &[][..])),
        Some((1, one5, &[])),
        Some((1, two5, &[(0_u32, one5)][..])),
        Some((2, one5, &[(0_u32, two5)])),
    ];
    let (_, ot_cells) = sweep_reserve_failed("OrderTable::from_cells", 32, || {
        OrderTable::from_cells(2, 2, 3, &cells, limits)
    });

    let (_, ot_csr) = sweep_reserve_failed("OrderTable::from_csr", 32, || {
        OrderTable::from_csr(
            2,
            2,
            3,
            &[Some(0), Some(1), Some(1), Some(2)],
            &[Some(one5), Some(one5), Some(two5), Some(one5)],
            &[0, 0, 0, 1, 2],
            &[(0, one5), (0, two5)],
            limits,
        )
    });
    assert_eq!(ot_cells, ot_csr);
}

#[test]
fn semigroup_apery_algebra_and_order_table_sweep_reserve_failed() {
    warm_tls_and_backend::<Gf4>();
    let limits = Limits::default();

    // NumericalSemigroup
    let (_, sg) = sweep_reserve_failed("NumericalSemigroup::new", 32, || {
        NumericalSemigroup::new(&[4, 5], 12, limits)
    });
    let (_, sg_gen) = sweep_reserve_failed("NumericalSemigroup::from_generators", 32, || {
        NumericalSemigroup::from_generators(&[4, 5], limits)
    });
    assert_eq!(sg_gen.genus(), 6);
    let (_, elems) = sweep_reserve_failed("NumericalSemigroup::elements_up_to", 16, || {
        sg.elements_up_to(25, limits)
    });
    assert_ne!(elems.len(), 0);
    let (_, imp_mask) = sweep_reserve_failed("NumericalSemigroup::improved_check_mask", 16, || {
        sg.improved_check_mask(12, 4, limits)
    });
    assert!(sg.feng_rao_distance(&imp_mask) >= 4);

    // AperyRelations
    let one4 = Elem::<Gf4>::ONE;
    let rel_input = [
        (1, 1, &[AperyTerm::new(2, 0, one4)][..]),
        (1, 2, &[AperyTerm::new(3, 0, one4)]),
        (
            1,
            3,
            &[AperyTerm::new(0, 5, one4), AperyTerm::new(1, 0, one4)],
        ),
        (
            2,
            2,
            &[AperyTerm::new(0, 5, one4), AperyTerm::new(1, 0, one4)],
        ),
        (
            2,
            3,
            &[AperyTerm::new(1, 5, one4), AperyTerm::new(2, 0, one4)],
        ),
        (
            3,
            3,
            &[AperyTerm::new(2, 5, one4), AperyTerm::new(3, 0, one4)],
        ),
    ];
    let (_, rels) = sweep_reserve_failed("AperyRelations::new", 256, || {
        AperyRelations::new(&sg, &rel_input, limits)
    });
    let (_, mul_t) = sweep_reserve_failed("AperyRelations::multiply_terms", 32, || {
        rels.multiply_terms(
            &[AperyTerm::new(1, 0, one4), AperyTerm::new(2, 1, one4)],
            &[AperyTerm::new(3, 0, one4)],
        )
    });
    assert_ne!(mul_t.len(), 0);

    // SemigroupAlgebra::from_apery + OrderTable::from_semigroup
    let (_, alg_apery) = sweep_reserve_failed_with_setup(
        "SemigroupAlgebra::from_apery",
        16,
        || (sg.clone(), rels.clone()),
        |(sg_in, rels_in)| SemigroupAlgebra::from_apery(sg_in, rels_in, limits),
    );
    let (_, ot_apery) = sweep_reserve_failed("OrderTable::from_semigroup(apery)", 256, || {
        OrderTable::from_semigroup(&alg_apery, limits)
    });
    assert_eq!(ot_apery.row_count(), 12);

    // SemigroupAlgebra::from_generator_products + multiply_basis + multiply_linear_combinations
    let sg23 = NumericalSemigroup::new(&[2, 3], 6, limits).expect("2,3");
    let (_, alg_csr) = sweep_reserve_failed_with_setup(
        "SemigroupAlgebra::from_generator_products",
        64,
        || sg23.clone(),
        |sg_in| {
            SemigroupAlgebra::<Gf4>::from_generator_products(
                sg_in,
                &[
                    (1, 0, &[(1, one4)]),
                    (1, 1, &[(3, one4)]),
                    (1, 2, &[(4, one4)]),
                    (1, 3, &[(5, one4)]),
                    (2, 0, &[(2, one4)]),
                    (2, 1, &[(4, one4)]),
                    (2, 2, &[(5, one4), (2, one4)]),
                ],
                limits,
            )
        },
    );
    let (_, prod_csr) = sweep_reserve_failed("SemigroupAlgebra::multiply_basis", 64, || {
        alg_csr.multiply_basis(2, 2)
    });
    assert_eq!(prod_csr[0].0, 5);
    let (_, lin_csr) =
        sweep_reserve_failed("SemigroupAlgebra::multiply_linear_combinations", 64, || {
            alg_csr.multiply_linear_combinations(&[(1, one4), (2, one4)], &[(2, one4)])
        });
    assert_ne!(lin_csr.len(), 0);
}

#[test]
fn quotient_grid_groebner_and_affine_sweep_reserve_failed() {
    warm_tls_and_backend::<F7>();
    warm_tls_and_backend::<Gf4>();
    let limits = Limits::default();

    // MonomialGrid constructors and check masks
    let (_, box_grid) = sweep_reserve_failed("MonomialGrid::from_box", 32, || {
        MonomialGrid::from_box(MonomialOrder::GradedLex, [2, 2], limits)
    });
    let (_, graded_grid) = sweep_reserve_failed("MonomialGrid::graded", 32, || {
        MonomialGrid::graded(MonomialOrder::<2>::GradedLex, 3, None, limits)
    });
    assert_eq!(graded_grid.len(), 10);
    let (_, weighted_grid) = sweep_reserve_failed("MonomialGrid::weighted", 32, || {
        MonomialGrid::weighted([2, 3], 6, None, limits)
    });
    assert_eq!(weighted_grid.len(), 7);
    let mons = [
        MultiIndex::new([0, 0]),
        MultiIndex::new([1, 0]),
        MultiIndex::new([0, 1]),
    ];
    let (_, from_mons) = sweep_reserve_failed("MonomialGrid::from_monomials", 32, || {
        MonomialGrid::from_monomials(MonomialOrder::Lex, &mons, limits)
    });
    assert_eq!(from_mons.len(), 3);

    let (_, rm) = sweep_reserve_failed("reed_muller_check_mask", 16, || {
        reed_muller_check_mask(&box_grid, 2)
    });
    assert!(!rm.is_empty());
    let (_, hyp) = sweep_reserve_failed("hyperbolic_check_mask", 16, || {
        hyperbolic_check_mask(&box_grid, 4)
    });
    assert!(!hyp.is_empty());

    // GroebnerBasis::from_reduced, standard_monomials, quotient_grid, reduce, reduce_monomial
    let f = |v: u64| Elem::<F7>::from_residue(v).expect("f7");
    let g0 = poly::<F7, 2>(&[([2, 0], f(1)), ([0, 2], f(1)), ([0, 0], f(6))]);
    let g1 = poly::<F7, 2>(&[([1, 1], f(1)), ([0, 0], f(5))]);
    let gb_base =
        GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g0.clone(), g1], limits)
            .expect("gb");
    let reduced_slice = gb_base.basis().to_vec();

    let (_, gb_red) = sweep_reserve_failed("GroebnerBasis::from_reduced", 128, || {
        GroebnerBasis::from_reduced(MonomialOrder::GradedLex, &reduced_slice, limits)
    });
    let (_, std_mons) = sweep_reserve_failed("GroebnerBasis::standard_monomials", 32, || {
        gb_red.standard_monomials(limits)
    });
    assert_eq!(std_mons.len(), 4);
    let (grid_allocs, qgrid) = sweep_reserve_failed("GroebnerBasis::quotient_grid", 64, || {
        gb_red.quotient_grid(limits)
    });
    assert_eq!(qgrid.len(), 4);
    let (_, rem) = sweep_reserve_failed("GroebnerBasis::reduce", 64, || gb_red.reduce(&g0));
    assert!(rem.is_zero());
    let (_, rem_m) = sweep_reserve_failed("GroebnerBasis::reduce_monomial", 64, || {
        gb_red.reduce_monomial(&MultiIndex::new([3, 0]))
    });
    assert!(!rem_m.is_zero());

    // AffineQuotient::field_equations (100% fallible path) and OrderTable::from_quotient_with_shape
    let (_, aq_fast) = sweep_reserve_failed("AffineQuotient::field_equations", 64, || {
        AffineQuotient::<F7, 1>::field_equations(MonomialOrder::Lex, limits)
    });
    let (_, ot_q) = sweep_reserve_failed("OrderTable::from_quotient_with_shape", 64, || {
        OrderTable::from_quotient_with_shape(&aq_fast, 3, 3, 5, limits)
    });
    assert_eq!(ot_q.row_count(), 3);

    // AffineQuotient::from_groebner: sweep through the fallible quotient_grid prefix (0..grid_allocs).
    for fail_at in 0..grid_allocs {
        let cloned_gb = gb_red.clone();
        let res = with_fail_after(fail_at, || AffineQuotient::from_groebner(cloned_gb, limits));
        assert!(
            matches!(res, Err(Error::ReserveFailed { .. })),
            "AffineQuotient::from_groebner fail_at={fail_at}: {res:?}"
        );
    }
}

#[test]
fn evaluation_table_constructors_sweep_reserve_failed() {
    warm_tls_and_backend::<Gf256>();
    warm_tls_and_backend::<Gf4>();
    warm_tls_and_backend::<F5>();
    let limits = Limits::default();

    // 1. EvaluationTable::from_rows
    let r0 = [Elem::<Gf256>::ONE; 12];
    let r1 = [Elem::<Gf256>::from_raw(7); 12];
    let (_, ev_rows) = sweep_reserve_failed("EvaluationTable::from_rows", 16, || {
        EvaluationTable::<Gf256>::from_rows(&[&r0, &r1], limits)
    });
    assert_eq!(ev_rows.basis_count(), 2);

    // 2. EvaluationTable::from_apery_values
    let sg = NumericalSemigroup::new(&[2, 3], 6, limits).expect("2,3");
    let one4 = Elem::<Gf4>::ONE;
    let rels = AperyRelations::<Gf4>::new(
        &sg,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 3, one4), AperyTerm::new(1, 0, one4)],
        )],
        limits,
    )
    .expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, limits).expect("alg");
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for xb in 0..4_u8 {
        let x = Elem::<Gf4>::from_raw(xb);
        let x3 = x * x * x;
        for yb in 0..4_u8 {
            let y = Elem::<Gf4>::from_raw(yb);
            if y * y + y == x3 {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    let (_, ev_apery) = sweep_reserve_failed("EvaluationTable::from_apery_values", 32, || {
        EvaluationTable::from_apery_values(&alg, &xs, &[ys.as_slice()], limits)
    });
    assert_eq!(ev_apery.point_count(), 8);

    // 3. EvaluationTable::from_affine_points
    let aq =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, limits).expect("gf4^2");
    let pts = [[one4, Elem::<Gf4>::ZERO], [Elem::<Gf4>::ZERO, one4]];
    let (_, ev_aff) = sweep_reserve_failed("EvaluationTable::from_affine_points", 32, || {
        EvaluationTable::from_affine_points(&aq, &pts, limits)
    });
    assert_eq!(ev_aff.basis_count(), 16);

    // 4. EvaluationTable::from_order_table
    let aq1 = AffineQuotient::<F5, 1>::field_equations(MonomialOrder::Lex, limits).expect("aq1");
    let ot = OrderTable::from_quotient_with_shape(&aq1, 3, 3, 5, limits).expect("ot");
    let pts5: Vec<_> = (0..5_u64)
        .map(|v| Elem::<F5>::from_residue(v).expect("f5"))
        .collect();
    let row0 = vec![Elem::<F5>::ONE; 5];
    let row1 = pts5.clone();
    let row2: Vec<_> = pts5.iter().map(|&x| x * x).collect();
    let row3: Vec<_> = pts5.iter().map(|&x| x * x * x).collect();
    let row4: Vec<_> = pts5.iter().map(|&x| x * x * x * x).collect();
    let (_, ev_ot) = sweep_reserve_failed("EvaluationTable::from_order_table", 32, || {
        EvaluationTable::from_order_table(&ot, &[&row0, &row1, &row2, &row3, &row4], limits)
    });
    assert_eq!(ev_ot.basis_count(), 5);
}
