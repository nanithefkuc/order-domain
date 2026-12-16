//! Public Criterion benchmarks for `order-domain` algebraic structures:
//! Apéry semigroup relations, FGLM basis conversion and affine quotients,
//! Feng–Rao order tables, and 32-byte-pitched evaluation tables.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use std::collections::BTreeMap;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial as BinPoly};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FiniteField};
use order_domain::bounds::{CheckMask, OrderTable};
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis, fglm_convert};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type Gf4 = FiniteField<2, 2, BinPoly<7>>;
type Gf8 = FiniteField<2, 3, BinPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinPoly<AES>>;

struct CurveSetup<F: fgf::Field, const G: usize> {
    sg: NumericalSemigroup,
    raw_rels: Vec<(usize, usize, Vec<AperyTerm<F>>)>,
    xs: Vec<Elem<F>>,
    psis: [Vec<Elem<F>>; G],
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

fn hermitian_q4_setup(horizon: usize) -> CurveSetup<Gf16, 3> {
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[4, 5], horizon, limits).expect("<4,5> semigroup");
    let one = Elem::<Gf16>::ONE;
    let raw_rels = vec![
        (1, 1, vec![AperyTerm::new(2, 0, one)]),
        (1, 2, vec![AperyTerm::new(3, 0, one)]),
        (
            1,
            3,
            vec![AperyTerm::new(0, 5, one), AperyTerm::new(1, 0, one)],
        ),
        (
            2,
            2,
            vec![AperyTerm::new(0, 5, one), AperyTerm::new(1, 0, one)],
        ),
        (
            2,
            3,
            vec![AperyTerm::new(1, 5, one), AperyTerm::new(2, 0, one)],
        ),
        (
            3,
            3,
            vec![AperyTerm::new(2, 5, one), AperyTerm::new(3, 0, one)],
        ),
    ];

    let mut xs = Vec::with_capacity(64);
    let mut y1 = Vec::with_capacity(64);
    let mut y2 = Vec::with_capacity(64);
    let mut y3 = Vec::with_capacity(64);
    for xb in 0..16_u8 {
        let x = Elem::<Gf16>::from_raw(xb);
        let x5 = x * x * x * x * x;
        for yb in 0..16_u8 {
            let y = Elem::<Gf16>::from_raw(yb);
            if y * y * y * y + y == x5 {
                xs.push(x);
                y1.push(y);
                y2.push(y * y);
                y3.push(y * y * y);
            }
        }
    }
    assert_eq!(xs.len(), 64);
    CurveSetup {
        sg,
        raw_rels,
        xs,
        psis: [y1, y2, y3],
    }
}

fn suzuki_q8_setup(horizon: usize) -> CurveSetup<Gf8, 7> {
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[8, 10, 12, 13], horizon, limits).expect("suzuki sg");

    let mask_for_r = |r: usize| -> (usize, usize, usize) {
        match r {
            0 => (0, 0, 0),
            1 => (0, 1, 1),
            2 => (1, 0, 0),
            3 => (1, 1, 1),
            4 => (0, 1, 0),
            5 => (0, 0, 1),
            6 => (1, 1, 0),
            7 => (1, 0, 1),
            _ => unreachable!(),
        }
    };
    let r_for_mask = |ey: usize, ez: usize, ew: usize| -> usize {
        match (ey, ez, ew) {
            (0, 0, 0) => 0,
            (0, 1, 1) => 1,
            (1, 0, 0) => 2,
            (1, 1, 1) => 3,
            (0, 1, 0) => 4,
            (0, 0, 1) => 5,
            (1, 1, 0) => 6,
            (1, 0, 1) => 7,
            _ => unreachable!(),
        }
    };
    let reduce_suz = |ey0: usize, ez0: usize, ew0: usize| -> Vec<AperyTerm<Gf8>> {
        let mut counts: BTreeMap<(usize, usize, usize, usize), u8> = BTreeMap::new();
        counts.insert((0, ey0, ez0, ew0), 1);
        loop {
            let red = counts
                .iter()
                .find(|&(&(_kx, ey, ez, ew), &c)| c & 1 == 1 && (ey >= 2 || ez >= 2 || ew >= 2))
                .map(|(&k, _)| k);
            let Some((kx, ey, ez, ew)) = red else {
                break;
            };
            counts.remove(&(kx, ey, ez, ew));
            let reps = if ey >= 2 {
                [(kx + 1, ey - 2, ez + 1, ew), (kx, ey - 2, ez, ew + 1)]
            } else if ez >= 2 {
                [(kx + 3, ey, ez - 2, ew), (kx, ey + 1, ez - 2, ew)]
            } else {
                [(kx + 2, ey + 1, ez, ew - 2), (kx, ey, ez + 1, ew - 2)]
            };
            for term in reps {
                *counts.entry(term).or_insert(0) ^= 1;
            }
        }
        counts
            .into_iter()
            .filter(|&(_, c)| c & 1 == 1)
            .map(|((kx, ey, ez, ew), _)| {
                AperyTerm::new(r_for_mask(ey, ez, ew), kx, Elem::<Gf8>::ONE)
            })
            .collect()
    };

    let mut raw_rels = Vec::with_capacity(28);
    for r1 in 1..8 {
        let (y1, z1, w1) = mask_for_r(r1);
        for r2 in r1..8 {
            let (y2, z2, w2) = mask_for_r(r2);
            raw_rels.push((r1, r2, reduce_suz(y1 + y2, z1 + z2, w1 + w2)));
        }
    }

    let mut xs = Vec::with_capacity(64);
    let mut psis: [Vec<Elem<Gf8>>; 7] = Default::default();
    for xb in 0..8_u8 {
        let x = Elem::<Gf8>::from_raw(xb);
        let x5 = x * x * x * x * x;
        for yb in 0..8_u8 {
            let y = Elem::<Gf8>::from_raw(yb);
            let z = (y * y * y * y) + x5;
            let w = (x * z) + (y * y);
            xs.push(x);
            psis[0].push(z * w);
            psis[1].push(y);
            psis[2].push(y * z * w);
            psis[3].push(z);
            psis[4].push(w);
            psis[5].push(y * z);
            psis[6].push(y * w);
        }
    }
    CurveSetup {
        sg,
        raw_rels,
        xs,
        psis,
    }
}

fn bench_semigroup_apery(c: &mut Criterion) {
    let limits = Limits::default();
    let q4 = hermitian_q4_setup(32);
    let slices_q4: Vec<(usize, usize, &[AperyTerm<Gf16>])> = q4
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_q4 = AperyRelations::new(&q4.sg, &slices_q4, limits).expect("q4 rels");
    let alg_q4_apery =
        SemigroupAlgebra::from_apery(q4.sg.clone(), rels_q4.clone(), limits).expect("q4 apery");
    let alg_q4_csr = alg_q4_apery.to_general_algebra(limits).expect("q4 csr");

    let suz = suzuki_q8_setup(36);
    let slices_suz: Vec<(usize, usize, &[AperyTerm<Gf8>])> = suz
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_suz = AperyRelations::new(&suz.sg, &slices_suz, limits).expect("suz rels");
    let alg_suz_apery =
        SemigroupAlgebra::from_apery(suz.sg.clone(), rels_suz, limits).expect("suz apery");

    let lhs = [
        AperyTerm::new(1, 2, Elem::<Gf16>::ONE),
        AperyTerm::new(3, 1, Elem::<Gf16>::from_raw(7)),
    ];
    let rhs = [
        AperyTerm::new(2, 1, Elem::<Gf16>::from_raw(3)),
        AperyTerm::new(3, 0, Elem::<Gf16>::ONE),
    ];
    assert_ne!(rels_q4.multiply_terms(&lhs, &rhs).expect("warmup").len(), 0);
    assert_eq!(
        alg_q4_apery.multiply_basis(10, 12).expect("warmup"),
        alg_q4_csr.multiply_basis(10, 12).expect("warmup")
    );
    assert_ne!(alg_suz_apery.multiply_basis(7, 8).expect("warmup").len(), 0);

    eprintln!(
        "semigroup/apery: gf16_backend={:?} gf8_backend={:?}",
        fgf::backend_for::<Gf16>(),
        fgf::backend_for::<Gf8>()
    );

    let mut group = c.benchmark_group("semigroup/apery");
    group.bench_function("hermitian_q4/apery_relations_new", |b| {
        b.iter(|| {
            let built = AperyRelations::new(black_box(&q4.sg), black_box(&slices_q4), limits)
                .expect("rels");
            black_box(built);
        });
    });
    group.bench_function("hermitian_q4/multiply_terms", |b| {
        b.iter(|| {
            let prod = rels_q4
                .multiply_terms(black_box(&lhs), black_box(&rhs))
                .expect("mul");
            black_box(prod);
        });
    });
    group.bench_function("hermitian_q4/multiply_basis_apery", |b| {
        b.iter(|| {
            let prod = alg_q4_apery
                .multiply_basis(black_box(10), black_box(12))
                .expect("apery");
            black_box(prod);
        });
    });
    group.bench_function("hermitian_q4/multiply_basis_csr", |b| {
        b.iter(|| {
            let prod = alg_q4_csr
                .multiply_basis(black_box(10), black_box(12))
                .expect("csr");
            black_box(prod);
        });
    });
    group.bench_function("suzuki_q8/apery_relations_new", |b| {
        b.iter(|| {
            let built = AperyRelations::new(black_box(&suz.sg), black_box(&slices_suz), limits)
                .expect("suz rels");
            black_box(built);
        });
    });
    group.finish();
}

fn bench_quotient_fglm_and_affine(c: &mut Criterion) {
    let limits = Limits::default();

    // 2D dim-16 ideal over GF(256)
    let one256 = Elem::<Gf256>::ONE;
    let a = Elem::<Gf256>::from_raw(2);
    let a2 = a.mul(a);
    let p0 = poly::<Gf256, 2>(&[([4, 0], one256), ([0, 1], a), ([0, 0], one256)]);
    let p1 = poly::<Gf256, 2>(&[([0, 4], one256), ([1, 0], one256), ([0, 0], a2)]);
    let gb_w256 =
        GroebnerBasis::from_generators(MonomialOrder::Weighted([2, 3]), &[p0, p1], limits)
            .expect("gb256");
    assert_eq!(
        fglm_convert(&gb_w256, MonomialOrder::Lex, limits)
            .expect("warmup")
            .standard_monomials(limits)
            .expect("std")
            .len(),
        16
    );

    // 3D dim-12 ideal over GF(4)
    let one4 = Elem::<Gf4>::ONE;
    let alpha4 = Elem::<Gf4>::from_raw(2);
    let q0 = poly::<Gf4, 3>(&[([2, 0, 0], one4), ([0, 1, 0], one4), ([0, 0, 1], one4)]);
    let q1 = poly::<Gf4, 3>(&[([0, 2, 0], one4), ([0, 0, 1], alpha4), ([0, 0, 0], one4)]);
    let q2 = poly::<Gf4, 3>(&[([0, 0, 3], one4), ([1, 0, 0], one4), ([0, 0, 0], alpha4)]);
    let gb_grlex4 = GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[q0, q1, q2], limits)
        .expect("gb4");
    assert_eq!(
        fglm_convert(&gb_grlex4, MonomialOrder::Lex, limits)
            .expect("warmup")
            .standard_monomials(limits)
            .expect("std")
            .len(),
        12
    );

    // Hermitian GF(16) affine quotient (dim 64) and GF(4)^2 field_equations fast path
    let one16 = Elem::<Gf16>::ONE;
    let curve16 = poly::<Gf16, 2>(&[([0, 4], one16), ([0, 1], one16), ([5, 0], one16)]);
    let x_field_poly = poly::<Gf16, 2>(&[([16, 0], one16), ([1, 0], one16)]);
    let y_field_poly = poly::<Gf16, 2>(&[([0, 16], one16), ([0, 1], one16)]);
    let gb_herm16 = GroebnerBasis::from_generators(
        MonomialOrder::Weighted([4, 5]),
        &[curve16, x_field_poly, y_field_poly],
        limits,
    )
    .expect("gb herm16");
    let aq_herm16 = AffineQuotient::from_groebner(gb_herm16.clone(), limits).expect("aq herm16");
    assert_eq!(aq_herm16.grid().len(), 64);

    let aq_fast4 =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, limits).expect("fast4");
    let _ = black_box(aq_fast4.multiply_basis(11, 14));
    let _ = black_box(aq_herm16.multiply_basis(20, 35));

    eprintln!(
        "quotient: gf256_backend={:?} gf4_backend={:?}",
        fgf::backend_for::<Gf256>(),
        fgf::backend_for::<Gf4>()
    );

    let mut group = c.benchmark_group("quotient");
    group.bench_function("fglm_convert/gf256_2d_dim16_weighted_to_lex", |b| {
        b.iter(|| {
            let conv = fglm_convert(black_box(&gb_w256), MonomialOrder::Lex, limits).expect("fglm");
            black_box(conv);
        });
    });
    group.bench_function("fglm_convert/gf4_3d_dim12_gradedlex_to_lex", |b| {
        b.iter(|| {
            let conv =
                fglm_convert(black_box(&gb_grlex4), MonomialOrder::Lex, limits).expect("fglm");
            black_box(conv);
        });
    });
    group.bench_function("affine_quotient/from_groebner_hermitian_gf16_dim64", |b| {
        b.iter(|| {
            let aq =
                AffineQuotient::from_groebner(black_box(gb_herm16.clone()), limits).expect("aq");
            black_box(aq);
        });
    });
    group.bench_function("affine_quotient/multiply_basis_csr_dim64", |b| {
        b.iter(|| {
            let red = aq_herm16.multiply_basis(black_box(20), black_box(35));
            black_box(red);
        });
    });
    group.bench_function("affine_quotient/multiply_basis_fast_gf4_2d", |b| {
        b.iter(|| {
            let red = aq_fast4.multiply_basis(black_box(11), black_box(14));
            black_box(red);
        });
    });
    group.finish();
}

fn bench_order_table_from_semigroup(c: &mut Criterion) {
    let limits = Limits::default();
    let q4 = hermitian_q4_setup(32);
    let slices_q4: Vec<(usize, usize, &[AperyTerm<Gf16>])> = q4
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_q4 = AperyRelations::new(&q4.sg, &slices_q4, limits).expect("q4 rels");
    let alg_q4_apery = SemigroupAlgebra::from_apery(q4.sg, rels_q4, limits).expect("q4 apery");
    let alg_q4_csr = alg_q4_apery.to_general_algebra(limits).expect("q4 csr");

    let suz = suzuki_q8_setup(32);
    let slices_suz: Vec<(usize, usize, &[AperyTerm<Gf8>])> = suz
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_suz = AperyRelations::new(&suz.sg, &slices_suz, limits).expect("suz rels");
    let alg_suz_apery = SemigroupAlgebra::from_apery(suz.sg, rels_suz, limits).expect("suz apery");

    let ot_q4 = OrderTable::from_semigroup(&alg_q4_apery, limits).expect("warmup q4");
    assert_eq!(
        ot_q4,
        OrderTable::from_semigroup(&alg_q4_csr, limits).expect("warmup csr")
    );
    let ot_suz = OrderTable::from_semigroup(&alg_suz_apery, limits).expect("warmup suz");
    let mask_q4 = CheckMask::contiguous(12).expect("mask");
    assert!(ot_q4.feng_rao_distance(&mask_q4) > 0);
    assert_eq!(ot_suz.row_count(), 32);

    let mut group = c.benchmark_group("bounds/order_table");
    group.bench_function("from_semigroup/hermitian_q4_h32_apery", |b| {
        b.iter(|| {
            let tbl = OrderTable::from_semigroup(black_box(&alg_q4_apery), limits).expect("ot");
            black_box(tbl);
        });
    });
    group.bench_function("from_semigroup/hermitian_q4_h32_csr", |b| {
        b.iter(|| {
            let tbl = OrderTable::from_semigroup(black_box(&alg_q4_csr), limits).expect("ot");
            black_box(tbl);
        });
    });
    group.bench_function("from_semigroup/suzuki_q8_h32_apery", |b| {
        b.iter(|| {
            let tbl = OrderTable::from_semigroup(black_box(&alg_suz_apery), limits).expect("ot");
            black_box(tbl);
        });
    });
    group.bench_function("feng_rao_distance/hermitian_q4_h32", |b| {
        b.iter(|| {
            let d = ot_q4.feng_rao_distance(black_box(&mask_q4));
            black_box(d);
        });
    });
    group.finish();
}

fn bench_evaluation_table_curves(c: &mut Criterion) {
    let limits = Limits::default();

    let q4 = hermitian_q4_setup(32);
    let slices_q4: Vec<(usize, usize, &[AperyTerm<Gf16>])> = q4
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_q4 = AperyRelations::new(&q4.sg, &slices_q4, limits).expect("q4 rels");
    let alg_q4 = SemigroupAlgebra::from_apery(q4.sg, rels_q4, limits).expect("alg q4");
    let psi_q4 = [
        q4.psis[0].as_slice(),
        q4.psis[1].as_slice(),
        q4.psis[2].as_slice(),
    ];
    let ev_q4 =
        EvaluationTable::from_apery_values(&alg_q4, &q4.xs, &psi_q4, limits).expect("warmup q4");
    assert_eq!(ev_q4.point_count(), 64);

    let suz = suzuki_q8_setup(32);
    let slices_suz: Vec<(usize, usize, &[AperyTerm<Gf8>])> = suz
        .raw_rels
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_suz = AperyRelations::new(&suz.sg, &slices_suz, limits).expect("suz rels");
    let alg_suz = SemigroupAlgebra::from_apery(suz.sg, rels_suz, limits).expect("alg suz");
    let psi_suz: Vec<&[Elem<Gf8>]> = suz.psis.iter().map(Vec::as_slice).collect();
    let ev_suz = EvaluationTable::from_apery_values(&alg_suz, &suz.xs, &psi_suz, limits)
        .expect("warmup suz");
    assert_eq!(ev_suz.point_count(), 64);

    let mut group = c.benchmark_group("eval/apery_values_curves");
    group.bench_function("hermitian_q4_gf16_32x64", |b| {
        b.iter(|| {
            let tbl = EvaluationTable::from_apery_values(
                black_box(&alg_q4),
                black_box(&q4.xs),
                black_box(&psi_q4),
                limits,
            )
            .expect("eval");
            black_box(tbl);
        });
    });
    group.bench_function("suzuki_q8_gf8_32x64", |b| {
        b.iter(|| {
            let tbl = EvaluationTable::from_apery_values(
                black_box(&alg_suz),
                black_box(&suz.xs),
                black_box(&psi_suz),
                limits,
            )
            .expect("eval");
            black_box(tbl);
        });
    });
    group.finish();
}

fn bench_evaluation_table_rs(c: &mut Criterion) {
    let limits = Limits::default();
    let sg_rs = NumericalSemigroup::new(&[1], 32, limits).expect("<1>");
    let alg_gf256 = SemigroupAlgebra::from_apery(
        sg_rs.clone(),
        AperyRelations::<Gf256>::new(&sg_rs, &[], limits).expect("rs 256"),
        limits,
    )
    .expect("alg 256");
    let xs_gf256: Vec<Elem<Gf256>> = (0..64_u8).map(Elem::<Gf256>::from_raw).collect();
    assert_eq!(
        EvaluationTable::from_apery_values(&alg_gf256, &xs_gf256, &[], limits)
            .expect("warmup")
            .point_count(),
        64
    );

    let alg_m31 = SemigroupAlgebra::from_apery(
        sg_rs.clone(),
        AperyRelations::<Mersenne31>::new(&sg_rs, &[], limits).expect("rs m31"),
        limits,
    )
    .expect("alg m31");
    let xs_m31: Vec<Elem<Mersenne31>> = (1..=64_u32).map(Elem::<Mersenne31>::from_raw).collect();
    assert_eq!(
        EvaluationTable::from_apery_values(&alg_m31, &xs_m31, &[], limits)
            .expect("warmup")
            .point_count(),
        64
    );

    let alg_gl = SemigroupAlgebra::from_apery(
        sg_rs.clone(),
        AperyRelations::<Goldilocks>::new(&sg_rs, &[], limits).expect("rs gl"),
        limits,
    )
    .expect("alg gl");
    let xs_gl: Vec<Elem<Goldilocks>> = (1..=64_u64).map(Elem::<Goldilocks>::from_raw).collect();
    assert_eq!(
        EvaluationTable::from_apery_values(&alg_gl, &xs_gl, &[], limits)
            .expect("warmup")
            .point_count(),
        64
    );

    eprintln!(
        "eval/apery_values_rs: gf256={:?} m31={:?} gl={:?}",
        fgf::backend_for::<Gf256>(),
        fgf::backend_for::<Mersenne31>(),
        fgf::backend_for::<Goldilocks>()
    );

    let mut group = c.benchmark_group("eval/apery_values_rs");
    group.bench_function("rs_gf256_32x64", |b| {
        b.iter(|| {
            let tbl = EvaluationTable::from_apery_values(
                black_box(&alg_gf256),
                black_box(&xs_gf256),
                &[],
                limits,
            )
            .expect("eval");
            black_box(tbl);
        });
    });
    group.bench_function("rs_mersenne31_32x64", |b| {
        b.iter(|| {
            let tbl = EvaluationTable::from_apery_values(
                black_box(&alg_m31),
                black_box(&xs_m31),
                &[],
                limits,
            )
            .expect("eval");
            black_box(tbl);
        });
    });
    group.bench_function("rs_goldilocks_32x64", |b| {
        b.iter(|| {
            let tbl = EvaluationTable::from_apery_values(
                black_box(&alg_gl),
                black_box(&xs_gl),
                &[],
                limits,
            )
            .expect("eval");
            black_box(tbl);
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_semigroup_apery,
    bench_quotient_fglm_and_affine,
    bench_order_table_from_semigroup,
    bench_evaluation_table_curves,
    bench_evaluation_table_rs,
);
criterion_main!(benches);
