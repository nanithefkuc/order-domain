//! Integration tests for `EvaluationTable` construction, 32-byte alignment and
//! zero-padded pitch invariants, and algebraic relation verification across
//! binary, prime, and extension fields.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use std::collections::BTreeMap;

use fgf::binary::{AES, Polynomial as BinPoly};
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use order_domain::bounds::OrderTable;
use order_domain::error::Error;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type Gf4 = FiniteField<2, 2, BinPoly<7>>;
type Gf8 = FiniteField<2, 3, BinPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinPoly<AES>>;
type F3 = FiniteField<3, 1, Residue>;
type F5 = FiniteField<5, 1, Residue>;
type F11 = FiniteField<11, 1, Residue>;
type F17 = FiniteField<17, 1, Residue>;

const ALIGN: usize = 32;

fn elem_from_seed<F: FieldBuffer>(seed: u64) -> Elem<F> {
    Elem::<F>::from_index(u128::from(seed) % F::ORDER).expect("reduced index fits field")
}

fn assert_table_layout_and_values<F: FieldBuffer>(
    table: &EvaluationTable<F>,
    expected_rows: &[Vec<Elem<F>>],
) {
    let basis_count = expected_rows.len();
    let point_count = expected_rows[0].len();
    let live_bytes = point_count * F::BYTES;
    let expected_pitch = live_bytes.div_ceil(ALIGN) * ALIGN;

    assert_eq!(table.basis_count(), basis_count);
    assert_eq!(table.point_count(), point_count);
    assert_eq!(table.pitch_bytes(), expected_pitch);
    assert_eq!(table.pitch_bytes() % ALIGN, 0);

    let region = table.region();
    assert_eq!(region.len(), basis_count * expected_pitch);
    assert_eq!(
        region.as_ptr().addr() % ALIGN,
        0,
        "region must be 32-byte aligned"
    );

    for (b, expected_row) in expected_rows.iter().enumerate() {
        let row_bytes = table.basis_row(b);
        assert_eq!(row_bytes.len(), live_bytes);
        assert_eq!(
            row_bytes.as_ptr().addr() % ALIGN,
            0,
            "basis_row({b}) must be 32-byte aligned"
        );
        let slot_start = b * expected_pitch;
        let padding = &region[slot_start + live_bytes..slot_start + expected_pitch];
        assert!(
            padding.iter().all(|&byte| byte == 0),
            "pitch padding bytes in row {b} must be zero"
        );
        for (p, &expected) in expected_row.iter().enumerate() {
            assert_eq!(table.eval_at(b, p), expected);
            assert_eq!(
                F::decode(&row_bytes[p * F::BYTES..(p + 1) * F::BYTES]),
                expected
            );
        }
    }

    let cloned = table.clone();
    assert_eq!(&cloned, table);
    assert_eq!(cloned.region().as_ptr().addr() % ALIGN, 0);
}

fn verify_from_rows_for_field<F: FieldBuffer>(basis_count: usize, point_counts: &[usize]) {
    let limits = Limits::default();
    for &pts in point_counts {
        let mut storage = Vec::with_capacity(basis_count);
        for b in 0..basis_count {
            let mut row = Vec::with_capacity(pts);
            for p in 0..pts {
                let seed = (b as u64)
                    .wrapping_mul(193)
                    .wrapping_add((p as u64).wrapping_mul(37))
                    .wrapping_add(3);
                row.push(elem_from_seed::<F>(seed));
            }
            storage.push(row);
        }
        let refs: Vec<&[Elem<F>]> = storage.iter().map(Vec::as_slice).collect();
        let table = EvaluationTable::<F>::from_rows(&refs, limits).expect("valid from_rows");
        assert_table_layout_and_values(&table, &storage);
    }
}

#[test]
fn from_rows_alignment_and_roundtrip_across_all_field_families() {
    // Binary fields: 1 byte per element => 32-byte pitch boundary at 32/33/64/65.
    verify_from_rows_for_field::<Gf4>(4, &[1, 7, 31, 32, 33, 64, 65]);
    verify_from_rows_for_field::<Gf16>(4, &[1, 15, 31, 32, 33, 65]);
    verify_from_rows_for_field::<Gf256>(5, &[1, 16, 31, 32, 33, 63, 64, 65]);

    // Small prime Residue (1 byte/elem) and 32-bit/64-bit prime fields.
    verify_from_rows_for_field::<F17>(4, &[1, 31, 32, 33, 65]);
    verify_from_rows_for_field::<Mersenne31>(4, &[1, 7, 8, 9, 16, 17]);
    verify_from_rows_for_field::<Goldilocks>(4, &[1, 3, 4, 5, 8, 9, 17]);

    // Extension field QuadMersenne31 (8 bytes/elem).
    verify_from_rows_for_field::<QuadMersenne31>(4, &[1, 3, 4, 5, 8, 9, 17]);
}

#[test]
fn from_apery_values_hermitian_gf16() {
    let limits = Limits::default();

    // Hermitian <4, 5> over GF(16): y^4 + y = x^5 (64 affine points)
    let sg45 = NumericalSemigroup::new(&[4, 5], 16, limits).expect("sg45");
    let one16 = Elem::<Gf16>::ONE;
    let rels45 = AperyRelations::<Gf16>::new(
        &sg45,
        &[
            (1, 1, &[AperyTerm::new(2, 0, one16)]),
            (1, 2, &[AperyTerm::new(3, 0, one16)]),
            (
                1,
                3,
                &[AperyTerm::new(0, 5, one16), AperyTerm::new(1, 0, one16)],
            ),
            (
                2,
                2,
                &[AperyTerm::new(0, 5, one16), AperyTerm::new(1, 0, one16)],
            ),
            (
                2,
                3,
                &[AperyTerm::new(1, 5, one16), AperyTerm::new(2, 0, one16)],
            ),
            (
                3,
                3,
                &[AperyTerm::new(2, 5, one16), AperyTerm::new(3, 0, one16)],
            ),
        ],
        limits,
    )
    .expect("rels45");
    let alg45 = SemigroupAlgebra::from_apery(sg45.clone(), rels45, limits).expect("alg45");

    let mut xs16 = Vec::new();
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
                xs16.push(x);
                y1.push(y);
                y2.push(y * y);
                y3.push(y * y * y);
            }
        }
    }
    assert_eq!(xs16.len(), 64);

    let herm_eval = EvaluationTable::from_apery_values(
        &alg45,
        &xs16,
        &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
        limits,
    )
    .expect("hermitian eval");
    let mut expected_herm = Vec::with_capacity(16);
    for &gamma in sg45.nongaps() {
        let (r, k) = sg45.apery_decompose(gamma).expect("decompose");
        let mut row = Vec::with_capacity(64);
        for p in 0..64 {
            let mut val = match r {
                0 => Elem::<Gf16>::ONE,
                1 => y1[p],
                2 => y2[p],
                _ => y3[p],
            };
            for _ in 0..k {
                val *= xs16[p];
            }
            row.push(val);
        }
        expected_herm.push(row);
    }
    assert_table_layout_and_values(&herm_eval, &expected_herm);

    // Corrupted evaluation violates y^4 + y = x^5 relation -> InvalidEvaluationTable
    let mut bad_y1 = y1.clone();
    bad_y1[7] += Elem::<Gf16>::ONE;
    assert!(matches!(
        EvaluationTable::from_apery_values(
            &alg45,
            &xs16,
            &[bad_y1.as_slice(), y2.as_slice(), y3.as_slice()],
            limits,
        ),
        Err(Error::InvalidEvaluationTable { .. })
    ));
}

#[test]
fn from_apery_values_suzuki_q8() {
    let limits = Limits::default();
    // Suzuki curve over GF(8) (64 affine points (x, y) in GF(8)^2, z = y^4 + x^5, w = x*z + y^2)
    let sg_suz = NumericalSemigroup::new(&[8, 10, 12, 13], 24, limits).expect("suzuki sg");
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
    let mut suz_raw = Vec::new();
    for r1 in 1..8 {
        let (y_1, z_1, w_1) = mask_for_r(r1);
        for r2 in r1..8 {
            let (y_2, z_2, w_2) = mask_for_r(r2);
            suz_raw.push((r1, r2, reduce_suz(y_1 + y_2, z_1 + z_2, w_1 + w_2)));
        }
    }
    let suz_slices: Vec<(usize, usize, &[AperyTerm<Gf8>])> = suz_raw
        .iter()
        .map(|(a, b, v)| (*a, *b, v.as_slice()))
        .collect();
    let rels_suz = AperyRelations::new(&sg_suz, &suz_slices, limits).expect("suzuki rels");
    let alg_suz = SemigroupAlgebra::from_apery(sg_suz, rels_suz, limits).expect("suzuki alg");

    let mut xs8 = Vec::with_capacity(64);
    let mut psis8: [Vec<Elem<Gf8>>; 7] = Default::default();
    for xb in 0..8_u8 {
        let x = Elem::<Gf8>::from_raw(xb);
        let x5 = x * x * x * x * x;
        for yb in 0..8_u8 {
            let y = Elem::<Gf8>::from_raw(yb);
            let z = (y * y * y * y) + x5;
            let w = (x * z) + (y * y);
            xs8.push(x);
            psis8[0].push(z * w); // r=1 (order 25)
            psis8[1].push(y); // r=2 (order 10)
            psis8[2].push(y * z * w); // r=3 (order 35)
            psis8[3].push(z); // r=4 (order 12)
            psis8[4].push(w); // r=5 (order 13)
            psis8[5].push(y * z); // r=6 (order 22)
            psis8[6].push(y * w); // r=7 (order 23)
        }
    }
    let psi_refs: Vec<&[Elem<Gf8>]> = psis8.iter().map(Vec::as_slice).collect();
    let suz_eval = EvaluationTable::from_apery_values(&alg_suz, &xs8, &psi_refs, limits)
        .expect("suzuki 64-pt eval table");
    assert_eq!(suz_eval.basis_count(), 24);
    assert_eq!(suz_eval.point_count(), 64);
}

#[test]
fn from_apery_values_hyperelliptic_and_trivial() {
    let limits = Limits::default();
    // Prime-field hyperelliptic <2, 7> over GF(11): y^2 = x^7 + 1
    let sg27 = NumericalSemigroup::new(&[2, 7], 8, limits).expect("<2,7>");
    let one11 = Elem::<F11>::ONE;
    let rels27 = AperyRelations::<F11>::new(
        &sg27,
        &[(
            1,
            1,
            &[AperyTerm::new(0, 7, one11), AperyTerm::new(0, 0, one11)],
        )],
        limits,
    )
    .expect("rels27");
    let alg27 = SemigroupAlgebra::from_apery(sg27, rels27, limits).expect("alg27");
    let mut xs11 = Vec::new();
    let mut ys11 = Vec::new();
    for x_val in 0..11_u64 {
        let x = Elem::<F11>::from_residue(x_val).expect("f11");
        let rhs = x * x * x * x * x * x * x + one11;
        for y_val in 0..11_u64 {
            let y = Elem::<F11>::from_residue(y_val).expect("f11");
            if y * y == rhs {
                xs11.push(x);
                ys11.push(y);
            }
        }
    }
    assert_ne!(xs11.len(), 0);
    let hyp_eval = EvaluationTable::from_apery_values(&alg27, &xs11, &[ys11.as_slice()], limits)
        .expect("hyperelliptic f11 eval");
    assert_eq!(hyp_eval.basis_count(), 8);

    // 4. Trivial m1 = 1 semigroup (Reed-Solomon) over Mersenne31, Goldilocks, QuadMersenne31.
    let sg1 = NumericalSemigroup::new(&[1], 6, limits).expect("<1>");
    let alg_m31 = SemigroupAlgebra::from_apery(
        sg1.clone(),
        AperyRelations::<Mersenne31>::new(&sg1, &[], limits).expect("rs m31"),
        limits,
    )
    .expect("alg m31");
    let pts_m31: Vec<Elem<Mersenne31>> = (1..=10_u32).map(Elem::<Mersenne31>::from_raw).collect();
    let eval_m31 =
        EvaluationTable::from_apery_values(&alg_m31, &pts_m31, &[], limits).expect("rs m31 eval");
    assert_eq!(eval_m31.eval_at(5, 2), pts_m31[2].pow(5));

    let alg_gl = SemigroupAlgebra::from_apery(
        sg1.clone(),
        AperyRelations::<Goldilocks>::new(&sg1, &[], limits).expect("rs gl"),
        limits,
    )
    .expect("alg gl");
    let pts_gl: Vec<Elem<Goldilocks>> = (1..=7_u64).map(Elem::<Goldilocks>::from_raw).collect();
    let eval_gl =
        EvaluationTable::from_apery_values(&alg_gl, &pts_gl, &[], limits).expect("rs gl eval");
    assert_eq!(eval_gl.eval_at(4, 3), pts_gl[3].pow(4));

    let quad_alg = SemigroupAlgebra::from_apery(
        sg1.clone(),
        AperyRelations::<QuadMersenne31>::new(&sg1, &[], limits).expect("rs qm31"),
        limits,
    )
    .expect("alg qm31");
    let quad_pts: Vec<Elem<QuadMersenne31>> = (1..=6_u32)
        .map(|k| Elem::<QuadMersenne31>::from_raw([k, k + 3]))
        .collect();
    let quad_eval = EvaluationTable::from_apery_values(&quad_alg, &quad_pts, &[], limits)
        .expect("rs qm31 eval");
    assert_eq!(quad_eval.eval_at(3, 4), quad_pts[4].pow(3));
}

#[test]
fn from_affine_points_across_fields() {
    let limits = Limits::default();

    // 1. GF(4)^2 Reed-Muller points via field_equations
    let aq_gf4 =
        AffineQuotient::<Gf4, 2>::field_equations(MonomialOrder::GradedLex, limits).expect("gf4^2");
    let mut pts_gf4 = Vec::new();
    for a in 0..4_u8 {
        for b in 0..4_u8 {
            pts_gf4.push([Elem::<Gf4>::from_raw(a), Elem::<Gf4>::from_raw(b)]);
        }
    }
    let rm_eval = EvaluationTable::from_affine_points(&aq_gf4, &pts_gf4, limits).expect("rm eval");
    assert_eq!(rm_eval.basis_count(), 16);
    assert_eq!(rm_eval.point_count(), 16);

    // 2. GF(2^8) variety x^2 + alpha*y = 0, y^3 + 1 = 0 -> check valid points vs rejected point
    let one256 = Elem::<Gf256>::ONE;
    let alpha256 = Elem::<Gf256>::from_raw(2);
    let g_curve = SparsePolynomial::<Gf256, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([2, 0]),
            coefficient: one256,
        },
        Term {
            exponents: MultiIndex::new([0, 1]),
            coefficient: alpha256,
        },
    ]);
    let g_y = SparsePolynomial::<Gf256, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([0, 3]),
            coefficient: one256,
        },
        Term {
            exponents: MultiIndex::new([0, 0]),
            coefficient: one256,
        },
    ]);
    let gb256 = GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[g_curve, g_y], limits)
        .expect("gb256");
    let aq256 = AffineQuotient::from_groebner(gb256, limits).expect("aq256");
    // y = 1 => x^2 = alpha => x = alpha.sqrt().
    let x_pt = alpha256.sqrt();
    let valid_pts256 = [[x_pt, one256]];
    let ev256 =
        EvaluationTable::from_affine_points(&aq256, &valid_pts256, limits).expect("gf256 variety");
    assert_eq!(ev256.basis_count(), 6);
    // Point not in V(I) is rejected with InvalidEvaluationTable.
    assert!(matches!(
        EvaluationTable::from_affine_points(&aq256, &[[one256, one256]], limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // 3. QuadMersenne31 variety: x^2 + 1 = 0 (solutions x = +-i = [0, 1] and [0, p-1]).
    let i_pos = Elem::<QuadMersenne31>::from_raw([0, 1]);
    let i_neg = i_pos.neg();
    let x2_plus_1 = SparsePolynomial::<QuadMersenne31, 1>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([2]),
            coefficient: Elem::<QuadMersenne31>::ONE,
        },
        Term {
            exponents: MultiIndex::new([0]),
            coefficient: Elem::<QuadMersenne31>::ONE,
        },
    ]);
    let gb_qm =
        GroebnerBasis::from_generators(MonomialOrder::Lex, &[x2_plus_1], limits).expect("gb qm");
    let aq_qm = AffineQuotient::from_groebner(gb_qm, limits).expect("aq qm");
    let ev_qm =
        EvaluationTable::from_affine_points(&aq_qm, &[[i_pos], [i_neg]], limits).expect("qm pts");
    assert_eq!(ev_qm.eval_at(1, 0), i_pos);
    assert_eq!(ev_qm.eval_at(1, 1), i_neg);
}

#[test]
fn from_order_table_across_fields() {
    let limits = Limits::default();
    // End-to-end OrderTable -> EvaluationTable::from_order_table over GF(5) & F_3
    let aq1 = AffineQuotient::<F5, 1>::field_equations(MonomialOrder::Lex, limits).expect("aq1");
    let ot = OrderTable::from_quotient_with_shape(&aq1, 3, 3, 5, limits).expect("ot");
    let pts5: Vec<_> = (0..5_u64)
        .map(|v| Elem::<F5>::from_residue(v).expect("f5"))
        .collect();
    let mut rows5 = Vec::new();
    for deg in 0..5_u32 {
        rows5.push(
            pts5.iter()
                .map(|&x| x.pow(u128::from(deg)))
                .collect::<Vec<_>>(),
        );
    }
    let refs5: Vec<&[Elem<F5>]> = rows5.iter().map(Vec::as_slice).collect();
    let ev_ot = EvaluationTable::from_order_table(&ot, &refs5, limits).expect("from_order_table");
    assert_table_layout_and_values(&ev_ot, &rows5);

    // Relation mismatch in row 4 rejected
    let mut bad_rows = rows5.clone();
    bad_rows[4][1] += Elem::<F5>::ONE;
    let bad_refs: Vec<&[Elem<F5>]> = bad_rows.iter().map(Vec::as_slice).collect();
    assert!(matches!(
        EvaluationTable::from_order_table(&ot, &bad_refs, limits),
        Err(Error::InvalidEvaluationTable { .. })
    ));

    // Also verify from_order_table on Hermitian <3, 4> over F_3: y^3 + y = x^4
    let sg34 = NumericalSemigroup::new(&[3, 4], 7, limits).expect("sg34");
    let one3 = Elem::<F3>::ONE;
    let neg3 = one3.neg();
    let rels34 = AperyRelations::<F3>::new(
        &sg34,
        &[
            (1, 1, &[AperyTerm::new(2, 0, one3)]),
            (
                1,
                2,
                &[AperyTerm::new(0, 4, one3), AperyTerm::new(1, 0, neg3)],
            ),
            (
                2,
                2,
                &[AperyTerm::new(1, 4, one3), AperyTerm::new(2, 0, neg3)],
            ),
        ],
        limits,
    )
    .expect("rels34");
    let alg34 = SemigroupAlgebra::from_apery(sg34, rels34, limits).expect("alg34");
    let ot34 = OrderTable::from_semigroup(&alg34, limits).expect("ot34");
    let two3 = Elem::<F3>::from_residue(2).expect("2");
    // Points on y^3 + y = x^4 over F_3: (0,0), (1,2), (2,2)
    let x3 = [Elem::<F3>::ZERO, one3, two3];
    let y3 = [Elem::<F3>::ZERO, two3, two3];
    let ap34 = EvaluationTable::from_apery_values(
        &alg34,
        &x3,
        &[y3.as_slice(), &[Elem::<F3>::ZERO, one3, one3]],
        limits,
    )
    .expect("ap34");
    let ap34_rows: Vec<Vec<Elem<F3>>> = (0..ap34.basis_count())
        .map(|b| {
            (0..ap34.point_count())
                .map(|p| ap34.eval_at(b, p))
                .collect()
        })
        .collect();
    let ap34_refs: Vec<&[Elem<F3>]> = ap34_rows.iter().map(Vec::as_slice).collect();
    let ot_ev34 = EvaluationTable::from_order_table(&ot34, &ap34_refs, limits).expect("ot34 eval");
    assert_eq!(ot_ev34, ap34);
}
