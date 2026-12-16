//! Fail-closed backend tier verification and cross-field SIMD parity tests.
//!
//! When `ORDER_DOMAIN_REQUIRE_TIER` is set, asserts that `fgf` (and
//! `order_domain::internals` when enabled) resolves the exact requested SIMD
//! tier rather than silently downgrading.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::prime::{Goldilocks, Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use order_domain::bounds::OrderTable;
use order_domain::eval::EvaluationTable;
use order_domain::params::Limits;
use order_domain::quotient::AffineQuotient;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::MonomialOrder;

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf16Small = FiniteField<2, 4, BinaryPoly<0x13>>;
type F17 = FiniteField<17, 1, Residue>;

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::Backend;

    #[cfg(feature = "internals")]
    {
        use order_domain::internals::{
            active_backend, active_backend_for, active_tier_name, active_tier_name_for,
        };

        assert_eq!(active_backend(), fgf::backend());
        assert_eq!(active_tier_name(), fgf::backend().name());
        assert_eq!(active_backend_for::<Gf8B>(), fgf::backend_for::<Gf8B>());
        assert_eq!(active_backend_for::<Gf16>(), fgf::backend_for::<Gf16>());
        assert_eq!(
            active_tier_name_for::<Mersenne31>(),
            fgf::backend_for::<Mersenne31>().name()
        );
        assert_eq!(
            active_backend_for::<Goldilocks>(),
            fgf::backend_for::<Goldilocks>()
        );
        assert_eq!(
            active_backend_for::<QuadMersenne31>(),
            fgf::backend_for::<QuadMersenne31>()
        );
    }

    let Ok(requested) = std::env::var("ORDER_DOMAIN_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown ORDER_DOMAIN_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8B>(),
        tier,
        "Gf8B resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8B>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );

    let expected_prime = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Mersenne31>(),
        expected_prime,
        "Mersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Mersenne31>().name(),
        expected_prime.name()
    );
    assert_eq!(
        fgf::backend_for::<Goldilocks>(),
        expected_prime,
        "Goldilocks resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Goldilocks>().name(),
        expected_prime.name()
    );
    assert_eq!(
        fgf::backend_for::<QuadMersenne31>(),
        expected_prime,
        "QuadMersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<QuadMersenne31>().name(),
        expected_prime.name()
    );

    let expected_residue = match tier {
        Backend::V4x => Backend::V4x,
        Backend::V3GfniCrypto | Backend::V3 => Backend::V3,
        _ => Backend::Scalar,
    };
    assert_eq!(
        fgf::backend_for::<F17>(),
        expected_residue,
        "F17 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<F17>().name(),
        expected_residue.name()
    );
    assert_eq!(fgf::backend_for::<Gf16Small>(), Backend::Scalar);

    #[cfg(feature = "internals")]
    {
        assert_eq!(order_domain::internals::active_backend(), tier);
        assert_eq!(order_domain::internals::active_tier_name(), requested);
        assert_eq!(order_domain::internals::active_backend_for::<Gf8B>(), tier);
        assert_eq!(order_domain::internals::active_backend_for::<Gf16>(), tier);
    }
}

fn check_rs_evaluation_and_order_table<F: FieldBuffer>(point_count: usize) {
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[1], 8, limits).expect("<1>");
    let rels = AperyRelations::<F>::new(&sg, &[], limits).expect("rs rels");
    let alg = SemigroupAlgebra::from_apery(sg, rels, limits).expect("rs alg");
    let ot = OrderTable::from_semigroup(&alg, limits).expect("rs order table");

    let xs: Vec<Elem<F>> = (0..point_count)
        .map(|i| Elem::<F>::from_index((i as u128 * 7 + 1) % F::ORDER).expect("index fits field"))
        .collect();
    let eval_apery =
        EvaluationTable::from_apery_values(&alg, &xs, &[], limits).expect("eval from apery");

    let mut rows = Vec::with_capacity(8);
    for deg in 0..8_u128 {
        rows.push(xs.iter().map(|&x| x.pow(deg)).collect::<Vec<_>>());
    }
    let row_refs: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
    let eval_ot = EvaluationTable::from_order_table(&ot, &row_refs, limits).expect("eval from ot");
    assert_eq!(eval_apery, eval_ot);

    for (b, row) in rows.iter().enumerate() {
        for (p, &expected) in row.iter().enumerate() {
            assert_eq!(eval_apery.eval_at(b, p), expected);
        }
    }

    // Verify compatibility with fgf::ops dot_product and mul_into_gather_offsets across wide rows.
    let word: Vec<Elem<F>> = (0..point_count)
        .map(|i| Elem::<F>::from_index((i as u128 * 11 + 3) % F::ORDER).expect("index fits field"))
        .collect();
    let word_bytes = fgf::ops::pack_to_vec::<F>(&word);
    for (b, row) in rows.iter().enumerate() {
        let expected: Elem<F> = row
            .iter()
            .zip(&word)
            .fold(Elem::<F>::ZERO, |acc, (&a, &w)| acc + a * w);
        let got = fgf::ops::dot_product::<F>(eval_apery.basis_row(b), &word_bytes);
        assert_eq!(got, expected);
    }

    let coeffs = [
        Elem::<F>::ONE,
        Elem::<F>::from_index(2 % F::ORDER).expect("c1"),
        Elem::<F>::from_index(5 % F::ORDER).expect("c2"),
    ];
    let pitch = u32::try_from(eval_apery.pitch_bytes()).expect("pitch fits u32");
    let offsets = [0, pitch, 2 * pitch];
    let mut gathered = vec![0_u8; point_count * F::BYTES];
    fgf::ops::mul_into_gather_offsets::<F>(&mut gathered, &coeffs, &offsets, eval_apery.region());
    for (p, chunk) in gathered.chunks_exact(F::BYTES).enumerate() {
        let expected = coeffs[0] * rows[0][p] + coeffs[1] * rows[1][p] + coeffs[2] * rows[2][p];
        assert_eq!(F::decode(chunk), expected);
    }
}

#[test]
fn cross_field_active_tier_bit_exactness() {
    let limits = Limits::default();

    // Span >64-byte SIMD lanes and scalar tails across all core field families.
    check_rs_evaluation_and_order_table::<Gf8B>(67);
    check_rs_evaluation_and_order_table::<Gf16>(35);
    check_rs_evaluation_and_order_table::<Gf16Small>(65);
    check_rs_evaluation_and_order_table::<F17>(67);
    check_rs_evaluation_and_order_table::<Mersenne31>(19);
    check_rs_evaluation_and_order_table::<Goldilocks>(11);
    check_rs_evaluation_and_order_table::<QuadMersenne31>(11);

    // Cross-tier AffineQuotient + EvaluationTable parity on Hermitian <4, 5> over GF(16)
    let sg = NumericalSemigroup::new(&[4, 5], 16, limits).expect("sg");
    let one16 = Elem::<Gf16Small>::ONE;
    let rels = AperyRelations::<Gf16Small>::new(
        &sg,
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
    .expect("rels");
    let alg = SemigroupAlgebra::from_apery(sg.clone(), rels, limits).expect("alg");
    let ot = OrderTable::from_semigroup(&alg, limits).expect("ot");

    let mut xs = Vec::new();
    let mut y1 = Vec::new();
    let mut y2 = Vec::new();
    let mut y3 = Vec::new();
    for xb in 0..16_u8 {
        let x = Elem::<Gf16Small>::from_raw(xb);
        let x5 = x * x * x * x * x;
        for yb in 0..16_u8 {
            let y = Elem::<Gf16Small>::from_raw(yb);
            if y * y * y * y + y == x5 {
                xs.push(x);
                y1.push(y);
                y2.push(y * y);
                y3.push(y * y * y);
            }
        }
    }
    let eval = EvaluationTable::from_apery_values(
        &alg,
        &xs,
        &[y1.as_slice(), y2.as_slice(), y3.as_slice()],
        limits,
    )
    .expect("hermitian eval");
    assert_eq!(eval.basis_count(), ot.row_count());
    assert_eq!(eval.point_count(), 64);

    // Verify 1D field_equations AffineQuotient + EvaluationTable::from_affine_points on F17
    let aq17 = AffineQuotient::<F17, 1>::field_equations(MonomialOrder::Lex, limits).expect("aq17");
    let pts17: Vec<[Elem<F17>; 1]> = (0..17_u64)
        .map(|v| [Elem::<F17>::from_residue(v).expect("f17")])
        .collect();
    let ev17 = EvaluationTable::from_affine_points(&aq17, &pts17, limits).expect("ev17");
    assert_eq!(ev17.basis_count(), 17);
    assert_eq!(ev17.point_count(), 17);

    #[cfg(feature = "internals")]
    {
        assert_eq!(
            eval.pitch_bytes() % order_domain::internals::EVALUATION_ROW_ALIGN_BYTES,
            0
        );
        assert_eq!(
            order_domain::internals::brute_force_semigroup_nu(&sg, 20),
            sg.nu(20)
        );
    }
}
