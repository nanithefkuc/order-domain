//! Integration tests for numerical semigroups, Apéry module relations,
//! general generator CSR algebras, and improved Feng–Rao check masks.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use std::collections::BTreeMap;

use fgf::binary::Polynomial;
use fgf::prime::Residue;
use fgf::{Elem, Field, FiniteField};
use order_domain::error::Error;
use order_domain::params::Limits;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};

type Gf4 = FiniteField<2, 2, Polynomial<7>>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
type F7 = FiniteField<7, 1, Residue>;
type F11 = FiniteField<11, 1, Residue>;

fn brute_force_elements(gens: &[usize], max_value: usize) -> Vec<usize> {
    let mut reachable = vec![false; max_value + 1];
    reachable[0] = true;
    for v in 0..=max_value {
        if reachable[v] {
            for &g in gens {
                if g > 0 && v + g <= max_value {
                    reachable[v + g] = true;
                }
            }
        }
    }
    reachable
        .into_iter()
        .enumerate()
        .filter_map(|(v, ok)| ok.then_some(v))
        .collect()
}

fn brute_force_nu(sg: &NumericalSemigroup, value: usize) -> usize {
    (0..=value)
        .filter(|&u| sg.contains(u) && sg.contains(value - u))
        .count()
}

fn verify_apery_csr_equivalence<F: Field>(alg: &SemigroupAlgebra<F>) {
    let limits = Limits::default();
    let csr = alg
        .to_general_algebra(limits)
        .expect("Apéry algebra must convert to CSR");
    assert!(alg.apery_relations().is_some());
    assert!(alg.generator_csr().is_none());
    assert!(csr.apery_relations().is_none());
    assert!(csr.generator_csr().is_some());

    let sg = alg.semigroup();
    let horizon = alg.horizon_count();
    let max_val = sg.nongap(horizon - 1);

    for i in 0..horizon {
        for j in 0..horizon {
            let order_sum = sg.nongap(i) + sg.nongap(j);
            if order_sum <= max_val {
                let prod_apery = alg.multiply_basis(i, j).expect("apery product");
                let prod_csr = csr.multiply_basis(i, j).expect("csr product");
                assert_eq!(prod_apery, prod_csr, "product mismatch at ({i}, {j})");
                assert_ne!(prod_apery.len(), 0);
                assert_eq!(sg.index_of(order_sum), Some(prod_apery[0].0));
                assert_eq!(alg.leading_coeff(i, j), Some(prod_apery[0].1));
                assert_eq!(csr.leading_coeff(i, j), Some(prod_csr[0].1));
            } else {
                assert_eq!(alg.leading_coeff(i, j), None);
                assert_eq!(csr.leading_coeff(i, j), None);
                assert!(matches!(
                    alg.multiply_basis(i, j),
                    Err(Error::InvalidRelation { .. })
                ));
                assert!(matches!(
                    csr.multiply_basis(i, j),
                    Err(Error::InvalidRelation { .. })
                ));
            }
        }
    }

    if horizon >= 4 {
        let one = Elem::<F>::ONE;
        let lhs = [(1, one), (2, one)];
        let rhs = [(0, one), (1, one)];
        let lin_a = alg
            .multiply_linear_combinations(&lhs, &rhs)
            .expect("apery linear mul");
        let lin_c = csr
            .multiply_linear_combinations(&lhs, &rhs)
            .expect("csr linear mul");
        assert_eq!(lin_a, lin_c);
    }
}

fn hermitian_45_relations<F: Field>() -> Vec<(usize, usize, Vec<AperyTerm<F>>)> {
    let one = Elem::<F>::ONE;
    vec![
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
    ]
}

fn suzuki_apery_relations() -> (NumericalSemigroup, AperyRelations<Gf8>) {
    // Suzuki curve over GF(8): y^8 + y = x^2 (x^8 + x) with generators <8, 10, 12, 13>.
    // Functions: x (8), y (10), z = y^4 + x^5 (12), w = x*z + y^2 (13).
    // Defining quadratic reductions:
    //   y^2 = x*z + w, z^2 = x^3 + y, w^2 = x^2*y + z.
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[8, 10, 12, 13], 36, limits).expect("suzuki semigroup");
    assert_eq!(sg.multiplicity(), 8);
    assert_eq!(sg.genus(), 14);
    assert_eq!(sg.conductor(), 28);
    assert_eq!(sg.frobenius_number(), Some(27));
    assert_eq!(sg.apery_set(), &[0, 25, 10, 35, 12, 13, 22, 23]);

    // Map residue r in 0..8 -> (deg_y, deg_z, deg_w) in {0, 1}^3.
    let mask_for_residue = |r: usize| -> (usize, usize, usize) {
        match r {
            0 => (0, 0, 0),
            1 => (0, 1, 1), // z*w: 12 + 13 = 25
            2 => (1, 0, 0), // y: 10
            3 => (1, 1, 1), // y*z*w: 35
            4 => (0, 1, 0), // z: 12
            5 => (0, 0, 1), // w: 13
            6 => (1, 1, 0), // y*z: 22
            7 => (1, 0, 1), // y*w: 23
            _ => unreachable!(),
        }
    };
    let residue_for_mask = |ey: usize, ez: usize, ew: usize| -> usize {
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

    // Reduce x^k * y^ey * z^ez * w^ew over F_2 (characteristic 2).
    let reduce_monomial = |init_ey: usize, init_ez: usize, init_ew: usize| -> Vec<AperyTerm<Gf8>> {
        let mut counts: BTreeMap<(usize, usize, usize, usize), u8> = BTreeMap::new();
        counts.insert((0, init_ey, init_ez, init_ew), 1);

        loop {
            let reducible = counts
                .iter()
                .find(|&(&(_kx, ey, ez, ew), &c)| c & 1 == 1 && (ey >= 2 || ez >= 2 || ew >= 2))
                .map(|(&k, _)| k);
            let Some((kx, ey, ez, ew)) = reducible else {
                break;
            };
            counts.remove(&(kx, ey, ez, ew));
            let replacements = if ey >= 2 {
                [
                    (kx + 1, ey - 2, ez + 1, ew), // x*z
                    (kx, ey - 2, ez, ew + 1),     // w
                ]
            } else if ez >= 2 {
                [
                    (kx + 3, ey, ez - 2, ew), // x^3
                    (kx, ey + 1, ez - 2, ew), // y
                ]
            } else {
                [
                    (kx + 2, ey + 1, ez, ew - 2), // x^2*y
                    (kx, ey, ez + 1, ew - 2),     // z
                ]
            };
            for term in replacements {
                let entry = counts.entry(term).or_insert(0);
                *entry ^= 1;
            }
        }

        let one = Elem::<Gf8>::ONE;
        counts
            .into_iter()
            .filter(|&(_, parity)| parity & 1 == 1)
            .map(|((kx, ey, ez, ew), _)| AperyTerm::new(residue_for_mask(ey, ez, ew), kx, one))
            .collect()
    };

    let mut raw_pairs = Vec::new();
    for r1 in 1..8 {
        let (y1, z1, w1) = mask_for_residue(r1);
        for r2 in r1..8 {
            let (y2, z2, w2) = mask_for_residue(r2);
            raw_pairs.push((r1, r2, reduce_monomial(y1 + y2, z1 + z2, w1 + w2)));
        }
    }
    let slices: Vec<(usize, usize, &[AperyTerm<Gf8>])> = raw_pairs
        .iter()
        .map(|(r1, r2, terms)| (*r1, *r2, terms.as_slice()))
        .collect();
    let rels = AperyRelations::new(&sg, &slices, limits).expect("suzuki Apery relations");
    (sg, rels)
}

#[test]
fn hermitian_45_over_gf4_and_gf16() {
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[4, 5], 20, limits).expect("<4,5>");
    assert_eq!(sg.generators(), &[4, 5]);
    assert_eq!(sg.multiplicity(), 4);
    assert_eq!(sg.genus(), 6);
    assert_eq!(sg.conductor(), 12);
    assert_eq!(sg.frobenius_number(), Some(11));
    assert_eq!(sg.apery_set(), &[0, 5, 10, 15]);
    assert_eq!(
        sg.elements_up_to(40, limits).expect("elements"),
        brute_force_elements(&[4, 5], 40)
    );
    for s in 0..=45 {
        assert_eq!(sg.nu(s), brute_force_nu(&sg, s), "nu({s}) mismatch");
    }

    // GF(4) Hermitian <4,5> algebra
    let raw_gf4 = hermitian_45_relations::<Gf4>();
    let slices_gf4: Vec<(usize, usize, &[AperyTerm<Gf4>])> = raw_gf4
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_gf4 = AperyRelations::new(&sg, &slices_gf4, limits).expect("gf4 <4,5>");
    let alg_gf4 = SemigroupAlgebra::from_apery(sg.clone(), rels_gf4, limits).expect("alg gf4");
    verify_apery_csr_equivalence(&alg_gf4);

    // GF(16) Hermitian <4,5> algebra
    let raw_gf16 = hermitian_45_relations::<Gf16>();
    let slices_gf16: Vec<(usize, usize, &[AperyTerm<Gf16>])> = raw_gf16
        .iter()
        .map(|(a, b, t)| (*a, *b, t.as_slice()))
        .collect();
    let rels_gf16 = AperyRelations::new(&sg, &slices_gf16, limits).expect("gf16 <4,5>");
    let alg_gf16 = SemigroupAlgebra::from_apery(sg.clone(), rels_gf16, limits).expect("alg gf16");
    verify_apery_csr_equivalence(&alg_gf16);

    // Improved Feng-Rao check masks on <4, 5>
    for target_d in 1..=10 {
        let mask = sg
            .improved_check_mask(20, target_d, limits)
            .expect("improved mask");
        assert!(sg.feng_rao_distance(&mask) >= target_d);
        for &idx in mask.known_indices() {
            assert!(sg.nu(sg.nongap(idx)) < target_d);
        }
    }
    let mask_d5 = sg.improved_check_mask(10, 5, limits).expect("tilde C(5)");
    assert_eq!(mask_d5.known_indices(), &[0, 1, 2, 3, 4, 5, 6, 9]);
    assert_eq!(sg.feng_rao_distance(&mask_d5), 5);
}

#[test]
fn klein_quartic_357_over_gf8_and_f7() {
    let limits = Limits::default();
    // Klein quartic X^3 Y + Y^3 Z + Z^3 X = 0 at a flex: Weierstrass semigroup <3, 5, 7>.
    // Functions with poles only at P1=[1:0:0]: x = X/Y (3), psi_2 = XZ/Y^2 (5), psi_1 = XZ^2/Y^3 (7).
    // Universal relations: psi_1^2 = -x^3*psi_2 - psi_1, psi_1*psi_2 = -x^4 - psi_2, psi_2^2 = x*psi_1.
    let sg = NumericalSemigroup::from_generators(&[3, 5, 7], limits).expect("klein <3,5,7>");
    assert_eq!(sg.generators(), &[3, 5, 7]);
    assert_eq!(sg.multiplicity(), 3);
    assert_eq!(sg.genus(), 3);
    assert_eq!(sg.conductor(), 5);
    assert_eq!(sg.frobenius_number(), Some(4));
    assert_eq!(sg.apery_set(), &[0, 7, 5]);
    assert_eq!(
        sg.elements_up_to(25, limits).expect("klein elems"),
        brute_force_elements(&[3, 5, 7], 25)
    );

    let sg_wide = NumericalSemigroup::new(&[3, 5, 7], 16, limits).expect("klein wide");
    let one8 = Elem::<Gf8>::ONE;
    let rels8 = AperyRelations::<Gf8>::new(
        &sg_wide,
        &[
            (
                1,
                1,
                &[AperyTerm::new(2, 3, one8), AperyTerm::new(1, 0, one8)],
            ),
            (
                1,
                2,
                &[AperyTerm::new(0, 4, one8), AperyTerm::new(2, 0, one8)],
            ),
            (2, 2, &[AperyTerm::new(1, 1, one8)]),
        ],
        limits,
    )
    .expect("klein gf8 rels");
    let alg8 = SemigroupAlgebra::from_apery(sg_wide.clone(), rels8, limits).expect("klein alg8");
    verify_apery_csr_equivalence(&alg8);

    let one7 = Elem::<F7>::ONE;
    let neg7 = one7.neg();
    let rels7 = AperyRelations::<F7>::new(
        &sg_wide,
        &[
            (
                1,
                1,
                &[AperyTerm::new(2, 3, neg7), AperyTerm::new(1, 0, neg7)],
            ),
            (
                1,
                2,
                &[AperyTerm::new(0, 4, neg7), AperyTerm::new(2, 0, neg7)],
            ),
            (2, 2, &[AperyTerm::new(1, 1, one7)]),
        ],
        limits,
    )
    .expect("klein f7 rels");
    let alg7 = SemigroupAlgebra::from_apery(sg_wide.clone(), rels7, limits).expect("klein alg7");
    verify_apery_csr_equivalence(&alg7);

    let mask = sg_wide
        .improved_check_mask(12, 4, limits)
        .expect("klein mask");
    assert_eq!(sg_wide.feng_rao_distance(&mask), 4);
    assert!(mask.check_count() < 12);
}

#[test]
fn suzuki_8_10_12_13_over_gf8() {
    let (sg, rels) = suzuki_apery_relations();
    assert_eq!(rels.pair_count(), 28);
    assert_eq!(
        sg.elements_up_to(50, Limits::default()).expect("elems"),
        brute_force_elements(&[8, 10, 12, 13], 50)
    );
    for s in 0..=45 {
        assert_eq!(sg.nu(s), brute_force_nu(&sg, s), "suzuki nu({s})");
    }

    let alg = SemigroupAlgebra::from_apery(sg.clone(), rels, Limits::default()).expect("suzuki");
    verify_apery_csr_equivalence(&alg);

    // Suzuki improved check mask for d_FR = 8 inside conductor + margin horizon
    let mask = sg
        .improved_check_mask(32, 8, Limits::default())
        .expect("suzuki improved");
    assert_eq!(sg.feng_rao_distance(&mask), 8);
    for idx in 0..32 {
        assert_eq!(mask.contains(idx), sg.nu(sg.nongap(idx)) < 8);
    }
}

#[test]
fn miura_kamiya_c35_and_hyperelliptic_27() {
    let limits = Limits::default();

    // Miura-Kamiya C_{3,5}: y^3 + y = x^5 over GF(16) -> <3, 5>, g = 4, c = 8.
    let sg35 = NumericalSemigroup::new(&[3, 5], 16, limits).expect("<3,5>");
    assert_eq!(sg35.genus(), 4);
    assert_eq!(sg35.conductor(), 8);
    assert_eq!(sg35.frobenius_number(), Some(7));
    assert_eq!(sg35.apery_set(), &[0, 10, 5]);
    let one16 = Elem::<Gf16>::ONE;
    let rels35 = AperyRelations::<Gf16>::new(
        &sg35,
        &[
            // psi_1 = y^2 (order 10), psi_2 = y (order 5)
            // psi_1^2 = y^4 = x^5*y + y^2 = x^5*psi_2 + psi_1
            (
                1,
                1,
                &[AperyTerm::new(2, 5, one16), AperyTerm::new(1, 0, one16)],
            ),
            // psi_1*psi_2 = y^3 = x^5 + y
            (
                1,
                2,
                &[AperyTerm::new(0, 5, one16), AperyTerm::new(2, 0, one16)],
            ),
            // psi_2^2 = y^2 = psi_1
            (2, 2, &[AperyTerm::new(1, 0, one16)]),
        ],
        limits,
    )
    .expect("c35");
    let alg35 = SemigroupAlgebra::from_apery(sg35, rels35, limits).expect("alg35");
    verify_apery_csr_equivalence(&alg35);

    // Hyperelliptic <2, 7>: y^2 = x^7 + 1 over GF(11) -> g = 3, c = 6.
    let sg27 = NumericalSemigroup::new(&[2, 7], 16, limits).expect("<2,7>");
    assert_eq!(sg27.multiplicity(), 2);
    assert_eq!(sg27.genus(), 3);
    assert_eq!(sg27.conductor(), 6);
    assert_eq!(sg27.frobenius_number(), Some(5));
    assert_eq!(sg27.apery_set(), &[0, 7]);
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
    .expect("hyperelliptic");
    let alg27 = SemigroupAlgebra::from_apery(sg27.clone(), rels27, limits).expect("alg27");
    verify_apery_csr_equivalence(&alg27);

    // Verify improved Feng-Rao mask saves parity checks vs contiguous mask for <2, 7>.
    let cont = order_domain::bounds::CheckMask::contiguous(10).expect("cont");
    let d_cont = sg27.feng_rao_distance(&cont);
    let imp = sg27
        .improved_check_mask(16, d_cont, limits)
        .expect("improved hyperelliptic");
    assert!(imp.check_count() <= cont.check_count());
    assert_eq!(sg27.feng_rao_distance(&imp), d_cont);
}

#[test]
fn general_csr_from_generator_products_and_error_cases() {
    let limits = Limits::default();
    let sg = NumericalSemigroup::new(&[2, 3], 6, limits).expect("<2,3>");
    let one = Elem::<F7>::ONE;
    let two = Elem::<F7>::from_residue(2).expect("f7");
    let three = Elem::<F7>::from_residue(3).expect("f7");

    // Unnormalized basis on y^2 = x^3 + 1: phi_0=1, phi_1=x, phi_2=y, phi_3=2x^2, phi_4=3xy, phi_5=x^3.
    let inv2 = two.inv(); // 4
    let inv3 = three.inv(); // 5
    let alg = SemigroupAlgebra::<F7>::from_generator_products(
        sg,
        &[
            (1, 0, &[(1, one)]),
            (1, 1, &[(3, inv2)]), // x * x = 4 * (2x^2)
            (1, 2, &[(4, inv3)]), // x * y = 5 * (3xy)
            (1, 3, &[(5, two)]),  // x * (2x^2) = 2 * x^3
            (2, 0, &[(2, one)]),
            (2, 1, &[(4, inv3)]),
            (2, 2, &[(5, one), (0, one)]),
        ],
        limits,
    )
    .expect("scaled csr");
    // phi_3 * phi_2 = (2x^2) * y = 2 * x * (xy) -> order 7 > max_val(6)
    assert!(matches!(
        alg.multiply_basis(3, 2),
        Err(Error::InvalidRelation { .. })
    ));
    // phi_1 * phi_3 = phi_3 * phi_1 = 2 * phi_5
    assert_eq!(alg.multiply_basis(1, 3).expect("1*3"), vec![(5, two)]);
    assert_eq!(alg.multiply_basis(3, 1).expect("3*1"), vec![(5, two)]);
    assert_eq!(alg.decomposition_step(3).expect("step 3").predecessor(), 1);
    assert_eq!(
        alg.decomposition_step(3).expect("step 3").leading_coeff(),
        inv2
    );

    // Reject non-coprime generators and missing/non-associative relations.
    assert!(matches!(
        NumericalSemigroup::new(&[4, 6], 8, limits),
        Err(Error::InvalidSemigroup { .. })
    ));
    assert!(matches!(
        NumericalSemigroup::new(&[4, 5], 10, limits)
            .and_then(|s| { AperyRelations::<F7>::new(&s, &[], limits) }),
        Err(Error::InvalidRelation { .. })
    ));
}
