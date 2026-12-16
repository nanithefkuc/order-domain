//! Integration tests for `CheckMask`, `OrderTable` (well-behaving and weakly
//! well-behaving), Feng–Rao distance bounds vs brute-force cell pair counts,
//! semigroup/quotient adapters, and `Limits` enforcement.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use fgf::binary::Polynomial;
use fgf::prime::Residue;
use fgf::{Elem, Field, FiniteField};
use order_domain::bounds::{CheckMask, OrderKind, OrderTable};
use order_domain::error::Error;
use order_domain::params::Limits;
use order_domain::quotient::{AffineQuotient, GroebnerBasis};
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::{MonomialOrder, MultiIndex, SparsePolynomial, Term};

type Gf4 = FiniteField<2, 2, Polynomial<7>>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
type F5 = FiniteField<5, 1, Residue>;

fn assert_matches_brute_force_pairs<F: Field>(table: &OrderTable<F>) {
    let horizon = table.syndrome_horizon();
    assert_eq!(table.horizon(), horizon);

    let mut max_nu = 0_usize;
    for stage in 0..horizon {
        let mut expected_pairs = Vec::new();
        for i in 0..table.row_count() {
            for j in 0..table.col_count() {
                if table.cell_order(i, j) == Some(stage) {
                    expected_pairs.push((
                        u32::try_from(i).expect("row fits u32"),
                        u32::try_from(j).expect("col fits u32"),
                    ));
                }
            }
        }
        assert_eq!(table.stage_cells(stage), expected_pairs.as_slice());
        assert_eq!(table.nu(stage), expected_pairs.len());
        max_nu = max_nu.max(expected_pairs.len());
    }
    assert_eq!(table.stage_cells(horizon), &[]);
    assert_eq!(table.nu(horizon + 5), 0);

    // Exhaustively check Feng-Rao distances for contiguous and alternating masks.
    let brute_fr = |mask: &CheckMask| -> usize {
        (0..horizon)
            .filter(|&u| !mask.contains(u))
            .map(|u| {
                (0..table.row_count())
                    .flat_map(|i| (0..table.col_count()).map(move |j| (i, j)))
                    .filter(|&(i, j)| table.cell_order(i, j) == Some(u))
                    .count()
            })
            .min()
            .unwrap_or(max_nu + 1)
    };

    let empty = CheckMask::empty();
    assert_eq!(table.feng_rao_distance(&empty), brute_fr(&empty));

    for k in 0..=horizon {
        let cont = CheckMask::contiguous(k).expect("contiguous");
        assert_eq!(table.feng_rao_distance(&cont), brute_fr(&cont));
    }

    let even_indices: Vec<usize> = (0..horizon).filter(|u| u % 2 == 0).collect();
    let alt = CheckMask::from_indices(horizon, &even_indices).expect("even mask");
    assert_eq!(table.feng_rao_distance(&alt), brute_fr(&alt));

    let bool_vec: Vec<bool> = (0..horizon).map(|u| u % 3 != 0).collect();
    let mod3 = CheckMask::from_mask(&bool_vec).expect("bool mask");
    assert_eq!(table.feng_rao_distance(&mod3), brute_fr(&mod3));
}

#[test]
fn well_behaving_and_weakly_well_behaving_order_tables() {
    let limits = Limits::default();
    let one = Elem::<F5>::ONE;
    let two = Elem::<F5>::from_residue(2).expect("2");
    let three = Elem::<F5>::from_residue(3).expect("3");
    let four = Elem::<F5>::from_residue(4).expect("4");

    // 1. Asymmetric 3x2 Weakly Well-Behaving table:
    // Row 0: [2, 0], Row 1: [3, 1], Row 2: [None, 4]
    // Strictly row-monotone down each column (col 0: 2<3, then absent; col 1: 0<1<4),
    // distinct orders in every row, non-monotone across columns.
    let cells_wwb = [
        Some((2, two, &[(0_u32, four)][..])),
        Some((0, one, &[])),
        Some((3, three, &[(2, one), (0, two)])),
        Some((1, four, &[(0, three)])),
        None,
        Some((4, one, &[(1, two)])),
    ];
    let wwb = OrderTable::from_cells(3, 2, 5, &cells_wwb, limits).expect("wwb 3x2");
    assert_eq!(wwb.kind(), OrderKind::WeaklyWellBehaving);
    assert_eq!(wwb.row_count(), 3);
    assert_eq!(wwb.col_count(), 2);
    assert_eq!(wwb.cell_expansion(1, 0), (three, &[(0, two), (2, one)][..]));
    assert_matches_brute_force_pairs(&wwb);

    // Identical table built via from_csr matches PartialEq/Eq.
    let wwb_csr = OrderTable::from_csr(
        3,
        2,
        5,
        &[Some(2), Some(0), Some(3), Some(1), None, Some(4)],
        &[
            Some(two),
            Some(one),
            Some(three),
            Some(four),
            None,
            Some(one),
        ],
        &[0, 1, 1, 3, 4, 4, 5],
        &[(0, four), (2, one), (0, two), (0, three), (1, two)],
        limits,
    )
    .expect("wwb csr");
    assert_eq!(wwb, wwb_csr);

    // 2. Well-behaving table with trailing absent cells.
    let wb_cells = [
        Some((0, one, &[][..])),
        Some((1, two, &[])),
        Some((2, three, &[])),
        Some((1, two, &[])),
        Some((3, four, &[(1, one)])),
        None,
    ];
    let wb = OrderTable::from_cells(2, 3, 4, &wb_cells, limits).expect("wb 2x3");
    assert_eq!(wb.kind(), OrderKind::WellBehaving);
    assert_matches_brute_force_pairs(&wb);

    // 3. Invalid order tables rejected with InvalidOrderTable.
    // Non-row-monotone (col 1 has 1 then 1)
    assert!(matches!(
        OrderTable::from_cells(
            2,
            2,
            3,
            &[
                Some((0, one, &[][..])),
                Some((1, one, &[])),
                Some((2, one, &[])),
                Some((1, one, &[])),
            ],
            limits,
        ),
        Err(Error::InvalidOrderTable { .. })
    ));
    // Duplicate order within row 0
    assert!(matches!(
        OrderTable::from_cells(
            2,
            2,
            3,
            &[
                Some((0, one, &[][..])),
                Some((0, one, &[])),
                Some((1, one, &[])),
                Some((2, one, &[])),
            ],
            limits,
        ),
        Err(Error::InvalidOrderTable { .. })
    ));
}

#[test]
fn order_table_from_semigroup_hermitian_and_klein() {
    let limits = Limits::default();

    // Hermitian <4, 5> over GF(16)
    let sg45 = NumericalSemigroup::new(&[4, 5], 16, limits).expect("<4,5>");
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
    let alg_apery = SemigroupAlgebra::from_apery(sg45.clone(), rels45, limits).expect("alg45");
    let alg_csr = alg_apery.to_general_algebra(limits).expect("csr45");

    let ot_apery = OrderTable::from_semigroup(&alg_apery, limits).expect("ot apery");
    let ot_csr = OrderTable::from_semigroup(&alg_csr, limits).expect("ot csr");
    assert_eq!(ot_apery, ot_csr);
    assert_eq!(ot_apery.kind(), OrderKind::WellBehaving);
    assert_matches_brute_force_pairs(&ot_apery);

    // Every stage u's nu(u) on the full Hermitian OrderTable equals semigroup.nu(nongap(u))!
    for u in 0..ot_apery.syndrome_horizon() {
        assert_eq!(ot_apery.nu(u), sg45.nu(sg45.nongap(u)));
    }

    // Improved check mask distance consistency across OrderTable and NumericalSemigroup
    let imp = sg45.improved_check_mask(16, 5, limits).expect("imp5");
    assert!(ot_apery.feng_rao_distance(&imp) >= 5);

    // Klein <3, 5, 7> over GF(8) with restricted shape
    let sg357 = NumericalSemigroup::new(&[3, 5, 7], 12, limits).expect("klein");
    let one8 = Elem::<Gf8>::ONE;
    let rels357 = AperyRelations::<Gf8>::new(
        &sg357,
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
    .expect("klein rels");
    let alg357 = SemigroupAlgebra::from_apery(sg357, rels357, limits).expect("alg357");
    let ot_klein =
        OrderTable::from_semigroup_with_shape(&alg357, 8, 8, 12, limits).expect("klein sub");
    assert_eq!(ot_klein.kind(), OrderKind::WellBehaving);
    assert_matches_brute_force_pairs(&ot_klein);
}

#[test]
fn order_table_from_quotient_and_limits_enforcement() {
    let limits = Limits::default();
    let one4 = Elem::<Gf4>::ONE;

    // 1. Hermitian curve y^2 + y = x^3 over GF(4) intersected with x^4 = x, y^4 = y
    let curve = SparsePolynomial::<Gf4, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([0, 2]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([0, 1]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([3, 0]),
            coefficient: one4,
        },
    ]);
    let fx = SparsePolynomial::<Gf4, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([4, 0]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([1, 0]),
            coefficient: one4,
        },
    ]);
    let fy = SparsePolynomial::<Gf4, 2>::from_terms(vec![
        Term {
            exponents: MultiIndex::new([0, 4]),
            coefficient: one4,
        },
        Term {
            exponents: MultiIndex::new([0, 1]),
            coefficient: one4,
        },
    ]);
    let gb =
        GroebnerBasis::from_generators(MonomialOrder::Weighted([2, 3]), &[curve, fx, fy], limits)
            .expect("hermitian gb");
    let aq = AffineQuotient::from_groebner(gb, limits).expect("aq");
    assert_eq!(aq.grid().len(), 8);

    // 3x4 prefix [1, x, y] x [1, x, y, x^2] stays below x^4 wraparound and yields a WB table!
    let ot_prefix =
        OrderTable::from_quotient_with_shape(&aq, 3, 4, 8, limits).expect("hermitian prefix");
    assert_eq!(ot_prefix.kind(), OrderKind::WellBehaving);
    assert_eq!(ot_prefix.cell_expansion(2, 2), (one4, &[(2_u32, one4)][..]));
    assert_matches_brute_force_pairs(&ot_prefix);

    // Full 8x8 quotient wraps x^4 = x, which violates strict row monotonicity.
    assert!(matches!(
        OrderTable::from_quotient(&aq, limits),
        Err(Error::InvalidOrderTable { .. })
    ));

    // 2. Limits enforcement
    assert!(matches!(
        OrderTable::from_quotient_with_shape(&aq, 3, 4, 8, limits.with_max_horizon(6)),
        Err(Error::ResourceLimit {
            resource: "horizon",
            ..
        })
    ));
    assert!(matches!(
        OrderTable::from_quotient_with_shape(&aq, 3, 4, 8, limits.with_max_relations(3)),
        Err(Error::ResourceLimit {
            resource: "relations",
            ..
        })
    ));
    assert!(matches!(
        OrderTable::from_quotient_with_shape(&aq, 3, 4, 8, limits.with_max_workspace_bytes(32)),
        Err(Error::ResourceLimit {
            resource: "workspace bytes",
            ..
        })
    ));
}
