//! Semigroup algebras: Apéry module fast path and general generator CSR fallback.

use alloc::vec::Vec;
use core::cmp::Reverse;
use core::mem::{size_of, size_of_val};

use fgf::{Elem, Field, FieldElem};

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, try_reserve_vec, try_vec_with_elem};
use crate::params::Limits;

use super::apery::{AperyRelations, AperyTerm};
use super::numerical::NumericalSemigroup;

/// One-step generator factorization of a nonzero basis element `φ_{idx}`:
/// `φ_{idx} = c_lead⁻¹ · (ψₐ · φ_p - Σ_{η < idx} c_η · φ_η)`.
#[derive(Clone, Copy, Debug)]
pub struct DecompositionStep<F: Field> {
    generator_slot: usize,
    generator_basis_index: usize,
    predecessor: usize,
    leading_coeff: Elem<F>,
    inv_leading_coeff: Elem<F>,
}

impl<F: Field> PartialEq for DecompositionStep<F> {
    fn eq(&self, other: &Self) -> bool {
        self.generator_slot == other.generator_slot
            && self.generator_basis_index == other.generator_basis_index
            && self.predecessor == other.predecessor
            && self.leading_coeff == other.leading_coeff
            && self.inv_leading_coeff == other.inv_leading_coeff
    }
}

impl<F: Field> Eq for DecompositionStep<F> {}

impl<F: Field> DecompositionStep<F> {
    /// Index of the generator inside [`SemigroupAlgebra::generator_basis_indices`].
    #[must_use]
    pub const fn generator_slot(&self) -> usize {
        self.generator_slot
    }

    /// Basis index of the generator `ψₐ` in `0..horizon_count`.
    #[must_use]
    pub const fn generator_basis_index(&self) -> usize {
        self.generator_basis_index
    }

    /// Basis index `p < idx` satisfying `γ_p + γ_{gen} == γ_{idx}`.
    #[must_use]
    pub const fn predecessor(&self) -> usize {
        self.predecessor
    }

    /// Nonzero leading coefficient `c_lead` of `φ_{idx}` in `ψₐ · φ_p`.
    #[must_use]
    pub const fn leading_coeff(&self) -> Elem<F> {
        self.leading_coeff
    }

    /// Precomputed multiplicative inverse `c_lead⁻¹`.
    #[must_use]
    pub const fn inv_leading_coeff(&self) -> Elem<F> {
        self.inv_leading_coeff
    }
}

/// Multiplicative algebra structure on `span{φ₀, ..., φ_{M-1}}`
/// over a numerical semigroup `Γ`.
///
/// Supports both the canonical Apéry `Fq[x]`-module basis
/// (`φ_{idx(aᵣ + k · m₁)} = x^k · ψᵣ`, exposing
/// [`Self::apery_relations`]) and general unnormalized bases via sparse
/// generator multiplication tables ([`Self::generator_csr`],
/// [`Self::decomposition_step`]).
#[derive(Clone, Debug)]
pub struct SemigroupAlgebra<F: Field> {
    semigroup: NumericalSemigroup,
    apery: Option<AperyRelations<F>>,
    generator_basis_indices: Vec<usize>,
    csr_offsets: Vec<usize>,
    csr_indices: Vec<usize>,
    csr_coeffs: Vec<Elem<F>>,
    decomposition_steps: Vec<Option<DecompositionStep<F>>>,
}

impl<F: Field> PartialEq for SemigroupAlgebra<F> {
    fn eq(&self, other: &Self) -> bool {
        self.semigroup == other.semigroup
            && self.apery == other.apery
            && self.generator_basis_indices == other.generator_basis_indices
            && self.csr_offsets == other.csr_offsets
            && self.csr_indices == other.csr_indices
            && self.csr_coeffs == other.csr_coeffs
            && self.decomposition_steps == other.decomposition_steps
    }
}

impl<F: Field> Eq for SemigroupAlgebra<F> {}

type BasisPoly<F> = Vec<(usize, Elem<F>)>;

struct CsrMulScratch<F: Field> {
    pred_idx: Vec<usize>,
    pred_coeff: Vec<Elem<F>>,
    applied_idx: Vec<usize>,
    applied_coeff: Vec<Elem<F>>,
    combined: BasisPoly<F>,
}

impl<F: Field> Default for CsrMulScratch<F> {
    fn default() -> Self {
        Self {
            pred_idx: Vec::new(),
            pred_coeff: Vec::new(),
            applied_idx: Vec::new(),
            applied_coeff: Vec::new(),
            combined: Vec::new(),
        }
    }
}
fn collect_active_generators(semigroup: &NumericalSemigroup) -> Result<Vec<usize>, Error> {
    let gens = semigroup.generators();
    let mut active = try_reserve_vec(gens.len(), "active semigroup generators")?;
    for &g in gens {
        if let Some(idx) = semigroup.index_of(g) {
            active.push(idx);
        }
    }
    Ok(active)
}

fn normalize_basis_terms<F: Field>(
    raw_indices: &[usize],
    raw_coeffs: &[Elem<F>],
    max_index: Option<usize>,
) -> Result<(Vec<usize>, Vec<Elem<F>>), Error> {
    debug_assert_eq!(raw_indices.len(), raw_coeffs.len());
    let mut pairs = try_reserve_vec(raw_indices.len(), "normalized basis terms")?;
    for (&idx, &coeff) in raw_indices.iter().zip(raw_coeffs.iter()) {
        if let Some(limit) = max_index
            && idx > limit
        {
            return Err(Error::InvalidRelation {
                reason: "generator product term exceeds target order",
            });
        }
        if !coeff.is_zero() {
            pairs.push((idx, coeff));
        }
    }
    pairs.sort_unstable_by_key(|a| Reverse(a.0));
    let mut kept = 0_usize;
    for read in 0..pairs.len() {
        let cur = pairs[read];
        if kept > 0 && pairs[kept - 1].0 == cur.0 {
            pairs[kept - 1].1 = pairs[kept - 1].1.add(cur.1);
        } else {
            pairs[kept] = cur;
            kept += 1;
        }
    }
    pairs.truncate(kept);
    pairs.retain(|pair| !pair.1.is_zero());

    let mut out_idx = try_reserve_vec(pairs.len(), "normalized basis indices")?;
    let mut out_coeff = try_reserve_vec(pairs.len(), "normalized basis coeffs")?;
    for (idx, coeff) in pairs {
        out_idx.push(idx);
        out_coeff.push(coeff);
    }
    Ok((out_idx, out_coeff))
}

fn normalize_pair_slice<F: Field>(
    raw: &[(usize, Elem<F>)],
    max_index: Option<usize>,
) -> Result<Vec<(usize, Elem<F>)>, Error> {
    let mut pairs = try_reserve_vec(raw.len(), "normalized basis pairs")?;
    for &(idx, coeff) in raw {
        if let Some(limit) = max_index
            && idx > limit
        {
            return Err(Error::InvalidRelation {
                reason: "product term exceeds target order",
            });
        }
        if !coeff.is_zero() {
            pairs.push((idx, coeff));
        }
    }
    pairs.sort_unstable_by_key(|a| Reverse(a.0));
    let mut kept = 0_usize;
    for read in 0..pairs.len() {
        let cur = pairs[read];
        if kept > 0 && pairs[kept - 1].0 == cur.0 {
            pairs[kept - 1].1 = pairs[kept - 1].1.add(cur.1);
        } else {
            pairs[kept] = cur;
            kept += 1;
        }
    }
    pairs.truncate(kept);
    pairs.retain(|pair| !pair.1.is_zero());
    Ok(pairs)
}

impl<F: Field> SemigroupAlgebra<F> {
    /// Construct a `SemigroupAlgebra` backed by a canonical Apéry
    /// `Fq[x]`-module basis `φ_{idx(aᵣ + k · m₁)} = x^k · ψᵣ`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidSemigroup`] if `semigroup.horizon_count() == 0`.
    /// - [`Error::InvalidRelation`] if `relations` does not match `semigroup`'s
    ///   multiplicity and Apéry set.
    /// - [`Error::ResourceLimit`] if horizon, relation terms, or workspace bytes
    ///   exceed `limits`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on overflow or OOM.
    pub fn from_apery(
        semigroup: NumericalSemigroup,
        relations: AperyRelations<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let horizon = semigroup.horizon_count();
        if horizon == 0 {
            return Err(Error::InvalidSemigroup {
                reason: "algebra requires horizon_count >= 1",
            });
        }
        limits.check_horizon(horizon)?;
        if relations.multiplicity() != semigroup.multiplicity()
            || relations.apery_set() != semigroup.apery_set()
        {
            return Err(Error::InvalidRelation {
                reason: "apery relations do not match semigroup",
            });
        }
        limits.check_relations(relations.total_terms())?;

        let generator_basis_indices = collect_active_generators(&semigroup)?;
        let gen_bytes = checked_mul(
            generator_basis_indices.len(),
            size_of::<usize>(),
            "generator basis indices",
        )?;
        let rel_bytes = checked_mul(
            relations.total_terms(),
            size_of::<AperyTerm<F>>(),
            "apery algebra relations",
        )?;
        let total_bytes = checked_add(gen_bytes, rel_bytes, "apery algebra workspace")?;
        limits.check_workspace_bytes(total_bytes)?;

        Ok(Self {
            semigroup,
            apery: Some(relations),
            generator_basis_indices,
            csr_offsets: Vec::new(),
            csr_indices: Vec::new(),
            csr_coeffs: Vec::new(),
            decomposition_steps: Vec::new(),
        })
    }

    /// Construct a general `SemigroupAlgebra` from sparse generator products
    /// `φ_{gen} · φᵢ = Σ_λ c_λ · φ_λ`.
    ///
    /// Each entry `(gen_basis_idx, partner_idx, terms)` specifies the expansion
    /// of `φ_{gen_basis_idx} · φ_{partner_idx}` for a
    /// minimal semigroup generator whose basis index lies in `0..horizon_count`.
    /// All pairs with `γ_{gen} + γ_{partner} ≤ γ_{M-1}`
    /// must be provided; out-of-horizon entries are optional and must be empty if
    /// present.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidSemigroup`] if `semigroup.horizon_count() == 0`.
    /// - [`Error::InvalidRelation`] if any generator is unknown, a pair is missing
    ///   or duplicated, `φ₀ != 1`, a term exceeds the target order, the
    ///   leading term is missing or zero, or generator actions fail to commute.
    /// - [`Error::ResourceLimit`] if horizon, relation terms, or workspace bytes
    ///   exceed `limits`.
    /// - [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] on overflow or OOM.
    #[allow(clippy::type_complexity)]
    pub fn from_generator_products(
        semigroup: NumericalSemigroup,
        products: &[(usize, usize, &[(usize, Elem<F>)])],
        limits: Limits,
    ) -> Result<Self, Error> {
        let horizon = semigroup.horizon_count();
        if horizon == 0 {
            return Err(Error::InvalidSemigroup {
                reason: "algebra requires horizon_count >= 1",
            });
        }
        limits.check_horizon(horizon)?;

        let generator_basis_indices = collect_active_generators(&semigroup)?;
        let g_gen = generator_basis_indices.len();
        let table_rows = checked_mul(g_gen, horizon, "generator CSR rows")?;
        let offsets_len = checked_add(table_rows, 1, "generator CSR offsets")?;
        let fixed_bytes = checked_add(
            checked_mul(offsets_len, size_of::<usize>(), "generator CSR offsets")?,
            checked_mul(
                horizon,
                size_of::<Option<DecompositionStep<F>>>(),
                "decomposition steps",
            )?,
            "generator CSR workspace",
        )?;
        limits.check_workspace_bytes(fixed_bytes)?;

        let mut seen = try_vec_with_elem(false, table_rows, "generator CSR seen")?;
        let mut row_terms: Vec<Vec<(usize, Elem<F>)>> =
            try_reserve_vec(table_rows, "generator CSR row staging")?;
        for _ in 0..table_rows {
            row_terms.push(Vec::new());
        }

        let mut total_terms = 0_usize;
        for &(gen_b, partner_i, raw_terms) in products {
            let Some(slot) = generator_basis_indices.iter().position(|&idx| idx == gen_b) else {
                return Err(Error::InvalidRelation {
                    reason: "unknown generator basis index",
                });
            };
            if partner_i >= horizon {
                return Err(Error::InvalidRelation {
                    reason: "partner basis index out of horizon",
                });
            }
            let row = slot * horizon + partner_i;
            if seen[row] {
                return Err(Error::InvalidRelation {
                    reason: "duplicate generator product",
                });
            }
            seen[row] = true;

            let target_order = checked_add(
                semigroup.nongap(gen_b),
                semigroup.nongap(partner_i),
                "generator product order",
            )?;
            if let Some(target_idx) = semigroup.index_of(target_order) {
                let norm = normalize_pair_slice(raw_terms, Some(target_idx))?;
                if norm.is_empty() || norm[0].0 != target_idx || norm[0].1.is_zero() {
                    return Err(Error::InvalidRelation {
                        reason: "missing or zero leading term in generator product",
                    });
                }
                if partner_i == 0 && (norm.len() != 1 || norm[0].0 != gen_b || !norm[0].1.is_one())
                {
                    return Err(Error::InvalidRelation {
                        reason: "phi_0 must act as multiplicative identity",
                    });
                }
                total_terms = checked_add(total_terms, norm.len(), "generator CSR terms")?;
                limits.check_relations(total_terms)?;
                row_terms[row] = norm;
            } else if !raw_terms.is_empty() {
                return Err(Error::InvalidRelation {
                    reason: "out-of-horizon generator product must be empty",
                });
            }
        }

        Self::finalize_csr_algebra(
            semigroup,
            generator_basis_indices,
            &seen,
            &row_terms,
            total_terms,
            fixed_bytes,
            limits,
        )
    }

    fn finalize_csr_algebra(
        semigroup: NumericalSemigroup,
        generator_basis_indices: Vec<usize>,
        seen: &[bool],
        row_terms: &[Vec<(usize, Elem<F>)>],
        total_terms: usize,
        fixed_bytes: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let horizon = semigroup.horizon_count();
        let g_gen = generator_basis_indices.len();
        let table_rows = row_terms.len();
        let max_val = semigroup.nongap(horizon - 1);

        for (slot, &gen_b) in generator_basis_indices.iter().enumerate() {
            let gen_gamma = semigroup.nongap(gen_b);
            for partner_i in 0..horizon {
                let partner_gamma = semigroup.nongap(partner_i);
                if let Some(target_order) = gen_gamma.checked_add(partner_gamma)
                    && target_order <= max_val
                    && !seen[slot * horizon + partner_i]
                {
                    return Err(Error::InvalidRelation {
                        reason: "missing required generator product within horizon",
                    });
                }
            }
        }

        let term_bytes = checked_add(
            checked_mul(total_terms, size_of::<usize>(), "generator CSR indices")?,
            checked_mul(total_terms, size_of::<Elem<F>>(), "generator CSR coeffs")?,
            "generator CSR term bytes",
        )?;
        let total_bytes = checked_add(fixed_bytes, term_bytes, "generator CSR workspace")?;
        limits.check_workspace_bytes(total_bytes)?;

        let mut csr_offsets = try_reserve_vec(table_rows + 1, "generator CSR offsets")?;
        let mut csr_indices = try_reserve_vec(total_terms, "generator CSR indices")?;
        let mut csr_coeffs = try_reserve_vec(total_terms, "generator CSR coeffs")?;
        csr_offsets.push(0);
        for row in row_terms {
            for &(idx, coeff) in row {
                csr_indices.push(idx);
                csr_coeffs.push(coeff);
            }
            csr_offsets.push(csr_indices.len());
        }

        let mut decomposition_steps = try_vec_with_elem(None, horizon, "decomposition steps")?;
        for (idx, step_slot) in decomposition_steps.iter_mut().enumerate().skip(1) {
            let gamma = semigroup.nongap(idx);
            let mut chosen = None;
            for (slot, &gen_b) in generator_basis_indices.iter().enumerate() {
                let gen_gamma = semigroup.nongap(gen_b);
                if let Some(diff) = gamma.checked_sub(gen_gamma)
                    && let Some(pred) = semigroup.index_of(diff)
                {
                    let start = csr_offsets[slot * horizon + pred];
                    let lead_idx = csr_indices[start];
                    let lead_coeff = csr_coeffs[start];
                    if lead_idx != idx || lead_coeff.is_zero() {
                        return Err(Error::InvalidRelation {
                            reason: "inconsistent decomposition leading term",
                        });
                    }
                    let inv_lead = lead_coeff.inv();
                    chosen = Some(DecompositionStep {
                        generator_slot: slot,
                        generator_basis_index: gen_b,
                        predecessor: pred,
                        leading_coeff: lead_coeff,
                        inv_leading_coeff: inv_lead,
                    });
                    break;
                }
            }
            let Some(step) = chosen else {
                return Err(Error::InvalidSemigroup {
                    reason: "nongap has no generator predecessor",
                });
            };
            *step_slot = Some(step);
        }

        let built = Self {
            semigroup,
            apery: None,
            generator_basis_indices,
            csr_offsets,
            csr_indices,
            csr_coeffs,
            decomposition_steps,
        };
        if g_gen > 1 {
            built.verify_commuting_generators()?;
        }
        Ok(built)
    }

    fn verify_commuting_generators(&self) -> Result<(), Error> {
        let horizon = self.semigroup.horizon_count();
        let max_val = self.semigroup.nongap(horizon - 1);
        let g_gen = self.generator_basis_indices.len();

        let mut lhs_idx = Vec::new();
        let mut lhs_coeff = Vec::new();
        let mut rhs_idx = Vec::new();
        let mut rhs_coeff = Vec::new();

        for a in 0..g_gen {
            let ga = self.semigroup.nongap(self.generator_basis_indices[a]);
            for b in (a + 1)..g_gen {
                let gb = self.semigroup.nongap(self.generator_basis_indices[b]);
                let Some(gab) = ga.checked_add(gb) else {
                    continue;
                };
                if gab > max_val {
                    continue;
                }
                for i in 0..horizon {
                    let gi = self.semigroup.nongap(i);
                    let Some(total_order) = gab.checked_add(gi) else {
                        break;
                    };
                    if total_order > max_val {
                        break;
                    }
                    let (bi_idx, bi_coeff) =
                        self.generator_product(b, i).ok_or(Error::InvalidRelation {
                            reason: "missing generator product during associativity check",
                        })?;
                    self.apply_generator_to_combo(
                        a,
                        bi_idx,
                        bi_coeff,
                        &mut lhs_idx,
                        &mut lhs_coeff,
                    )?;
                    let (ai_idx, ai_coeff) =
                        self.generator_product(a, i).ok_or(Error::InvalidRelation {
                            reason: "missing generator product during associativity check",
                        })?;
                    self.apply_generator_to_combo(
                        b,
                        ai_idx,
                        ai_coeff,
                        &mut rhs_idx,
                        &mut rhs_coeff,
                    )?;
                    if lhs_idx != rhs_idx || lhs_coeff != rhs_coeff {
                        return Err(Error::InvalidRelation {
                            reason: "non-associative generator relations",
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_generator_to_combo(
        &self,
        slot: usize,
        combo_idx: &[usize],
        combo_coeff: &[Elem<F>],
        out_idx: &mut Vec<usize>,
        out_coeff: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        out_idx.clear();
        out_coeff.clear();
        for (&partner, &scale) in combo_idx.iter().zip(combo_coeff.iter()) {
            if scale.is_zero() {
                continue;
            }
            let Some((row_idx, row_coeff)) = self.generator_product(slot, partner) else {
                return Err(Error::InvalidRelation {
                    reason: "missing generator product during associativity check",
                });
            };
            if row_idx.is_empty() {
                return Err(Error::InvalidRelation {
                    reason: "out-of-horizon intermediate product during associativity check",
                });
            }
            out_idx
                .try_reserve(row_idx.len())
                .map_err(|_| Error::ReserveFailed {
                    bytes: size_of_val(row_idx),
                })?;
            out_coeff
                .try_reserve(row_coeff.len())
                .map_err(|_| Error::ReserveFailed {
                    bytes: size_of_val(row_coeff),
                })?;
            for (&target, &c) in row_idx.iter().zip(row_coeff.iter()) {
                let prod = scale.mul(c);
                if !prod.is_zero() {
                    out_idx.push(target);
                    out_coeff.push(prod);
                }
            }
        }
        let (norm_idx, norm_coeff) = normalize_basis_terms(out_idx, out_coeff, None)?;
        *out_idx = norm_idx;
        *out_coeff = norm_coeff;
        Ok(())
    }

    /// Materialize this algebra in general sparse generator CSR form (with
    /// [`Self::apery_relations`] set to `None`), enabling direct cross-validation
    /// against the Apéry module fast path.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// [`Error::ReserveFailed`], or [`Error::InvalidRelation`] if limits are
    /// exceeded or the expanded CSR fails validation.
    pub fn to_general_algebra(&self, limits: Limits) -> Result<Self, Error> {
        let Some(apery) = &self.apery else {
            limits.check_horizon(self.horizon_count())?;
            limits.check_relations(self.csr_indices.len())?;
            return Ok(self.clone());
        };
        let horizon = self.semigroup.horizon_count();
        limits.check_horizon(horizon)?;
        let g_gen = self.generator_basis_indices.len();
        let table_rows = checked_mul(g_gen, horizon, "generator CSR rows")?;
        let offsets_len = checked_add(table_rows, 1, "generator CSR offsets")?;
        let fixed_bytes = checked_add(
            checked_mul(offsets_len, size_of::<usize>(), "generator CSR offsets")?,
            checked_mul(
                horizon,
                size_of::<Option<DecompositionStep<F>>>(),
                "decomposition steps",
            )?,
            "generator CSR workspace",
        )?;
        limits.check_workspace_bytes(fixed_bytes)?;

        let m1 = self.semigroup.multiplicity();
        let max_val = self.semigroup.nongap(horizon - 1);
        let mut seen = try_vec_with_elem(false, table_rows, "generator CSR seen")?;
        let mut row_terms: Vec<Vec<(usize, Elem<F>)>> =
            try_reserve_vec(table_rows, "generator CSR row staging")?;
        for _ in 0..table_rows {
            row_terms.push(Vec::new());
        }
        let mut total_terms = 0_usize;

        for (slot, &gen_b) in self.generator_basis_indices.iter().enumerate() {
            let gen_gamma = self.semigroup.nongap(gen_b);
            let (r_g, _k_g) =
                self.semigroup
                    .apery_decompose(gen_gamma)
                    .ok_or(Error::InvalidSemigroup {
                        reason: "generator missing from semigroup",
                    })?;
            for partner_i in 0..horizon {
                let partner_gamma = self.semigroup.nongap(partner_i);
                let Some(target_order) = gen_gamma.checked_add(partner_gamma) else {
                    continue;
                };
                if target_order > max_val {
                    continue;
                }
                let (r_p, k_p) = self.semigroup.apery_decompose(partner_gamma).ok_or(
                    Error::InvalidSemigroup {
                        reason: "nongap missing from semigroup",
                    },
                )?;
                let row = slot * horizon + partner_i;
                seen[row] = true;

                if r_g == 0 {
                    // Generator is x (order m1) -> x^{k_p + 1} * psi_{r_p}
                    let val = self.semigroup.apery_compose(r_p, k_p + 1)?;
                    let target_idx =
                        self.semigroup.index_of(val).ok_or(Error::InvalidRelation {
                            reason: "target order out of horizon",
                        })?;
                    let mut single = try_reserve_vec(1, "generator CSR single")?;
                    single.push((target_idx, Elem::<F>::ONE));
                    total_terms = checked_add(total_terms, 1, "generator CSR terms")?;
                    limits.check_relations(total_terms)?;
                    row_terms[row] = single;
                } else {
                    let expansion = apery.relation_terms(r_g, r_p);
                    let mut expanded = try_reserve_vec(expansion.len(), "generator CSR expanded")?;
                    for &term in expansion {
                        let shift = checked_mul(k_p + term.x_power, m1, "apery shift")?;
                        let val = checked_add(
                            self.semigroup.apery_set()[term.residue],
                            shift,
                            "apery target value",
                        )?;
                        let idx = self.semigroup.index_of(val).ok_or(Error::InvalidRelation {
                            reason: "expanded term out of horizon",
                        })?;
                        expanded.push((idx, term.coeff));
                    }
                    total_terms = checked_add(total_terms, expanded.len(), "generator CSR terms")?;
                    limits.check_relations(total_terms)?;
                    row_terms[row] = expanded;
                }
            }
        }

        Self::finalize_csr_algebra(
            self.semigroup.clone(),
            self.generator_basis_indices.clone(),
            &seen,
            &row_terms,
            total_terms,
            fixed_bytes,
            limits,
        )
    }

    /// Reference to the underlying [`NumericalSemigroup`].
    #[must_use]
    pub const fn semigroup(&self) -> &NumericalSemigroup {
        &self.semigroup
    }

    /// Number of basis elements `M` prepared in this algebra.
    #[must_use]
    pub const fn horizon_count(&self) -> usize {
        self.semigroup.horizon_count()
    }

    /// Canonical Apéry generator relations when constructed in Apéry module mode.
    #[must_use]
    pub const fn apery_relations(&self) -> Option<&AperyRelations<F>> {
        self.apery.as_ref()
    }

    /// Basis indices of minimal semigroup generators lying in `0..horizon_count`.
    #[must_use]
    pub fn generator_basis_indices(&self) -> &[usize] {
        &self.generator_basis_indices
    }

    /// Raw compressed sparse row tables `(offsets, target_indices, coeffs)` for
    /// generator multiplications `ψₐ · φᵢ` when constructed or
    /// materialized in general CSR mode.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn generator_csr(&self) -> Option<(&[usize], &[usize], &[Elem<F>])> {
        if self.apery.is_some() {
            return None;
        }
        Some((&self.csr_offsets, &self.csr_indices, &self.csr_coeffs))
    }

    /// Sparse expansion `(target_indices, coeffs)` of `ψ_{slot} · φ_{basis_index}`
    /// in general CSR mode, with the leading term first.
    #[must_use]
    pub fn generator_product(
        &self,
        generator_slot: usize,
        basis_index: usize,
    ) -> Option<(&[usize], &[Elem<F>])> {
        if self.apery.is_some() {
            return None;
        }
        let horizon = self.horizon_count();
        if generator_slot >= self.generator_basis_indices.len() || basis_index >= horizon {
            return None;
        }
        let row = generator_slot * horizon + basis_index;
        let start = self.csr_offsets[row];
        let end = self.csr_offsets[row + 1];
        Some((&self.csr_indices[start..end], &self.csr_coeffs[start..end]))
    }

    /// One-step generator decomposition for nonzero `basis_index` in general CSR mode.
    ///
    /// Returns `None` for `basis_index == 0`, out-of-range indices, or Apéry-only
    /// algebras.
    #[must_use]
    pub fn decomposition_step(&self, basis_index: usize) -> Option<&DecompositionStep<F>> {
        self.decomposition_steps.get(basis_index)?.as_ref()
    }

    /// Leading coefficient `c_{i, j}^{lead}` of `φ_{idx(γᵢ + γⱼ)}`
    /// in the product `φᵢ · φⱼ`, or `None` if `i`, `j`, or `γᵢ + γⱼ`
    /// lies outside [`Self::horizon_count`].
    #[must_use]
    pub fn leading_coeff(&self, i: usize, j: usize) -> Option<Elem<F>> {
        let horizon = self.horizon_count();
        if i >= horizon || j >= horizon {
            return None;
        }
        let gamma_i = self.semigroup.nongap(i);
        let gamma_j = self.semigroup.nongap(j);
        let target_order = gamma_i.checked_add(gamma_j)?;
        let _ = self.semigroup.index_of(target_order)?;

        if i == 0 || j == 0 {
            return Some(Elem::<F>::ONE);
        }
        if let Some(apery) = &self.apery {
            let (r_i, _) = self.semigroup.apery_decompose(gamma_i)?;
            let (r_j, _) = self.semigroup.apery_decompose(gamma_j)?;
            return apery.leading_term(r_i, r_j).map(|t| t.coeff);
        }

        let mut cur = i;
        let mut coeff = Elem::<F>::ONE;
        while cur > 0 {
            let step = self.decomposition_steps.get(cur)?.as_ref()?;
            let p_order = self.semigroup.nongap(step.predecessor);
            let partner_order = p_order.checked_add(gamma_j)?;
            let partner_idx = self.semigroup.index_of(partner_order)?;
            let row = step.generator_slot * horizon + partner_idx;
            let row_start = self.csr_offsets[row];
            let csr_lead = self.csr_coeffs[row_start];
            coeff = coeff.mul(step.inv_leading_coeff).mul(csr_lead);
            cur = step.predecessor;
        }
        Some(coeff)
    }

    /// Multiply two basis elements `φᵢ · φⱼ` into canonical
    /// descending-index normal form (leading term first, nonzero coefficients).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRelation`] if `i`, `j`, or `γᵢ + γⱼ`
    /// exceeds the prepared algebra horizon, or [`Error::GeometryOverflow`] /
    /// [`Error::ReserveFailed`] on overflow or allocation failure.
    pub fn multiply_basis(&self, i: usize, j: usize) -> Result<Vec<(usize, Elem<F>)>, Error> {
        let horizon = self.horizon_count();
        if i >= horizon || j >= horizon {
            return Err(Error::InvalidRelation {
                reason: "basis index exceeds algebra horizon",
            });
        }
        let gamma_i = self.semigroup.nongap(i);
        let gamma_j = self.semigroup.nongap(j);
        let target_order = checked_add(gamma_i, gamma_j, "basis product order")?;
        if self.semigroup.index_of(target_order).is_none() {
            return Err(Error::InvalidRelation {
                reason: "basis product exceeds algebra horizon",
            });
        }
        if i == 0 {
            let mut single = try_reserve_vec(1, "basis product")?;
            single.push((j, Elem::<F>::ONE));
            return Ok(single);
        }
        if j == 0 {
            let mut single = try_reserve_vec(1, "basis product")?;
            single.push((i, Elem::<F>::ONE));
            return Ok(single);
        }

        if let Some(apery) = &self.apery {
            return self.multiply_basis_apery(apery, gamma_i, gamma_j);
        }
        self.multiply_basis_csr(i, j)
    }

    fn multiply_basis_apery(
        &self,
        apery: &AperyRelations<F>,
        gamma_i: usize,
        gamma_j: usize,
    ) -> Result<Vec<(usize, Elem<F>)>, Error> {
        let (r1, k1) = self
            .semigroup
            .apery_decompose(gamma_i)
            .ok_or(Error::InvalidSemigroup {
                reason: "nongap missing from semigroup",
            })?;
        let (r2, k2) = self
            .semigroup
            .apery_decompose(gamma_j)
            .ok_or(Error::InvalidSemigroup {
                reason: "nongap missing from semigroup",
            })?;
        let k12 = checked_add(k1, k2, "apery shift")?;
        let expansion = apery.relation_terms(r1, r2);
        let m1 = self.semigroup.multiplicity();
        let mut out = try_reserve_vec(expansion.len(), "basis product")?;
        for &term in expansion {
            let shift = checked_mul(
                checked_add(k12, term.x_power, "apery shift")?,
                m1,
                "apery shift",
            )?;
            let val = checked_add(
                self.semigroup.apery_set()[term.residue],
                shift,
                "apery value",
            )?;
            let idx = self.semigroup.index_of(val).ok_or(Error::InvalidRelation {
                reason: "product term exceeds algebra horizon",
            })?;
            out.push((idx, term.coeff));
        }
        Ok(out)
    }

    fn multiply_basis_csr(&self, i: usize, j: usize) -> Result<Vec<(usize, Elem<F>)>, Error> {
        let (small, large) = if i <= j { (i, j) } else { (j, i) };
        let mut memo: Vec<Option<BasisPoly<F>>> =
            try_vec_with_elem(None, small + 1, "basis product memo")?;
        let mut base = try_reserve_vec(1, "basis product base")?;
        base.push((large, Elem::<F>::ONE));
        memo[0] = Some(base);

        let mut stack = try_reserve_vec(small + 1, "basis product stack")?;
        stack.push(small);
        let mut scratch = CsrMulScratch::default();

        while let Some(&row) = stack.last() {
            if memo[row].is_some() {
                stack.pop();
                continue;
            }
            let step = self.decomposition_steps[row]
                .as_ref()
                .ok_or(Error::InvalidRelation {
                    reason: "missing decomposition step for basis element",
                })?;
            let (gen_row_idx, gen_row_coeff) = self
                .generator_product(step.generator_slot, step.predecessor)
                .ok_or(Error::InvalidRelation {
                    reason: "missing generator product in decomposition",
                })?;
            if Self::push_missing_deps(&memo, step.predecessor, &gen_row_idx[1..], &mut stack) {
                continue;
            }
            let row_poly =
                self.combine_csr_row(step, gen_row_idx, gen_row_coeff, &memo, &mut scratch)?;
            memo[row] = Some(row_poly);
            stack.pop();
        }

        memo[small].take().ok_or(Error::InvalidRelation {
            reason: "basis product result missing",
        })
    }

    fn push_missing_deps(
        memo: &[Option<BasisPoly<F>>],
        predecessor: usize,
        tail_indices: &[usize],
        stack: &mut Vec<usize>,
    ) -> bool {
        let mut missing = false;
        if memo[predecessor].is_none() {
            stack.push(predecessor);
            missing = true;
        }
        for &tail_eta in tail_indices {
            if memo[tail_eta].is_none() {
                stack.push(tail_eta);
                missing = true;
            }
        }
        missing
    }

    fn combine_csr_row(
        &self,
        step: &DecompositionStep<F>,
        gen_row_idx: &[usize],
        gen_row_coeff: &[Elem<F>],
        memo: &[Option<BasisPoly<F>>],
        scratch: &mut CsrMulScratch<F>,
    ) -> Result<BasisPoly<F>, Error> {
        let pred_prod = memo[step.predecessor]
            .as_deref()
            .ok_or(Error::InvalidRelation {
                reason: "predecessor product missing",
            })?;
        scratch.pred_idx.clear();
        scratch.pred_coeff.clear();
        scratch
            .pred_idx
            .try_reserve(pred_prod.len())
            .map_err(|_| Error::ReserveFailed {
                bytes: pred_prod.len() * size_of::<usize>(),
            })?;
        scratch
            .pred_coeff
            .try_reserve(pred_prod.len())
            .map_err(|_| Error::ReserveFailed {
                bytes: pred_prod.len() * size_of::<Elem<F>>(),
            })?;
        for &(idx, coeff) in pred_prod {
            scratch.pred_idx.push(idx);
            scratch.pred_coeff.push(coeff);
        }
        self.apply_generator_to_combo(
            step.generator_slot,
            &scratch.pred_idx,
            &scratch.pred_coeff,
            &mut scratch.applied_idx,
            &mut scratch.applied_coeff,
        )?;

        scratch.combined.clear();
        scratch
            .combined
            .try_reserve(scratch.applied_idx.len())
            .map_err(|_| Error::ReserveFailed {
                bytes: scratch.applied_idx.len() * size_of::<(usize, Elem<F>)>(),
            })?;
        for (&idx, &coeff) in scratch.applied_idx.iter().zip(scratch.applied_coeff.iter()) {
            scratch.combined.push((idx, coeff));
        }

        for (&tail_eta, &tail_c) in gen_row_idx[1..].iter().zip(gen_row_coeff[1..].iter()) {
            let tail_prod = memo[tail_eta].as_deref().ok_or(Error::InvalidRelation {
                reason: "tail product missing",
            })?;
            scratch
                .combined
                .try_reserve(tail_prod.len())
                .map_err(|_| Error::ReserveFailed {
                    bytes: size_of_val(tail_prod),
                })?;
            for &(idx, coeff) in tail_prod {
                let sub_term = tail_c.mul(coeff).neg();
                if !sub_term.is_zero() {
                    scratch.combined.push((idx, sub_term));
                }
            }
        }

        let inv = step.inv_leading_coeff;
        for pair in &mut scratch.combined {
            pair.1 = pair.1.mul(inv);
        }
        normalize_pair_slice(&scratch.combined, None)
    }

    /// Multiply two linear combinations `Σᵢ aᵢ · φᵢ` and `Σⱼ bⱼ · φⱼ`
    /// into canonical descending-index normal form.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRelation`] if any product term `φᵢ · φⱼ`
    /// exceeds the prepared algebra horizon, or [`Error::GeometryOverflow`] /
    /// [`Error::ReserveFailed`] on overflow or allocation failure.
    pub fn multiply_linear_combinations(
        &self,
        lhs: &[(usize, Elem<F>)],
        rhs: &[(usize, Elem<F>)],
    ) -> Result<Vec<(usize, Elem<F>)>, Error> {
        let mut combined = Vec::new();
        for &(i, a) in lhs {
            if a.is_zero() {
                continue;
            }
            for &(j, b) in rhs {
                if b.is_zero() {
                    continue;
                }
                let ab = a.mul(b);
                let basis_prod = self.multiply_basis(i, j)?;
                combined
                    .try_reserve(basis_prod.len())
                    .map_err(|_| Error::ReserveFailed {
                        bytes: basis_prod.len() * size_of::<(usize, Elem<F>)>(),
                    })?;
                for (idx, c) in basis_prod {
                    let scaled = ab.mul(c);
                    if !scaled.is_zero() {
                        combined.push((idx, scaled));
                    }
                }
            }
        }
        normalize_pair_slice(&combined, None)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use fgf::binary::Polynomial;
    use fgf::{Elem, Field, FieldElem, FiniteField};

    use super::SemigroupAlgebra;
    use crate::error::Error;
    use crate::params::Limits;
    use crate::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup};

    type Gf3 = FiniteField<3, 1>;
    type Gf7 = FiniteField<7, 1>;
    type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

    fn c<F: Field>(residue_val: u64) -> Elem<F> {
        Elem::<F>::from_residue(residue_val).expect("residue")
    }

    fn hermitian_q3_apery_algebra(horizon: usize) -> SemigroupAlgebra<Gf3> {
        let limits = Limits::default();
        let sg = NumericalSemigroup::new(&[3, 4], horizon, limits).expect("sg");
        let one = Elem::<Gf3>::ONE;
        let neg_one = one.neg();
        let rels = AperyRelations::<Gf3>::new(
            &sg,
            &[
                (1, 1, &[AperyTerm::new(2, 0, one)]),
                (
                    1,
                    2,
                    &[AperyTerm::new(0, 4, one), AperyTerm::new(1, 0, neg_one)],
                ),
                (
                    2,
                    2,
                    &[AperyTerm::new(1, 4, one), AperyTerm::new(2, 0, neg_one)],
                ),
            ],
            limits,
        )
        .expect("rels");
        SemigroupAlgebra::from_apery(sg, rels, limits).expect("apery algebra")
    }

    #[test]
    fn apery_and_general_csr_are_bit_identical_on_hermitian_q3() {
        let limits = Limits::default();
        let apery_q3 = hermitian_q3_apery_algebra(20);
        let csr_q3 = apery_q3.to_general_algebra(limits).expect("to_general");

        assert!(apery_q3.apery_relations().is_some());
        assert!(apery_q3.generator_csr().is_none());
        assert!(apery_q3.decomposition_step(1).is_none());

        assert!(csr_q3.apery_relations().is_none());
        assert!(csr_q3.generator_csr().is_some());
        assert!(csr_q3.decomposition_step(0).is_none());
        let step1 = csr_q3.decomposition_step(1).expect("step 1");
        assert_eq!(step1.generator_slot(), 0);
        assert_eq!(step1.generator_basis_index(), 1);
        assert_eq!(step1.predecessor(), 0);
        assert_eq!(step1.leading_coeff(), Elem::<Gf3>::ONE);
        assert_eq!(step1.inv_leading_coeff(), Elem::<Gf3>::ONE);
        assert_eq!(step1, &step1.clone());
        assert!(apery_q3.generator_product(0, 0).is_none());
        assert!(csr_q3.generator_product(9, 0).is_none());
        assert_eq!(apery_q3.leading_coeff(99, 0), None);
        assert_eq!(csr_q3.leading_coeff(99, 0), None);
        assert!(matches!(
            apery_q3.multiply_basis(99, 0),
            Err(Error::InvalidRelation { .. })
        ));

        assert_eq!(csr_q3.to_general_algebra(limits).expect("idemp"), csr_q3);
        assert_eq!(apery_q3, apery_q3.clone());

        let sg = apery_q3.semigroup();
        let max_val = sg.nongap(sg.horizon_count() - 1);
        for i in 0..sg.horizon_count() {
            for j in 0..sg.horizon_count() {
                let sum_order = sg.nongap(i) + sg.nongap(j);
                if sum_order <= max_val {
                    let prod_a = apery_q3.multiply_basis(i, j).expect("apery mul");
                    let prod_g = csr_q3.multiply_basis(i, j).expect("csr mul");
                    assert_eq!(prod_a, prod_g, "mismatch at ({i}, {j})");
                    assert_eq!(apery_q3.leading_coeff(i, j), Some(prod_a[0].1));
                    assert_eq!(csr_q3.leading_coeff(i, j), Some(prod_g[0].1));
                } else {
                    assert_eq!(apery_q3.leading_coeff(i, j), None);
                    assert_eq!(csr_q3.leading_coeff(i, j), None);
                    assert!(matches!(
                        apery_q3.multiply_basis(i, j),
                        Err(Error::InvalidRelation { .. })
                    ));
                    assert!(matches!(
                        csr_q3.multiply_basis(i, j),
                        Err(Error::InvalidRelation { .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn apery_and_general_csr_are_bit_identical_on_hermitian_q4() {
        let limits = Limits::default();
        // Binary Hermitian q0 = 4 over GF(16)
        let sg45 = NumericalSemigroup::new(&[4, 5], 18, limits).expect("4,5");
        let one = Elem::<Gf16>::ONE;
        let rels_q4 = AperyRelations::<Gf16>::new(
            &sg45,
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
            limits,
        )
        .expect("q4 rels");
        let apery_q4 = SemigroupAlgebra::from_apery(sg45, rels_q4, limits).expect("apery q4");
        let csr_q4 = apery_q4.to_general_algebra(limits).expect("csr q4");
        let max_q4 = apery_q4.semigroup().nongap(17);
        for i in 0..18 {
            for j in 0..18 {
                if apery_q4.semigroup().nongap(i) + apery_q4.semigroup().nongap(j) <= max_q4 {
                    assert_eq!(
                        apery_q4.multiply_basis(i, j).expect("apery"),
                        csr_q4.multiply_basis(i, j).expect("csr")
                    );
                }
            }
        }
    }

    #[test]
    fn unnormalized_basis_via_generator_products_and_469_curve() {
        let limits = Limits::default();
        // Unnormalized basis on <2, 3> over GF(7): y^2 = x^3 + 1 with M = 8 (orders 0,2,3,4,5,6,7,8):
        // phi_0 = 1, phi_1 = x, phi_2 = y,
        // phi_3 = 2 x^2 + 3, phi_4 = 5 x y + x + 1,
        // phi_5 = x^3, phi_6 = x^2 y, phi_7 = x^4.
        let sg = NumericalSemigroup::new(&[2, 3], 8, limits).expect("2,3");
        let one = Elem::<Gf7>::ONE;
        let two = c::<Gf7>(2);
        let three = c::<Gf7>(3);
        let four = c::<Gf7>(4);
        let five = c::<Gf7>(5);
        let six = c::<Gf7>(6);
        let x_times_x = [(3, four), (0, two)];
        let x_times_y = [(4, three), (1, four), (0, four)];
        let x_times_phi3 = [(5, two), (1, three)];
        let x_times_phi4 = [(6, five), (3, four), (1, one), (0, two)];
        let x_times_phi5 = [(7, one)];
        let y_times_y = [(5, one), (0, one)];
        let y_times_phi3 = [(6, two), (2, three)];
        let y_times_phi4 = [(7, five), (4, three), (2, one), (1, two), (0, four)];
        let algebra = SemigroupAlgebra::<Gf7>::from_generator_products(
            sg,
            &[
                (1, 0, &[(1, one)]),
                (1, 1, &x_times_x),
                (1, 2, &x_times_y),
                (1, 3, &x_times_phi3),
                (1, 4, &x_times_phi4),
                (1, 5, &x_times_phi5),
                (2, 0, &[(2, one)]),
                (2, 1, &x_times_y),
                (2, 2, &y_times_y),
                (2, 3, &y_times_phi3),
                (2, 4, &y_times_phi4),
            ],
            limits,
        )
        .expect("unnormalized <2,3>");

        // Check phi_3 * phi_3 (exercises tail subtraction in CSR!), phi_3 * phi_1, phi_4 * phi_2
        assert_eq!(
            algebra.multiply_basis(3, 3).expect("phi_3 * phi_3"),
            vec![(7, four), (3, six), (0, five)]
        );
        assert_eq!(
            algebra.multiply_basis(3, 1).expect("phi_3 * phi_1"),
            vec![(5, two), (1, three)]
        );
        assert_eq!(
            algebra.multiply_basis(1, 3).expect("phi_1 * phi_3"),
            vec![(5, two), (1, three)]
        );
        let p4_2 = algebra.multiply_basis(4, 2).expect("phi_4 * phi_2");
        let p2_4 = algebra.multiply_basis(2, 4).expect("phi_2 * phi_4");
        assert_eq!(p4_2, p2_4);
        assert!(matches!(
            algebra.multiply_basis(4, 3),
            Err(Error::InvalidRelation { .. })
        ));
        // Check (x + 2) * (3 y + 0*1) via multiply_linear_combinations with duplicate indices
        let lin = algebra
            .multiply_linear_combinations(
                &[(1, one), (0, one), (0, one), (2, Elem::<Gf7>::ZERO)],
                &[(2, three), (0, Elem::<Gf7>::ZERO)],
            )
            .expect("linear combo");
        // = 2*phi_4 + 6*phi_2 + 5*phi_1 + 5*phi_0 (mod 7)
        assert_eq!(lin, vec![(4, two), (2, six), (1, five), (0, five)]);
        assert_eq!(algebra.leading_coeff(0, 3), Some(one));
        assert_eq!(algebra.leading_coeff(3, 0), Some(one));
        assert_eq!(algebra.leading_coeff(3, 1), Some(two));
        assert_eq!(algebra.leading_coeff(1, 3), Some(two));
        assert_eq!(algebra.leading_coeff(3, 3), Some(four));
        assert!(matches!(
            algebra.multiply_linear_combinations(&[(4, one)], &[(3, one)]),
            Err(Error::InvalidRelation { .. })
        ));

        // <4, 6, 9> scaled Apéry -> CSR round-trip
        let sg469 = NumericalSemigroup::new(&[4, 6, 9], 12, limits).expect("4,6,9");
        let c1 = c::<Gf7>(2);
        let c2 = c::<Gf7>(3);
        let c3 = c::<Gf7>(5);
        let rels469 = AperyRelations::<Gf7>::new(
            &sg469,
            &[
                (1, 1, &[AperyTerm::new(2, 3, c1.mul(c1).mul(c2.inv()))]),
                (1, 2, &[AperyTerm::new(3, 0, c1.mul(c2).mul(c3.inv()))]),
                (1, 3, &[AperyTerm::new(0, 6, c1.mul(c3))]),
                (2, 2, &[AperyTerm::new(0, 3, c2.mul(c2))]),
                (2, 3, &[AperyTerm::new(1, 3, c2.mul(c3).mul(c1.inv()))]),
                (3, 3, &[AperyTerm::new(2, 6, c3.mul(c3).mul(c2.inv()))]),
            ],
            limits,
        )
        .expect("rels 469");
        let ap469 = SemigroupAlgebra::from_apery(sg469, rels469, limits).expect("ap469");
        let csr469 = ap469.to_general_algebra(limits).expect("csr469");
        assert_eq!(csr469.generator_basis_indices(), &[1, 2, 4]);
        let max_469 = ap469.semigroup().nongap(11);
        for i in 0..12 {
            for j in 0..12 {
                if ap469.semigroup().nongap(i) + ap469.semigroup().nongap(j) <= max_469 {
                    assert_eq!(
                        ap469.multiply_basis(i, j).expect("ap469"),
                        csr469.multiply_basis(i, j).expect("csr469")
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_csr_and_limit_violations() {
        let limits = Limits::default();
        let sg_zero = NumericalSemigroup::new(&[3, 4], 0, limits).expect("zero h");
        let one = Elem::<Gf3>::ONE;
        let rels_q3 = AperyRelations::<Gf3>::new(
            &sg_zero,
            &[
                (1, 1, &[AperyTerm::new(2, 0, one)]),
                (1, 2, &[AperyTerm::new(0, 4, one)]),
                (2, 2, &[AperyTerm::new(1, 4, one)]),
            ],
            limits,
        )
        .expect("rels");
        assert!(matches!(
            SemigroupAlgebra::from_apery(sg_zero.clone(), rels_q3.clone(), limits),
            Err(Error::InvalidSemigroup { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(sg_zero, &[], limits),
            Err(Error::InvalidSemigroup { .. })
        ));

        // Mismatched AperyRelations vs NumericalSemigroup
        let sg35 = NumericalSemigroup::new(&[3, 5], 6, limits).expect("3,5");
        assert!(matches!(
            SemigroupAlgebra::from_apery(sg35, rels_q3, limits),
            Err(Error::InvalidRelation { .. })
        ));

        // Trivial horizon = 1 algebra
        let sg1 = NumericalSemigroup::new(&[2, 3], 1, limits).expect("h=1");
        let alg1 =
            SemigroupAlgebra::<Gf3>::from_generator_products(sg1, &[], limits).expect("alg1");
        assert_eq!(alg1.multiply_basis(0, 0).expect("1*1"), vec![(0, one)]);
        assert_eq!(alg1.leading_coeff(0, 0), Some(one));

        // Non-commuting generator operators on <2, 3>
        let sg23 = NumericalSemigroup::new(&[2, 3], 5, limits).expect("2,3 h=5");
        // nongaps: 0(0), 2(1), 3(2), 4(3), 5(4). max_val = 5.
        // Force x*y != y*x
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[
                    (1, 0, &[(1, one)]),
                    (1, 1, &[(3, one)]),
                    (1, 2, &[(4, one)]),
                    (2, 0, &[(2, one)]),
                    (2, 1, &[(4, one), (0, one)]),
                ],
                limits,
            ),
            Err(Error::InvalidRelation {
                reason: "non-associative generator relations"
            })
        ));

        // Missing product within horizon
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 0, &[(1, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));

        // Tight limits on from_apery and to_general_algebra
        let apery_q3 = hermitian_q3_apery_algebra(12);
        assert!(matches!(
            SemigroupAlgebra::from_apery(
                apery_q3.semigroup().clone(),
                apery_q3.apery_relations().expect("apery").clone(),
                Limits::new(5, 100, 1024 * 1024),
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));
        let tight_rel = Limits::new(100, 3, 1024 * 1024);
        assert!(matches!(
            apery_q3.to_general_algebra(tight_rel),
            Err(Error::ResourceLimit {
                resource: "relations",
                ..
            })
        ));
        let tight_bytes = Limits::new(100, 100, 16);
        assert!(matches!(
            apery_q3.to_general_algebra(tight_bytes),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));
    }

    #[test]
    fn rejects_malformed_generator_product_entries() {
        let limits = Limits::default();
        let one = Elem::<Gf3>::ONE;
        let sg23 = NumericalSemigroup::new(&[2, 3], 5, limits).expect("2,3 h=5");

        // Unknown generator, partner out of horizon, duplicate,
        // out-of-horizon non-empty product, phi_0 != 1, missing/zero leading term
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(3, 0, &[(3, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 5, &[(4, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 0, &[(1, one)]), (1, 0, &[(1, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 4, &[(4, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 0, &[(1, c::<Gf3>(2))])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 0, &[(1, one)]), (1, 1, &[(2, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        // Term exceeding target order and duplicate terms cancelling leading term
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23.clone(),
                &[(1, 0, &[(1, one)]), (1, 1, &[(4, one)])],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg23,
                &[
                    (1, 0, &[(1, one)]),
                    (1, 1, &[(3, one), (3, c::<Gf3>(2)), (0, one)])
                ],
                limits,
            ),
            Err(Error::InvalidRelation { .. })
        ));
    }

    #[test]
    fn handles_partial_generator_horizon_and_csr_limits() {
        let limits = Limits::default();
        let one = Elem::<Gf3>::ONE;
        // Skip gab > max_val in verify_commuting_generators and check horizon/workspace limits
        let sg25 = NumericalSemigroup::new(&[2, 5], 3, limits).expect("2,5 h=3");
        // nongaps: [0, 2, 4] -> gen_b = [1], 5 is outside horizon
        let alg25 = SemigroupAlgebra::<Gf3>::from_generator_products(
            sg25.clone(),
            &[(1, 0, &[(1, one)]), (1, 1, &[(2, one)])],
            limits,
        )
        .expect("alg25");
        assert_eq!(alg25.multiply_basis(1, 1).expect("x^2"), vec![(2, one)]);
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(
                sg25.clone(),
                &[],
                Limits::new(2, 100, 1024 * 1024),
            ),
            Err(Error::ResourceLimit {
                resource: "horizon",
                ..
            })
        ));
        assert!(matches!(
            SemigroupAlgebra::<Gf3>::from_generator_products(sg25, &[], Limits::new(100, 100, 8)),
            Err(Error::ResourceLimit {
                resource: "workspace bytes",
                ..
            })
        ));
        // Duplicate product in sg23 with 2 generators: (2, 1) skipped when max_val < 2+3=5
        let sg23_4 = NumericalSemigroup::new(&[2, 3], 4, limits).expect("2,3 h=4");
        // nongaps = [0, 2, 3, 4], max_val = 4 < 2 + 3 = 5
        let alg23_4 = SemigroupAlgebra::<Gf3>::from_generator_products(
            sg23_4,
            &[
                (1, 0, &[(1, one)]),
                (1, 1, &[(3, one)]),
                (2, 0, &[(2, one)]),
            ],
            limits,
        )
        .expect("alg23_4");
        assert_eq!(alg23_4.generator_basis_indices(), &[1, 2]);
    }
}
