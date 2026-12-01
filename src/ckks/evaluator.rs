use crate::grafting::RnsRlweCiphertext;
use crate::ring::{ModulusChain, RnsNttPlan};
use crate::rlwe::RlweCiphertext;

use super::{
    conjugate_with_evaluation_keys, multiply_relinearize_rescale_rns_ckks_with_ntt,
    multiply_with_evaluation_keys, rotate_left_with_evaluation_keys,
    rotate_right_with_evaluation_keys, RnsCkksCiphertext, RnsCkksEvaluationKeys,
};

/// High-level evaluator for leveled RNS CKKS operations.
///
/// The evaluator owns no cryptographic secrets. It borrows the modulus
/// chain and the level-indexed evaluation-key set and automatically
/// selects the correct key material from each ciphertext's active state.
#[derive(Debug)]
pub struct RnsCkksEvaluator<'a> {
    chain: &'a ModulusChain,
    keys: &'a RnsCkksEvaluationKeys,
}

impl<'a> RnsCkksEvaluator<'a> {
    pub fn new(chain: &'a ModulusChain, keys: &'a RnsCkksEvaluationKeys) -> Self {
        Self { chain, keys }
    }

    pub fn chain(&self) -> &'a ModulusChain {
        self.chain
    }

    pub fn keys(&self) -> &'a RnsCkksEvaluationKeys {
        self.keys
    }

    pub fn add(&self, lhs: &RnsCkksCiphertext, rhs: &RnsCkksCiphertext) -> RnsCkksCiphertext {
        lhs.assert_matches_chain(self.chain);
        rhs.assert_matches_chain(self.chain);

        assert_eq!(
            lhs.level(),
            rhs.level(),
            "RNS CKKS addition requires matching levels"
        );
        assert_eq!(
            lhs.basis(),
            rhs.basis(),
            "RNS CKKS addition requires matching bases"
        );
        assert_eq!(
            lhs.scale(),
            rhs.scale(),
            "RNS CKKS addition requires matching scales"
        );

        let limbs = lhs
            .rlwe()
            .limbs()
            .iter()
            .zip(rhs.rlwe().limbs())
            .map(|(lhs_limb, rhs_limb)| {
                RlweCiphertext::new(
                    lhs_limb.b().add(rhs_limb.b()),
                    lhs_limb.a().add(rhs_limb.a()),
                )
            })
            .collect();

        RnsCkksCiphertext::new(
            RnsRlweCiphertext::from_limbs(limbs),
            lhs.state().clone(),
            self.chain,
        )
    }

    /// Subtracts two CKKS ciphertexts with identical active states.
    ///
    /// Subtraction is level-, basis-, and scale-preserving.
    pub fn sub(&self, lhs: &RnsCkksCiphertext, rhs: &RnsCkksCiphertext) -> RnsCkksCiphertext {
        lhs.assert_matches_chain(self.chain);
        rhs.assert_matches_chain(self.chain);

        assert_eq!(
            lhs.level(),
            rhs.level(),
            "RNS CKKS subtraction requires matching levels"
        );
        assert_eq!(
            lhs.basis(),
            rhs.basis(),
            "RNS CKKS subtraction requires matching bases"
        );
        assert_eq!(
            lhs.scale(),
            rhs.scale(),
            "RNS CKKS subtraction requires matching scales"
        );

        let limbs = lhs
            .rlwe()
            .limbs()
            .iter()
            .zip(rhs.rlwe().limbs())
            .map(|(lhs_limb, rhs_limb)| {
                RlweCiphertext::new(
                    lhs_limb.b().sub(rhs_limb.b()),
                    lhs_limb.a().sub(rhs_limb.a()),
                )
            })
            .collect();

        RnsCkksCiphertext::new(
            RnsRlweCiphertext::from_limbs(limbs),
            lhs.state().clone(),
            self.chain,
        )
    }

    pub fn multiply(&self, lhs: &RnsCkksCiphertext, rhs: &RnsCkksCiphertext) -> RnsCkksCiphertext {
        multiply_with_evaluation_keys(lhs, rhs, self.keys, self.chain)
    }

    /// Multiplies, relinearizes, and rescales using prepared NTT arithmetic.
    ///
    /// The prepared context must contain resources for the active CKKS level.
    pub fn multiply_prepared(
        &self,
        lhs: &RnsCkksCiphertext,
        rhs: &RnsCkksCiphertext,
        context: &super::PreparedRnsCkksMultiplicationContext,
    ) -> RnsCkksCiphertext {
        lhs.assert_matches_chain(self.chain);
        rhs.assert_matches_chain(self.chain);

        assert_eq!(
            lhs.level(),
            rhs.level(),
            "prepared CKKS multiplication requires matching levels"
        );
        assert_eq!(
            lhs.basis(),
            rhs.basis(),
            "prepared CKKS multiplication requires matching bases"
        );

        assert!(
            context.matches_source(self.chain, self.keys),
            "prepared CKKS context must use evaluator chain and keys"
        );

        let canonical_key = self.keys.multiplication_for(lhs.state());

        let prepared = context
            .level(lhs.level())
            .expect("prepared multiplication resources missing for active CKKS level");

        assert_eq!(
            prepared.multiplication_key().layout(),
            canonical_key.layout(),
            "prepared multiplication key layout must match canonical key layout"
        );

        crate::ckks::multiply_relinearize_rescale_rns_ckks_with_prepared_ntt(
            lhs,
            rhs,
            prepared.multiplication_key(),
            self.chain,
            prepared.plan(),
        )
    }

    /// Multiplies, relinearizes, and rescales using the NTT-backed
    /// RNS CKKS multiplication path while selecting the evaluation key
    /// from the operands' active chain level.
    pub fn multiply_with_ntt(
        &self,
        lhs: &RnsCkksCiphertext,
        rhs: &RnsCkksCiphertext,
        plan: &RnsNttPlan,
    ) -> RnsCkksCiphertext {
        lhs.assert_matches_chain(self.chain);
        rhs.assert_matches_chain(self.chain);

        assert_eq!(
            lhs.level(),
            rhs.level(),
            "RNS CKKS multiplication requires matching levels"
        );
        assert_eq!(
            lhs.basis(),
            rhs.basis(),
            "RNS CKKS multiplication requires matching bases"
        );

        let multiplication_key = self.keys.multiplication_for(lhs.state());

        multiply_relinearize_rescale_rns_ckks_with_ntt(
            lhs,
            rhs,
            multiplication_key,
            self.chain,
            plan,
        )
    }

    /// Gaussian-noisy bounded CKKS rotation.

    /// Right rotation using a Gaussian-noisy bounded key.
    pub fn rotate_right_bounded_with_ntt(
        &self,
        ciphertext: &RnsCkksCiphertext,
        steps: usize,
        plan: &RnsNttPlan,
    ) -> RnsCkksCiphertext {
        let exponent = super::rotation_exponent_right(ciphertext.rlwe().degree(), steps);
        self.apply_bounded_galois_with_ntt(ciphertext, exponent, plan)
    }

    /// Complex conjugation using a Gaussian-noisy bounded key.
    pub fn conjugate_bounded_with_ntt(
        &self,
        ciphertext: &RnsCkksCiphertext,
        plan: &RnsNttPlan,
    ) -> RnsCkksCiphertext {
        let exponent = super::conjugation_exponent(ciphertext.rlwe().degree());
        self.apply_bounded_galois_with_ntt(ciphertext, exponent, plan)
    }

    /// Shared level-aware Gaussian automorphism dispatch.
    fn apply_bounded_galois_with_ntt(
        &self,
        ciphertext: &RnsCkksCiphertext,
        exponent: usize,
        plan: &RnsNttPlan,
    ) -> RnsCkksCiphertext {
        ciphertext.assert_matches_chain(self.chain);

        assert_eq!(
            plan.moduli(),
            ciphertext.basis().moduli(),
            "Gaussian automorphism NTT basis mismatch"
        );

        assert_eq!(
            plan.degree(),
            ciphertext.rlwe().degree(),
            "Gaussian automorphism NTT degree mismatch"
        );

        let key = self.keys.bounded_galois_for(ciphertext.state(), exponent);

        let result =
            super::apply_bounded_rns_galois_automorphism_with_ntt(ciphertext.rlwe(), key, plan);

        RnsCkksCiphertext::new(result, ciphertext.state().clone(), self.chain)
    }

    pub fn rotate_left_bounded_with_ntt(
        &self,
        ciphertext: &RnsCkksCiphertext,
        steps: usize,
        plan: &RnsNttPlan,
    ) -> RnsCkksCiphertext {
        ciphertext.assert_matches_chain(self.chain);

        assert_eq!(
            plan.moduli(),
            ciphertext.basis().moduli(),
            "rotation NTT basis mismatch"
        );

        assert_eq!(
            plan.degree(),
            ciphertext.rlwe().degree(),
            "rotation NTT degree mismatch"
        );

        let exponent = super::rotation_exponent_left(ciphertext.rlwe().degree(), steps);

        let key = self.keys.bounded_galois_for(ciphertext.state(), exponent);

        super::rotate_left_bounded_rns_ckks_with_ntt(ciphertext, steps, key, self.chain, plan)
    }

    pub fn rotate_left(&self, ciphertext: &RnsCkksCiphertext, steps: usize) -> RnsCkksCiphertext {
        rotate_left_with_evaluation_keys(ciphertext, steps, self.keys, self.chain)
    }

    pub fn rotate_right(&self, ciphertext: &RnsCkksCiphertext, steps: usize) -> RnsCkksCiphertext {
        rotate_right_with_evaluation_keys(ciphertext, steps, self.keys, self.chain)
    }

    pub fn conjugate(&self, ciphertext: &RnsCkksCiphertext) -> RnsCkksCiphertext {
        conjugate_with_evaluation_keys(ciphertext, self.keys, self.chain)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    use crate::ckks::{
        conjugation_exponent, rotation_exponent_left, rotation_exponent_right, BoundedRnsGaloisKey,
        CkksChainState, RnsCkksEvaluationKeys, RnsCkksLevelKeys,
    };
    use crate::grafting::{RnsGadgetLayout, RnsMultiplicationKey, RnsRlweCiphertext};
    use crate::ring::{Modulus, ModulusBasis, ModulusChain, Polynomial};
    use crate::rlwe::RlweCiphertext;

    use super::*;

    fn chain() -> ModulusChain {
        ModulusChain::from_top_basis(ModulusBasis::new(vec![
            Modulus::new(12_289),
            Modulus::new(40_961),
            Modulus::new(65_537),
        ]))
    }

    fn secret() -> Vec<i8> {
        vec![-1, 0, 1, 1, 0, -1, 1, 0]
    }

    fn zero_ciphertext(chain: &ModulusChain, level: usize, scale: f64) -> RnsCkksCiphertext {
        let degree = 8;

        let limbs = chain
            .level(level)
            .moduli()
            .iter()
            .copied()
            .map(|modulus| {
                RlweCiphertext::new(
                    Polynomial::zero(modulus, degree),
                    Polynomial::zero(modulus, degree),
                )
            })
            .collect();

        RnsCkksCiphertext::new(
            RnsRlweCiphertext::from_limbs(limbs),
            CkksChainState::new(chain, level, scale),
            chain,
        )
    }

    fn block_sizes(basis_len: usize) -> Vec<usize> {
        match basis_len {
            3 => vec![1, 2],
            2 => vec![1, 1],
            1 => vec![1],
            _ => panic!("unexpected test basis size"),
        }
    }

    fn level_keys(
        chain: &ModulusChain,
        level: usize,
        secret: &[i8],
        seed: u64,
    ) -> RnsCkksLevelKeys {
        use crate::grafting::{BoundedGadgetLayout, BoundedRnsKeygenConfig};
        use crate::rlwe::ErrorDistribution;

        let basis = chain.level(level).clone();

        let mut keys = RnsCkksLevelKeys::new(level, basis.clone());

        if chain.has_next_level(level) {
            let mut multiplication_rng = ChaCha20Rng::seed_from_u64(seed ^ 0x1000);

            let multiplication_key = RnsMultiplicationKey::generate_with_rng(
                secret.len(),
                2,
                0,
                secret,
                RnsGadgetLayout::new(basis.clone(), block_sizes(basis.len())),
                &mut multiplication_rng,
            );

            keys.set_multiplication_key(multiplication_key);
        }

        let exponents = [
            rotation_exponent_left(secret.len(), 1),
            rotation_exponent_right(secret.len(), 1),
            conjugation_exponent(secret.len()),
        ];

        for (index, exponent) in exponents.into_iter().enumerate() {
            /*
             * For degree 8, left-1, right-1, and conjugation are distinct.
             * Future parameter sets may deduplicate before insertion.
             */
            let mut rng = ChaCha20Rng::seed_from_u64(seed ^ 0x2000 ^ index as u64);

            let plan = RnsNttPlan::new(basis.moduli().to_vec(), secret.len());

            let key = BoundedRnsGaloisKey::generate_with_distribution_ntt_rng(
                BoundedRnsKeygenConfig {
                    plaintext_modulus: 2,
                    layout: BoundedGadgetLayout::new(basis.clone(), 8),
                    plan: &plan,
                },
                secret,
                exponent,
                ErrorDistribution::DiscreteGaussian { sigma: 3.19 },
                &mut rng,
            );

            keys.insert_bounded_galois_key(key);
        }

        keys
    }

    fn evaluation_keys(chain: &ModulusChain) -> RnsCkksEvaluationKeys {
        let secret = secret();

        let mut keys = RnsCkksEvaluationKeys::new();

        for level in 0..=chain.max_level() {
            keys.insert_level(level_keys(chain, level, &secret, 0xCB00 ^ level as u64));
        }

        keys
    }

    #[test]
    fn evaluator_preserves_configuration() {
        let chain = chain();

        let keys = evaluation_keys(&chain);

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        assert_eq!(evaluator.chain(), &chain);

        assert_eq!(evaluator.keys(), &keys);
    }

    fn ckks_test_scale_strategy() -> impl Strategy<Value = f64> {
        prop_oneof![
            Just(256.0),
            Just(512.0),
            Just(1024.0),
            Just(4096.0),
            Just(32_768.0),
            Just(65_537.0),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 32,
            max_shrink_iters: 2048,
            .. ProptestConfig::default()
        })]

        #[test]
        fn property_add_sub_preserve_generated_state(
            level in 0usize..3,
            scale in ckks_test_scale_strategy(),
        ) {
            let chain = chain();
            let keys = evaluation_keys(&chain);
            let evaluator =
                RnsCkksEvaluator::new(&chain, &keys);

            let lhs =
                zero_ciphertext(&chain, level, scale);
            let rhs =
                zero_ciphertext(&chain, level, scale);

            let sum = evaluator.add(&lhs, &rhs);
            let difference = evaluator.sub(&lhs, &rhs);

            for result in [&sum, &difference] {
                prop_assert_eq!(result.level(), level);
                prop_assert_eq!(
                    result.basis(),
                    chain.level(level),
                );
                prop_assert_eq!(result.scale(), scale);
            }
        }

        #[test]
        fn property_rotations_preserve_generated_state(
            level in 0usize..3,
            scale in ckks_test_scale_strategy(),
            rotate_left in any::<bool>(),
        ) {
            let chain = chain();
            let keys = evaluation_keys(&chain);
            let evaluator =
                RnsCkksEvaluator::new(&chain, &keys);

            let ciphertext =
                zero_ciphertext(&chain, level, scale);

            let output = if rotate_left {
                evaluator.rotate_left(&ciphertext, 1)
            } else {
                evaluator.rotate_right(&ciphertext, 1)
            };

            prop_assert_eq!(
                output.level(),
                ciphertext.level(),
            );
            prop_assert_eq!(
                output.basis(),
                ciphertext.basis(),
            );
            prop_assert_eq!(
                output.scale(),
                ciphertext.scale(),
            );
        }

        #[test]
        fn property_conjugation_preserves_generated_state(
            level in 0usize..3,
            scale in ckks_test_scale_strategy(),
        ) {
            let chain = chain();
            let keys = evaluation_keys(&chain);
            let evaluator =
                RnsCkksEvaluator::new(&chain, &keys);

            let ciphertext =
                zero_ciphertext(&chain, level, scale);

            let output = evaluator.conjugate(&ciphertext);

            prop_assert_eq!(
                output.level(),
                ciphertext.level(),
            );
            prop_assert_eq!(
                output.basis(),
                ciphertext.basis(),
            );
            prop_assert_eq!(
                output.scale(),
                ciphertext.scale(),
            );
        }
    }

    #[test]
    fn evaluator_add_preserves_active_state() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 1, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 65_537.0);
        let result = evaluator.add(&lhs, &rhs);

        assert_eq!(result.level(), lhs.level());
        assert_eq!(result.basis(), lhs.basis());
        assert_eq!(result.scale(), lhs.scale());
    }

    #[test]
    #[should_panic(expected = "RNS CKKS addition requires matching levels")]
    fn evaluator_add_rejects_mismatched_levels() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 65_537.0);
        let _ = evaluator.add(&lhs, &rhs);
    }

    #[test]
    #[should_panic(expected = "RNS CKKS addition requires matching scales")]
    fn evaluator_add_rejects_mismatched_scales() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 1, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 32_768.0);
        let _ = evaluator.add(&lhs, &rhs);
    }

    #[test]
    fn evaluator_sub_preserves_active_state() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 1, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 65_537.0);
        let result = evaluator.sub(&lhs, &rhs);

        assert_eq!(result.level(), lhs.level());
        assert_eq!(result.basis(), lhs.basis());
        assert_eq!(result.scale(), lhs.scale());
    }

    #[test]
    #[should_panic(expected = "RNS CKKS subtraction requires matching levels")]
    fn evaluator_sub_rejects_mismatched_levels() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 65_537.0);

        let _ = evaluator.sub(&lhs, &rhs);
    }

    #[test]
    #[should_panic(expected = "RNS CKKS subtraction requires matching scales")]
    fn evaluator_sub_rejects_mismatched_scales() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 1, 65_537.0);
        let rhs = zero_ciphertext(&chain, 1, 32_768.0);

        let _ = evaluator.sub(&lhs, &rhs);
    }

    #[test]
    fn evaluator_ntt_multiply_selects_active_level_key() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 256.0);
        let rhs = zero_ciphertext(&chain, 0, 512.0);
        let plan = RnsNttPlan::new(chain.level(0).moduli().to_vec(), 8);

        let result = evaluator.multiply_with_ntt(&lhs, &rhs, &plan);

        assert_eq!(result.level(), 1);
        assert_eq!(result.basis(), chain.level(1));
        assert_eq!(
            result.scale(),
            256.0 * 512.0 / chain.dropped_modulus(0).unwrap().value() as f64
        );
    }

    #[test]
    fn evaluator_multiply_selects_active_level_key() {
        let chain = chain();

        let keys = evaluation_keys(&chain);

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 256.0);

        let rhs = zero_ciphertext(&chain, 0, 512.0);

        let result = evaluator.multiply(&lhs, &rhs);

        assert_eq!(result.level(), 1);

        assert_eq!(result.basis(), chain.level(1));
    }

    #[test]
    fn evaluator_rotations_preserve_state() {
        let chain = chain();

        let keys = evaluation_keys(&chain);

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let ciphertext = zero_ciphertext(&chain, 1, 65_537.0);

        let left = evaluator.rotate_left(&ciphertext, 1);

        let right = evaluator.rotate_right(&ciphertext, 1);

        for output in [left, right] {
            assert_eq!(output.level(), ciphertext.level());

            assert_eq!(output.basis(), ciphertext.basis());

            assert_eq!(output.scale(), ciphertext.scale());
        }
    }

    #[test]
    fn evaluator_conjugation_preserves_state() {
        let chain = chain();

        let keys = evaluation_keys(&chain);

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let ciphertext = zero_ciphertext(&chain, 0, 65_537.0);

        let output = evaluator.conjugate(&ciphertext);

        assert_eq!(output.level(), ciphertext.level());

        assert_eq!(output.basis(), ciphertext.basis());

        assert_eq!(output.scale(), ciphertext.scale());
    }

    #[test]
    fn evaluator_can_continue_after_multiplication() {
        let chain = chain();

        let keys = evaluation_keys(&chain);

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 256.0);

        let rhs = zero_ciphertext(&chain, 0, 256.0);

        let product = evaluator.multiply(&lhs, &rhs);

        assert_eq!(product.level(), 1);

        let rotated = evaluator.rotate_left(&product, 1);

        assert_eq!(rotated.level(), 1);

        let conjugated = evaluator.conjugate(&rotated);

        assert_eq!(conjugated.level(), 1);
    }

    #[test]
    fn evaluator_prepared_multiply_matches_existing_paths() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let lhs = zero_ciphertext(&chain, 0, 256.0);
        let rhs = zero_ciphertext(&chain, 0, 512.0);

        let degree = lhs.rlwe().degree();
        let plan = RnsNttPlan::new(chain.level(0).moduli().to_vec(), degree);

        let mut context = crate::ckks::PreparedRnsCkksMultiplicationContext::new(&chain, &keys);

        context.prepare_level(0, degree);

        let canonical = evaluator.multiply(&lhs, &rhs);
        let ntt = evaluator.multiply_with_ntt(&lhs, &rhs, &plan);
        let prepared = evaluator.multiply_prepared(&lhs, &rhs, &context);

        assert_eq!(canonical.rlwe(), ntt.rlwe());
        assert_eq!(ntt.rlwe(), prepared.rlwe());

        assert_eq!(canonical.state(), ntt.state());
        assert_eq!(ntt.state(), prepared.state());

        assert_eq!(prepared.level(), 1);
        assert_eq!(prepared.basis(), chain.level(1));
        assert_eq!(
            prepared.scale(),
            256.0 * 512.0 / chain.dropped_modulus(0).unwrap().value() as f64
        );
    }

    #[test]
    fn evaluator_prepared_nonzero_multilevel_exact_equivalence() {
        use crate::grafting::encrypt_rns_raw_with_ntt_rng;
        use crate::ring::RnsPolynomial;

        let chain = chain();
        let keys = evaluation_keys(&chain);
        let evaluator = RnsCkksEvaluator::new(&chain, &keys);
        let degree = secret().len();

        let mut context = crate::ckks::PreparedRnsCkksMultiplicationContext::new(&chain, &keys);

        context.prepare_level(0, degree);
        context.prepare_level(1, degree);

        assert_eq!(context.level_count(), 2);

        for level in 0..=1 {
            let basis = chain.level(level);
            let plan = RnsNttPlan::new(basis.moduli().to_vec(), degree);

            let lhs_message = RnsPolynomial::from_coefficients(
                basis.moduli().to_vec(),
                &[1_u128, 2, 3, 4, 5, 6, 7, 8],
            );

            let rhs_message = RnsPolynomial::from_coefficients(
                basis.moduli().to_vec(),
                &[8_u128, 7, 6, 5, 4, 3, 2, 1],
            );

            for seed in 0_u64..16 {
                let mut lhs_rng = ChaCha20Rng::seed_from_u64(seed ^ 0xE120 ^ level as u64);
                let mut rhs_rng = ChaCha20Rng::seed_from_u64(seed ^ 0xE130 ^ level as u64);

                let lhs_rlwe = encrypt_rns_raw_with_ntt_rng(
                    &lhs_message,
                    2,
                    0,
                    &secret(),
                    &plan,
                    &mut lhs_rng,
                );

                let rhs_rlwe = encrypt_rns_raw_with_ntt_rng(
                    &rhs_message,
                    2,
                    0,
                    &secret(),
                    &plan,
                    &mut rhs_rng,
                );

                let lhs = RnsCkksCiphertext::new(
                    lhs_rlwe,
                    CkksChainState::new(&chain, level, 256.0),
                    &chain,
                );

                let rhs = RnsCkksCiphertext::new(
                    rhs_rlwe,
                    CkksChainState::new(&chain, level, 512.0),
                    &chain,
                );

                let canonical = evaluator.multiply(&lhs, &rhs);
                let ntt = evaluator.multiply_with_ntt(&lhs, &rhs, &plan);
                let prepared = evaluator.multiply_prepared(&lhs, &rhs, &context);

                assert_eq!(
                    prepared, canonical,
                    "prepared/canonical mismatch: level={level}, seed={seed}"
                );

                assert_eq!(
                    prepared, ntt,
                    "prepared/NTT mismatch: level={level}, seed={seed}"
                );

                assert_eq!(prepared.level(), level + 1);
                assert_eq!(prepared.basis(), chain.level(level + 1));

                let expected_scale =
                    256.0 * 512.0 / chain.dropped_modulus(level).unwrap().value() as f64;

                assert_eq!(prepared.scale(), expected_scale);
            }
        }

        println!("N4_E12_4C7_EXACT_EQUIVALENCE=PASS LEVELS=2 SEEDS_PER_LEVEL=16");
    }

    #[test]
    #[should_panic(expected = "prepared CKKS context must use evaluator chain and keys")]
    fn evaluator_prepared_rejects_different_key_source() {
        let chain = chain();
        let keys = evaluation_keys(&chain);
        let other_keys = keys.clone();

        let evaluator = RnsCkksEvaluator::new(&chain, &keys);

        let mut context =
            crate::ckks::PreparedRnsCkksMultiplicationContext::new(&chain, &other_keys);

        context.prepare_level(0, secret().len());

        let lhs = zero_ciphertext(&chain, 0, 256.0);
        let rhs = zero_ciphertext(&chain, 0, 512.0);

        let _ = evaluator.multiply_prepared(&lhs, &rhs, &context);
    }
}
