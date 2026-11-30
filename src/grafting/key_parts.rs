//! Validation for evaluation keys rebuilt from exported parts.
//!
//! Exported parts are raw residues indexed `[digit][limb] -> (b, a)`. They
//! are untrusted: an evaluator typically receives them over a transport.
//! Structural parameters (gadget layout, bases, NTT plans) are never taken
//! from the parts; the receiver supplies them from its own parameter set.
//!
//! Validation is structural only. It cannot detect a well-formed key
//! encrypted under a different secret or for a different automorphism, so
//! key authenticity must come from the transport. The residue layout is an
//! internal representation of this crate version, not a stable wire format.

use std::fmt;

use crate::ring::Modulus;

/// Raw evaluation-key residues indexed `[digit][limb] -> (b, a)`.
pub type EvaluationKeyParts = Vec<Vec<(Vec<u64>, Vec<u64>)>>;

/// Reason a `try_from_parts` constructor rejected evaluation-key parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationKeyPartsError {
    /// The supplied NTT plan does not match the key basis.
    PlanMismatch,
    /// The Galois exponent is even or not reduced modulo `2N`.
    InvalidExponent { exponent: usize },
    /// The number of digits differs from the gadget digit count.
    DigitCount { expected: usize, actual: usize },
    /// A digit has the wrong number of RNS limbs.
    LimbCount {
        digit: usize,
        expected: usize,
        actual: usize,
    },
    /// A residue vector does not have the ring degree.
    Degree {
        digit: usize,
        limb: usize,
        expected: usize,
        actual: usize,
    },
    /// A residue is not reduced modulo its limb modulus.
    NonCanonicalResidue { digit: usize, limb: usize },
}

impl fmt::Display for EvaluationKeyPartsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::PlanMismatch => write!(f, "NTT plan does not match the evaluation-key basis"),
            Self::InvalidExponent { exponent } => {
                write!(
                    f,
                    "Galois exponent {exponent} must be odd and reduced modulo 2N"
                )
            }
            Self::DigitCount { expected, actual } => {
                write!(f, "expected {expected} gadget digits, found {actual}")
            }
            Self::LimbCount {
                digit,
                expected,
                actual,
            } => write!(
                f,
                "digit {digit}: expected {expected} limbs, found {actual}"
            ),
            Self::Degree {
                digit,
                limb,
                expected,
                actual,
            } => write!(
                f,
                "digit {digit}, limb {limb}: expected {expected} residues, found {actual}"
            ),
            Self::NonCanonicalResidue { digit, limb } => {
                write!(
                    f,
                    "digit {digit}, limb {limb}: residue not reduced modulo its limb"
                )
            }
        }
    }
}

impl std::error::Error for EvaluationKeyPartsError {}

/// Checks that `parts` has `digit_count` digits, one `(b, a)` pair per
/// modulus in `moduli`, `degree` residues per vector, and only canonical
/// residues in `[0, q)`.
pub(crate) fn validate_parts(
    parts: &EvaluationKeyParts,
    digit_count: usize,
    moduli: &[Modulus],
    degree: usize,
) -> Result<(), EvaluationKeyPartsError> {
    if parts.len() != digit_count {
        return Err(EvaluationKeyPartsError::DigitCount {
            expected: digit_count,
            actual: parts.len(),
        });
    }

    for (digit, limbs) in parts.iter().enumerate() {
        if limbs.len() != moduli.len() {
            return Err(EvaluationKeyPartsError::LimbCount {
                digit,
                expected: moduli.len(),
                actual: limbs.len(),
            });
        }

        for (limb, ((b, a), modulus)) in limbs.iter().zip(moduli).enumerate() {
            for residues in [b, a] {
                if residues.len() != degree {
                    return Err(EvaluationKeyPartsError::Degree {
                        digit,
                        limb,
                        expected: degree,
                        actual: residues.len(),
                    });
                }

                if residues.iter().any(|&value| value >= modulus.value()) {
                    return Err(EvaluationKeyPartsError::NonCanonicalResidue { digit, limb });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    use super::*;
    use crate::ckks::PreparedHybridRnsGaloisKey;
    use crate::grafting::{
        BoundedGadgetLayout, BoundedRnsKeygenConfig, BoundedRnsMultiplicationKey,
    };
    use crate::ring::{ModulusBasis, RnsNttPlan};
    use crate::rlwe::ErrorDistribution;

    const N: usize = 16;
    const SECRET: [i8; N] = [1, 0, -1, 1, 0, -1, 1, 0, -1, 0, 1, 0, 1, -1, 0, 1];
    const GAUSSIAN: ErrorDistribution = ErrorDistribution::DiscreteGaussian { sigma: 3.19 };
    const Q: [u64; 3] = [12_289, 40_961, 65_537];
    const P: [u64; 2] = [114_689, 786_433];

    fn basis(moduli: &[u64]) -> ModulusBasis {
        ModulusBasis::new(moduli.iter().copied().map(Modulus::new).collect())
    }

    fn plan(moduli: &[u64]) -> RnsNttPlan {
        RnsNttPlan::new(moduli.iter().copied().map(Modulus::new).collect(), N)
    }

    fn layout() -> BoundedGadgetLayout {
        BoundedGadgetLayout::new(basis(&Q), 8)
    }

    fn qp() -> Vec<u64> {
        [Q.as_slice(), P.as_slice()].concat()
    }

    fn hybrid_key() -> PreparedHybridRnsGaloisKey {
        PreparedHybridRnsGaloisKey::generate_with_distribution_ntt_rng(
            layout(),
            basis(&P),
            &SECRET,
            5,
            GAUSSIAN,
            2,
            &plan(&qp()),
            &mut ChaCha20Rng::seed_from_u64(0x4b50_0001),
        )
    }

    fn rebuild_hybrid(
        exponent: usize,
        qp_plan: &RnsNttPlan,
        parts: EvaluationKeyParts,
    ) -> Result<PreparedHybridRnsGaloisKey, EvaluationKeyPartsError> {
        PreparedHybridRnsGaloisKey::try_from_parts(layout(), basis(&P), exponent, qp_plan, parts)
    }

    fn multiplication_key() -> BoundedRnsMultiplicationKey {
        BoundedRnsMultiplicationKey::generate_with_distribution_ntt_rng(
            BoundedRnsKeygenConfig {
                plaintext_modulus: 2,
                layout: layout(),
                plan: &plan(&Q),
            },
            &SECRET,
            GAUSSIAN,
            &mut ChaCha20Rng::seed_from_u64(0x4b50_0002),
        )
    }

    type Edit = fn(&mut EvaluationKeyParts);

    fn edited(parts: &EvaluationKeyParts, edit: Edit) -> EvaluationKeyParts {
        let mut parts = parts.clone();
        edit(&mut parts);
        parts
    }

    #[test]
    fn hybrid_galois_key_round_trips_exactly() {
        let key = hybrid_key();
        assert_eq!(
            rebuild_hybrid(key.exponent(), &plan(&qp()), key.to_parts()),
            Ok(key)
        );
    }

    #[test]
    fn multiplication_key_round_trips_exactly() {
        let key = multiplication_key();
        assert_eq!(
            BoundedRnsMultiplicationKey::try_from_parts(layout(), &plan(&Q), key.to_parts()),
            Ok(key)
        );
    }

    #[test]
    fn hybrid_galois_key_rejects_malformed_parts() {
        use EvaluationKeyPartsError::*;

        let key = hybrid_key();
        let (exponent, digits, parts) = (key.exponent(), key.digit_count(), key.to_parts());
        let qp_plan = plan(&qp());

        assert_eq!(
            rebuild_hybrid(exponent, &plan(&Q), parts.clone()),
            Err(PlanMismatch)
        );
        assert_eq!(
            rebuild_hybrid(
                exponent,
                &plan(&[P.as_slice(), Q.as_slice()].concat()),
                parts.clone()
            ),
            Err(PlanMismatch)
        );

        for invalid in [exponent + 1, exponent + 2 * N, 0, 2 * N + 1] {
            assert_eq!(
                rebuild_hybrid(invalid, &qp_plan, parts.clone()),
                Err(InvalidExponent { exponent: invalid })
            );
        }

        let cases: [(Edit, EvaluationKeyPartsError); 9] = [
            (
                |p| {
                    p.pop();
                },
                DigitCount {
                    expected: digits,
                    actual: digits - 1,
                },
            ),
            (
                |p| p.push(p[0].clone()),
                DigitCount {
                    expected: digits,
                    actual: digits + 1,
                },
            ),
            (
                |p| p.clear(),
                DigitCount {
                    expected: digits,
                    actual: 0,
                },
            ),
            (
                |p| {
                    p[1].pop();
                },
                LimbCount {
                    digit: 1,
                    expected: 5,
                    actual: 4,
                },
            ),
            (
                |p| {
                    p[0][2].0.pop();
                },
                Degree {
                    digit: 0,
                    limb: 2,
                    expected: N,
                    actual: N - 1,
                },
            ),
            (
                |p| p[0][2].1.push(0),
                Degree {
                    digit: 0,
                    limb: 2,
                    expected: N,
                    actual: N + 1,
                },
            ),
            (
                |p| p[0][4].1[3] = P[1],
                NonCanonicalResidue { digit: 0, limb: 4 },
            ),
            (
                |p| p[2][0].0[0] = u64::MAX,
                NonCanonicalResidue { digit: 2, limb: 0 },
            ),
            (
                |p| p[1][3].0[N - 1] = P[0],
                NonCanonicalResidue { digit: 1, limb: 3 },
            ),
        ];

        for (edit, error) in cases {
            assert_eq!(
                rebuild_hybrid(exponent, &qp_plan, edited(&parts, edit)),
                Err(error)
            );
        }
    }

    #[test]
    fn multiplication_key_rejects_malformed_parts() {
        use EvaluationKeyPartsError::*;

        let key = multiplication_key();
        let (digits, parts) = (key.layout().digit_count(), key.to_parts());
        let rebuild = |plan: &RnsNttPlan, parts| {
            BoundedRnsMultiplicationKey::try_from_parts(layout(), plan, parts)
        };

        assert_eq!(rebuild(&plan(&qp()), parts.clone()), Err(PlanMismatch));

        let cases: [(Edit, EvaluationKeyPartsError); 5] = [
            (
                |p| {
                    p.pop();
                },
                DigitCount {
                    expected: digits,
                    actual: digits - 1,
                },
            ),
            (
                |p| {
                    p[0].pop();
                },
                LimbCount {
                    digit: 0,
                    expected: 3,
                    actual: 2,
                },
            ),
            (
                |p| p[1][1].1.truncate(1),
                Degree {
                    digit: 1,
                    limb: 1,
                    expected: N,
                    actual: 1,
                },
            ),
            (
                |p| p[0][1].0[5] = Q[1],
                NonCanonicalResidue { digit: 0, limb: 1 },
            ),
            (
                |p| p[0][2].1[0] = u64::MAX,
                NonCanonicalResidue { digit: 0, limb: 2 },
            ),
        ];

        for (edit, error) in cases {
            assert_eq!(rebuild(&plan(&Q), edited(&parts, edit)), Err(error));
        }
    }
}
