//! Minimal plaintext HDC operations for clustering.
//! Reuses FHE-rs matrix and eBLAS semantics.

use crate::eblas::{dot_pp, DotShape};
use crate::matrix::BatchMatrix;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Generate a reproducible bipolar hypervector.
pub fn bipolar(dimension: usize, seed: u64) -> Vec<f64> {
    assert!(dimension > 0, "dimension must be positive");
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    (0..dimension)
        .map(|_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 })
        .collect()
}

/// Add hypervectors without sign thresholding.
pub fn bundle(vectors: &[&[f64]]) -> Vec<f64> {
    assert!(!vectors.is_empty(), "empty bundle");
    let dimension = vectors[0].len();
    assert!(dimension > 0, "empty hypervector");
    let mut result = vec![0.0; dimension];

    for vector in vectors {
        assert_eq!(vector.len(), dimension, "dimension mismatch");
        assert!(vector.iter().all(|x| x.is_finite()));
        for (dst, value) in result.iter_mut().zip(vector.iter()) {
            *dst += value;
        }
    }
    result
}

/// Dot-product similarity through existing eBLAS.
pub fn similarity(lhs: &[f64], rhs: &[f64]) -> f64 {
    assert!(!lhs.is_empty(), "empty hypervector");
    assert_eq!(lhs.len(), rhs.len(), "dimension mismatch");
    assert!(lhs.iter().chain(rhs.iter()).all(|x| x.is_finite()));

    let left = BatchMatrix::from_vec_column_major(1, lhs.len(), 1, lhs.to_vec());
    let right = BatchMatrix::from_vec_column_major(rhs.len(), 1, 1, rhs.to_vec());

    *dot_pp(DotShape::new(lhs.len()), &left, &right).get(0, 0, 0)
}

/// Unit L2 normalization; rejects zero and nonfinite norms.
pub fn normalize(vector: &[f64]) -> Vec<f64> {
    assert!(!vector.is_empty(), "empty hypervector");
    assert!(vector.iter().all(|x| x.is_finite()));
    let norm = similarity(vector, vector).sqrt();
    assert!(norm.is_finite() && norm > 0.0, "invalid norm");
    vector.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bipolar_is_deterministic() {
        let a = bipolar(512, 42);
        assert_eq!(a, bipolar(512, 42));
        assert!(a.iter().all(|x| *x == 1.0 || *x == -1.0));
    }

    #[test]
    fn bundling_preserves_additive_semantics() {
        let a = [1.0, -1.0, 1.0];
        let b = [-1.0, 1.0, 1.0];
        assert_eq!(bundle(&[&a, &b]), vec![0.0, 0.0, 2.0]);
    }

    #[test]
    fn similarity_reuses_eblas_dot() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        assert_eq!(similarity(&a, &b), 32.0);
        assert_eq!(similarity(&a, &a), 14.0);
    }

    #[test]
    fn normalization_produces_unit_length() {
        let v = normalize(&[3.0, 4.0]);
        assert!((similarity(&v, &v) - 1.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn rejects_mismatched_dimensions() {
        similarity(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "invalid norm")]
    fn rejects_zero_norm() {
        normalize(&[0.0, 0.0]);
    }
}
