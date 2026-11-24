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

/// One unnormalized HDC prototype update.
///
/// `masks[i]` is the assignment weight of sample `i`
/// for the selected cluster. Normalization is separate.
pub fn prototype_update(
    prototype: &[f64],
    samples: &[&[f64]],
    masks: &[f64],
    gamma: f64,
) -> Vec<f64> {
    assert!(!prototype.is_empty(), "empty prototype");
    assert_eq!(samples.len(), masks.len(), "mask count mismatch");
    assert!(
        gamma.is_finite() && (0.0..=1.0).contains(&gamma),
        "invalid learning rate"
    );
    assert!(prototype.iter().all(|x| x.is_finite()));
    assert!(masks.iter().all(|x| x.is_finite()));

    let mut updated: Vec<f64> = prototype.iter().map(|x| (1.0 - gamma) * x).collect();

    for (sample, &mask) in samples.iter().zip(masks.iter()) {
        assert_eq!(sample.len(), prototype.len(), "dimension mismatch");
        assert!(sample.iter().all(|x| x.is_finite()));

        for (dst, &value) in updated.iter_mut().zip(sample.iter()) {
            *dst += gamma * mask * value;
        }
    }

    updated
}

#[cfg(test)]
mod clustering_update_tests {
    use super::*;

    #[test]
    fn zero_masks_preserve_scaled_prototype() {
        let result = prototype_update(&[1.0, 0.0], &[&[0.0, 1.0]], &[0.0], 0.1);
        assert!((result[0] - 0.9).abs() < 1e-12);
        assert!(result[1].abs() < 1e-12);
    }

    #[test]
    fn weighted_update_matches_reference() {
        let result = prototype_update(&[1.0, 0.0], &[&[1.0, 0.0], &[0.0, 1.0]], &[1.0, 0.5], 0.1);
        assert!((result[0] - 1.0).abs() < 1e-12);
        assert!((result[1] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn normalized_update_has_unit_norm() {
        let updated = prototype_update(&[1.0, 0.0], &[&[0.0, 1.0]], &[1.0], 0.1);
        let normalized = normalize(&updated);
        assert!((similarity(&normalized, &normalized) - 1.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "mask count mismatch")]
    fn rejects_mask_count_mismatch() {
        prototype_update(&[1.0], &[&[1.0]], &[], 0.1);
    }
}

/// Similarity scores between a sample and cluster prototypes.
///
/// The returned scores preserve the prototype ordering.
/// For unit-normalized operands, dot products equal cosine similarity.
pub fn cluster_similarities(sample: &[f64], prototypes: &[&[f64]]) -> Vec<f64> {
    assert!(!prototypes.is_empty(), "empty prototype set");
    prototypes
        .iter()
        .map(|prototype| similarity(sample, prototype))
        .collect()
}

#[cfg(test)]
mod clustering_similarity_tests {
    use super::*;

    #[test]
    fn scores_match_expected_dot_products() {
        let sample = [1.0, 0.0];
        let prototypes: [&[f64]; 3] = [&[1.0, 0.0], &[0.0, 1.0], &[-1.0, 0.0]];

        assert_eq!(
            cluster_similarities(&sample, &prototypes),
            vec![1.0, 0.0, -1.0]
        );
    }

    #[test]
    fn scores_preserve_cluster_order() {
        let sample = [0.0, 1.0];
        let prototypes: [&[f64]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];

        assert_eq!(cluster_similarities(&sample, &prototypes), vec![0.0, 1.0]);
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn rejects_inconsistent_prototype_dimensions() {
        cluster_similarities(&[1.0, 0.0], &[&[1.0, 0.0], &[1.0]]);
    }
}

/// Exact plaintext assignment oracle.
///
/// Returns a one-hot mask for the highest similarity score.
/// Ties are resolved by selecting the lowest cluster index.
/// This is a validation oracle, not an encrypted comparison.
pub fn exact_assignment(scores: &[f64]) -> Vec<f64> {
    assert!(!scores.is_empty(), "empty similarity scores");
    assert!(scores.iter().all(|x| x.is_finite()));

    let winner = scores
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
        .expect("nonempty scores")
        .0;

    let mut mask = vec![0.0; scores.len()];
    mask[winner] = 1.0;
    mask
}

#[cfg(test)]
mod clustering_assignment_tests {
    use super::*;

    #[test]
    fn selects_highest_similarity() {
        assert_eq!(exact_assignment(&[0.2, 0.9, 0.3]), vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn handles_negative_similarities() {
        assert_eq!(exact_assignment(&[-0.8, -0.1, -0.5]), vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn ties_select_first_cluster() {
        assert_eq!(exact_assignment(&[0.7, 0.7, 0.2]), vec![1.0, 0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "empty similarity scores")]
    fn rejects_empty_scores() {
        exact_assignment(&[]);
    }
}

/// One plaintext clustering iteration using exact assignments.
///
/// All assignments use the original prototypes. Updates are
/// applied synchronously. This is a functional oracle, not
/// the paper's polynomial-comparison encrypted algorithm.
pub fn clustering_step(samples: &[&[f64]], prototypes: &[Vec<f64>], gamma: f64) -> Vec<Vec<f64>> {
    assert!(!samples.is_empty(), "empty sample batch");
    assert!(!prototypes.is_empty(), "empty prototype set");

    let dimension = prototypes[0].len();
    assert!(dimension > 0, "empty prototype");
    assert!(prototypes.iter().all(|p| p.len() == dimension));

    let refs: Vec<&[f64]> = prototypes.iter().map(Vec::as_slice).collect();

    let assignments: Vec<Vec<f64>> = samples
        .iter()
        .map(|sample| exact_assignment(&cluster_similarities(sample, &refs)))
        .collect();

    (0..prototypes.len())
        .map(|cluster| {
            let masks: Vec<f64> = assignments.iter().map(|row| row[cluster]).collect();

            let updated = prototype_update(&prototypes[cluster], samples, &masks, gamma);
            normalize(&updated)
        })
        .collect()
}

#[cfg(test)]
mod clustering_step_tests {
    use super::*;

    #[test]
    fn zero_learning_rate_preserves_prototypes() {
        let samples: [&[f64]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];

        let prototypes = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        let result = clustering_step(&samples, &prototypes, 0.0);

        assert_eq!(result, prototypes);
    }

    #[test]
    fn training_moves_prototype_toward_assigned_sample() {
        let samples: [&[f64]; 1] = [&[0.8, 0.6]];

        let prototypes = vec![vec![1.0, 0.0], vec![-1.0, 0.0]];

        let result = clustering_step(&samples, &prototypes, 0.5);

        assert!(result[0][1] > 0.0);
        assert!(result[0][0] < 1.0);

        assert!((similarity(&result[0], &result[0]) - 1.0).abs() < 1e-12);

        assert_eq!(result[1], vec![-1.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "empty sample batch")]
    fn rejects_empty_batch() {
        clustering_step(&[], &[vec![1.0, 0.0]], 0.1);
    }
}
