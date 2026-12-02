use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::time::Instant;

const DIMENSIONS: [usize; 3] = [512, 2048, 8192];
const SEEDS: [u64; 5] = [11, 23, 47, 71, 101];
const CARDINALITIES: [usize; 5] = [59, 163, 303, 494, 794];

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn sign(id: u64, coordinate: usize, seed: u64) -> f64 {
    let x = seed
        ^ id.wrapping_mul(0xD6E8FEB86659FD93)
        ^ (coordinate as u64).wrapping_mul(0xA0761D6478BD642F);

    if mix(x) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

struct IncrementalDotHash {
    dimension: usize,
    seed: u64,
    values: Vec<f64>,
    seen: HashSet<u64>,
}

impl IncrementalDotHash {
    fn new(dimension: usize, seed: u64) -> Self {
        assert!(dimension > 0);
        Self {
            dimension,
            seed,
            values: vec![0.0; dimension],
            seen: HashSet::new(),
        }
    }

    fn insert(&mut self, id: u64) -> bool {
        if !self.seen.insert(id) {
            return false;
        }

        for (j, value) in self.values.iter_mut().enumerate() {
            *value += sign(id, j, self.seed);
        }

        true
    }

    fn estimate(&self, id: u64) -> f64 {
        let product: f64 = self
            .values
            .iter()
            .enumerate()
            .map(|(j, value)| value * sign(id, j, self.seed))
            .sum();

        product / self.dimension as f64
    }

    fn cardinality(&self) -> usize {
        self.seen.len()
    }

    fn sketch_bytes(&self) -> usize {
        self.values.len() * std::mem::size_of::<f64>()
    }
}

fn reconstruct(ids: &[u64], dimension: usize, seed: u64) -> Vec<f64> {
    let mut result = vec![0.0; dimension];

    for &id in ids {
        for (j, value) in result.iter_mut().enumerate() {
            *value += sign(id, j, seed);
        }
    }

    result
}

fn run(output: &str) -> io::Result<()> {
    let file = File::create_new(output)?;
    let mut writer = BufWriter::new(file);

    writeln!(
        writer,
        "cardinality,dimension,seed,sketch_bytes,\
update_total_ns,query_present_ns,query_absent_ns,\
present_estimate,absent_estimate,reference_equal"
    )?;

    let mut count = 0usize;

    for dimension in DIMENSIONS {
        for seed in SEEDS {
            let mut sketch = IncrementalDotHash::new(dimension, seed);
            let mut update_total_ns = 0u128;

            for id in 0..794u64 {
                let start = Instant::now();
                assert!(sketch.insert(id));
                update_total_ns += start.elapsed().as_nanos();

                let n = sketch.cardinality();
                if !CARDINALITIES.contains(&n) {
                    continue;
                }

                let ids: Vec<u64> = (0..n as u64).collect();
                let reference = reconstruct(&ids, dimension, seed);

                let equal = sketch.values == reference;
                assert!(equal, "Incremental/reference mismatch");

                let present = (n - 1) as u64;
                let absent = 1_000_000u64 + n as u64;

                let start = Instant::now();
                let p = sketch.estimate(present);
                let present_ns = start.elapsed().as_nanos();

                let start = Instant::now();
                let q = sketch.estimate(absent);
                let absent_ns = start.elapsed().as_nanos();

                assert!(p.is_finite() && q.is_finite());

                writeln!(
                    writer,
                    "{n},{dimension},{seed},{},{},\
{present_ns},{absent_ns},{p:.12},{q:.12},{}",
                    sketch.sketch_bytes(),
                    update_total_ns,
                    equal
                )?;

                println!(
                    "N={n} D={dimension} SEED={seed} \
REFERENCE_EQUAL={equal}"
                );
                count += 1;
            }
        }
    }

    assert_eq!(count, 75);
    writer.flush()?;

    println!("INCREMENTAL_DOTHASH_CONFIGURATIONS={count}");
    println!("FRAUD_M2_2D1_EXPERIMENT_STATUS=PASS");
    Ok(())
}

fn main() -> io::Result<()> {
    let output = env::args()
        .nth(1)
        .expect("Usage: dothash_incremental OUTPUT.csv");
    run(&output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_equals_reconstruction() {
        for d in DIMENSIONS {
            for seed in SEEDS {
                let mut state = IncrementalDotHash::new(d, seed);
                for id in 0..59u64 {
                    assert!(state.insert(id));
                }
                let ids: Vec<u64> = (0..59).collect();
                assert_eq!(state.values, reconstruct(&ids, d, seed));
            }
        }
    }

    #[test]
    fn duplicate_insertions_are_idempotent() {
        let mut state = IncrementalDotHash::new(512, 11);
        assert!(state.insert(42));
        let original = state.values.clone();

        assert!(!state.insert(42));
        assert_eq!(state.values, original);
        assert_eq!(state.cardinality(), 1);
    }

    #[test]
    fn singleton_and_empty_history() {
        let mut state = IncrementalDotHash::new(512, 23);
        assert_eq!(state.estimate(42), 0.0);

        state.insert(42);
        assert_eq!(state.estimate(42), 1.0);
    }

    #[test]
    fn same_timestamp_snapshot_isolation() {
        let mut state = IncrementalDotHash::new(512, 11);
        assert!(state.insert(10));

        let previous = state.values.clone();

        // Both transactions must observe identical prior state.
        let first = state.estimate(20);
        let second = state.estimate(20);
        assert_eq!(first, second);
        assert_eq!(state.values, previous);
        assert!(!state.seen.contains(&20));

        // Apply updates only after all queries in the group.
        assert!(state.insert(20));
        assert!(!state.insert(20));

        assert_eq!(state.cardinality(), 2);
        assert_ne!(state.values, previous);

        let expected = reconstruct(&[10, 20], 512, 11);
        assert_eq!(state.values, expected);

        // After the group, a query observes updated history.
        let updated = state.estimate(20);
        assert_ne!(updated, first);
        assert!(updated.is_finite());
    }

    #[test]
    fn byte_accounting() {
        for d in DIMENSIONS {
            let state = IncrementalDotHash::new(d, 11);
            assert_eq!(state.sketch_bytes(), d * 8);
        }
    }
}
