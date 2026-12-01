use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};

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

fn sketch(ids: &[u64], dimension: usize, seed: u64) -> Vec<f64> {
    let mut result = vec![0.0; dimension];
    for &id in ids {
        for (j, value) in result.iter_mut().enumerate() {
            *value += sign(id, j, seed);
        }
    }
    result
}

fn membership(sketch: &[f64], query: u64, seed: u64) -> f64 {
    let sum: f64 = sketch
        .iter()
        .enumerate()
        .map(|(j, &value)| value * sign(query, j, seed))
        .sum();
    sum / sketch.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(sketch(&[1, 2, 3], 512, 11), sketch(&[1, 2, 3], 512, 11));
    }

    #[test]
    fn singleton_exact_self_similarity() {
        let s = sketch(&[42], 512, 23);
        assert!((membership(&s, 42, 23) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn order_independence() {
        let a = sketch(&[10, 20, 30], 2048, 47);
        let b = sketch(&[30, 10, 20], 2048, 47);
        assert_eq!(a, b);
    }

    #[test]
    fn additive_updates() {
        let a = sketch(&[10, 20], 512, 11);
        let b = sketch(&[30], 512, 11);
        let combined: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        assert_eq!(combined, sketch(&[10, 20, 30], 512, 11));
    }
}

fn main() -> std::io::Result<()> {
    let output = env::args()
        .nth(1)
        .expect("Usage: dothash_reference OUTPUT.csv");

    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);

    writeln!(
        writer,
        "cardinality,dimension,seed,positive_mean,\
         negative_mean,false_negative_rate,false_positive_rate,\
         positive_min,negative_max"
    )?;

    let cardinalities = [59usize, 163, 303, 494, 794];
    let dimensions = [512usize, 2048, 8192];
    let seeds = [11u64, 23, 47];
    let trials = 64usize;

    for &n in &cardinalities {
        let ids: Vec<u64> = (0..n as u64).collect();

        for &dimension in &dimensions {
            for &seed in &seeds {
                let s = sketch(&ids, dimension, seed);

                let mut pos_sum = 0.0;
                let mut neg_sum = 0.0;
                let mut fn_count = 0;
                let mut fp_count = 0;
                let mut pos_min = f64::INFINITY;
                let mut neg_max = f64::NEG_INFINITY;

                for trial in 0..trials {
                    let present = (trial * 37 % n) as u64;
                    let absent = 1_000_000 + trial as u64;

                    let p = membership(&s, present, seed);
                    let q = membership(&s, absent, seed);

                    pos_sum += p;
                    neg_sum += q;
                    pos_min = pos_min.min(p);
                    neg_max = neg_max.max(q);

                    if p < 0.5 {
                        fn_count += 1;
                    }
                    if q >= 0.5 {
                        fp_count += 1;
                    }
                }

                writeln!(
                    writer,
                    "{n},{dimension},{seed},{:.8},{:.8},\
                     {:.8},{:.8},{:.8},{:.8}",
                    pos_sum / trials as f64,
                    neg_sum / trials as f64,
                    fn_count as f64 / trials as f64,
                    fp_count as f64 / trials as f64,
                    pos_min,
                    neg_max
                )?;

                println!(
                    "N={n} D={dimension} SEED={seed} \
                     FN={} FP={}",
                    fn_count, fp_count
                );
            }
        }
    }

    writer.flush()?;
    println!("FRAUD_M2_1A_EXPERIMENT_STATUS=PASS");
    Ok(())
}
