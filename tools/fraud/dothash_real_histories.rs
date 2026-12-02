use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

const DIMENSIONS: [usize; 3] = [512, 2048, 8192];
const SEEDS: [u64; 5] = [11, 23, 47, 71, 101];

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn sign(id: u64, j: usize, seed: u64) -> f64 {
    let x =
        seed ^ id.wrapping_mul(0xD6E8FEB86659FD93) ^ (j as u64).wrapping_mul(0xA0761D6478BD642F);

    if mix(x) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn build(ids: &[u64], dimension: usize, seed: u64) -> Vec<f64> {
    let mut sketch = vec![0.0; dimension];

    for &id in ids {
        for (j, value) in sketch.iter_mut().enumerate() {
            *value += sign(id, j, seed);
        }
    }

    sketch
}

fn estimate(sketch: &[f64], query: u64, seed: u64) -> f64 {
    let sum: f64 = sketch
        .iter()
        .enumerate()
        .map(|(j, &value)| value * sign(query, j, seed))
        .sum();

    sum / sketch.len() as f64
}

fn run(input: &str, output: &str) -> io::Result<()> {
    let reader = BufReader::new(File::open(input)?);
    let mut writer = BufWriter::new(File::create_new(output)?);

    writeln!(
        writer,
        "sample_id,stratum,cardinality,truth,dimension,seed,\
estimate,predicted,build_ns,query_ns,sketch_bytes"
    )?;

    let mut queries = 0usize;

    for line in reader.lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();

        assert_eq!(fields.len(), 6);

        let sample_id: usize = fields[0].parse().unwrap();
        let stratum = fields[1];
        let cardinality: usize = fields[2].parse().unwrap();
        let truth: u8 = fields[3].parse().unwrap();
        let query: u64 = fields[4].parse().unwrap();

        let ids: Vec<u64> = if fields[5].is_empty() {
            Vec::new()
        } else {
            fields[5]
                .split(',')
                .map(|v| v.parse::<u64>().unwrap())
                .collect()
        };

        assert_eq!(ids.len(), cardinality);
        assert_eq!(ids.contains(&query), truth == 1);
        assert_eq!(sample_id, queries);

        for dimension in DIMENSIONS {
            for seed in SEEDS {
                let start = Instant::now();
                let sketch = build(&ids, dimension, seed);
                let build_ns = start.elapsed().as_nanos();

                let start = Instant::now();
                let value = estimate(&sketch, query, seed);
                let query_ns = start.elapsed().as_nanos();

                assert!(value.is_finite());
                let predicted = u8::from(value >= 0.5);

                writeln!(
                    writer,
                    "{sample_id},{stratum},{cardinality},{truth},\
{dimension},{seed},{value:.12},{predicted},\
{build_ns},{query_ns},{}",
                    dimension * std::mem::size_of::<f64>()
                )?;
            }
        }

        queries += 1;

        if queries % 32 == 0 {
            println!("DOTHASH_REAL_QUERIES={queries}");
        }
    }

    assert_eq!(queries, 128);
    writer.flush()?;

    println!("DOTHASH_REAL_ESTIMATES={}", queries * 15);
    println!("FRAUD_M2_1B2B_RUST_STATUS=PASS");

    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 3, "Expected INPUT.tsv OUTPUT.csv");
    run(&args[1], &args[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(build(&[1, 2], 512, 11), build(&[1, 2], 512, 11));
    }

    #[test]
    fn exact_singleton_self_match() {
        let sketch = build(&[42], 512, 11);
        assert_eq!(estimate(&sketch, 42, 11), 1.0);
    }

    #[test]
    fn empty_history() {
        let sketch = build(&[], 512, 11);
        assert_eq!(estimate(&sketch, 42, 11), 0.0);
    }

    #[test]
    fn additive_encoding() {
        let a = build(&[1], 512, 11);
        let b = build(&[2], 512, 11);
        let c = build(&[1, 2], 512, 11);

        for j in 0..512 {
            assert_eq!(a[j] + b[j], c[j]);
        }
    }
}
