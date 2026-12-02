use std::collections::HashSet;
use std::io::{self, BufRead, BufWriter, Write};
use std::time::Instant;

const DIMENSIONS: [usize; 3] = [512, 2048, 8192];
const SEED: u64 = 11;

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn sign(id: u64, j: usize) -> f64 {
    let x =
        SEED ^ id.wrapping_mul(0xD6E8FEB86659FD93) ^ (j as u64).wrapping_mul(0xA0761D6478BD642F);

    if mix(x) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

struct CardState {
    seen: HashSet<u64>,
    sketches: [Vec<f64>; 3],
}

impl CardState {
    fn new() -> Self {
        Self {
            seen: HashSet::new(),
            sketches: [
                vec![0.0; DIMENSIONS[0]],
                vec![0.0; DIMENSIONS[1]],
                vec![0.0; DIMENSIONS[2]],
            ],
        }
    }

    fn insert(&mut self, id: u64) -> bool {
        if !self.seen.insert(id) {
            return false;
        }

        // All dimensions share the first 512/2048 signs.
        for j in 0..DIMENSIONS[2] {
            let value = sign(id, j);

            self.sketches[2][j] += value;

            if j < DIMENSIONS[1] {
                self.sketches[1][j] += value;
            }
            if j < DIMENSIONS[0] {
                self.sketches[0][j] += value;
            }
        }

        true
    }

    fn estimates(&self, id: u64) -> [f64; 3] {
        let mut sums = [0.0f64; 3];

        for j in 0..DIMENSIONS[2] {
            let s = sign(id, j);
            sums[2] += self.sketches[2][j] * s;

            if j < DIMENSIONS[1] {
                sums[1] += self.sketches[1][j] * s;
            }
            if j < DIMENSIONS[0] {
                sums[0] += self.sketches[0][j] * s;
            }
        }

        [
            sums[0] / DIMENSIONS[0] as f64,
            sums[1] / DIMENSIONS[1] as f64,
            sums[2] / DIMENSIONS[2] as f64,
        ]
    }
}

fn replay<R: BufRead, W: Write>(source: R, target: W, verbose: bool) -> io::Result<()> {
    let mut writer = BufWriter::new(target);

    writeln!(
        writer,
        "row_index,user,card,exact_membership,\
history_cardinality,dothash_512,dothash_2048,dothash_8192"
    )?;

    let mut state = CardState::new();
    let mut user = String::new();
    let mut card = String::new();
    let mut cards = 0u64;
    let mut updates = 0u64;
    let mut queries = 0u64;
    let start = Instant::now();

    for line in source.lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();

        match fields.first().copied() {
            Some("C") => {
                assert_eq!(fields.len(), 3);
                user = fields[1].to_owned();
                card = fields[2].to_owned();
                state = CardState::new();
                cards += 1;
            }
            Some("U") => {
                assert_eq!(fields.len(), 2);
                assert!(cards > 0);

                let id: u64 = fields[1].parse().unwrap();
                assert!(state.insert(id), "Repeated unique-merchant update");
                updates += 1;
            }
            Some("Q") => {
                assert_eq!(fields.len(), 2);
                assert!(cards > 0);

                let id: u64 = fields[1].parse().unwrap();
                let exact = u8::from(state.seen.contains(&id));
                let values = state.estimates(id);

                assert!(values.iter().all(|v| v.is_finite()));

                writeln!(
                    writer,
                    "{queries},{user},{card},{exact},{},\
{:.12},{:.12},{:.12}",
                    state.seen.len(),
                    values[0],
                    values[1],
                    values[2]
                )?;

                queries += 1;

                if verbose && queries % 500_000 == 0 {
                    eprintln!("RUST_VALIDATION_ROWS={queries}");
                }
            }
            _ => panic!("Invalid stream event"),
        }
    }

    writer.flush()?;

    if verbose {
        eprintln!(
            "RUST_CARDS={cards} RUST_UPDATES={updates} \
RUST_VALIDATION={queries}"
        );
        eprintln!("RUST_REPLAY_SECONDS={:.3}", start.elapsed().as_secs_f64());
        eprintln!("FRAUD_M2_2D2B_RUST_STATUS=PASS");
    }

    Ok(())
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();

    replay(stdin.lock(), stdout.lock(), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_equivalence() {
        let mut state = CardState::new();
        state.insert(10);
        state.insert(20);

        for (i, &dimension) in DIMENSIONS.iter().enumerate() {
            let reference: Vec<f64> = (0..dimension).map(|j| sign(10, j) + sign(20, j)).collect();

            assert_eq!(state.sketches[i], reference);
        }
    }

    #[test]
    fn duplicate_insert_is_rejected() {
        let mut state = CardState::new();
        assert!(state.insert(12));
        assert!(!state.insert(12));
        assert_eq!(state.seen.len(), 1);
    }

    #[test]
    fn event_replay_and_card_reset() {
        let input = b"C\t1\t2\nU\t10\nQ\t10\nQ\t20\n\
U\t20\nQ\t20\nC\t3\t4\nQ\t20\n";

        let mut output = Vec::new();

        replay(&input[..], &mut output, false).unwrap();

        let text = String::from_utf8(output).unwrap();
        let lines: Vec<_> = text.lines().collect();

        assert_eq!(lines.len(), 5);

        let records: Vec<Vec<_>> = lines[1..]
            .iter()
            .map(|line| line.split(',').collect())
            .collect();

        assert_eq!(records[0][3], "1");
        assert_eq!(records[1][3], "0");
        assert_eq!(records[2][3], "1");
        assert_eq!(records[3][3], "0");

        assert_eq!(records[3][1], "3");
        assert_eq!(records[3][4], "0");
    }
}
