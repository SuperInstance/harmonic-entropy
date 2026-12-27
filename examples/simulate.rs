//! Simulation study behind the README table.
//!
//! For each distribution and sample size, draw many samples with a fixed
//! seed, evaluate all four estimators, and report bias and MSE. The
//! headline checks:
//!
//! * Zipf s=2.5 (efficiency regime, `p_j = o(j^-2)`): `n * MSE` of the
//!   harmonic estimator should settle toward `Var[log p(X)]`.
//! * Zipf s=2.0 (boundary, `p_j ~ j^-2`): `n * MSE` grows slowly instead.
//! * Zipf s=1.5 (hypothesis violated): `n * MSE` grows roughly linearly —
//!   the `1/n` MSE rate fails, as the theorem says it may.
//! * Everywhere: compare against plug-in / Miller-Madow / Chao-Shen.
//!   (Spoiler, reproduced below: the harmonic estimator loses on MSE at
//!   every finite `n` tried. Its contribution is the guarantee, not
//!   finite-sample dominance.)
//!
//! Run: `cargo run --release --example simulate`

use harmonic_entropy::{entropy_of_probs, estimate_all, var_log_p, zipf_probs};
use std::collections::HashMap;

/// SplitMix64: tiny deterministic RNG, no dependencies, fixed seed so the
/// table in the README is exactly reproducible.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn cdf(probs: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in probs {
        acc += p;
        out.push(acc);
    }
    out
}

fn draw_counts(rng: &mut Rng, cdf: &[f64], n: usize) -> Vec<u64> {
    let mut map: HashMap<usize, u64> = HashMap::new();
    for _ in 0..n {
        let u = rng.next_f64();
        let j = cdf.partition_point(|&c| c < u).min(cdf.len() - 1);
        *map.entry(j).or_insert(0) += 1;
    }
    map.into_values().collect()
}

fn geometric(p: f64, terms: usize) -> Vec<f64> {
    let mut probs: Vec<f64> = (0..terms).map(|j| p * (1.0 - p).powi(j as i32)).collect();
    let z: f64 = probs.iter().sum();
    for q in &mut probs {
        *q /= z;
    }
    probs
}

fn main() {
    let dists: Vec<(&str, Vec<f64>)> = vec![
        ("Zipf s=1.5 (heavy)", zipf_probs(1.5, 200_000)),
        ("Zipf s=2.0 (boundary)", zipf_probs(2.0, 200_000)),
        ("Zipf s=2.5 (efficient)", zipf_probs(2.5, 200_000)),
        ("Zipf s=3.0", zipf_probs(3.0, 200_000)),
        ("Geometric p=0.1", geometric(0.1, 500)),
        ("Uniform K=100", vec![0.01; 100]),
    ];
    let plan: [(usize, usize); 3] = [(200, 300), (2_000, 300), (20_000, 100)];

    for (name, probs) in &dists {
        let truth = entropy_of_probs(probs);
        let var = var_log_p(probs);
        let cdf = cdf(probs);
        println!("\n{name}: H = {truth:.4} nats, Var[log p(X)] = {var:.4}");
        println!(
            "{:>7} {:>5} | {:>22} | {:>22} | {:>22} | {:>22}",
            "n", "reps", "harmonic", "plug-in", "miller-madow", "chao-shen"
        );
        for (n, reps) in plan {
            let mut rng = Rng(0x5EED_2026_1227 ^ (n as u64));
            let mut bias = [0.0_f64; 4];
            let mut mse = [0.0_f64; 4];
            for _ in 0..reps {
                let counts = draw_counts(&mut rng, &cdf, n);
                let e = estimate_all(&counts).unwrap();
                for (i, v) in [e.harmonic, e.plug_in, e.miller_madow, e.chao_shen]
                    .into_iter()
                    .enumerate()
                {
                    bias[i] += v - truth;
                    mse[i] += (v - truth) * (v - truth);
                }
            }
            let cell = |i: usize| {
                format!(
                    "MSE {:8.5} nMSE {:6.2} b {:+.3}",
                    mse[i] / reps as f64,
                    n as f64 * mse[i] / reps as f64,
                    bias[i] / reps as f64
                )
            };
            println!(
                "{n:>7} {reps:>5} | {} | {} | {} | {}",
                cell(0),
                cell(1),
                cell(2),
                cell(3)
            );
        }
    }
}
