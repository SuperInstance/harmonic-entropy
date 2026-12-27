//! Deterministic simulation tests: do the paper's rate claims show up
//! at finite n, and where do they fail?
//!
//! Fixed-seed SplitMix64, inverse-CDF sampling. Bounds are deliberately
//! loose (factors, not decimals) so the tests assert the *phenomenon*,
//! not one seed's noise. The full table is in `examples/simulate.rs`.

use harmonic_entropy::{entropy_of_probs, estimate_all, var_log_p, zipf_probs};
use std::collections::HashMap;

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

struct Outcome {
    truth: f64,
    var_log_p: f64,
    bias: [f64; 4], // harmonic, plug-in, miller-madow, chao-shen
    mse: [f64; 4],
}

fn simulate(probs: &[f64], n: usize, reps: usize, seed: u64) -> Outcome {
    let truth = entropy_of_probs(probs);
    let mut cdf = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in probs {
        acc += p;
        cdf.push(acc);
    }
    let mut rng = Rng(seed);
    let mut bias = [0.0; 4];
    let mut mse = [0.0; 4];
    for _ in 0..reps {
        let mut map: HashMap<usize, u64> = HashMap::new();
        for _ in 0..n {
            let u = rng.next_f64();
            let j = cdf.partition_point(|&c| c < u).min(cdf.len() - 1);
            *map.entry(j).or_insert(0) += 1;
        }
        let counts: Vec<u64> = map.into_values().collect();
        let e = estimate_all(&counts).unwrap();
        for (i, v) in [e.harmonic, e.plug_in, e.miller_madow, e.chao_shen]
            .into_iter()
            .enumerate()
        {
            bias[i] += (v - truth) / reps as f64;
            mse[i] += (v - truth) * (v - truth) / reps as f64;
        }
    }
    Outcome {
        truth,
        var_log_p: var_log_p(probs),
        bias,
        mse,
    }
}

#[test]
fn efficiency_regime_zipf_2_5_nmse_approaches_var_log_p() {
    // p_j ~ j^-2.5 = o(j^-2): theorem says n*MSE -> Var[log p(X)] ~ 2.19.
    let probs = zipf_probs(2.5, 200_000);
    let small = simulate(&probs, 200, 300, 11);
    let large = simulate(&probs, 5_000, 200, 12);
    assert!(small.truth > 0.9 && small.truth < 1.1);
    // MSE falls at roughly the 1/n rate (25x n => well over 5x MSE drop).
    assert!(
        large.mse[0] * 5.0 < small.mse[0],
        "harmonic MSE {} (n=200) -> {} (n=5000)",
        small.mse[0],
        large.mse[0]
    );
    // n*MSE is in the neighbourhood of the efficiency bound, from above.
    let n_mse = 5_000.0 * large.mse[0];
    assert!(
        n_mse > 0.6 * large.var_log_p && n_mse < 2.5 * large.var_log_p,
        "n*MSE={n_mse:.3}, Var[log p]={:.3}",
        large.var_log_p
    );
    // Bias is negative and shrinks with n.
    assert!(small.bias[0] < 0.0 && large.bias[0] < 0.0);
    assert!(large.bias[0].abs() < small.bias[0].abs());
}

#[test]
fn boundary_zipf_2_nmse_stays_well_above_bound() {
    // p_j ~ j^-2: minimax-rate regime only. Empirically n*MSE does not
    // settle at Var[log p] (~3.54); it sits several times above it and
    // creeps up — efficiency needs the strict o(j^-2).
    let probs = zipf_probs(2.0, 200_000);
    let out = simulate(&probs, 2_000, 300, 21);
    let n_mse = 2_000.0 * out.mse[0];
    assert!(
        n_mse > 1.8 * out.var_log_p,
        "n*MSE={n_mse:.3}, Var[log p]={:.3}",
        out.var_log_p
    );
}

#[test]
fn heavy_tail_zipf_1_5_rate_fails() {
    // p_j ~ j^-1.5 violates the hypothesis: n*MSE grows with n instead
    // of settling, i.e. MSE decays much slower than 1/n.
    let probs = zipf_probs(1.5, 200_000);
    let small = simulate(&probs, 200, 300, 31);
    let large = simulate(&probs, 2_000, 300, 32);
    assert!(
        2_000.0 * large.mse[0] > 1.3 * 200.0 * small.mse[0],
        "n*MSE {} (n=200) -> {} (n=2000)",
        200.0 * small.mse[0],
        2_000.0 * large.mse[0]
    );
    // And Chao-Shen crushes the harmonic estimator here.
    assert!(
        large.mse[3] < 0.25 * large.mse[0],
        "chao-shen MSE {} vs harmonic {}",
        large.mse[3],
        large.mse[0]
    );
}

#[test]
fn harmonic_loses_on_mse_to_miller_madow_at_finite_n() {
    // The honest finite-sample verdict, encoded so it cannot silently
    // rot: on Zipf(2.5) at n=2000 and on Uniform(100) at n=2000,
    // Miller-Madow (and plug-in) beat the harmonic estimator on MSE.
    // The harmonic estimator's value is its worst-case guarantee over
    // infinite alphabets, not finite-sample dominance.
    let zipf = simulate(&zipf_probs(2.5, 200_000), 2_000, 400, 41);
    assert!(
        zipf.mse[2] < zipf.mse[0],
        "zipf2.5 miller-madow MSE {} vs harmonic {}",
        zipf.mse[2],
        zipf.mse[0]
    );
    assert!(zipf.bias[0] < zipf.bias[2], "harmonic bias more negative");

    let uniform = simulate(&vec![0.01; 100], 2_000, 200, 42);
    assert!(
        uniform.mse[2] * 10.0 < uniform.mse[0],
        "uniform miller-madow MSE {} vs harmonic {}",
        uniform.mse[2],
        uniform.mse[0]
    );
    // Var[log p(X)] = 0 for uniform: the efficiency bound is degenerate
    // and says nothing useful here, which is exactly why a bias-corrected
    // classical estimator wins by orders of magnitude.
    assert!(uniform.var_log_p.abs() < 1e-12);
}
