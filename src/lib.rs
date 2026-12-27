//! # harmonic-entropy
//!
//! Entropy estimation for discrete distributions, centred on the
//! **harmonic entropy estimator** of Mesner (2025),
//! *The Harmonic Entropy Estimator: Minimax Optimality and Semiparametric
//! Efficiency for Infinite Alphabets*, arXiv:2505.20153.
//!
//! Given counts `m_j` (how many of `n` i.i.d. samples fell on symbol `j`),
//! with `J(m) = 1 + 1/2 + ... + 1/m` the `m`-th harmonic number
//! (`J(0) = 0`), the estimator is
//!
//! ```text
//! H_hat = J(n) - (1/n) * sum over samples i of J(m_{X_i})
//!       = J(n) - sum over distinct symbols j of (m_j / n) * J(m_j)
//! ```
//!
//! All entropies are in **nats** (natural log) unless a function name says
//! otherwise; divide by `ln 2` for bits ([`to_bits`]).
//!
//! ## Why this estimator
//!
//! Mesner proves, for distributions on a countably infinite alphabet with
//! sorted probabilities decaying at least quadratically
//! (`p_j ≲ j^-2`), that this estimator attains the parametric `L2`-minimax
//! rate: mean squared error of order `1/n`. Under the slightly stronger
//! `p_j = o(j^-2)` it is semiparametrically efficient:
//! `sqrt(n) (H_hat - H)` is asymptotically normal with variance
//! `Var[log p(X)]`, the efficiency bound.
//!
//! ## Novelty caveat (read this)
//!
//! The *statistic itself* is not new. Since `psi(m + 1) = J(m) - gamma`
//! for integer `m` (digamma `psi`, Euler–Mascheroni `gamma`), the harmonic
//! estimator is algebraically identical to the older digamma-form estimator
//! `psi(n + 1) - (1/n) sum_i psi(m_{X_i} + 1)`, proposed by earlier authors
//! (the paper says so explicitly). The paper's contribution is the
//! *theory*: the exact identity relating `E[J(Binomial(n, p))]` to
//! `log p`, and the minimax / efficiency results for infinite alphabets
//! that follow from it. This crate is an independent implementation of
//! that estimator plus classical comparators; it is not affiliated with
//! the author.
//!
//! ## Honest finite-sample behaviour
//!
//! The guarantees are asymptotic and worst-case over a tail class; they do
//! **not** say this estimator beats the classical ones at the sample size
//! you have. In this crate's simulations (see `examples/simulate.rs` and
//! the README table) the harmonic estimator has *larger* MSE than
//! Miller–Madow and Chao–Shen at every `n` tried, on Zipf, geometric and
//! uniform distributions alike — its bias is systematically more negative.
//! What the simulations do confirm is the rate story: for Zipf tails
//! `p_j ~ j^-2.5`, `n * MSE` settles toward `Var[log p(X)]`; at the
//! boundary `p_j ~ j^-2` it grows slowly instead of settling; and for
//! heavy tails `p_j ~ j^-1.5` it grows roughly linearly, i.e. the `1/n`
//! MSE rate fails exactly where the theorem's hypothesis fails.
//! Use [`estimate_all`] and compare; do not take the headline on faith.
//!
//! ## Example
//!
//! ```
//! use harmonic_entropy::{estimate_all, harmonic_entropy_counts};
//!
//! // 100 samples: symbol A 50 times, B 30, C 20.
//! let counts = [50_u64, 30, 20];
//! let h = harmonic_entropy_counts(&counts).unwrap();
//! assert!(h > 0.9 && h < 1.1); // true H of (0.5, 0.3, 0.2) is 1.0297 nats
//!
//! let all = estimate_all(&counts).unwrap();
//! assert_eq!(all.n, 100);
//! assert_eq!(all.distinct, 3);
//! println!("harmonic={:.4} plug-in={:.4} miller-madow={:.4} chao-shen={:.4}",
//!          all.harmonic, all.plug_in, all.miller_madow, all.chao_shen);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::HashMap;
use std::hash::Hash;

/// Euler–Mascheroni constant `gamma`.
pub const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// The `m`-th harmonic number `J(m) = sum_{k=1}^{m} 1/k`, with `J(0) = 0`.
///
/// For `m <= 100_000` this is a direct Kahan-compensated sum. Above that it
/// uses the Euler–Maclaurin expansion
/// `ln m + gamma + 1/(2m) - 1/(12 m^2) + 1/(120 m^4) - 1/(252 m^6)`,
/// whose truncation error at the switch point is below `1e-30` — far under
/// `f64` resolution — so the two branches agree to machine precision.
///
/// Note `J(m) = psi(m + 1) + gamma` for integer `m >= 0`, where `psi` is
/// the digamma function; that identity is why the harmonic estimator
/// equals the older digamma-form estimator.
pub fn harmonic_number(m: u64) -> f64 {
    const DIRECT_LIMIT: u64 = 100_000;
    if m == 0 {
        return 0.0;
    }
    if m <= DIRECT_LIMIT {
        // Kahan summation: J(100_000) ~ 12.09, plain summation would still
        // be fine, but compensation is nearly free and keeps the error at
        // the last-bit level for every m in this branch.
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for k in 1..=m {
            let y = 1.0 / k as f64 - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        sum
    } else {
        let x = m as f64;
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        x.ln() + EULER_MASCHERONI + 0.5 * inv
            - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    }
}

/// Harmonic numbers `J(0), J(1), ..., J(n)` as a table, in `O(n)`.
///
/// The estimators below need `J` at every observed count; tabulating once
/// is cheaper and more accurate than calling [`harmonic_number`] per
/// distinct count. Exposed because simulation code wants it too.
pub fn harmonic_table(n: u64) -> Vec<f64> {
    let mut table = Vec::with_capacity((n + 1) as usize);
    table.push(0.0);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for k in 1..=n {
        let y = 1.0 / k as f64 - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        table.push(sum);
    }
    table
}

/// Convert an entropy in nats to bits.
pub fn to_bits(nats: f64) -> f64 {
    nats / std::f64::consts::LN_2
}

/// Convert an entropy in bits to nats.
pub fn to_nats(bits: f64) -> f64 {
    bits * std::f64::consts::LN_2
}

fn total_and_distinct(counts: &[u64]) -> Option<(u64, u64, u64)> {
    let mut n: u64 = 0;
    let mut distinct: u64 = 0;
    let mut singletons: u64 = 0;
    for &c in counts {
        if c > 0 {
            n += c;
            distinct += 1;
            if c == 1 {
                singletons += 1;
            }
        }
    }
    if n == 0 {
        None
    } else {
        Some((n, distinct, singletons))
    }
}

/// Mesner's harmonic entropy estimator from symbol counts, in nats.
///
/// `H_hat = J(n) - sum_j (m_j / n) J(m_j)`, zero counts ignored.
/// Returns `None` when there are no samples (`n = 0`).
///
/// Runs in `O(n)` time and memory for the harmonic table, which is the
/// right trade when counts are large; for very large `n` with few distinct
/// symbols [`harmonic_number`]'s asymptotic branch makes a per-distinct
/// evaluation cheaper, but `O(n)` matches the cost of having read the
/// sample in the first place.
///
/// ```
/// use harmonic_entropy::harmonic_entropy_counts;
/// // One symbol only: entropy is exactly zero.
/// assert_eq!(harmonic_entropy_counts(&[1000]), Some(0.0));
/// // No samples: undefined, not zero.
/// assert_eq!(harmonic_entropy_counts(&[]), None);
/// assert_eq!(harmonic_entropy_counts(&[0, 0]), None);
/// ```
pub fn harmonic_entropy_counts(counts: &[u64]) -> Option<f64> {
    let (n, _, _) = total_and_distinct(counts)?;
    let table = harmonic_table(n);
    let nf = n as f64;
    let mut weighted = 0.0_f64;
    for &c in counts {
        if c > 0 {
            weighted += c as f64 * table[c as usize];
        }
    }
    Some(table[n as usize] - weighted / nf)
}

/// Harmonic entropy estimator directly from samples of any hashable type.
///
/// Equivalent to counting symbol frequencies and calling
/// [`harmonic_entropy_counts`]. Returns `None` for an empty sample.
///
/// ```
/// use harmonic_entropy::harmonic_entropy_samples;
/// let sample = ["a", "b", "a", "c", "a", "b"];
/// let h = harmonic_entropy_samples(&sample).unwrap();
/// assert!(h > 0.8 && h < 1.2);
/// ```
pub fn harmonic_entropy_samples<T: Eq + Hash>(samples: &[T]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let counts: Vec<u64> = counts_of(samples).into_values().collect();
    harmonic_entropy_counts(&counts)
}

/// Frequency counts of a sample, as a map from symbol to count.
pub fn counts_of<T: Eq + Hash>(samples: &[T]) -> HashMap<&T, u64> {
    let mut map: HashMap<&T, u64> = HashMap::new();
    for s in samples {
        *map.entry(s).or_insert(0) += 1;
    }
    map
}

/// Plug-in (maximum-likelihood / empirical) entropy estimator, in nats:
/// `H_hat = -sum_j (m_j/n) log(m_j/n)` over observed symbols.
///
/// Famously biased downward, by roughly `(K - 1) / (2n)` for support size
/// `K` — which is the term Miller–Madow adds back. Returns `None` if
/// `n = 0`.
pub fn plug_in_entropy_counts(counts: &[u64]) -> Option<f64> {
    let (n, _, _) = total_and_distinct(counts)?;
    let nf = n as f64;
    let mut h = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / nf;
            h -= p * p.ln();
        }
    }
    Some(h)
}

/// Miller–Madow entropy estimator, in nats: plug-in plus `(K - 1) / (2n)`,
/// where `K` is the number of *observed* distinct symbols.
///
/// (Some references use the true support size for `K`; with infinite or
/// unknown support only the observed count is available, and that is the
/// variant implemented here — it is also the variant in the simulations.)
/// Returns `None` if `n = 0`.
pub fn miller_madow_entropy_counts(counts: &[u64]) -> Option<f64> {
    let (n, distinct, _) = total_and_distinct(counts)?;
    let plug = plug_in_entropy_counts(counts)?;
    Some(plug + (distinct as f64 - 1.0) / (2.0 * n as f64))
}

/// Chao–Shen entropy estimator, in nats (Chao & Shen 2003).
///
/// With sample coverage `C = 1 - f1/n` (`f1` = number of singletons) and
/// coverage-adjusted probabilities `p_j = C * m_j / n`,
///
/// ```text
/// H_hat = -sum_j  p_j log p_j / (1 - (1 - p_j)^n)
/// ```
///
/// The denominator is the estimated probability that symbol `j` is seen at
/// least once; dividing by it corrects for unseen mass. This is usually
/// the strongest of the classical estimators under heavy tails, and in
/// this crate's simulations it beats the harmonic estimator on MSE
/// everywhere except near-uniform light tails at large `n`, where
/// Miller–Madow wins. Returns `None` if `n = 0`.
pub fn chao_shen_entropy_counts(counts: &[u64]) -> Option<f64> {
    let (n, _, singletons) = total_and_distinct(counts)?;
    let nf = n as f64;
    let coverage = 1.0 - singletons as f64 / nf;
    if coverage <= 0.0 {
        // Every sample is a singleton: coverage estimate is 0 and the
        // estimator degenerates. Fall back to plug-in (= log n here)
        // rather than returning 0 or NaN.
        return plug_in_entropy_counts(counts);
    }
    let mut h = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = coverage * c as f64 / nf;
            // 1 - (1-p)^n, computed stably for tiny p via expm1/log1p.
            let seen = -((nf) * (-p).ln_1p()).exp_m1();
            if seen > 0.0 {
                h -= p * p.ln() / seen;
            }
        }
    }
    Some(h)
}

/// All four estimators evaluated on the same counts, plus sample shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimates {
    /// Total number of samples `n`.
    pub n: u64,
    /// Number of distinct observed symbols `K`.
    pub distinct: u64,
    /// Number of symbols seen exactly once, `f1`.
    pub singletons: u64,
    /// Mesner harmonic estimator, nats.
    pub harmonic: f64,
    /// Plug-in estimator, nats.
    pub plug_in: f64,
    /// Miller–Madow estimator, nats.
    pub miller_madow: f64,
    /// Chao–Shen estimator, nats.
    pub chao_shen: f64,
}

/// Evaluate the harmonic estimator and all comparators on `counts`.
///
/// Returns `None` if `n = 0`.
pub fn estimate_all(counts: &[u64]) -> Option<Estimates> {
    let (n, distinct, singletons) = total_and_distinct(counts)?;
    Some(Estimates {
        n,
        distinct,
        singletons,
        harmonic: harmonic_entropy_counts(counts)?,
        plug_in: plug_in_entropy_counts(counts)?,
        miller_madow: miller_madow_entropy_counts(counts)?,
        chao_shen: chao_shen_entropy_counts(counts)?,
    })
}

/// True entropy (nats) of a known probability vector: `-sum p log p`,
/// with `0 log 0 = 0`. The vector need not be normalised by the caller
/// only if they want the unnormalised sum — this function does *not*
/// renormalise, so pass probabilities that sum to 1.
pub fn entropy_of_probs(probs: &[f64]) -> f64 {
    probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum()
}

/// `Var[log p(X)]` for a known probability vector — the semiparametric
/// efficiency bound in Mesner's theorem: no regular estimator of `H` can
/// have asymptotic variance below this, and the harmonic estimator
/// attains it when `p_j = o(j^-2)`.
///
/// Computed as `E[(log p(X) + H)^2]`. Pass probabilities summing to 1.
pub fn var_log_p(probs: &[f64]) -> f64 {
    let h = entropy_of_probs(probs);
    probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| {
            let d = p.ln() + h;
            p * d * d
        })
        .sum()
}

/// Probabilities of a Zipf distribution `p_j ∝ j^-s` (`j = 1, 2, ...`),
/// truncated at `terms` symbols and renormalised.
///
/// This is the canonical tail family for the theory: `s > 2` satisfies
/// `p_j = o(j^-2)` (efficiency regime), `s = 2` is the boundary
/// (`p_j ≲ j^-2`, minimax-rate regime), and `1 < s < 2` violates the
/// hypothesis. Truncation at a large `terms` (say `200_000`) makes the
/// omitted tail mass negligible for `s >= 1.5`; for `s` near 1, increase
/// `terms` and check convergence. Returns an empty vector for `s <= 1`
/// (not normalisable) or `terms = 0`.
pub fn zipf_probs(s: f64, terms: usize) -> Vec<f64> {
    if s <= 1.0 || terms == 0 {
        return Vec::new();
    }
    let mut probs: Vec<f64> = (1..=terms).map(|j| (j as f64).powf(-s)).collect();
    let z: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= z;
    }
    probs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
    }

    #[test]
    fn harmonic_numbers_known_values() {
        approx(harmonic_number(0), 0.0, 0.0);
        approx(harmonic_number(1), 1.0, 1e-15);
        approx(harmonic_number(2), 1.5, 1e-15);
        approx(harmonic_number(4), 25.0 / 12.0, 1e-15);
        approx(harmonic_number(10), 2.928_968_253_968_253_8, 1e-14);
        // Asymptotic branch agrees with ln m + gamma + 1/(2m) to ~1e-12.
        let m = 1_000_000_u64;
        let approx_val = (m as f64).ln() + EULER_MASCHERONI + 1.0 / (2.0 * m as f64);
        approx(harmonic_number(m), approx_val, 1e-11);
        // Table and point evaluation agree.
        let table = harmonic_table(1000);
        for &k in &[0_u64, 1, 7, 100, 1000] {
            approx(table[k as usize], harmonic_number(k), 1e-13);
        }
    }

    #[test]
    fn degenerate_and_uniform() {
        // Single symbol: all estimators exactly 0.
        let e = estimate_all(&[500]).unwrap();
        approx(e.harmonic, 0.0, 1e-12);
        approx(e.plug_in, 0.0, 1e-12);
        approx(e.miller_madow, 0.0, 1e-12);
        approx(e.chao_shen, 0.0, 1e-12);

        // Perfectly uniform counts over K symbols, m each: plug-in is
        // exactly log K; harmonic is J(Km) - J(m), slightly below log K.
        let (k, m) = (10_u64, 100_u64);
        let counts = vec![m; k as usize];
        let e = estimate_all(&counts).unwrap();
        approx(e.plug_in, (k as f64).ln(), 1e-12);
        approx(
            e.harmonic,
            harmonic_number(k * m) - harmonic_number(m),
            1e-12,
        );
        assert!(e.harmonic < e.plug_in);
        // Miller-Madow overshoots here (no missing mass to correct).
        assert!(e.miller_madow > e.plug_in);
    }

    #[test]
    fn all_singletons() {
        // n distinct symbols seen once: plug-in = log n,
        // harmonic = J(n) - J(1) = J(n) - 1.
        let n = 100_u64;
        let counts = vec![1_u64; n as usize];
        let e = estimate_all(&counts).unwrap();
        approx(e.plug_in, (n as f64).ln(), 1e-12);
        approx(e.harmonic, harmonic_number(n) - 1.0, 1e-12);
        assert_eq!(e.singletons, n);
        // Chao-Shen coverage degenerates; documented plug-in fallback.
        approx(e.chao_shen, e.plug_in, 1e-12);
    }

    #[test]
    fn known_distribution_sanity() {
        // Counts exactly proportional to (0.5, 0.3, 0.2) at n = 1000:
        // every estimator should land near H = 1.029653... nats.
        let counts = [500_u64, 300, 200];
        let truth = entropy_of_probs(&[0.5, 0.3, 0.2]);
        approx(truth, 1.029_653_014_064_573_7, 1e-12);
        let e = estimate_all(&counts).unwrap();
        for v in [e.harmonic, e.plug_in, e.miller_madow, e.chao_shen] {
            approx(v, truth, 0.01);
        }
        // Var[log p(X)] for this distribution, by hand-checkable value.
        assert!(var_log_p(&[0.5, 0.3, 0.2]) > 0.0);
        // Uniform distribution: log p(X) is constant, variance exactly 0.
        approx(var_log_p(&[0.25, 0.25, 0.25, 0.25]), 0.0, 1e-15);
    }

    #[test]
    fn zipf_probs_normalised_and_tail_order() {
        for s in [1.5, 2.0, 2.5, 3.0] {
            let p = zipf_probs(s, 200_000);
            let total: f64 = p.iter().sum();
            approx(total, 1.0, 1e-9);
            assert!(p[0] > p[1] && p[1] > p[2]);
            assert!(entropy_of_probs(&p) > 0.0);
        }
        assert!(zipf_probs(1.0, 100).is_empty());
        assert!(zipf_probs(2.0, 0).is_empty());
        // Heavier tail (smaller s) => larger entropy.
        let h15 = entropy_of_probs(&zipf_probs(1.5, 200_000));
        let h25 = entropy_of_probs(&zipf_probs(2.5, 200_000));
        assert!(h15 > h25);
    }

    #[test]
    fn samples_api_matches_counts_api() {
        let sample: Vec<u32> = vec![1, 2, 2, 3, 3, 3, 1, 2, 3, 3];
        let from_samples = harmonic_entropy_samples(&sample).unwrap();
        let from_counts = harmonic_entropy_counts(&[2, 3, 5]).unwrap();
        approx(from_samples, from_counts, 1e-15);
        assert_eq!(harmonic_entropy_samples::<u32>(&[]), None);
    }

    #[test]
    fn bits_conversion() {
        approx(to_bits(std::f64::consts::LN_2), 1.0, 1e-15);
        approx(to_nats(1.0), std::f64::consts::LN_2, 1e-15);
        approx(to_nats(to_bits(3.25)), 3.25, 1e-15);
    }
}
