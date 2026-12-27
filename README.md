# harmonic-entropy

Entropy estimation for discrete distributions — centred on the **harmonic
entropy estimator** of Mesner (2025), with the classical plug-in,
Miller–Madow and Chao–Shen estimators alongside it for honest comparison.

Rust crate (zero dependencies), plus Python and TypeScript ports in this
repository (`python/`, `typescript/`), all implementing the same formulas
with the same tests.

## The estimator

You have `n` i.i.d. samples from a discrete distribution. Symbol `j` was
seen `m_j` times. With harmonic numbers `J(m) = 1 + 1/2 + … + 1/m`
(`J(0) = 0`), Mesner's estimator of the Shannon entropy
`H = -Σ p_j log p_j` (nats) is

```text
Ĥ = J(n) − (1/n) Σ_{samples i} J(m_{X_i})
  = J(n) − Σ_{distinct j} (m_j / n) J(m_j)
```

That is the whole thing: no tuning parameter, no support-size estimate,
no coverage correction. One harmonic table up to `n`, one weighted sum.

Sanity checks: one symbol only (`m = n`) gives `J(n) − J(n) = 0`. Perfectly
uniform counts over `K` symbols give `J(n) − J(n/K) ≈ log K`. All
singletons give `J(n) − 1 ≈ log n + γ − 1`, below the plug-in's `log n`.

## What the paper proves

Octavio César Mesner, *The Harmonic Entropy Estimator: Minimax Optimality
and Semiparametric Efficiency for Infinite Alphabets*,
[arXiv:2505.20153](https://arxiv.org/abs/2505.20153) (2025). No public
reference implementation was found; this is an independent implementation
from the paper's formulas, not affiliated with the author.

Entropy estimation on a *finite* alphabet is classical. The difficulty the
paper addresses is a **countably infinite alphabet**, where probabilities
vanish in the tail and bias control is the whole game. Two results, for
sorted probabilities `p_1 ≥ p_2 ≥ …`:

1. **Minimax rate.** If tails decay at least quadratically,
   `p_j ≲ j⁻²`, the harmonic estimator's mean squared error is `O(1/n)` —
   the parametric rate — and this is `L2`-minimax optimal over that class.
2. **Semiparametric efficiency.** If `p_j = o(j⁻²)` (strictly faster than
   quadratic), then `√n (Ĥ − H)` is asymptotically normal with variance
   `Var[log p(X)]`, matching the semiparametric efficiency bound. No
   regular estimator can do better asymptotically.

The proof engine is an exact identity relating the expectation of
harmonic-transformed binomial counts, `E[J(Binomial(n, p))]`, to `log p` —
the harmonic numbers turn a nasty bias expansion into algebra that
telescopes.

## Novelty caveat — the formula is not new

Read this before citing the estimator as new. For integer `m`,
`ψ(m+1) = J(m) − γ` where `ψ` is the digamma function and `γ` is
Euler–Mascheroni. So the harmonic estimator is **algebraically identical**
to the older digamma-form estimator
`ψ(n+1) − (1/n) Σ_i ψ(m_{X_i}+1)` proposed by earlier authors — the paper
states this itself. The contribution is the *theory*: the exact identity,
and the minimax/efficiency guarantees for infinite alphabets. What you get
from the harmonic form is computational simplicity (a table of reciprocals,
no special functions) and a proof that actually goes through.

## Usage (Rust)

```toml
[dependencies]
harmonic-entropy = "0.1"
```

```rust
use harmonic_entropy::{estimate_all, harmonic_entropy_counts, harmonic_entropy_samples};

// From counts: 50 / 30 / 20 out of 100 samples.
let h = harmonic_entropy_counts(&[50, 30, 20]).unwrap();

// From raw samples of any hashable type.
let words = ["the", "cat", "sat", "the", "cat", "the", "dog"];
let h = harmonic_entropy_samples(&words).unwrap();

// All four estimators at once — compare before you trust.
let e = estimate_all(&[412, 268, 171, 96, 53]).unwrap();
println!("harmonic {:.4}  plug-in {:.4}  miller-madow {:.4}  chao-shen {:.4}",
         e.harmonic, e.plug_in, e.miller_madow, e.chao_shen);
```

All values are in **nats**; `to_bits` converts. Empty input returns `None`
(entropy of no data is undefined, not zero). Also included:
`harmonic_number`, `harmonic_table`, `entropy_of_probs`, `var_log_p`
(the efficiency bound), and `zipf_probs` for simulation work.

Python: `from harmonic_entropy import estimate_all` (in `python/`,
zero dependencies). TypeScript: `import { estimateAll } from "./src/index.ts"`
(in `typescript/`, zero dependencies, Node ≥ 22).

## Simulation: where the claim holds, where it fails

`cargo run --release --example simulate` (fixed seed, exactly
reproducible; the same phenomena are asserted loosely in
`tests/simulation.rs`). `nMSE` is `n × MSE`: under the theorem it should
settle at `Var[log p(X)]`. Bias is mean estimate minus true `H`.

| Distribution (H, Var[log p]) | n | Harmonic MSE (n·MSE, bias) | Plug-in MSE (n·MSE) | Miller–Madow MSE (n·MSE) | Chao–Shen MSE (n·MSE) |
|---|---|---|---|---|---|
| Zipf s=1.5 heavy (3.184, 8.05) | 200 | 0.49470 (98.94, −0.692) | 0.36601 (73.20) | 0.24507 (49.01) | 0.08095 (16.19) |
| | 2,000 | 0.10016 (200.32, −0.312) | 0.07245 (144.89) | 0.04669 (93.37) | 0.00428 (8.56) |
| | 20,000 | 0.01847 (369.44, −0.135) | 0.01299 (259.90) | 0.00798 (159.61) | 0.00163 (32.66) |
| Zipf s=2.0 boundary (1.638, 3.54) | 200 | 0.04734 (9.47, −0.190) | 0.03442 (6.88) | 0.02396 (4.79) | 0.01574 (3.15) |
| | 2,000 | 0.00541 (10.82, −0.063) | 0.00394 (7.88) | 0.00274 (5.48) | 0.00225 (4.50) |
| | 20,000 | 0.00055 (11.07, −0.020) | 0.00040 (8.00) | 0.00028 (5.51) | 0.00039 (7.72) |
| Zipf s=2.5 efficient (1.016, 2.19) | 200 | 0.01470 (2.94, −0.084) | 0.01192 (2.38) | 0.00998 (2.00) | 0.01061 (2.12) |
| | 2,000 | 0.00156 (3.12, −0.024) | 0.00133 (2.66) | 0.00116 (2.32) | 0.00125 (2.49) |
| | 20,000 | 0.00013 (2.67, −0.006) | 0.00012 (2.39) | 0.00011 (2.18) | 0.00014 (2.88) |
| Zipf s=3.0 (0.679, 1.55) | 200 | 0.00852 (1.70, −0.051) | 0.00755 (1.51) | 0.00695 (1.39) | 0.00777 (1.55) |
| | 2,000 | 0.00087 (1.74, −0.013) | 0.00080 (1.60) | 0.00076 (1.51) | 0.00080 (1.60) |
| | 20,000 | 0.00008 (1.58, −0.002) | 0.00008 (1.52) | 0.00007 (1.49) | 0.00008 (1.70) |
| Geometric p=0.1 (3.251, 1.00) | 200 | 0.04969 (9.94, −0.214) | 0.02304 (4.61) | 0.00785 (1.57) | 0.00646 (1.29) |
| | 2,000 | 0.00159 (3.19, −0.034) | 0.00089 (1.78) | 0.00053 (1.06) | 0.00050 (1.00) |
| | 20,000 | 0.00007 (1.34, −0.005) | 0.00005 (1.07) | 0.00005 (0.93) | 0.00005 (0.95) |
| Uniform K=100 (4.605, 0.00) | 200 | 0.22725 (45.45, −0.476) | 0.08055 (16.11) | 0.00645 (1.29) | 0.00777 (1.55) |
| | 2,000 | 0.00243 (4.85, −0.049) | 0.00062 (1.24) | 0.00001 (0.02) | 0.00062 (1.23) |
| | 20,000 | 0.00002 (0.49, −0.005) | 0.00001 (0.12) | 0.00000 (0.00) | 0.00001 (0.12) |

Reps: 300 (n ≤ 2,000), 100 (n = 20,000). Zipf truncated at 200,000 terms
(tail mass < 10⁻⁴ for s ≥ 1.5) and renormalised; H and Var[log p] computed
on the truncated distribution.

### The honest verdict

- **Rate claim: confirmed where it should hold.** For Zipf `s = 2.5`
  (`p_j ~ j⁻²·⁵ = o(j⁻²)`, efficiency regime), harmonic `n·MSE` settles
  toward `Var[log p(X)]` as `n` grows, from above, with negative bias
  shrinking toward 0. MSE falls at essentially the `1/n` rate.
- **Boundary behaves like a boundary.** For Zipf `s = 2.0`
  (`p_j ~ j⁻²`, minimax regime but *not* `o(j⁻²)`), `n·MSE` does not
  settle at the bound — it sits several times above it and creeps upward
  with `n`. Efficiency really does need the strict little-o.
- **Heavy tails fail as advertised.** For Zipf `s = 1.5` the hypothesis
  is violated and `n·MSE` grows roughly linearly in `n`: MSE decays far
  slower than `1/n`. Chao–Shen is dramatically better there (its coverage
  correction is built for unseen mass); the harmonic estimator has no
  such mechanism.
- **Finite-sample MSE: the harmonic estimator loses.** At every `n` and
  every distribution tried — Zipf, geometric, uniform — Miller–Madow
  and/or Chao–Shen (usually both, often plug-in too) beat the harmonic
  estimator on MSE, because its bias is systematically more negative.
  On uniform `K = 100`, where `Var[log p(X)] = 0` makes the efficiency
  bound degenerate, Miller–Madow wins by orders of magnitude.

So: the harmonic estimator's value is its **worst-case guarantee over
infinite alphabets** — a single simple statistic that provably achieves
the parametric rate and the efficiency bound under a tail condition,
with no support or coverage estimation. It is not a finite-sample MSE
champion, and if your alphabet is effectively finite or your tails are
heavy, the classical estimators in this crate will likely serve you
better. `estimate_all` exists so you can see all four numbers before
choosing.

## Comparators implemented

- **Plug-in**: `-Σ (m_j/n) log(m_j/n)`. Biased down by ≈ `(K−1)/(2n)`.
- **Miller–Madow**: plug-in `+ (K−1)/(2n)`, `K` = observed distinct count.
- **Chao–Shen** (2003): coverage `C = 1 − f₁/n`, adjusted
  `p̂_j = C·m_j/n`, `Ĥ = -Σ p̂_j log p̂_j / (1 − (1−p̂_j)ⁿ)`.
  Falls back to plug-in when coverage degenerates to 0 (all singletons).

## References

- Mesner, O. C. (2025). *The Harmonic Entropy Estimator: Minimax
  Optimality and Semiparametric Efficiency for Infinite Alphabets.*
  arXiv:2505.20153.
- Miller, G. (1955). Note on the bias of information estimates.
- Chao, A. & Shen, T.-J. (2003). Nonparametric estimation of Shannon's
  index of diversity when there are unseen species in sample.
  *Environmental and Ecological Statistics* 10, 429–443.

## License

MIT. See [LICENSE](LICENSE).
