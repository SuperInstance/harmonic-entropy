/**
 * Harmonic entropy estimator (Mesner 2025, arXiv:2505.20153) + comparators.
 *
 * TypeScript port of the Rust crate `harmonic-entropy`
 * (https://github.com/SuperInstance/harmonic-entropy). Zero dependencies.
 *
 * Given counts `m_j` from `n` i.i.d. samples and harmonic numbers
 * `J(m) = sum_{k=1}^m 1/k` (`J(0) = 0`), the estimator is
 *
 *     H_hat = J(n) - sum_j (m_j / n) * J(m_j)          [nats]
 *
 * Mesner proves L2-minimax MSE of order `1/n` for tails `p_j ≲ j^-2` and
 * semiparametric efficiency (asymptotic variance `Var[log p(X)]`) for
 * `p_j = o(j^-2)`.
 *
 * Novelty caveat: the statistic equals the older digamma-form estimator
 * `psi(n+1) - (1/n) sum_i psi(m_{X_i}+1)` because `psi(m+1) = J(m) - gamma`.
 * The paper's contribution is the theory, not the formula. Finite-sample
 * MSE in our simulations is worse than Miller–Madow / Chao–Shen; see the
 * repository README for the table.
 *
 * Estimators return `null` when there are no samples (`n = 0`).
 */

export const EULER_MASCHERONI = 0.5772156649015329;

/** The m-th harmonic number J(m) = sum_{k=1}^m 1/k, J(0) = 0. */
export function harmonicNumber(m: number): number {
  if (!Number.isInteger(m) || m < 0) {
    throw new RangeError("harmonicNumber is defined for integer m >= 0");
  }
  if (m === 0) return 0;
  if (m <= 100_000) {
    // Kahan summation.
    let sum = 0;
    let comp = 0;
    for (let k = 1; k <= m; k++) {
      const y = 1 / k - comp;
      const t = sum + y;
      comp = t - sum - y;
      sum = t;
    }
    return sum;
  }
  const inv = 1 / m;
  const inv2 = inv * inv;
  return (
    Math.log(m) +
    EULER_MASCHERONI +
    0.5 * inv -
    inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 / 252))
  );
}

interface Shape {
  n: number;
  distinct: number;
  singletons: number;
}

function shape(counts: readonly number[]): Shape | null {
  let n = 0;
  let distinct = 0;
  let singletons = 0;
  for (const c of counts) {
    if (!Number.isInteger(c) || c < 0) {
      throw new RangeError("counts must be non-negative integers");
    }
    if (c > 0) {
      n += c;
      distinct += 1;
      if (c === 1) singletons += 1;
    }
  }
  return n === 0 ? null : { n, distinct, singletons };
}

/** Mesner harmonic estimator from counts, in nats. Null if n = 0. */
export function harmonicEntropyCounts(
  counts: readonly number[],
): number | null {
  const s = shape(counts);
  if (s === null) return null;
  const table = new Float64Array(s.n + 1);
  let sum = 0;
  for (let k = 1; k <= s.n; k++) {
    sum += 1 / k;
    table[k] = sum;
  }
  let weighted = 0;
  for (const c of counts) {
    if (c > 0) weighted += c * table[c];
  }
  return table[s.n] - weighted / s.n;
}

/** Harmonic estimator directly from samples. Null if empty. */
export function harmonicEntropySamples<T>(
  samples: readonly T[],
): number | null {
  if (samples.length === 0) return null;
  const map = new Map<T, number>();
  for (const x of samples) map.set(x, (map.get(x) ?? 0) + 1);
  return harmonicEntropyCounts([...map.values()]);
}

/** Plug-in (empirical) entropy estimator, nats. Null if n = 0. */
export function plugInEntropyCounts(
  counts: readonly number[],
): number | null {
  const s = shape(counts);
  if (s === null) return null;
  let h = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / s.n;
      h -= p * Math.log(p);
    }
  }
  return h;
}

/** Miller–Madow: plug-in + (K-1)/(2n), K = observed distinct. Nats. */
export function millerMadowEntropyCounts(
  counts: readonly number[],
): number | null {
  const s = shape(counts);
  if (s === null) return null;
  return plugInEntropyCounts(counts)! + (s.distinct - 1) / (2 * s.n);
}

/** Chao–Shen estimator, nats. Falls back to plug-in if coverage = 0. */
export function chaoShenEntropyCounts(
  counts: readonly number[],
): number | null {
  const s = shape(counts);
  if (s === null) return null;
  const coverage = 1 - s.singletons / s.n;
  if (coverage <= 0) return plugInEntropyCounts(counts);
  let h = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = (coverage * c) / s.n;
      const seen = -Math.expm1(s.n * Math.log1p(-p)); // 1 - (1-p)^n
      if (seen > 0) h -= (p * Math.log(p)) / seen;
    }
  }
  return h;
}

export interface Estimates {
  n: number;
  distinct: number;
  singletons: number;
  harmonic: number;
  plugIn: number;
  millerMadow: number;
  chaoShen: number;
}

/** All four estimators plus sample shape, or null if n = 0. */
export function estimateAll(counts: readonly number[]): Estimates | null {
  const s = shape(counts);
  if (s === null) return null;
  return {
    n: s.n,
    distinct: s.distinct,
    singletons: s.singletons,
    harmonic: harmonicEntropyCounts(counts)!,
    plugIn: plugInEntropyCounts(counts)!,
    millerMadow: millerMadowEntropyCounts(counts)!,
    chaoShen: chaoShenEntropyCounts(counts)!,
  };
}

/** True entropy (nats) of a probability vector summing to 1. */
export function entropyOfProbs(probs: readonly number[]): number {
  let h = 0;
  for (const p of probs) if (p > 0) h -= p * Math.log(p);
  return h;
}

/** Var[log p(X)]: the semiparametric efficiency bound (Mesner 2025). */
export function varLogP(probs: readonly number[]): number {
  const h = entropyOfProbs(probs);
  let v = 0;
  for (const p of probs) {
    if (p > 0) {
      const d = Math.log(p) + h;
      v += p * d * d;
    }
  }
  return v;
}

/** Zipf p_j ~ j^-s truncated at `terms`, renormalised. [] if s <= 1. */
export function zipfProbs(s: number, terms: number): number[] {
  if (s <= 1 || terms === 0) return [];
  const probs = Array.from({ length: terms }, (_, i) => (i + 1) ** -s);
  const z = probs.reduce((a, b) => a + b, 0);
  return probs.map((p) => p / z);
}

/** Convert nats to bits. */
export function toBits(nats: number): number {
  return nats / Math.LN2;
}
