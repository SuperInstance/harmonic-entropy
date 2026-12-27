# harmonic-entropy — contract

Harmonic-number entropy estimator for discrete distributions with infinite
support (Mesner 2025), with plug-in, Miller-Madow and Chao-Shen comparators.
Zero dependencies, MIT.

## Public surface

```rust
pub const EULER_MASCHERONI: f64;
pub fn harmonic_number(m: u64) -> f64;
pub fn harmonic_table(n: u64) -> Vec<f64>;
pub fn to_bits(nats: f64) -> f64;
pub fn to_nats(bits: f64) -> f64;
pub fn harmonic_entropy_counts(counts: &[u64]) -> Option<f64>;
pub fn harmonic_entropy_samples<T: Eq + Hash>(samples: &[T]) -> Option<f64>;
pub fn plug_in_entropy_counts(counts: &[u64]) -> Option<f64>;
pub fn miller_madow_entropy_counts(counts: &[u64]) -> Option<f64>;
pub fn chao_shen_entropy_counts(counts: &[u64]) -> Option<f64>;
pub struct Estimates { /* all estimators side by side */ }
pub fn estimate_all(counts: &[u64]) -> Option<Estimates>;
```

## Invariants guaranteed

- Estimators return `None` on empty/degenerate counts rather than a
  fabricated number; units are nats unless converted with `to_bits`.
- Comparators are implemented alongside, so the harmonic estimator's
  advantage (infinite alphabets) is measurable, not asserted. The README
  states where the claim holds and where it fails, and that the formula
  itself is not new.

## When NOT to use

Not needed for a small finite alphabet where plug-in/Miller-Madow already
suffice, and not for streaming distributions: it estimates entropy over
infinite alphabets from a sample. For bias-corrected estimates with error
bars and honest refusal on finite alphabets, use `entropy-estimators`.

## Not this? Look next

- Finite alphabet, want error bars / Rényi / mutual information?
  `entropy-estimators`.
- Choosing a codec by entropy budget? `entropy-codec` (recipe 10 pairs
  all three).

## Goes with

Recipe 04 (exact compression telemetry) and recipe 10 (entropy-budget
codec choice): harmonic-entropy + entropy-codec + deadband-filter.

## Help improve / expand

Add a Zipf-sweep simulation row where harmonic beats Chao-Shen by a pinned
margin (and one where it loses); done = `cargo test` green.
