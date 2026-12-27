//! Basic usage: estimate entropy from counts and from raw samples,
//! and compare the harmonic estimator against the classical ones.

use harmonic_entropy::{
    entropy_of_probs, estimate_all, harmonic_entropy_samples, to_bits, var_log_p, zipf_probs,
};

fn main() {
    // Counts from 1000 samples over 5 symbols.
    let counts = [412_u64, 268, 171, 96, 53];
    let e = estimate_all(&counts).expect("non-empty counts");
    println!(
        "n={} distinct={} singletons={}",
        e.n, e.distinct, e.singletons
    );
    println!(
        "harmonic     {:.4} nats ({:.4} bits)",
        e.harmonic,
        to_bits(e.harmonic)
    );
    println!("plug-in      {:.4} nats", e.plug_in);
    println!("miller-madow {:.4} nats", e.miller_madow);
    println!("chao-shen    {:.4} nats", e.chao_shen);

    // Raw samples of any hashable type.
    let words = ["the", "cat", "sat", "the", "cat", "the", "dog"];
    println!(
        "\nword sample harmonic estimate: {:.4} nats",
        harmonic_entropy_samples(&words).unwrap()
    );

    // Theory quantities for a Zipf(s=2.5) distribution, which satisfies
    // Mesner's efficiency condition p_j = o(j^-2): the asymptotic
    // variance of sqrt(n)(H_hat - H) should be Var[log p(X)].
    let p = zipf_probs(2.5, 200_000);
    println!(
        "\nZipf(2.5): true H = {:.4} nats, Var[log p(X)] = {:.4}",
        entropy_of_probs(&p),
        var_log_p(&p)
    );
    println!(
        "so at n=10_000 the harmonic estimator's RMSE should be ~{:.4}",
        (var_log_p(&p) / 10_000.0).sqrt()
    );
}
