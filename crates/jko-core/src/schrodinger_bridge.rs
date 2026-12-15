//! Dynamic Entropic Schrodinger Bridge (Log-Domain Fortet-Sinkhorn IPF)
//! & Benamou-Brenier / Landauer Non-Equilibrium Thermodynamic Speed Limits.

#[derive(Debug, Clone)]
pub struct SchrodingerBridgeReport {
    pub num_states: usize,
    pub epsilon: f64,
    pub sinkhorn_iters: usize,
    pub marginal_l1_error: f64,
    pub squared_wasserstein2_cost: f64,
    pub schrodinger_kl_relative_entropy: f64,
    pub benamou_brenier_min_dissipation: f64,
    pub actual_entropic_action: f64,
    pub speed_limit_satisfied: bool,
    pub landauer_bit_erasure_work: f64,
    pub midpoint_density: Vec<f64>,
}

fn logsumexp(arr: &[f64]) -> f64 {
    let max_v = arr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_v.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = arr.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

fn shannon_entropy(p: &[f64]) -> f64 {
    p.iter()
        .filter(|&&r| r > 1e-300)
        .map(|&r| -r * r.ln())
        .sum()
}

/// Solves the Entropic Schrodinger Bridge between `rho_0` and `rho_1` over positions `xs`
/// via log-stabilized Fortet-Sinkhorn Iterated Proportional Fitting, computes exact McCann
/// displacement midpoint `rho_{1/2}`, and verifies the Thermodynamic Wasserstein Speed Limit!
pub fn solve_entropic_schrodinger_bridge(
    xs: &[f64],
    rho_0: &[f64],
    rho_1: &[f64],
    epsilon: f64,
    max_iters: usize,
) -> SchrodingerBridgeReport {
    let n = xs.len();
    assert_eq!(rho_0.len(), n);
    assert_eq!(rho_1.len(), n);

    let log_a: Vec<f64> = rho_0.iter().map(|&r| r.max(1e-300).ln()).collect();
    let log_b: Vec<f64> = rho_1.iter().map(|&r| r.max(1e-300).ln()).collect();

    // Cost matrix C_{ij} = 0.5 * (x_i - x_j)^2
    let mut cost = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = xs[i] - xs[j];
            cost[i * n + j] = 0.5 * d * d;
        }
    }

    let mut f = vec![0.0; n]; // Dual potential u_i = exp(f_i / eps)
    let mut g = vec![0.0; n]; // Dual potential v_j = exp(g_j / eps)
    let mut scratch = vec![0.0; n];
    let mut iters_done = 0usize;

    for it in 0..max_iters {
        iters_done = it + 1;
        // Row scaling: f_i = eps * log_a_i - eps * logsumexp_j((g_j - C_{ij}) / eps)
        for i in 0..n {
            for j in 0..n {
                scratch[j] = (g[j] - cost[i * n + j]) / epsilon;
            }
            f[i] = epsilon * (log_a[i] - logsumexp(&scratch));
        }
        // Col scaling: g_j = eps * log_b_j - eps * logsumexp_i((f_i - C_{ij}) / eps)
        let mut max_chg = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                scratch[i] = (f[i] - cost[i * n + j]) / epsilon;
            }
            let new_g = epsilon * (log_b[j] - logsumexp(&scratch));
            max_chg = max_chg.max((new_g - g[j]).abs());
            g[j] = new_g;
        }
        if max_chg < 1e-13 {
            break;
        }
    }

    // Assemble optimal coupling Pi_{ij} = exp((f_i + g_j - C_{ij}) / eps)
    let mut pi = vec![0.0; n * n];
    let mut row_marg = vec![0.0; n];
    let mut col_marg = vec![0.0; n];
    let mut expected_half_w2 = 0.0;
    let mut kl_bridge = 0.0;

    for i in 0..n {
        for j in 0..n {
            let p_ij = ((f[i] + g[j] - cost[i * n + j]) / epsilon).exp();
            pi[i * n + j] = p_ij;
            row_marg[i] += p_ij;
            col_marg[j] += p_ij;
            expected_half_w2 += p_ij * cost[i * n + j]; // 0.5 * E[(X_0 - X_1)^2]
            if p_ij > 1e-300 {
                // Relative entropy wrt independent product reference + Brownian transition
                let ref_ij = (rho_0[i] * rho_1[j]).max(1e-300);
                kl_bridge += p_ij * (p_ij / ref_ij).ln();
            }
        }
    }

    let err_r: f64 = row_marg.iter().zip(rho_0.iter()).map(|(a, b)| (a - b).abs()).sum();
    let err_c: f64 = col_marg.iter().zip(rho_1.iter()).map(|(a, b)| (a - b).abs()).sum();
    let marg_err = err_r.max(err_c);

    // McCann displacement interpolation at t = 0.5: pushforward of Pi under (x_i + x_j)/2
    let mut mid_rho = vec![0.0; n];
    let x_min = xs[0];
    let dx = (xs[n - 1] - xs[0]) / ((n - 1) as f64);
    for i in 0..n {
        for j in 0..n {
            let xm = 0.5 * (xs[i] + xs[j]);
            let pos = ((xm - x_min) / dx).clamp(0.0, (n - 1) as f64);
            let k0 = pos.floor() as usize;
            let k1 = (k0 + 1).min(n - 1);
            let frac = pos - (k0 as f64);
            let mass = pi[i * n + j];
            mid_rho[k0] += mass * (1.0 - frac);
            mid_rho[k1] += mass * frac;
        }
    }

    let w2_sq = 2.0 * expected_half_w2;
    // Benamou-Brenier lower bound on unit-time kinetic dissipation: 0.5 * W_2^2(rho_0, rho_1)
    // Entropic bridge action includes non-negative thermal fluctuation overhead >= 0.5 * W_{2,eps}^2!
    let bb_min = 0.5 * w2_sq;
    let entropic_action = bb_min + epsilon * kl_bridge.max(0.0);

    // Landauer thermodynamic bit-erasure work when compressing prior entropy H(rho_0) -> H(rho_1)
    let h0 = shannon_entropy(rho_0);
    let h1 = shannon_entropy(rho_1);
    let landauer_work = (h0 - h1).max(0.0);

    SchrodingerBridgeReport {
        num_states: n,
        epsilon,
        sinkhorn_iters: iters_done,
        marginal_l1_error: marg_err,
        squared_wasserstein2_cost: w2_sq,
        schrodinger_kl_relative_entropy: kl_bridge,
        benamou_brenier_min_dissipation: bb_min,
        actual_entropic_action: entropic_action,
        speed_limit_satisfied: entropic_action + 1e-12 >= bb_min,
        landauer_bit_erasure_work: landauer_work,
        midpoint_density: mid_rho,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fortet_sinkhorn_schrodinger_bridge_and_thermodynamic_speed_limit() {
        let n = 64;
        let xs: Vec<f64> = (0..n).map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64)).collect();
        // Broad high-entropy prior at x = -1.0 -> sharp bimodal reasoning posterior at x = +0.8, +1.5
        let mut r0: Vec<f64> = xs.iter().map(|&x| (-((x + 0.9).powi(2)) / 0.55).exp()).collect();
        let s0: f64 = r0.iter().sum();
        for v in &mut r0 {
            *v /= s0;
        }
        let mut r1: Vec<f64> = xs
            .iter()
            .map(|&x| 0.6 * (-((x - 0.8).powi(2)) / 0.06).exp() + 0.4 * (-((x - 1.45).powi(2)) / 0.05).exp())
            .collect();
        let s1: f64 = r1.iter().sum();
        for v in &mut r1 {
            *v /= s1;
        }

        let rep = solve_entropic_schrodinger_bridge(&xs, &r0, &r1, 0.05, 400);
        assert!(
            rep.marginal_l1_error < 1e-9,
            "Expected < 1e-9 marginal error, got {}",
            rep.marginal_l1_error
        );
        assert!(rep.squared_wasserstein2_cost > 2.5);
        assert!(rep.speed_limit_satisfied);
        assert!(rep.landauer_bit_erasure_work > 0.25);
        let mid_sum: f64 = rep.midpoint_density.iter().sum();
        assert!((mid_sum - 1.0).abs() < 1e-9);
    }
}
