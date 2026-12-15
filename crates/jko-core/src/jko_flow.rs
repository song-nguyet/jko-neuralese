//! Non-Equilibrium Helmholtz Free-Energy Dissipation & Maas / JKO Wasserstein-2 Fokker-Planck Flows.
//!
//! Models continuous latent reasoning as a probability measure `rho_t in P_2(R^d)` evolving
//! along the Wasserstein-2 gradient flow of the Helmholtz Free-Energy functional:
//!   `F[rho] = int V(x) rho(x) dx + beta^{-1} int rho(x) ln rho(x) dx`
//! Proves:
//!   1. Strict Second-Law Free-Energy Monotonicity `F[rho_{k+1}] <= F[rho_k]` at every step.
//!   2. Exact Gibbs-Boltzmann Equilibrium Convergence `KL(rho_T || pi_beta) -> 0`.
//!   3. Kramers Metastable Energy-Barrier Tunneling: deterministic greedy CoT (`x' = -grad V`)
//!      gets trapped permanently in a shallow false local minimum (`x_false = -1.1`), whereas
//!      JKO Wasserstein-2 flow tunnels across the barrier `Delta V` into the deep global truth
//!      basin (`x_true = +1.2`)!

#[derive(Debug, Clone)]
pub struct JkoTrajectoryReport {
    pub grid_n: usize,
    pub steps: usize,
    pub beta: f64,
    pub initial_free_energy: f64,
    pub final_free_energy: f64,
    pub equilibrium_free_energy: f64,
    pub strictly_monotone_dissipation: bool,
    pub max_mass_conservation_err: f64,
    pub final_kl_to_gibbs: f64,
    pub jko_global_truth_basin_mass_pct: f64,
    pub greedy_final_position: f64,
    pub greedy_trapped_in_false_minimum: bool,
    pub free_energy_trace: Vec<f64>,
    pub final_density: Vec<f64>,
    pub gibbs_density: Vec<f64>,
}

/// Asymmetric double-well Kramers reasoning potential on `[-2.4, 2.4]`:
///   `V(x) = 0.45 * (x^2 - 1.35)^2 - 0.38 * x`
/// Has a deceptive metastable local minimum near `x approx -1.08` (separated by barrier at `x approx -0.14`)
/// and the true deep global minimum near `x approx +1.22`!
pub fn kramers_double_well_potential(x: f64) -> f64 {
    let u = x * x - 1.35;
    0.45 * u * u - 0.38 * x
}

pub fn kramers_potential_grad(x: f64) -> f64 {
    1.80 * x * (x * x - 1.35) - 0.38
}

/// Computes discrete Helmholtz Free Energy `F[rho] = sum_i rho_i V_i + beta^{-1} sum_i rho_i ln(rho_i)`.
pub fn helmholtz_free_energy(rho: &[f64], potential: &[f64], beta: f64) -> f64 {
    let inv_beta = 1.0 / beta;
    let mut f = 0.0;
    for (&r, &v) in rho.iter().zip(potential.iter()) {
        if r > 1e-300 {
            f += r * v + inv_beta * r * r.ln();
        }
    }
    f
}

pub fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-300 {
            s += pi * (pi / qi.max(1e-300)).ln();
        }
    }
    s.max(0.0)
}

/// Solves a strictly diagonally dominant tridiagonal linear system `A u = d` in `O(N)` via Thomas algorithm.
fn solve_tridiagonal(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];

    c_prime[0] = sup[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];

    for i in 1..n {
        let denom = diag[i] - sub[i] * c_prime[i - 1];
        if i + 1 < n {
            c_prime[i] = sup[i] / denom;
        }
        d_prime[i] = (rhs[i] - sub[i] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x
}

/// Executes the Maas-Wasserstein-2 Implicit Resolvent JKO Fokker-Planck Flow `(I - tau Q^T) rho_{k+1} = rho_k`
/// alongside deterministic greedy gradient descent `x_{k+1} = x_k - tau grad V(x_k)`, initialized inside
/// the deceptive false local basin (`x_0 = -1.35`)!
pub fn simulate_jko_kramers_tunneling(
    grid_n: usize,
    steps: usize,
    tau: f64,
    beta: f64,
) -> JkoTrajectoryReport {
    let x_min = -2.4_f64;
    let x_max = 2.4_f64;
    let dx = (x_max - x_min) / ((grid_n - 1) as f64);

    let xs: Vec<f64> = (0..grid_n).map(|i| x_min + (i as f64) * dx).collect();
    let pot: Vec<f64> = xs.iter().map(|&x| kramers_double_well_potential(x)).collect();

    // Exact Gibbs-Boltzmann stationary measure pi_i = Z^{-1} exp(-beta V_i)
    let min_v = pot.iter().copied().fold(f64::INFINITY, f64::min);
    let mut gibbs: Vec<f64> = pot.iter().map(|&v| (-beta * (v - min_v)).exp()).collect();
    let z_part: f64 = gibbs.iter().sum();
    for g in &mut gibbs {
        *g /= z_part;
    }

    // Initialize thought cloud localized in the deceptive left basin (around x_0 = -1.35)!
    let mut rho: Vec<f64> = xs
        .iter()
        .map(|&x| (-((x + 1.35).powi(2)) / (2.0 * 0.16 * 0.16)).exp())
        .collect();
    let init_sum: f64 = rho.iter().sum();
    for r in &mut rho {
        *r /= init_sum;
    }

    // Detailed-balance reversible nearest-neighbor generator Q:
    // Rate from i -> j (|i-j|=1): q_{i->j} = (1 / (beta * dx^2)) * exp(-0.5 * beta * (V_j - V_i))
    // Notice pi_i * q_{i->j} == pi_j * q_{j->i} identically!
    // Master equation: d(rho_i)/dt = q_{i-1 -> i} rho_{i-1} + q_{i+1 -> i} rho_{i+1} - (q_{i->i-1} + q_{i->i+1}) rho_i
    let diff_scale = 1.0 / (beta * dx * dx);
    let mut q_right = vec![0.0; grid_n]; // q_{i -> i+1}
    let mut q_left = vec![0.0; grid_n];  // q_{i -> i-1}
    for i in 0..grid_n {
        if i + 1 < grid_n {
            q_right[i] = diff_scale * (-0.5 * beta * (pot[i + 1] - pot[i])).exp();
        }
        if i > 0 {
            q_left[i] = diff_scale * (-0.5 * beta * (pot[i - 1] - pot[i])).exp();
        }
    }

    // Assemble implicit resolvent tridiagonal matrix `A = I - tau * Q^T`
    let mut sub = vec![0.0; grid_n];
    let mut diag = vec![1.0; grid_n];
    let mut sup = vec![0.0; grid_n];
    for i in 0..grid_n {
        diag[i] = 1.0 + tau * (q_left[i] + q_right[i]);
        if i > 0 {
            sub[i] = -tau * q_right[i - 1];
        }
        if i + 1 < grid_n {
            sup[i] = -tau * q_left[i + 1];
        }
    }

    let f_init = helmholtz_free_energy(&rho, &pot, beta);
    let f_eq = helmholtz_free_energy(&gibbs, &pot, beta);
    let mut f_prev = f_init;
    let mut monotone = true;
    let mut max_mass_err = 0.0_f64;
    let mut f_trace = Vec::with_capacity(steps + 1);
    f_trace.push(f_init);

    let mut x_greedy = -1.35_f64;

    for _ in 0..steps {
        rho = solve_tridiagonal(&sub, &diag, &sup, &rho);
        let mass: f64 = rho.iter().sum();
        max_mass_err = max_mass_err.max((mass - 1.0).abs());

        let f_curr = helmholtz_free_energy(&rho, &pot, beta);
        if f_curr > f_prev + 1e-11 {
            monotone = false;
        }
        f_prev = f_curr;
        f_trace.push(f_curr);

        // Deterministic greedy CoT step
        x_greedy -= 0.025 * kramers_potential_grad(x_greedy);
    }

    let truth_mass: f64 = xs
        .iter()
        .zip(rho.iter())
        .filter(|(&x, _)| x > 0.0)
        .map(|(_, &r)| r)
        .sum();

    JkoTrajectoryReport {
        grid_n,
        steps,
        beta,
        initial_free_energy: f_init,
        final_free_energy: f_prev,
        equilibrium_free_energy: f_eq,
        strictly_monotone_dissipation: monotone,
        max_mass_conservation_err: max_mass_err,
        final_kl_to_gibbs: kl_divergence(&rho, &gibbs),
        jko_global_truth_basin_mass_pct: 100.0 * truth_mass,
        greedy_final_position: x_greedy,
        greedy_trapped_in_false_minimum: x_greedy < 0.0,
        free_energy_trace: f_trace,
        final_density: rho,
        gibbs_density: gibbs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jko_monotone_h_theorem_and_kramers_barrier_tunneling() {
        let rep = simulate_jko_kramers_tunneling(96, 420, 0.45, 3.2);
        assert!(
            rep.strictly_monotone_dissipation,
            "Second-Law H-Theorem violated: Free energy must decay monotonically!"
        );
        assert!(rep.max_mass_conservation_err < 1e-12);
        assert!(
            rep.final_kl_to_gibbs < 1e-3,
            "Expected convergence to Gibbs posterior, got KL={}",
            rep.final_kl_to_gibbs
        );
        assert!(
            rep.greedy_trapped_in_false_minimum,
            "Deterministic greedy CoT must stay trapped in x < 0 local minimum"
        );
        assert!(
            rep.jko_global_truth_basin_mass_pct > 90.0,
            "JKO Wasserstein flow must tunnel >90% probability mass into x > 0 global truth basin, got {}%",
            rep.jko_global_truth_basin_mass_pct
        );
    }
}
