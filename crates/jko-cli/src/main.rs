use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use jko_core::jko_2d::simulate_jko_2d_four_well;
use jko_core::jko_flow::simulate_jko_kramers_tunneling;
use jko_core::schrodinger_bridge::solve_entropic_schrodinger_bridge;

fn run_verification(out_dir: PathBuf) -> Result<(), String> {
    let t0 = Instant::now();
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let jko = simulate_jko_kramers_tunneling(96, 420, 0.45, 3.2);
    let jko2d = simulate_jko_2d_four_well(32, 160, 0.35, 3.0);

    let n = 64;
    let xs: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let mut r0: Vec<f64> = xs.iter().map(|&x| (-((x + 0.95).powi(2)) / 0.50).exp()).collect();
    let s0: f64 = r0.iter().sum();
    for v in &mut r0 {
        *v /= s0;
    }
    let mut r1: Vec<f64> = xs
        .iter()
        .map(|&x| {
            0.62 * (-((x - 0.85).powi(2)) / 0.055).exp()
                + 0.38 * (-((x - 1.45).powi(2)) / 0.045).exp()
        })
        .collect();
    let s1: f64 = r1.iter().sum();
    for v in &mut r1 {
        *v /= s1;
    }

    let sb = solve_entropic_schrodinger_bridge(&xs, &r0, &r1, 0.05, 400);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let report = format!(
        "{{\n  \"engine\": \"JKO-NEURALESE v5.0.0 Zero-Dependency Rust Thermodynamic & Optimal Transport Core\",\n  \"runtime_ms\": {:.2},\n  \"jko_wasserstein_fokker_planck\": {{\n    \"grid_n\": {},\n    \"steps\": {},\n    \"beta\": {:.2},\n    \"initial_free_energy\": {:.6},\n    \"final_free_energy\": {:.6},\n    \"equilibrium_free_energy\": {:.6},\n    \"strictly_monotone_h_theorem\": {},\n    \"max_mass_conservation_error\": {:.14},\n    \"final_kl_to_gibbs_boltzmann\": {:.8},\n    \"jko_global_truth_basin_mass_pct\": {:.2},\n    \"greedy_cot_final_x\": {:.4},\n    \"greedy_cot_trapped_in_false_minimum\": {}\n  }},\n  \"jko_2d_adi_four_well\": {{\n    \"grid_nx\": {},\n    \"grid_ny\": {},\n    \"steps\": {},\n    \"initial_free_energy_2d\": {:.6},\n    \"final_free_energy_2d\": {:.6},\n    \"strictly_monotone_2d\": {},\n    \"max_mass_err_2d\": {:.14},\n    \"global_well_quadrant_mass_pct\": {:.2}\n  }},\n  \"entropic_schrodinger_bridge\": {{\n    \"num_states\": {},\n    \"sinkhorn_ipf_iters\": {},\n    \"marginal_l1_error\": {:.14},\n    \"squared_wasserstein2_cost\": {:.6},\n    \"benamou_brenier_min_dissipation\": {:.6},\n    \"actual_entropic_action\": {:.6},\n    \"thermodynamic_speed_limit_holds\": {},\n    \"landauer_bit_erasure_work_nats\": {:.6}\n  }}\n}}\n",
        ms,
        jko.grid_n,
        jko.steps,
        jko.beta,
        jko.initial_free_energy,
        jko.final_free_energy,
        jko.equilibrium_free_energy,
        jko.strictly_monotone_dissipation,
        jko.max_mass_conservation_err,
        jko.final_kl_to_gibbs,
        jko.jko_global_truth_basin_mass_pct,
        jko.greedy_final_position,
        jko.greedy_trapped_in_false_minimum,
        jko2d.grid_nx,
        jko2d.grid_ny,
        jko2d.steps,
        jko2d.initial_free_energy_2d,
        jko2d.final_free_energy_2d,
        jko2d.strictly_monotone_2d,
        jko2d.max_mass_err_2d,
        jko2d.global_well_quadrant_mass_pct,
        sb.num_states,
        sb.sinkhorn_iters,
        sb.marginal_l1_error,
        sb.squared_wasserstein2_cost,
        sb.benamou_brenier_min_dissipation,
        sb.actual_entropic_action,
        sb.speed_limit_satisfied,
        sb.landauer_bit_erasure_work
    );

    fs::write(out_dir.join("jko_telemetry.json"), &report).map_err(|e| e.to_string())?;
    println!("{report}");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dir = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts"));
    if let Err(e) = run_verification(dir) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
