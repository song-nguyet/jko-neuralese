import NeuraleseVerify.Basic

/-!
# JKO-Neuralese — Wasserstein-2 proximal step, energy dissipation, mass conservation

Formal cores of `jko_flow.rs` (Helmholtz free-energy dissipation along the
JKO/Wasserstein-2 flow) and the Fokker–Planck forward step:
* for the quadratic potential `V_k(x) = k x² / 2`, the minimising JKO proximal
  step `x⁺ = x / (1 + τk)` satisfies the discrete energy-dissipation identity
  `V(x) − V(x⁺) − (x⁺−x)²/(2τ) = τ k² (x⁺)² (1+τk)/2 ≥ 0`;
* hence the Helmholtz energy `V` is non-increasing at every JKO step and along
  every finite trajectory;
* forward mass conservation.
-/

namespace Neuralese.JKO

def V (k x : Rat) : Rat := k * x^2 / 2

def prox (k tau x : Rat) : Rat := x / (1 + tau * k)

/-- Generic function iteration. -/
def it {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => f (it f n x)

theorem prox_eq (k tau x : Rat) (hd : 1 + tau * k ≠ 0) :
    prox k tau x * (1 + tau * k) = x := by
  simp [prox]
  grind

/-- Exact discrete JKO energy-dissipation identity for the quadratic potential. -/
theorem jko_dissipation_identity (k tau x : Rat)
    (hd : 1 + tau * k ≠ 0) :
    V k x - (V k (prox k tau x) + (prox k tau x - x)^2 / (2 * tau)) =
      tau * k^2 * (prox k tau x)^2 * (1 + tau * k) / 2 := by
  have hx : x = prox k tau x * (1 + tau * k) := (prox_eq k tau x hd).symm
  rw [hx]
  simp [V, prox]
  grind

/-- Every single JKO step strictly dissipates Helmholtz free energy. -/
theorem jko_step_dissipates (k tau x : Rat)
    (hk : 0 ≤ k) (htau : 0 < tau) (hd : 1 + tau * k ≠ 0) :
    V k (prox k tau x) + (prox k tau x - x)^2 / (2 * tau) ≤ V k x := by
  have hdiff := jko_dissipation_identity k tau x hd
  have hk2 : 0 ≤ k^2 := rat_sq_nonneg k
  have hy2 : 0 ≤ (prox k tau x)^2 := rat_sq_nonneg (prox k tau x)
  have htk : 0 ≤ tau * k := Rat.mul_nonneg (Rat.le_of_lt htau) hk
  have h1 : 0 < 1 + tau * k := by grind
  have hprod : 0 ≤ tau * k^2 * (prox k tau x)^2 * (1 + tau * k) :=
    Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg (Rat.le_of_lt htau) hk2) hy2) (Rat.le_of_lt h1)
  have hnonneg : 0 ≤ V k x - (V k (prox k tau x) + (prox k tau x - x)^2 / (2 * tau)) := by
    rw [hdiff]
    exact rat_div_nonneg hprod rat_two_pos
  exact rat_le_of_sub_nonneg hnonneg

/-- Helmholtz energy is non-increasing along every finite JKO trajectory. -/
theorem jko_trajectory_energy_nonincreasing (k tau x : Rat)
    (hk : 0 ≤ k) (htau : 0 < tau) (hd : 1 + tau * k ≠ 0) :
    ∀ n : Nat, V k (it (prox k tau) n x) ≤ V k x := by
  intro n
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have hstep := jko_step_dissipates k tau (it (prox k tau) n x) hk htau hd
    have hpos2tau : 0 < 2 * tau := Rat.mul_pos rat_two_pos htau
    have hcost : 0 ≤ (prox k tau (it (prox k tau) n x) - it (prox k tau) n x)^2 / (2 * tau) :=
      rat_div_nonneg (rat_sq_nonneg _) hpos2tau
    have hV : V k (prox k tau (it (prox k tau) n x)) ≤ V k (it (prox k tau) n x) := by grind
    simp only [it]
    exact Rat.le_trans hV ih

/-- Forward Fokker–Planck step for a two-cell discretisation preserves total
mass. -/
theorem jko_mass_conservation_two (a b p00 p01 p10 p11 : Rat)
    (h0 : p00 + p01 = 1) (h1 : p10 + p11 = 1) :
    (a * p00 + b * p10) + (a * p01 + b * p11) = a + b := by
  grind

/-- Sinkhorn/Gibbs normalisation of a two-outcome Boltzmann density has unit
mass. -/
def gibbs2 (z0 z1 : Rat) : Rat × Rat :=
  if z0 + z1 = 0 then (0, 0) else (z0 / (z0 + z1), z1 / (z0 + z1))

theorem gibbs2_unit_mass (z0 z1 : Rat) (h : z0 + z1 ≠ 0) :
    (gibbs2 z0 z1).1 + (gibbs2 z0 z1).2 = 1 := by
  simp [gibbs2, h]
  grind

end Neuralese.JKO

namespace Neuralese.JKO

/-- Strict dissipation for the quadratic JKO step when `k > 0` and `x ≠ 0`. -/
theorem jko_step_strict (k tau x : Rat)
    (hk : 0 < k) (htau : 0 < tau) (hx : x ≠ 0) (hd : 1 + tau * k ≠ 0) :
    V k (prox k tau x) < V k x := by
  have hdiff := jko_dissipation_identity k tau x hd
  have hk2 : 0 < k^2 := Rat.pow_pos hk
  have hy : prox k tau x ≠ 0 := by
    intro h0
    have he := prox_eq k tau x hd
    rw [h0] at he
    have : (0 : Rat) * (1 + tau * k) = 0 := by grind
    rw [this] at he
    exact hx he.symm
  have hy2 : 0 < (prox k tau x)^2 := by
    by_cases hypos : 0 < prox k tau x
    · exact Rat.pow_pos hypos
    · have hnegpos : 0 < -prox k tau x := by grind
      have hsq : 0 < (-prox k tau x)^2 := Rat.pow_pos hnegpos
      have he : (-prox k tau x)^2 = (prox k tau x)^2 := by grind
      rwa [he] at hsq
  have htk : 0 < tau * k := Rat.mul_pos htau hk
  have h1 : 0 < 1 + tau * k := by grind
  have hprod : 0 < tau * k^2 * (prox k tau x)^2 * (1 + tau * k) :=
    Rat.mul_pos (Rat.mul_pos (Rat.mul_pos htau hk2) hy2) h1
  have hpos : 0 < tau * k^2 * (prox k tau x)^2 * (1 + tau * k) / 2 :=
    rat_div_pos hprod rat_two_pos
  have hdiffpos : 0 < V k x - (V k (prox k tau x) + (prox k tau x - x)^2 / (2 * tau)) := by
    rw [hdiff]; exact hpos
  have hcost_nonneg : 0 ≤ (prox k tau x - x)^2 / (2 * tau) :=
    rat_div_nonneg (rat_sq_nonneg _) (Rat.mul_pos rat_two_pos htau)
  have hlt : V k (prox k tau x) + (prox k tau x - x)^2 / (2 * tau) < V k x := by grind
  grind

end Neuralese.JKO

namespace Neuralese.JKO

theorem prox_ne_zero (k tau x : Rat) (hk : 0 < k) (_htau : 0 < tau)
    (hx : x ≠ 0) (hd : 1 + tau * k ≠ 0) : prox k tau x ≠ 0 := by
  intro h0
  have he := prox_eq k tau x hd
  rw [h0] at he
  have hz : (0 : Rat) * (1 + tau * k) = 0 := by grind
  rw [hz] at he
  exact hx he.symm

theorem jko_trajectory_strict (k tau x : Rat) (hk : 0 < k) (htau : 0 < tau)
    (hx : x ≠ 0) (hd : 1 + tau * k ≠ 0) :
    ∀ n : Nat, 0 < n → V k (it (prox k tau) n x) < V k x := by
  have hnonzero : ∀ n : Nat, it (prox k tau) n x ≠ 0 := by
    intro n
    induction n with
    | zero => simpa [it] using hx
    | succ n ih =>
      simp only [it]
      exact prox_ne_zero k tau (it (prox k tau) n x) hk htau ih hd
  intro n hn
  cases n with
  | zero => grind
  | succ n =>
    have hstep := jko_step_strict k tau (it (prox k tau) n x) hk htau (hnonzero n) hd
    have hk0 : 0 ≤ k := Rat.le_of_lt hk
    have hle := jko_trajectory_energy_nonincreasing k tau x hk0 htau hd n
    simp only [it]
    grind

/-- Sinkhorn/Gibbs normalisation of a three-outcome Boltzmann density. -/
def gibbs3 (z0 z1 z2 : Rat) : Rat × Rat × Rat :=
  if z0 + z1 + z2 = 0 then (0, 0, 0)
  else (z0 / (z0 + z1 + z2), z1 / (z0 + z1 + z2), z2 / (z0 + z1 + z2))

theorem gibbs3_unit_mass (z0 z1 z2 : Rat) (h : z0 + z1 + z2 ≠ 0) :
    (gibbs3 z0 z1 z2).1 + (gibbs3 z0 z1 z2).2.1 + (gibbs3 z0 z1 z2).2.2 = 1 := by
  simp [gibbs3, h]
  grind

theorem gibbs3_nonneg (z0 z1 z2 : Rat)
    (h0 : 0 ≤ z0) (h1 : 0 ≤ z1) (h2 : 0 ≤ z2) (h : z0 + z1 + z2 ≠ 0) :
    0 ≤ (gibbs3 z0 z1 z2).1 ∧
    0 ≤ (gibbs3 z0 z1 z2).2.1 ∧
    0 ≤ (gibbs3 z0 z1 z2).2.2 := by
  have hs : 0 < z0 + z1 + z2 := by grind
  simp [gibbs3, h]
  constructor
  · exact rat_div_nonneg h0 hs
  constructor
  · exact rat_div_nonneg h1 hs
  · exact rat_div_nonneg h2 hs

/-- Forward Fokker–Planck step for a three-cell discretisation preserves total
mass. -/
theorem jko_mass_conservation_three
    (a b c p00 p01 p02 p10 p11 p12 p20 p21 p22 : Rat)
    (h0 : p00 + p01 + p02 = 1)
    (h1 : p10 + p11 + p12 = 1)
    (h2 : p20 + p21 + p22 = 1) :
    (a * p00 + b * p10 + c * p20) +
    (a * p01 + b * p11 + c * p21) +
    (a * p02 + b * p12 + c * p22) = a + b + c := by
  grind

theorem prox_zero_tau (k x : Rat) : prox k 0 x = x := by
  simp [prox]
  grind

theorem prox_zero_k (tau x : Rat) : prox 0 tau x = x := by
  simp [prox]
  grind

theorem V_zero (x : Rat) : V 0 x = 0 := by
  unfold V
  rw [Rat.div_def]
  grind

theorem V_nonneg (k x : Rat) (hk : 0 ≤ k) : 0 ≤ V k x := by
  unfold V
  apply rat_div_nonneg
  · exact Rat.mul_nonneg hk (rat_sq_nonneg x)
  · exact Neuralese.rat_two_pos

end Neuralese.JKO
