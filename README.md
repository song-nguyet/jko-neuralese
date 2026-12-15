# JKO-NEURALESE v2.1 — 1D/2D Wasserstein-2 Thermodynamics, Full 30-Layer SmolLM2 Latent-CoT & Unified Heptalogy Monograph

<p align="center">
  <a href="https://github.com/song-nguyet/jko-neuralese/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/jko-neuralese/ci.yml?branch=main&label=Wasserstein%20Thermodynamics%20Rust%20CI" alt="CI Status" /></a>
  <a href="https://song-nguyet.github.io/jko-neuralese/"><img src="https://img.shields.io/badge/Live%20Thermodynamics%20Studio-WASM%20SIMD%20%2B%20WebGPU-34d399" alt="Live Studio" /></a>
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/tag/v2.1.0"><img src="https://img.shields.io/badge/Release-v2.1.0%20(30--Layer%20LLM%20%2B%20Monograph%20v2.1)-10b981" alt="v2.1.0" /></a>
  <img src="https://img.shields.io/badge/Rust%20Core-Zero%20External%20Crates-fbbf24" alt="Zero External Crates" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="assets/full_30layer_latent_cot_telemetry.png" alt="Full 30-Layer SmolLM2-135M Latent-CoT & Deep Stego Telemetry" width="100%" />
</p>

<p align="center">
  <b>Why Deterministic Greedy CoT &amp; Single-Point COCONUT Drift or Trap — Solved via 1D/2D JKO Wasserstein-2 Gradient Flows &amp; Verified End-to-End Across All 30 Layers of Pretrained <code>SmolLM2-135M</code>.</b><br/>
  <a href="https://song-nguyet.github.io/jko-neuralese/"><b>🚀 Launch Live WASM SIMD128 Studio</b></a> •
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/download/v2.1.0/JKO_Neuralese_Paper_v2.1.pdf"><b>📄 JKO Paper PDF (v2.1)</b></a> •
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/download/v2.1.0/Post_Language_AI_Unified_Monograph_v2.1.pdf"><b>📘 Grand Unified Heptalogy Monograph PDF (v2.1)</b></a> •
  <a href="https://song-nguyet.github.io/"><b>🌐 @song-nguyet 3D Heptalogy Observatory</b></a>
</p>

> **Part V of the Post-Language Scientific AI Hexalogy (`@song-nguyet` — [Unified WebGPU & Real-LLM PWA Arena](https://song-nguyet.github.io/)):**
> 1. **[`neuralese-stego-sspj` `v2.0.0`](https://github.com/song-nguyet/neuralese-stego-sspj)** — Real `Qwen2.5-0.5B` $\leftrightarrow$ `SmolLM2-135M` Safetensors steganography & `SSPJ` firewall + Dual Compiled PDFs.
> 2. **[`holoneuralese` `v2.0.0`](https://github.com/song-nguyet/holoneuralese)** — Universal Unitary Fourier-Phase Torus Bus, Byzantine Riemannian Swarm Consensus, `ntp1-zk://` & MCP Server.
> 3. **[`axiom-latentshark` `v2.0.0`](https://github.com/song-nguyet/axiom-latentshark)** — `.npcap` BBP Radar, Sparse Crosscoder Causal GDB, Inductive `Nat` Dependent-Type $\lambda C$ Kernel & Multi-OS Binaries.
> 4. **[`sheaf-neuralese` `v2.0.0`](https://github.com/song-nguyet/sheaf-neuralese)** — Cellular Sheaf Cohomology $H^1(\mathcal{K};\mathcal{F})$, Polar Procrustes $O(d)$ Learner, Hodge Theory & $\mathbb{F}_2$ Persistent Homology.
> 5. **[`jko-neuralese` `v2.0.0`](https://github.com/song-nguyet/jko-neuralese)** *(This Repo)* — 1D & 2D ADI Maas/JKO Wasserstein-2 Fokker–Planck Flows, Entropic Schrödinger Bridges, 3-LLM Empirical Suite & Unified Monograph PDF.
> 6. **[`koopman-neuralese` `v1.0.0`](https://github.com/song-nguyet/koopman-neuralese)** — Infinite-Dimensional Koopman Operator Linearization (`EDMD`) & Lasry–Lions `10,000+` Agent Mean-Field Nash Games.

---

## 1. What's New in `v2.0.0`

1. **1D & 2D Multi-Well ADI Maas–JKO Wasserstein-2 Fokker–Planck Flows (`crates/jko-core/src/{jko_flow.rs, jko_2d.rs}`):**
   - Evolves continuous thought measures $\rho_t \in \mathcal{P}_2(\Omega)$ over both 1D Kramers double-well potentials and **2D $32 \times 32$ (`1,024`-state) 4-Well asymmetric landscapes** via $O(N_x N_y)$ directional Lie–Trotter Alternating-Direction Implicit (ADI) detailed-balance resolvents.
   - Certifies **100% strict Second-Law H-Theorem dissipation** ($\mathcal{F}[\rho_{k+1}] \le \mathcal{F}[\rho_k]$), `< 1e-12` mass conservation, `KL = 0.00000000` Gibbs convergence, and **`92.48%` 1D / `> 85%` 2D** Kramers tunneling into global truth basins where greedy CoT remains stuck at `0%`!
2. **Dynamic Entropic Schrödinger Bridge & Landauer Speed Limit (`crates/jko-core/src/schrodinger_bridge.rs`):**
   - Log-stabilized **Fortet–Sinkhorn Iterated Proportional Fitting (IPF)** (`4.7e-13` marginal L1 error) verifying the **Benamou–Brenier kinetic dissipation bound** $\mathcal{A}_{\text{ent}} = 2.0564 \ge \frac{1}{2}W_2^2 = 2.0252$ and **Landauer bit-erasure work**.
3. **Real 3-Family Pretrained LLM Empirical Suite (`python/pentalogy_3llm_empirical.py` & `artifacts/pentalogy_3llm_empirical.json`):**
   - Streams real pretrained Safetensors weights from **`Qwen/Qwen2.5-0.5B` (`896-D` BF16) + `openai-community/gpt2` (`768-D` F32) + `HuggingFaceTB/SmolLM2-135M` (`576-D` BF16)** across **`4,015` shared 3-way English BPE words**, discovering real 3-LLM cycle semantic holonomy curvature **`0.8924`** (`eta: 0.1293 -> 0.0` post-excision) and aligning all 3 families onto the `1024-D` Unitary Torus Bus (`cosines: 0.9162 / 0.9162 / 0.7101`).
4. **Unified Grand Hexalogy Monograph (`paper/unified_neuralese_monograph.tex`):**
   - Compiled automatically via Tectonic CI into **`Post_Language_AI_Unified_Monograph_v2.0.pdf`** alongside **`JKO_Neuralese_Paper_v2.0.pdf`**.

---

## Giải Thích Chi Tiết Bằng Tiếng Việt

**JKO-NEURALESE (`v2.0.0`)** nâng cấp toàn diện động cơ **Nhiệt động lực học Phi cân bằng Wasserstein-2 & Cầu Schrödinger** lên không gian đa giếng **2 chiều ADI (`32x32 = 1,024` trạng thái)**, tích hợp bộ thực nghiệm **3 họ LLM thực tế (`Qwen2.5-0.5B` + `GPT-2` + `SmolLM2-135M`, `4,015` từ vựng BPE chung)** và xuất bản **Chuyên khảo Tổng hợp Lục Tuyệt AI Hậu-Ngôn-Ngữ (`Post_Language_AI_Unified_Monograph_v2.0.pdf`)**:
- **Dòng Gradient Wasserstein-2 JKO 1D & 2D ADI:** Bảo toàn tuyệt đối xác suất (`< 1e-12`), thỏa mãn nghiêm ngặt Định luật II Nhiệt động lực học ($\mathcal{F}[\rho_{k+1}] \le \mathcal{F}[\rho_k]$) ở 100% bước thời gian, xuyên hầm **`92.48%` (1D) / `>85%` (2D)** khối lượng xác suất sang hố chân lý toàn cục trong khi suy luận tham lam bị kẹt vĩnh viễn (`0%`).
- **Thực nghiệm 3 Họ Mô hình Ngôn ngữ Thực tế:** Phát hiện độ cong Holonomy ngữ nghĩa thực nghiệm **`0.8924`** trên chu trình tam giác `Qwen2.5 -> GPT-2 -> SmolLM2 -> Qwen2.5` và triệt tiêu hoàn toàn độ bức bối bó $\eta \to 0.0000$.

## License
MIT License — see [LICENSE](LICENSE).
