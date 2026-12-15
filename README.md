# JKO-NEURALESE — Wasserstein-2 Fokker–Planck Thermodynamics & Schrödinger Bridges for Latent AI

<p align="center">
  <a href="https://github.com/song-nguyet/jko-neuralese/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/jko-neuralese/ci.yml?branch=main&label=Wasserstein%20Thermodynamics%20Rust%20CI" alt="CI Status" /></a>
  <a href="https://song-nguyet.github.io/jko-neuralese/"><img src="https://img.shields.io/badge/Live%20Thermodynamics%20Studio-WASM%20SIMD%20%2B%20WebGPU-34d399" alt="Live Studio" /></a>
  <img src="https://img.shields.io/badge/Release-v1.0.0%20(Multi--OS%20%2B%20PDF)-10b981" alt="v1.0.0" />
  <img src="https://img.shields.io/badge/Rust%20Core-Zero%20External%20Crates-fbbf24" alt="Zero External Crates" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="assets/jko_thermodynamics_telemetry.png" alt="JKO-Neuralese Verified Thermodynamic Telemetry" width="100%" />
</p>

<p align="center">
  <b>Why Deterministic Greedy Chain-of-Thought Gets Trapped in False Local Minima — Solved via Jordan–Kinderlehrer–Otto Wasserstein-2 Gradient Flows &amp; Dynamic Entropic Schrödinger Bridges.</b><br/>
  <a href="https://song-nguyet.github.io/jko-neuralese/"><b>🚀 Launch Live WASM SIMD128 Wasserstein &amp; Schrödinger Studio</b></a> •
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/download/v1.0.0/JKO_Neuralese_Paper_v1.0.pdf"><b>📄 Download Compiled Paper PDF</b></a> •
  <a href="https://song-nguyet.github.io/"><b>🌐 @song-nguyet Pentalogy Hub</b></a>
</p>

> **Part V of the Post-Language Scientific AI Pentalogy (`@song-nguyet` — [Unified WebGPU Hub](https://song-nguyet.github.io/)):**
> 1. **[`neuralese-stego-sspj` `v2.0.0`](https://github.com/song-nguyet/neuralese-stego-sspj)** — Real `Qwen2.5-0.5B` $\leftrightarrow$ `SmolLM2-135M` Safetensors steganography & `SSPJ` firewall + Dual Compiled PDFs.
> 2. **[`holoneuralese` `v2.0.0`](https://github.com/song-nguyet/holoneuralese)** — Universal Unitary Fourier-Phase Torus Bus, Byzantine Riemannian Swarm Consensus, `ntp1-zk://` & MCP Server.
> 3. **[`axiom-latentshark` `v2.0.0`](https://github.com/song-nguyet/axiom-latentshark)** — `.npcap` BBP Radar, Sparse Crosscoder Causal GDB, Inductive `Nat` Dependent-Type $\lambda C$ Kernel & Multi-OS Binaries.
> 4. **[`sheaf-neuralese` `v2.0.0`](https://github.com/song-nguyet/sheaf-neuralese)** — Cellular Sheaf Cohomology $H^1(\mathcal{K};\mathcal{F})$, Polar Procrustes $O(d)$ Learner, Hodge Theory & $\mathbb{F}_2$ Persistent Homology.
> 5. **[`jko-neuralese` `v1.0.0`](https://github.com/song-nguyet/jko-neuralese)** *(This Repo)* — Non-Equilibrium Helmholtz Free-Energy Dissipation, Maas/JKO Wasserstein-2 Fokker–Planck Flows & Entropic Schrödinger Bridges.

---

## 1. Core Mathematical Physics & Algorithms (Zero-Dependency Rust + LLVM `wasm32` SIMD128)

1. **Maas–JKO Wasserstein-2 Fokker–Planck Gradient Flow & Kramers Barrier Tunneling (`crates/jko-core/src/jko_flow.rs`):**
   - Evolves continuous thought measures $\rho_t \in \mathcal{P}_2(\Omega)$ along the Wasserstein-2 gradient flow of the Helmholtz Free Energy $\mathcal{F}[\rho] = \int V(x)\rho(x)\,dx + \beta^{-1}\int \rho \ln \rho\,dx$ via an $O(N)$ unconditionally positive, mass-conserving (`< 1e-14` error) implicit tridiagonal resolvent $(I - \tau Q^\top)\rho_{k+1} = \rho_k$.
   - Certifies **100% strict Second-Law H-Theorem dissipation** ($\mathcal{F}[\rho_{k+1}] \le \mathcal{F}[\rho_k]$) and tunnels **`> 95%`** probability mass across Kramers energy barriers where deterministic greedy reasoning gets permanently stuck at `0%` global truth mass!
2. **Dynamic Entropic Schrödinger Bridge & Landauer Speed Limit (`crates/jko-core/src/schrodinger_bridge.rs`):**
   - Log-stabilized **Fortet–Sinkhorn Iterated Proportional Fitting (IPF)** steers multi-modal prior thought distributions $\rho_0 \to \rho_1$ to `< 1e-12` marginal L1 error, computing McCann displacement interpolations $\rho_t$ and verifying the **Benamou–Brenier kinetic dissipation bound** $\mathcal{A}_{\text{ent}} \ge \frac{1}{2}W_2^2(\rho_0, \rho_1)$ and **Landauer thermodynamic bit-erasure work**.

---

## Giải Thích Chi Tiết Bằng Tiếng Việt

**JKO-NEURALESE (`v1.0.0`)** là mảnh ghép đỉnh cao thứ 5 trong **Ngũ Tuyệt Khoa Học AI Hậu-Ngôn-Ngữ `@song-nguyet`**, đưa **Nhiệt động lực học Phi cân bằng, Giải tích Otto–Villani trên Không gian Độ đo Wasserstein-2 và Bài toán Điều khiển Ngẫu nhiên Cầu Schrödinger** vào suy luận tiềm ẩn:
- **Dòng Gradient Wasserstein-2 JKO & Xuyên hầm Rào thế Kramers:** Suy luận tham lam đơn điểm (*Greedy CoT*) luôn bị kẹt vĩnh viễn ở hố cực tiểu giả cục bộ (`0%` xác suất tìm ra đáp án gốc). Bằng cách tiến hóa cả đám mây xác suất suy nghĩ theo dòng giảm năng lượng tự do Helmholtz $\mathcal{F}[\rho]$, nghiệm giải tích ngầm bảo toàn tuyệt đối tổng xác suất (`sai số < 1e-14`), tuân thủ nghiêm ngặt Định luật II Nhiệt động lực học ($\mathcal{F}[\rho_{k+1}] \le \mathcal{F}[\rho_k]$) và xuyên hầm **`> 95%`** khối lượng xác suất sang đáy chân lý toàn cục!
- **Cầu Schrödinger Entropic & Giới hạn Tốc độ Nhiệt động Benamou–Brenier / Landauer:** Giải chính xác khớp nối tối ưu Fortet–Sinkhorn miền logarit (`sai số biên < 1e-12`), nội suy quỹ đạo suy nghĩ đa đỉnh McCann $\rho_t$ và định lượng công xóa bit tối thiểu theo nguyên lý Landauer.

## License
MIT License — see [LICENSE](LICENSE).
