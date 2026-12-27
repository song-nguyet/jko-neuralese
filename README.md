# JKO-NEURALESE v5.0 — Cross-Family 30-Layer Qwen2.5→SmolLM2 Relay, 30L SmolLM2 Latent-CoT Adapter, Trained 3-LLM `.safetensors` Bridge & Grand Decalogy Monograph

> 📖 **[JKO-Neuralese Explained — full scientific explainer (EN/VI) / Giải thích khoa học đầy đủ song ngữ Anh–Việt](https://song-nguyet.github.io/jko-neuralese-explained.html)** ([mirror in this repo's Pages](https://song-nguyet.github.io/jko-neuralese/explained.html))


> **Zenodo DOI:** [`10.5281/zenodo.25467830`](https://doi.org/10.5281/zenodo.25467830) (record version `5.0.0`; archived from the archive-only patch release `v5.0.2`).

<p align="center">
  <a href="https://github.com/song-nguyet/jko-neuralese/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/jko-neuralese/ci.yml?branch=main&label=Wasserstein%20Thermodynamics%20Rust%20CI" alt="CI Status" /></a>
  <a href="https://song-nguyet.github.io/jko-neuralese/"><img src="https://img.shields.io/badge/Live%20Thermodynamics%20Studio-WASM%20SIMD%20%2B%20WebGPU-34d399" alt="Live Studio" /></a>
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/latest"><img src="https://img.shields.io/github/v/release/song-nguyet/jko-neuralese?label=Release&color=10b981" alt="Latest release" /></a>
  <img src="https://img.shields.io/badge/Trained%20Weights-3%20%C3%97%20.safetensors-38bdf8" alt="Safetensors Checkpoints" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="assets/cross_family_30layer_relay_telemetry.png" alt="Cross-Family 30-Layer Qwen2.5→SmolLM2 Relay Telemetry" width="100%" />
</p>

<p align="center">
  <b>8.33% → 33.33% Top-1 / 8.33% → 75.00% Top-5 on 12 hand-authored held-out probes (<code>Qwen2.5-0.5B token-embedding rows → SSPJ → L0..L29 SmolLM2-135M</code>; no text decoding, single run).</b><br/>
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/qwen_to_smollm2_30L_relay.safetensors"><b>🧠 Download 30L Relay Weights (.safetensors, 5.44 MB)</b></a> •
  <a href="https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/Post_Language_AI_Unified_Monograph_v5.0.pdf"><b>📘 Grand Decalogy Monograph PDF (v5.0)</b></a> •
  <a href="https://song-nguyet.github.io/"><b>🌐 3D Decalogy Hub &amp; NeuraleseBench-v1</b></a>
</p>

> **Part of the 13-repository Post-Language AI ecosystem (`@song-nguyet`).** Full index, live 3D observatory, 5-act film and `NeuraleseBench-v1`: **[song-nguyet.github.io](https://song-nguyet.github.io/)**.
> Sibling repositories: [`neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · [`neuralese-stego-sspj`](https://github.com/song-nguyet/neuralese-stego-sspj) · [`holoneuralese`](https://github.com/song-nguyet/holoneuralese) · [`neuralese-pocket-lab`](https://github.com/song-nguyet/neuralese-pocket-lab) · [`axiom-latentshark`](https://github.com/song-nguyet/axiom-latentshark) · [`sheaf-neuralese`](https://github.com/song-nguyet/sheaf-neuralese) · [`koopman-neuralese`](https://github.com/song-nguyet/koopman-neuralese) · [`category-topos-neuralese`](https://github.com/song-nguyet/category-topos-neuralese) · [`ads-cft-neuralese`](https://github.com/song-nguyet/ads-cft-neuralese) · [`yang-mills-rg-neuralese`](https://github.com/song-nguyet/yang-mills-rg-neuralese) · [`quantum-fisher-neuralese`](https://github.com/song-nguyet/quantum-fisher-neuralese) · [`universal-cognitive-bus`](https://github.com/song-nguyet/universal-cognitive-bus) — see the hub README for the full 13-repo table.
> **📋 Evidence status (Baseline 2026):** claim IDs, seeds, artifacts and limits live in the [claims ledger](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/CLAIMS.md); rerun instructions in [REPRO.md](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/REPRO.md). **External independent reproductions: 0** (2026-12-16). This repository is the source of **C01–C05**; **C01–C04** rerun with `make repro`.

---

## What's New in `v5.0.0`

1. **Cross-Family 30-Layer Continuous Relay (`qwen_to_smollm2_30L_relay.safetensors`, 5.44 MB):**
   - Feeds SSPJ-sanitized `Qwen2.5-0.5B` (`896-D`) **token-embedding rows** (not Qwen transformer hidden states) through a learned `896 -> 576` relay into Layers `0..29` of `SmolLM2-135M` without decoding to text.
   - On 12 hand-authored analogy probes (single run): Top-1 `8.33% -> 33.33%`, Top-5 `8.33% -> 75.00%`, stego wipe `98.54% -> 49.71%`. The finite-difference gradient check still has `11.23%` relative L2 error, so "analytical backprop" describes the hand-written adjoint, not bit-exact agreement.
   - Training script: `python/train_qwen_to_smollm2_30layer_relay.py`; telemetry: `artifacts/cross_family_30layer_relay_telemetry.json`.
2. **In-Model 30-Layer SmolLM2 Latent-CoT Adapter (`latent_thought_smollm2_30L.safetensors`, 2.0 MB, `516,099` params):**
   - Runs a real hand-written 30-layer `SmolLM2-135M` forward/adjoint stack starting from token embeddings, but does **not** beat the direct 0-hop baseline on the 12 hand-authored probes: Top-1 ties at `75%`, Top-5 falls from `100%` to `91.67%`, and mean target probability falls from `52.35%` to `44.51%` (`python/train_smollm2_30layer_latent_cot.py`, `artifacts/trained_30layer_adapter_metrics.json`; gradient-check relative L2 error `1.58%`).
   - The separate `python/full_30layer_latent_cot_benchmark.py` runs 16 hand-authored probes: direct 0-hop `57.48%` / `100%` Top-5 vs `60.60%` / `100%` for a **heuristic** K=4 particle repulsion/free-energy aggregation, not a trained JKO policy (`artifacts/full_30layer_smollm2_benchmark.json`).
3. **Trained 3-LLM Latent Bridge (`cross_family_3llm_bridge_v3.safetensors`, 16.6 MB, `4.35M` params):**
   - 2-hop continuous relay over matched **token-embedding matrices** `Qwen2.5 -> GPT-2 -> SmolLM2` (not hidden states or end-to-end generation): `99.75%` Top-1 / `100.00%` Top-10 over 400 held-out BPE words, and `98.25%` / `100%` over the full 4,015-word bank (`python/train_cross_family_safetensors_bridge.py`, `artifacts/learned_bridge_v3_metrics.json`).
4. **Grand Decalogy Monograph v5.0 & Archival Packaging:**
   - `Post_Language_AI_Unified_Monograph_v5.0.pdf`, `JKO_Neuralese_Paper_v5.0.pdf`, and the arXiv submission bundle `Post_Language_AI_Decalogy_arXiv_v5.0.tar.gz`.
   - Zenodo/CodeMeta metadata (`.zenodo.json`, `codemeta.json`), updated `CITATION.cff`, and multi-OS `jko-cli` binaries + `jko_kernels.wasm` attached to the release.

---

## Release Artifacts (`v5.0.0`)

| Artifact | Size | Description |
| :--- | :---: | :--- |
| [`qwen_to_smollm2_30L_relay.safetensors`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/qwen_to_smollm2_30L_relay.safetensors) | `5.44 MB` | Cross-family 30-layer `Qwen2.5-0.5B -> SSPJ -> SmolLM2-135M` relay weights |
| [`latent_thought_smollm2_30L.safetensors`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/latent_thought_smollm2_30L.safetensors) | `2.0 MB` | 30-layer `SmolLM2-135M` Latent-CoT adapter (`516,099` params) |
| [`cross_family_3llm_bridge_v3.safetensors`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/cross_family_3llm_bridge_v3.safetensors) | `16.6 MB` | `4.35M`-param 3-LLM `Qwen2.5 -> GPT-2 -> SmolLM2` bridge |
| [`Post_Language_AI_Unified_Monograph_v5.0.pdf`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/Post_Language_AI_Unified_Monograph_v5.0.pdf) | PDF | Grand Decalogy Monograph v5.0 |
| [`JKO_Neuralese_Paper_v5.0.pdf`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/JKO_Neuralese_Paper_v5.0.pdf) | PDF | JKO-Neuralese paper v5.0 |
| [`Post_Language_AI_Decalogy_arXiv_v5.0.tar.gz`](https://github.com/song-nguyet/jko-neuralese/releases/download/v5.0.0/Post_Language_AI_Decalogy_arXiv_v5.0.tar.gz) | `.tar.gz` | arXiv submission bundle |
| `jko-cli-*`, `jko_kernels.wasm` | CLI / WASM | Native Linux / macOS / Windows binaries and WASM SIMD128 kernels |

---

## Quickstart & Verification

```bash
# Run the zero-dependency Rust JKO Wasserstein-2 & Schrödinger bridge test suite
cargo test --release

# Build and run full JKO-CLI telemetry verification
cargo build --release
./target/release/jko-cli verify-all ./artifacts
```

**Core engine:** 1D & 2D ADI Maas–JKO Wasserstein-2 Fokker–Planck flows, entropic Schrödinger bridges, and the real 3-family LLM empirical suite (`Qwen2.5-0.5B` + `GPT-2` + `SmolLM2-135M`) — now extended with the trained `.safetensors` relays above.

## Claim scope & limitations

- The relay and 3-LLM bridge operate on **token-embedding rows**, not Qwen/GPT-2 transformer hidden states or end-to-end autoregressive generation.
- Relay/adapter benchmarks use 12 hand-authored analogy prompts (full 30-layer benchmark: 16), one run, no confidence intervals or external reproduction.
- The 30-layer adjoint is hand-written and numerically checked, but not exact: relative L2 errors are `11.23%` for the cross-family relay and `1.58%` for the adapter.
- The K=4 "JKO-Wasserstein" latent comparison in `full_30layer_latent_cot_benchmark.py` is a heuristic repulsion/Boltzmann free-energy ensemble, not a trained JKO model.
- Existing `.safetensors` checkpoints were exported before these provenance notes were added; provenance is recorded in the JSON artifacts and future exports.

---

## Giải Thích Chi Tiết Bằng Tiếng Việt

**JKO-NEURALESE (`v5.0.0`)** là kho trọng tâm của hệ sinh thái **Post-Language AI Decalogy (`@song-nguyet`)**:

- **Cầu truyền suy luận xuyên họ 30 tầng (`qwen_to_smollm2_30L_relay.safetensors`, 5.44 MB):** truyền **hàng token embedding `896-D`** của `Qwen2.5-0.5B` (không phải hidden state của transformer Qwen) qua tường lửa `SSPJ` vào các tầng `0..29` của `SmolLM2-135M` (`576-D`); trên 12 prompt analogy thủ công, một lần chạy: Top-1 `8.33% -> 33.33%`, Top-5 `8.33% -> 75.00%`, gradient-check lệch tương đối `11.23%`.
- **Bộ thích ứng Latent-CoT 30 tầng (`latent_thought_smollm2_30L.safetensors`, 2.0 MB, `516,099` tham số):** chạy forward/adjoint 30 tầng thật từ token embeddings nhưng chưa vượt baseline direct 0-hop: Top-1 hòa `75%`, Top-5 giảm `100% -> 91.67%`, mean target probability giảm `52.35% -> 44.51%`; gradient-check lệch tương đối `1.58%`.
- **Cầu 3 LLM (`cross_family_3llm_bridge_v3.safetensors`, 16.6 MB, `4.35M` tham số):** chuyển tiếp 2 chặng trên **ma trận token-embedding** khớp BPE `Qwen2.5 -> GPT-2 -> SmolLM2` (không phải hidden state hay sinh văn bản end-to-end), đạt `99.75%` Top-1 / `100.00%` Top-10 trên 400 từ held-out và `98.25%` / `100%` trên toàn bộ 4,015 từ.
- **Chuyên khảo Grand Decalogy v5.0:** `Post_Language_AI_Unified_Monograph_v5.0.pdf`, `JKO_Neuralese_Paper_v5.0.pdf`, gói arXiv `Post_Language_AI_Decalogy_arXiv_v5.0.tar.gz`, kèm metadata `.zenodo.json`, `codemeta.json` và `CITATION.cff`.

## License
MIT License — see [LICENSE](LICENSE).
