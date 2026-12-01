# EnergAIzer (Lee et al., ISPASS 2026) — findings for our energy model

Kyungmi Lee, Zhiye Song, Eun Kyung Lee, Xin Zhang, Tamar Eilam, Anantha Chandrakasan
(MIT + IBM Research). "EnergAIzer: Fast and Accurate GPU Power Estimation Framework for
AI Workloads." ISPASS 2026; arXiv:2604.20105 (v1, 2026-04-22, the only version).
Artifact (MIT license): github.com/kyungmi-lee/energaizer-ispass26-artifact, Zenodo
10.5281/zenodo.18916559. Follow-up: **EnergyLens** (arXiv:2605.14249) — multi-GPU
TensorRT-LLM prefill and decode on 8×A100-SXM, with EnergAIzer as the per-kernel backend.
Read 2026-10-02: the full paper, the artifact appendix, the measurement/fitting code, and
the released measurement database. Notes and an analysis script:
`/shared_data0/adsampat/lit/energaizer/` (`NOTES.md`, `analysis/implied_ebyte2.py`).

## What it is
A per-kernel latency and power **predictor** that needs no simulation or profiling:
- GEMM, softmax, FlashAttention, conv and elementwise kernels get an analytic timeline
  built from tiling, threadblock swizzling and pipelining. The timeline gives DRAM, L2
  and shared-memory traffic and per-module busy time.
- Latency is corrected per phase, `t = λ·t_ideal + ε`.
- Power is `P_dyn = α_DRAM·C_D·V_D²·f_D + Σ α_m·C_m·V²·f`, where `C_m` is fit by
  non-negative least squares to a database measured with NVML.
- End-to-end predictions sum kernels run in sequence (about 1.8 s per prediction).

Scope: one GPU, kernels in sequence, **prefill only** (eager attention), on BERT,
GPT-2, OPT-1.3B, Qwen2-1.5B, ResNet and ViT. **No decode, no serving, no continuous
batching, no optimizer or controller.**

## Measurement protocol (from the artifact code; the paper says only "NVML")
- NVML is polled every 10 ms. The cuBLAS harness uses `GetPowerUsage`; the PyTorch
  harness uses `NVML_FI_DEV_POWER_INSTANT`.
- Each kernel runs back-to-back for **"at least a few seconds"** (~30 s for attention).
  Idle edges are trimmed, **clocks are locked with `nvidia-smi -lgc`**, and the power
  limit is set.
- They sidestep time resolution by measuring only long steady-state loops. There is no
  power-to-timeline alignment and no discussion of NVML averaging, and end-to-end runs
  are reported only as totals.

## Accuracy
- Kernel power: 3.1–3.8% MAPE.
- End-to-end on A100-PCIe / A10: latency 11.0% / 8.8%, power 8.0% / 8.2%.
- SM-clock sweep 510–1410 MHz: 6–9%.
- Forecasting other GPUs from Ampere data: A100-SXM 9.1%, H100 6.7%, **L40S 12.7%**.
  The L40S miss is attributed to GDDR6 not matching their assumed constant pJ/bit.
- Analytic DRAM, L2 and SMEM byte counts agree with Nsight Compute at r ≥ 0.99 (over
  1,200 kernels on A100).
- EnergyLens decode: about 25% latency error and about 13% energy error.

## Energy per byte implied by their released database (derived; never stated in the paper)
Large elementwise kernels (≥1 GB of traffic) behave as a streaming proxy. The figure
below is (P − P_idle) / achieved bandwidth:

| GPU (memory) | SM clock | achieved BW (frac. of peak) | J per byte |
|---|---|---|---|
| A100-PCIe (HBM2) | 510 MHz | 825 GB/s (0.53) | 114 pJ/B |
| A100-PCIe (HBM2) | 705 MHz | 983 GB/s (0.63) | 113 pJ/B |
| A100-PCIe (HBM2) | 900 MHz | 1152 GB/s (0.74) | 113 pJ/B |
| A100-PCIe (HBM2) | 1410 MHz lock, held ~1308 at the cap | 1270 GB/s (0.82) | 136 pJ/B (higher core voltage) |
| A10 (GDDR6) | 900 MHz | 453 GB/s (0.76) | ~150 pJ/B (baseline is tiny-kernel power; true idle unknown) |

These include the kernel's own SM and L2 power, so they are an upper bound on DRAM-only
energy.

## How this bears on our results
- **Supports:** energy per byte is flat while bandwidth changes 1.4× (510→900 MHz), the
  same within-GPU invariance we see. Their L40S failure is attributed to non-constant
  pJ/bit across memory technologies, which matches our finding.
- **Challenges our HBM2e prior.** A100 HBM2 at ~113 pJ/B is close to H200 HBM3e
  (107 pJ/B) and below B200 (125 pJ/B). Our HBM2e prior of ~175 pJ/B came from
  *power-capped* A100 runs and is probably inflated by the cap. Across HBM generations
  energy per byte may be roughly constant (~105–135 pJ/B); the large effect may be
  **HBM vs GDDR**, not HBM2 vs HBM3e.
- **Conflicts on GDDR6.** A10 ~150 pJ/B against our A5000 270–310 pJ/B is a ~2× gap.
  Their figure is approximate (idle unknown) and ours comes from a 100 W-capped part
  measured with bursts. This is unresolved: it is either a GPU difference or one of the
  baselines is wrong.
- **Clock and voltage matter:** at 1410 MHz energy per byte rises 20%, because the
  on-chip share scales with V²f. Our serving runs use default boost clocks, so our
  lumped `e_wbyte` includes a clock-dependent on-chip share. Our A5000 L2 data shows the
  same effect.

## Power roof vs SM clock (`liminal_energy/energaizer_clock_roof.py`, `figs/fig_clock_roof.png`)
Revised 2026-12-01. One power model in EnergAIzer's own form (α·C·V²·f per module), with their
supply-voltage table V(f), fitted once across all clocks, each kernel at its **achieved** clock:
`P − P_idle(f) = P_0·v²·f + e_b·BW + e_f·v²·FLOP/s`, v = V(f)/V(900 MHz).
Data: every large kernel in their tables (GEMMs ≥256 MB, streams ≥256 MB), at the locked 510/705/900
MHz clocks and in the capped default-governor / 1410-lock runs (850–1400 MHz achieved). A capped
kernel's power is a valid reading at its achieved clock; the first version's bias came from mixing
coefficients across clocks, not from the cap.
- **Voltage explains the clock behaviour.** V is flat at 694 mV up to 900 MHz (hence flat e_b, e_f
  there), then rises to 813 mV at 1305 and 894 mV at 1410. v² at 1305 is 1.37×, matching the 1.40×
  rise in the old per-clock e_b. Fit: P_0 = 54 W/GHz at V(900) (49 W at 900 MHz, **127 W at 1410**),
  e_b = 69 pJ/B (the fit gives it no voltage dependence), e_f = 0.58·v² pJ/FLOP.
- **Validation.** Leave one clock group out: 5–10.5% power error (7.0% mean; 9.6% without P_0).
  **Out of sample:** fitted on the uncapped 510–900 MHz runs only, the model predicts the clock the
  governor settles at under 250 W for 582 capped kernels: GEMMs 1215 vs 1172 MHz measured (mean
  |error| 52 MHz), streams 1305 vs 1312 MHz (34 MHz). Variants with an extra constant busy term fit
  the locked data slightly better but predict the capped clocks worse, so the simplest form is used.
- **Where power binds** (power roof / roofline; robust across the three model variants):
  - 1410 MHz: everywhere, even streaming (0.6×). Idle 67 W + P_0 127 W leave **56 W** for bytes and
    FLOPs, which is why nothing holds a 1410 MHz lock under this cap.
  - 1305 MHz: streams fit (1.1×); from I ≈ 10 up power binds, 0.4× at the ridge and beyond.
  - 1110 MHz: ridge 0.7×, big GEMMs 0.85–0.9×. 900 MHz: ridge 0.86–0.97×, big GEMMs fit.
- **The ideal governor** (best clock at each I) loses 1% at I ≤ 10, 3% at 30, 8% at 100, 36% at 300
  and 31% at 1000 against the 1410 MHz roofline. 900 MHz is best at I ≈ 100–300; 1305 MHz for
  decode-like I. The measured default-governor GEMMs sit on this envelope (left panel).
- **What's certain and what isn't.** The total power and the capped clocks are validated. The split
  of the total between P_0 and the per-byte/per-FLOP terms is a fit (the predictors are correlated);
  the capped-clock test checks totals, not the split.
- **The GEMM inputs are low-activity constants, so e_f is a floor.** CUDA_Bench
  (`include/CUDA_Bench/gemm/gemm_cublas_launch_fp.cuh`) fills A and B with ±1.0 by column
  parity and C with 0; with A alternating along k, every output is 0 for even K, and ±1.0 has
  an all-zero mantissa. That is close to the zero-input case. Real-data GEMMs draw more:
  LBNL SC'25 splits A100 FP16 matrix energy into 0.37 pJ/FLOP control + 0.33 datapath (random
  inputs), and Meta's Power Roofline (MICRO 2026) gets 1.70x the throughput at a fixed B200 cap
  with zeros vs random. So with real data e_f is higher, the power roof lower, and the cap binds
  harder at high intensity than drawn here. Our own serving fits use real weights.

## What to adopt
1. **Steady-state streaming proxy (the PI's "blast HBM"):** a ≥1 GB read or copy
   kernel, back-to-back for ≥10 s, at several occupancy levels, logging
   POWER_INSTANT at 10 ms. Compute (P − P_idle)/BW and compare with the serving
   `e_wbyte`. This gives a calibration independent of the 200 ms per-bin smear.
2. **Steady-state compute calibration:** loop fixed-shape decode and prefill GEMMs, fit
   `e_gemm` from the loops, then hold it fixed in the serving fit. This removes the
   smear bias on the compute term without needing faster sampling.
3. **Give the fixed-overhead term its own power coefficient** (their `ε` term), mapped
   to our 1.4–2.2 ms/step host overhead.
4. **Lock clocks for calibration.** This needs root (`nvidia-smi -lgc`), which we do
   not have on our cluster; access on the B200 node is unknown. Without it, record
   clocks and stratify by clock state.

## Positioning
EnergAIzer is the closest analytic-utilization power model, but it targets
kernel-level, offline and prefill workloads. It does not model decode or continuous
batching, does not address NVML sampling artifacts, reports power coefficients in watts
rather than J/byte, and does no control. EnergyLens adds decode on static TensorRT-LLM
batches, at about 13% energy error. **Ours is the serving-level, decode-focused
complement:** coefficients in J/byte and J/FLOP, measured on HBM3e and GDDR6, validated
by counters (DRAM/analytic = 1.004 on B200), and used for recommendation and closed-loop
control. Cite both; watch EnergyLens.
