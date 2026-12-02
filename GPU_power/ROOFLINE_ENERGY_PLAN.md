# Energy rooflines: what our characterization explains, and what is new (2026-12-01)

Three questions, the evidence we already have for each, and the next steps that follow.
Figures: `liminal_energy/figs/fig_ridge_gap.png` (new), `liminal_energy/figs/fig_clock_roof.png`,
`talk_figs/fig_pause.png`. Numbers: `liminal_energy/energaizer_ridge_gap.json`,
`liminal_energy/energaizer_clock_roof.json`, `THERMAL_IDLE.md` §6–§12.

## 1. Why EnergAIzer's GEMMs fall short of the roofline at the ridge

`liminal_energy/energaizer_ridge_gap.py`, bf16 tensor-core GEMMs from their clock-locked A100-PCIe
40 GB database, restricted to footprints ≥256 MB (the tables are "noflush", so smaller GEMMs sit
partly in the 40 MB L2 and their nominal intensity is wrong).

1. **The dip is mostly not power.** At 0.9–1.2× the ridge intensity, GEMMs reach **0.76, 0.80, 0.79**
   of the roofline at 510, 705 and 900 MHz. At 510 MHz they draw **150 W of a 250 W cap**. Away from
   the ridge they reach 0.9–1.0. This is roofline rounding: at the ridge, memory time equals compute
   time, so any time the two don't overlap costs the most (worst case 0.5). Fitting
   t = max(t_mem, t_comp) + (1 − ρ)·min(t_mem, t_comp) gives an overlap of **ρ ≈ 0.7** at the ridge.
   Including the L2-resident GEMMs the dip looks deeper (0.61), because their intensity is mislabelled.
2. **The additive power model over-predicts power near the ridge.** Dynamic power measured on the same
   GEMMs is **0.82–0.92** of e_b·BW + e_f·FLOP/s between 0.3× and 1.2× the ridge, and additive only at
   the extremes (which is where e_b and e_f were fitted). A shared "busy" term fitted jointly with them,
   P − P_idle(f) = P_0(f) + e_b·BW + e_f·FLOP/s, removes it (0.97–1.04):
   **P_0 = 45, 56, 72 W** at 510, 705, 900 MHz. With P_0 separated, e_b drops to 46–58 pJ/B and e_f to
   ~0.50 pJ/FLOP. So a power roof drawn from additive coefficients is pessimistic at the ridge: it
   counts the shared power twice, and real kernels there run at ~80% of the roofline and draw less still.
   That is the gap between the power headroom and the achieved roofline.
3. **Power does bind at full clock, through the clock.** The default governor's GEMMs sit at 240–248 W
   (the cap controller holds 1–4% under 250 W). The clock falls from ~1225 MHz at low intensity to
   ~1040 MHz near the ridge. Their ridge bin reads **0.56** even against the roofline at their own
   achieved clock (n = 14). One possible cause is the clock oscillating within a kernel, which a
   per-kernel average clock hides. **Open.**
4. **Superseded by step 1 (§7): there is no large fixed busy power.** The EnergAIzer fit assigns
   P_0 = 127 W at 1410 MHz, but on our A100 keeping all 108 SMs busy with near-zero work costs ~10 W,
   and FMA and tensor-core power are proportional to work with ~0 intercept. For compute-bound kernels
   FLOP/s scales with clock, so a V²·f constant and V²·FLOP/s can't be told apart in their data; the
   fit's "P_0" is work-proportional energy that the BW/FLOP features miss. What the fit validates (the
   total, and the capped clocks to 34–52 MHz) still holds; the split does not.

**Caveats.**
- Their GEMM inputs are ±1 constants (`LIT_ENERGAIZER.md`), so e_f is a low-activity floor.
- The bandwidth roof comes from read+write elementwise kernels. Read-dominant GEMMs exceed it (1.05–1.1
  at low intensity).
- The split between P_0 and e_b/e_f is a fit choice, because the predictors are correlated. Pinning it
  needs a kernel family that varies busy-ness at fixed BW and FLOP/s.

## 2. Is it thermal? No: temperature acts through the power budget

- **No thermal throttling anywhere.** Across 15 thermal runs on four GPU types (A100, A6000, B200, up
  to 73 °C), there were zero samples with the SW-thermal, HW-thermal or HW-slowdown reason bits. The
  only limiter seen is the SW power cap (0x4).
- **Leakage eats the cap.** Static power rises 0.7–1.6 W/°C, and the slope steepens with temperature.
  At the median serving temperature it is **+14 W (A100) and +18 W (B200)** over cold idle. That puts the
  power roof at serving temperature ~12% lower on the A100 and ~4% lower on the B200 (§6).
- **At the cap, the clock is shed as the die heats,** by 2–6 MHz per °C (`fig_thermal_time`).
- **Static under load is measurable, not a convention.** In 1 s load pauses below the cap, zero-activity
  power equals the idle curve at the same die temperature: A100 +0.1 W, B200 −0.7 W median. It has no
  dependence on bandwidth or HBM temperature (§11, §12; `fig_pause`).
- **The per-byte energy has a temperature coefficient**, ~+0.17%/°C on the B200 (§12).

So the cap binds earlier when the chip is hot, but no thermal limit binds. EnergAIzer's database has no
temperature column, so it cannot see this.

## 3. What our characterization refines in EnergAIzer

| EnergAIzer assumption | Our evidence | Consequence | Test |
|---|---|---|---|
| Idle is "largely independent of the workload", measured once per clock | P_s(T, f): +14–18 W at serving temperature, validated under load by the pauses | The fitted dynamic coefficients absorb k·ΔT. Error should grow with run length and differ with cooling, which may feed the cross-GPU forecast error (L40S 12.7%). | Refit our kernels with and without P_s(T) and compare held-out error |
| Activity α = module utilization | Their GEMMs use ±1 inputs; Meta: 1.70× throughput at a fixed cap with zeros vs random; LBNL: datapath ≈ half the FP16 matrix energy | C_tensor is calibrated at low switching activity, so real-weight GEMMs draw more | Same GEMM shape with random / ±1 / zero inputs on our A100 and B200 (no clock changes needed) |
| Frequency is an input | Under the cap, frequency is an output of power demand and temperature (2–6 MHz/°C) | Capped predictions need the measured clock; the model can't say when or how far the clock drops | Predict the capped clock from P_cap − P_s(T) − P_0(f) and compare with our traces |
| Kernels in sequence, prefill only | We model decode and continuous-batching serving | Out of their scope; complementary, not a refutation | n/a |

We are not claiming EnergAIzer is wrong: their kernel MAPE is 3–4%. The claim is that idle-as-a-constant,
low-activity calibration and frequency-as-input are the three places where serving-scale, hot, capped
operation will diverge. Each has a test.

## 4. Prior energy and power rooflines, and where we differ
Verified 2026-11-20; see the citation check in the session notes.

| Work | What it does | Temperature | Clock / cap | LLM serving |
|---|---|---|---|---|
| Choi, Vuduc et al. IPDPS'13; IPDPS'14; Choi thesis '15 | Energy roofline; 2014 adds a power cap: T = max(Wτ_f, Qτ_m, (Wε_f + Qε_m)/Δπ), with a flat power band around the balance point | no | cap yes; DVFS separate | no |
| LBNL SC'25 (Antepara, Williams et al.) | P = min(TDP, P_const + Σ e_i·perf_i) over L1/L2/HBM/FPU; zero vs random inputs separate control from datapath; power plateau near balance | no | default DVFS, no sweep | GPT-NeoX training only |
| Frontier, arXiv 2408.01552 (preprint) | Empirical sweep of AI × frequency lock × cap on MI250X, FP64 vector kernel | no | yes | no |
| Meta "Power Roofline", MICRO'26 | ops/J axis, T ≤ min(T_peak, P_cap·EE); data-dependent GEMM power; decode attention power-bound on B200/GB200 | no | caps | decode attention kernels |
| Ma et al., PPAM'26 | H200 decode is rarely power-bound; caps are inert unless large batch × long generation | no | caps vs clock locks | yes (eager-mode vLLM) |
| EnergAIzer, ISPASS'26 | Per-kernel power predictor, α·C·V²f per module, idle per clock | no | clock as input | prefill kernels |
| DVFS for serving: DynamoLLM, throttLL'eM (HPCA'25), POLCA/ASPLOS'24, Splitwise, GreenLLM, VoltanaLLM, BiScale | Energy-saving frequency control and placement | no | yes | yes |
| **Ours (LIMINAL-E)** | Interpretable roofline with e_b, e_f, P_0 and P_s(T) per GPU; 4 generations | **yes, measured under load** | cap, measured clock | **decode/serving traces** |

## 5. Candidate novel contributions, ranked with honest odds

1. **Predicting when serving becomes power-bound, across GPU generations, from an interpretable model.**
   The literature search found no analytic model of when decode or prefill becomes power-bound as a
   function of intensity on datacenter GPUs. The closest are Meta (empirical, Blackwell only) and
   Ma et al. (empirical, H200). We already have the observation: A100 serving is at the cap 80–93% of
   busy time, B200 4.5%, H200's roof above its bandwidth roof. **Needs:** a held-out prediction (predict
   a new GPU or config before measuring it). Highest value.
2. **A temperature-dependent power roof.** No energy or power roofline models temperature. We measure
   static power under load directly and show the roof moving ~12% on the A100 at serving temperature.
   Leakage vs temperature on its own is old (CPU thermal modelling), so the claim must be the roofline
   consequence, on serving, across cards. Moderate–high.
3. **Decomposing the ridge gap:** overlap (performance) vs shared busy power (power model) vs cap
   (clock). Rounding near balance is known (Choi's flat band, LBNL's plateau). Active-SM and constant
   power terms exist in older GPU power models (e.g. Hong & Kim 2010). New is quantifying the P_0
   double count across clocks and its share of the budget at full clock. Moderate.
4. **The pause method** for static power under load. A small methods contribution that underpins (2).

**Not novel on its own:** the power roofline idea (Choi 2014, Meta 2026), or an energy-optimal decode
clock (DynamoLLM, throttLL'eM, GreenLLM, VoltanaLLM).

## 6. Next steps, in order

All of these run on our own cards without changing clocks or power limits.

1. **Pin P_0 on our hardware with an occupancy sweep.** Vary the number of active SMs at fixed
   per-SM work for a streaming kernel and a GEMM, on the A100 and B200, logging power, clock and
   temperature at 10 ms. This separates busy power from per-byte and per-FLOP energy, gives P_0 at the
   default (full) clock, and tests the split behind §1.4: the EnergAIzer fit says P_0 is 127 W of the
   A100-PCIe's 250 W at 1410 MHz, but only the total is validated.
2. **Measure GEMM data dependence.** Run the same shapes with random, ±1 and zero inputs. This bounds
   how far e_f moves with activity and how much the EnergAIzer-based roof understates power.
3. **Sweep GEMMs across the ridge on our cards,** with power, clock and temperature at 10 ms. Reproduce
   the 0.8 dip, and check whether the capped ridge loss (0.56) is clock oscillation within a kernel.
4. **Make the power roof temperature-aware and validate it on serving.** Put P_s(T) and P_0 into
   LIMINAL-E's roof, predict the fraction of busy time at the cap for each GPU's traces (A100, A6000,
   B200, H200), and compare with measurement. Then make one held-out prediction before running it.
5. **Write the positioning section** from §4–§5, citing Choi 2014 for the cap model (Meta's paper
   misses it) and Ma et al. as the closest serving neighbour.

Not planned: locked-clock experiments on the shared cluster (not allowed), and frequency-control
policies (crowded; see §4).

## 7. Results of steps 1–4 (2026-12-01)
Runs: `microbench/powerchar_A100/` (A100 80GB PCIe, 300 W, PCI 81:00.0) and
`microbench/powerchar_A6000/` (RTX A6000, 300 W, PCI 61:00.0), `microbench/power_char.py`; figure
`talk_figs/fig_powerchar.png`; A5000 smoke `microbench/powerchar_A5000_smoke/`. Every level is read
against its own 1 s pause, so dynamic = loaded − static at that temperature.

**Step 1: no fixed busy cost; power is proportional to work.** Uncapped levels at full clock:

| | A100 (1410 MHz) | A6000 |
|---|---|---|
| one-warp FMA chain, per program | 0.093 W, intercept +0.2 W | 0.199 W, −0.1 W |
| saturated FP32 FMA, per SM | 0.71 W, +0.6 W | 2.09 W, +0.3 W |
| tensor cores on chip (random fp16) | 1.22 pJ/FLOP, −3 W | 2.17 pJ/FLOP, −2 W |
| DRAM stream | 123 pJ/B, **+9.6 W** | 185 pJ/B, **+32 W** |

The only intercept is the memory system switching on (HBM ~10 W, GDDR6 ~32 W, cf. LIMINAL-E's A6000
P_0 of 80 W). §1.4's busy-power hypothesis is rejected; §1.2's sub-additivity near the ridge is then
shared *work* (L2, SMEM, issue) counted in both e_b and e_f, not a shared idle-busy cost.

**Step 2: input data sets tensor-core energy.** Dynamic pJ/FLOP, fp16 GEMM 8192³ (A100 / A6000):
random normal 0.83 / 1.37; half zeros 0.78 / (1.56, pause outlier); random ±1 0.56 / 0.92;
**EnergAIzer's ±1 pattern 0.42 / 0.68**; zeros 0.35 / 0.56. Tensor loop on chip: random 0.80 / 1.13,
zeros 0.22 / 0.13. So EnergAIzer's database understates real-data e_f by **~2×** (more at equal clock:
random-normal runs capped at a lower clock and voltage). At a fixed cap (A5000, 100 W) the same inputs
give 1.70× the throughput of random data, as Meta reports on B200.
Open: low-activity GEMMs on the A100 sit at ~1200 MHz with the power-cap flag set while drawing 200–260 W
(clock std 58–167 MHz at 10 ms); something other than average board power limits them.

**Step 3: on the A100 (300 W) every full-occupancy GEMM is power-capped**, including GEMV (M = 1:
1.55 TB/s at 1245 MHz). From I ≈ 100 the cap holds the clock at 1035–1065 MHz and throughput sits on the
compute roof at that clock (218 TF/s at I ≈ 2700). Real-data GEMMs show no clock oscillation at 10 ms
(std ≤ 14 MHz), so oscillation does not explain EnergAIzer's 0.56 capped-ridge bin. The A6000 is the same:
everything from GEMV to 8192³ is at 300 W.

**Step 4: temperature changes the regime, not the totals** (`liminal_energy/temp_cap.py`, `temp_cap.json`).
With leakage-consistent coefficients (P_s(T) plus the fixed-k per-byte correction) J/token is unchanged
(B200 3.6 → 3.5% error) and A100 cap calls barely move (102 → 104 of 123). The misclassified A100 runs are
knife-edge (predicted 287–300 W vs 300 W) and temperature sorts them: Qwen2-7B c=1 is uncapped at
47–50 °C and capped at 59–65 °C. Near the cap the demand margin ranks measured time-at-cap better with
temperature (Spearman 0.34 → 0.47, n = 19); on the A6000 it does not (0.35 → 0.05).

**Next:** ~~B200 run of `power_char.py` (from the B200 session)~~ — done, **§8**; ~~a controlled cold vs
pre-heated serving run of one knife-edge config on the A100~~ — done, **§9**; refit LIMINAL-E's e_g with
random-data tensor energy and check capped J/token.

## 8. Steps 1–3 on the B200 (2026-12-01)
Run: `microbench/powerchar_B200/` (B200, 1000 W, 148 SMs, node dgx005 PCI C3:00.0, job 11456790),
launcher `microbench/b200_powerchar.sbatch` (it runs a `--quick` smoke first and only starts the
full sweep if that exits 0, since these Triton kernels had never run on an sm_100 part and the queue
wait is hours; the smoke's output is not kept, the full run supersedes it). Same script
and protocol as §7, every level read against its own 1 s pause. Fits use only levels that are
uncapped (NVML throttle flag 0%) **at full clock** — that filter reproduces §7's published A100 and
A6000 numbers exactly, which is the check that the two sessions are measuring the same thing.

**Step 1: no fixed busy cost here either, and the intercept is not an HBM/GDDR split.**

| uncapped, full clock | A100 (1410 MHz) | A6000 (1800) | B200 (1965) |
|---|---|---|---|
| one-warp FMA chain, per program | 0.093 W, +0.2 W | 0.199 W, −0.1 W | **0.107 W, +2.5 W** |
| saturated FP32 FMA, per SM | 0.71 W, +0.6 W | 2.09 W, +0.3 W | **1.14 W, +0.4 W** |
| tensor cores on chip (random fp16) | 1.22 pJ/FLOP, −3 W | 2.17 pJ/FLOP, −2 W | **0.68 pJ/FLOP, −36 W** |
| DRAM stream | 123 pJ/B, +9.6 W | 185 pJ/B, +32 W | **125 pJ/B, +33 W** |

- §1.4's busy-power hypothesis is rejected on a third card and at 3.3× the power budget: the compute
  intercepts are +0.4 W and +2.5 W on a 1000 W part.
- **§7's reading of the intercept as "HBM ~10 W, GDDR6 ~32 W" does not survive the B200.** Its HBM3e
  intercept is **+33 W** — as large as the A6000's GDDR6 and 3.5× the A100's HBM2e. The intercept
  tracks how much memory system is switching on, not whether it is HBM or GDDR.
- **Per-byte energy is the same on the B200 as on the A100** (125 vs 123 pJ/B) despite HBM3e and 3.4×
  the bandwidth. The generational gain is in the tensor cores instead: 0.68 vs 1.22 pJ/FLOP.
- Caveat: the B200 `mma` fit has only 3 uncapped points and a −36 W intercept, so that pJ/FLOP is a
  high-utilization slope and should not be extrapolated down to low occupancy.

**Step 2: EnergAIzer's inputs understate tensor energy by 1.85×, and Meta's 1.70× replicates at 1.60×.**

| fp16 GEMM 8192³ | TF/s | dynamic W | pJ/FLOP | clock | capped |
|---|---|---|---|---|---|
| random normal | 1316 | 739 | **0.562** | 1170 | yes |
| half zeros | 1462 | 749 | 0.512 | 1312 | yes |
| random ±1 | 1866 | 746 | 0.400 | 1755 | yes |
| **EnergAIzer ±1 pattern** | 2110 | 639 | **0.303** | **1965** | **no** |
| all zeros | 2110 | 597 | 0.283 | 1965 | no |

- EnergAIzer's pattern understates real-data e_f by **1.85×**, against 1.98× on the A100. The
  factor of two is a property of their database, not of one card.
- At the cap, low-activity inputs deliver **1.60× the throughput** of random data. Meta reports 1.70×
  on a B200; this is that measurement on ours.
- **The sharpest form of the problem is a regime error, not a magnitude error.** With EnergAIzer's
  inputs this GEMM runs **uncapped at 1965 MHz**; with real data the same shape is **capped at
  1170 MHz**, a 1.68× clock difference. A roof calibrated on their database puts the workload on the
  wrong side of the cap, so the error is not a constant bias that a scale factor can absorb.
- On-chip tensor loop: random 0.45 pJ/FLOP vs zeros 0.16, a 2.9× spread (A100 3.6×).

**Step 3: 1000 W does not escape the cap, but the boundary is finally visible.**

- **Uncapped:** only the smallest square GEMM (n = 128, I ≈ 43) and the two skinniest (M = 1 and 4).
  Every other GEMM sits at 980–995 W with the throttle flag at 100%.
- Under the cap the clock falls monotonically with intensity: **1792 → 1170 MHz** across the square
  sweep (n = 256…8192), **1867 → 1162 MHz** across the skinny one (M = 16…256).
- A pure DRAM stream at full bandwidth also caps (7338 GB/s, 999 W, 1605 MHz), and so does the
  on-chip tensor loop at full occupancy (1492 MHz). The cap binds for memory-bound *and*
  compute-bound work.
- **No clock oscillation:** std ≤ 17 MHz at 10 ms on every capped GEMM, matching the A100's ≤ 14 MHz.
  Oscillation within a kernel still does not explain EnergAIzer's 0.56 capped-ridge bin.

So §7's A100 result generalizes rather than being a small-card artifact: cap-limited operation is the
normal case for dense GEMMs on every card we have. What is new on the B200 is that it sits *at* the
boundary, where input activity alone decides whether a kernel is capped — which is precisely the
regime a low-activity database gets wrong.

**This does not contradict §5's "B200 serving is at the cap only 4.5% of busy time."** Dense
8192³ GEMMs are not what serving runs. The gap between ~100% of dense GEMMs capped and 4.5% of
serving busy time capped is itself the measurement: B200 serving is far below its roof, and the
headroom is real rather than an artifact of how we calibrated the roof.

Figure: `talk_figs/fig_powerchar.png` panels (a) and (b) now carry a B200 series. Panel (c) is still
A100-only; the B200 ridge sweep deserves the same panel, since its uncapped points (n = 128, M = 1, 4)
give the clock-vs-intensity curve an anchor the A100 never had.

**Next:** panel (c) for the B200; refit LIMINAL-E's e_g with random-data tensor energy and recheck
capped J/token. (The cold vs pre-heated A100 serving run is §9.)

## 9. Step 4, controlled: temperature causes the cap, but for decode the cost is tiny (2026-12-01)

`microbench/temp_cap_controlled.py`, `microbench/tempcap_A100/`, `talk_figs/fig_tempcap.png`. The observational
contrast above is confounded (cold runs: Sept `ragged_a100`; hot runs: Nov `A100_prov`). Here one vLLM engine on
one A100 80GB PCIe (300 W, UUID GPU-b40a2d07) serves Qwen2-7B-Instruct, concurrency 1, eager, alpaca, 256 output
tokens, in 60 s windows that start cold (idle to baseline, 50–52 °C) or pre-heated (DRAM stream to 68 °C), ABBA ×2.
- Cold windows: cap flag set 34–50% of the time (mean 45%), clock 1403 MHz. Hot windows: **100%**, 1385 MHz.
- Dose-response for this fixed workload: never capped up to 59 °C; 9% at 61 °C, 51% at 64, 97% at 67, 100% from 68.
- Below the cap power rises **1.8 W/°C** (n-weighted fit over the 54–60 °C bins, where the cap flag is set <5% of the
  time; the 286 → 298 W endpoints alone give 2.1): leakage (0.77 W/°C) plus the per-byte energy's temperature
  coefficient (THERMAL_IDLE.md §8, §12). On that line mean power reaches 300 W at **60.8 °C**, where the cap engages.
  (Fitting all uncapped samples instead gives 1.34 W/°C: above 60 °C the samples left uncapped are the low-power ones.)
- **The cost is small for memory-bound decode:** clock −1.3%, tok/s 83.5 → 83.3 (−0.2%), J/token +0.3%. "Capped"
  here means a 20–25 MHz clock trim, not a slowdown; the regime label overstates the effect for decode.
- For the model: predicting time at the cap needs the **in-load** temperature slope (static + per-byte), not the idle
  one; with it, the onset is predicted to within ~1 °C.

**Next:** ~~the same controlled test on the B200~~ — run, **§10**: the design does not transfer and the result is
a null; refit LIMINAL-E's e_g with random-data tensor energy.

**B200 recipe.** **Superseded 2026-12-02 by §10** — the 72B is no longer stageable, and "never capped" below is an
eager-mode artifact: the same model and concurrency with CUDA graphs is capped 64.8% of the time. Kept for the record.
No dense TP1 B200 serving run is ever capped; the closest is Qwen2-72B c16 (alpaca/sharegpt):
mean 907 W, p99 920 W at 47 °C. The B200 die stayed ≤ 59 °C even under full GEMMs (power_char), so a DRAM
stream cannot pre-heat it far: use the GEMM heater and a reachable target. The hot windows probably will not reach
the cap; the result is then the B200's in-load slope and the extrapolated onset temperature (summary.json `slope`),
i.e. how far the B200's cooling keeps serving from the cap.
```
TEMPCAP_ARGS="--model Qwen/Qwen2-72B-Instruct --conc 16 --gpu_mem_util 0.9 --heater gemm --t_hot 58 --heat_max_s 600" \
  GPU_TAG=B200 bash runai/tempcap_job.sh
```
`--conc 16` is a closed batch of 16 (prefills aligned), not the validation runs' staggered closed loop. If 58 °C is not
reached in 600 s the window starts at whatever temperature the heater got to (recorded in windows.json phases).
About 8 windows × (60 s + up to 10 min heat/cool) ≈ 1–1.5 h plus model load.

## 10. Step 4 on the B200: the controlled design does not transfer (2026-12-02)

`microbench/b200_tempcap.sbatch` (job 11520168, dgx019, 16:46), `microbench/tempcap_B200/`,
`talk_figs/fig_tempcap_B200.png`. Qwen2.5-32B-Instruct, concurrency 64, **CUDA graphs**, alpaca, 256 output
tokens, 60 s windows, ABBA ×2; cold = idle to baseline (43 °C), hot = fp16 8192³ GEMM heater to 62 °C.

**Two corrections to §9's recipe before it could run.**
1. Qwen2-72B is not stageable: `b200_large.sbatch` deletes it from the shared cache by design (its header says
   to) and `/vast/projects` has 42 GB free against its 145 GB.
2. *"No dense TP1 B200 serving run is ever capped … peak 920 W at 47 °C"* is an **eager-mode artifact**. That
   reading comes from `logs/B200_large`, which runs `enforce_eager=True`. The same model at the same
   concurrency with CUDA graphs (`logs/B200_prov/tp1ref`) draws 986 W mean / 999 W peak with the SW power-cap
   flag set **64.8%** of the time, sorted by die temperature inside that one 50 s run: 0% at 44 °C, 52.9% at 47,
   72.2% at 51, 89.8% at 52. Eager is the handicap, not B200 cooling — eager 7B c64 draws 576 W.
   `temp_cap_controlled.py` gained `--eager` (default 1, so the A100 run of §9 is unchanged).

**Result: a null, and an uninformative one.** cap flag 1% cold vs 2% hot, clock 1964 → 1962 MHz, 2040 → 2042
tok/s, 0.315 → 0.318 J/token. Neither condition came near the cap. Two independent reasons, both structural.

**Reason 1 — the workload landed at 641 W, not the 963 W the same config shows observationally.** The reference
run (`logs/B200_prov/graphs/Qwen2.5-32B-Instruct/alpaca_c64`) uses `input_len 512` under a continuously-batched
closed loop; this script issues a closed batch of 64 *raw* alpaca prompts per `generate()` call, so the prefills
align into one burst and the rest of the window is pure decode. **B200 serving power near the cap is driven by
prefill/decode mixing, not by decode.** Sustained power here is p50 644 W, p99 725 W — **275 W of headroom at
p99**. Same story as §8: dense GEMM work caps, memory-bound decode does not.

**Reason 2 — the pre-heat does not survive the window.** New `contrast` block in `summary.json`, panel (c) of the
figure. The hot legs sit flat at 55.8 °C (**+0.1 °C/min**) — already at the workload's equilibrium — while the cold
legs climb 50.4 → 55.0 °C (**+4.8 °C/min**). The 20 °C separation at window start is +5.3 °C over the first 10 s
and **+0.8 °C over the last**. Both causes are structural: the B200's thermal time constant is short (it sheds
~17 °C in the first minute of idle, THERMAL_IDLE.md §12 data), and the GEMM heater runs at ~1000 W against a
641 W workload, so a "pre-heated" card *cools* while it serves. The A100 escaped both — its config ran at
286–298 W against a 300 W cap, i.e. at nearly the heater's own power, so its hot windows held 68 °C throughout.

> **Design rule.** The cold/hot design is only valid when the heater's steady-state temperature is close to the
> workload's own. Otherwise the pre-heat is a transient and the two conditions measure the same equilibrium
> twice. Check `contrast.dT_last_bin` before interpreting any future run; `--analyze` on `tempcap_A100/` adds
> the block retrospectively.

**What the cap flag did do.** It fired in all 8 windows — 727 of 47,506 serving samples — at a mean *sustained*
644 W but a max *instantaneous* 1346 W: these are prefill spikes clipped within the 10 ms NVML window, not
sustained capping. Hot windows hold 403 of them against 324 cold (per window 121/89/103/90 vs 70/84/87/83), so
temperature raises the spike-clipping rate by about a quarter. With 275 W of headroom at p99 there is still no
knife-edge to tip, which is consistent with §5's "B200 serving at the cap only 4.5% of busy time".

**The in-load slope is not identified by this run.** Estimates span **3.0–5.1 W/°C**: 3.04 from the matched-time
pairs estimator (the §7/§8 method, workload phase held fixed), 3.36 from the binned fit the script reports, 4.71
naive, 5.10 fitted jointly with time-into-window. R² = 0.031, and within a single 1 °C bin power has σ ≈ 40 W
against a ~2 °C contrast. Only the pairs value has the time confound removed (within a cold leg corr(T, τ) =
+0.88), and 3.0 W/°C sits where the A100's 1.8 W/°C lands when scaled by the two cards' idle k (1.64 vs 0.77) —
so treat it as plausible, not measured.

**Guard added.** `slope.onset_mean_c` reported **160.7 °C** here: a 105 °C extrapolation past the fit range and
above the card's shutdown temperature. The static-power curve is convex (THERMAL_IDLE.md §10), so a long
extrapolation is biased, not merely imprecise. `slope` now carries `onset_beyond_fit_c`, `onset_usable` and
`headroom_w`; the console line flags an unusable onset and the figure prints the headroom instead of drawing an
onset line. (Unrelated, for whoever owns the figure: panel (a) is a dual-axis plot — cap% and SM clock on one
frame — which invites reading a crossing that has no meaning. Two panels, or clock as a colour, would be safer.)

**Retro-check of §9 (A100) with the same contrast block** (2026-12-02; the block now takes temperature and cap
from all samples and power from uncapped ones only, since the A100's hot legs are 100% capped and had no bins
before). The A100 result **survives at matched time-into-window**: in the first 10 s, cold 56.3 °C / 0% capped vs
hot 68.2 °C / 100%. But its pre-heat is also not a held condition: the hot legs sit at 68.2–68.5 °C (+0.3 °C/min),
which is this workload's own equilibrium, and the cold legs climb 56 → 66.5 °C (+11.8 °C/min), cap 0 → 93%, so
the separation is +11.9 → +2.0 °C. "Cold" is a warm-up transient, not a second steady state.

**What that means for the validation labels.** On both cards the near-cap workload's steady state is capped
(A100 Qwen2-7B c1 at 68 °C: 100%), and "uncapped" is what a short benchmark sees while the die warms. The B200
CUDA-graphs reference `logs/B200_prov/tp1ref/Qwen2-72B-Instruct/alpaca_c16` shows it inside one run: cap 23% in
the first 10 s (45.5 °C), 54%, 67%, 91%, 89% by 40–50 s (52 °C). So a 50–60 s window's capped/uncapped label
partly records where the die started. LIMINAL-E's cap calls should be scored against steady state, or with
the starting temperature as an input.

**Next:** a causal B200 test needs the workload sitting near 1000 W, which means prefill volume — `input_len 512`
under a continuously-batched loop (the provisioning sweep's load model) instead of this script's aligned closed
batch — plus a heater that *holds* the die above the workload's equilibrium rather than getting there first, and
shorter windows (5–10 s) so more of the pre-heat survives. Also open: refit LIMINAL-E's e_g with random-data
tensor energy and recheck capped J/token; panel (c) for the B200 ridge sweep (§8).
