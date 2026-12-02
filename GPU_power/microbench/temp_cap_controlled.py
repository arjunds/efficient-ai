#!/usr/bin/env python3
"""Controlled test: does die temperature alone push a knife-edge serving workload into the power cap?
(ROOFLINE_ENERGY_PLAN.md §7, step 4 follow-up.)

The observational evidence (Qwen2-7B c=1 uncapped at 47-50 C, capped at 59-65 C) is confounded: the cold
runs are the September ragged_a100 campaign and the hot ones the November A100_prov campaign. Here one
vLLM engine on one card serves the same workload in windows that start either
  cold  idle until the die is within 2 C of the job's baseline (>= --cool_min_s)
  hot   a DRAM stream in this process until the die reaches --t_hot (then it stops)
in ABBA order (cold, hot, hot, cold, ...), so slow drift cancels. Each window serves --window_s of
Qwen2-7B-Instruct, concurrency 1 (one request at a time), alpaca prompts from prompts_alpaca.json,
exactly --output_len tokens (EOS ignored), eager, prefix caching: the A100_prov a100_eager alpaca_c1 config.
NVML at 10 ms throughout (power, SM clock, temperature, throttle reasons) + HBM temperature.
Outputs <out>/samples.csv, mem_temp.csv, windows.json; --analyze writes summary.json, including the in-load
slope dP/dT over uncapped serving samples and the temperature where that line reaches the cap (the onset,
extrapolated when the hot windows never reach it).
--conc N runs N requests per generate() call; with exact output lengths they finish together, so this is a
closed batch of N (prefills aligned), not the staggered closed loop of the validation runs.
--heater gemm pre-heats with an fp16 8192^3 matmul instead of the DRAM stream (needed on the B200, whose die
stayed <= 59 C even under full GEMMs in power_char).
No clock or power-limit change.
  python3 microbench/temp_cap_controlled.py --out microbench/tempcap_A100
  B200 (knife-edge config from logs/B200_prov/graphs: Qwen2.5-32B c64 with graphs, 963 W, cap flag 0% at 49 C
  rising to 49% at 58 C):
  python3 microbench/temp_cap_controlled.py --out microbench/tempcap_B200 --model Qwen/Qwen2.5-32B-Instruct \
      --conc 64 --eager 0 --gpu_mem_util 0.9 --heater gemm --t_hot 62 --heat_max_s 300 --cool_max_s 240
"""
import argparse
import csv
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
COLS = ("t", "energy_mj", "p_inst_w", "p_avg_w", "sm_mhz", "mem_mhz", "temp_c", "reasons")


def run(a):
    import pynvml
    import torch
    import energy_microbench as mb
    from thermal_leakage import MemTemp
    from vllm import LLM
    from engine_compat import make_sampling_params

    os.makedirs(a.out, exist_ok=True)
    pynvml.nvmlInit()
    torch.zeros(1, device="cuda")
    h = mb.Bench._match_handle(None)
    smp = mb.Sampler(h, 0.01).start()
    mt = MemTemp(h).start()
    temp = lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    name = pynvml.nvmlDeviceGetName(h)
    info = dict(gpu=name.decode() if isinstance(name, bytes) else name, host=os.uname().nodename,
                power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3, model=a.model,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        b = pynvml.nvmlDeviceGetPciInfo(h).busId; info["pci_bus_id"] = b.decode() if isinstance(b, bytes) else b
        u = pynvml.nvmlDeviceGetUUID(h); info["uuid"] = u.decode() if isinstance(u, bytes) else u
    except Exception:
        pass
    print("[tempcap]", info, flush=True)
    wins, phases = [], []
    try:
        llm = LLM(model=a.model, dtype="float16", enforce_eager=bool(a.eager), enable_prefix_caching=True,
                  gpu_memory_utilization=a.gpu_mem_util, max_model_len=a.max_model_len, seed=0)
        sp = make_sampling_params(a.output_len, force_exact=True)
        pool = json.load(open(a.prompt_file))
        rng = random.Random(1234)
        for _ in range(5):                                   # warm-up (compile, caches)
            llm.generate([rng.choice(pool)], sp, use_tqdm=False)
        heater = mb._mk_gemm(8192) if a.heater == "gemm" else mb.StreamOp(mb.dram_ws())
        heater.tune(0.03)

        def idle(label, min_s, max_s, done):
            t0 = time.time()
            while True:
                time.sleep(1.0)
                el = time.time() - t0
                if el >= max_s or (el >= min_s and done()):
                    break
            phases.append(dict(phase=label, t0=t0, t1=time.time(), temp1=temp()))

        idle("baseline", a.baseline_s, a.baseline_s, lambda: True)
        T_base = temp()
        print(f"[tempcap] baseline {T_base} C", flush=True)
        order = (["cold", "hot", "hot", "cold"] * ((a.reps + 1) // 2))[:2 * a.reps]
        for i, cond in enumerate(order):
            if cond == "cold":
                idle(f"cool:{i}", a.cool_min_s, a.cool_max_s, lambda: temp() <= T_base + 2)
            else:
                t0 = time.time()
                while temp() < a.t_hot and time.time() - t0 < a.heat_max_s:
                    heater(); torch.cuda.synchronize()
                phases.append(dict(phase=f"heat:{i}", t0=t0, t1=time.time(), temp1=temp()))
            T0 = temp()
            t0 = time.time(); n_req = n_tok = 0
            while time.time() - t0 < a.window_s:
                out = llm.generate([rng.choice(pool) for _ in range(a.conc)], sp, use_tqdm=False)
                n_req += len(out); n_tok += sum(len(o.outputs[0].token_ids) for o in out)
            t1 = time.time()
            wins.append(dict(i=i, cond=cond, t0=t0, t1=t1, T_start=T0, T_end=temp(), requests=n_req, tokens=n_tok))
            print(f"[tempcap] window {i} {cond:<4} T {T0}->{temp()} C  {n_tok / (t1 - t0):.1f} tok/s", flush=True)
    finally:
        smp.stop(); mt.stop()
        with open(os.path.join(a.out, "samples.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(COLS); w.writerows(smp.rows)
        with open(os.path.join(a.out, "mem_temp.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(("t", "gpu_temp_c", "mem_temp_c")); w.writerows(mt.rows)
        json.dump(dict(info=info, windows=wins, phases=phases, args=vars(a)),
                  open(os.path.join(a.out, "windows.json"), "w"), indent=1)


def analyze(d):
    import numpy as np
    W = json.load(open(os.path.join(d, "windows.json")))
    R = list(csv.DictReader(open(os.path.join(d, "samples.csv"))))
    f = lambda k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in R])
    t, pi, pa, clk, T, rs, e = f("t"), f("p_inst_w"), f("p_avg_w"), f("sm_mhz"), f("temp_c"), f("reasons"), f("energy_mj")
    P = np.where(np.isfinite(pi), pi, pa)
    capbit = (np.nan_to_num(rs).astype(int) & 0x4) > 0
    out = []
    for w in W["windows"]:
        m = (t >= w["t0"]) & (t <= w["t1"])
        dur = w["t1"] - w["t0"]
        em = e[m]; E = (em[-1] - em[0]) / 1e3 if np.isfinite(em).all() and len(em) > 1 else float(np.mean(P[m]) * dur)
        out.append(dict(w, P_mean=float(np.mean(P[m])), cap_frac=float(np.mean(capbit[m])), clk_median=float(np.median(clk[m])),
                        clk_mean=float(np.mean(clk[m])), T_median=float(np.median(T[m])), tok_s=w["tokens"] / dur,
                        j_per_token=E / w["tokens"]))
    allm = np.zeros(len(t), bool)
    for w in W["windows"]:
        allm |= (t >= w["t0"]) & (t <= w["t1"])
    dose = []
    for c in np.unique(np.round(T[allm])):
        m = allm & (np.round(T) == c)
        if m.sum() >= 200:
            dose.append(dict(T=float(c), n=int(m.sum()), cap_frac=float(np.mean(capbit[m])), clk=float(np.mean(clk[m])),
                             P=float(np.mean(P[m]))))
    # in-load slope: per-degree bins where the cap flag is set < 5% of the time (above that, the uncapped samples
    # left are the low-power ones, which biases the slope down); onset = where the line reaches the enforced cap
    cap_w = W["info"]["power_limit_w"]
    B = [x for x in dose if x["cap_frac"] < 0.05]
    slope = None
    if len(B) >= 3 and B[-1]["T"] - B[0]["T"] >= 3:
        k, b = np.polyfit([x["T"] for x in B], [x["P"] for x in B], 1, w=np.sqrt([x["n"] for x in B]))
        onset = float((cap_w - b) / k) if k > 0 else None
        beyond = None if onset is None else round(onset - B[-1]["T"], 1)
        slope = dict(w_per_c=float(k), intercept=float(b), n_bins=len(B), T_range=[B[0]["T"], B[-1]["T"]],
                     onset_mean_c=onset, onset_beyond_fit_c=beyond, onset_usable=bool(beyond is not None and beyond <= 10),
                     headroom_w=float(cap_w - max(x["P"] for x in B)), cap_w=cap_w,
                     note="bins with cap_frac < 5%. onset_mean_c is where the fitted line reaches the cap; it is only "
                          "meaningful when onset_usable (within 10 C of the fit range). The static-power curve is convex "
                          "(THERMAL_IDLE.md S10), so a long extrapolation is not just imprecise but biased.")
    # Did the pre-heat survive the window? The design assumes the hot windows stay hot. On a card whose
    # thermal time constant is short relative to window_s, or whose heater is much hotter than the workload,
    # the hot legs relax to the workload's own equilibrium and the contrast collapses (see the B200 run).
    contrast = dict(bins=[], note="T/P by time-into-window for each condition; dT is the surviving separation")
    tau = np.full(len(t), np.nan); condv = np.full(len(t), "", dtype=object)
    for w in W["windows"]:
        m = (t >= w["t0"]) & (t <= w["t1"]); tau[m] = t[m] - w["t0"]; condv[m] = w["cond"]
    # temperature and cap from all samples (a fully capped condition still has a temperature); power from
    # uncapped samples only, so dP is reported only where both conditions have >= 50 of them
    sv = np.isfinite(tau)
    step = max(5.0, W.get("args", {}).get("window_s", 60.0) / 6)
    for lo in np.arange(0, W.get("args", {}).get("window_s", 60.0), step):
        mc = sv & (condv == "cold") & (tau >= lo) & (tau < lo + step)
        mh = sv & (condv == "hot") & (tau >= lo) & (tau < lo + step)
        if mc.sum() < 50 or mh.sum() < 50:
            continue
        uc, uh = mc & ~capbit, mh & ~capbit
        dP = float(P[uh].mean() - P[uc].mean()) if uc.sum() >= 50 and uh.sum() >= 50 else None
        contrast["bins"].append(dict(tau=[float(lo), float(lo + step)], n=[int(mc.sum()), int(mh.sum())],
                                     T_cold=float(T[mc].mean()), T_hot=float(T[mh].mean()),
                                     dT=float(T[mh].mean() - T[mc].mean()),
                                     cap_cold=float(capbit[mc].mean()), cap_hot=float(capbit[mh].mean()),
                                     P_cold=float(P[uc].mean()) if uc.sum() else None,
                                     P_hot=float(P[uh].mean()) if uh.sum() else None, dP=dP))
    for cond in ("cold", "hot"):
        m = sv & (condv == cond)
        if m.sum() > 100:
            contrast[f"dT_dt_{cond}_c_per_min"] = float(np.polyfit(tau[m], T[m], 1)[0] * 60)
    if contrast["bins"]:
        b0, b1 = contrast["bins"][0], contrast["bins"][-1]
        contrast["dT_first_bin"], contrast["dT_last_bin"] = b0["dT"], b1["dT"]
        # pairs estimator through the origin at matched time-into-window: workload phase held fixed
        PB = [x for x in contrast["bins"] if x["dP"] is not None]
        num = sum(sum(x["n"]) * x["dP"] * x["dT"] for x in PB)
        den = sum(sum(x["n"]) * x["dT"] ** 2 for x in PB)
        contrast["dP_dT_pairs_w_per_c"] = float(num / den) if den > 0 else None
    by = {}
    for cond in ("cold", "hot"):
        S = [x for x in out if x["cond"] == cond]
        by[cond] = {k: float(np.mean([x[k] for x in S])) for k in ("T_start", "T_median", "cap_frac", "clk_mean", "P_mean",
                                                                    "tok_s", "j_per_token")}
    json.dump(dict(info=W["info"], windows=out, by_condition=by, dose=dose, slope=slope, contrast=contrast,
                   args=W.get("args", {})),
              open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(f"{'win':>3} {'cond':<5}{'T0':>5}{'Tmed':>6}{'cap%':>6}{'clk':>7}{'P':>7}{'tok/s':>7}{'J/tok':>7}")
    for x in out:
        print(f"{x['i']:3d} {x['cond']:<5}{x['T_start']:5.0f}{x['T_median']:6.1f}{100 * x['cap_frac']:6.0f}{x['clk_mean']:7.0f}"
              f"{x['P_mean']:7.1f}{x['tok_s']:7.1f}{x['j_per_token']:7.2f}")
    for c, v in by.items():
        print(f"mean {c:<5} T0 {v['T_start']:.1f}  cap {100 * v['cap_frac']:.0f}%  clk {v['clk_mean']:.0f}  P {v['P_mean']:.1f} W  "
              f"{v['tok_s']:.1f} tok/s  {v['j_per_token']:.3f} J/tok")
    print("dose-response (serving samples by die temperature):")
    for x in dose:
        print(f"  {x['T']:4.0f} C  n={x['n']:5d}  cap {100 * x['cap_frac']:5.1f}%  clk {x['clk']:6.0f}  P {x['P']:6.1f}")
    if contrast.get("bins"):
        print("thermal contrast (did the pre-heat survive?):")
        for x in contrast["bins"]:
            print(f"  tau {x['tau'][0]:5.0f}-{x['tau'][1]:<5.0f} T cold {x['T_cold']:5.1f} hot {x['T_hot']:5.1f} "
                  f"dT {x['dT']:+5.1f}  cap {100 * x['cap_cold']:3.0f}% -> {100 * x['cap_hot']:3.0f}%  "
                  f"dP {'n/a' if x['dP'] is None else format(x['dP'], '+6.1f')} W")
        print(f"  dT/dt cold {contrast.get('dT_dt_cold_c_per_min', float('nan')):+.1f} C/min, "
              f"hot {contrast.get('dT_dt_hot_c_per_min', float('nan')):+.1f} C/min; "
              f"separation {contrast['dT_first_bin']:+.1f} -> {contrast['dT_last_bin']:+.1f} C")
        if contrast.get("dP_dT_pairs_w_per_c") is not None:
            print(f"  dP/dT at matched time-into-window = {contrast['dP_dT_pairs_w_per_c']:.2f} W/C")
    if slope:
        print(f"in-load slope {slope['w_per_c']:.2f} W/C over {slope['T_range'][0]:.0f}-{slope['T_range'][1]:.0f} C ({slope['n_bins']} bins); "
              f"mean power reaches the {cap_w:.0f} W cap at {slope['onset_mean_c']:.1f} C"
              + ("" if slope["onset_usable"] else f"  <-- NOT USABLE: {slope['onset_beyond_fit_c']:.0f} C beyond the "
                                                  f"fit range, headroom {slope['headroom_w']:.0f} W"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="microbench/tempcap")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2-7B-Instruct")
    ap.add_argument("--prompt_file", default="prompts_alpaca.json")
    ap.add_argument("--output_len", type=int, default=256)
    ap.add_argument("--window_s", type=float, default=60.0)
    ap.add_argument("--reps", type=int, default=4, help="windows per condition")
    ap.add_argument("--t_hot", type=float, default=68.0)
    ap.add_argument("--heat_max_s", type=float, default=300.0)
    ap.add_argument("--cool_min_s", type=float, default=60.0)
    ap.add_argument("--cool_max_s", type=float, default=420.0)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)
    ap.add_argument("--baseline_s", type=float, default=90.0)
    ap.add_argument("--conc", type=int, default=1, help="requests per generate() call (closed batch)")
    ap.add_argument("--heater", choices=("stream", "gemm"), default="stream")
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--eager", type=int, default=1, help="1 = enforce_eager (the A100_prov config); 0 = CUDA graphs. "
                                                         "Eager B200 serving never reaches the 1000 W cap (peak 920 W); "
                                                         "with graphs it does, so the B200 test needs --eager 0")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        run(a)
        analyze(a.out)


if __name__ == "__main__":
    main()
