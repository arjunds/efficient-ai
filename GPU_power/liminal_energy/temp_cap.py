#!/usr/bin/env python3
"""Step 4 of ROOFLINE_ENERGY_PLAN.md: does a temperature-dependent static power improve LIMINAL-E's
zero-shot prediction of WHEN serving is power-capped, and of power/J per token?

For every dense TP1 validation run on A100, A6000 and B200 (validate_v2.load_all()):
  T_run     median die temperature over the run's busy samples (power_trace.csv, 100 ms)
  cap_time  measured fraction of busy samples with the SW power-cap reason bit
  baseline  LIMINAL-E zero-shot as published: P_s = the cold, clocks-up idle constant
  P_s(T)    the same model with P_s = P_s_zs + k (T_run - T_ref) for that run
            k, T_ref: idle cool-downs (A100 0.77, B200 1.15 W/C, THERMAL_IDLE.md §6) and the
            A6000's clocks-up pause curve (0.59 W/C, §11); T_ref = where that curve equals P_s_zs
Scores: capped/uncapped calls against the measured label (p_meas >= 0.93 P_cap, as validate_v2),
power MAPE on measured-uncapped runs, J/token and tok/s MAPE on all.
  python3 liminal_energy/temp_cap.py     (in the container)   -> temp_cap.json, figs/fig_temp_cap.png
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import liminal_e as le          # noqa: E402
import validate_v2 as v2        # noqa: E402

# k (W/C) and the curve's value at a reference temperature, per GPU. d_eb: the per-byte coefficients'
# change once leakage is separated (fixed-k ramp refit, THERMAL_IDLE §5/§8): the zero-shot e_w/e_kv come
# from ramps on hot chips and already contain part of the leakage rise.
CURVE = {"A100-80-PCIe": dict(k=0.77, p_ref=102.515, t_ref=46.18, d_eb=-0.069,
                              src="A100 idle cool-downs (fig_trace_breakdown_temp)"),
         "B200": dict(k=1.15, p_ref=237.822, t_ref=32.63, d_eb=-0.028,
                      src="B200 idle cool-downs (fig_trace_breakdown_temp)"),
         "A6000": dict(k=0.593, p_ref=92.46, t_ref=40.0, d_eb=0.0,
                       src="A6000 clocks-up pause curve (fig_pause.json); no d_eb measured")}
VARIANTS = ("base", "T", "Tc")      # cold P_s; P_s(T); P_s(T) + leakage-corrected e_w, e_kv


def p_s_of_T(gname, T):
    c = CURVE[gname]
    return c["p_ref"] + c["k"] * (T - c["t_ref"])


def run_temp(rd, p_busy):
    f = os.path.join(rd, "power_trace.csv")
    if not os.path.exists(f):
        return None, None
    R = list(csv.DictReader(open(f)))
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "None", "nan") else np.nan
    P = np.array([num(r, "power_w") for r in R]); T = np.array([num(r, "temp_c") for r in R])
    rs = np.array([num(r, "clk_reasons") for r in R])
    busy = P > p_busy
    if busy.sum() < 20:
        return None, None
    Tb = T[busy & np.isfinite(T)]
    rb = rs[busy & np.isfinite(rs)]
    return (float(np.median(Tb)) if len(Tb) else None,
            float(np.mean((rb.astype(int) & 0x4) > 0)) if len(rb) else None)


def main():
    runs = v2.load_all()
    rows = []
    for r in runs:
        gname = r["gpu"]
        if gname not in CURVE or r["tp"] != 1 or v2.rg.is_moe(r["m"]):
            continue
        g = le.gpu(gname)
        z = g.get("zeroshot")
        if not z:
            continue
        T, capt = run_temp(r["key"], z["p_static"] + 20.0)
        if T is None:
            continue
        ps0, ew0, ekv0, cap0 = z["p_static"], z["e_wbyte"], z["e_kvbyte"], g["p_cap"]
        pred, demand = {}, {}

        def both(v):
            pred[v] = v2.predict(r, profile="zeroshot")
            g["p_cap"] = 1e9                               # no cap: the power the step would demand
            demand[v] = v2.predict(r, profile="zeroshot")["power"]
            g["p_cap"] = cap0
        try:
            both("base")
            z["p_static"] = p_s_of_T(gname, T)
            both("T")
            d = 1 + CURVE[gname]["d_eb"]
            z["e_wbyte"], z["e_kvbyte"] = ew0 * d, ekv0 * d
            both("Tc")
        finally:
            z["p_static"], z["e_wbyte"], z["e_kvbyte"], g["p_cap"] = ps0, ew0, ekv0, cap0
        row = dict(gpu=gname, key=r["key"], model=r["model"].split("/")[-1], conc=r["conc"],
                   T=T, cap_time=capt, p_meas=r["p_meas"], j_meas=r["j_meas"], tok_s_meas=r["tok_s_meas"],
                   meas_capped=bool(r["p_meas"] >= 0.93 * g["p_cap"]), p_s_zs=ps0, p_s_T=p_s_of_T(gname, T))
        for v, p in pred.items():
            row.update({f"capped_{v}": bool(p["capped"]), f"p_{v}": p["power"], f"j_{v}": p["j_per_token"],
                        f"tok_{v}": p["tok_s"], f"demand_{v}": demand[v], f"margin_{v}": demand[v] - g["p_cap"]})
        rows.append(row)
    out = {}
    print("columns: cold P_s -> P_s(T) -> P_s(T) with leakage-corrected per-byte energy")
    for gname in CURVE:
        R = [x for x in rows if x["gpu"] == gname]
        if not R:
            continue
        mape = lambda key, mk, sel: float(np.mean([abs(x[key] - x[mk]) / x[mk] for x in sel]) * 100) if sel else None
        unc = [x for x in R if not x["meas_capped"]]
        o = dict(n=len(R), n_meas_capped=sum(x["meas_capped"] for x in R),
                 T_median=float(np.median([x["T"] for x in R])),
                 dPs_median=float(np.median([x["p_s_T"] - x["p_s_zs"] for x in R])), curve=CURVE[gname])
        for v in VARIANTS:
            o[v] = dict(cap_right=sum(x[f"capped_{v}"] == x["meas_capped"] for x in R),
                        p_unc_mape=mape(f"p_{v}", "p_meas", unc), j_mape=mape(f"j_{v}", "j_meas", R),
                        tok_mape=mape(f"tok_{v}", "tok_s_meas", R))
        o["fixed"] = [x["key"] for x in R if x["capped_base"] != x["meas_capped"] and x["capped_Tc"] == x["meas_capped"]]
        o["broken"] = [x["key"] for x in R if x["capped_base"] == x["meas_capped"] and x["capped_Tc"] != x["meas_capped"]]
        out[gname] = o
        f = lambda v: "n/a" if v is None else f"{v:.1f}"
        print(f"\n{gname}: n={o['n']} ({o['n_meas_capped']} measured capped), serving T median {o['T_median']:.0f} C, "
              f"P_s {o['dPs_median']:+.1f} W vs cold")
        for lab, key in (("cap calls right", "cap_right"), ("uncapped power MAPE %", "p_unc_mape"),
                         ("J/token MAPE %", "j_mape"), ("tok/s MAPE %", "tok_mape")):
            print(f"  {lab:<22}" + "  ->  ".join(f(o[v][key]) if key != "cap_right" else str(o[v][key]) for v in VARIANTS))
        print(f"  cap calls fixed {len(o['fixed'])}, broken {len(o['broken'])} (cold -> P_s(T)+corrected e_b)")
        # continuous test: does the predicted demand margin rank the measured time-at-cap?
        S = [x for x in R if x["cap_time"] is not None]
        if len(S) > 5 and len({round(x["cap_time"], 3) for x in S}) > 2:
            from scipy.stats import spearmanr
            for v in VARIANTS:
                rho = spearmanr([x[f"margin_{v}"] for x in S], [x["cap_time"] for x in S]).correlation
                edge = [x for x in S if abs(x["margin_base"]) <= 15]
                rho_e = (spearmanr([x[f"margin_{v}"] for x in edge], [x["cap_time"] for x in edge]).correlation
                         if len(edge) > 5 else None)
                o[v].update(spearman_margin_vs_cap_time=float(rho), n_edge=len(edge),
                            spearman_edge=None if rho_e is None else float(rho_e))
            print("  Spearman(demand - cap, measured time at cap): all " +
                  "  ->  ".join(f"{o[v]['spearman_margin_vs_cap_time']:.2f}" for v in VARIANTS) +
                  f";  within ±15 W of the cap (n={o['base']['n_edge']}): " +
                  "  ->  ".join("n/a" if o[v]["spearman_edge"] is None else f"{o[v]['spearman_edge']:.2f}" for v in VARIANTS))
    json.dump(dict(summary=out, runs=rows), open(os.path.join(HERE, "temp_cap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
