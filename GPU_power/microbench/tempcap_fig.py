#!/usr/bin/env python3
"""talk_figs/fig_tempcap.png from microbench/tempcap_A100/summary.json (temp_cap_controlled.py):
(a) one fixed serving workload, cap-flag fraction and SM clock vs die temperature;
(b) cold-start vs pre-heated windows;
(c) when summary.json has a `contrast` block: whether the pre-heat survived the window. Panel (c) is the
    design check -- if the hot legs relax to the cold legs' temperature there is no contrast to interpret.
  PYTHONPATH=/shared_data0/adsampat/pydeps python3 microbench/tempcap_fig.py [A100|B200]"""
import json
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tag = sys.argv[1] if len(sys.argv) > 1 else "A100"
    S = json.load(open(os.path.join(HERE, f"tempcap_{tag}", "summary.json")))
    cap_w = S["info"]["power_limit_w"]
    D = S["dose"]; T = np.array([d["T"] for d in D]); cap = np.array([d["cap_frac"] for d in D])
    clk = np.array([d["clk"] for d in D]); P = np.array([d["P"] for d in D])
    C = S.get("contrast") or {}
    npan = 2 + bool(C.get("bins"))
    wr = [1.35, 1, 1][:npan]
    fig, ax = plt.subplots(1, npan, figsize=(6.5 * npan, 4.6), facecolor=SURF, gridspec_kw=dict(width_ratios=wr))
    a = ax[0]; a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7)
    a.plot(T, 100 * cap, "o-", color="#d03b3b", label="time with the power-cap flag set (%)")
    a.set_xlabel("die temperature (°C)"); a.set_ylabel("time at the cap (%)", color="#d03b3b")
    k, t_on = S["slope"]["w_per_c"], S["slope"]["onset_mean_c"]
    if S["slope"].get("onset_usable", True):
        a.axvline(t_on, color=INK2, ls="--", lw=1)
        a.text(t_on - 0.3, 55, f"demand reaches {cap_w:.0f} W at {t_on:.1f} °C\n(uncapped power rises {k:.1f} W/°C)",
               ha="right", fontsize=8, color=INK2)
    else:
        # a long extrapolation on a convex curve is biased, not merely imprecise (THERMAL_IDLE.md §10)
        a.text(0.03, 0.95, f"power rises {k:.1f} W/°C, but peaks {S['slope']['headroom_w']:.0f} W below the "
               f"{cap_w:.0f} W cap:\nthe onset is {S['slope']['onset_beyond_fit_c']:.0f} °C past the data and not usable",
               transform=a.transAxes, va="top", fontsize=8, color=INK2)
    b = a.twinx(); b.plot(T, clk, "s--", color="#2a78d6", ms=4, label="SM clock (MHz)"); b.set_ylabel("SM clock (MHz)", color="#2a78d6")
    b.set_ylim(min(clk) - 10, max(clk) + 10)
    ar = S.get("args", {})
    a.set_title(f"Same workload, same card: cap flag vs die temperature\n{S['info']['model'].split('/')[-1]}, "
                f"concurrency {ar.get('conc', 1)}, {'eager' if ar.get('eager', 1) else 'CUDA graphs'}, "
                f"{S['info']['gpu']} ({cap_w:.0f} W)", loc="left", fontsize=9, color=INK)
    a = ax[1]; a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7, axis="y")
    W = S["windows"]
    ymax = max(125 * max(w["cap_frac"] for w in W), 3)       # a run that never reaches the cap still needs readable bars
    for w in W:
        col = "#2a78d6" if w["cond"] == "cold" else "#d03b3b"
        a.bar(w["i"], 100 * w["cap_frac"], color=col)
        a.text(w["i"], 100 * w["cap_frac"] + 0.016 * ymax, f"{w['tok_s']:.1f}\ntok/s", ha="center", fontsize=7, color=INK2)
    a.set_xticks([w["i"] for w in W], [f"{w['cond']}\n{w['T_start']:.0f}°C" for w in W], fontsize=8)
    a.set_ylim(0, ymax); a.set_ylabel("time at the cap (%)")
    bc = S["by_condition"]
    a.set_title(f"Cold vs pre-heated (ABBA): cap {100 * bc['cold']['cap_frac']:.0f}% → {100 * bc['hot']['cap_frac']:.0f}%,\n"
                f"clock {bc['cold']['clk_mean']:.0f} → {bc['hot']['clk_mean']:.0f} MHz, tok/s {bc['cold']['tok_s']:.1f} → "
                f"{bc['hot']['tok_s']:.1f}, J/token {bc['cold']['j_per_token']:.3f} → {bc['hot']['j_per_token']:.3f}",
                loc="left", fontsize=9, color=INK)
    if C.get("bins"):
        a = ax[2]; a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7); a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        x = [np.mean(b["tau"]) for b in C["bins"]]
        for cond, col, mk in (("cold", "#2a78d6", "o"), ("hot", "#d03b3b", "s")):
            a.plot(x, [b[f"T_{cond}"] for b in C["bins"]], mk + "-", color=col, ms=7, lw=2,
                   label=f"{cond}-start windows ({C.get(f'dT_dt_{cond}_c_per_min', float('nan')):+.1f} °C/min)")
        for b, xx, dx in ((C["bins"][0], x[0], 14), (C["bins"][-1], x[-1], -14)):
            a.annotate(f"ΔT {b['dT']:+.1f} °C", (xx, (b["T_cold"] + b["T_hot"]) / 2), fontsize=8, color=INK2,
                       xytext=(dx, 0), textcoords="offset points", ha="center", va="center",
                       bbox=dict(fc=SURF, ec="none", pad=1.5))
        a.set_xlabel("time into the 60 s serving window (s)"); a.set_ylabel("die temperature (°C)")
        a.legend(fontsize=8, frameon=False, loc="lower right")
        b0 = C["bins"][0]
        tail = (f"dP/dT at matched time = {C['dP_dT_pairs_w_per_c']:.1f} W/°C" if C.get("dP_dT_pairs_w_per_c") is not None
                else f"first {b0['tau'][1]:.0f} s: cap {100 * b0['cap_cold']:.0f}% cold vs {100 * b0['cap_hot']:.0f}% hot")
        a.set_title(f"Design check: did the pre-heat survive?\nseparation {C['dT_first_bin']:+.1f} → "
                    f"{C['dT_last_bin']:+.1f} °C; {tail}",
                    loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(HERE), "talk_figs", "fig_tempcap.png" if tag == "A100" else f"fig_tempcap_{tag}.png"), dpi=150, facecolor=SURF)
    print(f"onset {t_on:.1f} C, uncapped slope {k:.2f} W/C")


if __name__ == "__main__":
    main()
