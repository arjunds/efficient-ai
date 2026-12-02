#!/usr/bin/env python3
"""talk_figs/fig_tempcap.png from microbench/tempcap_A100/summary.json (temp_cap_controlled.py):
(a) one fixed serving workload, cap-flag fraction and SM clock vs die temperature;
(b) cold-start vs pre-heated windows. PYTHONPATH=/shared_data0/adsampat/pydeps python3 microbench/tempcap_fig.py"""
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
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = ax[0]; a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7)
    a.plot(T, 100 * cap, "o-", color="#d03b3b", label="time with the power-cap flag set (%)")
    a.set_xlabel("die temperature (°C)"); a.set_ylabel("time at the cap (%)", color="#d03b3b")
    k, t_on = S["slope"]["w_per_c"], S["slope"]["onset_mean_c"]
    a.axvline(t_on, color=INK2, ls="--", lw=1)
    a.text(t_on - 0.3, 55, f"demand reaches {cap_w:.0f} W at {t_on:.1f} °C\n(uncapped power rises {k:.1f} W/°C)", ha="right",
           fontsize=8, color=INK2)
    b = a.twinx(); b.plot(T, clk, "s--", color="#2a78d6", ms=4, label="SM clock (MHz)"); b.set_ylabel("SM clock (MHz)", color="#2a78d6")
    b.set_ylim(min(clk) - 10, max(clk) + 10)
    ar = S.get("args", {})
    a.set_title(f"Same workload, same card: cap flag vs die temperature\n{S['info']['model'].split('/')[-1]}, "
                f"concurrency {ar.get('conc', 1)}, eager, {S['info']['gpu']} ({cap_w:.0f} W)",
                loc="left", fontsize=9, color=INK)
    a = ax[1]; a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7, axis="y")
    W = S["windows"]
    for w in W:
        col = "#2a78d6" if w["cond"] == "cold" else "#d03b3b"
        a.bar(w["i"], 100 * w["cap_frac"], color=col)
        a.text(w["i"], 100 * w["cap_frac"] + 2, f"{w['tok_s']:.1f}\ntok/s", ha="center", fontsize=7, color=INK2)
    a.set_xticks([w["i"] for w in W], [f"{w['cond']}\n{w['T_start']:.0f}°C" for w in W], fontsize=8)
    a.set_ylim(0, 125); a.set_ylabel("time at the cap (%)")
    bc = S["by_condition"]
    a.set_title(f"Cold vs pre-heated (ABBA): cap {100 * bc['cold']['cap_frac']:.0f}% → {100 * bc['hot']['cap_frac']:.0f}%,\n"
                f"clock {bc['cold']['clk_mean']:.0f} → {bc['hot']['clk_mean']:.0f} MHz, tok/s {bc['cold']['tok_s']:.1f} → "
                f"{bc['hot']['tok_s']:.1f}, J/token {bc['cold']['j_per_token']:.3f} → {bc['hot']['j_per_token']:.3f}",
                loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(HERE), "talk_figs", "fig_tempcap.png" if tag == "A100" else f"fig_tempcap_{tag}.png"), dpi=150, facecolor=SURF)
    print(f"onset {t_on:.1f} C, uncapped slope {k:.2f} W/C")


if __name__ == "__main__":
    main()
