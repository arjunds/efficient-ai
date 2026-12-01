#!/usr/bin/env python3
"""Figure for power_char.py runs (ROOFLINE_ENERGY_PLAN.md steps 1-3): talk_figs/fig_powerchar.png
  (a) dynamic power vs work for no-DRAM kernels and streams (uncapped levels): no fixed busy cost
  (b) dynamic energy per FLOP by input data (fp16 GEMM 8192^3 and the on-chip tensor-core loop)
  (c) A100 GEMMs across intensity at the 300 W cap: achieved TF/s and the clock the cap allowed
  PYTHONPATH=/shared_data0/adsampat/pydeps python3 microbench/powerchar_fig.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
GPU = {"A100": dict(col="#2a78d6", mk="o", name="A100 80GB PCIe"), "A6000": dict(col="#eb6834", mk="s", name="RTX A6000"),
       "B200": dict(col="#1f9e63", mk="^", name="B200")}


def load(t):
    return [x for x in json.load(open(os.path.join(HERE, f"powerchar_{t}", "summary.json")))["levels"] if x["label"] != "baseline"]


def style(a):
    a.set_facecolor(SURF); a.grid(color=GRID, lw=0.7); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = {t: load(t) for t in GPU}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.1, 1, 1.15]))

    a = ax[0]; style(a)
    for t, g in GPU.items():
        L = D[t]; cmax = max(x["clk"] for x in L)
        for kind, ls in (("spin", ":"), ("fma", "--"), ("mma", "-"), ("stream", "-.")):
            S = sorted([x for x in L if x.get("kind") == kind and x["family"] == "busy" and not x["at_cap"]
                        and x["clk"] >= 0.97 * cmax], key=lambda x: x["active_sm"] if kind != "spin" else x["nprog"])
            if not S:
                continue
            xs = [x["nprog"] if kind == "spin" else x["active_sm"] for x in S]
            a.plot(xs, [x["P_dyn"] for x in S], ls, marker=g["mk"], color=g["col"], ms=4.5, lw=1.4,
                   label=f"{t} {kind}")
    a.set_xlim(0, 450)
    a.set_xlabel("programs (spin: one warp each) or active SMs (fma, mma, stream)")
    a.set_ylabel("dynamic power = loaded − pause (W)")
    a.set_title("Step 1: no fixed busy cost. Power ∝ work; intercept ≈ 0\n"
                "(spin: one warp/SM; fma: saturated FP32; mma: tensor cores on chip; stream: DRAM)",
                loc="left", fontsize=9, color=INK)
    a.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    a.text(0.98, 0.64, "A100 fits (dynamic W vs work):\nspin 0.093 W/warp, +0.2 W\nfma 0.71 W/SM, +0.6 W\n"
           "mma 1.22 pJ/FLOP, −3 W\nstream 123 pJ/B, +9.6 W (memory on)", transform=a.transAxes, ha="right", va="top",
           fontsize=7.5, color=INK2)

    a = ax[1]; style(a)
    order = [("gemm_randn", "GEMM, random normal"), ("gemm_half_zero", "GEMM, half zeros"), ("gemm_sign", "GEMM, random ±1"),
             ("gemm_energaizer", "GEMM, EnergAIzer ±1 pattern"), ("gemm_zeros", "GEMM, all zeros"),
             ("mma:", "tensor loop, random"), ("mma_zero", "tensor loop, zeros")]
    y = np.arange(len(order)); h = 0.38
    for k, (t, g) in enumerate(GPU.items()):
        vals = []
        for key, _ in order:
            x = next(x for x in D[t] if x["family"] == "data" and x["label"].startswith(key))
            vals.append(x["P_dyn"] / (x["flops_per_s"] / 1e12))
        a.barh(y + (k - 0.5) * h, vals, height=h, color=g["col"], label=g["name"])
        for yy, v in zip(y + (k - 0.5) * h, vals):
            a.text(v + 0.02, yy, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    a.set_yticks(y, [o[1] for o in order], fontsize=8); a.invert_yaxis()
    a.set_xlabel("dynamic energy per FLOP (pJ)\nA6000 half-zero: its pause read 122 W vs ~150 W for its neighbours (inflated)",
                 fontsize=9)
    a.set_title("Step 2: input data sets tensor-core energy.\nEnergAIzer's ±1 inputs cost about half of random data",
                loc="left", fontsize=9, color=INK)
    a.legend(fontsize=8, frameon=False, loc="lower right")

    a = ax[2]; style(a)
    L = D["A100"]
    G = [x for x in L if x["family"] == "ridge"]
    I = np.array([x["flops_per_s"] / x["bytes_per_s"] for x in G]); tf = np.array([x["flops_per_s"] / 1e12 for x in G])
    clk = np.array([x["clk"] for x in G])
    sc = a.scatter(I, tf, c=clk, cmap="viridis", s=45, zorder=3, edgecolor="k", lw=0.4)
    for x, i, f in zip(G, I, tf):
        a.annotate(x["label"].split(":")[0].replace("gemm_", ""), (i, f), fontsize=6, color=INK2, xytext=(3, -8),
                   textcoords="offset points")
    Is = np.logspace(0, 3.6, 200); bw = 1.55
    a.plot(Is, np.minimum(bw * Is, 0.1976 * 1410), "--", color=INK2, lw=1, label="roofline at 1410 MHz (GEMV BW 1.55 TB/s)")
    a.plot(Is, np.minimum(bw * Is, 0.1976 * 1050), ":", color=INK2, lw=1, label="compute roof at 1050 MHz")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 400)
    cb = plt.colorbar(sc, ax=a, pad=0.01); cb.set_label("SM clock the cap allowed (MHz)", fontsize=8)
    a.set_xlabel("arithmetic intensity (FLOP / DRAM byte, A+B+C once)"); a.set_ylabel("TFLOP/s")
    a.set_title("Step 3: A100 (300 W): every full-occupancy GEMM is capped,\neven GEMV (M=1, 1.55 TB/s at 1245 MHz)",
                loc="left", fontsize=9, color=INK)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "talk_figs", "fig_powerchar.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main()
