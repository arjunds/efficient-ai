#!/usr/bin/env python3
"""Why real GEMMs fall short of the roofline near the ridge, from EnergAIzer's clock-locked
A100-PCIe 40 GB database (see energaizer_clock_roof.py for the roofs and LIT_ENERGAIZER.md).

Per bf16 tensor-core GEMM (yz8_gemmex_*_noflush_lut_v2.csv) at each locked clock:
  I        = 2MNK / (2(MK + KN + MN)) per batch: nominal DRAM intensity (A, B, C once)
  roofline = min(BW(f) * I, 0.198 TF/s/MHz * achieved clock)   (clock roofs from the fit)
  eff      = achieved FLOP/s / roofline
  rho      = overlap of memory and compute time, from t = max(tm, tc) + (1 - rho) * min(tm, tc)
"DRAM-resident": total footprint >= 256 MB. The tables are 'noflush', so smaller GEMMs are
partly served from the 40 MB L2 and their nominal I is wrong.

Power additivity: dynamic power (P - P_idle(f)) of the same GEMMs against
  additive:   e_b * BW + e_f * FLOP/s        (coefficients from energaizer_clock_roof.json)
  with P_0:   P_0(f) + e_b' * BW + e_f' * FLOP/s, fitted jointly on the GEMMs and the large
              elementwise kernels (the two families weighted equally)
  python3 liminal_energy/energaizer_ridge_gap.py [--db /shared_data0/adsampat/lit/energaizer]
Writes liminal_energy/energaizer_ridge_gap.json and figs/fig_ridge_gap.png.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P_CAP = 250.0
TF_PER_MHZ = 0.1976e12          # uncapped locked clocks, energaizer_clock_roof.py
CLOCKS = ["510", "705", "900", "nolock"]
BINS = [0, 0.3, 0.6, 0.9, 1.2, 2, 4, 1e9]
LABELS = ["<0.3", "0.3–0.6", "0.6–0.9", "0.9–1.2", "1.2–2", "2–4", ">4"]
FOOT = 256e6


def gemms(db, f, R):
    G = pd.read_csv(os.path.join(db, f"db/yz8_gemmex_bf16bf16_freq{f}_noflush_lut_v2.csv"))
    G["F"] = 2.0 * G.batch * G.dimM * G.dimN * G.dimK
    G["B"] = 2.0 * G.batch * (G.dimM * G.dimK + G.dimK * G.dimN + G.dimM * G.dimN)
    G = G[G.time > 0.2].copy()
    t = G.time * 1e-3
    G["I"] = G.F / G.B
    G["P"] = G.energy / t
    bw = R["clocks"][f]["bw"]
    G["Froof"] = TF_PER_MHZ * G.avg_freq
    G["ridge"] = G.Froof / bw
    G["x"] = G.I / G.ridge
    G["eff"] = (G.F / t) / np.minimum(bw * G.I, G.Froof)
    tm, tc = G.B / bw, G.F / G.Froof
    G["rho"] = 1 - (t - np.maximum(tm, tc)) / np.minimum(tm, tc)
    G["bin"] = pd.cut(G.x, BINS, labels=LABELS)
    G["dram"] = G.B >= FOOT
    return G


def elementwise(db, f):
    E = pd.read_csv(os.path.join(db, f"db/yz8_misc_elementwise_freq{f}_lut.csv"))
    E = E[E.op.isin(["relu", "scalar_mul", "scalar_add"])].copy()
    E["B"] = 2 * E.dim * E.prec.map({"bf16": 2, "fp32": 4})
    E = E[E.B >= FOOT].copy()
    E["F"] = 0.0
    E["P"] = E.energy / (E.time * 1e-3)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/shared_data0/adsampat/lit/energaizer")
    a = ap.parse_args()
    R = json.load(open(os.path.join(HERE, "energaizer_clock_roof.json")))
    out, data = {}, {}
    for f in CLOCKS:
        G = gemms(a.db, f, R)
        data[f] = G
        o = {}
        for lab, sub in (("all", G), ("dram", G[G.dram])):
            s = sub.groupby("bin", observed=True).agg(n=("eff", "size"), eff=("eff", "median"), rho=("rho", "median"),
                                                     P=("P", "median"), clk=("avg_freq", "median"))
            o[lab] = {k: {c: float(v) for c, v in row.items()} for k, row in s.iterrows()}
        out[f] = dict(gemm_by_x=o)
        if f == "nolock":
            continue
        c = R["clocks"][f]
        E = elementwise(a.db, f)
        g = G[G.dram]
        D = pd.concat([g[["B", "F", "time", "P"]].assign(kind="gemm"), E[["B", "F", "time", "P"]].assign(kind="elem")])
        t = D.time * 1e-3
        y = (D.P - c["p_idle"]).values
        X = np.c_[np.ones(len(D)), D.B / t / 1e12, D.F / t / 1e12]
        w = np.where(D.kind == "elem", len(g) / max(len(E), 1), 1.0)
        coef, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
        gg = (D.kind == "gemm").values
        add = y[gg] / (c["e_b"] * D.B[gg] / t[gg] + c["e_f"] * D.F[gg] / t[gg])
        wp0 = y[gg] / (X[gg] @ coef)
        g = g.assign(add=add, withP0=wp0)
        s = g.groupby("bin", observed=True)[["add", "withP0"]].median()
        out[f].update(p_idle=c["p_idle"], additive=dict(e_b_pj=c["e_b"] * 1e12, e_f_pj=c["e_f"] * 1e12),
                      joint=dict(P0_w=float(coef[0]), e_b_pj=float(coef[1]), e_f_pj=float(coef[2]),
                                 rms_w=float(np.sqrt(np.mean((y - X @ coef) ** 2))), n=int(len(D))),
                      dyn_meas_over_pred={k: {c2: float(v) for c2, v in row.items()} for k, row in s.iterrows()})
        data[f] = data[f].merge(g[["add", "withP0"]], left_index=True, right_index=True, how="left")
        j = out[f]["joint"]
        print(f"{f:>6} MHz  P0 {j['P0_w']:5.1f} W  e_b {j['e_b_pj']:4.0f} pJ/B  e_f {j['e_f_pj']:.3f} pJ/FLOP  rms {j['rms_w']:.1f} W"
              f"   ridge (0.9–1.2) eff {out[f]['gemm_by_x']['dram']['0.9–1.2']['eff']:.2f} at {out[f]['gemm_by_x']['dram']['0.9–1.2']['P']:.0f} W")
    json.dump(out, open(os.path.join(HERE, "energaizer_ridge_gap.json"), "w"), indent=1)
    plot(data, out)


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"510": "#9ecae1", "705": "#4292c6", "900": "#08519c", "nolock": "#d03b3b"}
    names = {"510": "510 MHz", "705": "705 MHz", "900": "900 MHz", "nolock": "default governor (capped)"}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = np.arange(len(LABELS))
    a = ax[0]
    for f, col in cols.items():
        d = out[f]["gemm_by_x"]["dram"]
        y = [d.get(l, {}).get("eff", np.nan) for l in LABELS]
        a.plot(xs, y, "o-", color=col, label=names[f])
    a.axhline(1, color="k", lw=0.8)
    a.axvspan(2.5, 3.5, color="#eeeeee", zorder=0)
    a.set_xticks(xs, LABELS); a.set_ylim(0.4, 1.2)
    a.set_xlabel("arithmetic intensity / ridge intensity (at the kernel's own clock)")
    a.set_ylabel("achieved / roofline")
    a.set_title("GEMMs ≥256 MB: ~20% short at the ridge at every clock, power or not", loc="left", fontsize=9)
    a.legend(fontsize=8, loc="lower left")
    a = ax[1]
    for f in ["510", "705", "900"]:
        d = out[f]["dyn_meas_over_pred"]
        a.plot(xs, [d.get(l, {}).get("add", np.nan) for l in LABELS], "o--", color=cols[f], label=f"{names[f]}: e_b·BW + e_f·FLOP/s")
        a.plot(xs, [d.get(l, {}).get("withP0", np.nan) for l in LABELS], "s-", color=cols[f],
               label=f"{names[f]}: + shared P_0 = {out[f]['joint']['P0_w']:.0f} W")
    a.axhline(1, color="k", lw=0.8)
    a.axvspan(2.5, 3.5, color="#eeeeee", zorder=0)
    a.set_xticks(xs, LABELS); a.set_ylim(0.75, 1.15)
    a.set_xlabel("arithmetic intensity / ridge intensity")
    a.set_ylabel("measured / predicted dynamic power")
    a.set_title("Additive power over-predicts near the ridge; a shared busy term fixes it", loc="left", fontsize=9)
    a.legend(fontsize=7, loc="lower right", ncol=1)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figs", "fig_ridge_gap.png"), dpi=150)


if __name__ == "__main__":
    main()
