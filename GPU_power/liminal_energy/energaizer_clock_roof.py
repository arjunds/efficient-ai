#!/usr/bin/env python3
"""How the A100 power roof moves with SM clock, from EnergAIzer's released database (Lee et al.,
ISPASS 2026; A100-PCIe "yz8", 40 GB, 250 W, 1555 GB/s), with a power model in EnergAIzer's own
form (alpha * C * V^2 * f per module) and their supply-voltage table V(f).

Power model, fitted once across every clock (each kernel at its ACHIEVED clock f, v = V(f)/V(900)):
  P - P_idle(f) = P_0 * v^2 * f            shared busy power (clock tree, issue, control)
                + (e_dram + e_chip * v^2) * BW      per byte: DRAM part + on-chip part
                + e_f * v^2 * FLOP/s                per FLOP
  P_idle(f), V(f): EnergAIzer's idle_power.json and supply_voltage.json for this card.
Data: every large kernel in their tables -- bf16 tensor-core GEMMs (footprint >= 256 MB, so DRAM-
resident; the tables are 'noflush') and relu/scale elementwise streams (>= 256 MB) -- at the locked
510/705/900 MHz clocks AND the default-governor / 1410-lock runs, which sit at the cap but at a
known achieved clock (850-1400 MHz). A capped kernel's power is still a valid reading at that clock;
what biased the first version was mixing coefficients across clocks, not the cap itself.
Validation:
  (1) leave one clock group out, predict its total power from the others;
  (2) fit on the UNCAPPED locked runs only (510-900 MHz) and predict the clock each capped kernel
      settles at under 250 W (GEMM rates scaled with clock, streams on the measured BW(f)).
      Variants with a clock-independent busy constant (overall or GEMM-only) fit the locked data
      slightly better but predict the capped clocks worse (+44..61 MHz vs +26), so the base form is used.

Roofs at clock f:  BW(f) (measured streams), F(f) = 0.1976 TF/s per MHz (uncapped GEMMs, linear),
  power roof  phi(I) = (P_cap - P_idle(f) - P_0 v^2 f) / ((e_dram + e_chip v^2)/I + e_f v^2)
  attainable  min(BW(f) I, F(f), phi(I)); the envelope over f is an ideal governor at the cap.
GEMM inputs in this database are +-1 constants (low switching activity): e_f is a floor.
  python3 liminal_energy/energaizer_clock_roof.py [--db /shared_data0/adsampat/lit/energaizer]
Writes liminal_energy/energaizer_clock_roof.json and figs/fig_clock_roof.png.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P_CAP = 250.0                     # A100-PCIe 40 GB board limit (the yz8 card)
PEAK_BW, PEAK_F = 1555e9, 312e12
TF_PER_MHZ = 0.1976               # TF/s per MHz, uncapped locked GEMMs (0.198 at 510/705/900)
FOOT = 256e6
SRCS = ["510", "705", "900", "1410", "nolock"]
IS = [1, 3, 10, 30, 100, 300, 1000]
ROOF_CLOCKS = [510, 705, 900, 1110, 1200, 1305, 1410]


def lut(table, f):
    k = str(int(round((min(max(f, 210), 1410) - 210) / 15) * 15 + 210))
    return table[k]


def load(db):
    cfg = os.path.join(db, "src/config/dvfs/yz8")
    idle = json.load(open(os.path.join(cfg, "idle_power.json")))
    volt = json.load(open(os.path.join(cfg, "supply_voltage.json")))
    rows = []
    for s in SRCS:
        p = os.path.join(db, f"db/yz8_misc_elementwise_freq{s}_lut.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d = d[d.op.isin(["relu", "scalar_mul", "scalar_add"])].copy()
            d["B"] = 2 * d.dim * d.prec.map({"bf16": 2, "fp32": 4})        # read + write
            d["F"] = 0.0
            rows.append(d.assign(kind="stream", src=s)[["kind", "src", "B", "F", "time", "energy", "avg_freq"]])
        g = os.path.join(db, f"db/yz8_gemmex_bf16bf16_freq{s}_noflush_lut_v2.csv")
        if os.path.exists(g):
            G = pd.read_csv(g)
            G["F"] = 2.0 * G.batch * G.dimM * G.dimN * G.dimK
            G["B"] = 2.0 * G.batch * (G.dimM * G.dimK + G.dimK * G.dimN + G.dimM * G.dimN)
            rows.append(G.assign(kind="gemm", src=s)[["kind", "src", "B", "F", "time", "energy", "avg_freq"]])
    D = pd.concat(rows, ignore_index=True)
    D = D[(D.B >= FOOT) & (D.time > 0.2)].copy()
    t = D.time * 1e-3
    D["P"] = D.energy / t
    D["bw"] = D.B / t / 1e12                         # TB/s
    D["tf"] = D.F / t / 1e12                         # TF/s
    D["I"] = np.where(D.F > 0, D.F / D.B, 0.0)
    D["idle"] = [lut(idle, f) for f in D.avg_freq]
    D["v2"] = [(lut(volt, f) / volt["900"]) ** 2 for f in D.avg_freq]
    D["capped"] = D.P >= 0.95 * P_CAP
    locked = D.src.isin(["510", "705", "900"])
    D["group"] = np.where(locked, D.src + " MHz locked",
                          pd.cut(D.avg_freq, [0, 1100, 1250, 2000], labels=["capped <1100 MHz", "capped 1100–1250",
                                                                           "capped 1250–1410"]).astype(str))
    return D, idle, volt


def design(D, p0=True):
    cols = [D.v2 * D.avg_freq / 1e3] if p0 else []
    cols += [D.bw, D.v2 * D.bw, D.v2 * D.tf]
    return np.column_stack(cols)


def fit(D, p0=True):
    from scipy.optimize import nnls
    X = design(D, p0); y = (D.P - D.idle).values
    w = np.where(D.kind == "stream", (D.kind == "gemm").sum() / max((D.kind == "stream").sum(), 1), 1.0)
    coef, _ = nnls(X * np.sqrt(w)[:, None], y * np.sqrt(w))
    return coef if p0 else np.r_[0.0, coef]


def predict(D, c):
    return D.idle + c[0] * D.v2 * D.avg_freq / 1e3 + (c[1] + c[2] * D.v2) * D.bw + c[3] * D.v2 * D.tf


def capped_clock_test(D, idle, volt, bwf):
    """Fit on uncapped kernels only; for each capped kernel find the highest clock whose predicted power
    stays at or below its measured (capped) power."""
    c = fit(D[~D.capped], True)
    fg = np.arange(510, 1411, 15).astype(float)
    v2 = np.array([(lut(volt, f) / volt["900"]) ** 2 for f in fg]); idg = np.array([lut(idle, f) for f in fg])
    bwg = np.array([bwf(f) for f in fg])
    out = []
    for _, k in D[D.capped].iterrows():
        if k.kind == "gemm":
            bw = k.bw * fg / k.avg_freq; tf = np.minimum(k.tf * fg / k.avg_freq, TF_PER_MHZ * fg)
        else:
            bw = bwg; tf = 0 * fg
        P = idg + c[0] * v2 * fg / 1e3 + (c[1] + c[2] * v2) * bw + c[3] * v2 * tf
        ok = fg[P <= k.P]
        out.append(dict(kind=k.kind, meas=float(k.avg_freq), pred=float(ok.max() if len(ok) else 510)))
    return pd.DataFrame(out), c


def roofs(c, idle, volt, bwf):
    out = {}
    for f in ROOF_CLOCKS:
        v2 = (lut(volt, f) / volt["900"]) ** 2
        head = P_CAP - lut(idle, f) - c[0] * v2 * f / 1e3
        eb, ef = c[1] + c[2] * v2, c[3] * v2
        bw, F = bwf(f), TF_PER_MHZ * f
        ridge = F / bw
        rows = []
        for I in IS:
            pr = head / (eb / I + ef)
            att = min(bw * I, F, pr)
            rows.append(dict(I=I, power_roof_tf=pr, roofline_tf=min(bw * I, F), attainable_tf=att,
                             bound="power" if att == pr else ("bandwidth" if att == bw * I else "compute")))
        out[str(f)] = dict(clock=f, v_mv=lut(volt, f), idle_w=lut(idle, f), p0_w=c[0] * v2 * f / 1e3, headroom_w=head,
                           e_b_pj=eb, e_f_pj=ef, bw_tbs=bw, f_tfs=F, ridge_I=ridge,
                           ridge_budget=dict(idle=lut(idle, f), p0=c[0] * v2 * f / 1e3, mem=eb * bw, flop=ef * F),
                           roof=rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/shared_data0/adsampat/lit/energaizer")
    a = ap.parse_args()
    D, idle, volt = load(a.db)
    # streaming bandwidth vs achieved clock: medians by source, interpolated, held flat past the last
    S = D[D.kind == "stream"]
    pts = sorted((float(g.avg_freq.median()), float(g.bw.median())) for _, g in S.groupby("src"))
    bwf = lambda f: float(np.interp(f, [p[0] for p in pts], [p[1] for p in pts]))
    print("stream BW vs achieved clock:", [(round(f), round(b * 1e3)) for f, b in pts])

    # leave-one-clock-group-out, with and without the shared busy term
    cv = {}
    for grp in D.group.unique():
        tr, te = D[D.group != grp], D[D.group == grp]
        r = {}
        for name, p0 in (("with_P0", True), ("no_P0", False)):
            e = (predict(te, fit(tr, p0)) - te.P) / te.P
            r[name] = dict(mape=float(100 * e.abs().mean()), bias=float(100 * e.median()), n=int(len(te)))
        cv[grp] = r
    print("\nheld-out clock group     n   MAPE / bias with P_0     without P_0")
    for g, r in sorted(cv.items()):
        print(f"  {g:<22}{r['with_P0']['n']:5d}   {r['with_P0']['mape']:5.1f}% / {r['with_P0']['bias']:+5.1f}%"
              f"      {r['no_P0']['mape']:5.1f}% / {r['no_P0']['bias']:+5.1f}%")

    CC, c_unc = capped_clock_test(D, idle, volt, bwf)
    CC["err"] = CC.pred - CC.meas
    cct = {k: dict(n=int(len(g)), meas_median=float(g.meas.median()), pred_median=float(g.pred.median()),
                   bias_mhz=float(g.err.median()), mae_mhz=float(g.err.abs().mean())) for k, g in CC.groupby("kind")}
    print("\ncapped clock predicted from an uncapped-only (510-900 MHz) fit:")
    for k, r in cct.items():
        print(f"  {k:<7} n={r['n']:4d}  measured {r['meas_median']:.0f} MHz, predicted {r['pred_median']:.0f}, "
              f"bias {r['bias_mhz']:+.0f}, mean abs error {r['mae_mhz']:.0f} MHz")
    c = fit(D, True)
    D["pred"] = predict(D, c)
    e = (D.pred - D.P) / D.P
    print(f"\nall data: P_0 = {c[0]:.1f} W per GHz at V(900) -> {c[0] * 0.9:.0f} W at 900 MHz; "
          f"e_b = {c[1]:.0f} + {c[2]:.0f}*v^2 pJ/B; e_f = {c[3]:.3f}*v^2 pJ/FLOP; in-sample MAPE {100 * e.abs().mean():.1f}%")
    # near the ridge, GEMMs only, held-out per group
    R = roofs(c, idle, volt, bwf)
    print("\nclock  V(mV)  idle  P_0   headroom  e_b  e_f   ridge I | power-roof/roofline at I =", " ".join(f"{i:>5}" for i in IS))
    for f, r in R.items():
        print(f"{f:>5} {r['v_mv']:6.1f} {r['idle_w']:5.1f} {r['p0_w']:5.1f} {r['headroom_w']:7.1f} {r['e_b_pj']:5.0f} "
              f"{r['e_f_pj']:5.2f} {r['ridge_I']:7.0f} | " + " ".join(f"{x['power_roof_tf'] / x['roofline_tf']:5.2f}" for x in r["roof"]))
    env = []
    for k, I in enumerate(IS):
        best = max(R, key=lambda f: R[f]["roof"][k]["attainable_tf"])
        full = R["1410"]["roof"][k]["roofline_tf"]
        env.append(dict(I=I, best_clock=int(best), attainable_tf=R[best]["roof"][k]["attainable_tf"],
                        loss_vs_full_clock_roofline=1 - R[best]["roof"][k]["attainable_tf"] / full))
    print("\nideal governor at the cap (best clock per I), loss vs the 1410 MHz roofline:")
    for x in env:
        print(f"  I={x['I']:>5}: {x['attainable_tf']:6.1f} TF/s at {x['best_clock']} MHz, loss {100 * x['loss_vs_full_clock_roofline']:4.0f}%")

    # legacy per-clock additive coefficients (energaizer_ridge_gap.py compares against these)
    legacy = {}
    for s in SRCS:
        st, gm = S[S.src == s], D[(D.kind == "gemm") & (D.src == s)]
        big = st[st.B >= 1e9]
        r = dict(bw=float(big.bw.median()) * 1e12, elem_sm_mhz=float(big.avg_freq.median()),
                 p_idle=float(lut(idle, big.avg_freq.median())))
        r["e_b"] = float(((big.P - big.idle) / (big.bw * 1e12)).median())
        top = gm[(gm.I > 500) & (gm.tf >= gm.tf.quantile(0.9))] if len(gm) else gm
        if len(top) and s in ("510", "705", "900"):
            r["e_f"] = float(((top.P - top.idle - r["e_b"] * top.bw * 1e12) / (top.tf * 1e12)).median())
        legacy[s] = r
    json.dump(dict(p_cap_w=P_CAP, model=dict(P0_w_per_ghz=c[0], e_dram_pj=c[1], e_chip_pj=c[2], e_f_pj=c[3],
                                              form="P-idle = P0*v^2*f + (e_dram + e_chip*v^2)*BW + e_f*v^2*F, v=V/V(900)",
                                              in_sample_mape=float(100 * e.abs().mean()), n=int(len(D))),
                   cv=cv, capped_clock_test=cct, roofs=R, envelope=env, stream_bw_vs_clock=pts, clocks=legacy,
                   idle_vs_clock=idle, volt_vs_clock=volt),
              open(os.path.join(HERE, "energaizer_clock_roof.json"), "w"), indent=1, default=float)
    plot(D, c, R, env, cv, CC, cct)


def plot(D, c, R, env, cv, CC, cct):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Is = np.logspace(0, 3, 300)
    cols = {"510": "#c6dbef", "900": "#4292c6", "1110": "#08519c", "1305": "#fc8d59", "1410": "#d03b3b"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.0), gridspec_kw=dict(width_ratios=[1.45, 1, 0.9]))
    a = ax[0]
    G = D[(D.kind == "gemm") & ~D.src.isin(["510", "705", "900"])]
    a.scatter(G.I, G.tf, s=6, color="#9a9a9a", alpha=0.5, lw=0, zorder=1, label="default-governor GEMMs, measured (capped)")
    for f, col in cols.items():
        r = R[f]
        head, eb, ef = r["headroom_w"], r["e_b_pj"], r["e_f_pj"]
        a.plot(Is, np.minimum(r["bw_tbs"] * Is, r["f_tfs"]), "--", color=col, lw=1)
        a.plot(Is, head / (eb / Is + ef), "-", color=col, lw=1.7,
               label=f"{f} MHz ({r['v_mv']:.0f} mV): power roof, headroom {head:.0f} W")
    envc = [max(min(R[f]["bw_tbs"] * I, R[f]["f_tfs"], R[f]["headroom_w"] / (R[f]["e_b_pj"] / I + R[f]["e_f_pj"]))
                for f in R) for I in Is]
    a.plot(Is, envc, color="k", lw=2.4, alpha=0.8, label="best clock at each I (ideal governor at 250 W)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 400); a.set_xlim(1, 1000)
    a.set_xlabel("arithmetic intensity (FLOP / DRAM byte)"); a.set_ylabel("TFLOP/s")
    a.set_title("A100-PCIe 40 GB, 250 W cap: power roof (solid) vs roofline (dashed) by SM clock", loc="left", fontsize=9)
    a.legend(fontsize=7, loc="upper left")

    a = ax[1]
    for k, col, mk in (("gemm", "#eb6834", "o"), ("stream", "#2a78d6", "s")):
        d = CC[CC.kind == k]
        jit = np.random.default_rng(0).uniform(-4, 4, len(d))
        a.scatter(d.meas, d.pred + jit, s=9, color=col, marker=mk, lw=0, alpha=0.55,
                  label=f"{'GEMMs' if k == 'gemm' else 'streams'} (n={cct[k]['n']}): bias {cct[k]['bias_mhz']:+.0f} MHz, "
                        f"mean |err| {cct[k]['mae_mhz']:.0f} MHz")
    a.plot([800, 1420], [800, 1420], color="k", lw=0.8)
    a.axvspan(500, 900, color="#eeeeee", zorder=0)
    a.text(520, 1390, "fit range\n(510–900 MHz,\nuncapped only)", fontsize=7, va="top", color="#555")
    a.set_xlim(500, 1430); a.set_ylim(500, 1430)
    a.set_xlabel("clock the governor ran each capped kernel at (MHz)")
    a.set_ylabel("clock predicted to hit 250 W (MHz)")
    a.set_title("Out-of-sample: power model from uncapped 510–900 MHz runs\npredicts the capped clock at 1000–1400 MHz",
                loc="left", fontsize=9)
    gm = np.mean([v["with_P0"]["mape"] for v in cv.values()])
    a.text(0.98, 0.03, f"power, each clock group held out: {gm:.1f}% mean error\n(without the busy term P_0: "
           f"{np.mean([v['no_P0']['mape'] for v in cv.values()]):.1f}%)", transform=a.transAxes, ha="right", fontsize=7, color="#333")
    a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.83))

    a = ax[2]
    fs = [str(f) for f in ROOF_CLOCKS]
    bottom = np.zeros(len(fs))
    for key, lab, col in (("idle", "idle (static + board)", "#bdbdbd"), ("p0", "shared busy P_0", "#6a51a3"),
                          ("mem", "per-byte × BW", "#2a78d6"), ("flop", "per-FLOP × FLOP/s", "#eb6834")):
        v = np.array([R[f]["ridge_budget"][key] for f in fs])
        a.bar(fs, v, bottom=bottom, color=col, label=lab, width=0.7)
        bottom += v
    a.axhline(P_CAP, color="k", lw=1.2, ls="--")
    a.text(len(fs) - 0.6, P_CAP + 6, "250 W cap", ha="right", fontsize=8)
    a.set_xlabel("SM clock (MHz)"); a.set_ylabel("power demanded at the ridge, both roofs at full rate (W)")
    a.set_title("What a kernel at the ridge would draw", loc="left", fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figs", "fig_clock_roof.png"), dpi=150)


if __name__ == "__main__":
    main()
