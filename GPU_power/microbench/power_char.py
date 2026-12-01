#!/usr/bin/env python3
"""power_char.py: decompose GPU power into idle/static, shared busy power, per-byte and per-FLOP
energy, on our own cards, without changing clocks or power limits (ROOFLINE_ENERGY_PLAN.md §6).

Every load level is held for --hold_s, then paused for --pause_s. Power at the end of the pause is
the zero-activity (static) power at the level's die temperature (THERMAL_IDLE.md §11), so
  dynamic(level) = P_loaded - P_pause_end
with no leakage drift between levels. 10 ms NVML sampling (power, clocks, temperature, throttle
reasons) plus HBM temperature where exposed.

Families (--families, comma separated, run in this order):
  busy    step 1: SMs busy with no DRAM traffic, swept over active SMs
            spin   one warp per program, one dependent fp32 FMA chain (near-zero datapath work)
            fma    8 warps per program, 16 independent FMA chains per thread (saturates FP32)
            mma    tensor-core dot loop on on-chip tiles (no DRAM after the first load)
          plus DRAM streams at the same program counts, so per-SM busy power and per-byte
          energy separate (in a plain stream ramp they rise together)
  data    step 2: fp16 GEMM 8192^3 with random-normal, random +-1, EnergAIzer's +-1 column
          pattern, all-zero and half-zero inputs; plus the mma loop with random vs zero tiles
  ridge   step 3: batched square GEMMs n = 128..8192 (I ~ n/3) and skinny GEMMs M = 1..256 with
          N = K = 8192 (I ~ M); operands rotate through >= 16x L2 so they come from DRAM
  python3 microbench/power_char.py --out microbench/powerchar_A100
  python3 microbench/power_char.py --analyze microbench/powerchar_A100
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
COLS = ("t", "energy_mj", "p_inst_w", "p_avg_w", "sm_mhz", "mem_mhz", "temp_c", "reasons")


def kernels():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["iters"])
    def spin_kernel(out_ptr, iters, BLOCK: tl.constexpr, CHAINS: tl.constexpr):
        pid = tl.program_id(0)
        x = tl.arange(0, BLOCK).to(tl.float32) * 1e-6 + pid.to(tl.float32)
        for c in tl.static_range(CHAINS - 1):
            x = x + 0.0                                   # keep CHAINS as a constexpr knob
        for i in range(iters):
            x = x * 0.99999988 + 1.1920929e-07
        tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK), x)

    @triton.jit(do_not_specialize=["iters"])
    def mma_kernel(a_ptr, b_ptr, out_ptr, iters, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        rm = tl.arange(0, BM); rn = tl.arange(0, BN); rk = tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * BN + rn[None, :])
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(iters):
            acc = tl.dot(a, b, acc)
        tl.store(out_ptr + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)

    return spin_kernel, mma_kernel


class SpinOp:
    """nprog programs of `warps` warps; each thread runs a dependent FMA chain on `per_thread`
    elements (independent chains). No global memory traffic except the final store."""

    def __init__(self, nprog, warps, per_thread):
        import torch
        self.k, _ = kernels()
        self.nprog, self.warps = nprog, warps
        self.block = 32 * warps * per_thread
        self.out = torch.empty(nprog * self.block, device="cuda", dtype=torch.float32)
        self.iters = 1000
        self.bytes_per_call = 0.0

    def __call__(self):
        self.k[(self.nprog,)](self.out, self.iters, BLOCK=self.block, CHAINS=1, num_warps=self.warps)

    @property
    def flops_per_call(self):
        return 2.0 * self.block * self.iters * self.nprog

    def tune(self, target_s=0.03):
        import torch
        self.iters = 1000
        self(); torch.cuda.synchronize()
        t = time.perf_counter(); self(); torch.cuda.synchronize()
        dt = time.perf_counter() - t
        self.iters = max(1000, int(self.iters * target_s / max(dt, 1e-6)))


class MmaOp:
    """Tensor-core dot loop on fp16 tiles that stay on chip; `zero` uses all-zero tiles."""
    BM, BN, BK = 128, 128, 64

    def __init__(self, nprog, zero=False):
        import torch
        _, self.k = kernels()
        self.nprog = nprog
        mk = torch.zeros if zero else (lambda *s, **kw: torch.randn(*s, **kw))
        self.a = mk(self.BM, self.BK, device="cuda", dtype=torch.float16)
        self.b = mk(self.BK, self.BN, device="cuda", dtype=torch.float16)
        self.out = torch.empty(nprog * self.BM * self.BN, device="cuda", dtype=torch.float32)
        self.iters = 100
        self.bytes_per_call = 0.0

    def __call__(self):
        self.k[(self.nprog,)](self.a, self.b, self.out, self.iters, BM=self.BM, BN=self.BN, BK=self.BK,
                              num_warps=8)

    @property
    def flops_per_call(self):
        return 2.0 * self.BM * self.BN * self.BK * self.iters * self.nprog

    def tune(self, target_s=0.03):
        import torch
        self.iters = 100
        self(); torch.cuda.synchronize()
        t = time.perf_counter(); self(); torch.cuda.synchronize()
        dt = time.perf_counter() - t
        self.iters = max(100, int(self.iters * target_s / max(dt, 1e-6)))


class GemmOp:
    """batch x (M x K) @ (K x N) fp16, rotating through `copies` operand sets so that the total
    footprint is >= ws bytes (DRAM-resident). Counts A, B, C once per call as DRAM bytes."""

    def __init__(self, M, N, K, ws, fill="randn", batch=1):
        import torch
        self.M, self.N, self.K, self.batch = M, N, K, batch
        one = 2.0 * batch * (M * K + K * N + M * N)
        self.copies = max(1, int(-(-ws // one)))
        self.sets = []
        for _ in range(self.copies):
            A = self._fill(fill, (batch, M, K), "A"); B = self._fill(fill, (batch, K, N), "B")
            C = torch.empty(batch, M, N, device="cuda", dtype=torch.float16)
            self.sets.append((A, B, C))
        self.i = 0
        self.bytes_one, self.flops_one = one, 2.0 * batch * M * N * K
        self.reps = 1

    @staticmethod
    def _fill(kind, shape, which):
        import torch
        if kind == "randn":
            return torch.randn(*shape, device="cuda", dtype=torch.float16)
        if kind == "sign":                                   # random +-1: zero mantissa, random signs
            return (torch.randint(0, 2, shape, device="cuda").to(torch.float16) * 2 - 1)
        if kind == "zeros":
            return torch.zeros(*shape, device="cuda", dtype=torch.float16)
        if kind == "half_zero":
            x = torch.randn(*shape, device="cuda", dtype=torch.float16)
            return x * (torch.rand(*shape, device="cuda") < 0.5).to(torch.float16)
        if kind == "energaizer":                             # CUDA_Bench: A col-parity -+1, B col-parity +-1
            col = torch.arange(shape[-1], device="cuda")
            s = (col % 2 == 0).to(torch.float16) * 2 - 1     # +1 on even columns
            s = -s if which == "A" else s
            return s.expand(*shape).contiguous()
        raise ValueError(kind)

    def __call__(self):
        import torch
        for _ in range(self.reps):
            A, B, C = self.sets[self.i]
            self.i = (self.i + 1) % self.copies
            torch.bmm(A, B, out=C) if self.batch > 1 else torch.matmul(A[0], B[0], out=C[0])

    @property
    def bytes_per_call(self):
        return self.bytes_one * self.reps

    @property
    def flops_per_call(self):
        return self.flops_one * self.reps

    def tune(self, target_s=0.03):
        import torch
        self.reps = 1
        for _ in range(self.copies):
            self()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(self.copies):
            self()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / self.copies
        self.reps = max(1, int(round(target_s / max(dt, 1e-7))))


def levels(fam, sm, ws, quick=False):
    """(label, factory, meta) for a family"""
    import energy_microbench as mb
    L = []
    fr = [0.125, 0.25, 0.5, 1.0] if not quick else [0.25, 1.0]
    if fam == "busy":
        for f in fr + ([2.0, 4.0] if not quick else []):
            n = max(1, int(round(sm * f)))
            L.append((f"spin:{n}", lambda n=n: SpinOp(n, 1, 1), dict(kind="spin", nprog=n, active_sm=min(n, sm))))
        for f in fr:
            n = max(1, int(round(sm * f)))
            L.append((f"fma:{n}", lambda n=n: SpinOp(n, 8, 16), dict(kind="fma", nprog=n, active_sm=min(n, sm))))
            L.append((f"mma:{n}", lambda n=n: MmaOp(n), dict(kind="mma", nprog=n, active_sm=min(n, sm))))
        for f in fr + ([2.0, 8.0] if not quick else []):
            n = max(1, int(round(sm * f)))
            L.append((f"stream:{n}", lambda n=n: mb.StreamOp(ws, nprog=n), dict(kind="stream", nprog=n, active_sm=min(n, sm))))
    elif fam == "data":
        n = 8192 if not quick else 4096
        for fill in ("randn", "sign", "energaizer", "half_zero", "zeros"):
            L.append((f"gemm_{fill}:{n}", lambda fill=fill, n=n: GemmOp(n, n, n, 0, fill),
                      dict(kind="gemm", fill=fill, M=n, N=n, K=n, active_sm=sm)))
        L.append((f"mma_zero:{sm}", lambda: MmaOp(sm, zero=True), dict(kind="mma", fill="zeros", nprog=sm, active_sm=sm)))
        L.append((f"mma:{sm}", lambda: MmaOp(sm), dict(kind="mma", fill="randn", nprog=sm, active_sm=sm)))
    elif fam == "ridge":
        sq = [128, 256, 512, 768, 1024, 2048, 4096, 8192] if not quick else [256, 1024, 4096]
        for n in sq:
            batch = max(1, int(round((64 * 2**20) / (2.0 * 3 * n * n))))   # ~64 MB per operand set
            L.append((f"gemm_sq:{n}x{batch}", lambda n=n, b=batch: GemmOp(n, n, n, ws, "randn", batch=b),
                      dict(kind="gemm", M=n, N=n, K=n, batch=batch, active_sm=sm)))
        for M in ([1, 4, 16, 32, 64, 128, 256] if not quick else [1, 32, 256]):
            L.append((f"gemm_skinny:{M}", lambda M=M: GemmOp(M, 8192, 8192, ws, "randn"),
                      dict(kind="gemm", M=M, N=8192, K=8192, active_sm=sm)))
    else:
        raise SystemExit(f"unknown family {fam}")
    return L


def run(a):
    import pynvml
    import torch
    import energy_microbench as mb
    from thermal_leakage import MemTemp

    os.makedirs(a.out, exist_ok=True)
    pynvml.nvmlInit()
    torch.zeros(1, device="cuda")
    h = mb.Bench._match_handle(None)
    smp = mb.Sampler(h, a.sample_ms / 1000.0).start()
    mt = MemTemp(h).start()
    name = pynvml.nvmlDeviceGetName(h)
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    info = dict(gpu=name.decode() if isinstance(name, bytes) else name, sm_count=sm,
                power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
                host=os.uname().nodename, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                l2_bytes=mb._l2(), dram_ws=mb.dram_ws())
    for k, fn in (("uuid", "nvmlDeviceGetUUID"), ("pci_bus_id", None)):
        try:
            v = pynvml.nvmlDeviceGetPciInfo(h).busId if fn is None else getattr(pynvml, fn)(h)
            info[k] = v.decode() if isinstance(v, bytes) else v
        except Exception:
            pass
    print("[powerchar]", info, flush=True)
    recs = []
    try:
        torch.cuda.synchronize(); t0 = time.time(); time.sleep(a.baseline_s)
        recs.append(dict(label="baseline", family="idle", t0=t0, t_load_end=time.time(), t_pause_end=time.time()))
        for fam in a.families.split(","):
            for label, make, meta in levels(fam, sm, mb.dram_ws(), a.quick):
                op = make()
                op.tune(0.03)
                torch.cuda.synchronize()
                t0 = time.time(); calls = 0
                while time.time() - t0 < a.hold_s:
                    op(); calls += 1
                    torch.cuda.synchronize()
                t1 = time.time()
                time.sleep(a.pause_s)
                t2 = time.time()
                r = dict(label=label, family=fam, t0=t0, t_load_end=t1, t_pause_end=t2, calls=calls,
                         bytes_per_s=op.bytes_per_call * calls / (t1 - t0),
                         flops_per_s=op.flops_per_call * calls / (t1 - t0), **meta)
                recs.append(r)
                print(f"[powerchar] {label:<26} {r['bytes_per_s'] / 1e9:8.0f} GB/s {r['flops_per_s'] / 1e12:7.1f} TF/s",
                      flush=True)
                del op
                torch.cuda.empty_cache()
    finally:
        smp.stop(); mt.stop()
        with open(os.path.join(a.out, "samples.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(COLS); w.writerows(smp.rows)
        with open(os.path.join(a.out, "mem_temp.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(("t", "gpu_temp_c", "mem_temp_c")); w.writerows(mt.rows)
        json.dump(dict(info=info, levels=recs, args=vars(a)), open(os.path.join(a.out, "levels.json"), "w"), indent=1)
        print(f"[powerchar] wrote {len(smp.rows)} samples, {len(recs)} levels to {a.out}", flush=True)


# ---------------------------------------------------------------- analysis
def analyze(d):
    import numpy as np
    L = json.load(open(os.path.join(d, "levels.json")))
    R = list(csv.DictReader(open(os.path.join(d, "samples.csv"))))
    f = lambda k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in R])
    t, pi, pa, clk, T, rs = f("t"), f("p_inst_w"), f("p_avg_w"), f("sm_mhz"), f("temp_c"), f("reasons")
    P = np.where(np.isfinite(pi), pi, pa)
    cap = L["info"]["power_limit_w"]
    out = []
    for r in L["levels"]:
        if r["family"] == "idle":
            m = (t >= r["t_load_end"] - 30) & (t <= r["t_load_end"])
            out.append(dict(label="baseline", P_static=float(np.median(P[m])), T=float(np.median(T[m])),
                            clk=float(np.median(clk[m]))))
            continue
        ml = (t >= r["t_load_end"] - min(8.0, 0.5 * (r["t_load_end"] - r["t0"]))) & (t <= r["t_load_end"])
        mp_end = (t >= r["t_pause_end"] - 0.2) & (t <= r["t_pause_end"])
        mp = (t > r["t_load_end"]) & (t <= r["t_pause_end"])
        tr = None
        if mp.sum() > 10:                           # trough: lowest 50 ms running median in the pause
            pp = P[mp]; k = 5
            med = np.array([np.median(pp[i:i + k]) for i in range(len(pp) - k + 1)])
            tr = float(med.min())
        c = clk[ml]
        x = dict(r, P_load=float(np.median(P[ml])), P_static=float(np.median(P[mp_end])), P_trough=tr,
                 T_load=float(np.median(T[ml])), T_pause=float(np.median(T[mp_end])),
                 clk=float(np.median(c)), clk_p10=float(np.percentile(c, 10)), clk_p90=float(np.percentile(c, 90)),
                 clk_std=float(np.std(c)), clk_pause=float(np.median(clk[mp_end])),
                 capped_frac=float(np.mean((rs[ml].astype(int) & 0x4) > 0)) if np.isfinite(rs[ml]).all() else None,
                 at_cap=bool(np.median(P[ml]) >= 0.95 * cap))
        x["P_dyn"] = x["P_load"] - x["P_static"]
        out.append(x)
    json.dump(dict(info=L["info"], levels=out), open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(f"{'level':<26}{'GB/s':>8}{'TF/s':>8}{'P_load':>8}{'P_stat':>8}{'P_dyn':>8}{'T':>5}{'clk':>6}{'±':>5}{'cap%':>6}")
    for x in out:
        if x["label"] == "baseline":
            print(f"{'baseline':<26}{'':>16}{'':>8}{x['P_static']:8.1f}{'':>8}{x['T']:5.0f}{x['clk']:6.0f}")
            continue
        print(f"{x['label']:<26}{x['bytes_per_s'] / 1e9:8.0f}{x['flops_per_s'] / 1e12:8.1f}{x['P_load']:8.1f}"
              f"{x['P_static']:8.1f}{x['P_dyn']:8.1f}{x['T_load']:5.0f}{x['clk']:6.0f}{x['clk_std']:5.0f}"
              f"{100 * (x['capped_frac'] or 0):6.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="microbench/powerchar")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--families", default="busy,data,ridge")
    ap.add_argument("--hold_s", type=float, default=20.0)
    ap.add_argument("--pause_s", type=float, default=1.0)
    ap.add_argument("--baseline_s", type=float, default=60.0)
    ap.add_argument("--sample_ms", type=float, default=10.0)
    ap.add_argument("--quick", action="store_true", help="few levels, for a smoke test")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        run(a)
        analyze(a.out)


if __name__ == "__main__":
    main()
