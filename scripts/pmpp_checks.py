#!/usr/bin/env python3
"""Independent re-computation of every quantitative claim in the docs/pmpp/ series.

Why this script exists
----------------------
The 「GPU 并行编程 25 章」 series (docs/pmpp/) is original Chinese teaching material
organized along the 25-chapter skeleton of Hwu/Kirk/El Hajj, *Programming Massively
Parallel Processors*, 5th ed. The book's text was never obtained, so nothing here is
a transcription. What IS guaranteed is the arithmetic: every number printed on those
pages is re-derived here from official spec constants, on a machine with no NVIDIA
GPU and no nvcc. Run this file to check the pages against the math.

    python3 scripts/pmpp_checks.py

Sections map to chapters. Each prints a table and then asserts the exact values
quoted in the corresponding HTML, so a drift between page and math fails loudly.

Accounting conventions
----------------------
- Hardware constants come from NVIDIA's published A100/H100/RTX-4090 datasheets and
  the CUDA C++ Programming Guide's Compute Capabilities tables. They are the single
  source of truth shared with docs/pmpp/pmpp-t0-overview.html §4 (表 0-1 / 表 0-2).
  Peaks are DENSE values, never the 2x structured-sparsity marketing numbers.
- Peak FLOPS is always taken as published. It is never re-derived from
  clock x core count: on H100 the FP32 and BF16 boost clocks implied by the two
  published peaks disagree, so a reverse-derivation would be self-inconsistent.
- AI = useful FLOPs / bytes moved across HBM. "Useful" means the FLOPs the operator
  semantically requires, not the FLOPs a padded kernel happens to execute.
- roofline: P_attain = min(P_peak, AI * beta); t_min = F / P_attain. This is a lower
  bound on time, not a prediction of measured time.
- Occupancy uses the four-resource min model. Real register allocation has a
  per-warp granularity, so this model is an approximation; the pages say so and
  point at cudaOccupancyMaxActiveBlocksPerMultiprocessor for the authoritative value.
- Sector accounting uses 32 B sectors (L2<->DRAM and L1<->L2 granularity) and 128 B
  cache lines. Utilization = useful bytes / (32 * sectors touched).
"""

import math

# --------------------------------------------------------------------------
# 表 0-1 / 表 0-2: the shared hardware constants
# --------------------------------------------------------------------------

HW = {
    #        FP32 TFLOPS  BF16 dense TFLOPS  HBM GB/s   SM   regs/SM  smem KB  thr/SM  warp/SM  blk/SM
    "a100": dict(fp32=19.5, bf16=312.0, bw=2039.0, sm=108, regs=65536, smem=164, tsm=2048, wsm=64, bsm=32),
    "h100": dict(fp32=67.0, bf16=989.0, bw=3350.0, sm=132, regs=65536, smem=228, tsm=2048, wsm=64, bsm=32),
    "4090": dict(fp32=82.6, bf16=165.2, bw=1008.0, sm=128, regs=65536, smem=100, tsm=1536, wsm=48, bsm=24),
}

WARP = 32
SECTOR = 32       # bytes
CACHELINE = 128   # bytes


def roofline(flops, bytes_moved, gpu="h100", prec="bf16"):
    """Return (AI, ridge, attainable TFLOPS, lower-bound time in microseconds)."""
    h = HW[gpu]
    peak = h["fp32"] if prec == "fp32" else h["bf16"]
    ai = flops / bytes_moved
    ridge = peak * 1e12 / (h["bw"] * 1e9)
    attain = min(peak, ai * h["bw"] / 1000.0)
    return ai, ridge, attain, flops / (attain * 1e12) * 1e6


# --------------------------------------------------------------------------
# 第 0 篇 §7: the five roofline accounts
# --------------------------------------------------------------------------

def sec_t0_roofline():
    print("=" * 78)
    print("第 0 篇 §7  roofline 五笔账")
    print("=" * 78)
    cases = []

    n = 2 ** 25
    cases.append(("vecadd N=2^25 fp32", roofline(n, 3 * 4 * n, "h100", "fp32")))

    m = k = nn = 4096
    cases.append(("GEMM 4096^3 bf16", roofline(2 * m * nn * k, 2 * m * k * 2 + nn * k * 4, "h100", "bf16")))
    cases.append(("GEMV decode 4096", roofline(2 * 4096 * 4096, 4096 * 4096 * 2, "h100", "bf16")))

    b, h, s, d = 1, 32, 8192, 128
    f = 4 * b * h * s * s * d
    qkv = 4 * b * h * s * d * 2
    cases.append(("attention flash", roofline(f, qkv, "h100", "bf16")))
    cases.append(("attention naive", roofline(f, qkv + 2 * b * h * s * s * 2, "h100", "bf16")))

    n3 = 256 ** 3
    cases.append(("stencil 256^3 a100", roofline(12 * n3, 2 * 4 * n3, "a100", "fp32")))

    for name, (ai, ridge, attain, us) in cases:
        print(f"  {name:22s} AI={ai:9.4f}  ridge={ridge:8.2f}  attain={attain:9.4f} TFLOPS  t={us:9.3f} us")

    assert abs(cases[0][1][0] - 1 / 12) < 1e-12
    assert round(cases[0][1][3], 1) == 120.2
    assert cases[1][1][0] == 1024.0
    assert round(cases[1][1][3], 1) == 139.0
    assert cases[2][1][0] == 1.0
    assert round(cases[2][1][3], 1) == 10.0
    assert cases[3][1][0] == 4096.0
    assert round(cases[4][1][0], 1) == 124.1
    assert cases[5][1][0] == 1.5
    assert round(cases[5][1][3], 1) == 65.8

    print("\n  脊点（FLOP/Byte）:")
    for g in HW:
        r32 = HW[g]["fp32"] * 1e12 / (HW[g]["bw"] * 1e9)
        rbf = HW[g]["bf16"] * 1e12 / (HW[g]["bw"] * 1e9)
        print(f"    {g:5s} FP32 {r32:7.2f}   BF16 {rbf:7.2f}")
    assert round(HW["a100"]["fp32"] * 1e12 / (HW["a100"]["bw"] * 1e9), 2) == 9.56
    assert round(HW["h100"]["fp32"] * 1e12 / (HW["h100"]["bw"] * 1e9), 2) == 20.0
    assert round(HW["4090"]["fp32"] * 1e12 / (HW["4090"]["bw"] * 1e9), 2) == 81.94
    print()


# --------------------------------------------------------------------------
# 第 1 章: Amdahl
# --------------------------------------------------------------------------

def amdahl(s, p):
    t = s + (1.0 - s) / p
    return 1.0 / t, (1.0 / t) / p


def sec_c01_amdahl():
    print("=" * 78)
    print("第 1 章 §4  Amdahl 表 1-1")
    print("=" * 78)
    for s in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50):
        row = [f"{amdahl(s, p)[0]:8.3f}" for p in (8, 64, 1024)]
        cap = "inf" if s == 0 else f"{1 / s:8.2f}"
        eff = f"{amdahl(s, 1024)[1] * 100:6.2f}%"
        print(f"  s={s:5.2f}  Smax={cap}  P8={row[0]} P64={row[1]} P1024={row[2]}  eff={eff}")

    assert round(amdahl(0.01, 64)[0], 3) == 39.264
    assert round(amdahl(0.05, 1024)[0], 3) == 19.636
    assert round(amdahl(0.25, 64)[0], 3) == 3.821
    assert round(amdahl(0.50, 1024)[0], 3) == 1.998
    assert round(amdahl(0.50, 1024)[1] * 100, 2) == 0.20

    print("\n  习题 1（s=8% → 2%，P=512 vs 4096）:")
    a, b = amdahl(0.08, 512)[0], amdahl(0.02, 512)[0]
    c = amdahl(0.08, 4096)[0]
    print(f"    S(8%,512)={a:.3f}  S(2%,512)={b:.3f}  S(8%,4096)={c:.3f}")
    print(f"    优化串行部分收益 {(b - a) / a * 100:.1f}%   加 8 倍硬件收益 {(c - a) / a * 100:.2f}%")
    assert round((b - a) / a * 100, 0) == 273
    assert round((c - a) / a * 100, 1) == 2.0

    print("\n  习题 2（每次调用都搬数据，是否存在盈亏平衡点）:")
    n = 2 ** 24
    bytes_moved = 3 * 4 * n
    gpu = bytes_moved / 25e9 + bytes_moved / 3350e9
    cpu = bytes_moved / 400e9
    print(f"    GPU {gpu:.4e} s   CPU {cpu:.4e} s   GPU 永远更慢: {gpu > cpu}")
    assert gpu > cpu
    print()


# --------------------------------------------------------------------------
# 第 1/2 章: PCIe round trip
# --------------------------------------------------------------------------

def sec_pcie():
    print("=" * 78)
    print("第 1 章 §7.3 / 第 2 章  PCIe 搬运 vs kernel 时间（vecAdd, N=2^24, fp32）")
    print("=" * 78)
    n = 2 ** 24
    h2d = 2 * 4 * n
    d2h = 4 * n
    pcie_eff = 25e9   # conservative effective Gen4 x16; pages mark this as an assumption
    t_h2d = h2d / pcie_eff
    t_d2h = d2h / pcie_eff
    t_k = 3 * 4 * n / 3350e9
    total = t_h2d + t_k + t_d2h
    print(f"    H2D {h2d / 1e6:7.1f} MB -> {t_h2d * 1e3:6.3f} ms")
    print(f"    kernel        -> {t_k * 1e6:6.1f} us")
    print(f"    D2H {d2h / 1e6:7.1f} MB -> {t_d2h * 1e3:6.3f} ms")
    print(f"    total {total * 1e3:.3f} ms, kernel 占比 {t_k / total * 100:.2f}%")
    assert round(t_h2d * 1e3, 2) == 5.37
    assert round(t_d2h * 1e3, 2) == 2.68
    assert round(t_k * 1e6, 1) == 60.1
    assert round(total * 1e3, 2) == 8.11
    assert round(t_k / total * 100, 2) == 0.74
    print()


# --------------------------------------------------------------------------
# 第 2 章: ceil division and masked tail threads
# --------------------------------------------------------------------------

def sec_c02_grid():
    print("=" * 78)
    print("第 2 章  向上取整除法与尾部浪费")
    print("=" * 78)
    for n, bd in ((20, 8), (1024, 256), (1, 1024), (2 ** 24, 256)):
        blocks = (n + bd - 1) // bd
        threads = blocks * bd
        waste = threads - n
        print(f"    N={n:9d} blockDim={bd:5d} -> grid={blocks:7d} threads={threads:9d} "
              f"masked={waste:5d} waste={waste / threads * 100:6.2f}%")
        assert blocks == math.ceil(n / bd)
    assert (20 + 8 - 1) // 8 == 3 and 3 * 8 - 20 == 4
    print()


# --------------------------------------------------------------------------
# 第 3 章: row-major / col-major and 2D tail waste
# --------------------------------------------------------------------------

def sec_c03_index():
    print("=" * 78)
    print("第 3 章  线性化与 2D 边界浪费")
    print("=" * 78)
    rows, cols = 4, 6
    r, c = 2, 3
    print(f"    {rows}x{cols} 矩阵元素 ({r},{c}): row-major={r * cols + c}  col-major={c * rows + r}")
    assert r * cols + c == 15 and c * rows + r == 14

    m, n, tx, ty = 5, 7, 4, 4
    gx, gy = (n + tx - 1) // tx, (m + ty - 1) // ty
    threads = gx * tx * gy * ty
    print(f"    M={m} N={n} tile={tx}x{ty} -> grid=({gx},{gy}) threads={threads} "
          f"valid={m * n} waste={(threads - m * n) / threads * 100:.1f}%")
    assert (gx, gy) == (2, 2) and threads == 64 and m * n == 35
    assert round((threads - m * n) / threads * 100, 1) == 45.3
    print()


# --------------------------------------------------------------------------
# 第 4 章: occupancy and wave quantization
# --------------------------------------------------------------------------

def occupancy(gpu, threads, regs, smem_kb):
    h = HW[gpu]
    by_reg = h["regs"] // (regs * threads) if regs else h["bsm"]
    by_smem = int(h["smem"] // smem_kb) if smem_kb else h["bsm"]
    by_thr = h["tsm"] // threads
    blocks = min(by_reg, by_smem, by_thr, h["bsm"])
    warps = blocks * threads // WARP
    return blocks, warps, warps / h["wsm"], (by_reg, by_smem, by_thr, h["bsm"])


def sec_c04_occupancy():
    print("=" * 78)
    print("第 4 章  occupancy 四资源取 min")
    print("=" * 78)
    cases = [
        ("a100", 256, 96, 0), ("a100", 256, 64, 0), ("a100", 256, 48, 48),
        ("a100", 1024, 32, 0), ("h100", 128, 128, 64), ("4090", 512, 64, 0),
    ]
    for gpu, thr, regs, smem in cases:
        blocks, warps, occ, limits = occupancy(gpu, thr, regs, smem)
        print(f"    {gpu:5s} thr={thr:5d} regs={regs:4d} smem={smem:3d}KB -> "
              f"limits(reg,smem,thr,blk)={limits} blocks={blocks:2d} warps={warps:2d} occ={occ * 100:6.2f}%")
    assert occupancy("a100", 256, 96, 0)[:3] == (2, 16, 0.25)
    assert occupancy("a100", 256, 64, 0)[:3] == (4, 32, 0.50)

    print("\n  wave quantization（A100, 每 SM 驻留 2 block）:")
    sm, per_sm = HW["a100"]["sm"], 2
    wave = sm * per_sm
    for grid in (216, 220, 432):
        waves = math.ceil(grid / wave)
        print(f"    grid={grid:5d} -> {waves} 波, 有效利用率 {grid / (waves * wave) * 100:5.1f}%")
    assert wave == 216
    assert round(220 / (2 * wave) * 100, 1) == 50.9
    print()


# --------------------------------------------------------------------------
# 第 5 章: tiling traffic and shared-memory bank conflicts
# --------------------------------------------------------------------------

def sec_c05_tiling():
    print("=" * 78)
    print("第 5 章  tiling 访存量与 bank conflict")
    print("=" * 78)
    for n, t in ((4, 2), (1024, 16), (1024, 32), (4096, 32)):
        naive = 2 * n ** 3
        tiled = 2 * n ** 3 // t
        smem = 2 * t * t * 4
        blocks = HW["a100"]["smem"] * 1024 // smem
        print(f"    n={n:5d} T={t:3d}: naive={naive:14d} tiled={tiled:13d} "
              f"reduction={naive / tiled:5.1f}x smem/block={smem:7d}B A100 blocks<={blocks:3d}")
    assert 2 * 4 ** 3 == 128 and 2 * 4 ** 3 // 2 == 64
    assert 2 * 64 * 64 * 4 == 32768 and HW["a100"]["smem"] * 1024 // 32768 == 5

    print("\n  bank 分布（warp 32 线程，bank = (addr/4) % 32）:")
    for label, stride in (("tile[32][32] 列访问", 32), ("tile[32][33] 列访问(padding)", 33)):
        banks = [(t * stride + 3) % 32 for t in range(32)]
        ways = max(banks.count(b) for b in set(banks))
        print(f"    {label:32s} distinct banks={len(set(banks)):2d} max conflict={ways:2d}-way")
        assert (len(set(banks)), ways) == ((1, 32) if stride == 32 else (32, 1))
    print()


# --------------------------------------------------------------------------
# 第 6 章: 32 B sector utilization
# --------------------------------------------------------------------------

def sectors(stride, width=4, offset=0, lanes=WARP):
    touched = set()
    for t in range(lanes):
        addr = (offset + t * stride) * width
        touched.add(addr // SECTOR)
    return len(touched)


def sec_c06_sector():
    print("=" * 78)
    print("第 6 章  warp 访存的 32 B sector 利用率")
    print("=" * 78)
    for width in (2, 4, 8):
        useful = WARP * width
        print(f"  元素宽度 {width} B（有用字节 {useful}）:")
        for stride in (1, 2, 4, 8, 16, 32):
            s = sectors(stride, width)
            print(f"    stride={stride:3d} -> sectors={s:3d} moved={s * SECTOR:5d}B "
                  f"util={useful / (s * SECTOR) * 100:6.2f}%")
    assert sectors(1, 4) == 4 and sectors(2, 4) == 8
    assert sectors(4, 4) == 16 and sectors(8, 4) == 32
    assert sectors(1, 4, offset=1) == 5
    assert round(128 / (5 * 32) * 100, 1) == 80.0
    print()


# --------------------------------------------------------------------------
# 第 7/8 章: halo overhead ratio
# --------------------------------------------------------------------------

def sec_halo():
    print("=" * 78)
    print("第 7/8 章  halo 开销比 (T+2r)^d / T^d")
    print("=" * 78)
    for d in (1, 2, 3):
        for r in (1, 2):
            row = []
            for t in (8, 16, 32, 64):
                ratio = ((t + 2 * r) ** d) / (t ** d)
                row.append(f"T={t:2d}:{ratio:6.4f}")
            print(f"    {d}D r={r}  " + "  ".join(row))
    assert ((8 + 4) ** 3) / 8 ** 3 == 3.375
    assert round(((16 + 4) ** 3) / 16 ** 3, 4) == 1.9531
    assert round(((32 + 4) ** 3) / 32 ** 3, 4) == 1.4238
    assert round(((64 + 4) ** 3) / 64 ** 3, 4) == 1.1995
    t = 1
    while ((t + 4) ** 3) / t ** 3 >= 1.10:
        t += 1
    print(f"    3D r=2 要使额外开销 <10%，需 T >= {t}")
    assert t == 124

    print("\n  3D stencil 的 shared memory 硬约束（fp32, r=2）:")
    for t in (8, 16, 28, 32):
        need = (t + 4) ** 3 * 4
        print(f"    T={t:2d} -> {need:8d} B  A100(164KB) {'OK' if need <= 164 * 1024 else '超限'}"
              f"  H100(228KB) {'OK' if need <= 228 * 1024 else '超限'}")
    assert (32 + 4) ** 3 * 4 == 186624 > 164 * 1024
    print()


# --------------------------------------------------------------------------
# 第 9 章: histogram privatization
# --------------------------------------------------------------------------

def sec_c09_histogram():
    print("=" * 78)
    print("第 9 章  直方图私有化的 atomic 次数账")
    print("=" * 78)
    n, bins, blocks = 2 ** 20, 256, 1024
    print(f"    N={n} B={bins} blocks={blocks}")
    print(f"    朴素 global atomic = {n}")
    print(f"    私有化 global atomic = {bins * blocks}（减少 {n / (bins * blocks):.1f}x）"
          f" + smem atomic = {n}")
    assert n == 1048576 and bins * blocks == 262144
    for b in (256, 4096, 65536):
        smem = b * 4
        print(f"    B={b:6d} 私有副本 {smem:7d} B/block  A100(164KB) "
              f"{'OK' if smem <= 164 * 1024 else '放不下'}")
    assert 65536 * 4 > 164 * 1024
    print()


# --------------------------------------------------------------------------
# 第 10/11 章: reduction and scan work/step counts
# --------------------------------------------------------------------------

def sec_scan():
    print("=" * 78)
    print("第 10/11 章  归约与 scan 的 work / step 计数")
    print("=" * 78)
    for n in (8, 16, 1024, 2 ** 20):
        steps = int(math.log2(n))
        hs_work = n * steps - (n - 1)          # Hillis-Steele inclusive scan
        bl_work = 2 * (n - 1)                  # Blelloch up-sweep + down-sweep
        red_work = n - 1
        print(f"    N={n:8d} steps={steps:2d}  reduction work={red_work:8d}  "
              f"Hillis-Steele work={hs_work:9d}  Blelloch work={bl_work:9d}")
    assert 8 * 3 - 7 == 17 and 2 * 7 == 14
    print("    N=8: Hillis-Steele 17 次加法 / 3 步；Blelloch 14 次加法 / 6 步（2*log2N）")
    print("    work-efficient 的代价是步数翻倍 —— 延迟敏感选 HS，吞吐敏感选 Blelloch")
    print()


# --------------------------------------------------------------------------
# 第 13 章: radix sort passes
# --------------------------------------------------------------------------

def sec_c13_radix():
    print("=" * 78)
    print("第 13 章  radix sort 位宽 → pass 数")
    print("=" * 78)
    for bits in (1, 2, 4, 8, 11, 16):
        passes = math.ceil(32 / bits)
        print(f"    每 pass {bits:2d} bit -> {passes:2d} passes, bin 数 {2 ** bits:6d}, "
              f"每 pass 私有直方图 {2 ** bits * 4:8d} B")
    assert math.ceil(32 / 4) == 8 and math.ceil(32 / 8) == 4 and math.ceil(32 / 11) == 3
    print()


# --------------------------------------------------------------------------
# 第 19 章: collective traffic (conventions shared with
# docs/misc/collective-communication.html)
# --------------------------------------------------------------------------

def sec_c19_collective():
    print("=" * 78)
    print("第 19 章  集合通信每卡线上量（S = 每卡消息字节数）")
    print("=" * 78)
    for p in (2, 4, 8, 16, 64):
        ar = 2 * (p - 1) / p
        ag = (p - 1) / p
        print(f"    P={p:3d}  All-Reduce {ar:6.4f}*S  steps=2(P-1)={2 * (p - 1):4d}"
              f"   All-Gather/Reduce-Scatter/All-to-All {ag:6.4f}*S")
    assert 2 * (8 - 1) / 8 == 1.75
    s = 64 * 1024 * 1024
    w = 2 * (8 - 1) / 8 * s
    print(f"\n    8 卡 S=64 MiB All-Reduce: W={w / 1024 / 1024:.1f} MiB, "
          f"NVLink 450 GB/s 单向 -> {w / 450e9 * 1e6:.1f} us")
    print()


# --------------------------------------------------------------------------
# 第 23 章: three-level GEMM tiling
# --------------------------------------------------------------------------

def sec_c23_gemm():
    print("=" * 78)
    print("第 23 章  GEMM 三级 tile 与算术强度")
    print("=" * 78)
    for bm, bn, bk in ((64, 64, 16), (128, 128, 32), (128, 256, 32), (256, 128, 64)):
        smem = (bm * bk + bk * bn) * 2      # bf16, single stage
        ai = 2 * bm * bn * bk / ((bm * bk + bk * bn) * 2)
        print(f"    CTA {bm:3d}x{bn:3d}x{bk:3d}: smem/stage={smem:7d}B "
              f"AI={ai:7.2f} FLOP/B  H100(228KB) 双缓冲 {'OK' if 2 * smem <= 228 * 1024 else '超限'}")
    assert (128 * 32 + 32 * 128) * 2 == 16384
    assert 2 * 128 * 128 * 32 / 16384 == 64.0

    m = n = k = 4096
    f = 2 * m * n * k
    b = 2 * m * k * 2 + n * k * 4
    print(f"\n    4096^3 bf16: F={f / 1e9:.3f} GFLOP  B={b / 1e6:.3f} MB  AI={f / b:.1f}")
    assert round(f / 1e9, 6) == 137.438953
    assert f / b == 1024.0
    print()


def main():
    sec_t0_roofline()
    sec_c01_amdahl()
    sec_pcie()
    sec_c02_grid()
    sec_c03_index()
    sec_c04_occupancy()
    sec_c05_tiling()
    sec_c06_sector()
    sec_halo()
    sec_c09_histogram()
    sec_scan()
    sec_c13_radix()
    sec_c19_collective()
    sec_c23_gemm()
    print("=" * 78)
    print("全部断言通过：docs/pmpp/ 各章引用的算术与本脚本一致。")
    print("本机无 nvcc / 无 NVIDIA GPU，脚本只做解析与枚举复核，不含任何实测性能。")
    print("=" * 78)


if __name__ == "__main__":
    main()