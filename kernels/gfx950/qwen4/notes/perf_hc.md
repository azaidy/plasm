# perf_hc - gfx950 perf pass: HC norms, LM heads, B=4 Q4_0 GEMV

Timing: VRAM arena, PLASM_PROF=1, median of the repeated launches (ktime.py), old and
new binaries in the same job. Jobs: `test/misc/time_hc.py` (12 rotating buffer sets) and
`test/gemv/time_hc_gemv.py` (one 286 MB weight pool = the real B4 LM head; B1 heads and
GEMVs rotate over disjoint regions, so weights come from HBM like in the engine).

| kernel / case | grid | old us | new us | roofline / floor |
|---|---|---|---|---|
| k_hc_comb_norm B4 shexp | 4096 | 10.40 | 6.14 | dispatch floor ~3.8; 1-WG latency ~4.7 |
| k_hc_comb_norm B4 no-shexp | 4096 | 10.12 | 6.08 | same |
| k_hc_norm 16 groups q8 | 4096 | 10.28 | 5.98 | same |
| k_hc_norm 4 groups no-q8 | 1024 | 6.00 | 4.72 | same |
| k_hc_norm 4 groups q8 | 1024 | 7.96 | 4.72 | same |
| k_hc_norm 1 group q8 (MTP) | 256 | 5.88 | 4.74 | same |
| k_lmhead_q4_0_b4_r128 (248320 rows, 286 MB) | 124160 | 85.8 | 54-56 | 36-48 (6-8 TB/s); now 5.2 TB/s |
| k_lmhead_q4_0_b1_r128 (65536 rows, 75 MB) | 32768 | 56.4 | 18.8 | 10-12; now 4.0 TB/s |
| k_gemv_q4_0_b4_fast 12288 x 2048 (14.2 MB) | 786432 -> 196608 | 15.5 | 10.6 | ~2.4 + fixed ~6.8 |
| k_gemv_q4_0_b4_fast 8192 x 2048 (9.4 MB) | 524288 -> 131072 | 12.2 | 9.2 | ~1.6 + fixed |
| k_gemv_q4_0_b4_fast 2048 x 4096 (4.7 MB) | 131072 -> 65536 | 9.0 | 8.3 | ~0.8 + fixed |
| k_gemv_q4_0_b4_fast 512 x 2048 (0.6 MB) | 32768 -> 8192 | 6.7 | 6.8 | fixed (latency) |

The test-bench numbers are higher than the engine profile for the small GEMVs (cold HBM
weights + single launches); compare old vs new.

## What changed

* k_hc_comb_norm, k_hc_norm (dim == 2048 path): thread t owns 8 contiguous elements; all
  global loads issued at once (was 8-16 serial load/wait round trips per thread; the
  engine's D:HC_NORM grid-256 call reads host-written data, so each round trip was slow
  there: 16-20 us). Sum of squares: wave64 DPP/permlane sum + 4 LDS slots + 1 barrier
  (was an 8-level LDS tree with 9 barriers). Q8_1 block = DPP quad (4 lanes x 8 values):
  local max/sum + 2 quad DPP steps, dwordx2 qs store (was 8 x the 32-lane macro with
  bpermutes). Same per-element math; only the sum-of-squares order differs. k_hc_norm
  keeps the original loop for dim != 2048.
* LM heads: groups of 4 (B4) / 8 (B1) rows, 3 rotating load buffers (12 / 24 rows in
  flight per wave, was 1 row), unpack into U so a buffer is refilled at once; row sums by
  a reduce-scatter (permlane32/16 swaps, bank-masked DPP row_ror 8/4/12, quad allreduce:
  ~2 VALU per value instead of a wave sum per row); running argmax in registers and a
  (value desc, index asc) DPP finish = first index of the max, as the old LDS tree. No LDS.
  Rows past n_rows load row n_rows-1 (no OOB read). Code 3332 / 3700 B (slot 4 KiB).
* k_gemv_q4_0_b4_fast: one wave computes 4 "virtual rows" (2048-element segments; K=4096
  row r half h = vrow 2r+h), all loads at once, x read once per 4 vrows (was once per
  row: x traffic was 8.7x the weight bytes), reduce-scatter as in the LM head, K=4096
  pairs combined with one DPP add. 128 VGPRs. K must be 2048 or 4096 (all main.asm
  callers of the fast path).

## Launch change needed (host, not applied)

k_gemv_q4_0_b4_fast grid: `M*64` -> `ceil(M*K/8192)*64` (block 64, LDS unchanged/unused).
Only call site: main.asm `run_gemv_q4_0_b4`, B_VERIFY == 4 fast path (~line 417):

```
    shl edx,6                   ; old: M * 64
```
->
```
    imul edx,r8d                ; M * K
    add edx,8191
    shr edx,13                  ; ceil(M * K / 8192) WGs (4 vrows each)
    shl edx,6
```
(edx = M, r8d = K there; M*K <= 248320*2048 fits in 32 bits). Test updated
(test/gemv/gemv_test.py q4_0_b4_fast cases pass grid=ceil(M*K/8192)*64).

No kernarg or slot change. LM heads and HC kernels keep their launch shapes.

## Tests (KTEST_REPS=1)

misc: k_hc_norm 3 cases + q8, k_hc_comb_norm B4 shexp / B6 no-shexp (res_hc, out_xn, q8):
11/11 PASS, q8 bit-exact vs own output (0 |dq|=1). gemv: lmhead_b4/1330, /1280,
lmhead_b1/1330, /2560 PASS (idx exact, 0 near ties); q4_0_b4_fast 12288x2048,
2048x4096, 512x2048, 7x2048 PASS (max_rel <= 4.8e-5).

## Left

* GEMV: remaining time is a fixed ~6.8 us latency chain (kernarg -> cold HBM loads ->
  ~270 VALU -> store) + ~3.6 TB/s incremental. An MFMA (v_mfma_i32_4x4x4_16b_i8)
  formulation would halve the VALU work but not the latency chain; not done.
* B1 LM head: 512 WGs = 0.5 wave per SIMD; VGPR-bound at 24 rows in flight. More WGs
  (e.g. 2048 chunks of 32 rows) needs a host + argmax-partials change.
* HC kernels: 16-WG cases sit ~1.3 us above the 1-WG latency (4.7 us); not found.
