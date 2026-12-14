# perf bw (round 2): big Q4_0 B=4 GEMV, GDN conv+delta B=4, Q5_K K=8192

Date 2026-12-12. Base: the B=4 PLE kernels. Engine profiles (PLASM_PROF):
this change ("after") vs the base ("before").

## Results (engine profile, mean us per call, us per MTP step)

| kernel / shape | calls/step | before | after | us/step before -> after |
|---|---|---|---|---|
| Q4_0 B4 2048x4096 (grid 65536) | 40 | 4.85 | 4.10 (LX) | 193.8 -> 164.0 |
| Q4_0 B4 8192x2048 (grid 131072) | 10 | 5.76 | 4.69 (LX) | 57.6 -> 46.9 |
| Q4_0 B4 12288x2048 (grid 196608) | 30 | 7.16 | 6.37 (LX) | 214.7 -> 191.1 |
| Q4_0 B4 512x2048 (grid 8192, old kernel) | - | 4.01 | 3.95 | no change |
| Q5_K K=8192, M=256/260 | 3 + 6.8 | 8.76 / 8.72 | 4.01 / 3.97 (SK) | 85.6 -> 39.2 |
| GDN_CONV_DELTA_B4 | 30 | 7.96 | 5.40 | 238.8 -> 161.9 |

- Sum of the touched kernels: 1410.6 -> 1218.7 us/step (-192).
- Kernel sum 5110 -> 4903 us/step. Span 5408 -> 5203 us/step.
- Text is coherent ("A GPU (Graphics Processing Unit) is a specialized
  electronic circuit ..."). 571 tok/s single prompt, 19 MTP steps, 2.94 tok/step.

ktest bench (cold 300 MB pool, test/gemv/time_bw.py, test/gdn/time_gdn_b4.py):
Q5_K 14.0 -> 7.1 us. GDN 11.48 -> 9.12. Q4 LX 12288: 11.16 -> 10.28,
8192: 9.58 -> 8.68, 2048x4096: 8.78 -> 7.62.

Rooflines at 6.5 TB/s: Q4 14.2 MB = 2.2 us, 9.4 MB = 1.45 us, 4.7 MB = 0.73 us.
Q5_K 1.46 MB = 0.22 us (now at the ~4 us launch floor). GDN: about 2 MiB read
plus 8 MiB S_out writes (4 checkpoints) = about 1.6 us. The brief's 4.5 MB does
not count the 4 S_out checkpoints.

## k_gemv_q4_0_b4_lx (new, slot 0x6A000, 4880 B)

Cause: probes on the old fast kernel. NOVALU 10.34 us, NOX (no x loads) 9.48 us,
full 11.16 us. The x loads (12 or 24 per wave) cost more than the VALU. The
limit is the load-instruction rate per CU, not DRAM.

Design:
- Same math, lane map and reduce-scatter as k_gemv_q4_0_b4_fast.
- WG = 4 waves = 16 vrows. Wave w has vrows 16*wg + 4w .. +3 (clamp to last vrow).
- The WG loads x (4 tokens, K*5/4 B each) one time with coalesced dwordx4
  (bytes 16*tid and 16*tid + 4096) into staging VGPRs v104..135. The x loads
  go before the 8 weight loads. vmcnt(8), ds_write_b128 to LDS [t][nb], barrier.
- Each lane reads its blocks with 5 ds_read_b64 per token and set.
- K=2048 and K=4096 have separate compute code (COMPUTE_GROUP macro, xsel).
- Descriptor (256 thr, 48 B kernarg, 20480 LDS, 176 VGPR, 48 SGPR).
- Launch: grid ceil(M*K/32768)*256, block 256, LDS 5*K. Kernarg unchanged (48 B).

Rejected: G variant (3 groups per wave, 1 wave per SIMD), bench 10.48 / 8.84 /
8.36. Late waves must compute 3 groups after the data arrives (NOVALU-G 9.02).
Source in test/perf_bw/probe/k_gemv_q4_0_b4_g.asm.txt.

## k_gemv_q5k_sk (new, slot 0x6C800, 1916 B)

Split-K Q5_K for K = 8192 only. WG = 4 waves per row. Wave w does super-blocks
8w..8w+7 (4 pairs, same lane layout as k_gemv_q5k). All 28 loads go out at one
time, staged vmcnt(7*(3-p)). Wave sum, then 4 floats in LDS, barrier, wave 0
lane 0 stores. Kernarg = k_gemv_q5k (32 B). Launch grid M*256, block 256, LDS 16.
Descriptor (256, 32, 16, 96 VGPR, 56 SGPR).

## k_gdn_conv_delta_b4 (rewrite, slot 0x6B400, 4584 B)

Same kernarg (120 B) and same outputs. Chunked 4-token delta rule:

    S_t   = g_t S_{t-1} + k_t u_t^T
    w_t   = gamma_t S_in^T k_t + sum_{s<t} D(s,t) (k_s . k_t) u_s
    u_t   = rk_t b_t (v_t - rk_t w_t)
    out_t = rq_t (gamma_t S_in^T q_t + sum_{s<=t} D(s,t) (k_s . q_t) u_s)

The only reductions are the 8 vectors S_in^T k_t, S_in^T q_t and the Gram terms
(|q|^2, |k|^2, k_s.k_t, k_s.q_t). The old kernel had a serial chain per token.
Now there are 2 barriers.

- WG = hv*8 + tile, 4 waves. Wave w has rows 32w..32w+31. Lane L = 16*rho + c:
  column c, rows 32w + 8*rho + i (i = 0..7), S in v32..39. Each load or store
  instruction covers 4 rows x 64 B.
- Phase 0: q/k conv loads, v conv loads (lanes 0..3), then 8 S loads. Gates
  while the loads wait. q/k conv to LDS, Gram slot products, v conv to LDS,
  checkpoints, Gram reduce to LDS. Barrier 1.
- Phase 1: S^T k_t and S^T q_t partials (64 FMA), sum over rho, write to LDS
  (stride 144 B per column, no bank conflicts). Gram sums, rsq, 24 readlane to
  s24..47. Barrier 2.
- Phase 2: per token solve u_t, update S_t, 8 dword stores to S_out[t]; then
  out_t. Wave 0 lanes 0..15 store the pre-norm out.
- LDS 7424 B. Descriptor (256, 120, 7424, 192 VGPR, 100 SGPR).

Probes (bench): empty 5.04, end of phase 0 6.58, phase 1 7.04, before solve
7.38, no S stores 7.78, full 9.12. The S_out stores (8 MiB) cost about 1.6 us,
which is about the bandwidth limit.

## Host changes (exact)

- qwen4_consts.inc: KSLOT_GDN_CONV_DELTA_B4 0x62000 -> 0x6B400 (5 KiB).
  New KSLOT_GEMV_Q4_0_B4_LX 0x6A000 (5 KiB), KSLOT_GEMV_Q5K_SK 0x6C800 (2 KiB).
  0x6D000-0x6E000 is free. 0x62000 (4 KiB) is free now.
- main.asm:
  - INCBIN_K bk_gemv_q4_0_b4_lx, bk_gemv_q5k_sk; LOAD_K for both.
  - run_gemv_q5k: `cmp r8d,8192 / je .q5k_sk`; `.q5k_sk: shl edx,8; add rdi,
    KSLOT_GEMV_Q5K_SK; mov ecx,256; mov r8d,16; jmp kfd_enqueue`
    (`mov r9d,r10d` moved before the cmp).
  - run_gemv_q4_0_b4 .q4_fast: after `imul edx,r8d`: `cmp edx,(4096*2048) /
    jae .q4_lx`; `.q4_lx: add edx,32767; shr edx,15; shl edx,8; add rdi,
    KSLOT_GEMV_Q4_0_B4_LX; mov ecx,256; imul r8d,r8d,5; jmp kfd_enqueue`.
    Calls with M*K < 4096*2048 (512x2048, grid 8192) keep the old kernel.
  - GDN ENQ LDS 5376 -> 7424.
- Makefile: KERNELS += k_gemv_q4_0_b4_lx k_gemv_q5k_sk.
  kernels/Makefile.gemv: GEMV_KERNELS += k_gemv_q5k_sk k_gemv_q4_0_b4_lx.
- No new encoder macros.

## Tests

- test/gemv/perf_bw_test.py (new): q5k_sk {260,256,3}x8192; q4f (old fast
  kernel at all run_gemv_q4_0_b4 shapes and tails); q4lx (12288x2048,
  8192x2048, 2048x4096, 512x2048, 12300x2048, 4097x4096, 6200x4096, 7x2048,
  5x4096). ALL PASS: q5k_sk max_rel <= 1.3e-5, q4f / q4lx max_rel <= 5.5e-5.
- test/gdn/gdn_fused_test.py (LDS 7424): ALL PASS. S_out nrm <= 1.7e-7,
  pre-norm out nrm <= 1.9e-7, conv checkpoints exact, q8 0 mismatches.
- RDNA verify 0 invalid, reasm_check 0 mismatches, dot_haz_check 0 for the
  new kernels.
- Timing: test/gemv/time_bw.py (what=q5k modes row/sk; what=q4f modes v4/lx),
  test/gdn/time_gdn_b4.py. Profile analysis: test/perf_bw/prof_bw.py.
  Old binaries in test/perf_bw/base/, probes in test/perf_bw/probe/.

## What is left

- Q4 LX: the VALU is partly exposed (about 1 us at 12288x2048). Options:
  v_pk_fma_f32 for the scale step, fewer VALU per block.
- GDN: the S_out store bandwidth and the phase-0 load latency are the limit.
- Q5_K SK: at the launch floor.
- kernels/build/k_gemv_q4_0_b4_g.bin is a stale probe binary (not used). It can
  be deleted.
