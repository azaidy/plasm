# perf pass: shared-expert gate/up/SwiGLU fusion + GQA K/V dual GEMV (B = 4 verify)

Two new kernels. They remove 90 dispatches per MTP step (965 -> 875).

| kernel | replaces (per layer) | launch (grid / block / lds) | slot |
|---|---|---|---|
| k_shexp_gu_swiglu_b4 | shexp gate GEMV + up GEMV (k_gemv_q4_0_b4_fast, grid 8192 each) + k_swiglu (q8 mode) | (M/32)*1024 = 16384 / 1024 / 11264 | KSLOT_SHEXP_GU_SWIGLU_B4 0x64000 (3080 B) |
| k_gemv_q4_0_b4_dual | GQA K GEMV + V GEMV (k_gemv_q4_0_b4_fast, grid 8192 each) | 2*ceil(M/4)*64 = 16384 / 64 / 0 | KSLOT_GEMV_Q4_0_B4_DUAL 0x65000 (2428 B) |

## Design

* Shared body `kernels/gemv_q4_0_b4_k2048_body.inc`: the K = 2048 path of
  k_gemv_q4_0_b4_fast (one wave64 = 4 rows x 4 tokens, lane = Q4_0 block, same per-block math,
  same reduce-scatter). Split into SETUP / ISSUE_W / ISSUE_X / COMPUTE macros so that a caller
  can fill the x registers from LDS. The f32 row sums are bit-identical to the FAST kernel.
* k_shexp_gu_swiglu_b4: one WG = 16 wave64 = one 32-row Q8_1 output block for all 4 tokens.
  Wave w: matrix w >> 3 (gate / up), rows 32 wg + 4 (w & 7) .. +3. Waves 0..3 read x (one token
  each, 10 KiB per WG) and stage it in LDS (qs 16-B aligned); all waves read x from LDS (the
  first version read x from global in all 16 waves: 11.9 us in the ktest timing, LDS staging:
  10.8 us). Row sums go to LDS [mat][tok][32]; waves 0, 1 then run the k_swiglu instructions
  (one token per 32-lane half) and WAVE64_QUANT_Q8_1 (the k_swiglu quantizer). Output: Q8_1
  block (t * M + r) >> 5 (token stride M/32 * 40 = 640 B) = what the shexp down GEMV reads.
  Optional f32 g / u stores (kernarg y_g / y_u, 0 = off; the engine passes 0).
  Needs M % 32 == 0 and K == 2048.
* k_gemv_q4_0_b4_dual: k_gemv_q4_0_b4_fast K = 2048 + a second (y, W) pair at kernarg
  +0x30 / +0x38; WGs >= ceil(M/4) use the second pair. Same per-WG work as FAST.

Kernarg of k_shexp_gu_swiglu_b4 (64 B): +0x00 y_g, +0x08 W_gate, +0x10 x_q8_1, +0x18 M,
+0x1C K, +0x20 y_stride, +0x24 x_stride, +0x28 W_up, +0x30 y_u, +0x38 out_q8.

## Correctness (test/gemv/shexp_test.py, job shexp, KTEST_REPS=1)

Each case runs the old chain (FAST gate + FAST up + k_swiglu, as main.asm) and the new
kernel on the same inputs. All PASS:

* fused M=512 (engine shape, with and without f32 out), M=96 (3 WGs, x stride 2624),
  M=64 (y_stride gap): g, u vs float64 reference max_abs <= 7.4e-7 (nrm rule 1e-4 * sum|terms|);
  g, u bit-exact vs the chain; Q8_1 bit-exact vs the chain (0/64 blocks differ); Q8_1 vs a
  numpy quant of silu(g)*u: max |dq| = 0, d rel 2e-7, s exact. Guards and gaps untouched.
* dual M=512 and M=514 (tail, gaps): max_abs <= 7.6e-7, bit-exact vs two FAST launches.
* reasm_check.py: 0 mismatches; dot_haz_check.py: 0 dot hazards; rdna.py: 0 invalid.

## Timing

ktest VRAM timing (test/gemv/time_shexp.py, 320 MB rotating weight pool, median us; ktest
adds about 3 us per dispatch over the engine):

| kernel | median us |
|---|---|
| k_gemv_q4_0_b4_fast M=512 K=2048 (gate, up, K, V) | 6.98 |
| k_swiglu N=2048 q8 | 5.96 |
| k_shexp_gu_swiglu_b4 | 10.80 (chain 2 x 6.98 + 5.96 = 19.92) |
| k_gemv_q4_0_b4_dual | 6.72 (old 2 x 6.98 = 13.96) |

Engine profile (PLASM_PROF, 20 MTP steps, before = the B=4 PLE base):

| | before n/step, us/step (mean) | after n/step, us/step (mean) |
|---|---|---|
| GEMV_Q4_0_B4_FAST grid 8192 | 100, 400.5 (4.01) | 0 |
| SWIGLU grid 2048 | 40, 163.5 (4.09) | 0 |
| SHEXP_GU_SWIGLU_B4 | - | 40, 269.8 (6.74) |
| GEMV_Q4_0_B4_DUAL | - | 10, 39.8 (3.98) |
| touched total | 564.0 | 309.6 (-254.4) |
| per step (span) | 5408 us, 965 dispatches, kernel sum 5110 | 5154 us, 875 dispatches, kernel sum 4864 |

Text stays coherent (default GPU prompt), 543.68 tok/s on that run (the one-prompt speed line
is not the 16-prompt benchmark).

Roofline: gate + up = 1.18 MB per layer -> 0.18 us at 6.5 TB/s; K + V the same. Both are
latency / dispatch bound: the dual kernel is at the dispatch floor (3.98 us), the fused kernel
is 2.7 us above it.

## Why the fused kernel is 6.7 us and what is left

The 32-row quant block forces all 64 rows (gate + up) x 4 tokens of a block into one WG, so
only M/32 = 16 WGs (16 CUs) run: per CU 74 KB of weights and 16 x ~270 VALU instructions
(4 waves per SIMD), against one wave per CU in the FAST GEMV. Options, not done here:

* cross-WG merge: 256 one-wave WGs (FAST-like), f32 row sums stored with sc1, a per-block
  device-scope atomic_inc counter (as k_gqa_gate_fast) selects the last WG, which does
  SwiGLU + quant. Load / compute at FAST cost; adds a store -> atomic -> reload chain
  (k_gqa_gate_fast measured its merge chain at a few us) and a zeroed counter area on the host.
  Gain uncertain (0 .. 1.5 us per layer).
* split the 4 tokens over 2 WGs (32 WGs, 8 waves): about half the VALU per CU, the weights
  are read twice (second read mostly from MALL). Estimated 0.5 .. 1 us per layer.
* Q in the same dispatch as K + V: k_gemv_q4_0_b4_dual could take a third (y, W, M, y_stride)
  set (Q: M = 8192, y stride 32768); saves 10 more dispatches per step (~40 us).
