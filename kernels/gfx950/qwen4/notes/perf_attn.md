# perf_attn - gfx950 perf pass: GQA decode, GDN delta, conv+delta fusion

Timing: VRAM arena, KTEST_VRAM=1 PLASM_PROF=1, median over repeated launches, first
round dropped. Correctness: KTEST_REPS=1, nrm < 1e-4 against numpy.
Empty-kernel profiler floor on this node: about 4.8 us median.

| kernel / case | old us | new us | roofline / floor |
|---|---|---|---|
| k_gqa_gate_fast B=4 T=512 | 253.10 | 12.38 | KV 2 MiB/layer: < 1 us + floor 4.8 |
| k_gqa_gate_fast B=4 T=2048 | 1000.98 | 15.74 | KV 8 MiB/layer: 1.7 us at 5 TB/s + floor 4.8 |
| k_gqa_gate_fast B=1 T=512 | 259.98 | 11.82 | same |
| k_gqa_gate_fast B=1 T=2048 | 1025.78 | 15.08 | same |
| k_delta128_b4_fast (B=4 verify) | 11.24 | 10.72 | S 2 MiB read + 8 MiB checkpoints: about 2 us |
| k_conv4_silu_b4 + k_delta128_b4_fast | 5.58 + 10.72 = 16.30 | 11.48 (k_gdn_conv_delta_b4) | one dispatch less |

Jobs: `test/gdn/gqa_split_test.py` (KV rotates over 10 layers), `test/gdn/time_gdn_b4.py`
(6 rotated state sets, modes plain / conv / fused).

## k_gqa_gate_fast (rewrite, split-K flash decoding)

* One WG (8 waves, 512 threads) per (token, kv head, 32/64-key chunk): wg = tk*32 + c,
  tk = tok*2 + kvh, L = seq_len + tok. Chunk = 32 keys if 64 < L <= 1024, else 64.
  WGs with t0 >= L exit at once.
* Q (8 heads x 256) is loaded once per WG into LDS. Before this, all 8 waves read the same
  Q lines and L1 contention cost about 3.7 us.
* QK and PV use v_mfma_f32_4x4x1_16b_f32 (f32 in, f32 accumulate: same numerics class as
  the old VALU path). The softmax is computed in all waves from S in LDS.
* nch == 1: the WG writes the final output. nch > 1: each WG stores its O partial and
  M/L with sc1 stores; global_atomic_inc on a per-tk counter (wraps back to 0) selects
  the last WG, which merges all partials, divides by L and applies sigmoid(gate).
* Remaining cost at T=2048 B=4: floor 4.8 + loads 3.4 + QK/softmax/PV 2.6 + multi-chunk
  merge 4.6. The merge is a latency chain (store, atomic, reload, merge). A next step
  is a cluster-free merge with fewer, larger chunks for T > 1024, or a second tiny
  kernel only when the merge is the bottleneck.
* Size 6428 B: it needs an 8 KiB slot.

## k_delta128_b4_fast

* All 4 tokens' q/k/v/b/a are prefetched before the token loop (one wait). The kernel
  is compute bound with one wave per CU (probes: loads only 5.44 us, no stores 9.28,
  1 token 7.16). Same ABI and launch.

## k_gdn_conv_delta_b4 (new: conv4+SiLU+conv-state update folded into delta)

* WG = hv*8 + tile (256 WGs x 4 waves). Each WG computes the conv of the q/k/v channels
  it needs into LDS; conv checkpoints are written once (q/k by hv < 16, tile 0; v by
  every WG for its own channels). The delta core splits the 128 state rows over 4 waves
  (pass A / pass B partials through LDS, 2 barriers per token).
* Kernarg 120 B = delta 96 B + 0x60 conv_state_in, 0x68 conv_w, 0x70 i64 delta from
  S_out[t] to the conv checkpoint of token t. The conv input is qkvz (kernarg +0x10
  minus 32768). ACT_QKV_CONV is not written (no reader after the fusion in the B=4 path;
  k_gdn_norm_gate_q8 reads the pre-norm out at ACT_QKV_CONV + t*32768 + 16384, which
  the kernel still writes).
* Size 3528 B, fits 4 KiB. GDN_NORM_GATE_Q8 is not folded yet: it needs a grid-wide
  sync (last-WG counter per head, kernarg +0x78 is free for the counter pointer);
  estimated gain about 1.5 us per layer.

## New encoders (kernels/c4_extra_attn.inc, verified with llvm-mc)

C4_V_MFMA_F32_4X4X1_F32, C4_GLOBAL_ATOMIC_INC, C4_BUFFER_WBL2_SC1, C4_BUFFER_INV_SC1,
C4_V_MIN_U32, hazard macros C4_HAZ_MFMA (s_nop 7,7,1) and C4_HAZ_VALU_MFMA (s_nop 2).

## Host changes (main.asm / qwen4_consts.inc)

Summary:
* GQA: grid (16*64),64,0 -> (2*32*512),512,40960 (B=1 sites) and (B_VERIFY*16*64),64,0
  -> (B_VERIFY*2*32*512),512,40960; [r9+0x30] = workspace pointer; zero the first 4 KiB of
  the workspace once at init; 8 KiB slot.
* GDN B=4: replace the CONV4_SILU_B4 + DELTA128_B4_FAST pair with one ENQ of
  k_gdn_conv_delta_b4 (256*256),256,5376 with three more kernarg fields.
