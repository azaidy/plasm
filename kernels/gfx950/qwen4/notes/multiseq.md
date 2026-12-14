# Multi-sequence decode (c = 64) for Qwen4-35B-A3B on MI355X: design

Date 2026-12-12. Base: the B=8 verify build mode. Target benchmark:
ISL 1024 / OSL 1024, 64 sequences at the same time (c = 64), greedy.

## 1. Summary

- Today one sequence decodes at about 670 tok/s with MTP. The step is at the
  launch floor: about 650 dispatches per verify pass and most kernels run near
  the 4 us floor. DRAM and MFMA are mostly idle.
- At c = 64, one decode step reads the weights once for all 64 rows. The
  per-sequence state (GDN state, KV) is read once for each sequence.
- Estimate (Section 5) for one c = 64 decode step without MTP: about 32 GB of
  DRAM traffic. That is 4.9 ms at 6.5 TB/s, or about 6.5 ms at a realistic 75 %.
  The result is 9.8k to 13k tok/s in total (150 to 200 tok/s per sequence).
- With MTP (4 rows per sequence, 256 rows per step), the same model gives about
  16k to 28k tok/s. The upper value needs the GDN "deferred commit" (Section 4.4).
- The prefill must be batched. Token by token, 64 x 1024 tokens take about 7.5
  min. A batched prefill on MFMA needs about 0.3 to 1 s.
- Order of work: Section 7. The first prototype (Section 8) runs N sequences
  in one step with the existing B = 1 kernels and a grid y dimension for the
  sequence.

## 2. Per-sequence state

Sizes are for the existing formats (F32 state, F32 KV). Q4_MAX_SEQ = 2048 is
exactly ISL + OSL. With MTP the verify can write up to 3 positions past the
end, so the limit must go to at least 2052 (2112 for alignment).

| state | layout today | per sequence |
|---|---|---|
| GDN recurrent state | 30 layers x 32 heads x 128 x 128 x F32 | 60 MiB |
| GDN conv state | 30 x 3 x 8192 x F32 | 2.9 MiB |
| PLE conv state | 9 x 8192 x F32 | 288 KiB |
| KV cache, 10 GQA layers + MTP layer | 11 x 2048 pos x 2 heads x 256 x F32, K and V | 88 MiB (44 + 44) |
| token history | u32[2048] | 8 KiB |
| activations (B <= 8 rows) | ACT_* block | about 18 MiB |
| MTP checkpoints (B = 4) | today 7 + 4 slots of 64 MiB | 704 MiB |

- Without MTP: one GDN slot (64 MiB) + KV (88 MiB) + activations (18 MiB) =
  about 170 MiB per sequence. 64 sequences: about 10.6 GiB.
- With MTP and today's checkpoint ring: about 870 MiB per sequence, 54 GiB for
  64. With the deferred commit (Section 4.4): 2 slots, about 300 MiB per
  sequence, 19 GiB for 64.
- Weights: shard 1 is 22 GiB and the Engram table is 11.5 GiB, plus the Q4_0
  repack buffer of 1.1 GiB. Total VRAM for c = 64 with MTP: 70 to 90 GiB of 288 GB.
- The Engram (PLE) table is shared. Only the history (token history and PLE
  conv state) is per sequence.

## 3. Bytes that one decode step reads (engine formats)

| group | tensors | bytes per step |
|---|---|---|
| dense, Q4_0 repack | attn_qkv_gate, ssm_out, attn_q/k/v/output, shexp | 790 MB |
| dense, Q8_0 | hc_* down/up (4 per layer) | 360 MB |
| LM head, Q4_0 | output.weight | 286 MB |
| routers, BF16 | ffn_gate_inp | 41 MB |
| MoE, all experts | gate/up Q4_K / Q5_K / IQ4_XS, down Q5_K / Q6_K | 20.1 GB (1.96 MB per expert per layer) |
| MoE, 8 experts of 1 token | | 630 MB |

- Dense + LM head + routers: about 1.48 GB per step. This group is the same
  for 1 row and 256 rows, if the kernels read each weight once.
- MoE: unique experts per layer grow with the rows. With uniform routing, the
  unique count is U(n) = 256 (1 - (1 - 8/256)^n). U(8) = 57, U(64) = 222,
  U(256) = 256. Measured with 8 rows of one sequence (B = 8 verify): 30. Real
  routing is skewed and correlated, so the uniform U(n) is an upper bound.

## 4. The batched step

### 4.1 Rows

- B = sum of rows over the sequences. Without speculation: 64 x 1 = 64 rows.
  With MTP K = 3: 64 x 4 = 256 rows.
- Row r belongs to sequence s(r) at position p(r). The positions are different
  for each sequence. A row table (seq, pos, state base) on the GPU drives the
  per-sequence kernels.
- Weight kernels (dense and MoE) see only rows. They do not care about the
  sequences.

### 4.2 Dense projections become GEMMs

- Shapes (M x K): qkv_gate 12288 x 2048, ssm_out 2048 x 4096, attn_q 8192 x
  2048, attn_k/v 512 x 2048, attn_out 2048 x 4096, hc down 260 x 8192, hc up
  8192 x 256, shexp gate/up 512 x 2048, shexp down 2048 x 512, LM head 248320
  x 2048, router 256 x 2048.
- Today the activations are quantized to Q8_1 (int8 + scale per 32) and the
  kernels do int8 dot products (DP4A) against Q4_0 / Q8_0 weights. An int8
  MFMA (v_mfma_i32_16x16x64_i8 / 32x32x32_i8, same rate as FP8, about 3500
  TOPS peak) gives the same integer dot product per 32-block. The float
  scale and sum order is under our control. So a GEMM can keep the numerics
  of the GEMV per row (bit-identical if the block sum order is kept).
- Plan: one GEMM kernel family. A tile of 32 or 64 rows x 128 or 256 output
  columns per workgroup. The weights stream once from DRAM. Q4_0 is unpacked
  to int8 in registers or LDS. Accumulate with i32 MFMA per Q4_0 block, then
  scale by d_w * d_x in F32.
- FLOPs per token: about 3.3 G MAC (dense 2.25 G of which LM head 0.5 G, MoE
  1.0 G). At 64 rows: 0.42 TFLOP per step. At 256 rows: 1.7 TFLOP per step.
  At 40 % of the int8 peak this is 0.3 ms (64 rows) and 1.2 ms (256 rows). The
  step stays bound by memory, not by compute.

### 4.3 MoE becomes a grouped GEMM

- Router (BF16, 256 x 2048) for all rows, top-8 per row.
- A sort kernel makes, for each expert, the list of (row, slot, weight). It
  also makes a compact list of the experts that have rows.
- gate/up: one workgroup per (expert, column tile). It reads the expert
  weights once and does all rows of that expert (2 to 30 rows at c = 64; 8 to
  60 rows at 256). K-quant (Q4_K / Q5_K / IQ4_XS) is unpacked to int8 with the
  per-sub-block scales; the min term of Q4_K / Q5_K is added per sub-block
  with the row sums of x (the method of the existing kernels).
- SwiGLU, quantize to Q8_1, then down (Q5_K / Q6_K) the same way, with a
  scatter-add of weight x output into the row outputs. Sum order per row:
  fixed by slot order (deterministic and independent of the other rows). This
  fixes the batch dependence of today's dedup kernels (the B = 8 report:
  k_moe_dn_*_b128 sums in an order that depends on the other rows).
- Bytes: U(n) x 1.96 MB per layer. 17.4 GB at 64 rows and 20.1 GB at 256 rows
  (upper bounds).

### 4.4 Per-sequence attention and GDN delta rule

- GQA attention (10 layers, 16 q heads, 2 KV heads, head dim 256): each
  sequence reads its own KV. Bytes per position: 4 KiB per layer (F32 K + V),
  40 KiB for 10 layers. At an average context of 1536 (ISL 1024 + half of
  OSL): 60 MiB per sequence per step, 3.9 GiB for 64. The rows of one sequence
  (1 or 4 with MTP) share the KV reads. One dispatch for all sequences: grid
  = (sequences x KV heads x context splits), with a split-K reduce.
- GDN (30 layers, 32 value heads, 128 x 128 F32 state): each step reads the
  state and writes it back: 120 MiB per sequence, 7.5 GiB for 64. Compute is
  small (about 0.25 GFLOP per sequence per step). One dispatch for all
  sequences: grid = (sequences x heads x tiles).
- With MTP, today's kernel writes 4 checkpoints of the state (one per row) so
  the host can roll back. That is 60 MiB read + 240 MiB written per sequence:
  20 GB per step at c = 64. That alone is 3.1 ms.
- Deferred commit (proposal): keep the state of the last accepted position in
  memory. Each verify writes only the rank-1 terms of its 4 rows (k_t, u_t
  and the gate g_t; about 128 KiB per sequence for all layers), not the state.
  The next step reads the old state, applies the accepted terms in the same
  order (S_t = g_t S_{t-1} + k_t u_t^T), runs the new rows, and writes the
  committed state once. Traffic per step: the same as without MTP. Numerics:
  the same recurrence in the same order, so bit-identical results are possible.

### 4.5 Other per-row work

- HC (hyper-connections, 4 x 2048 residual streams): per-row, small GEMMs
  (260 x 8192 and 8192 x 256, Q8_0). They go to the dense GEMM family.
- Residual streams and other activations: about 10 MB per row per step (read
  + write). 0.6 GB at 64 rows, 2.5 GB at 256 rows. Fusion of the norms and the
  quantize steps into the GEMM prologue and epilogue cuts this.
- PLE / Engram: lookups of 16 x 72 B per row and layer 1 only. Small.

## 5. Roofline for one c = 64 decode step

DRAM at 6.5 TB/s. "Real" assumes 75 % of the peak bandwidth.

| item | no MTP (64 rows) | MTP K = 3 (256 rows) |
|---|---|---|
| dense + LM head + router | 1.48 GB | 1.48 GB |
| MoE experts | 17.4 GB | 20.1 GB |
| GDN state | 8.1 GB | 8.1 GB (deferred commit) / 20 GB (today) |
| KV (F32, avg context 1536) | 4.2 GB | 4.2 GB |
| activations | 0.6 GB | 2.5 GB |
| MTP drafter (3 draft passes, 64 rows each) | - | 1.8 GB |
| total | 31.8 GB | 38.2 GB / 50 GB |
| time at 6.5 TB/s | 4.9 ms | 5.9 ms / 7.7 ms |
| time at 75 % | 6.5 ms | 7.8 ms / 10.3 ms |
| tokens per step | 64 | 64 x 2.54 = 163 |
| tok/s (6.5 TB/s / 75 %) | 13.1k / 9.8k | 27.6k / 20.8k (deferred), 21.1k / 15.8k (today) |

- Compute (Section 4.2) is below the memory time in all columns.
- Launch floor: today about 650 dispatches per pass. At about 2 to 4 us of
  ramp and drain each, that is 1.3 to 2.6 ms per step. The c = 64 kernels must
  be fewer and larger (fusion; at most about 300 dispatches per step).
- bf16 KV and bf16 GDN state would cut 6 GB per step (about 1 ms). Both change
  the numerics; they need an accuracy check. Not in the plan.
- Benchmark estimate (ISL 1024 / OSL 1024, c = 64, no MTP): prefill 0.3 to
  1 s + 1024 steps x 6.5 ms = 6.7 s. About 8.5k output tok/s for the whole
  run, about 150 tok/s per sequence.

## 6. Prefill (64 x 1024 tokens)

- Today the prefill runs one token at a time (qwen4_forward_token, one host
  sync per token, about 6.8 ms). 65536 tokens take about 7.5 min. This is not
  usable for the benchmark.
- A batched prefill uses the same GEMM family (Section 4.2) with 1024 to 65536
  rows. FLOPs: about 6.6 GFLOP per token, 430 TFLOP for 64 x 1024 tokens. At
  30 to 40 % of the int8 MFMA peak: 0.3 to 0.4 s.
- MoE at prefill: all experts get many rows (about 2048 rows per expert for
  64 x 1024 tokens). Grouped GEMM, compute bound.
- GDN at prefill: chunked delta rule. The existing B = 4 kernel already uses
  the chunk form (Gram terms + S_in^T k). Chunks of 64 tokens with MFMA for
  the 64 x 64 and 64 x 128 products. About 96 GFLOP per sequence.
- Attention at prefill: causal flash attention per sequence, 10 layers.
  About 86 GFLOP per sequence.
- The prefill can run 8 or 16 sequences at a time, to limit the activation
  memory (1024 rows x about 0.3 MB of activations per row).

## 7. Order of work

1. P0 (prototype, Section 8): multi-sequence state layout, N sequences in one
   step with the B = 1 kernels, one dispatch per kernel for all sequences.
   Correct per sequence. Timing at N = 8 to 64.
2. P1: dense GEMM family (int8 MFMA, Q4_0 and Q8_0 weights, 16 to 256 rows)
   for the projections, HC and LM head. Largest single gain after P0 (the
   dense weights are read once instead of N times).
3. P2: MoE route sort + grouped GEMM (K-quants).
4. P3: GDN and attention kernels that take a row table (any mix of sequences
   and positions). This removes the "same position" limit of P0.
5. P4: batched prefill (GEMMs of P1/P2, chunked GDN, flash attention). The
   benchmark needs it.
6. P5: MTP at c = 64: 4 rows per sequence, per-sequence acceptance on the GPU,
   GDN deferred commit.
7. P6: fusion to cut the dispatch count; the host loop without a sync per step.

## 8. Smallest first prototype (P0)

- Build mode -DN_SEQ=64 (the default build does not change). Each sequence
  has its own copy of the state block (GDN slot, KV, activations, token
  history) at g_state + s x SEQ_STRIDE.
- The step is qwen4_forward_token (the B = 1 path, greedy, no MTP), with the
  embedding and the PLE lookup on the GPU (k_tok_embed, k_ple_lookup).
- Each dispatch has grid y = N. A 7-instruction entry stub per kernel adds
  workgroup_id_y x KA_STRIDE to the kernarg pointer. The host writes N
  kernarg copies; in copy s, each pointer into the state block of sequence 0
  gets + s x SEQ_STRIDE. No kernel source changes: each sequence runs exactly
  the code of the single-sequence path, so the result per sequence is
  bit-identical to a run with N = 1.
- All sequences have the same prompt length (synthetic prompts), so all
  sequences have the same position. The prompts go through the same batched
  step (one token per sequence per step).
- What it shows: correctness per sequence, the dispatch count per step (the
  same as for one sequence), and the step time at N = 8 to 64. The weights
  are still read once per sequence (from DRAM or from the 256 MB MALL), so
  the step time is not the target. P1 (batched dense GEMM) is the next step.

## 9. Prototype results (2026-12-12)

All runs: one MI355X, synthetic prompts (38 tokens; sequence s replaces
prompt tokens 3 and 4 with tok[3] + s / 10 and tok[3] + s % 10), greedy, 32
generated tokens per sequence. The prompt goes through the same batched step
(38 steps). "Decode" = the last 31 steps. tok/s = N x 31 / decode time.

### 9.1 Build modes

`make build/qwen4_kfd_ns<N>_b<B>_g<G><NSX> N_SEQ=<N> [NS_BASE=<B>] [NS_GEN=<G>] [NS_DEFS=.. NSX=..]`

| mode | flags | what runs once for all sequences | per group of 4 | per sequence |
|---|---|---|---|---|
| P0 | NS_DEFS=-DNS_NOBN | - | - | all kernels (grid y = N, entry stub, kernarg copies) |
| BN (default) | - | Q4_0 GEMVs with K = 2048 / 4096 (QKV, O, GDN in/out, shared expert, LM head): k_gemv_q4_0_b4_lx -DBN | Q8_0, BF16 and the other Q4_0 GEMVs (B = 4 kernels, row stride = state block) | MoE (B = 1 kernels), GDN, attention, norms, HC, router |
| M4 | NS_DEFS=-DNS_MOE4 (N = 4 k) | as BN | as BN + MoE of the B = 4 verify path (dedup, k_moe_gu_*_b128, k_moe_dn_*_b128) | as BN without the MoE GEMVs; k_ns_g4 gather / scatter |

The default build (no N_SEQ) does not change: .text / .data / .rodata of
qwen4_kfd, kfd.o and the 79 kernel binaries are byte-identical to the base.

### 9.2 Correctness

- P0 and BN: reference = the N = 1 build of the same mode with NS_BASE = s.
  The 32 token ids of sequence s in the N-sequence run must be equal.
  Checked: s = 0..7 at N = 8, 16, 32, 64; s = 13 at N = 16, 32, 64; s = 37
  and 63 at N = 64. P0: 37 of 37 equal. BN: 37 of 37 equal.
- M4: the dedup order (and so the summation order of the down projection)
  depends on the 4 sequences of the group. Reference = the N = 4 build with
  NS_BASE = 4 g (the same group alone). Checked: groups 0 and 1 (s = 0..7) at
  N = 8, 16, 32, 64; group 3 (s = 12..15) at N = 16, 32, 64; group 15
  (s = 60..63) at N = 64. 48 of 48 sequences equal.
- BN, M4 and P0 differ from each other after about 5 to 10 tokens (B = 4 and
  B = 1 kernels sum in a different order). All texts are fluent.

### 9.3 Timing (decode, ms per step and tok/s for all sequences)

| N | P0 ms | P0 tok/s | BN ms | BN tok/s | M4 ms | M4 tok/s |
|---|---|---|---|---|---|---|
| 1 | 5.27 | 189 | 4.60 | 217 | - | - |
| 4 | - | - | - | - | 4.89 | 818 |
| 8 | 9.13 | 875 | 7.10 | 1126 | 5.84 | 1370 |
| 16 | 13.9 | 1151 | 10.6 | 1506 | 7.90 | 2026 |
| 32 | 23.3 | 1371 | 17.5 | 1828 | 12.1 | 2653 |
| 64 | 43.0 | 1488 | 31.3 | 2045 | 20.7 | 3088 |

BN, N = 64, profile (PLASM_PROF, 31.9 ms per step, 1158 dispatches per step):

| group | ms per step |
|---|---|
| MoE expert GEMVs (B = 1 kernels, per sequence) | 16.6 |
| dense Q4_0 GEMVs (BN) | 5.9 |
| HC Q8_0 GEMVs (B = 4 per group) | 2.75 |
| GDN delta rule (per sequence) | 2.2 |
| GQA attention (per sequence) | 1.0 |
| other small kernels (per sequence, 4 us each) | 3.4 |

M4 against BN, N = 64, PLASM_PROF. Both columns use the same kernel
grouping. This grouping is a little different from the table above: here
"MoE" has only the expert GEMVs, and the per-sequence MoE helper kernels
are in "other".

| group | BN ms per step | M4 ms per step |
|---|---|---|
| step span | 31.9 | 21.5 |
| dispatches per step | 1158 | 1198 |
| MoE expert GEMVs (BN: B = 1 per sequence; M4: b128 per group) | 14.2 | 5.77 |
| k_ns_g4 gather + scatter (M4 only) | - | 0.33 |
| dense Q4_0 GEMVs (BN) | 5.88 | 5.89 |
| HC Q8_0 GEMVs (B = 4 per group) | 2.89 | 2.90 |
| GDN delta rule | 2.19 | 2.17 |
| GQA attention | 1.03 | 1.04 |
| other GEMVs (B4 Q4_0, BF16) | 1.04 | 1.08 |
| other small kernels (incl. router, dedup) | 4.69 | 2.35 |

All of the M4 gain (10.4 ms per step at N = 64) is in the MoE. The b128
kernels decode each weight one time for 4 rows, and the per-sequence MoE
helper kernels are not necessary. The other parts of the step do not change.

### 9.4 Grouped MoE with the B = 1 kernels: no gain (not in the repo)

Three versions of a grouped MoE (one dispatch for all sequences; the B = 1
super-block code per (expert row, pick); per-pick f32 output, then a
per-sequence reduce) were built and checked (s = 0 and 1 equal to the N = 1
reference of the same build). All were slower than BN:

| version | N = 8 ms | N = 64 ms |
|---|---|---|
| BN (per-sequence B = 1 MoE) | 7.10 | 31.3 |
| v1: one wave per (expert, row) for all 256 experts, loop over the picks | 12.0 | 34.7 |
| v2: active experts only, one wave per (expert, 8 to 32 rows) | 8.31 | 70.6 |
| v3: picks sorted by expert (scan kernel), one wave per (pick, row) | 8.01 | 35.8 |

- Why: the B = 1 MoE GEMV is not bound by DRAM. It is bound by the VALU work
  per weight (about 60 instructions per 512 weights for one x: header unpack,
  scale math, 2 dot4) and by the latency per super-block. Reading a weight
  once instead of 2.3 times (N = 64) does not cut this work. v2 has fewer,
  longer waves: the latency chain gets longer (70.6 ms).
- What helps: decode the weights once and use them for several rows. The
  B = 4 verify kernels (k_moe_gu_*_b128, k_moe_dn_*_b128) do this for 4 rows
  (M4: 31.3 -> 20.7 ms at N = 64). The next step is the same for 16 to 64 rows
  (MFMA, P2 in Section 7).
- The code of v3 (list, scan, sorted picks) is not in the repo; a grouped
  MFMA MoE can use its pick list.

### 9.5 Open problems

- MoE (M4) still decodes each expert row once per group of 4 rows. A grouped
  MFMA kernel over all 64 rows (P2) is the next large gain.
- Dense GEMVs: BN reads W once but runs the B = 4 dp4a code per 4 rows. An
  int8 MFMA GEMM (P1) cuts the VALU work.
- GDN, attention, norms, HC, router: one dispatch per kernel with grid y = N,
  each sequence its own workgroups. Small kernels stay at about 4 us.
- All sequences have the same position (same prompt length); the GDN and
  attention kernels do not take a per-row position table yet (P3).
- The host writes N kernarg copies per dispatch (up to 64 x 128 B): about
  1158 dispatches per step x N copies. Not yet measured as a cost.
- The prefill uses the same one-token step (P4 is not done).
- Prompts are synthetic; no tokenizer per sequence.
- M4 needs N = 4 k. Its token ids are a function of the group of 4 (dedup
  order), so its reference is an N = 4 run of the same group, not N = 1.

## 10. P1: int8 MFMA for the dense GEMVs (2026-12-12)

Build: `NS_DEFS="-DNS_MOE4 -DNS_MF"` (N = 16, 32, 64). The default build and
the other N_SEQ modes do not change (default: .text / .data / .rodata,
kfd.o and the 79 kernel binaries byte-identical to the N_SEQ prototype of Section 9).

### 10.1 Kernels (v_mfma_i32_16x16x32_i8; tile = 16 rows x 16 sequences)

- k_gemv_q4_0_mf: replaces the BN Q4_0 GEMV for large M (all M at N = 64
  above 4096; M > 16384 at N = 16 / 32). WG = 64 rows x 16 tokens. W rows go
  in coalesced (dwordx4 per row) and through LDS to the MFMA layout.
- k_gemv_q4_0_mfc: the same math for small M. WG = 16 rows x 16 tokens, one
  wave per chunk of 16 blocks (4 waves for K = 2048, 8 for K = 4096); wave 0
  adds the chunk results. More WGs, shorter chain per WG.
- k_gemv_q8_0_mf: hc_up (Q8_0, K = 256), was k_gemv_q8_b4_k256 per group of 4.
- Same bits: the integer block dot is exact; the float ops per block and the
  sum tree over the blocks are the same as in the dp4a kernels (Q4_0: the BN
  tree, bits 5, 4, 3, 2, 0, 1 of the block, then half 1 + half 0; Q8_0: block
  order tree). Checked bitwise against the dp4a kernel in ktest (Q4_0: 5
  shapes incl. M = 300, 4100, 64; Q8_0: M = 8192, 260, 100, 36; N = 16, 32,
  64) and in the engine: the 32 token ids of all N sequences are equal to M4
  at N = 16, 32, 64.
- Not done: hc_dn (Q8_0, M = 260, K = 8192). An MFMA version (16 waves per
  16-row tile) was correct but slower (24 us against 7 to 17 us): only
  17 x T workgroups, and the per-wave gather loads of 16 rows / 16 tokens
  are slow. It needs a K split over workgroups or coalesced loads.

### 10.2 Timing (one MI355X, decode ms per step, tok/s for all sequences)

| N | M4 ms | M4 tok/s | + Q4_0 MF/MFC ms | + hc_up MF ms | tok/s | gain |
|---|---|---|---|---|---|---|
| 16 | 7.90 | 2024 | 7.63 | 7.53 | 2124 | +4.9 % |
| 32 | 12.08 | 2648 | 10.82 | 10.43 | 3066 | +15.8 % |
| 64 | 20.73 | 3086 | 17.75 | 16.91 | 3784 | +22.6 % |

Kernel time per step (PLASM_PROF, ms):

| N | dense Q4_0: BN -> MF/MFC | hc_up: B4 per group -> MF |
|---|---|---|
| 16 | 1.78 -> 1.47 | 0.47 -> 0.38 |
| 32 | 3.16 -> 1.87 | 0.76 -> 0.39 |
| 64 | 5.89 -> 2.79 | 1.40 -> 0.55 |

Per shape at N = 64 (us per call, engine): 512 x 2048 22.8 -> 5.8 (MFC),
2048 x 4096 28.6 -> 15.1 (MFC), 12288 x 2048 47.8 -> 30.9 (MF),
8192 x 2048 28.3 -> 21.2 (MF), LM head 748 -> 473 (MF).

### 10.3 Next: P2 grouped MFMA MoE (design, not started)

- Now (M4, N = 64, 16.9 ms step): expert GEMVs about 5.8 ms + dedup /
  gather / scatter about 0.6 ms. Each group of 4 decodes its own experts:
  about 16 x 30 = 490 expert decodes per layer.
- Route for all rows: top-8 per row (exists), then one sort kernel (count
  per expert, scan, picks sorted by expert: row, slot, weight; tiles of 16
  picks). The list / scan design of 9.4 v3 can be used.
- gate/up: WG per (expert, tile of 16 picks, block of rows). A = expert rows
  unpacked to int8 per 32-element sub-block (Q4_K, Q5_K: 6-bit scale and
  min; IQ4_XS: 16-entry int8 table); one MFMA 16x16x32 per sub-block; B = the
  Q8_1 x of the pick rows (per-lane row address, as the MF kernels do per
  token). Float per sub-block as in the b128 kernels (d sc dx P - dmin m s).
- SwiGLU + Q8_1 per pick (exists), then down (Q5_K; Q6_K: 16-element
  sub-blocks, 2 MFMAs with masked K halves) to an f32 output per pick; a
  per-row reduce adds the 8 picks in slot order (independent of the other
  rows, so the reference is the N = 1 build of the same mode, as P0 / BN).
- Weights read once per active expert: about 221 of 256 experts at N = 64,
  0.43 GB per layer, 17.4 GB per step, about 2.7 ms at 6.5 TB/s. Expected
  gain 2.5 to 3 ms per step at N = 64, more at N = 128 / 256.
- Lessons from P1: load W rows coalesced (dwordx4 per row) and transpose in
  LDS (per-lane gathers of 16 rows are slow); with 2 to 3 picks per expert
  at N = 64 the kernels are latency-bound, so use short chains per WG
  (split K over waves, as k_gemv_q4_0_mfc).
- Tokens will not be equal to M4 (other sum order in the down projection);
  report the per-row max abs diff against M4 and check against N = 1.
