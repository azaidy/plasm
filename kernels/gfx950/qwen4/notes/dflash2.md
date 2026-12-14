# DFlash2 block drafter on gfx950 (lever 3, stage 2)

Drafter = RadixArk Qwen4-35B-A3B-Dflash2 (5 layers, hidden 2048, block 8, mask token 248077,
taps = ACT_CUR of trunk layers 20, 24, 28, 32, 36). The absorb, the 8-token block draft, the
target LM head top-16 and the candidate selector (greedy bigram walk, rank 256, top 16) all
run on the GPU. Port of the gfx1201 design (kernels/gfx1201/qwen4-dflash2), wave64 kernels.

## Weights

* `test/dflash/df_pack.py pack <model.safetensors> <out.bin>` writes
  `dflash2_gfx950_q8_0.bin` (519.7 MiB = 277.2 MiB drafter + 242.5 MiB bf16 codebooks).
  Linear weights are Q8_0 g32 (the gfx1201 packer math). Norms and conv bases stay f32.
  Fused for fewer dispatches: q|k|v per layer [2560, 2048], gate|up [12288, 2048], and the
  absorb K|V of all 5 layers [2560, 2048] (+5.6 MiB copy). Layout: see the df_pack.py docstring.
* Choice: the engine loads this packed blob (df_host.inc `df_init`: read() into a VRAM_PUBLIC
  BO, about 40 lines). Packing at load time from model.safetensors needs a JSON header parser
  and a Q8_0 quantizer in assembly: many more lines for the same result. Both keep zero-libc.
  The blob must sit at `<model dir>/qwen4-dflash2/dflash2_gfx950_q8_0.bin` (not written there).
* Q8_0 weight cos vs BF16: >= 0.999977 (min over fc, q, gate, down).

## Kernels (kernels/, build: `make -f Makefile.dflash all verify`)

| kernel | launch (grid / block / lds) | what |
|---|---|---|
| k_df_gemv_q8_b8 | M*16 / 64 / 0 | Q8_0 x Q8_1, 1..8 tokens, 4 rows per wave, split output (gate|up); K >= 2048: loads of 2 windows in flight |
| k_df_norm | n*256 / 256 / 16 | [h = h_in + conv side 1] -> h_out, rmsnorm -> x f32 + Q8_1 |
| k_df_conv0 | n*2048 / 256 / 0 | DFlashGroupedConv side 0 -> Q8_1 |
| k_df_kv_ring (fork C) | 8*16*64 / 64 / 0 | absorb: k_norm + RoPE -> bf16 K/V ring, all 5 layers; rows t >= n skipped |
| k_df_attn (fork C) | 128*512 / 512 / 17472 | q/k norm + RoPE + causal GQA over ring + block -> Q8_1 |
| k_df_lmhead_q4_0_b7 (fork B) | ceil(V/128)*64 / 64 / 0 | target head (g_output_w Q4_0), 7 rows -> f32 logits |
| k_df_topk16, k_df_topk16_merge (fork B) | 7*61*256 / 256 / 64; 7*64 / 64 / 0 | exact top-16 (value desc, lower id first) |
| k_df_select (fork A) | 64 / 64 / 124992 | greedy bigram walk, bit-exact vs the gfx1201 SSE2 walk |
| k_quant_q8_1, k_swiglu | engine kernels | taps -> Q8_1; silu(g)*u -> Q8_1 |

## Accuracy (MI355X, ktest)

* Unit (`df_test.py unit-*`): GEMV max err/tol <= 0.001 (tol 1e-4 * sum|terms|; K 256 .. 10240,
  n_tok 1..8, split output); norm h exact, x f32 max abs 4e-7; norm / conv0 Q8_1 cos 0.99998
  vs float (= Q8_1 rounding).
* Forks: attn cos 0.99998..0.99999 (ring 0..2048, Q8_1 rounding); ring kernel = bf16(ref);
  LM head logits max abs 8.3e-6, top-16 exact 28/28 rows; selector 70/70 cases bit-exact.
* End to end (`df_test.py e2e-*`, real drafter weights, random taps, 40 context tokens absorbed
  in chunks 8,8,8,8,5,3, random Q4_0 head V = 20000, random codebooks):
  - K ring cos 0.999975, V ring cos 0.999977 vs the f32 reference;
  - x_final rows 1..7 cos 0.99910 vs the f32-activation Q8_0 reference, 0.99869 vs BF16 weights
    (gfx1201 GPU README: 0.998241 vs BF16); hp cos 0.99931 (0.99896 vs BF16);
  - top-16 overlap 103/112 vs the f32 reference, top-1 7/7;
  - draft tokens: GPU = CPU walk on the GPU inputs (bit-exact), and 7/7 equal to the f32
    reference pipeline.
* Long context (DF_LONG=1, 2103 tokens absorbed, ring wraps): ring cos 0.999975; x_final cos
  0.99624, hp cos 0.99566; top-16 overlap 99/112, top-1 7/7; draft tokens 6/7 vs the f32
  reference (still bit-exact vs the CPU walk on the GPU inputs). A reference with a bf16 ring
  gives cos 0.999977, so the ring is not the cause; Q8_1 activations over flat attention on
  random data are the likely cause (the CPU drafter shows the same trend: 0.99735 at L = 512).

## Time per drafter step (absorb 8 rows + draft 8 + head + selector)

KTEST_VRAM=1, 20 queued steps back to back (WALL_NS / 20), full vocab (head and codebooks in
scratch). 72 dispatches per step in the engine (5 absorb + 67 draft incl. the anchor embedding;
the test gives the embedding directly: 71). The absorb always runs 8 rows (n_acc is only known
on the GPU), so the time does not depend on n_acc.

| ring_end | us / step |
|---|---|
| 64 | 503 |
| 512 | 517 (568 before the 2-window GEMV loop) |
| 2048 | 570 |

R9700 reference: 1.80 ms GPU. Target "well under 0.5 ms": not met yet (517 us).
Profile at ring 512 (2-window loop), us per launch x launches per step:
GEMV 2048 rows 8.8 x 11 (fc K=10240, o, down K=6144), gate|up 14.1 x 5, q|k|v and K|V 6.8 x 6,
dyn 512 rows 5.3 x 10, hp 5.3, norm 5.0 x 12, conv0 4.0 x 10, attn 8.8 x 5, swiglu 4.0 x 5,
LM head 81.2, top-k 12.6 + 6.4, selector 8.7. Most kernels sit at the ~4 us dispatch floor.
Absorb interleaved with the draft (DF_IL=1, independent work between dependent launches): 516 us, no gain.

Next steps (by size): fewer dispatches (conv0 into the next GEMV's x load, norm into the dyn
GEMV, swiglu into the down GEMV), K split over waves for the 2048-row GEMVs (an LDS version
hung on the GPU, see below), a repacked LM head copy with 16-B aligned qs (fork B: 75 -> ~45 us),
a persistent kernel for the 5 layers.

## Engine integration (lever 3: DFlash2 drafts + B=8 verify)

Build: `make MTP_K=7 DF2=1` (-DDRAFT_DF2; df_host.inc). The default `make` (MTP_K=3) and
`make MTP_K=7` keep .text / .rodata / .data of main.o byte-identical (all changes under
%ifdef DRAFT_DF2). The drafter blob is read from `<model dir>/qwen4-dflash2/`.

* Taps: `k_df_tapcopy` (new, 104 B code) copies the pre-attention ACT_CUR of layers 20, 24, 28,
  32, 36 into DF_ST_TAPS: prefill 1 row (row pos & 7), verify 8 rows (rows 4..7 from half 1,
  +ACT_H1_OFF) after both halves of the pre-attention mix. 5 dispatches per step, 21 us.
* Prefill: absorb per chunk of 8 prompt tokens (and the last chunk) + sync; the blk.40 MTP KV
  fill is not run.
* Decode step N (GPU decode loop, no host sync): k_step_accept (ACC_N = 7), absorb
  (k_df_kv_ring reads P and k_last from ACT_STEP_STATE: pos0 = P - k_last - 1, n = k_last + 1;
  the other absorb launches always run 8 rows), draft at ring_end = P from the anchor hist[P]
  (the selector writes {anchor, d0..d6} to hist[P..P+7]), B=8 verify of hist[P..P+7]. No MTP
  drafts and no KV fill. PREG entries (+K): anchor and output pointers (tok_embed, select),
  ring_end and ring_begin of the 5 attention launches (k_df_attn now clamps ring_begin to >= 0,
  so the host gives ring_end - 2048).
* Check on real engine data (debug dump, default prompt, step 0): absorb K / V cos 0.99998 /
  0.99994, draft x_final cos >= 0.99987 per row, hp cos 0.99991 vs the numpy reference with
  the same inputs (Q8_0 weights; vs BF16 weights: >= 0.99986).
* Tap choice (default prompt, tok/step): pre-attention ACT_CUR of layers 20..36 2.45 (kept;
  the gfx1201 choice), of layers 19..35 1.90, pre-FFN ACT_CUR of 19..35 1.36 / 20..36 1.33,
  sum of the 4 HC streams after layers 19..35 2.07. The model card gives greedy AL 4.66
  pooled (2.8 .. 5.8 by dataset) with a BF16 / NVFP4 target.

Results (one MI355X, 16-prompt benchmark, cap 80 tokens; K=3 = the default build of the same tree):

| 16 prompts | tok/s | ms/step | tok/step |
|---|---|---|---|
| K=3 (blk.40 MTP, B=4), runs a / b | 672.7 / 673.5 | 3.78 | 2.54 |
| DF2 (DFlash2 + B=8), runs a / b | 448.8 / 448.5 | 6.06 / 6.06 | 2.72 |
| MTP_K=7 (blk.40 MTP, B=8) | 408.3 | - | 2.73 |

* Split per DF2 step (PLASM_PROF, default prompt, 25 steps): drafter (absorb + draft + head +
  select, 72 dispatches) 540 us, verify 5933 us (incl. 5 tap copies, 21 us), accept 5 us, gaps
  between dispatches 0 us (no host sync). PLASM_PROF adds ~0.9 us per dispatch (1067 per step).
* tok/step by prompt (DF2 vs K=3): code / list prompts gain (prime function 5.0 vs 3.1, TCP/UDP
  4.0 vs 2.7), prose does not gain (robot story 1.78 vs 1.74, default prompt 2.45 vs 2.94). DF2 needs
  ~4.0 tok/step to match K=3 at 6.06 ms/step.
* Text: default prompt diverges from K=3 at token 22 ("display." vs "display on a screen.");
  16-prompt benchmark: 13 of 16 prompts differ from K=3 (B=8 MTP run: 10 of 16). Teacher-forced
  llama.cpp scoring: DF2 top1 90.2 %, mean_lp -0.286, max_rank 18; K=3 91.6 % / -0.285 / 12; the
  B=8 MTP run 92.4 % / -0.252 / 12. At the first token where DF2 and K=3 differ, llama's top-1 is the
  DF2 token in 7 prompts and the K=3 token in 4 (both differ in 1); the gaps on the K=3 side are
  as large as on the DF2 side (up to 5.9 nats), so these are B=8 / B=4 numerics paths, not a
  DF2 error.

## Findings

* CDNA4_KERNEL_DESC with 64 SGPRs hung the GPU on a kernel that runs with 56.
* A K-split GEMV (4 waves per WG, LDS sum) hung deterministically even with the barrier and
  the LDS ops removed; not found in time. Kept the 1-wave kernel.
* VGPR tuples (dwordx4 stores / loads) must start at an even VGPR (gfx950 Align2).
