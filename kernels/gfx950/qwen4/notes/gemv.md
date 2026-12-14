# gemv group: gfx1201 -> gfx950 port notes

Kernels: `kernels/gfx950/qwen4/kernels/<name>.asm` (19). Build in the dev container:
`make -f Makefile.gemv gemv gemv-verify` (`nasm -f bin -Wall -Werror`). All 19 build and
disassemble with 0 invalid instructions on gfx950. Extra checks (test/gemv/):
`reasm_check.py` (objdump -> llvm-mc re-assembly, 0 mismatches; this check finds
constant-bus and VGPR-alignment errors that the disassembler accepts) and
`dot_haz_check.py` (0 v_dot results read within 3 wait states).
GPU test: `test/gemv/gemv_test.py` (ktest, job `gemv_final`, 79 launches, model shapes
plus odd sizes and tails, main.asm launch shapes): 79/79 PASS (MI355X, 2026-12-11).

Error columns: max abs error, and max rel error = err / max(|ref|, 1e-3*max|ref|),
against a float64 numpy reference of the engine formula (Q8_1 x, stored s = d*sum(q)).
Pass rule: err <= 1e-4 * sum|terms| + 1e-6. Each output buffer has a 0xFF guard; the
tests check that the kernels do not write the guard or the y_stride gaps.
Argmax: exact index (and value) against a numpy simulation of the gfx1201 algorithm
(strided scan with strict '>', then the LDS tree), with and without many ties.

Launch: grid is the main.asm expression (total work-items), block = work-items/WG.

| kernel | gfx1201 grid / block / lds | gfx950 grid / block / lds | mapping | max err (abs / rel) | notes |
|---|---|---|---|---|---|
| k_gemv_q8 | M*16 / 32 / 0 | M*32 / 64 / 0 | (a) | 2.2e-5 / 3.0e-5 | 2 rows/wave64; 4 lanes/block b64, 16 blk/iter; K%512==256 tail: 8 lanes/block b32 (all lanes busy) |
| k_gemv_f32 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 2.2e-5 / 2.0e-5 | 256 elem/iter b128; odd K/128 tail runs with exec_hi=0 (no model shape hits it) |
| k_gemv_bf16 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 2.2e-5 / 7.2e-5 | as f32; B1 and batched (n_tok, y/x stride) modes tested |
| k_gemv_q5k | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 9.6e-5 / 5.5e-5 | half h of the wave takes superblock 2p+h; header via per-lane b128 load (not s_load); odd n_sblk tail (K=256): nibble split, all lanes busy |
| k_gemv_q4_0 | M*8 / 32 / 0 | M*16 / 64 / 0 | (a) | 1.4e-6 / 8.0e-5 | 4 rows/wave64, 16 blk/iter; odd K/256 tail exec_hi=0 (no model shape hits it) |
| k_gemv_q8_b4 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 2.4e-5 / 5.3e-5 | q8_b6 body with n_tok fixed to 4; b128 main loop (1024 elem/iter), b64 tail for K%1024==512, b32 path for K==256 |
| k_gemv_q8_b6 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 2.3e-5 / 6.4e-5 | n_tok 1..6 from kernarg; tested n_tok 4, 5, 6 |
| k_gemv_q4_0_b4 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 9.4e-7 / 7.8e-5 | q4_0_b6 body with n_tok = 4; b32 tail for K%1024==512 |
| k_gemv_q4_0_b6 | M*32 / 32 / 0 | M*64 / 64 / 0 | (a) | 1.5e-6 / 6.8e-5 | 32 blk/iter, 60 VGPRs |
| k_gemv_q4_0_b4_fast | M*64 / 64 / 32 | M*64 / 64 / 32 (unchanged) | (a) | 1.3e-6 / 6.0e-5 | 2 wave32 -> 1 wave64; cross-wave LDS step removed (kernel uses 0 LDS; launch value 32 is harmless) |
| k_gemv_q8_b4_fast | M*64 / 64 / 32 | M*64 / 64 / 32 (unchanged) | (a) | 1.6e-5 / 1.4e-5 | as q4_0_b4_fast |
| k_gemv_q8_b4_k256 | M*8 / 32 / 0 | M*8 / 64 / 0 | 8 rows/wave64 (8 lanes/row) | 4.8e-6 / 3.5e-5 | M/8 WGs instead of M/4; needs M % 4 == 0 as before (M % 8 == 4 gives a partial last WG); model M=8192; tested M=8192, 8, 12 |
| k_gemv_q8_b4_k8192 | M*256 / 256 / 128 | M*256 / 256 / 128 (unchanged) | (a) | 3.2e-5 / 3.6e-5 | 8 wave32 -> 4 wave64; LDS partials [wave*4 + tok*16], 64 B used |
| k_lmhead_q4_0_b4_r128 | n_chunks*64 / 64 / 4096 | unchanged | (a) | 7.0e-7 (val) | 2 wave32 -> 1 wave64; idx exact 84/84; per-chunk value/index partials |
| k_lmhead_q4_0_b1_r128 | n_chunks*64 / 64 / 1024 | unchanged | (a) | 7.3e-7 (val) | idx exact 31/31 |
| k_argmax_s1 | 256*256 / 256 / 2048 | unchanged | direct (4 wave64) | exact | V=248320 random and ties, V=1000 |
| k_argmax_s2 | 256 / 256 / 2048 | unchanged | direct | exact | random and ties |
| k_argmax_partials | B*256 / 256 / 2048 | unchanged | direct | exact | n_chunks 1940 x B=4, 512 x 1, 100 x 6 (ties) |
| k_quant_q8_1 | K / 32 / 0 | K / 64 / 0 | (b) 2 blocks/wave64 | exact | d bit-exact, q exact, s exact; K=4096, 16384, 2080 (odd K/32: last WG half empty), 32 |

## Slot sizes

All binaries (descriptor included) fit their slots. The largest is k_gemv_q8_b4 at 2372 B
(4 KiB slots). k_quant_q8_1 is 708 B; its slot is 1 KiB (0x18000..0x18400), so keep
it under 1024 B if it changes.

## For the host port

- The kernarg layouts are unchanged for all 19 kernels.
- Launch changes: see the table. 9 kernels change only the block (32 -> 64) together
  with the grid expression (the WG count stays the same, except k256: M/8 WGs).
  k_quant_q8_1 has half as many WGs (block 64, grid K).
- k_gemv_q8_b4 / k_gemv_q4_0_b4 ignore n_tok at kernarg +0x28 (fixed 4), as on gfx1201.
- The model shapes never use the exec_hi=0 tails (f32/bf16 odd K/128, q4_0 odd K/256).
  They are correct but run at half lane use.
- The lmhead tests use a reduced M (1280, 1330, 2560) with K=2048 because the 248320-row
  vocab does not fit the ktest job size well. The code path per chunk is the same, and
  the M=1330 case tests a partial last chunk.

## Hazards and rules found (also for other groups)

- DOT hazard: a v_dot2/v_dot4 result read by another VALU op needs 3 wait states
  (s_nop 2) on gfx950. The shared hazard table does not have this. It is
  `C4_HAZ_DOT` in `c4_extra_gemv.inc`. Without it, q8 GEMV output was garbage.
- VGPR tuples of 64/128-bit memory ops must start at an even VGPR (gfx90a+).
  The disassembler accepts odd tuples, so only the llvm-mc re-assembly check finds them.
- Constant bus: one SGPR or literal per VALU op, and VCC counts. So
  `v_cndmask_b32_e32 v, s, v` is invalid (gfx1201 allows it).
- `cdna4_verify.py --inc c4_extra_gemv.inc` needs `NASMENV=-I<kernels dir>/` because the
  inc includes the shared inc by a relative path and the tool assembles in /tmp.

## Split LM head layout (PLASM_HEAD_LAYOUT=split, 2026-12-12)

The loader repacks output.weight Q8_0 -> Q4_0 into one copy (g_output_w, 286.1 MB). With
`PLASM_HEAD_LAYOUT=split` it writes that copy as [V*64 x 16 B qs] + [V*64 x 2 B d]
(same size, no padding; qs of row r at W + r*1024, 16-B aligned; d at W + V*1024 + r*128),
and loads the `-DHEAD_SPLIT` variants of the three kernels that read g_output_w:
k_lmhead_q4_0_b4_r128 (verify), k_gemv_q4_0 (prefill head; own slot KSLOT_GEMV_Q4_0_HS,
because the default k_gemv_q4_0 also runs the Q4_0 trunk matrices) and
k_df_lmhead_q4_0_b7 (DRAFT_DF2 drafter). The default layout is unchanged, and the
default kernel binaries are byte-identical. The 64K MTP draft head (g_draft_output_q4,
k_lmhead_q4_0_b1_r128) is a separate copy and stays interleaved. Only B_VERIFY == 4 builds
(MTP_K=3, MTP_K=7) read the env var (the B=5/6 head path uses k_gemv_q4_0_b4).

Likely cause (not profiled at the counter level): in the interleaved layout each lane's 16-B qs load starts at +2 (2-B aligned), so a
dwordx4 load splits across 64-B segments; in the split layout the qs loads are aligned and
the scales of a row are one 128-B line.

Head kernel times (PLASM_PROF median, default prompt, one MI355X):

| kernel | interleaved | split |
|---|---|---|
| verify head, B=4 (K=3 build) | 73.3 us | 58.8 us |
| verify head, one B=8 half (DF2 build) | 67.0 us | 53.8 us |
| drafter head b7 (DF2 build) | 82.3 us | 68.7 us |
| prefill head k_gemv_q4_0 (per prompt token) | 80.0 us | 59.4 us |

16-prompt benchmark (text identical to the interleaved runs, 16/16 prompts, 0 token-count mismatches):

| build | interleaved tok/s (ms/step) | split tok/s (ms/step) |
|---|---|---|
| K=3 | 672.7, 673.5, 673.8 (3.78, 3.78, 3.77) | 674.5, 675.3 (3.769, 3.765) |
| DF2 (MTP_K=7 DF2=1) | 448.8, 448.5 (6.06, 6.06) | 451.3 (6.026) |

The gain per step (K=3: ~0.01 ms, DF2: ~0.035 ms) matches the head time saved (K=3: 1 x 14.5 us;
DF2: 2 x 13.2 + 13.6 us). The head is a small part of the step, so the end-to-end gain is
+0.2 % (K=3) and +0.6 % (DF2).
