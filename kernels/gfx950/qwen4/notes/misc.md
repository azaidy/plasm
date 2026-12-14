# misc group: gfx1201 -> gfx950 port notes

Kernels: `kernels/gfx950/qwen4/kernels/<name>.asm`, build `make -f Makefile.misc all verify`
(dev container, output `kernels/build/misc/`). All 18 build with `-Wall -Werror` and
disassemble with 0 invalid instructions.
GPU test: `test/misc/misc_test.py` (ktest, one job of 38 launches, model shapes and
main.asm launch shapes): 51 checks, 0 FAIL (MI355X, 2026-12-11).

Float error columns: max abs error, and max rel error over elements with
|ref| >= 1e-3 * max|ref| (results that cancel near zero have a large element-wise
rel error with ~1-ulp abs error). Q8_1: d / s as floats, qs as integers.

| kernel | gfx1201 grid / block / lds | gfx950 grid / block / lds | mapping | max err | notes |
|---|---|---|---|---|---|
| k_hc_norm | `(4*256)`, `(B_VERIFY*4*256)`, `256` / 256 / 1024 | unchanged | 4 wave64, same 256-slot LDS tree | abs 5.8e-7, rel 1.7e-7; q8 exact vs own f32 out (0 qs diff) | Q8_1 path needs dim % 256 == 0 (dim = 2048). out_q8 = 0 path tested. |
| k_hc_pre_mix | `Q4_N_EMBD`, `(B_VERIFY*Q4_N_EMBD)` / 256 / 0 | unchanged | elementwise + wave64 Q8_1 (2 blocks / wave) | abs 1.2e-7, rel 1.5e-5; q8 exact | stream offsets c*8192 (> 13-bit) by VGPR add |
| k_hc_combine | `Q4_HC_DIM`, `(B_VERIFY*Q4_HC_DIM)` / 256 / 0 | unchanged | elementwise | abs 8.4e-7, rel 2.0e-5 | shexp and no-shexp, B = 1/4/6 |
| k_hc_comb_norm | `(B_VERIFY*4*256)` / 256 / 1024 | unchanged | same LDS tree; 8 values / thread in VGPRs | res abs 9.6e-7; out_xn abs 7.2e-7, rel 2.0e-5; q8 exact | 4888 B (8 KiB slot OK). k*1024 offsets: 2 VGPR bases (+0, +4096) |
| k_hc_up_mix_b4 | `64*1024` / 1024 / 1792 (gfx950 07-hc-up-mix: enqueued in the B=4 verify path) | CHANGED: +0x18 = lo f32 (ACT_HC_LO_INJ), scale-SiLU done in-kernel | (b): 16 wave64 = 32 virtual wave32, one column each; col offsets in VGPRs; per-half C4_HALF32_SUM; wave 0 quantizes 2 tokens / pass | abs 4.6e-7, rel 3.3e-5; q8 exact | needs C4_HAZ_DOT (see below) |
| k_ple_gate | `(4*256)` / 256 / 1024 | unchanged | same per-thread order + LDS tree | abs 3.0e-7, rel 2.9e-7 | s > 0, s < 0 and s == 0 streams tested; loops on SALU counter (no VCCNZ) |
| k_ple_conv_add | `Q4_HC_DIM` / 256 / 0 | unchanged | elementwise | abs 4.8e-7, rel 2.4e-5; hist shift exact | hist rows 32 KiB apart: SGPR row bases (13-bit offset) |
| k_init_hc | `Q4_N_EMBD`, `(B_VERIFY*Q4_N_EMBD)` / 256 / 0 | unchanged | elementwise | exact | 380 B (< 1 KiB: KSLOT_MOE_DN_Q5K at 0x17400) |
| k_mtp_pack_eh | `768` / 256 / 0 | unchanged | elementwise (640 = 10 full wave64) | exact | |
| k_copy_f32 | `(N_dwords/4)` / 256 / 0 | unchanged | dwordx4 load + dwordx4 store | exact | N = 8192, 9*8192, 6*8192 |
| k_zero_f32 | `ceil(N/256)*256` / 256 / 0 (header; not enqueued) | unchanged | elementwise | exact | 308 B (< 2 KiB: KSLOT_MOE_DEDUP_B4 at 0x16800). Tail N=1000 tested |
| k_scale_silu | `256`, `(B_VERIFY*256)` / 256 / 0 | unchanged | wave64 Q8_1, 4 waves x 2 blocks | q8: d rel 1.2e-7, 0 qs diff | |
| k_add_shexp | `2048` / `8192` / 256 / 0 (header; not enqueued) | unchanged | elementwise | abs 2.3e-7, rel 5.4e-6 | |
| k_swiglu | `Q4_N_FF_SHEXP`, `(Q4_N_EXPERT_USED*Q4_N_FF_EXP)`, `(B_VERIFY*Q4_N_FF_SHEXP)` / 256 / 0 | unchanged | elementwise + wave64 Q8_1 | f32 abs 9.0e-7, rel 3.2e-7; q8 d rel 2.1e-7, 0 qs diff | Q8_1 mode needs N % 64 == 0 (was N % 32); all model N are multiples of 256. In-place (out_f32 = gate) as main.asm tested |
| k_moe_router | `256`, `(B_VERIFY*256)` / 256 / 3072 | unchanged | same LDS trees (max, sum, 8 x argmax) | ids exact (ties included); w abs 1.2e-7, rel 2.1e-7 | final topk_w read-back uses sc0 sc1 (CPOL_SYS) |
| k_moe_dedup_b4 | `32` / 32 / 512 (header; not enqueued) | unchanged | one wave64 with 32 lanes; lane-0 serial dedup | exact | only 32 entries: 64 lanes give nothing. 592 B (< 2 KiB) |
| **k_moe_dedup_b6** | `32` / 32 / 1024 | **`64` / 64 / 1024** | 64 lanes load / init all 64 LDS entries in one pass, lanes 0..47 store; lane-0 serial dedup | exact (n = 32/40/48, dups / distinct / all same) | **launch change**: main.asm `ENQ KSLOT_MOE_DEDUP_B6, 32, 32, 1024, 1` -> `ENQ KSLOT_MOE_DEDUP_B6, 64, 64, 1024, 1`. With the old shape entries 32..47 are not written. |
| k_router_select_dedup_b4 | `256` / 256 / 3584 (header; not enqueued) | unchanged | same LDS trees + lane-0 dedup | ids + dedup exact (ties); w abs 3.5e-8, rel 2.0e-7 | topk_w read-back uses sc0 sc1 (line of the previous token can be in L1) |

## Things the host port and the other groups must know

1. **Only launch change: k_moe_dedup_b6 -> 64 / 64 / 1024** (main.asm line with
   `ENQ KSLOT_MOE_DEDUP_B6`). Kernarg ABI of all 18 kernels is unchanged.
2. **DOT hazard (not in PORTING.md / cdna4_gfx950.inc):** a `v_dot4_i32_i8` result
   read by another VALU op (here `v_cvt_f32_i32`), or by a dot as src0/src1, needs
   3 wait states (`s_nop 2`). LLVM inserts exactly this for gfx950
   (GCNHazardRecognizer "DotWriteDifferentVALURead" / "DotWriteSameDotReadSrcAB");
   dot -> same dot srcC (accumulate chain) needs none. Without it the MI355X read a
   stale value (k_hc_up_mix_b4 output was wrong; the per-lane dot itself was right).
   Macro `C4_HAZ_DOT` in `kernels/c4_extra_misc.inc`, test line in
   `c4_extra_misc_tests.asm` (cdna4_verify: 1/1 pass). The gemv / moe groups use
   v_dot4 a lot: they need this too.
3. `c4_extra_misc.inc` includes the shared file as `toolchain/cdna4_gfx950.inc`
   (repo-root relative), because cdna4_verify.py assembles from a temp dir and NASM
   resolves `%include` from the cwd. Build with `-I<repo root>/`
   (Makefile.misc: `-I../../../../`); run cdna4_verify.py from the repo root.
4. Wave64 Q8_1 quantizer: `kernels/q8_1_wave64_misc.inc` (`WAVE64_QUANT_Q8_1`, same
   math and 40-B block layout as `WAVE32_QUANT_Q8_1`; one wave64 = 2 blocks,
   per-half DPP max / sum, 13 temp VGPRs, 4 temp SGPRs, block address per lane from
   gid >> 5). Needs every lane of each 32-lane half active. Other groups with a
   fused Q8_1 epilogue can reuse it.
5. Router tie-breaking: the gfx1201 LDS argmax tree (stride 128 -> 1, keep own
   value unless the other is strictly greater) does **not** pick the lowest index
   on ties (e.g. all-equal logits -> 0, 128, 64, 192, 32, 160, 96, 224). The port
   keeps the same tree, so ids are identical; the test reference emulates the tree
   (tested: random, integer ties, all equal, ties on tree-crossing indices).
6. All LDS reductions (hc_norm, hc_comb_norm, ple_gate, router) keep the gfx1201
   256-slot tree, so the summation order is the same as on gfx1201.
7. Slot sizes: all kernels < 4 KiB; k_hc_comb_norm 4888 B (8 KiB slot); k_init_hc
   380 B (1 KiB room), k_zero_f32 308 B and k_moe_dedup_b4 592 B (2 KiB room).

## gfx950 perf: fused HC scale-SiLU + up + pre-mix

The B=4 verify path ran the mHC "after norm" chain as 5 dispatches per call
(GEMV K8192 hc_down, k_scale_silu, GEMV K256 hc_up, k_hc_pre_mix), 81 calls per
MTP step. k_hc_up_mix_b4 now does scale-SiLU + Q8_1 (one lo element per
thread into LDS), the K=256 up GEMV, the sigmoid pre-mix and the cur Q8_1 in
one dispatch, with all global loads issued before the first wait. Same
arithmetic and order as the 3 kernels: the misc test runs k_scale_silu on the
same input as the reference (q8 exact), and the engine output is unchanged.
PLASM_PROF, per MTP step: 3 kernels 11.9 us -> 7.0 us per call, 162 fewer
dispatches. Slot moved to 0x5D000 (8 KiB) while the code was 6.5 KiB; now
4184 B. New encoder C4_DS_WRITE_B8 (cdna4_verify 158/158).
