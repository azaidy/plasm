# MoE B=4 verify kernels (b128) - gfx950 perf pass

Scope: k_moe_dn_{q5k,q6k}_b128, k_moe_gu_{q4k,q5k,iq4xs}_b128 (B_VERIFY == 4 path,
main.asm ~2296-2357). Goal: bandwidth roofline at engine shapes (4 tokens x top-8 of
256 -> U ~ 24-32 distinct experts, real expert strides).

## Timing (VRAM, PLASM_PROF, median us, U ~ 31, one same-run job: test/moe/time_moe.py)

| kernel            | before | after | floor (est.) | weight bytes |
|-------------------|-------:|------:|-------------:|-------------:|
| dn q5k b128       |  34.74 | 10.76 |   ~8.0       | 22 MB        |
| dn q6k b128       |  36.44 | 12.74 |   ~8.7       | 26.6 MB      |
| gu q4k b128       |  12.14 | 12.20 (+ Q8 out) | ~10.3 | 36.6 MB  |
| gu q5k b128       |  14.92 | 14.40 (+ Q8 out) | ~11.5 | 44.7 MB  |
| gu iq4xs b128     |  18.88 | 14.26 (+ Q8 out) | ~10   | 34.5 MB  |
| k_quant_q8_1 (verify) | 5.64 | removed (fused in GU) | - | -     |

GU q4k run-to-run spread of the old kernel is 12.1-13.7 us; the new one is 12.2-12.4.
Floor = own stream microbench in the same harness: 8 MB 6.6 us, 22 MB 8.0, 44 MB 11.1,
88 MB 17.8 -> ~6.9 TB/s incremental + ~4.7 us fixed.

Per verify layer (DN + GU + quant): q5k-DN/q4k-GU layer 52.5 -> 23.0 us,
q6k-DN/iq4xs-GU layer 61.0 -> 27.0 us (sum of medians above).

## Design

DN (both formats): WG 512 = 8 waves, 4 output rows per WG (grid EMBD/4 WGs). The 8 waves
split the unique experts (u = w + 8k, k = 0..3). All weight loads of a wave are issued
at once (fixed count; invalid ids load a dummy address so vmcnt constants stay fixed).
x (Q8_1) is relaid in LDS as 64 B/block for b128 reads; topk weights in LDS. Row16
reduce, LDS cross-wave sum by wave 0. Q6K stores m = -32*d*sum16(x) in the LDS copy.
Without compute DN q5k is 9.3 us -> the kernel is near the load-issue limit.

GU (all formats): WG 512, tgid = u*16 + row block, 32 rows/WG, 8 waves x 4 rows.
Lanes 0..31 = gate row, lanes 32..63 = up row (64-bit per-lane address pairs, one
load instruction serves both matrices). Scales decoded in place on the first token.
Reduction with v_permlane16/32_swap + row16, then SiLU*up. f32 out is still written
(ACT_EXP_GATE); the result also goes to LDS and waves 0..1 quantize Q8_1 blocks with
the exact k_quant_q8_1 math (bytes compared in moe_test.py: 0 differ).
Q5K uses s_set_gpr_idx loops for rows 2-3 to fit 4 KiB. IQ4XS decodes the LUT with
v_perm (3 perms per 4 nibbles) and stays VALU-bound.

Code size (4 KiB slots): dn q5k 3388, dn q6k 3252, gu q4k 3288, gu q5k 3812, gu iq4xs 3216.

New encoders: kernels/c4_extra_moe.inc (C4_S_SET_GPR_IDX_ON/OFF, C4_GPR_IDX_*,
C4_V_ADD_CO_U32, C4_V_ADDC_CO_U32, C4_V_AND_OR_B32), llvm-mc tests in
c4_extra_moe_tests.asm (8/8). Makefile.moe does not track the .inc: touch the .asm.

## Host changes needed (main.asm, not edited here)

1. run_moe_dn_by_type (.go, lines 479-480) and run_moe_gu_by_type (.go, 516-517):
   `mov ecx,64` / `xor r8d,r8d` -> under `%if B_VERIFY == 4`:
   DN `mov ecx,512` / `mov r8d,33408`; GU `mov ecx,512` / `mov r8d,16896`.
   (Each helper has exactly one caller, the verify path.)
2. GU call (2298-2321; grid on line 2319): add `lea rdx,[rbx+ACT_EXP_G_Q8]` / `mov [r9+0x40],rdx`
   (kernarg 64 -> 72 B); grid `(B_VERIFY*Q4_N_EXPERT_USED*Q4_N_FF_EXP*64)` ->
   `(B_VERIFY*Q4_N_EXPERT_USED*16*512)` (= 262144). K (0x38) must be 2048.
3. Delete the run_quant_q8_1 call (2323-2328). ACT_EXP_GATE has no other reader in
   this path; the f32 is still written.
4. DN call (line 2352): grid `(Q4_N_EMBD * 32)` -> `((Q4_N_EMBD / 4) * 512)` (= 262144).
   Kernarg unchanged.

## Left

- DN is 1.35-1.45x off the stream floor; the no-compute variant is already 9.3 us, so
  the rest is load issue/latency at 4 rows per WG, not math.
- GU iq4xs is VALU-bound by the IQ4_NL decode (~13-17 ops per dword).
- GU q4k/q5k: ~1.2x off the floor; the gain there is mainly the fused Q8 (one fewer
  dispatch, 4.0 us in the engine profile, 40 calls/step).

Tests: `moe_test.py build all` + ktest + `check all`: all 33 launches OK, Q8 bytes 0 differ (U 9/22/32).
Timing: `time_moe.py <job> 200 gu8:q4k:<bin> dn:q5k:<bin>:262144:512:33408 ...`.
