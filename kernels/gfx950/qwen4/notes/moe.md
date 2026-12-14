# moe group: gfx1201 -> gfx950 port notes

Kernels: `kernels/gfx950/qwen4/kernels/<name>.asm` (14, the `*_r4` files are not ported).
Shared group macros: `kernels/moe_common.inc` (includes the shared `cdna4_gfx950.inc`;
GLD_*/GST_DW wrappers with a 13-bit offset range check, MOE_SILU_MUL, MOE_HAZ_DOT).
No new encoders, so there is no `c4_extra_moe.inc`.
Build in the dev container: `make -f Makefile.moe moe-verify` (`nasm -f bin -Wall -Werror`).
All 14 build and disassemble with 0 invalid instructions on gfx950. The gemv group's
`test/gemv/reasm_check.py` (0 mismatches, so no constant-bus or VGPR-alignment errors) and
`test/gemv/dot_haz_check.py` (0 dot hazards) also pass on all 14 bins.

GPU test: `test/moe/moe_test.py build|check all` (ktest, job `moe_all`, 23 launches,
MI355X, 2026-12-11): 23/23 PASS. Real shapes: gate/up M=512 K=2048, down M=2048 K=512,
8 experts used, real expert stride (M * row_bytes), random GGML blocks, Q8_1 x.
Batched kernels: B=1 gate/up and down modes. gu/dn dedup kernels: dedup tables from
random top-8 of a 9-expert pool; gu and dn tested with n_tok 6 and 5 (non-b128) and
4 (b128). Launch shapes are the gfx950 shapes in the table below.
Error columns: max abs error / max rel error (err / |ref|, over |ref| > 1e-3 max|ref|),
against a float64 numpy reference. Pass rule: max abs / max|ref| < 1e-4
(the measured values are 0.8e-7 .. 1.9e-7).

Launch: grid is the main.asm expression (total work-items), block = work-items/WG, lds in bytes.
Mapping (a) = K-split: wave half h = lane>>5 takes super-blocks sb = h (mod 2) (b128 gu:
sb = lane>>3 is 0..7), j = lane&31 takes the gfx1201 lane, sum over 64 lanes.
Mapping (b) = two rows per wave64: half hh = lane>>5 computes row 2*tgid + hh.

| kernel | gfx1201 grid / block / lds | gfx950 grid / block / lds | mapping | max err (abs / rel) | notes |
|---|---|---|---|---|---|
| k_moe_q4k | gate/up: (Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32) / 32 / 0; down: (Q4_N_EMBD * 32) / 32 / 0 | gate/up: (Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64) / 64 / 0; down: (Q4_N_EMBD * 64) / 64 / 0 | (a) | gu 1.9e-4 / 5.1e-5; dn 4.5e-5 / 5.3e-5 | 1 row/WG as before; header by per-lane b128 load + VALU unpack (not s_load); K % 512 == 0 |
| k_moe_q5k | as k_moe_q4k | as k_moe_q4k | (a) | gu 3.9e-4 / 2.4e-5; dn 1.0e-4 / 3.3e-5 | K % 512 == 0 |
| k_moe_q6k | as k_moe_q4k | as k_moe_q4k | (a) | gu 4.1e-4 / 2.0e-5; dn 8.8e-5 / 2.5e-5 | K % 512 == 0 |
| k_moe_iq4xs | as k_moe_q4k | as k_moe_q4k | (a) | gu 7.5e-5 / 2.8e-5; dn 2.2e-5 / 1.5e-5 | K % 512 == 0 |
| k_moe_gu_q4k | (B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32) / 32 / 0 | (B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64) / 64 / 0 | (a) | b6 0.14 / 4.3e-5; b5 0.27 / 2.6e-5 | outputs up to 1.8e6 with random weights, rel/max 1.5e-7; K % 512 == 0 |
| k_moe_gu_q5k | as k_moe_gu_q4k | as k_moe_gu_q4k | (a) | b6 0.76 / 6.7e-5; b5 1.28 / 2.3e-5 | outputs up to 7.5e6, rel/max 1.9e-7; bin 3976 B (4 KiB slot, 120 B free) |
| k_moe_gu_iq4xs | as k_moe_gu_q4k | as k_moe_gu_q4k | (a) | b6 0.031 / 3.0e-5; b5 0.030 / 2.3e-5 | **bin 4220 B > 4 KiB slot KSLOT_MOE_GU_IQ4XS (0x27000; 0x28000 is KSLOT_GEMV_Q4_0_B6)** - see below |
| k_moe_dn_q5k | (Q4_N_EMBD * 32) / 32 / 0 | (Q4_N_EMBD * 64) / 64 / 0 | (a) | b6 9.1e-5 / 7.3e-5; b5 1.1e-4 / 3.5e-5 | K = 512 fixed (as gfx1201): the 2 super-blocks go to the 2 halves, no sb loop; bin 2460 B (3 KiB slot) |
| k_moe_dn_q6k | (Q4_N_EMBD * 32) / 32 / 0 | (Q4_N_EMBD * 64) / 64 / 0 | (a) | b6 1.0e-4 / 3.1e-5; b5 1.4e-4 / 5.0e-5 | K = 512 fixed; bin 2768 B (3 KiB slot) |
| k_moe_gu_q4k_b128 | (B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32) / 32 / 0 | (B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64) / 64 / 0 | (a) | 0.22 / 2.0e-5 | 8 SBs (2048 elem) per wave64 step: **K % 2048 == 0** (gfx1201: K % 1024); one step for K=2048 |
| k_moe_gu_q5k_b128 | as k_moe_gu_q4k_b128 | as k_moe_gu_q4k_b128 | (a) | 0.86 / 2.7e-5 | K % 2048 == 0 |
| k_moe_gu_iq4xs_b128 | as k_moe_gu_q4k_b128 | as k_moe_gu_q4k_b128 | (a) | 0.031 / 1.9e-5 | K % 2048 == 0; LUT by ds_bpermute from lanes 0..15 |
| k_moe_dn_q5k_b128 | (Q4_N_EMBD * 32) / 32 / 0 | **(Q4_N_EMBD * 32) / 64 / 0** | (b) | 9.2e-5 / 2.5e-5 | 1024 WGs (was 2048); M (=2048) must be even; lanes 0 and 32 store; header moved to v[12:15] (gfx950 needs even-aligned VGPR tuples) |
| k_moe_dn_q6k_b128 | (Q4_N_EMBD * 32) / 32 / 0 | **(Q4_N_EMBD * 32) / 64 / 0** | (b) | 8.4e-5 / 2.6e-5 | as k_moe_dn_q5k_b128 |

Kernarg ABI: unchanged for all 14 (batched 56 B, gu/dn 64 B). Output layout unchanged.

## What the host port (main.asm) must change

- `run_moe_by_type`, `run_moe_gu_by_type`, `run_moe_dn_by_type`: `mov ecx,32` -> `mov ecx,64`.
- Batched call sites (6 calls of `run_moe_by_type`, B1 path and second path):
  `mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)` -> `* 64`; `mov edx,(Q4_N_EMBD * 32)` -> `* 64`.
- gu call site: `mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)` -> `* 64`
  (same for the b128 and the non-b128 kernels).
- dn call site: the grid depends on the kernel that `run_moe_dn_by_type` selects:
  `%if B_VERIFY == 4` (b128, mapping (b)): keep `mov edx,(Q4_N_EMBD * 32)`;
  `%else` (non-b128, mapping (a)): `mov edx,(Q4_N_EMBD * 64)`.
- Slot: `k_moe_gu_iq4xs` is 4220 B (256 B descriptor + 3964 B code) and does not fit the
  4 KiB slot KSLOT_MOE_GU_IQ4XS = 0x27000 (overlaps KSLOT_GEMV_Q4_0_B6 at 0x28000 by 124 B).
  This kernel is used only when B_VERIFY != 4. The host must move it to a free 8 KiB slot
  (0x5B000..0x60000 is free in the gfx1201 map) or the kernel must be made shorter.
  All other bins fit: batched 1168..1412 B (4 KiB), gu 3876 / 3976 B (4 KiB),
  dn 2460 / 2768 B (3 KiB), b128 1616..3004 B (4 KiB).
- K constraints (true for the Qwen4 shapes K = 2048 / 512): batched and gu non-b128
  need K % 512 == 0; gu b128 needs K % 2048 == 0; dn kernels are K = 512 only (as gfx1201).

## Findings for other groups

- v_dot4_i32_i8 -> VALU read of the result needs 3 wait states on gfx950 (s_nop 2).
  Measured on the GPU with a micro-test: s_nop 1 gives stale values, s_nop 2 is correct.
  A dot -> dot chain through src2 needs no wait. The shared `cdna4_gfx950.inc` hazard set
  has no macro for this (C4_HAZ_*); moe uses a local `MOE_HAZ_DOT` (= `C4_S_NOP 2`).
- gfx950 rejects odd-aligned VGPR tuples for dwordx2/x4 loads (the disassembler flags
  `AV_128_Align2`); the gfx1201 source of k_moe_dn_q5k_b128 used v[11:14].
- Debug-only files: `test/moe/dbg/` (register-dump and dot hazard micro-tests).
