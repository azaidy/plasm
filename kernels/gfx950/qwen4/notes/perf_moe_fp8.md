# FP8 routed-expert MoE kernels (make FP8=1) - gfx950

Model: Qwen4-35B-A3B-FP8: 256 experts, top 8, gate/up [512][2048], down [2048][512],
e4m3fn weights with F32 128x128 block scales (Q4Layer.ffn_{gate,up,down}_exps_s).

## Numerics (match vLLM FP8 block MoE)

- Activations (x before gate/up, h before down): f32 -> bf16 (RNE) -> per token per
  128-group s = max(amax, 1e-10) * f32(1/448), q = e4m3(RNE, clamp(x * rcp(s), +-448))
  (vLLM per_token_group_quant_fp8; v_rcp_f32 is up to 1 ulp off a division). Shared
  macro FP8_QX (moe_common.inc).
- Dot: v_mfma_f32_16x16x128_f8f6f4 per 128-block, then acc += P * w_scale * a_scale in f32.
  The gfx950 fp8 MFMA sums its 128 products with less than f32 precision: median rel
  err 2.3e-5, max abs / max|ref| up to 8.5e-5 against a float64 reference.
- Test rule (fp8_test.py, fp8_gtest.py): max abs err / max|ref| < 2e-4. Grouped GU:
  h near a bf16 rounding boundary can move a group amax by one step, so hs rel < 1e-2,
  < 1 % of hq bytes differ, dequant max abs / max < 1/16.

## Kernels

| kernel | slot | use | launch |
|---|---|---|---|
| k_moe_gu_fp8 | 0xA0000 | decode B1 / B2 / B4 gate+up+SwiGLU, h bf16 (RNE) [t][8][512] | block 256 << rs, grid n_exp * 8192 (rs = n_tok != 1) |
| k_moe_dn_fp8 | 0xA2000 | decode down + topk_w sum -> ACT_MOE_OUT | block 64 << nws (nws = log2 n_tok + 1), grid 256 * block, lds 25216 |
| k_moe_ggu_fp8 | 0xA4000 | prefill, picks sorted by expert, hq/hs per sorted pick | block 512, grid max_tiles * 4 * 512, lds 81920 |
| k_moe_gdn_fp8 | 0xA7000 | prefill down, y f32 [8T][2048] per pick id, unweighted | block 512, grid max_tiles * 8 * 512, lds 70144 |

Decode DN: 8 output rows per WG (256 WGs); one MFMA serves two experts (A rows 0-7 =
expert a, 8-15 = expert b; B columns 0-7 / 8-15 = tokens of a / b; the off-diagonal
lanes get scale 0). Sum order of an output: waves in order, per wave (a part, b part)
of pairs k = 0, 1 (experts 2 (w + NW k) + {0, 1}, dedup order), kb 0..3.

Grouped (prefill) contract with the host path : tiles of up to 128 picks of
one expert (u32 ntile at +0, {expert, p0} at +8 + 8 i, cnt = min(128, off[e+1] - p0),
max tiles P / 128 + 256); xq [T][2048] e4m3 + xs [T][16] f32 made once per row; GGU
writes hq [P][512] + hs [P][4] by sorted index q; GDN writes y by pick id t*8+slot;
the host reduce applies topk_w in slot order. Kernargs: see the kernel headers.

## Timing (ktest, VRAM, PLASM_PROF, median us; floor = max(4 us, bytes / 6.5 TB/s))

Decode (fp8_time.py, real expert strides, 768 MiB weight pool, U = distinct experts):

| kernel | U | MiB | us | floor | % |
|---|---|---|---|---|---|
| gu B1 rs0 | 8 | 16 | 8.5 | 4.0 | 47 |
| dn B1 | 8 | 8 | 7.5 | 4.0 | 53 |
| gu B4 rs1 | 31 | 61 | 16.5 | 9.9 | 60 |
| dn B4 | 31 | 31 | 13.1 | 5.0 | 38 |
| gu B4 rs0 | 19 | 38 | 13.7 | 6.2 | 45 |
| dn B4 | 19 | 19 | 12.4 | 4.0 | 32 |

The same harness streams 8 MB in 6.6 us and 44 MB in 11.1 us (perf_moe.md: ~4.7 us
fixed + 6.9 TB/s): against that, gu B1 84 %, gu B4 (U 31) 85 %, dn B4 (U 31) 69 %.
DN ablation (U 31, f32 h): no weight loads 8.4 us, no h quantization -1.1 us. GU now writes h as
bf16 (the RNE that DN did; same bits): dn B4 -0.5 us (ktest), -0.4 us (engine).

Grouped (fp8_gtime.py, random top-8 of 256):

| kernel | T | tiles | MiB | us | floor | % |
|---|---|---|---|---|---|---|
| ggu | 512 | 256 | 512 | 102.8 | 82.6 | 80 |
| gdn | 512 | 256 | 288 | 64.1 | 46.5 | 72 |
| ggu | 2048 | 256 | 512 | 130.7 | 82.6 | 63 |
| gdn | 2048 | 256 | 384 | 85.9 | 61.9 | 72 |

(16-pick tiles before: ggu T2048 307 us, gdn T2048 254 us: weights read once per tile.)

## Engine (ea919a1 + bf16 h, bench build, PLASM_PROF, c=1 MTP-3, T1 / K20 / p.95, prompt 1 of the vLLM list, 320 tokens, 125 steps)

| | per step | share of the step (4710 us) |
|---|---|---|
| verify MoE (40 x gu B4 13.5 us + 40 x dn B4 9.4 us) | 888 us | 18.9 % |
| draft MoE (3 x gu B1 5.6 us + 3 x dn B1 4.3 us) | 30 us | 0.6 % |

Floor of the MoE per step: verify 40 x (max(4, 2U MiB / 6.5 TB/s) + max(4, U MiB / 6.5 TB/s)),
drafts 3 x (4 + 4): 444 us (U 20) .. 628 us (U 31) -> 48 .. 68 % of floor (PLASM_PROF adds ~0.9 us
per dispatch). The output text is the same with f32 h and bf16 h (same sampled tokens).

## Pitfalls

- VOP2 v_cndmask with an SGPR src0 reads two constant-bus values (SGPR + VCC): gfx950
  allows one. The assembler accepts it; the result is wrong for half the lanes. Put both
  sources in VGPRs.
- NASM: a helper macro that %assigns a name the caller uses (BREAD _o) clobbers it.
