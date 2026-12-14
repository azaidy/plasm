# perf_hc2 - gfx950 perf pass round 2: the B=4 mHC chain

Scope: the verify-path (B=4) HC mix. It runs 81 times per MTP step (2 per layer and the final
output mix). Before: `HC_COMB_NORM` | `HC_NORM` -> `GEMV_Q8_B4_K8192` (down/inject, M=260) ->
`HC_UP_MIX_B4`. That is 3 dispatches and ~1231 us per step.
After: `HC_DN_B4` -> `HC_UP_MIX2_B4`. That is 2 dispatches and 954 us per step. All outputs
are **bit-identical** to the old chain.

## Design

### k_hc_dn_b4 (new, slot 0x66000, 2524 B): combine + norm + Q8_1 + split-K down GEMV

* Why the norm cannot be dropped: `HC_UP_MIX` reads the f32 norm output (`ACT_XN`), and the
  combine writes `ACT_RES_HC` in place. A writer for both stays. The Q8_1 output
  (`ACT_XN_Q8`) had one reader only (the K8192 GEMV), so it now stays in LDS.
* Split-K by stream: the K8192 GEMV already sums wave c = stream c (64 Q8_0 blocks, one per
  lane, `C4_WAVE64_SUM`). Then it adds the 4 wave sums as `(p0 + p1) + (p2 + p3)`. Thus a
  workgroup (tok, c, g) needs only ONE norm group (tok, c, 2048 elements). That is the same
  work as one `k_hc_comb_norm` workgroup: 32 KB of input, not the full 128 KiB.
* Workgroup (tok, c, g), tgid = g*16 + tok*4 + c, 256 threads:
  * Phase A = the `k_hc_comb_norm` / `k_hc_norm` code (thread t owns elements 8t..8t+7):
    the same ops and summation order. Q8_1 quad quantizer -> LDS (qs at 16-B aligned
    `l*32`, d at `l*4`). Workgroup g == 0 also stores `ACT_XN` and the combined res to
    `ACT_HC_RES_NEW`.
  * Phase B = rows g*16 + w*4 + i (4 rows per wave). Lane l = block l of stream c:
    8 dot4, `(dw*dx) * float(isum)`, then 4 interleaved wave64 sums. These are the same DPP /
    permlane steps in the same order as `C4_WAVE64_SUM_F32`. Lane 0 stores
    `P[c][tok][row]` (`ACT_HC_PART`, c stride 8 KiB, tok stride 2 KiB).
  * W_down loads are issued last (after the phase A loads), so phase A hides the HBM latency.
* Why `ACT_HC_RES_NEW`: the other 16 workgroups of the same stream still read
  `ACT_RES_HC`, so an in-place write would race. The next kernel copies the buffer back.
* Kernarg 88 B: res_hc, block_out (0 = `k_hc_norm` mode: no combine, y = (x*inv)*w),
  inject, shexp_out (0 = none), shexp_gate, norm_w, out_xn, res_new, W_down, P, M, eps.
  Launch: grid `16*ceil(M/16)*256` (M=260: 69632, M=256: 65536), block 256, LDS 2560.
  124 VGPRs.

### k_hc_up_mix2_b4 (new, slot 0x68000, 2708 B): up + mix after k_hc_dn_b4

* `lo = (P0 + P1) + (P2 + P3)`. This is the same f32 adds as the K8192 GEMV quad DPP
  (commutative adds), so it is bit-identical.
* lo phase: as in `k_hc_up_mix_b4` (silu, 32-lane amax, Q8_1 -> LDS).
* New up/mix mapping: lane = h*32 + c*8 + b (2 columns per wave, stream c, Q8 block b). Each
  lane loads its own 34-B W_up block one time, and does the 4 tokens in-lane.
  * Per token, the block value is `(f0+f1)+(f2+f3)` over the four 8-byte sub-dots. Then
    3 DPP steps (quad_perm 1032, quad_perm 2301, row_half_mirror) give the same balanced
    tree as the old 32-lane `C4_HALF32_SUM`.
  * The sigmoids go to the c = 0 lanes (row_shl 8, permlane16_swap, row_shl 8). Then the
    fma chain runs over c in the old order.
  * The old kernel used 16 half-wave sums + 16 redundant sigmoids per wave. The new kernel
    has about half the VALU work.
* Side effects that `k_hc_dn_b4` cannot do:
  * res_new != 0: copy `ACT_HC_RES_NEW` -> `ACT_RES_HC` (waves 0..1 of each workgroup,
    one column slice each).
  * inj_out != 0: workgroup 0 writes inject rows 256..259 to `ACT_HC_LO_INJ + 1024`, as the
    GEMV did. The next combine and the layer-0 `k_hc_combine` read them there.
* Waves 0 and 1 quantize cur (one pass each; the old kernel used 2 passes in wave 0).
* Kernarg 64 B: cur, cur_q8, W_up, P, xn, res_new (0 = no copy), res_hc, inj_out (0 = none).
  Launch: grid 65536, block 1024, LDS 1664. 124 VGPRs.

The first version of the up phase put the 4 tokens on lanes (lane = h*32 + t*8 + b). That
loaded each W_up block 4 times per wave. Its W fetch cost 3.9 us in the bench (old kernel:
0.9 us; measured with a variant without W loads). Aligned offsets and no-copy / no-inject
variants made no difference. The c-on-lanes mapping fixed it.

## Tests (KTEST_REPS=1)

`test/misc/hc2_test.py` runs the old chain and the new chain in one job on the same inputs:
M=260 combine+shexp, M=260 combine no-shexp, M=260 norm only, M=256 combine+shexp (final).
Result: **27/27 PASS, bit-identical**. The checked outputs are res_hc, xn, cur, cur_q8,
lo = P-sum vs the GEMV output, and inject out. The float64 sanity reference gives
nrm 3.3e-2 for the whole chain. This comes from Q8_1 activation rounding, and it is the same
for the old chain.

Engine: the generated text is the same as the baseline build (same tree without the
host change, run0). MTP acceptance is also the same: 20 steps, 2.80 tok/step.

## Timing

Bench: `test/misc/time_hc2.py`, VRAM, 64 weight sets (278 MB, larger than MALL), one
launch per chain stage, median us. The bench is higher than the engine for all of these.

| kernel | old us | new us |
|---|---|---|
| k_hc_comb_norm (shexp) | 6.44 | - |
| k_gemv_q8_b4_k8192 (M=260) | 7.20 | - |
| k_hc_up_mix_b4 | 10.04 | - |
| k_hc_dn_b4 (M=260) | - | 9.28 |
| k_hc_up_mix2_b4 | - | 9.14 |
| chain | 23.7 | 18.4 |

With MALL-resident weights (HC2_NSET=4), the times stay the same (DN 9.6, UP_MIX2 9.3).
Thus HBM latency of the weights is not the limit, and a weight prefetch would not help.

Engine profile (PLASM_PROF). run0 = same tree without the host change; run1 = new.
ple1 = the B=4 PLE base (before this pass).

| row (per MTP step) | ple1 | run0 | run1 |
|---|---|---|---|
| HC_UP_MIX_B4 | 81 x 6.97 = 565 | 81 x 6.96 = 564 | - |
| GEMV_Q8_B4_K8192 | 81 x 4.17 = 338 | 81 x 4.16 = 337 | - |
| HC_COMB_NORM | 79 x 4.23 = 334 | 79 x 4.09 = 323 | - |
| HC_NORM (B4 grid 4096, 2/step) | ~8 | ~8 | - |
| HC_DN_B4 | - | - | 81 x 5.76 = 467 |
| HC_UP_MIX2_B4 | - | - | 81 x 6.01 = 487 |
| HC chain total | ~1245 | ~1232 | 954 |
| dispatches / step | 965 | 965 | 884 |
| kernel sum / step | 5110 | 5039 | 4815 |
| step span (us) | 5408 | 5310 | 5107 |

Speed line: run0 528.3 tok/s, run1 549.0 tok/s. These are single runs of 56 tokens, so they
are noisy. Use the per-step span.

Roofline: the chain reads ~4.5 MB of weights per mix (W_down 2.26 MB + W_up 2.23 MB). At
6.5 TB/s that is ~0.7 us. Each kernel is now ~1.8-2.2 us above the ~3.8-4 us profiled
dispatch floor. The remainder is the dependent in-kernel chain:
* DN: kernarg -> L2 loads -> combine / sum of squares -> barrier -> norm / Q8 -> barrier ->
  dots -> wave sums -> store.
* UP_MIX2: partials from other XCCs -> lo quantization -> barrier -> dots -> barrier ->
  Q8_1 of cur -> store.

## Host changes (main.asm, B_VERIFY == 4 only; the B5/B6 code path is unchanged and builds)

* New helper `run_hc_fused_b4(rdi = block_out | 0, rsi = down_w, rdx = up_w, ecx = M,
  r8 = norm_w, r9 = shexp_out | 0)`. It enqueues HC_DN_B4 (grid `ceil(M/16) << 12`, block
  256, LDS 2560, barrier) and HC_UP_MIX2_B4 (65536 / 1024 / 1664, barrier).
* `.b4_skip_ple`: layers 0 / 1 call `run_hc_fused_b4` in norm-only mode (rdi = 0). Layers
  >= 2 skip, because the previous layer already did this mix.
* `.b4_after_mixer`: `k_hc_comb_norm` + `run_hc_mix_b4_after_norm` -> `run_hc_fused_b4`
  (block_out = ACT_BLOCK_OUT, no shexp, hc_ffn_*).
* `.b4_post_ffn_fused` (layers 1..39): `k_hc_comb_norm` with the next layer's norm ->
  `run_hc_fused_b4` with the next layer's hc_attn_{down_inject, up, norm} (ACT_MOE_OUT,
  ACT_SHEXP_OUT). After L39, it uses g_out_hc_{down, up, norm} with M = 256.
* After the layer loop, the final `run_hc_mix_b4_after_norm` is removed (B=4). The
  `ACT_RES_HC -> ACT_H_TRUNK` copy now runs after the final mix. `ACT_RES_HC` already holds
  the final value at that point: the copy-back in `k_hc_up_mix2_b4`.
* INCBIN / LOAD_K for the 2 kernels.
* qwen4_consts.inc:
  * `KSLOT_HC_DN_B4 0x66000`, `KSLOT_HC_UP_MIX2_B4 0x68000` (8 KiB slots each).
  * `ACT_HC_RES_NEW 0x223A4000` (128 KiB) and `ACT_HC_PART 0x223C4000` (32 KiB), in the
    unused gap before ACT_LOGITS.
* Makefile: KERNELS += k_hc_dn_b4 k_hc_up_mix2_b4. Makefile.misc: same.
* In the B=4 path, `k_hc_comb_norm`, `k_gemv_q8_b4_k8192` (hc) and `k_hc_up_mix_b4` are no
  longer called. They stay loaded (B5/B6 builds and the tests use them).

## Goal 3 (merge DN + UP_MIX2): not built

A merge would need a grid-wide barrier: every lo value needs all 4 x 65 row groups of
partials. The grid-barrier bench (bench/gridbar.py) gives 2.2 us per two-level sc1 barrier at 256 workgroups.
P (16 KB per workgroup) would then need sc1 loads. The dispatch saved is ~2.4-3.8 us, so the
net gain is at most ~1 us per mix (~80 us/step).
The cost and risk:
* One persistent workgroup shape for both phases (the 32-column Q8_1 of cur needs
  1024-thread workgroups, DN uses 256).
* Co-residency of all workgroups.
* The res copy-back ordering.

The gain is not clear, so I did not build it.

## Left

* Both kernels are now latency chains (see the roofline above). The next options:
  * DN with 5 rows per wave (208 workgroups, no CU doubling at 272 workgroups).
  * Let a downstream kernel quantize cur so that UP_MIX2 needs no second barrier. This
    changes other kernels.
