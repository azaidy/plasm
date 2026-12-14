# gdn group: gfx1201 -> gfx950 port notes

Kernels: k_conv4_silu, k_conv4_silu_b4, k_conv4_silu_b6, k_delta128, k_delta128_b4,
k_delta128_b6, k_delta128_b4_fast, k_gdn_norm_gate_q8, k_qk_norm_rope, k_gqa_gate,
k_gqa_gate_fast (all in `kernels/gfx950/qwen4/kernels/`).

Build: `make -f Makefile.gdn` (and `make -f Makefile.gdn verify`) in `kernels/`. All 11 build
with `-Wall -Werror` and give `0 invalid instructions`. The binaries are the same when built with the
qwen4 Makefile rule (`nasm -I kernels/ kernels/<k>.asm`).
Test: `test/gdn/gdn_test.py` (jobs `gdn_a`, `gdn_d`), run on the MI355X with ktest. All checks PASS.

Kernarg ABI and outputs: unchanged for all 11 kernels. No new encoders (no c4_extra_gdn.inc).
The helper macros (Q8_1 quantizer, 128-thread sum) are in `kernels/gdn_common.inc`. They use only the shared C4_* encoders.
The bodies of the b4/b6 variants are in `gdn_conv4_bn_body.inc` and `gdn_delta128_bn_body.inc`.

"max rel" = |err| / max(|ref|, 1e-3 * max|ref|). Q8_1 outputs: "q mism" = int8 values that are
different from a numpy quantization of the float64 reference (the limit is +-1 at rounding ties). d_rel = rel. error of the block scale.

| kernel | gfx1201 grid / block / lds | gfx950 grid / block / lds | mapping | max err | notes |
|---|---|---|---|---|---|
| k_conv4_silu | `Q4_SSM_CONV_DIM / 256 / 0` | same | block 256 = 4 wave64, 1 channel/thread | abs 6.1e-7, rel 5.8e-6 (3 chained steps); state exact | state rows +0x8000/+0x10000 use their own SGPR bases (13-bit offset). w uses 1 dwordx4 |
| k_conv4_silu_b4 | `Q4_SSM_CONV_DIM / 256 / 0` | same | same as above | abs 5.8e-7, rel 6.4e-6; st_out[0..3] exact | per-row VGPR offsets (0x8000 / 0xC000 strides) |
| k_conv4_silu_b6 | `Q4_SSM_CONV_DIM / 256 / 0` | same | same as above | abs 8.2e-7, rel 7.3e-6 (n_tok 4/5/6); st_out exact; slots >= n_tok untouched | |
| k_delta128 | `(32*128) / 128 / 2048` | same | 2 wave64 per head; LDS tree sums -> wave64 DPP sum + 1 LDS pair (GDN_SUM128) | Q8_1: 0/4096 q mism, d_rel 1.3e-5 (3 chained steps); state abs 1.1e-7, rel 1.1e-4 | fused Q8_1: each 32-lane half writes 1 block |
| k_delta128_b4 | `(32*128) / 128 / 2048` | same | as k_delta128; S column in v32..v159 | S_out abs 1.5e-7, rel 1.6e-4; Q8_1 0 mism, d_rel 2.2e-6 | 180 VGPRs, 72 SGPRs. Rows r*512 > 4095: 8 address VGPRs + offsets -4096..3584. 6896 B (slot 12 KiB OK) |
| k_delta128_b6 | `(32*128) / 128 / 2048` | same | as k_delta128_b4 | n_tok 6: S_out abs 2.6e-7, rel 3.1e-4; n_tok 5: S_out[5] / out[5] untouched; Q8_1 0 mism, d_rel 6.0e-6 | 6940 B (slot 16 KiB OK) |
| k_delta128_b4_fast | `(256*32) / 32 / 0` | `(256*64) / 64 / 0` | (c) same 256 WGs (hv*8+tile), 16 cols x 128 rows per WG; lane_k = lane>>2 (16) x 8 rows, lane_v = lane&3 x 4 cols; q/k dwordx2 per lane, DPP quad_perm broadcast; lane_k sum = row_ror 8/4 + permlane16/32 swap | S_out abs 9.7e-8, rel 8.8e-5; pre-norm out (over v) abs 5.3e-9, rel 1.7e-6 | 64 VGPRs (was 96). 2260 B. The S tile is 8 x dwordx4 per lane (64 B row segments, as before) |
| k_gdn_norm_gate_q8 | `(128*32) / 32 / 0` | `(128*64) / 64 / 0` | (c) same 128 WGs (t*32+hv); lane l has j = l and l+64; wave64 sum; 2 Q8_1 passes, 2 blocks each | Q8_1 0/4096 q mism, d_rel 1.2e-6 (chained after b4_fast) | same kernarg as k_delta128_b4 (main.asm push/pop r9 OK) |
| k_qk_norm_rope | `(18*256) / 256 / 1024`, B: `(B_VERIFY*32*256) / 256 / 1024` | same | block 256 = 4 wave64; LDS tree sum kept (64-bit EXEC) | pos 5: abs 5.7e-7, rel 1.0e-5; pos 1500: abs 2.0e-4; pos 2040..2043 (B=4): abs 3.4e-4; gate/V copies exact | large-pos error comes from the fp32 angle path of the source (turns = f32(pos*freq)/2pi). The GPU error is 2.4e-4 against an fp32-angle model. v_sin/v_cos are correct above 256 turns (pos 2043 = 325 turns) |
| k_gqa_gate_fast | `(16*32) / 32 / 0`, B: `(B_VERIFY*16*32) / 32 / 0` | `(16*64) / 64 / 0`, B: `(B_VERIFY*16*64) / 64 / 0` | (c) same WGs; lane l holds d = 4l..4l+3 (1 dwordx4 covers the head row; was 2 per lane); wave64 DPP sum | abs 2.8e-7, rel 3.2e-4 (seq 1, 37, 1001..1004, 2044..2047) | out_q8 must stay 0 (as gfx1201) |
| k_gqa_gate | `(B*16*32) / 32 / 1024` | `(B*16*64) / 64 / 1024` | (c) same WGs; lane l handles d = l + 64k (k = 0..3); wave64 DPP sum | F32: abs 2.7e-7, rel 1.4e-4 (seq 37, 501..504); Q8_1 out: 1/16384 q mism (+-1), d_rel 9.1e-7 | main.asm loads it (LOAD_K) but does not launch it now |

## For the host port (main.asm)

* Launch changes (ENQ `grid_x, block_x, lds`):
  * `ENQ KSLOT_DELTA128_B4_FAST, (256*64), 64, 0, 1` (was `(256*32), 32`)
  * `ENQ KSLOT_GDN_NORM_GATE_Q8, (128*64), 64, 0, 1` (was `(128*32), 32`)
  * `ENQ KSLOT_GQA_GATE_FAST, (16*64), 64, 0, 1` (decode and MTP draft paths, was `(16*32), 32`)
  * `ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*16*64), 64, 0, 1` (verify path, was `(B_VERIFY*16*32), 32`)
  * k_gqa_gate if it is launched again: `(B*16*64), 64, 1024`.
  * conv4_silu (all 3), delta128 / _b4 / _b6, qk_norm_rope: no change.
* Slot sizes: all in their slots (largest: k_delta128_b6 6940 B in its 16 KiB slot, k_delta128_b4 6896 B in its 12 KiB slot, all others < 2.3 KiB in 4 KiB slots).
* Kernarg: no change. Unused kernarg fields stay unused (b4_fast does not use out_q8 / z / ssm_norm. norm_gate uses out_q8, qkv, z, ssm_norm).
* Same as gfx1201 (no change, written here for the host port):
  * k_delta128_b4_fast writes the pre-norm out over the V region of ACT_QKV_CONV (t*32768 + 16384 + hv*512). k_gdn_norm_gate_q8 reads it.
  * The delta kernels use hk = hv & 15 (GGUF tiled order). The comment in gfx1201 verify_unit.py says hv >> 1. The kernels are the reference.
  * k_qk_norm_rope / k_gqa_gate* use the KV cache layout [max_seq = 2048, 2, 256] f32 (4 MiB per layer).
* The state of k_delta128_b4/_b6 lives in VGPRs across tokens. The kernels need 180 VGPRs per wave64 (2 waves per WG). This is in the descriptor.
