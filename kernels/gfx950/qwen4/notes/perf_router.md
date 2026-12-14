# perf pass: router GEMV / shexp gate / router top-8 / dedup (gfx950)

Kernels: k_gemv_bf16, k_gemv_f32, k_moe_router, k_moe_dedup_b6, k_moe_dedup_b4,
k_router_select_dedup_b4 (fused). Encoders: kernels/c4_extra_router.inc (9/9 llvm-mc pass).
Timing job: test/misc/time_router.py (old and new binaries in one job, round-robin,
GEMV weights at random offsets in a 1.5 GiB pool, KTEST_VRAM=1 PLASM_PROF=1).
Bit-exact A/B against the old binaries: `time_router.py build|check cmp` (364 compares, 0 DIFF).

## Results (median us, VRAM, PLASM_PROF; tiny-kernel floor here ~4-5 us median, ~2.6 min)

| kernel | shape | old | new | notes |
|---|---|---|---|---|
| MOE_DEDUP_B6 | 64/64/1024, n=32 | 33.2 | 4.5 | parallel dedup, bit-exact |
| MOE_ROUTER B=4 | 1024/256/3072 | 13.2 | 5.1 | one wave per token, bit-exact |
| MOE_ROUTER B=1 (draft) | 256/256/3072 | 11.1 | 4.8 | same kernel |
| GEMV_F32 shexp gate B=4 | M=1 K=2048 | 7.0 | 4.7 | all loads in flight |
| GEMV_BF16 router B=4 | 256x2048, cold W | 10.6 | 6.7 | all loads in flight |
| GEMV_BF16 B=1 (draft router) | 256x2048 | 9.3 | 6.3 | |
| GEMV_BF16 PLE key B=1 (x4/step) | 8192x2048 | 9.8 | 9.2 | 32 MiB, BW bound |
| GEMV_BF16 PLE val B=1 (x4/step) | 2048x2048 | 8.3 | 6.4 | |
| fused router+dedup+shexp gate B=4 | 256/256/1280 | 53.4 (3 dispatches) | 4.9 (1) | needs host change |
| PLE key as ONE B=4 call | 8192x2048 | 4 x 9.8 | 17.6 | needs host change |
| PLE val as ONE B=4 call | 2048x2048 | 4 x 8.3 | 9.0 | needs host change |

Roofline: router W 1 MiB -> 0.2 us at 5 TB/s; the cold-W GEMV is one HBM/TLB round trip
(~2 us) + ~0.7 us issue/VALU above the floor. Dedup / top-8: a few hundred VALU ops ->
at the dispatch floor.

## What changed

* k_moe_dedup_b6 / _b4: lane i = pick i. table[e] = -1, ds_min_u32 table[e] <- i gives the
  first pick of each expert (LDS ops of one wave run in order: no waits between them);
  first = (f == i), rank = v_mbcnt(first ballot), r(i) = ds_bpermute(rank, f(i));
  ids[r] = e, ds_or mask / slot nibbles. Same tables as the serial loop.
  k_moe_dedup_b4: LDS 512 -> 1024 B (256-entry table); main.asm has no ENQ of it.
* k_moe_router: one wave64 per token, lane l holds logits l, l+64, l+128, l+192. The LDS
  trees of the old kernel are rebuilt exactly: strides 128/64 in-lane, 32/16 with
  v_permlane32/16_swap, 8/4/2/1 with DPP row_shl (lane l < s reads lane l+s). Same add
  pairs -> same sum bits; same "other > self" rule (v_cmp_ngt + cndmask; NaN keeps self)
  -> same ids on ties (the tree winner on ties is NOT the lowest index; "tree ties" test).
  Launch unchanged; waves 1..3 of each 256-thread group exit at once.
* k_router_select_dedup_b4 (rewritten, new ABI): B waves (B = n_tok) in one group,
  wave w = token w runs the router; picks go to LDS; after s_barrier wave 0 runs the
  b6 dedup (4-bit nibbles, 48 entries = the verify-path layout). Optional shexp gate:
  wave w computes dot(W_sg, x[w]) (16 dwordx4 loads issued before the router loads).
* k_gemv_bf16 / k_gemv_f32: fast paths for K % 2048 == 0 and (B=1 or n_tok == 4): all
  loads of a 2048-element chunk issued before one wait (old loop: 2 dependent memory
  round trips per 256 elements). Other shapes run the old loop. VGPRs 154 / 168.

## Host changes (not applied; main.asm is not mine)

1. Verify path, fuse router + dedup + shexp gate (removes 2 dispatches per layer = 80/step):
   * delete `call run_gemv_f32_b4` block (main.asm 2244-2252)
   * replace ENQ KSLOT_MOE_ROUTER (2255-2262) by the fused ENQ:
     ```
     ALLOC_KA r9
     lea rdx,[rbx+ACT_TOPK_IDS]      ; mov [r9+0x00],rdx
     lea rdx,[rbx+ACT_TOPK_W]        ; mov [r9+0x08],rdx
     lea rdx,[rbx+ACT_ROUTER_LOGITS] ; mov [r9+0x10],rdx
     lea rdx,[rbx+ACT_UNIQ_IDS]      ; mov [r9+0x18],rdx
     lea rdx,[rbx+ACT_UNIQ_MASK]     ; mov [r9+0x20],rdx
     lea rdx,[rbx+ACT_UNIQ_SLOTS]    ; mov [r9+0x28],rdx
     mov dword [r9+0x30],B_VERIFY
     lea rdx,[rbx+ACT_SHEXP_GATE]    ; mov [r9+0x38],rdx
     mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp] ; mov [r9+0x40],rdx
     lea rdx,[rbx+ACT_CUR]           ; mov [r9+0x48],rdx
     mov dword [r9+0x50],16
     mov dword [r9+0x54],8192
     ENQ KSLOT_RTR_DEDUP_B4, (B_VERIFY*64), (B_VERIFY*64), 1280, 1
     ```
   * delete ENQ KSLOT_MOE_DEDUP_B6 block (2276-2286)
   * shexp-down `run_gemv_q4_0_b4` (2288-2296): `xor r9d,r9d` -> `mov r9d,1` (it read
     SWIGLU output and relied on the dedup packet's barrier bit).
   KSLOT_RTR_DEDUP_B4 (0x4A000) is already loaded by LOAD_K.
2. PLE (layer 1, verify): the 8 B=1 calls (%rep B_VERIFY, main.asm 1838-1862) read the
   same W 4 times; use 2 `run_gemv_bf16_b4` calls (key: ecx=Q4_HC_DIM, eax=32768,
   r10d=8192, r9d=1; val: ecx=Q4_N_EMBD, eax=8192, r10d=8192, r9d=0). x is in GTT
   (KSLOT_HOST_PLE): the engine shows 57-66 us per B=1 call (VRAM-x test: 6-10 us), so
   measure in the engine; copying the 4 x 8 KiB x to VRAM first (KSLOT_COPY_F32) may be
   needed for the B=4 call (each wave reads 32 KiB of x).
3. Draft path (B=1, 3/step): the fused kernel with n_tok = 1 could also replace
   run_gemv_f32 + MOE_ROUTER (it writes ACT_UNIQ_* too); small gain, not done.

## Left

* Router GEMV + router/dedup in one dispatch (last-workgroup pattern, device-scope atomic
  counter + sc1 stores/loads across XCCs) would remove one more dispatch per layer; needs
  a counter dword in VRAM (host change). Not done.
* B=4 GEMV with large M (PLE key) is L2-bandwidth bound on x (each 1-row wave reads 32 KiB
  of x); a multi-row-per-wave variant would need a new launch shape.
