# GPU decode loop, step 1 (host fix 2): one host sync per MTP step

Status: done on top of the B=4 bandwidth kernels (perf_bw.md). The engine output
is the same as before this change for the default prompt (same text, 56 tokens, 19 MTP steps,
2.94 tok/step).

## What changed

Before: each MTP step had 4 host round trips. Each of the 3 draft steps
(`qwen4_mtp_step`, do_lm_head = 1) ended in `kfd_sync`. The host then read the
draft argmax (KSLOT_HOST_ARGMAX) and embedded the next draft token on the CPU
(`qwen4_embed_token`). Before the verify, the host embedded the 4 tokens and ran
the Engram PLE lookup (`qwen4_ple_lookup`) on the CPU. The verify ended in a
sync for acceptance.

After: the draft steps and the verify are chained on the GPU. The host does
one `kfd_sync` per MTP step, after the verify.

* Load (`gguf_qwen4.asm`): the shard 1 upload now includes `token_embd.weight`
  (last tensor, Q5_K, 248320 x 1408 B; upload size = its offset + its size).
  The shard 2 Engram table (`per_layer_token_embd.weight`, IQ4_NL, 72 B rows,
  data from 0xc0 to the end of the file) is uploaded to VRAM too. Both use the
  new `alloc_vram_chunks` helper: 1 GiB KFD_ALLOC_VRAM_PUBLIC chunks, and a
  check that chunk i is at base + i GiB (fatal 0xDEAD0005 if not). Shard 2 is
  mapped with plain `mmap_ro_file` again (MAP_POPULATE has no use: the decode
  loop does not read the table on the host; the sequential copy faults it in).
  The host mmaps stay for the prefill, which keeps the host lookups.
* Device token history `ACT_TOK_HIST` (u32 by position, in the state BO).
  The host writes the prompt (after tokenization) and each verified token t0
  (top of the decode loop, through the BAR). The drafts write their argmax
  into it. `ACT_PLE_PARAMS` holds the PLE hash parameters (u64 mult[4],
  off[16], voc[16], copied from the GGUF metadata at load).
* `qwen4_mtp_step` (all callers, also the prefill): `k_tok_embed` embeds
  `ACT_TOK_HIST[pos + 1]` into `ACT_TOK_EMB` on the GPU (was: host embed into
  KSLOT_HOST_EMB). The draft argmax goes to `ACT_TOK_HIST[pos + 2]` (was:
  KSLOT_HOST_ARGMAX). Flag bit 1 ("chained", ecx = 3 for drafts, 2 for the
  k == MTP_K KV fill): no `kfd_sync`, only a `kfd_kick`. The prefill calls it
  with ecx = 0 as before (KV only, sync). It no longer resets the kernarg ring.
* `qwen4_forward_batch4`: `k_tok_embed` (n = B_VERIFY) embeds
  `ACT_TOK_HIST[base_pos .. +B-1]` straight into the 4 res_hc streams (it
  replaces `k_init_hc`) and copies the B token ids to KSLOT_HOST_DRAFTS (GTT)
  for the host. `k_ple_lookup` (barrier 0, parallel to the embed) writes
  `ACT_PLE_EMB` (it replaces the host PLE loop and the `k_copy_f32` of the
  host PLE vectors). No kernarg ring reset.
* Decode loop end (`.dec_done`): one `kfd_sync` before the timer stops (a
  chained KV fill can still run when the loop stops at an EOS bonus token).
* Decode loop (`_start`): the kernarg ring is reset after the prefill and
  after each verify sync (the GPU is idle then). The KV fill that follows
  (k == MTP_K) and the next 3 drafts and the verify use the ring after that
  (about 800 of 5632 slots per step). After the sync the host reads the draft
  tokens d1..d3 from KSLOT_HOST_DRAFTS and the verify argmaxes from
  KSLOT_HOST_ARGMAX, then does acceptance and printing as before.
* Dispatches per MTP step: +3 (`k_tok_embed` of each draft). The verify has
  the same count (embed replaces init_hc, PLE lookup replaces the copy).

## Kernels (KSLOT 0x6D000 / 0x6E000, misc group, `kernels/Makefile.misc`)

| kernel | grid / block / lds | kernarg | size |
|---|---|---|---|
| k_tok_embed  | n*2048 / 256 / 0 (WG = one 256-element super-block) | dst, tok ptr (u32[n]), table, hc_dst (0 = none), tok_copy (0 = none) | 688 B |
| k_ple_lookup | n*16*64 / 64 / 0 (one wave per (token, head)) | dst, hist, table, params, u32 pos0, u32 n | 856 B |

* `k_tok_embed` follows `qwen4_embed_token` operation by operation:
  `float(q) * (float(sc) * d) - float(m) * dmin` with separate v_mul / v_sub
  (no FMA), fp16 d / dmin by v_cvt_f32_f16 (denormals kept on both sides).
  Each lane gets its scale bytes with 3 byte loads (j = e >> 5).
* `k_ple_lookup` does the hash in SALU: u32 x u64 products (low 64 bits) from
  s_mul_i32 + s_mul_hi_u32, xor, then `u64 % voc[h]` by a 64-step restoring
  long division (exact for all u64 values: a carry out of `r << 1` forces the
  subtract). The IQ4_NL kvalues are 4 VGPR byte tables read with v_perm_b32;
  `float(kvalue) * d` as on the host.
* New encoders (`kernels/c4_extra_gpuloop.inc`, 6/6 pass cdna4_verify.py
  against llvm-mc): s_subb_u32, s_cselect_b64, s_xor_b64, s_lshl_b64,
  s_lshr_b64, s_mul_hi_u32.
* Test: `test/misc/gpuloop_test.py` (Python references of the exact host math;
  bit compare). 14/14 PASS, 0 bit mismatches: embed n=1, n=4 (+ res_hc
  broadcast + token copy), PLE n=4 at pos0 = 0, 1, 5, 8, 36, 40 with EOS
  resets, n=1, and 3 cases with 64-bit vocab sizes (2^32+15, 2^63+12345,
  2^64-1, 1, 2, 7, ...; head offsets set so that the row is known).
* Time in the engine profile: k_tok_embed 4.4 us, k_ple_lookup 4.4 us (the
  dispatch floor with PLASM_PROF).

## Coherence (why the host / GPU data exchange is safe)

* Host -> GPU: `ACT_TOK_HIST[t0]` is written through the BAR into VRAM like the
  kernarg ring. The doorbell kick does the HDP flush, and the dispatch acquire
  makes the data visible (same path as the VRAM kernargs).
* GPU -> host: only GTT data (KSLOT_HOST_ARGMAX, KSLOT_HOST_DRAFTS, written with
  sc0 sc1). The host does not read VRAM through the BAR.
* The host overwrites a history slot that a draft wrote only for the bonus
  token (position base + k + 1 when k < MTP_K). It does that after the sync.

## Results (default prompt, single runs, one MI355X)

| | before | this change |
|---|---|---|
| host gaps per MTP step (PLASM_PROF, gaps between dispatches) | 115.8 us (4.4 gaps) | 20.4 us (1 gap) |
| - draft -> next draft / verify -> draft 1 | 3.0 x 19.8 us | - |
| - draft 3 -> verify (host embed + PLE of 4 tokens) | 48.8 us | - |
| - KV fill (k == 3) -> draft 1 | 0.4 x 20.5 us | - |
| - verify -> next step (the one sync) | (in the 3.0 x 19.8) | 20.4 us |
| step span with PLASM_PROF | 4451 us | 4436 us |
| decode (no prof) | 76 ms, 736.8 tok/s (3 runs) | 74 / 74 / 74 / 75 ms, 756.8 / 746.7 tok/s (4 runs) |
| decode with PLASM_PROF | 84 ms, 666.7 tok/s | 84 ms, 666.7 tok/s |
| startup: process start -> upload done / -> first output | 8.8 s / 12.5 s | 11.8 s / 15.4 s (+2.9 s: +0.33 GiB token_embd, +11.5 GiB Engram copy, plain mmap) |

The profile shows the kernel sum up by 81 us per step (all kernels about
1-2 % longer, the new dispatches about 13 us) while the gaps are 95 us lower.
The PLASM_PROF numbers are not a good basis for this (it adds ~0.9 us per
dispatch); the non-prof decode time is 2 ms (2.6 %) lower. The decode time has
1 ms resolution over 56 tokens.

## The remaining gap (20.4 us per step)

It is the verify sync: the signal poll wakes the host, the host does
acceptance, prints the tokens (one write syscall per token), resets the ring,
and enqueues the KV fill / the next draft. The GPU starts again only at the
first doorbell (packet 16 after the sync, or the `kfd_kick` at the end of the
first draft).

## Host fix 3: no host sync in the decode loop

The host enqueues step N+1 before step N ends. It waits only for a free
kernarg half and reads the token ring to print the text.

* `k_step_accept` (one WG of 256) is the first packet of step N+1. It reads
  the verify argmax (GTT `KSLOT_HOST_ARGMAX`) and the drafts
  (`ACT_TOK_HIST[P+1..]`), gets k, emits d_1..d_k and the bonus v[k] into
  the GTT ring `KSLOT_STEP_RING` with the old host-loop rules (stop before an
  EOS id, stop when count reaches 80), writes v[k] to `ACT_TOK_HIST[P+k+1]`,
  and updates the device state `ACT_STEP_STATE` {P, K = sum of k, k_last,
  count, stop, steps, acc} and the GTT mirror {acc, stop, count, steps}.
  Unit test: `test/misc/accept_test.py` (11 cases, 300 patch entries).
* Kernarg patch: the host builds step N+1 as if all earlier k were 0
  (pos = P_0 + N). `PREG` records each step-dependent field in a VRAM table
  {u64 VA, u32 stride, u32 kind}; `k_step_accept` adds K * stride (kind 0
  u32, kind 1 u64) or k_last * stride (kind 2 u64). Fields: positions, GQA
  lengths, token history pointers (draft / verify / KV fill), draft 1
  h_in = `ACT_H_TRUNK[k_last]`, and the checkpoint reads (GDN S, conv, PLE
  conv). About 98 entries per step. When stop is set it does not patch.
* Checkpoints: two groups of B_VERIFY slots 64 MiB apart (group 0 = slots
  0.., group 1 = `ST_GROUP1`). Step N reads group N & 1 (slot k_last, patch)
  and writes group (N + 1) & 1. No host slot ring.
* KV fill (k == MTP_K): always enqueued after the verify, KV only (flags
  bit 2: no Q projection, exits after QK_NORM_ROPE; 13 dispatches). For
  k < MTP_K the KV at P + MTP_K - 1 is junk, but the next drafts write that
  position before they attend to it. This needs fewer lines than a B=2 MTP
  pass (which needs batched MTP kernels).
* Packet order: `q4_enqueue` (= kfd_enqueue in main.asm) stages the packets
  of step N+1 while the host writes its kernargs and patch table; then the
  host enqueues the accept packet, then the staged packets, then kicks. So
  the accept never runs before the kernargs it patches are written.
* Kernarg ring: two halves by step parity. Step N reuses the half of step
  N-2 when mirror.acc >= N-1 (the accept of step N-2 ran, so step N-2 is
  complete).
* Stop: the host sees the stop flag one step late; the speculative step that
  is already queued runs with unpatched kernargs (no patch after stop) and is
  drained by the final `kfd_sync` after the timer stops.
* A/B: `-DGPU_LOOP_SYNC` adds a `kfd_sync` after each step.

### Results (one MI355X)

| | fix 2 | fix 3 |
|---|---|---|
| 16-prompt benchmark (1256 tokens, 494 steps) | 1941 ms, 647.1 tok/s, 3.929 ms/step | 1950 ms, 644.1 tok/s, 3.947 ms/step |
| output text, 16-prompt benchmark + default prompt | - | identical |
| host gaps per step (PLASM_PROF, default prompt) | 20 us | 0 us (100 % busy) |
| KV fill per step (PLASM_PROF) | 17 dispatches, k == 3 steps only | 17 dispatches, 76 us, every step |
| k_step_accept (PLASM_PROF) | - | 5.0 us |
| default prompt, `-DGPU_LOOP_SYNC` (no overlap) | - | 79 ms (vs 75 ms) |

The removed gap (20 us) and the accept (5 us) are about equal to the extra
KV fill work in the steps with k < 3 (17 dispatches), so the speed does not
change.

### Fewer MTP dispatches (follow-up)

The cost of a small dispatch is mostly fixed (about 2.5 us, also when empty),
so the fill must have fewer dispatches; a device-side skip or running the
fill next to draft 1 (tried: interleaved one barrier stage ahead with own
scratch, 16-prompt benchmark -3 ms only) do not help.
* `k_gemv_q5k` batch mode: grid B * M * 64, rows >= M use input
  x + b * x_stride and write y[b * M + row]. eh_proj of the 4 HC streams is
  one dispatch instead of 4 in every MTP pass (3 drafts + fill: -12
  dispatches per step).
* The KV fill does not run the Q projection (-1 dispatch).
* All 13 fill dispatches that remain are on the K / V path of the one MTP
  layer (embedding, 2 norms, pack, eh_proj, HC pre-mix (5), K, V, RoPE + KV
  store).

| 16-prompt benchmark, run back to back | ms | ms/step | tok/s |
|---|---|---|---|
| fix 2 | 1941 / 1940 | 3.927 | 647.4 |
| fix 3 | 1950 / 1951 / 1951 | 3.949 | 643.8 |
| fix 3 + fewer MTP dispatches | 1934 / 1930 | 3.907 | 650.8 |

Output text and MTP steps (494) are identical to fix 2.
