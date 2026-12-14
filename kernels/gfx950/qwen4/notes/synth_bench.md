# Synthetic benchmark options (concurrency 1)

`qwen4_kfd [--model-dir D] [--synth-isl N] [--max-tokens N] [--ignore-eos] [prompt]`

* `--synth-isl N` (1..2048): the prompt is N token ids, no chat template.
  Generator: xorshift32 (x ^= x << 13; x ^= x >> 17; x ^= x << 5), seed
  0x2545F491, id = 256 + x % 240000 for each token in order. The ids are in
  the regular BPE range [256, 240256): no byte tokens, no special / control
  tokens (those start at 248044: <|endoftext|> 248044, EOS 248046, im_start /
  im_end above). Same ids on every run.
* `--max-tokens N` (default 80): output cap (k_step_accept kernarg +0x3C). The
  run stops with an error if prompt + N + MTP_K + 1 > Q4_MAX_SEQ (2048): the
  last verify step writes up to MTP_K + 1 positions past the last output.
  ISL 1024 with MTP_K = 3 allows N <= 1020.
* `--ignore-eos`: the host does not stop on an EOS first token and the accept
  kernel gets im_end = 0xFFFFFFFF, which also disables its EOS ids (s51, s52).
* Every run prints `Summary: ISL .. OSL .. TTFT (ms): ..  Decode time (ms): ..
  Speed (tok/s x100): ..  MTP steps: ..  Avg tok/step (x100): ..`. TTFT = the
  prefill wall time (the first output token is the argmax of the last prefill
  token); prefill is token by token (~6.8 ms per token).
