# kernels/gfx950/qwen4/Makefile - Qwen4-35B-A3B engine for MI355X (gfx950)
BUILD := build
MTP_K ?= 3
DF2 ?= 0
SAMPLING ?= 0
SMPX := $(if $(filter 1,$(SAMPLING)),_smp)
SMP_BINS := $(if $(filter 1,$(SAMPLING)),$(BUILD)/k_sample.bin $(BUILD)/k_lmhead_q4_0_b4_r128_smp.bin $(BUILD)/k_lmhead_q4_0_b4_r128_hs_smp.bin smp_host.inc)
DF_BINS := $(if $(filter 1,$(DF2)),$(patsubst %,$(BUILD)/%.bin,k_df_gemv_q8_b8 k_df_norm k_df_conv0 k_df_attn \
           k_df_kv_ring k_df_select k_df_lmhead_q4_0_b7 k_df_topk16 k_df_topk16_merge k_df_tapcopy k_df_lmhead_q4_0_b7_hs) df_host.inc)
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump
NASMH := nasm -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I.
KERNELS := k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q5k k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
           k_hc_norm k_hc_pre_mix k_hc_combine k_ple_gate k_ple_conv_add \
           k_conv4_silu k_delta128 k_qk_norm_rope k_gqa_gate \
           k_moe_router k_swiglu k_scale_silu k_add_shexp \
           k_argmax_s1 k_argmax_s2 k_zero_f32 k_init_hc k_quant_q8_1 \
           k_mtp_pack_eh k_copy_f32 k_gemv_q8_b4 k_delta128_b4 k_conv4_silu_b4 k_gemv_q4_0 k_hc_comb_norm \
           k_moe_gu_q4k k_moe_gu_q5k k_moe_gu_iq4xs k_gemv_q4_0_b4 k_moe_dedup_b4 \
           k_moe_dn_q5k k_moe_dn_q6k k_hc_up_mix_b4 k_router_select_dedup_b4 \
           k_gemv_q4_0_b6 k_gemv_q8_b6 k_conv4_silu_b6 k_delta128_b6 k_moe_dedup_b6 \
           k_moe_gu_q4k_b128 k_moe_gu_q5k_b128 k_moe_gu_iq4xs_b128 \
           k_moe_dn_q5k_b128 k_moe_dn_q6k_b128 \
           k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast \
           k_delta128_b4_fast k_gdn_norm_gate_q8 \
           k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 k_argmax_partials \
           k_gqa_gate_fast k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192 k_gdn_conv_delta_b4 \
           k_shexp_gu_swiglu_b4 k_gemv_q4_0_b4_dual \
           k_hc_dn_b4 k_hc_up_c8_b4 \
           k_gemv_q4_0_b4_lx k_gemv_q5k_sk \
           k_tok_embed k_ple_lookup k_step_accept
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify clean

# make MAX_SEQ=8192 (or 4096): build/qwen4_kfd_s8192, c = 1 MTP_K = 3 with 8192 positions (KV + 132 MiB)
MAX_SEQ ?= 2048
SEQX := $(if $(filter-out 2048,$(MAX_SEQ)),_s$(MAX_SEQ))
SEQDEF := $(if $(SEQX),-DQ4_MAX_SEQ=$(MAX_SEQ))
SEQBIN := $(if $(SEQX),$(BUILD)/k_gqa_gate_fast_long.bin)
BENCHDEF := $(if $(filter 1,$(PROMPT_IDS)),-DPROMPT_IDS) $(if $(filter 1,$(MULTI_PROMPT)),-DPROMPT_IDS -DMULTI_PROMPT)

all: $(BUILD)/qwen4_kfd$(if $(filter 1,$(FP8)),_fp8$(if $(filter 1,$(C4)),_c4),$(SEQX)$(SMPX))

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@

$(BUILD)/k_step_accept7.bin: kernels/k_step_accept.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DACC_N=7 -f bin $< -o $@

$(BUILD)/k_gemv_q4_0_b8_lx.bin: kernels/k_gemv_q4_0_b4_lx.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_hc_dn_b8.bin: kernels/k_hc_dn_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_shexp_gu_swiglu_b8.bin: kernels/k_shexp_gu_swiglu_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8G -f bin $< -o $@

$(BUILD)/k_gdn_norm_gate_b8.bin: kernels/k_gdn_norm_gate_q8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_q8_b8_fast.bin: kernels/k_gemv_q8_b4_fast.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/%_hs.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DHEAD_SPLIT -f bin $< -o $@

# SAMPLING=1 (GPU sampling, smp_host.inc): LM head that also stores the logits
$(BUILD)/%_smp.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DSMP -f bin $< -o $@

$(BUILD)/%_hs_smp.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DSMP -DHEAD_SPLIT -f bin $< -o $@

MOE_B8_BINS := $(patsubst %,$(BUILD)/k_moe_%_b128_b8.bin,gu_q4k gu_q5k gu_iq4xs dn_q5k dn_q6k)
$(BUILD)/k_moe_%_b128_b8.bin: kernels/k_moe_%_b128.asm ../../../toolchain/cdna4_gfx950.inc kernels/moe_common.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

ATT_B8_BINS := $(BUILD)/k_qk_norm_rope_b8.bin $(BUILD)/k_gqa_gate_fast_b8.bin $(BUILD)/k_gemv_q4_0_b4_dual_b8.bin $(BUILD)/k_lmhead_q4_0_b4_r128_b8.bin $(BUILD)/k_quant_q8_1_b8.bin $(BUILD)/k_hc_norm_b8.bin $(BUILD)/k_ple_gate_b8.bin $(BUILD)/k_gdn_conv_delta_b4_b8.bin
$(ATT_B8_BINS): $(BUILD)/%_b8.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_router_select_dedup_b8.bin: kernels/k_router_select_dedup_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_q4_0_b8.bin: kernels/k_gemv_q4_0_b4.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_hc_up_c8_b8.bin: kernels/k_hc_up_c8_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_bf16_b8.bin: kernels/k_gemv_bf16.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/gguf_qwen4.o: gguf_qwen4.asm qwen4_consts.inc ../kfd_consts.inc | $(BUILD)
	$(NASMH) -f elf64 $< -o $@

$(BUILD)/tokenizer_qwen4.o: tokenizer_qwen4.asm ../kfd_consts.inc | $(BUILD)
	$(NASMH) $(if $(filter 1,$(EFFORT_HIGH)),-DEFFORT_HIGH) -f elf64 $< -o $@
$(BUILD)/tokenizer_qwen4.o: $(shell mkdir -p $(BUILD); echo '$(EFFORT_HIGH)' | cmp -s - $(BUILD)/.effort_high || echo '$(EFFORT_HIGH)' > $(BUILD)/.effort_high; echo $(BUILD)/.effort_high)

$(BUILD)/main$(SEQX)$(SMPX).o: main.asm qwen4_consts.inc pf_host.inc ../kfd_consts.inc ../model_paths.inc $(KERNEL_BINS) $(BUILD)/k_step_accept7.bin $(BUILD)/k_gemv_q4_0_b8_lx.bin $(BUILD)/k_hc_dn_b8.bin $(BUILD)/k_shexp_gu_swiglu_b8.bin $(BUILD)/k_gdn_norm_gate_b8.bin $(BUILD)/k_gemv_q8_b8_fast.bin $(BUILD)/k_gemv_bf16_b8.bin $(BUILD)/k_hc_up_c8_b8.bin $(BUILD)/k_gemv_q4_0_b8.bin $(BUILD)/k_router_select_dedup_b8.bin $(MOE_B8_BINS) $(ATT_B8_BINS) $(BUILD)/k_ple_conv8.bin $(DF_BINS) $(BUILD)/k_lmhead_q4_0_b4_r128_hs.bin $(BUILD)/k_gemv_q4_0_hs.bin $(SEQBIN) $(SMP_BINS) | $(BUILD)
	$(NASMH) -DMTP_K=$(MTP_K) $(SEQDEF) $(if $(filter 1,$(DF2)),-DDRAFT_DF2) $(BENCHDEF) $(if $(SMPX),-DSAMPLING) -f elf64 $< -o $@

$(BUILD)/k_gqa_gate_fast_long.bin: kernels/k_gqa_gate_fast.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DLONG -f bin $< -o $@
# QSA indexer (FP8 + MAX_SEQ 8192): k_qk_norm_rope -DIDX, k_idx_select, k_gqa_gate_fast -DLONG -DIDX
IDX_BINS := $(BUILD)/k_qk_norm_rope_idx.bin $(BUILD)/k_idx_select.bin $(BUILD)/k_gqa_gate_fast_idx.bin
$(BUILD)/k_qk_norm_rope_idx.bin: kernels/k_qk_norm_rope.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DIDX -f bin $< -o $@
$(BUILD)/k_gqa_gate_fast_idx.bin: kernels/k_gqa_gate_fast.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DLONG -DIDX -f bin $< -o $@
SEQBIN += $(if $(SEQX),$(IDX_BINS))

$(BUILD)/qwen4_kfd$(SEQX)$(SMPX): $(BUILD)/main$(SEQX)$(SMPX).o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
# FP8 build (Qwen/Qwen4-35B-A3B-FP8 as plasm-fp8.gguf, fp8/conv/conv.py): make FP8=1 -> build/qwen4_kfd_fp8 (always with SAMPLING)
FP8_BINS := $(BUILD)/k_tok_embed_fp8.bin $(BUILD)/k_ple_lookup_fp8.bin
$(FP8_BINS): $(BUILD)/%_fp8.bin: kernels/%.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DFP8 -f bin $< -o $@
$(BUILD)/gguf_qwen4_fp8.o: gguf_qwen4.asm qwen4_consts.inc ../kfd_consts.inc | $(BUILD)
	$(NASMH) -DFP8 -f elf64 $< -o $@
# BF16 dense kernels of the FP8 build (k_gemv_bf16x variants, BF16 HC pair, f32 GDN epilogue)
FP8B_BINS := $(patsubst %,$(BUILD)/%.bin,k_gemv_bf16x k_gemv_bf16x_ks k_gemv_bf16x_cc2 k_hc_fused_bf16 k_hc_dn_bf16 k_hc_up_bf16 k_gdn_norm_gate_f32 k_delta128_f32 k_hc_norm_8k k_gdn_conv_delta_b4_f32)
FP8B_SRC_k_gemv_bf16x_ks := k_gemv_bf16x -DKS
FP8B_SRC_k_gemv_bf16x_cc2 := k_gemv_bf16x -DCC2
FP8B_SRC_k_hc_dn_bf16 := k_hc_dn_b4 -DBF16
FP8B_SRC_k_hc_up_bf16 := k_hc_up_c8_b4 -DBF16
FP8B_SRC_k_gdn_norm_gate_f32 := k_gdn_norm_gate_q8 -DF32OUT
FP8B_SRC_k_delta128_f32 := k_delta128 -DF32OUT
FP8B_SRC_k_hc_norm_8k := k_hc_norm -DD8K
FP8B_SRC_k_gdn_conv_delta_b4_f32 := k_gdn_conv_delta_b4 -DF32OUT
$(filter-out $(BUILD)/k_gemv_bf16x.bin $(BUILD)/k_hc_fused_bf16.bin,$(FP8B_BINS)): $(BUILD)/%.bin: kernels/k_gemv_bf16x.asm kernels/k_hc_dn_b4.asm kernels/k_hc_up_c8_b4.asm kernels/k_gdn_norm_gate_q8.asm kernels/k_delta128.asm kernels/k_hc_norm.asm kernels/k_gdn_conv_delta_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ $(wordlist 2,9,$(FP8B_SRC_$*)) -f bin kernels/$(firstword $(FP8B_SRC_$*)).asm -o $@
$(BUILD)/k_gemv_bf16_b8_lm.bin: kernels/k_gemv_bf16_b8_v2.asm ../../../toolchain/cdna4_gfx950.inc kernels/pf_extra.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DKSPLIT=4 -DTILE_M=128 -DW_CPOL=2 -DCMAX=1 -f bin $< -o $@
$(BUILD)/k_gemv_bf16_b8_m2.bin: kernels/k_gemv_bf16_b8_m2_v2.asm ../../../toolchain/cdna4_gfx950.inc kernels/pf_extra.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DX_BF16=1 -DM2_ROWS=1 -DXCD_BAL=1 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_gemv_bf16_b8_q.bin: kernels/k_gemv_bf16_b8_mfma.asm ../../../toolchain/cdna4_gfx950.inc kernels/pf_extra.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DKSPLIT=4 -DRB=2 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_gemv_bf16_b8_m3.bin: kernels/k_gemv_bf16_b8_m3_fast.asm ../../../toolchain/cdna4_gfx950.inc kernels/pf_extra.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DX_BF16=1 -DSK2=1 -DPAR_ATOM=0 -DKSPLIT=4 -DRB=1 -DHALF_BLK=0 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_gemv_bf16_b8_m3_f32.bin: kernels/k_gemv_bf16_b8_m3_fast.asm ../../../toolchain/cdna4_gfx950.inc kernels/pf_extra.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DX_BF16=0 -DSK2=1 -DPAR_ATOM=0 -DKSPLIT=4 -DRB=1 -DHALF_BLK=0 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_hc_fused_bf16_b8.bin: kernels/k_hc_fused_bf16_b8_v4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DCOALESCED=1 -DWD_CPOL=2 -f bin $< -o $@
$(BUILD)/k_kv_iqk_b8.bin: kernels/k_kv_iqk_b8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DTILE_M=8 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_qk_norm_rope_idx_b8.bin: kernels/k_qk_norm_rope_idx_b8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_idx_select_b8.bin: kernels/k_idx_select_b8_v2.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_qkv_iqk_b8.bin: kernels/k_qkv_iqk_b8_mfma.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DX_BF16=1 -DW_CPOL=2 -f bin $< -o $@
$(BUILD)/k_qk_gqa_dense_b8.bin: kernels/k_qk_gqa_dense_b8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DMAX_NCH=4 -DNCH1_LIM=256 -DNCH2_LIM=768 -f bin $< -o $@
$(BUILD)/k_gqa_idx_b8_v2.bin: kernels/k_gqa_idx_b8_v3.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_gqa_idx_b8.bin: kernels/k_gqa_idx_b8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_ffn_fp8_b8.bin: kernels/k_ffn_fp8_b8_v4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_gdn_conv_delta_b8_f32.bin: kernels/k_gdn_conv_delta_b8_fast_bf16out.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_gdn_conv_delta_b8_lazy.bin: kernels/k_gdn_conv_delta_b8_lazy_v2.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_df_select_smp.bin: kernels/k_df_select_smp_v2.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_sample_bv.bin: kernels/k_sample_bv_v2.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
$(BUILD)/k_ple_l1_fused_b8.bin: kernels/k_ple_l1_fused_b8.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -f bin $< -o $@
DF_FUSED_BINS := $(if $(filter 1,$(DF2)),$(patsubst %,$(BUILD)/%.bin,k_df_pre_attn_fused k_df_ffn_up_mfma k_df_gemv_norm k_df_kv_fused k_df_topk16_1disp k_repack_bf16_to_fp8 k_df_lmhead_fp8_b7_topk16 k_df_repack_q8_mfma k_df_absorb_v3 k_df_emb_pre_v3 k_df_attn_v3 k_df_o_ffn_v3 k_df_dn_pre_v3))
FP8_B8_BINS := $(if $(filter 7,$(MTP_K)),$(BUILD)/k_gemv_bf16_b8_lm.bin $(BUILD)/k_gemv_bf16_b8_m2.bin $(BUILD)/k_gemv_bf16_b8_q.bin $(BUILD)/k_gemv_bf16_b8_m3.bin $(BUILD)/k_gemv_bf16_b8_m3_f32.bin $(BUILD)/k_hc_fused_bf16_b8.bin $(BUILD)/k_kv_iqk_b8.bin $(BUILD)/k_qk_norm_rope_idx_b8.bin $(BUILD)/k_idx_select_b8.bin $(BUILD)/k_gqa_idx_b8.bin $(BUILD)/k_qkv_iqk_b8.bin $(BUILD)/k_qk_gqa_dense_b8.bin $(BUILD)/k_gqa_idx_b8_v2.bin $(BUILD)/k_ffn_fp8_b8.bin $(BUILD)/k_ple_fused_b8.bin $(BUILD)/k_ple_l1_fused_b8.bin $(BUILD)/k_tok_ple_b8.bin $(BUILD)/k_hc_combine_b8.bin $(BUILD)/k_gdn_conv_delta_b8_f32.bin $(BUILD)/k_gdn_conv_delta_b8_lazy.bin $(BUILD)/k_df_select_smp.bin $(BUILD)/k_sample_bv.bin $(DF_FUSED_BINS))
FP8_COMMON_DEPS := $(KERNEL_BINS) $(BUILD)/k_step_accept7.bin $(BUILD)/k_gemv_q4_0_b8_lx.bin $(BUILD)/k_hc_dn_b8.bin $(BUILD)/k_shexp_gu_swiglu_b8.bin $(BUILD)/k_gdn_norm_gate_b8.bin $(BUILD)/k_gemv_q8_b8_fast.bin $(BUILD)/k_gemv_bf16_b8.bin $(BUILD)/k_hc_up_c8_b8.bin $(BUILD)/k_gemv_q4_0_b8.bin $(BUILD)/k_router_select_dedup_b8.bin $(MOE_B8_BINS) $(ATT_B8_BINS) $(BUILD)/k_ple_conv8.bin $(DF_BINS) $(BUILD)/k_lmhead_q4_0_b4_r128_hs.bin $(BUILD)/k_gemv_q4_0_hs.bin $(SMP_BINS)
$(BUILD)/main_fp8.o: main.asm $(FP8_COMMON_DEPS) $(FP8_BINS) $(FP8B_BINS) $(FP8_B8_BINS) $(SEQBIN) $(BUILD)/k_sample.bin smp_host.inc df_host.inc pf_c1.inc | $(BUILD)
	$(NASMH) -DFP8 -DSAMPLING -DMTP_K=$(MTP_K) $(SEQDEF) $(if $(filter 1,$(DF2)),-DDRAFT_DF2) $(BENCHDEF) $(PFC1DEF) -f elf64 $< -o $@
$(BUILD)/qwen4_kfd_fp8: $(BUILD)/main_fp8.o $(BUILD)/gguf_qwen4_fp8.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
$(BUILD)/k_router_select_dedup_b4_fp8.bin: kernels/k_router_select_dedup_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DFP8X -f bin $< -o $@
$(BUILD)/k_ple_conv4.bin: kernels/k_ple_conv8.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DB4 -f bin $< -o $@
$(BUILD)/main_fp8.o: $(patsubst %,$(BUILD)/k_moe_%_fp8.bin,gu dn ggu gdn gudn) $(BUILD)/k_router_select_dedup_b4_fp8.bin $(BUILD)/k_ple_conv4.bin $(BUILD)/k_ple_gate_b8.bin   # FP8 routed-expert MoE + PLE B4
# c = 1 batched prompt prefill (pf_c1.inc): make FP8=1 PF_C1=1; PF_DUMP=1 (+ or without PF_C1):
# post-layer res_hc rows + last-row logits -> plasm_pf_dump.bin (debug)
PFC1_K := k_pf_gemm_bf16 k_pf_ksum k_pf_conv4_t k_pf_gdn_prep k_pf_gdn_delta k_pf_moe_sort k_pf_moe_xq k_pf_moe_red \
          k_pf_lo_silu k_pf_rowdot k_pf_ple_conv k_pf_ple_gate k_pf_gqa k_pf_norm_x k_pf_norm_x8k $(if $(SEQX),k_pf_qkn_idx k_pf_qkn_idxq k_pf_idx_select k_pf_gqa_idx)
PFC1DEF := $(if $(filter 1,$(PF_C1)),-DPF_C1) $(if $(filter 1,$(PF_DUMP)),-DPF_DUMP)
$(BUILD)/k_pf_ple_gate.bin: kernels/k_ple_gate.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DTROWS -f bin $< -o $@
$(BUILD)/k_pf_gqa.bin: kernels/k_gqa_gate_fast.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DPFWS -f bin $< -o $@
$(BUILD)/k_pf_qkn_idx.bin: kernels/k_qk_norm_rope.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DIDX -DPFQ -f bin $< -o $@
$(BUILD)/k_pf_norm_x.bin $(BUILD)/k_pf_norm_x8k.bin: kernels/k_hc_norm.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DPFX $(if $(findstring 8k,$@),-DD8K) -f bin $< -o $@
# Batched prefill for rows >= 2048 (QSA sparse range): index q of every row, select, masked GQA
$(BUILD)/k_pf_qkn_idxq.bin: kernels/k_qk_norm_rope.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DIDX -DPFQ2 -f bin $< -o $@
$(BUILD)/k_pf_idx_select.bin: kernels/k_idx_select.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DPFR -f bin $< -o $@
$(BUILD)/k_pf_gqa_idx.bin: kernels/k_gqa_gate_fast.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DPFWS -DLONG -DIDX -f bin $< -o $@
$(BUILD)/main_fp8.o: $(if $(filter 1,$(PF_C1)),$(PFC1_K:%=$(BUILD)/%.bin)) $(if $(PFC1DEF),pf_c1.inc)

# c = 4 continuous-batching decode on the FP8 GPU loop (c4_host.inc), make FP8=1 MULTI_PROMPT=1 C4=1 [C4_EXPSTAT=1]
$(BUILD)/main_fp8_c4.o: main.asm c4_host.inc $(BUILD)/main_fp8.o | $(BUILD)
	$(NASMH) -DFP8 -DSAMPLING -DC4 $(if $(filter 1,$(C4_EXPSTAT)),-DC4_EXPSTAT) -DMTP_K=$(MTP_K) $(SEQDEF) $(BENCHDEF) $(PFC1DEF) -f elf64 $< -o $@
$(BUILD)/qwen4_kfd_fp8_c4: $(BUILD)/main_fp8_c4.o $(BUILD)/gguf_qwen4_fp8.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd_ns.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Multi-sequence decode prototype (notes/multiseq.md): make build/qwen4_kfd_ns64_b0_g32 N_SEQ=64
# modes: default = BN; NS_DEFS=-DNS_MOE4 NSX=_m4: + B = 4 MoE per group of 4; NS_DEFS=-DNS_NOBN NSX=_p0: P0
# + NS_DEFS=-DNS_MF (N_SEQ = 16, 32, 64): the BN Q4_0 GEMVs and the K = 256 Q8_0 GEMV as int8 MFMA (k_gemv_q4_0_mf / _mfc, k_gemv_q8_0_mf, same bits)
# + -DNS_HEAD (with NS_MF, N_SEQ = 32 or 64): LM head + argmax as k_lmhead_q4_0_ns + k_ns_argmax_fin, + -DNS_BF16: BF16 PLE GEMVs as k_ns_gemv_bf16 (same bits, slow with cold W)
N_SEQ ?= 64
NS_GEN ?= 32
NS_BASE ?= 0
NSTAG := ns$(N_SEQ)_b$(NS_BASE)_g$(NS_GEN)$(NSX)
$(BUILD)/kfd_ns.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -DN_SEQ -f elf64 $< -o $@

$(BUILD)/k_gemv_q4_0_bn_lx.bin: kernels/k_gemv_q4_0_b4_lx.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DBN -f bin $< -o $@

NS_KBINS := $(BUILD)/k_gqa_ns.bin $(BUILD)/k_gemv_q4_0_bn_lx.bin $(BUILD)/k_ns_g4.bin $(BUILD)/k_ns_dedup4.bin $(BUILD)/k_gemv_q4_0_mf.bin $(BUILD)/k_gemv_q4_0_mfc.bin $(BUILD)/k_gemv_q8_0_mf.bin $(BUILD)/k_ns_gmoe_list.bin $(BUILD)/k_ns_gmoe_list_pf.bin $(BUILD)/k_gdn_conv_delta_b4_last.bin $(BUILD)/k_ns_gmoe_red.bin $(BUILD)/k_delta128_vcol.bin $(BUILD)/k_lmhead_q4_0_ns.bin $(BUILD)/k_ns_argmax_fin.bin $(BUILD)/k_ns_gemv_bf16.bin
$(BUILD)/k_gdn_conv_delta_b4_last.bin: kernels/k_gdn_conv_delta_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DPF_LAST -f bin $< -o $@
$(BUILD)/k_gqa_ns.bin: kernels/k_gqa_gate_fast.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DNS -f bin $< -o $@
$(BUILD)/k_delta128_vcol.bin: kernels/k_delta128.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DVCOL -f bin $< -o $@
# -DNS_GMOE (ns_moe.inc): NSG_K="gu_q4k dn_q5k ..." = the grouped expert kernels to use (k_ns_gmoe.asm); other types run M4
NSG_K ?=
NSG_LDS_gu := 77824
NSG_LDS_dn := 14336
NSG_FK := gu_q4k gu_q5k gu_iq4xs dn_q5k dn_q6k
$(NSG_FK:%=$(BUILD)/k_ns_gmoe_%.bin): $(BUILD)/k_ns_gmoe_%.bin: kernels/k_ns_gmoe.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -D$(shell echo $* | tr a-z A-Z) -f bin $< -o $@
	@test $$(stat -c %s $@) -le 8192 || { echo "$@: > 8 KiB (ns_moe.inc slot)"; rm $@; exit 1; }
$(BUILD)/k_ns_dedup4.bin: kernels/k_moe_dedup_b4.asm ../../../toolchain/cdna4_gfx950.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm -Wall -Werror -I kernels/ -DNIB4 -f bin $< -o $@

$(BUILD)/main_$(NSTAG).o: main.asm qwen4_consts.inc pf_host.inc ns_host.inc ns_run.inc ns_moe.inc ns_pf.inc ../kfd_consts.inc ../model_paths.inc $(KERNEL_BINS) $(NS_KBINS) $(NSG_K:%=$(BUILD)/k_ns_gmoe_%.bin) $(BUILD)/k_lmhead_q4_0_b4_r128_hs.bin $(BUILD)/k_gemv_q4_0_hs.bin | $(BUILD)
	$(NASMH) -DN_SEQ=$(N_SEQ) -DNS_GEN=$(NS_GEN) -DNS_BASE=$(NS_BASE) $(NS_DEFS)$(foreach k,$(NSG_K), -DNSG_$(k)_LDS=$(or $(NSG_LDS_$(k)),$(NSG_LDS_$(firstword $(subst _, ,$(k)))))) -f elf64 $< -o $@

$(BUILD)/qwen4_kfd_$(NSTAG): $(BUILD)/main_$(NSTAG).o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd_ns.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/qwen4_kfd
	@for k in $(KERNELS); do \
		python3 ../../../toolchain/rdna.py --arch gfx950 --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/qwen4_kfd | grep -q INTERP
	readelf -lW $(BUILD)/qwen4_kfd | grep GNU_STACK

clean:
	rm -rf $(BUILD)
