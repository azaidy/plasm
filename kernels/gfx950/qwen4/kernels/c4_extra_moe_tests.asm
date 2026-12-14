; kernels/gfx950/qwen4/kernels/c4_extra_moe_tests.asm - tests for c4_extra_moe.inc
C4_S_SET_GPR_IDX_ON 4, (C4_GPR_IDX_SRC0 | C4_GPR_IDX_DST)   ;= s_set_gpr_idx_on s4, gpr_idx(SRC0,DST)
C4_S_SET_GPR_IDX_ON 39, C4_GPR_IDX_SRC0         ;= s_set_gpr_idx_on s39, gpr_idx(SRC0)
C4_S_SET_GPR_IDX_ON 39, C4_GPR_IDX_DST          ;= s_set_gpr_idx_on s39, gpr_idx(DST)
C4_S_SET_GPR_IDX_OFF                            ;= s_set_gpr_idx_off
C4_V_ADD_CO_U32 1, R_VSRC(2), 3                ;= v_add_co_u32_e32 v1, vcc, v2, v3
C4_V_ADD_CO_U32 1, 4, 3                         ;= v_add_co_u32_e32 v1, vcc, s4, v3
C4_V_ADDC_CO_U32 1, R_IMM(0), 3                 ;= v_addc_co_u32_e32 v1, vcc, 0, v3, vcc
C4_V_AND_OR_B32 1, R_VSRC(2), 3, R_VSRC(4)      ;= v_and_or_b32 v1, v2, s3, v4
