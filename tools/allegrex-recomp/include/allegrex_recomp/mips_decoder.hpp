#pragma once

#include "psp_hle/vfpu_ops.hpp"

#include <cstdint>
#include <string>

namespace allegrex_recomp {

enum class OpCode : uint16_t {
    Invalid = 0,

    // Special / NOP
    Nop,
    Break,
    Syscall,
    Cache,

    // Integer ALU (register)
    Sll, Srl, Sra, Sllv, Srlv, Srav,
    Rotr, Rotrv,
    Add, Addu, Sub, Subu,
    And, Or, Xor, Nor,
    Slt, Sltu,
    Movz, Movn,
    Min, Max,
    Clz, Clo,

    // Special3 (BSHFL / EXT / INS)
    Wsbh, Wsbw, Bitrev, Seb, Seh,
    Ext, Ins,

    // Multiply / Divide / HI-LO
    Mfhi, Mthi, Mflo, Mtlo,
    Mult, Multu, Div, Divu,
    Madd, Maddu, Msub, Msubu,

    // Integer ALU (immediate)
    Addi, Addiu,
    Slti, Sltiu,
    Andi, Ori, Xori,
    Lui,

    // Loads / Stores
    Lb, Lbu, Lh, Lhu, Lw, Lwl, Lwr,
    Sb, Sh, Sw, Swl, Swr,

    // Jumps / Branches
    J, Jal, Jr, Jalr,
    Beq, Bne, Blez, Bgtz, Bltz, Bgez,
    Beql, Bnel, Blezl, Bgtzl, Bltzl, Bgezl,
    Bltzal, Bgezal, Bltzall, Bgezall,

    // COP1 (FPU)
    Mfc1, Cfc1, Mtc1, Ctc1,
    Lwc1, Swc1,
    Bc1f, Bc1t, Bc1fl, Bc1tl,
    AddS, SubS, MulS, DivS,
    SqrtS, AbsS, MovS, NegS,
    RoundWS, TruncWS, CeilWS, FloorWS, CvtWS, CvtSW,
    CmpS,

    // COP2 (VFPU)
    Vnop, Vsync, Vflush,
    Vpfxs, Vpfxt, Vpfxd,
    LvS, SvS, LvQ, SvQ,
    Mtv, Mfv, Mtvc, Mfvc,
    Bvf, Bvt, Bvfl, Bvtl,
    Vfim,
    Vmov, Vabs, Vneg, Vidt, Vzero, Vone, Vcst,
    Vadd, Vsub, Vmul, Vdiv, Vscl, Vdot, Vocp, Vmin, Vmax,
    Vsrt1, Vsrt2, Vsrt3, Vsrt4,
    Vsqrt, Vrsq, Vrcp, Vnrcp, Vcos, Vsin, Vasin, Vlog2, Vexp2,
    Vqmul, Vcrsp, Vtfm2, Vtfm3, Vtfm4, Vhtfm2, Vhtfm3, Vhtfm4, Vmmul, Vmidt,
    Vcmp, Vslt, Vsge, Vcmovt, Vcmovf,
    Vf2id, Vf2iz, Vf2in, Vf2iu, Vi2f, Vc2i, Vs2i, Vi2uc,
    Vrnds, Vrndf1, Vrndf2,
};

struct DecodedInsn {
    uint32_t raw   = 0;
    uint32_t vaddr = 0;
    OpCode   op    = OpCode::Invalid;

    uint8_t  rs    = 0;
    uint8_t  rt    = 0;
    uint8_t  rd    = 0;
    uint8_t  sa    = 0;

    // FPU fields
    uint8_t  fs    = 0;
    uint8_t  ft    = 0;
    uint8_t  fd    = 0;
    uint8_t  fpu_cond = 0;

    // VFPU fields
    psp_hle::vfpu::VSize vsize = psp_hle::vfpu::V_S;
    uint8_t  vd        = 0;
    uint8_t  vs        = 0;
    uint8_t  vt        = 0;
    uint8_t  vfpu_imm  = 0; // cst_idx, scale, cond, imm3, or creg
    uint32_t prefix_imm = 0;
    uint16_t half_imm  = 0;

    int32_t  simm  = 0;
    uint32_t uimm  = 0;
    uint32_t target = 0; // Absolute branch/jump target vaddr

    bool is_branch        = false;
    bool is_likely_branch = false;
    bool is_uncond_jump   = false;
    bool is_call          = false; // jal / jalr / bltzal / bgezal
    bool is_indirect_jump = false; // jr / jalr
    bool is_return        = false; // jr $ra
    bool has_delay_slot   = false;
};

[[nodiscard]] DecodedInsn decode_allegrex(uint32_t raw, uint32_t vaddr) noexcept;
[[nodiscard]] const char* opcode_name(OpCode op) noexcept;

} // namespace allegrex_recomp
