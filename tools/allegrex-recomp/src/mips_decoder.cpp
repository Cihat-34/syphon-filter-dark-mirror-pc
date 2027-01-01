#include "allegrex_recomp/mips_decoder.hpp"

namespace allegrex_recomp {
namespace {

constexpr int32_t sign_extend16(uint32_t v) noexcept {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}

constexpr int32_t sign_extend14_aligned4(uint32_t v) noexcept {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFCu));
}

constexpr psp_hle::vfpu::VSize decode_vsize(uint32_t raw) noexcept {
    const uint32_t s = (((raw >> 15) & 1u) << 1) | ((raw >> 7) & 1u);
    return static_cast<psp_hle::vfpu::VSize>(1u + s);
}

constexpr uint32_t branch_target(uint32_t vaddr, int32_t simm16) noexcept {
    return (vaddr + 4u) + static_cast<uint32_t>(simm16 << 2);
}

} // namespace

DecodedInsn decode_allegrex(uint32_t raw, uint32_t vaddr) noexcept {
    DecodedInsn d{};
    d.raw   = raw;
    d.vaddr = vaddr;

    const uint32_t op = (raw >> 26) & 0x3Fu;
    d.rs = static_cast<uint8_t>((raw >> 21) & 0x1Fu);
    d.rt = static_cast<uint8_t>((raw >> 16) & 0x1Fu);
    d.rd = static_cast<uint8_t>((raw >> 11) & 0x1Fu);
    d.sa = static_cast<uint8_t>((raw >> 6) & 0x1Fu);
    const uint32_t fn = raw & 0x3Fu;

    d.uimm = raw & 0xFFFFu;
    d.simm = sign_extend16(raw);

    switch (op) {
    case 0x00u: { // SPECIAL
        switch (fn) {
        case 0x00u: d.op = (raw == 0u) ? OpCode::Nop : OpCode::Sll; break;
        case 0x02u:
            if (d.rs == 0u) d.op = OpCode::Srl;
            else if (d.rs == 1u) d.op = OpCode::Rotr;
            break;
        case 0x03u: d.op = OpCode::Sra; break;
        case 0x04u: d.op = OpCode::Sllv; break;
        case 0x06u:
            if (d.sa == 0u) d.op = OpCode::Srlv;
            else if (d.sa == 1u) d.op = OpCode::Rotrv;
            break;
        case 0x07u: d.op = OpCode::Srav; break;
        case 0x08u:
            d.op               = OpCode::Jr;
            d.is_indirect_jump = true;
            d.is_uncond_jump   = true;
            d.is_return        = (d.rs == 31u);
            d.has_delay_slot   = true;
            break;
        case 0x09u:
            d.op               = OpCode::Jalr;
            d.is_call          = true;
            d.is_indirect_jump = true;
            d.has_delay_slot   = true;
            break;
        case 0x0Au: d.op = OpCode::Movz; break;
        case 0x0Bu: d.op = OpCode::Movn; break;
        case 0x0Cu:
            d.op   = OpCode::Syscall;
            d.uimm = (raw >> 6) & 0xFFFFFu;
            break;
        case 0x0Du:
            d.op   = OpCode::Break;
            d.uimm = (raw >> 6) & 0xFFFFFu;
            break;
        case 0x10u: d.op = OpCode::Mfhi; break;
        case 0x11u: d.op = OpCode::Mthi; break;
        case 0x12u: d.op = OpCode::Mflo; break;
        case 0x13u: d.op = OpCode::Mtlo; break;
        case 0x16u: d.op = OpCode::Clz; break;
        case 0x17u: d.op = OpCode::Clo; break;
        case 0x18u: d.op = OpCode::Mult; break;
        case 0x19u: d.op = OpCode::Multu; break;
        case 0x1Au: d.op = OpCode::Div; break;
        case 0x1Bu: d.op = OpCode::Divu; break;
        case 0x1Cu: d.op = OpCode::Madd; break;
        case 0x1Du: d.op = OpCode::Maddu; break;
        case 0x20u: d.op = OpCode::Add; break;
        case 0x21u: d.op = OpCode::Addu; break;
        case 0x22u: d.op = OpCode::Sub; break;
        case 0x23u: d.op = OpCode::Subu; break;
        case 0x24u: d.op = OpCode::And; break;
        case 0x25u: d.op = OpCode::Or; break;
        case 0x26u: d.op = OpCode::Xor; break;
        case 0x27u: d.op = OpCode::Nor; break;
        case 0x2Au: d.op = OpCode::Slt; break;
        case 0x2Bu: d.op = OpCode::Sltu; break;
        case 0x2Cu: d.op = OpCode::Max; break;
        case 0x2Du: d.op = OpCode::Min; break;
        case 0x2Eu: d.op = OpCode::Msub; break;
        case 0x2Fu: d.op = OpCode::Msubu; break;
        default: break;
        }
        break;
    }
    case 0x01u: { // REGIMM
        d.target         = branch_target(vaddr, d.simm);
        d.is_branch      = true;
        d.has_delay_slot = true;
        switch (d.rt) {
        case 0x00u: d.op = OpCode::Bltz; break;
        case 0x01u: d.op = OpCode::Bgez; break;
        case 0x02u: d.op = OpCode::Bltzl; d.is_likely_branch = true; break;
        case 0x03u: d.op = OpCode::Bgezl; d.is_likely_branch = true; break;
        case 0x10u: d.op = OpCode::Bltzal; d.is_call = true; break;
        case 0x11u: d.op = OpCode::Bgezal; d.is_call = true; break;
        case 0x12u: d.op = OpCode::Bltzall; d.is_likely_branch = true; d.is_call = true; break;
        case 0x13u: d.op = OpCode::Bgezall; d.is_likely_branch = true; d.is_call = true; break;
        default:
            d.is_branch      = false;
            d.has_delay_slot = false;
            break;
        }
        break;
    }
    case 0x02u:
        d.op             = OpCode::J;
        d.target         = ((vaddr + 4u) & 0xF0000000u) | ((raw & 0x03FFFFFFu) << 2);
        d.is_uncond_jump = true;
        d.has_delay_slot = true;
        break;
    case 0x03u:
        d.op             = OpCode::Jal;
        d.target         = ((vaddr + 4u) & 0xF0000000u) | ((raw & 0x03FFFFFFu) << 2);
        d.is_call        = true;
        d.has_delay_slot = true;
        break;
    case 0x04u: d.op = OpCode::Beq;  d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.has_delay_slot = true; break;
    case 0x05u: d.op = OpCode::Bne;  d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.has_delay_slot = true; break;
    case 0x06u: d.op = OpCode::Blez; d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.has_delay_slot = true; break;
    case 0x07u: d.op = OpCode::Bgtz; d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.has_delay_slot = true; break;

    case 0x08u: d.op = OpCode::Addi; break;
    case 0x09u: d.op = OpCode::Addiu; break;
    case 0x0Au: d.op = OpCode::Slti; break;
    case 0x0Bu: d.op = OpCode::Sltiu; break;
    case 0x0Cu: d.op = OpCode::Andi; break;
    case 0x0Du: d.op = OpCode::Ori; break;
    case 0x0Eu: d.op = OpCode::Xori; break;
    case 0x0Fu: d.op = OpCode::Lui; break;

    case 0x11u: { // COP1
        d.ft = d.rt;
        d.fs = d.rd;
        d.fd = d.sa;
        switch (d.rs) {
        case 0x00u: d.op = OpCode::Mfc1; break;
        case 0x02u: d.op = OpCode::Cfc1; break;
        case 0x04u: d.op = OpCode::Mtc1; break;
        case 0x06u: d.op = OpCode::Ctc1; break;
        case 0x08u:
            d.target         = branch_target(vaddr, d.simm);
            d.is_branch      = true;
            d.has_delay_slot = true;
            switch (d.rt & 3u) {
            case 0u: d.op = OpCode::Bc1f; break;
            case 1u: d.op = OpCode::Bc1t; break;
            case 2u: d.op = OpCode::Bc1fl; d.is_likely_branch = true; break;
            case 3u: d.op = OpCode::Bc1tl; d.is_likely_branch = true; break;
            }
            break;
        case 0x10u: // FMT.S
            switch (fn) {
            case 0x00u: d.op = OpCode::AddS; break;
            case 0x01u: d.op = OpCode::SubS; break;
            case 0x02u: d.op = OpCode::MulS; break;
            case 0x03u: d.op = OpCode::DivS; break;
            case 0x04u: d.op = OpCode::SqrtS; break;
            case 0x05u: d.op = OpCode::AbsS; break;
            case 0x06u: d.op = OpCode::MovS; break;
            case 0x07u: d.op = OpCode::NegS; break;
            case 0x0Cu: d.op = OpCode::RoundWS; break;
            case 0x0Du: d.op = OpCode::TruncWS; break;
            case 0x0Eu: d.op = OpCode::CeilWS; break;
            case 0x0Fu: d.op = OpCode::FloorWS; break;
            case 0x24u: d.op = OpCode::CvtWS; break;
            default:
                if (fn >= 0x30u && fn <= 0x3Fu) {
                    d.op       = OpCode::CmpS;
                    d.fpu_cond = static_cast<uint8_t>(fn & 0x0Fu);
                }
                break;
            }
            break;
        case 0x14u: // FMT.W
            if (fn == 0x20u) {
                d.op = OpCode::CvtSW;
            }
            break;
        default: break;
        }
        break;
    }

    case 0x12u: { // COP2 (VFPU GPR xfer & branches)
        switch (d.rs) {
        case 0x03u:
            if ((raw & 0x80u) == 0u) {
                d.op = OpCode::Mfv;
                d.vs = static_cast<uint8_t>(raw & 0x7Fu);
            } else {
                d.op       = OpCode::Mfvc;
                d.vfpu_imm = static_cast<uint8_t>(raw & 0x7Fu);
            }
            break;
        case 0x07u:
            if ((raw & 0x80u) == 0u) {
                d.op = OpCode::Mtv;
                d.vd = static_cast<uint8_t>(raw & 0x7Fu);
            } else {
                d.op       = OpCode::Mtvc;
                d.vfpu_imm = static_cast<uint8_t>(raw & 0x7Fu);
            }
            break;
        case 0x08u:
            d.vfpu_imm       = static_cast<uint8_t>((d.rt >> 2) & 0x7u);
            d.target         = branch_target(vaddr, d.simm);
            d.is_branch      = true;
            d.has_delay_slot = true;
            switch (d.rt & 3u) {
            case 0u: d.op = OpCode::Bvf; break;
            case 1u: d.op = OpCode::Bvt; break;
            case 2u: d.op = OpCode::Bvfl; d.is_likely_branch = true; break;
            case 3u: d.op = OpCode::Bvtl; d.is_likely_branch = true; break;
            }
            break;
        default: break;
        }
        break;
    }

    case 0x14u: d.op = OpCode::Beql;  d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.is_likely_branch = true; d.has_delay_slot = true; break;
    case 0x15u: d.op = OpCode::Bnel;  d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.is_likely_branch = true; d.has_delay_slot = true; break;
    case 0x16u: d.op = OpCode::Blezl; d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.is_likely_branch = true; d.has_delay_slot = true; break;
    case 0x17u: d.op = OpCode::Bgtzl; d.target = branch_target(vaddr, d.simm); d.is_branch = true; d.is_likely_branch = true; d.has_delay_slot = true; break;

    case 0x18u: { // VFPU0
        d.vsize = decode_vsize(raw);
        d.vd    = static_cast<uint8_t>(raw & 0x7Fu);
        d.vs    = static_cast<uint8_t>((raw >> 8) & 0x7Fu);
        d.vt    = static_cast<uint8_t>((raw >> 16) & 0x7Fu);
        switch ((raw >> 23) & 7u) {
        case 0u: d.op = OpCode::Vadd; break;
        case 1u: d.op = OpCode::Vsub; break;
        case 7u: d.op = OpCode::Vdiv; break;
        default: break;
        }
        break;
    }
    case 0x19u: { // VFPU1
        d.vsize = decode_vsize(raw);
        d.vd    = static_cast<uint8_t>(raw & 0x7Fu);
        d.vs    = static_cast<uint8_t>((raw >> 8) & 0x7Fu);
        d.vt    = static_cast<uint8_t>((raw >> 16) & 0x7Fu);
        switch ((raw >> 23) & 7u) {
        case 0u: d.op = OpCode::Vmul; break;
        case 1u: d.op = OpCode::Vdot; break;
        case 2u: d.op = OpCode::Vscl; break;
        default: break;
        }
        break;
    }
    case 0x1Bu: { // VFPU3
        d.vsize = decode_vsize(raw);
        d.vd    = static_cast<uint8_t>(raw & 0x7Fu);
        d.vs    = static_cast<uint8_t>((raw >> 8) & 0x7Fu);
        d.vt    = static_cast<uint8_t>((raw >> 16) & 0x7Fu);
        switch ((raw >> 23) & 7u) {
        case 0u:
            d.op       = OpCode::Vcmp;
            d.vfpu_imm = static_cast<uint8_t>(raw & 0x0Fu);
            break;
        case 2u: d.op = OpCode::Vmin; break;
        case 3u: d.op = OpCode::Vmax; break;
        case 6u: d.op = OpCode::Vsge; break;
        case 7u: d.op = OpCode::Vslt; break;
        default: break;
        }
        break;
    }

    case 0x1Cu: { // SPECIAL2
        switch (fn) {
        case 0x00u: d.op = OpCode::Madd; break;
        case 0x01u: d.op = OpCode::Maddu; break;
        case 0x04u: d.op = OpCode::Msub; break;
        case 0x05u: d.op = OpCode::Msubu; break;
        case 0x20u: d.op = OpCode::Clz; break;
        case 0x21u: d.op = OpCode::Clo; break;
        default: break;
        }
        break;
    }

    case 0x1Fu: { // SPECIAL3
        switch (fn) {
        case 0x00u: d.op = OpCode::Ext; break;
        case 0x04u: d.op = OpCode::Ins; break;
        case 0x20u: // BSHFL
            switch (d.sa) {
            case 0x02u: d.op = OpCode::Wsbh; break;
            case 0x03u: d.op = OpCode::Wsbw; break;
            case 0x10u: d.op = OpCode::Seb; break;
            case 0x14u: d.op = OpCode::Bitrev; break;
            case 0x18u: d.op = OpCode::Seh; break;
            default: break;
            }
            break;
        default: break;
        }
        break;
    }

    case 0x20u: d.op = OpCode::Lb; break;
    case 0x21u: d.op = OpCode::Lh; break;
    case 0x22u: d.op = OpCode::Lwl; break;
    case 0x23u: d.op = OpCode::Lw; break;
    case 0x24u: d.op = OpCode::Lbu; break;
    case 0x25u: d.op = OpCode::Lhu; break;
    case 0x26u: d.op = OpCode::Lwr; break;
    case 0x28u: d.op = OpCode::Sb; break;
    case 0x29u: d.op = OpCode::Sh; break;
    case 0x2Au: d.op = OpCode::Swl; break;
    case 0x2Bu: d.op = OpCode::Sw; break;
    case 0x2Eu: d.op = OpCode::Swr; break;
    case 0x2Fu: d.op = OpCode::Cache; break;

    case 0x31u: d.op = OpCode::Lwc1; d.ft = d.rt; break;
    case 0x32u:
        d.op   = OpCode::LvS;
        d.vt   = static_cast<uint8_t>(((raw >> 16) & 0x1Fu) | ((raw & 3u) << 5));
        d.simm = sign_extend14_aligned4(raw);
        break;
    case 0x34u: { // VFPU4
        d.vsize = decode_vsize(raw);
        d.vd    = static_cast<uint8_t>(raw & 0x7Fu);
        d.vs    = static_cast<uint8_t>((raw >> 8) & 0x7Fu);
        const uint32_t f25_21 = (raw >> 21) & 0x1Fu;
        const uint32_t f20_16 = (raw >> 16) & 0x1Fu;
        switch (f25_21) {
        case 0x00u:
            switch (f20_16) {
            case 0x00u: d.op = OpCode::Vmov; break;
            case 0x01u: d.op = OpCode::Vabs; break;
            case 0x02u: d.op = OpCode::Vneg; break;
            case 0x03u: d.op = OpCode::Vidt; break;
            case 0x06u: d.op = OpCode::Vzero; break;
            case 0x07u: d.op = OpCode::Vone; break;
            case 0x10u: d.op = OpCode::Vrcp; break;
            case 0x11u: d.op = OpCode::Vrsq; break;
            case 0x12u: d.op = OpCode::Vsin; break;
            case 0x13u: d.op = OpCode::Vcos; break;
            case 0x14u: d.op = OpCode::Vexp2; break;
            case 0x15u: d.op = OpCode::Vlog2; break;
            case 0x16u: d.op = OpCode::Vsqrt; break;
            case 0x17u: d.op = OpCode::Vasin; break;
            case 0x18u: d.op = OpCode::Vnrcp; break;
            default: break;
            }
            break;
        case 0x01u:
            switch (f20_16) {
            case 0x00u: d.op = OpCode::Vrnds; break;
            case 0x02u: d.op = OpCode::Vrndf1; break;
            case 0x03u: d.op = OpCode::Vrndf2; break;
            case 0x19u: d.op = OpCode::Vc2i; break;
            case 0x1Bu: d.op = OpCode::Vs2i; break;
            case 0x1Cu: d.op = OpCode::Vi2uc; break;
            default: break;
            }
            break;
        case 0x02u:
            switch (f20_16) {
            case 0x04u: d.op = OpCode::Vocp; break;
            case 0x08u: d.op = OpCode::Vsrt1; break;
            case 0x09u: d.op = OpCode::Vsrt2; break;
            case 0x0Au: d.op = OpCode::Vsrt3; break;
            case 0x0Bu: d.op = OpCode::Vsrt4; break;
            default: break;
            }
            break;
        case 0x03u:
            d.op       = OpCode::Vcst;
            d.vfpu_imm = static_cast<uint8_t>(f20_16);
            break;
        case 0x10u: d.op = OpCode::Vf2in; d.vfpu_imm = static_cast<uint8_t>(f20_16); break;
        case 0x11u: d.op = OpCode::Vf2iz; d.vfpu_imm = static_cast<uint8_t>(f20_16); break;
        case 0x12u: d.op = OpCode::Vf2iu; d.vfpu_imm = static_cast<uint8_t>(f20_16); break;
        case 0x13u: d.op = OpCode::Vf2id; d.vfpu_imm = static_cast<uint8_t>(f20_16); break;
        case 0x14u: d.op = OpCode::Vi2f;  d.vfpu_imm = static_cast<uint8_t>(f20_16); break;
        case 0x15u:
            d.vfpu_imm = static_cast<uint8_t>(f20_16 & 0x7u);
            d.op       = ((f20_16 & 0x8u) == 0u) ? OpCode::Vcmovt : OpCode::Vcmovf;
            break;
        default: break;
        }
        break;
    }
    case 0x36u:
        d.op   = OpCode::LvQ;
        d.vt   = static_cast<uint8_t>(((raw >> 16) & 0x1Fu) | ((raw & 1u) << 5));
        d.simm = sign_extend14_aligned4(raw);
        break;
    case 0x37u: { // VFPU5
        const uint32_t f25_24 = (raw >> 24) & 3u;
        if (f25_24 == 0u) {
            d.op         = OpCode::Vpfxs;
            d.prefix_imm = raw & 0x00FFFFFFu;
        } else if (f25_24 == 1u) {
            d.op         = OpCode::Vpfxt;
            d.prefix_imm = raw & 0x00FFFFFFu;
        } else if (f25_24 == 2u) {
            d.op         = OpCode::Vpfxd;
            d.prefix_imm = raw & 0x0000FFFFu;
        } else if (((raw >> 23) & 7u) == 7u) {
            d.op       = OpCode::Vfim;
            d.vt       = static_cast<uint8_t>((raw >> 16) & 0x7Fu);
            d.half_imm = static_cast<uint16_t>(raw & 0xFFFFu);
        }
        break;
    }
    case 0x39u: d.op = OpCode::Swc1; d.ft = d.rt; break;
    case 0x3Au:
        d.op   = OpCode::SvS;
        d.vt   = static_cast<uint8_t>(((raw >> 16) & 0x1Fu) | ((raw & 3u) << 5));
        d.simm = sign_extend14_aligned4(raw);
        break;
    case 0x3Cu: { // VFPU6
        d.vsize = decode_vsize(raw);
        d.vd    = static_cast<uint8_t>(raw & 0x7Fu);
        d.vs    = static_cast<uint8_t>((raw >> 8) & 0x7Fu);
        d.vt    = static_cast<uint8_t>((raw >> 16) & 0x7Fu);
        switch ((raw >> 23) & 7u) {
        case 0u: d.op = OpCode::Vmmul; break;
        case 1u: d.op = (d.vsize == psp_hle::vfpu::V_P) ? OpCode::Vtfm2 : OpCode::Vhtfm2; break;
        case 2u: d.op = (d.vsize == psp_hle::vfpu::V_T) ? OpCode::Vtfm3 : OpCode::Vhtfm3; break;
        case 3u: d.op = (d.vsize == psp_hle::vfpu::V_Q) ? OpCode::Vtfm4 : OpCode::Vhtfm4; break;
        case 5u:
            if (d.vsize == psp_hle::vfpu::V_Q) d.op = OpCode::Vqmul;
            else if (d.vsize == psp_hle::vfpu::V_T) d.op = OpCode::Vcrsp;
            break;
        case 7u:
            if (((raw >> 16) & 0x7Fu) == 0x03u) d.op = OpCode::Vmidt;
            break;
        default: break;
        }
        break;
    }
    case 0x3Eu:
        d.op   = OpCode::SvQ;
        d.vt   = static_cast<uint8_t>(((raw >> 16) & 0x1Fu) | ((raw & 1u) << 5));
        d.simm = sign_extend14_aligned4(raw);
        break;
    case 0x3Fu: // VFPU7
        if (raw == 0xFFFF0000u) d.op = OpCode::Vnop;
        else if (raw == 0xFFFF0320u) d.op = OpCode::Vsync;
        else if (raw == 0xFFFF040Du) d.op = OpCode::Vflush;
        break;

    default: break;
    }

    return d;
}

const char* opcode_name(OpCode op) noexcept {
    switch (op) {
    case OpCode::Invalid: return "INVALID";
    case OpCode::Nop: return "nop";
    case OpCode::Break: return "break";
    case OpCode::Syscall: return "syscall";
    case OpCode::Cache: return "cache";
    case OpCode::Sll: return "sll";
    case OpCode::Srl: return "srl";
    case OpCode::Sra: return "sra";
    case OpCode::Sllv: return "sllv";
    case OpCode::Srlv: return "srlv";
    case OpCode::Srav: return "srav";
    case OpCode::Rotr: return "rotr";
    case OpCode::Rotrv: return "rotrv";
    case OpCode::Add: return "add";
    case OpCode::Addu: return "addu";
    case OpCode::Sub: return "sub";
    case OpCode::Subu: return "subu";
    case OpCode::And: return "and";
    case OpCode::Or: return "or";
    case OpCode::Xor: return "xor";
    case OpCode::Nor: return "nor";
    case OpCode::Slt: return "slt";
    case OpCode::Sltu: return "sltu";
    case OpCode::Movz: return "movz";
    case OpCode::Movn: return "movn";
    case OpCode::Min: return "min";
    case OpCode::Max: return "max";
    case OpCode::Clz: return "clz";
    case OpCode::Clo: return "clo";
    case OpCode::Wsbh: return "wsbh";
    case OpCode::Wsbw: return "wsbw";
    case OpCode::Bitrev: return "bitrev";
    case OpCode::Seb: return "seb";
    case OpCode::Seh: return "seh";
    case OpCode::Ext: return "ext";
    case OpCode::Ins: return "ins";
    case OpCode::Mfhi: return "mfhi";
    case OpCode::Mthi: return "mthi";
    case OpCode::Mflo: return "mflo";
    case OpCode::Mtlo: return "mtlo";
    case OpCode::Mult: return "mult";
    case OpCode::Multu: return "multu";
    case OpCode::Div: return "div";
    case OpCode::Divu: return "divu";
    case OpCode::Madd: return "madd";
    case OpCode::Maddu: return "maddu";
    case OpCode::Msub: return "msub";
    case OpCode::Msubu: return "msubu";
    case OpCode::Addi: return "addi";
    case OpCode::Addiu: return "addiu";
    case OpCode::Slti: return "slti";
    case OpCode::Sltiu: return "sltiu";
    case OpCode::Andi: return "andi";
    case OpCode::Ori: return "ori";
    case OpCode::Xori: return "xori";
    case OpCode::Lui: return "lui";
    case OpCode::Lb: return "lb";
    case OpCode::Lbu: return "lbu";
    case OpCode::Lh: return "lh";
    case OpCode::Lhu: return "lhu";
    case OpCode::Lw: return "lw";
    case OpCode::Lwl: return "lwl";
    case OpCode::Lwr: return "lwr";
    case OpCode::Sb: return "sb";
    case OpCode::Sh: return "sh";
    case OpCode::Sw: return "sw";
    case OpCode::Swl: return "swl";
    case OpCode::Swr: return "swr";
    case OpCode::J: return "j";
    case OpCode::Jal: return "jal";
    case OpCode::Jr: return "jr";
    case OpCode::Jalr: return "jalr";
    case OpCode::Beq: return "beq";
    case OpCode::Bne: return "bne";
    case OpCode::Blez: return "blez";
    case OpCode::Bgtz: return "bgtz";
    case OpCode::Bltz: return "bltz";
    case OpCode::Bgez: return "bgez";
    case OpCode::Beql: return "beql";
    case OpCode::Bnel: return "bnel";
    case OpCode::Blezl: return "blezl";
    case OpCode::Bgtzl: return "bgtzl";
    case OpCode::Bltzl: return "bltzl";
    case OpCode::Bgezl: return "bgezl";
    case OpCode::Bltzal: return "bltzal";
    case OpCode::Bgezal: return "bgezal";
    case OpCode::Bltzall: return "bltzall";
    case OpCode::Bgezall: return "bgezall";
    case OpCode::Mfc1: return "mfc1";
    case OpCode::Cfc1: return "cfc1";
    case OpCode::Mtc1: return "mtc1";
    case OpCode::Ctc1: return "ctc1";
    case OpCode::Lwc1: return "lwc1";
    case OpCode::Swc1: return "swc1";
    case OpCode::Bc1f: return "bc1f";
    case OpCode::Bc1t: return "bc1t";
    case OpCode::Bc1fl: return "bc1fl";
    case OpCode::Bc1tl: return "bc1tl";
    case OpCode::AddS: return "add.s";
    case OpCode::SubS: return "sub.s";
    case OpCode::MulS: return "mul.s";
    case OpCode::DivS: return "div.s";
    case OpCode::SqrtS: return "sqrt.s";
    case OpCode::AbsS: return "abs.s";
    case OpCode::MovS: return "mov.s";
    case OpCode::NegS: return "neg.s";
    case OpCode::RoundWS: return "round.w.s";
    case OpCode::TruncWS: return "trunc.w.s";
    case OpCode::CeilWS: return "ceil.w.s";
    case OpCode::FloorWS: return "floor.w.s";
    case OpCode::CvtWS: return "cvt.w.s";
    case OpCode::CvtSW: return "cvt.s.w";
    case OpCode::CmpS: return "c.cond.s";
    case OpCode::Vnop: return "vnop";
    case OpCode::Vsync: return "vsync";
    case OpCode::Vflush: return "vflush";
    case OpCode::Vpfxs: return "vpfxs";
    case OpCode::Vpfxt: return "vpfxt";
    case OpCode::Vpfxd: return "vpfxd";
    case OpCode::LvS: return "lv.s";
    case OpCode::SvS: return "sv.s";
    case OpCode::LvQ: return "lv.q";
    case OpCode::SvQ: return "sv.q";
    case OpCode::Mtv: return "mtv";
    case OpCode::Mfv: return "mfv";
    case OpCode::Mtvc: return "mtvc";
    case OpCode::Mfvc: return "mfvc";
    case OpCode::Bvf: return "bvf";
    case OpCode::Bvt: return "bvt";
    case OpCode::Bvfl: return "bvfl";
    case OpCode::Bvtl: return "bvtl";
    case OpCode::Vfim: return "vfim";
    case OpCode::Vmov: return "vmov";
    case OpCode::Vabs: return "vabs";
    case OpCode::Vneg: return "vneg";
    case OpCode::Vidt: return "vidt";
    case OpCode::Vzero: return "vzero";
    case OpCode::Vone: return "vone";
    case OpCode::Vcst: return "vcst";
    case OpCode::Vadd: return "vadd";
    case OpCode::Vsub: return "vsub";
    case OpCode::Vmul: return "vmul";
    case OpCode::Vdiv: return "vdiv";
    case OpCode::Vscl: return "vscl";
    case OpCode::Vdot: return "vdot";
    case OpCode::Vocp: return "vocp";
    case OpCode::Vmin: return "vmin";
    case OpCode::Vmax: return "vmax";
    case OpCode::Vsrt1: return "vsrt1";
    case OpCode::Vsrt2: return "vsrt2";
    case OpCode::Vsrt3: return "vsrt3";
    case OpCode::Vsrt4: return "vsrt4";
    case OpCode::Vsqrt: return "vsqrt";
    case OpCode::Vrsq: return "vrsq";
    case OpCode::Vrcp: return "vrcp";
    case OpCode::Vnrcp: return "vnrcp";
    case OpCode::Vcos: return "vcos";
    case OpCode::Vsin: return "vsin";
    case OpCode::Vasin: return "vasin";
    case OpCode::Vlog2: return "vlog2";
    case OpCode::Vexp2: return "vexp2";
    case OpCode::Vqmul: return "vqmul";
    case OpCode::Vcrsp: return "vcrsp";
    case OpCode::Vtfm2: return "vtfm2";
    case OpCode::Vtfm3: return "vtfm3";
    case OpCode::Vtfm4: return "vtfm4";
    case OpCode::Vhtfm2: return "vhtfm2";
    case OpCode::Vhtfm3: return "vhtfm3";
    case OpCode::Vhtfm4: return "vhtfm4";
    case OpCode::Vmmul: return "vmmul";
    case OpCode::Vmidt: return "vmidt";
    case OpCode::Vcmp: return "vcmp";
    case OpCode::Vslt: return "vslt";
    case OpCode::Vsge: return "vsge";
    case OpCode::Vcmovt: return "vcmovt";
    case OpCode::Vcmovf: return "vcmovf";
    case OpCode::Vf2id: return "vf2id";
    case OpCode::Vf2iz: return "vf2iz";
    case OpCode::Vf2in: return "vf2in";
    case OpCode::Vf2iu: return "vf2iu";
    case OpCode::Vi2f: return "vi2f";
    case OpCode::Vc2i: return "vc2i";
    case OpCode::Vs2i: return "vs2i";
    case OpCode::Vi2uc: return "vi2uc";
    case OpCode::Vrnds: return "vrnds";
    case OpCode::Vrndf1: return "vrndf1";
    case OpCode::Vrndf2: return "vrndf2";
    }
    return "UNKNOWN";
}

} // namespace allegrex_recomp
