#include "allegrex_recomp/cpp_emitter.hpp"
#include "allegrex_recomp/nid_table.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace allegrex_recomp {
namespace {

std::string hex8(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08Xu", v);
    return std::string(buf);
}

std::string fn_id(uint32_t vaddr) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "fn_%08x", vaddr);
    return std::string(buf);
}

std::string stub_id(uint32_t vaddr) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "stub_%08x", vaddr);
    return std::string(buf);
}

std::string lbl_id(uint32_t vaddr) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "L_%08x", vaddr);
    return std::string(buf);
}

std::string gpr_r(uint8_t r) {
    if (r == 0u) {
        return "0u";
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "ctx.gpr[%u]", static_cast<unsigned>(r));
    return std::string(buf);
}

std::string gpr_s32(uint8_t r) {
    if (r == 0u) {
        return "int32_t(0)";
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "static_cast<int32_t>(ctx.gpr[%u])", static_cast<unsigned>(r));
    return std::string(buf);
}

std::string vsize_str(psp_hle::vfpu::VSize sz) {
    switch (sz) {
    case psp_hle::vfpu::V_S: return "psp_hle::vfpu::V_S";
    case psp_hle::vfpu::V_P: return "psp_hle::vfpu::V_P";
    case psp_hle::vfpu::V_T: return "psp_hle::vfpu::V_T";
    case psp_hle::vfpu::V_Q: return "psp_hle::vfpu::V_Q";
    }
    return "psp_hle::vfpu::V_S";
}

std::string addr_expr(uint8_t base, int32_t simm) {
    if (base == 0u) {
        return hex8(static_cast<uint32_t>(simm));
    }
    if (simm == 0) {
        return gpr_r(base);
    }
    char buf[64];
    if (simm > 0) {
        std::snprintf(buf, sizeof(buf), "(ctx.gpr[%u] + %uu)", static_cast<unsigned>(base), static_cast<unsigned>(simm));
    } else {
        std::snprintf(buf, sizeof(buf), "(ctx.gpr[%u] + static_cast<uint32_t>(%d))", static_cast<unsigned>(base), simm);
    }
    return std::string(buf);
}

void emit_insn(std::ostringstream& os, const DecodedInsn& d, const char* indent) {
    auto wr_gpr = [&](uint8_t reg, const std::string& expr) {
        if (reg == 0u) {
            os << indent << "(void)(" << expr << ");\n";
        } else {
            os << indent << "ctx.gpr[" << static_cast<unsigned>(reg) << "] = " << expr << ";\n";
        }
    };

    switch (d.op) {
    case OpCode::Nop:
    case OpCode::Cache:
        break;
    case OpCode::Break:
        os << indent << "ctx.halted = true; return;\n";
        break;
    case OpCode::Syscall:
        os << indent << "psp_hle::dispatch_nid(" << hex8(d.uimm) << ", \"syscall\", \"syscall\", ctx, mem);\n";
        break;

    // Shifts
    case OpCode::Sll:
        wr_gpr(d.rd, "(" + gpr_r(d.rt) + " << " + std::to_string(d.sa) + "u)");
        break;
    case OpCode::Srl:
        wr_gpr(d.rd, "(" + gpr_r(d.rt) + " >> " + std::to_string(d.sa) + "u)");
        break;
    case OpCode::Sra:
        wr_gpr(d.rd, "static_cast<uint32_t>(" + gpr_s32(d.rt) + " >> " + std::to_string(d.sa) + ")");
        break;
    case OpCode::Sllv:
        wr_gpr(d.rd, "(" + gpr_r(d.rt) + " << (" + gpr_r(d.rs) + " & 31u))");
        break;
    case OpCode::Srlv:
        wr_gpr(d.rd, "(" + gpr_r(d.rt) + " >> (" + gpr_r(d.rs) + " & 31u))");
        break;
    case OpCode::Srav:
        wr_gpr(d.rd, "static_cast<uint32_t>(" + gpr_s32(d.rt) + " >> (" + gpr_r(d.rs) + " & 31u))");
        break;
    case OpCode::Rotr:
        wr_gpr(d.rd, "psp_hle::allegrex::rotr(" + gpr_r(d.rt) + ", " + std::to_string(d.sa) + "u)");
        break;
    case OpCode::Rotrv:
        wr_gpr(d.rd, "psp_hle::allegrex::rotr(" + gpr_r(d.rt) + ", " + gpr_r(d.rs) + ")");
        break;

    // Integer ALU
    case OpCode::Add:
    case OpCode::Addu:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " + " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Sub:
    case OpCode::Subu:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " - " + gpr_r(d.rt) + ")");
        break;
    case OpCode::And:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " & " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Or:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " | " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Xor:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " ^ " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Nor:
        wr_gpr(d.rd, "~(" + gpr_r(d.rs) + " | " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Slt:
        wr_gpr(d.rd, "(" + gpr_s32(d.rs) + " < " + gpr_s32(d.rt) + " ? 1u : 0u)");
        break;
    case OpCode::Sltu:
        wr_gpr(d.rd, "(" + gpr_r(d.rs) + " < " + gpr_r(d.rt) + " ? 1u : 0u)");
        break;
    case OpCode::Movz:
        if (d.rd != 0u) {
            os << indent << "if (" << gpr_r(d.rt) << " == 0u) ctx.gpr[" << unsigned(d.rd)
               << "] = " << gpr_r(d.rs) << ";\n";
        }
        break;
    case OpCode::Movn:
        if (d.rd != 0u) {
            os << indent << "if (" << gpr_r(d.rt) << " != 0u) ctx.gpr[" << unsigned(d.rd)
               << "] = " << gpr_r(d.rs) << ";\n";
        }
        break;
    case OpCode::Min:
        wr_gpr(d.rd, "static_cast<uint32_t>(psp_hle::allegrex::min_s32(" + gpr_s32(d.rs) + ", " + gpr_s32(d.rt) + "))");
        break;
    case OpCode::Max:
        wr_gpr(d.rd, "static_cast<uint32_t>(psp_hle::allegrex::max_s32(" + gpr_s32(d.rs) + ", " + gpr_s32(d.rt) + "))");
        break;
    case OpCode::Clz:
        wr_gpr(d.rd, "psp_hle::allegrex::clz(" + gpr_r(d.rs) + ")");
        break;
    case OpCode::Clo:
        wr_gpr(d.rd, "psp_hle::allegrex::clo(" + gpr_r(d.rs) + ")");
        break;

    // Special3
    case OpCode::Wsbh:
        wr_gpr(d.rd, "psp_hle::allegrex::wsbh(" + gpr_r(d.rt) + ")");
        break;
    case OpCode::Wsbw:
        wr_gpr(d.rd, "psp_hle::allegrex::wsbw(" + gpr_r(d.rt) + ")");
        break;
    case OpCode::Bitrev:
        wr_gpr(d.rd, "psp_hle::allegrex::bitrev(" + gpr_r(d.rt) + ")");
        break;
    case OpCode::Seb:
        wr_gpr(d.rd, "psp_hle::allegrex::seb(" + gpr_r(d.rt) + ")");
        break;
    case OpCode::Seh:
        wr_gpr(d.rd, "psp_hle::allegrex::seh(" + gpr_r(d.rt) + ")");
        break;
    case OpCode::Ext:
        wr_gpr(d.rt, "psp_hle::allegrex::ext(" + gpr_r(d.rs) + ", " + std::to_string(d.sa) + "u, " + std::to_string(d.rd + 1u) + "u)");
        break;
    case OpCode::Ins:
        wr_gpr(d.rt, "psp_hle::allegrex::ins(" + gpr_r(d.rt) + ", " + gpr_r(d.rs) + ", " + std::to_string(d.sa) + "u, " + std::to_string((d.rd >= d.sa) ? (d.rd - d.sa + 1u) : 1u) + "u)");
        break;

    // Multiply / Divide / HI-LO
    case OpCode::Mfhi:
        wr_gpr(d.rd, "ctx.hi");
        break;
    case OpCode::Mthi:
        os << indent << "ctx.hi = " << gpr_r(d.rs) << ";\n";
        break;
    case OpCode::Mflo:
        wr_gpr(d.rd, "ctx.lo");
        break;
    case OpCode::Mtlo:
        os << indent << "ctx.lo = " << gpr_r(d.rs) << ";\n";
        break;
    case OpCode::Mult:
        os << indent << "{ const int64_t p = static_cast<int64_t>(" << gpr_s32(d.rs)
           << ") * static_cast<int64_t>(" << gpr_s32(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(p); ctx.hi = static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32); }\n";
        break;
    case OpCode::Multu:
        os << indent << "{ const uint64_t p = static_cast<uint64_t>(" << gpr_r(d.rs)
           << ") * static_cast<uint64_t>(" << gpr_r(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(p); ctx.hi = static_cast<uint32_t>(p >> 32); }\n";
        break;
    case OpCode::Div:
        os << indent << "psp_recomp_helpers::sdiv_hi_lo(ctx, " << gpr_s32(d.rs) << ", " << gpr_s32(d.rt) << ");\n";
        break;
    case OpCode::Divu:
        os << indent << "psp_recomp_helpers::udiv_hi_lo(ctx, " << gpr_r(d.rs) << ", " << gpr_r(d.rt) << ");\n";
        break;
    case OpCode::Madd:
        os << indent << "{ const int64_t acc = static_cast<int64_t>((static_cast<uint64_t>(ctx.hi) << 32) | ctx.lo) + static_cast<int64_t>("
           << gpr_s32(d.rs) << ") * static_cast<int64_t>(" << gpr_s32(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(acc); ctx.hi = static_cast<uint32_t>(static_cast<uint64_t>(acc) >> 32); }\n";
        break;
    case OpCode::Maddu:
        os << indent << "{ const uint64_t acc = ((static_cast<uint64_t>(ctx.hi) << 32) | ctx.lo) + static_cast<uint64_t>("
           << gpr_r(d.rs) << ") * static_cast<uint64_t>(" << gpr_r(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(acc); ctx.hi = static_cast<uint32_t>(acc >> 32); }\n";
        break;
    case OpCode::Msub:
        os << indent << "{ const int64_t acc = static_cast<int64_t>((static_cast<uint64_t>(ctx.hi) << 32) | ctx.lo) - static_cast<int64_t>("
           << gpr_s32(d.rs) << ") * static_cast<int64_t>(" << gpr_s32(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(acc); ctx.hi = static_cast<uint32_t>(static_cast<uint64_t>(acc) >> 32); }\n";
        break;
    case OpCode::Msubu:
        os << indent << "{ const uint64_t acc = ((static_cast<uint64_t>(ctx.hi) << 32) | ctx.lo) - static_cast<uint64_t>("
           << gpr_r(d.rs) << ") * static_cast<uint64_t>(" << gpr_r(d.rt)
           << "); ctx.lo = static_cast<uint32_t>(acc); ctx.hi = static_cast<uint32_t>(acc >> 32); }\n";
        break;

    // Immediate ALU
    case OpCode::Addi:
    case OpCode::Addiu:
        wr_gpr(d.rt, "(" + gpr_r(d.rs) + " + " + hex8(static_cast<uint32_t>(d.simm)) + ")");
        break;
    case OpCode::Slti:
        wr_gpr(d.rt, "(" + gpr_s32(d.rs) + " < " + std::to_string(d.simm) + " ? 1u : 0u)");
        break;
    case OpCode::Sltiu:
        wr_gpr(d.rt, "(" + gpr_r(d.rs) + " < " + hex8(static_cast<uint32_t>(d.simm)) + " ? 1u : 0u)");
        break;
    case OpCode::Andi:
        wr_gpr(d.rt, "(" + gpr_r(d.rs) + " & " + hex8(d.uimm) + ")");
        break;
    case OpCode::Ori:
        wr_gpr(d.rt, "(" + gpr_r(d.rs) + " | " + hex8(d.uimm) + ")");
        break;
    case OpCode::Xori:
        wr_gpr(d.rt, "(" + gpr_r(d.rs) + " ^ " + hex8(d.uimm) + ")");
        break;
    case OpCode::Lui:
        wr_gpr(d.rt, hex8(d.uimm << 16));
        break;

    // Loads / Stores
    case OpCode::Lb:
        wr_gpr(d.rt, "static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(mem.read8(" + addr_expr(d.rs, d.simm) + "))))");
        break;
    case OpCode::Lbu:
        wr_gpr(d.rt, "static_cast<uint32_t>(mem.read8(" + addr_expr(d.rs, d.simm) + "))");
        break;
    case OpCode::Lh:
        wr_gpr(d.rt, "static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(mem.read16(" + addr_expr(d.rs, d.simm) + "))))");
        break;
    case OpCode::Lhu:
        wr_gpr(d.rt, "static_cast<uint32_t>(mem.read16(" + addr_expr(d.rs, d.simm) + "))");
        break;
    case OpCode::Lw:
        wr_gpr(d.rt, "mem.read32(" + addr_expr(d.rs, d.simm) + ")");
        break;
    case OpCode::Lwl:
        wr_gpr(d.rt, "psp_recomp_helpers::lwl(mem, " + addr_expr(d.rs, d.simm) + ", " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Lwr:
        wr_gpr(d.rt, "psp_recomp_helpers::lwr(mem, " + addr_expr(d.rs, d.simm) + ", " + gpr_r(d.rt) + ")");
        break;
    case OpCode::Sb:
        os << indent << "mem.write8(" << addr_expr(d.rs, d.simm) << ", static_cast<uint8_t>(" << gpr_r(d.rt) << "));\n";
        break;
    case OpCode::Sh:
        os << indent << "mem.write16(" << addr_expr(d.rs, d.simm) << ", static_cast<uint16_t>(" << gpr_r(d.rt) << "));\n";
        break;
    case OpCode::Sw:
        os << indent << "mem.write32(" << addr_expr(d.rs, d.simm) << ", " << gpr_r(d.rt) << ");\n";
        break;
    case OpCode::Swl:
        os << indent << "psp_recomp_helpers::swl(mem, " << addr_expr(d.rs, d.simm) << ", " << gpr_r(d.rt) << ");\n";
        break;
    case OpCode::Swr:
        os << indent << "psp_recomp_helpers::swr(mem, " << addr_expr(d.rs, d.simm) << ", " << gpr_r(d.rt) << ");\n";
        break;

    // COP1 (FPU)
    case OpCode::Mfc1:
        wr_gpr(d.rt, "ctx.fpr_u32[" + std::to_string(d.fs) + "]");
        break;
    case OpCode::Cfc1:
        if (d.fs == 31u) wr_gpr(d.rt, "ctx.fcr31");
        else if (d.fs == 0u) wr_gpr(d.rt, "0x00003351u");
        else wr_gpr(d.rt, "0u");
        break;
    case OpCode::Mtc1:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fs) << "] = " << gpr_r(d.rt) << ";\n";
        break;
    case OpCode::Ctc1:
        if (d.fs == 31u) {
            os << indent << "ctx.fcr31 = " << gpr_r(d.rt) << ";\n";
        }
        break;
    case OpCode::Lwc1:
        os << indent << "ctx.fpr_u32[" << unsigned(d.ft) << "] = mem.read32(" << addr_expr(d.rs, d.simm) << ");\n";
        break;
    case OpCode::Swc1:
        os << indent << "mem.write32(" << addr_expr(d.rs, d.simm) << ", ctx.fpr_u32[" << unsigned(d.ft) << "]);\n";
        break;
    case OpCode::AddS:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = ctx.fpr[" << unsigned(d.fs) << "] + ctx.fpr[" << unsigned(d.ft) << "];\n";
        break;
    case OpCode::SubS:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = ctx.fpr[" << unsigned(d.fs) << "] - ctx.fpr[" << unsigned(d.ft) << "];\n";
        break;
    case OpCode::MulS:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = ctx.fpr[" << unsigned(d.fs) << "] * ctx.fpr[" << unsigned(d.ft) << "];\n";
        break;
    case OpCode::DivS:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = ctx.fpr[" << unsigned(d.fs) << "] / ctx.fpr[" << unsigned(d.ft) << "];\n";
        break;
    case OpCode::SqrtS:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = std::sqrt(ctx.fpr[" << unsigned(d.fs) << "]);\n";
        break;
    case OpCode::AbsS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = ctx.fpr_u32[" << unsigned(d.fs) << "] & 0x7FFFFFFFu;\n";
        break;
    case OpCode::MovS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = ctx.fpr_u32[" << unsigned(d.fs) << "];\n";
        break;
    case OpCode::NegS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = ctx.fpr_u32[" << unsigned(d.fs) << "] ^ 0x80000000u;\n";
        break;
    case OpCode::RoundWS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = psp_recomp_helpers::cvt_w_s(ctx.fpr[" << unsigned(d.fs) << "], 0u);\n";
        break;
    case OpCode::TruncWS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = psp_recomp_helpers::cvt_w_s(ctx.fpr[" << unsigned(d.fs) << "], 1u);\n";
        break;
    case OpCode::CeilWS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = psp_recomp_helpers::cvt_w_s(ctx.fpr[" << unsigned(d.fs) << "], 2u);\n";
        break;
    case OpCode::FloorWS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = psp_recomp_helpers::cvt_w_s(ctx.fpr[" << unsigned(d.fs) << "], 3u);\n";
        break;
    case OpCode::CvtWS:
        os << indent << "ctx.fpr_u32[" << unsigned(d.fd) << "] = psp_recomp_helpers::cvt_w_s(ctx.fpr[" << unsigned(d.fs) << "], ctx.fcr31 & 3u);\n";
        break;
    case OpCode::CvtSW:
        os << indent << "ctx.fpr[" << unsigned(d.fd) << "] = static_cast<float>(static_cast<int32_t>(ctx.fpr_u32[" << unsigned(d.fs) << "]));\n";
        break;
    case OpCode::CmpS:
        os << indent << "psp_recomp_helpers::fpu_cmp_s(ctx, ctx.fpr[" << unsigned(d.fs) << "], ctx.fpr[" << unsigned(d.ft) << "], " << unsigned(d.fpu_cond) << "u);\n";
        break;

    // COP2 (VFPU)
    case OpCode::Vnop:
        os << indent << "psp_hle::vfpu::vnop(ctx);\n";
        break;
    case OpCode::Vsync:
    case OpCode::Vflush:
        break;
    case OpCode::Vpfxs:
        os << indent << "psp_hle::vfpu::vpfxs(ctx, " << hex8(d.prefix_imm) << ");\n";
        break;
    case OpCode::Vpfxt:
        os << indent << "psp_hle::vfpu::vpfxt(ctx, " << hex8(d.prefix_imm) << ");\n";
        break;
    case OpCode::Vpfxd:
        os << indent << "psp_hle::vfpu::vpfxd(ctx, " << hex8(d.prefix_imm) << ");\n";
        break;
    case OpCode::LvS:
        os << indent << "psp_hle::vfpu::lv_s(ctx, mem, " << unsigned(d.vt) << "u, " << addr_expr(d.rs, d.simm) << ");\n";
        break;
    case OpCode::SvS:
        os << indent << "psp_hle::vfpu::sv_s(ctx, mem, " << unsigned(d.vt) << "u, " << addr_expr(d.rs, d.simm) << ");\n";
        break;
    case OpCode::LvQ:
        os << indent << "psp_hle::vfpu::lv_q(ctx, mem, " << unsigned(d.vt) << "u, " << addr_expr(d.rs, d.simm) << ");\n";
        break;
    case OpCode::SvQ:
        os << indent << "psp_hle::vfpu::sv_q(ctx, mem, " << unsigned(d.vt) << "u, " << addr_expr(d.rs, d.simm) << ");\n";
        break;
    case OpCode::Mtv:
        os << indent << "psp_hle::vfpu::mtv(ctx, " << gpr_r(d.rt) << ", " << unsigned(d.vd) << "u);\n";
        break;
    case OpCode::Mfv:
        wr_gpr(d.rt, "psp_hle::vfpu::mfv(ctx, " + std::to_string(d.vs) + "u)");
        break;
    case OpCode::Mtvc:
        os << indent << "psp_hle::vfpu::mtvc(ctx, " << gpr_r(d.rt) << ", " << unsigned(d.vfpu_imm & 0xFu) << "u);\n";
        break;
    case OpCode::Mfvc:
        wr_gpr(d.rt, "psp_hle::vfpu::mfvc(ctx, " + std::to_string(d.vfpu_imm & 0xFu) + "u)");
        break;
    case OpCode::Vfim:
        os << indent << "psp_hle::vfpu::vfim(ctx, " << unsigned(d.vt) << "u, static_cast<uint16_t>(" << hex8(d.half_imm) << "));\n";
        break;

    case OpCode::Vmov:   os << indent << "psp_hle::vfpu::vmov(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vabs:   os << indent << "psp_hle::vfpu::vmov(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u); /* vabs */\n"; break;
    case OpCode::Vneg:   os << indent << "psp_hle::vfpu::vneg(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vidt:   os << indent << "psp_hle::vfpu::vidt(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;
    case OpCode::Vzero:  os << indent << "psp_hle::vfpu::vzero(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;
    case OpCode::Vone:   os << indent << "psp_hle::vfpu::vone(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;
    case OpCode::Vcst:   os << indent << "psp_hle::vfpu::vcst(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;

    case OpCode::Vadd:   os << indent << "psp_hle::vfpu::vadd(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vsub:   os << indent << "psp_hle::vfpu::vsub(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vmul:   os << indent << "psp_hle::vfpu::vmul(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vdiv:   os << indent << "psp_hle::vfpu::vdiv(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vscl:   os << indent << "psp_hle::vfpu::vscl(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vdot:   os << indent << "psp_hle::vfpu::vdot(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vocp:   os << indent << "psp_hle::vfpu::vocp(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vmin:   os << indent << "psp_hle::vfpu::vmin(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vmax:   os << indent << "psp_hle::vfpu::vmax(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vsrt1:  os << indent << "psp_hle::vfpu::vsrt1(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vsrt2:  os << indent << "psp_hle::vfpu::vsrt2(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vsrt3:  os << indent << "psp_hle::vfpu::vsrt3(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vsrt4:  os << indent << "psp_hle::vfpu::vsrt4(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;

    case OpCode::Vsqrt:  os << indent << "psp_hle::vfpu::vsqrt(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vrsq:   os << indent << "psp_hle::vfpu::vrsq(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vrcp:   os << indent << "psp_hle::vfpu::vrcp(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vnrcp:  os << indent << "psp_hle::vfpu::vnrcp(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vcos:   os << indent << "psp_hle::vfpu::vcos(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vsin:   os << indent << "psp_hle::vfpu::vsin(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vasin:  os << indent << "psp_hle::vfpu::vasin(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vlog2:  os << indent << "psp_hle::vfpu::vlog2(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vexp2:  os << indent << "psp_hle::vfpu::vexp2(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;

    case OpCode::Vqmul:  os << indent << "psp_hle::vfpu::vqmul(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vcrsp:  os << indent << "psp_hle::vfpu::vcrsp(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vtfm2:  os << indent << "psp_hle::vfpu::vtfm2(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vtfm3:  os << indent << "psp_hle::vfpu::vtfm3(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vtfm4:  os << indent << "psp_hle::vfpu::vtfm4(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vhtfm2: os << indent << "psp_hle::vfpu::vhtfm2(ctx, " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vhtfm3: os << indent << "psp_hle::vfpu::vhtfm3(ctx, " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vhtfm4: os << indent << "psp_hle::vfpu::vhtfm4(ctx, " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vmmul:  os << indent << "psp_hle::vfpu::vmmul(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vmidt:  os << indent << "psp_hle::vfpu::vmidt(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;

    case OpCode::Vcmp:   os << indent << "psp_hle::vfpu::vcmp(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vfpu_imm) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vslt:   os << indent << "psp_hle::vfpu::vslt(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vsge:   os << indent << "psp_hle::vfpu::vsge(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vt) << "u);\n"; break;
    case OpCode::Vcmovt: os << indent << "psp_hle::vfpu::vcmovt(ctx, " << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vcmovf: os << indent << "psp_hle::vfpu::vcmovf(ctx, " << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;

    case OpCode::Vf2id:  os << indent << "psp_hle::vfpu::vf2id(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vf2iz:  os << indent << "psp_hle::vfpu::vf2iz(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vf2in:  os << indent << "psp_hle::vfpu::vf2in(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vf2iu:  os << indent << "psp_hle::vfpu::vf2iu(ctx, "  << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vi2f:   os << indent << "psp_hle::vfpu::vi2f(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u, " << unsigned(d.vfpu_imm) << "u);\n"; break;
    case OpCode::Vc2i:   os << indent << "psp_hle::vfpu::vc2i(ctx, "   << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vs2i:   os << indent << "psp_hle::vfpu::vs2i(ctx, "   << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vi2uc:  os << indent << "psp_hle::vfpu::vi2uc(ctx, "  << unsigned(d.vd) << "u, " << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vrnds:  os << indent << "psp_hle::vfpu::vrnds(ctx, "  << unsigned(d.vs) << "u);\n"; break;
    case OpCode::Vrndf1: os << indent << "psp_hle::vfpu::vrndf1(ctx, " << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;
    case OpCode::Vrndf2: os << indent << "psp_hle::vfpu::vrndf2(ctx, " << vsize_str(d.vsize) << ", " << unsigned(d.vd) << "u);\n"; break;

    default:
        break;
    }
}

std::string branch_cond_expr(const DecodedInsn& d) {
    switch (d.op) {
    case OpCode::Beq:
    case OpCode::Beql:
        return "(" + gpr_r(d.rs) + " == " + gpr_r(d.rt) + ")";
    case OpCode::Bne:
    case OpCode::Bnel:
        return "(" + gpr_r(d.rs) + " != " + gpr_r(d.rt) + ")";
    case OpCode::Blez:
    case OpCode::Blezl:
        return "(" + gpr_s32(d.rs) + " <= 0)";
    case OpCode::Bgtz:
    case OpCode::Bgtzl:
        return "(" + gpr_s32(d.rs) + " > 0)";
    case OpCode::Bltz:
    case OpCode::Bltzl:
    case OpCode::Bltzal:
    case OpCode::Bltzall:
        return "(" + gpr_s32(d.rs) + " < 0)";
    case OpCode::Bgez:
    case OpCode::Bgezl:
    case OpCode::Bgezal:
    case OpCode::Bgezall:
        return "(" + gpr_s32(d.rs) + " >= 0)";
    case OpCode::Bc1f:
    case OpCode::Bc1fl:
        return "(!ctx.fpu_cond())";
    case OpCode::Bc1t:
    case OpCode::Bc1tl:
        return "(ctx.fpu_cond())";
    case OpCode::Bvf:
    case OpCode::Bvfl:
        return "psp_hle::vfpu::bvf(ctx, " + std::to_string(d.vfpu_imm) + "u)";
    case OpCode::Bvt:
    case OpCode::Bvtl:
        return "psp_hle::vfpu::bvt(ctx, " + std::to_string(d.vfpu_imm) + "u)";
    default:
        return "false";
    }
}

void emit_call_target(std::ostringstream& os, uint32_t target, const CfgProgram& prog, const char* indent) {
    if (prog.stub_map.find(target) != prog.stub_map.end()) {
        os << indent << stub_id(target) << "(ctx, mem);\n";
    } else if (prog.function_entries.count(target) != 0) {
        os << indent << fn_id(target) << "(ctx, mem);\n";
    } else {
        os << indent << "psp_hle::dispatch_indirect(" << hex8(target) << ", ctx, mem);\n";
    }
}

void emit_function(std::ostringstream& os, const LiftedFunction& fn, const CfgProgram& prog, uint32_t& insn_count) {
    // Pre-collect extra labels needed for non-adjacent block fallthroughs
    std::set<uint32_t> labels = fn.local_labels;
    for (auto it = fn.blocks.begin(); it != fn.blocks.end(); ++it) {
        const BasicBlock& bb = it->second;
        if (bb.insns.empty()) {
            continue;
        }
        const DecodedInsn& last = (bb.insns.size() >= 2 && bb.insns[bb.insns.size() - 2].has_delay_slot)
            ? bb.insns[bb.insns.size() - 2]
            : bb.insns.back();
        const bool is_terminal = (last.op == OpCode::Jr || last.op == OpCode::J || last.op == OpCode::Break);
        if (!is_terminal && fn.blocks.find(bb.end_vaddr) != fn.blocks.end()) {
            auto next_it = std::next(it);
            if (next_it == fn.blocks.end() || next_it->first != bb.end_vaddr) {
                labels.insert(bb.end_vaddr);
            }
        }
    }

    os << "void " << fn.name << "(psp_hle::CpuContext& ctx, psp_hle::GuestMemory& mem) {\n";
    os << "    (void)ctx;\n    (void)mem;\n";

    for (auto it = fn.blocks.begin(); it != fn.blocks.end(); ++it) {
        const BasicBlock& bb = it->second;
        if (labels.count(bb.start_vaddr) != 0) {
            os << lbl_id(bb.start_vaddr) << ":;\n";
        }

        const size_t n = bb.insns.size();
        insn_count += static_cast<uint32_t>(n);

        const bool ends_with_ds = (n >= 2 && bb.insns[n - 2].has_delay_slot);
        const size_t normal_end = ends_with_ds ? (n - 2) : n;

        for (size_t i = 0; i < normal_end; ++i) {
            emit_insn(os, bb.insns[i], "    ");
        }

        if (ends_with_ds) {
            const DecodedInsn& d  = bb.insns[n - 2];
            const DecodedInsn& ds = bb.insns[n - 1];

            if (d.op == OpCode::Jal) {
                os << "    ctx.gpr[31] = " << hex8(d.vaddr + 8u) << ";\n";
                emit_insn(os, ds, "    ");
                emit_call_target(os, d.target, prog, "    ");
            } else if (d.op == OpCode::Jalr) {
                os << "    {\n";
                os << "        const uint32_t target_pc = " << gpr_r(d.rs) << ";\n";
                if (d.rd != 0u) {
                    os << "        ctx.gpr[" << unsigned(d.rd) << "] = " << hex8(d.vaddr + 8u) << ";\n";
                }
                emit_insn(os, ds, "        ");
                os << "        psp_hle::dispatch_indirect(target_pc, ctx, mem);\n";
                os << "    }\n";
            } else if (d.op == OpCode::Jr) {
                if (d.is_return) {
                    emit_insn(os, ds, "    ");
                    os << "    return;\n";
                } else {
                    auto jt_it = fn.jump_tables.find(d.vaddr);
                    if (jt_it != fn.jump_tables.end()) {
                        os << "    {\n";
                        os << "        const uint32_t target_pc = " << gpr_r(d.rs) << ";\n";
                        emit_insn(os, ds, "        ");
                        os << "        switch (target_pc) {\n";
                        std::set<uint32_t> uniq_targets(jt_it->second.targets.begin(), jt_it->second.targets.end());
                        for (uint32_t tgt : uniq_targets) {
                            if (fn.blocks.find(tgt) != fn.blocks.end()) {
                                os << "        case " << hex8(tgt) << ": goto " << lbl_id(tgt) << ";\n";
                            }
                        }
                        os << "        default: psp_hle::dispatch_indirect(target_pc, ctx, mem); return;\n";
                        os << "        }\n";
                        os << "    }\n";
                    } else {
                        os << "    {\n";
                        os << "        const uint32_t target_pc = " << gpr_r(d.rs) << ";\n";
                        emit_insn(os, ds, "        ");
                        os << "        psp_hle::dispatch_indirect(target_pc, ctx, mem);\n";
                        os << "        return;\n";
                        os << "    }\n";
                    }
                }
            } else if (d.op == OpCode::J) {
                emit_insn(os, ds, "    ");
                const bool is_tail = (d.target != fn.entry_vaddr) &&
                    (prog.function_entries.count(d.target) != 0 || prog.stub_map.find(d.target) != prog.stub_map.end());
                if (is_tail) {
                    emit_call_target(os, d.target, prog, "    ");
                    os << "    return;\n";
                } else if (fn.blocks.find(d.target) != fn.blocks.end()) {
                    os << "    goto " << lbl_id(d.target) << ";\n";
                } else {
                    os << "    psp_hle::dispatch_indirect(" << hex8(d.target) << ", ctx, mem);\n";
                    os << "    return;\n";
                }
            } else if (d.is_branch) {
                os << "    {\n";
                os << "        const bool br_cond = " << branch_cond_expr(d) << ";\n";
                if (d.is_call) {
                    os << "        ctx.gpr[31] = " << hex8(d.vaddr + 8u) << ";\n";
                }
                if (d.is_likely_branch) {
                    os << "        if (br_cond) {\n";
                    emit_insn(os, ds, "            ");
                    if (fn.blocks.find(d.target) != fn.blocks.end()) {
                        os << "            goto " << lbl_id(d.target) << ";\n";
                    } else {
                        os << "            psp_hle::dispatch_indirect(" << hex8(d.target) << ", ctx, mem); return;\n";
                    }
                    os << "        }\n";
                } else {
                    emit_insn(os, ds, "        ");
                    if (fn.blocks.find(d.target) != fn.blocks.end()) {
                        os << "        if (br_cond) goto " << lbl_id(d.target) << ";\n";
                    } else {
                        os << "        if (br_cond) { psp_hle::dispatch_indirect(" << hex8(d.target) << ", ctx, mem); return; }\n";
                    }
                }
                os << "    }\n";
            }
        }

        // Handle fallthrough if block doesn't terminate
        if (!bb.insns.empty()) {
            const DecodedInsn& last = ends_with_ds ? bb.insns[n - 2] : bb.insns.back();
            const bool is_terminal = (last.op == OpCode::Jr || last.op == OpCode::J || last.op == OpCode::Break);
            if (!is_terminal) {
                if (fn.blocks.find(bb.end_vaddr) != fn.blocks.end()) {
                    auto next_it = std::next(it);
                    if (next_it == fn.blocks.end() || next_it->first != bb.end_vaddr) {
                        os << "    goto " << lbl_id(bb.end_vaddr) << ";\n";
                    }
                } else if (prog.function_entries.count(bb.end_vaddr) != 0 ||
                           prog.stub_map.find(bb.end_vaddr) != prog.stub_map.end()) {
                    emit_call_target(os, bb.end_vaddr, prog, "    ");
                    os << "    return;\n";
                }
            }
        }
    }

    os << "}\n\n";
}

bool write_text_file(const std::filesystem::path& p, const std::string& content, std::string* err_out) {
    std::ofstream out(p, std::ios::binary);
    if (!out) {
        if (err_out) {
            *err_out = "Failed to open output file: " + p.string();
        }
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!out) {
        if (err_out) {
            *err_out = "Failed while writing file: " + p.string();
        }
        return false;
    }
    return true;
}

} // namespace

bool emit_recompiled_project(
    const std::string&        out_dir,
    const TargetConfig&       cfg,
    const psp_hle::LoadedPrx& prx,
    const CfgProgram&         prog,
    EmitStats&                stats_out,
    std::string*              err_out)
{
    stats_out = EmitStats{};
    stats_out.relocations_applied   = prx.relocations_applied;
    stats_out.functions_lifted      = static_cast<uint32_t>(prog.functions.size());
    stats_out.nids_bound            = static_cast<uint32_t>(prx.imports.size());
    stats_out.jump_tables_recovered = static_cast<uint32_t>(prog.jump_tables.size());
    stats_out.unhandled_opcodes     = static_cast<uint32_t>(prog.unhandled_opcodes.size());

    const std::filesystem::path dir(out_dir);

    // 1. recomp_functions.hpp
    {
        std::ostringstream os;
        os << "#pragma once\n\n"
           << "#include \"psp_hle/cpu_context.hpp\"\n"
           << "#include \"psp_hle/recomp_abi.hpp\"\n"
           << "#include \"psp_hle/vfpu_ops.hpp\"\n\n"
           << "#include <algorithm>\n"
           << "#include <bit>\n"
           << "#include <cmath>\n"
           << "#include <cstdint>\n\n"
           << "namespace psp_recomp_helpers {\n\n"
           << "inline uint32_t lwl(const psp_hle::GuestMemory& mem, uint32_t addr, uint32_t rt) noexcept {\n"
           << "    const uint32_t word = mem.read32(addr & ~3u);\n"
           << "    const uint32_t shift = (addr & 3u) * 8u;\n"
           << "    const uint32_t mask = 0x00FFFFFFu >> shift;\n"
           << "    return (rt & mask) | (word << (24u - shift));\n"
           << "}\n\n"
           << "inline uint32_t lwr(const psp_hle::GuestMemory& mem, uint32_t addr, uint32_t rt) noexcept {\n"
           << "    const uint32_t word = mem.read32(addr & ~3u);\n"
           << "    const uint32_t shift = (addr & 3u) * 8u;\n"
           << "    const uint32_t mask = (shift == 0u) ? 0u : (0xFFFFFFFFu << (32u - shift));\n"
           << "    return (rt & mask) | (word >> shift);\n"
           << "}\n\n"
           << "inline void swl(psp_hle::GuestMemory& mem, uint32_t addr, uint32_t rt) noexcept {\n"
           << "    const uint32_t aligned = addr & ~3u;\n"
           << "    const uint32_t shift = (addr & 3u) * 8u;\n"
           << "    const uint32_t mask = (shift == 24u) ? 0u : (0xFFFFFFFFu << (shift + 8u));\n"
           << "    mem.write32(aligned, (mem.read32(aligned) & mask) | (rt >> (24u - shift)));\n"
           << "}\n\n"
           << "inline void swr(psp_hle::GuestMemory& mem, uint32_t addr, uint32_t rt) noexcept {\n"
           << "    const uint32_t aligned = addr & ~3u;\n"
           << "    const uint32_t shift = (addr & 3u) * 8u;\n"
           << "    const uint32_t mask = (shift == 0u) ? 0u : (0xFFFFFFFFu >> (32u - shift));\n"
           << "    mem.write32(aligned, (mem.read32(aligned) & mask) | (rt << shift));\n"
           << "}\n\n"
           << "inline void sdiv_hi_lo(psp_hle::CpuContext& ctx, int32_t a, int32_t b) noexcept {\n"
           << "    if (b == 0) return;\n"
           << "    if (a == INT32_MIN && b == -1) {\n"
           << "        ctx.lo = 0x80000000u;\n"
           << "        ctx.hi = 0u;\n"
           << "        return;\n"
           << "    }\n"
           << "    ctx.lo = static_cast<uint32_t>(a / b);\n"
           << "    ctx.hi = static_cast<uint32_t>(a % b);\n"
           << "}\n\n"
           << "inline void udiv_hi_lo(psp_hle::CpuContext& ctx, uint32_t a, uint32_t b) noexcept {\n"
           << "    if (b == 0u) return;\n"
           << "    ctx.lo = a / b;\n"
           << "    ctx.hi = a % b;\n"
           << "}\n\n"
           << "inline uint32_t cvt_w_s(float v, uint32_t rm) noexcept {\n"
           << "    if (std::isnan(v)) return 0x7FFFFFFFu;\n"
           << "    float r = v;\n"
           << "    switch (rm & 3u) {\n"
           << "    case 0u: r = std::nearbyint(v); break;\n"
           << "    case 1u: r = std::trunc(v); break;\n"
           << "    case 2u: r = std::ceil(v); break;\n"
           << "    case 3u: r = std::floor(v); break;\n"
           << "    }\n"
           << "    if (r >= 2147483648.0f) return 0x7FFFFFFFu;\n"
           << "    if (r < -2147483648.0f) return 0x80000000u;\n"
           << "    return static_cast<uint32_t>(static_cast<int32_t>(r));\n"
           << "}\n\n"
           << "inline void fpu_cmp_s(psp_hle::CpuContext& ctx, float a, float b, uint8_t cond) noexcept {\n"
           << "    const bool unord = std::isnan(a) || std::isnan(b);\n"
           << "    const bool less  = !unord && (a < b);\n"
           << "    const bool eq    = !unord && (a == b);\n"
           << "    const bool res   = ((cond & 4u) && less) || ((cond & 2u) && eq) || ((cond & 1u) && unord);\n"
           << "    ctx.set_fpu_cond(res);\n"
           << "}\n\n"
           << "} // namespace psp_recomp_helpers\n\n"
           << "void register_recomp_functions();\n"
           << "void register_recomp_stubs();\n\n";

        for (const auto& imp : prx.imports) {
            os << "void " << stub_id(imp.stub_vaddr)
               << "(psp_hle::CpuContext& ctx, psp_hle::GuestMemory& mem);\n";
        }
        os << "\n";
        for (const auto& fn : prog.functions) {
            os << "void " << fn.name
               << "(psp_hle::CpuContext& ctx, psp_hle::GuestMemory& mem);\n";
        }

        if (!write_text_file(dir / "recomp_functions.hpp", os.str(), err_out)) {
            return false;
        }
    }

    // 2. recomp_stubs.cpp
    {
        std::ostringstream os;
        os << "#include \"recomp_functions.hpp\"\n\n";
        std::vector<psp_hle::PrxImport> imports_sorted = prx.imports;
        std::sort(imports_sorted.begin(), imports_sorted.end(),
            [](const psp_hle::PrxImport& a, const psp_hle::PrxImport& b) {
                return a.stub_vaddr < b.stub_vaddr;
            });

        for (const auto& imp : imports_sorted) {
            const char* known_name = lookup_psp_nid_name(imp.nid, imp.library);
            std::string fn_label;
            if (known_name) {
                fn_label = known_name;
            } else {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "nid_0x%08x", imp.nid);
                fn_label = buf;
            }
            os << "void " << stub_id(imp.stub_vaddr)
               << "(psp_hle::CpuContext& ctx, psp_hle::GuestMemory& mem) {\n"
               << "    psp_hle::dispatch_nid(" << hex8(imp.nid) << ", \""
               << imp.library << "\", \"" << fn_label << "\", ctx, mem);\n"
               << "}\n";
        }

        os << "\nvoid register_recomp_stubs() {\n";
        for (const auto& imp : imports_sorted) {
            const char* known_name = lookup_psp_nid_name(imp.nid, imp.library);
            std::string fn_label;
            if (known_name) {
                fn_label = known_name;
            } else {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "nid_0x%08x", imp.nid);
                fn_label = buf;
            }
            os << "    psp_hle::register_nid_stub(" << hex8(imp.stub_vaddr) << ", "
               << hex8(imp.nid) << ", \"" << imp.library << "\", \"" << fn_label << "\");\n";
        }
        os << "}\n";

        if (!write_text_file(dir / "recomp_stubs.cpp", os.str(), err_out)) {
            return false;
        }
    }

    // 3. Chunked recomp_chunk_NNN.cpp
    const uint32_t chunk_sz = std::max<uint32_t>(1u, cfg.chunk_size);
    const size_t total_fns  = prog.functions.size();
    uint32_t chunk_idx      = 0;
    for (size_t start = 0; start < total_fns; start += chunk_sz) {
        const size_t end = std::min(total_fns, start + chunk_sz);
        std::ostringstream os;
        os << "#include \"recomp_functions.hpp\"\n\n";
        for (size_t i = start; i < end; ++i) {
            emit_function(os, prog.functions[i], prog, stats_out.instructions_lifted);
        }
        char fname[64];
        std::snprintf(fname, sizeof(fname), "recomp_chunk_%03u.cpp", chunk_idx);
        if (!write_text_file(dir / fname, os.str(), err_out)) {
            return false;
        }
        ++chunk_idx;
    }
    stats_out.chunks_emitted = chunk_idx;

    // 4. recomp_dispatch.cpp
    {
        std::ostringstream os;
        os << "#include \"recomp_functions.hpp\"\n\n"
           << "namespace {\n\n"
           << "const psp_hle::RecompFnEntry kRecompEntries[] = {\n";

        std::vector<std::pair<uint32_t, std::string>> entries;
        entries.reserve(prog.functions.size() + prx.imports.size());
        for (const auto& fn : prog.functions) {
            entries.emplace_back(fn.entry_vaddr, fn.name);
        }
        for (const auto& imp : prx.imports) {
            entries.emplace_back(imp.stub_vaddr, stub_id(imp.stub_vaddr));
        }
        std::sort(entries.begin(), entries.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [va, name] : entries) {
            os << "    {" << hex8(va) << ", &" << name << "},\n";
        }

        os << "};\n\n"
           << "} // namespace\n\n"
           << "void register_recomp_functions() {\n"
           << "    register_recomp_stubs();\n"
           << "    psp_hle::register_recomp_table(kRecompEntries, sizeof(kRecompEntries) / sizeof(kRecompEntries[0]));\n"
           << "}\n";

        if (!write_text_file(dir / "recomp_dispatch.cpp", os.str(), err_out)) {
            return false;
        }
    }

    // 5. recomp_manifest.json
    {
        std::ostringstream os;
        char base_buf[16], entry_buf[16];
        std::snprintf(base_buf, sizeof(base_buf), "0x%08X", prx.base_addr);
        std::snprintf(entry_buf, sizeof(entry_buf), "0x%08X", prx.entry_vaddr);

        os << "{\n"
           << "  \"disc_id\": \"" << cfg.disc_id << "\",\n"
           << "  \"base_addr\": \"" << base_buf << "\",\n"
           << "  \"entry_vaddr\": \"" << entry_buf << "\",\n"
           << "  \"relocations_applied\": " << stats_out.relocations_applied << ",\n"
           << "  \"functions_lifted\": " << stats_out.functions_lifted << ",\n"
           << "  \"nids_bound\": " << stats_out.nids_bound << ",\n"
           << "  \"jump_tables_recovered\": " << stats_out.jump_tables_recovered << ",\n"
           << "  \"unhandled_opcodes\": " << stats_out.unhandled_opcodes << ",\n"
           << "  \"chunks_emitted\": " << stats_out.chunks_emitted << ",\n"
           << "  \"instructions_lifted\": " << stats_out.instructions_lifted << "\n"
           << "}\n";

        if (!write_text_file(dir / "recomp_manifest.json", os.str(), err_out)) {
            return false;
        }
    }

    return true;
}

} // namespace allegrex_recomp
