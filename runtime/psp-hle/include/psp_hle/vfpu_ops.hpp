#pragma once

#include "psp_hle/cpu_context.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>

namespace psp_hle {

// ============================================================================
// Allegrex Special Integer Helpers
// ============================================================================
namespace allegrex {

[[nodiscard]] constexpr uint32_t rotr(uint32_t x, uint32_t sa) noexcept {
    sa &= 31u;
    return (sa == 0u) ? x : ((x >> sa) | (x << (32u - sa)));
}

[[nodiscard]] constexpr uint32_t wsbh(uint32_t x) noexcept {
    return ((x & 0x00FF00FFu) << 8) | ((x & 0xFF00FF00u) >> 8);
}

[[nodiscard]] constexpr uint32_t wsbw(uint32_t x) noexcept {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) << 8)  |
           ((x & 0x00FF0000u) >> 8)  |
           ((x & 0xFF000000u) >> 24);
}

[[nodiscard]] constexpr uint32_t bitrev(uint32_t x) noexcept {
    x = ((x & 0x55555555u) << 1) | ((x & 0xAAAAAAAAu) >> 1);
    x = ((x & 0x33333333u) << 2) | ((x & 0xCCCCCCCCu) >> 2);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x & 0xF0F0F0F0u) >> 4);
    x = ((x & 0x00FF00FFu) << 8) | ((x & 0xFF00FF00u) >> 8);
    return (x << 16) | (x >> 16);
}

[[nodiscard]] constexpr uint32_t clz(uint32_t x) noexcept {
    return static_cast<uint32_t>(std::countl_zero(x));
}

[[nodiscard]] constexpr uint32_t clo(uint32_t x) noexcept {
    return static_cast<uint32_t>(std::countl_one(x));
}

[[nodiscard]] constexpr uint32_t ext(uint32_t rs, uint32_t pos, uint32_t size) noexcept {
    const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
    return (rs >> (pos & 31u)) & mask;
}

[[nodiscard]] constexpr uint32_t ins(uint32_t rt, uint32_t rs, uint32_t pos, uint32_t size) noexcept {
    const uint32_t p = pos & 31u;
    const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
    return (rt & ~(mask << p)) | ((rs & mask) << p);
}

[[nodiscard]] constexpr int32_t min_s32(int32_t a, int32_t b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] constexpr int32_t max_s32(int32_t a, int32_t b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] constexpr uint32_t seb(uint32_t x) noexcept {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(x & 0xFFu)));
}

[[nodiscard]] constexpr uint32_t seh(uint32_t x) noexcept {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(x & 0xFFFFu)));
}

} // namespace allegrex

// ============================================================================
// Allegrex COP2 VFPU Operations (all 50 audited ops + prefix tracking)
// ============================================================================
namespace vfpu {

// Vector size enum (1=.s, 2=.p, 3=.t, 4=.q)
enum VSize : uint8_t {
    V_S = 1,
    V_P = 2,
    V_T = 3,
    V_Q = 4,
};

// Decode 7-bit VFPU register index into 1..4 linear indices in CpuContext::vfpu[128].
void get_reg_indices(uint8_t vreg, VSize vsize, uint8_t out_idx[4]) noexcept;
void get_matrix_indices(uint8_t mreg, VSize vsize, uint8_t out_idx[16]) noexcept;

// Prefix control
void vnop(CpuContext& ctx) noexcept;
inline void vpfxs(CpuContext& ctx, uint32_t imm24) noexcept { ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX] = imm24 & 0x00FFFFFFu; }
inline void vpfxt(CpuContext& ctx, uint32_t imm24) noexcept { ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX] = imm24 & 0x00FFFFFFu; }
inline void vpfxd(CpuContext& ctx, uint32_t imm16) noexcept { ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX] = imm16 & 0x0000FFFFu; }
inline void reset_prefixes(CpuContext& ctx) noexcept {
    ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX] = VFPU_PFX_IDENTITY;
    ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX] = VFPU_PFX_IDENTITY;
    ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX] = 0u;
}

// The most frequent ops are inlined into the generated code. Register numbers and sizes are constants there,
// so without prefixes each one folds down to a few float instructions. Everything else takes the *_slow
// out-of-line version, which stays the reference implementation.
namespace fast {

[[nodiscard]] constexpr uint32_t reg(uint8_t r, uint32_t sz, uint32_t i) noexcept {
    const uint32_t mtx = ((r >> 2) & 7u) * 16u, line = r & 3u;
    if (sz == V_S) return mtx + line * 4u + ((r >> 5) & 3u);
    const uint32_t base = ((r >> 6) & 1u) * (sz == V_P ? 2u : sz == V_T ? 1u : 0u);
    return (r & 0x20u) ? mtx + (base + i) * 4u + line : mtx + line * 4u + base + i;
}

[[nodiscard]] inline bool no_prefixes(const CpuContext& ctx) noexcept {
    return ((ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX] ^ VFPU_PFX_IDENTITY) | (ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX] ^ VFPU_PFX_IDENTITY) |
            ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX]) == 0u;
}

template <typename Op>
[[gnu::always_inline]] inline void map2(CpuContext& ctx, VSize sz, VSize tsz, uint8_t vd, uint8_t vs, uint8_t vt, Op op) noexcept {
    float d[4];
    for (uint32_t i = 0; i < sz; ++i) {
        d[i] = op(ctx.vfpu[reg(vs, sz, i)], ctx.vfpu[reg(vt, tsz, tsz == V_S ? 0u : i)]);
    }
    for (uint32_t i = 0; i < sz; ++i) ctx.vfpu[reg(vd, sz, i)] = d[i];
}

} // namespace fast

// Load / Store
void lv_s(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;
void sv_s(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;
void lv_q_slow(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;
inline void lv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t* p = mem.ram_ptr<16>(addr & ~0xFu);
    if (!p) [[unlikely]] {
        lv_q_slow(ctx, mem, vt, addr);
        return;
    }
    float* m = &ctx.vfpu[((vt >> 2) & 7u) * 16u];
    if ((vt & 0x20u) == 0u) {
        std::memcpy(m + (vt & 3u) * 4u, p, 16);
    } else {
        float t[4];
        std::memcpy(t, p, 16);
        for (uint32_t i = 0; i < 4u; ++i) m[i * 4u + (vt & 3u)] = t[i];
    }
}
void sv_q_slow(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;
inline void sv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t* p = mem.ram_ptr<16>(addr & ~0xFu);
    if (!p) [[unlikely]] {
        sv_q_slow(ctx, mem, vt, addr);
        return;
    }
    float* m = &ctx.vfpu[((vt >> 2) & 7u) * 16u];
    if ((vt & 0x20u) == 0u) {
        std::memcpy(p, m + (vt & 3u) * 4u, 16);
    } else {
        float t[4];
        for (uint32_t i = 0; i < 4u; ++i) t[i] = m[i * 4u + (vt & 3u)];
        std::memcpy(p, t, 16);
    }
}
void ulv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;
void usv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept;

// GPR <-> VFPU transfers
inline void mtv(CpuContext& ctx, uint32_t rt_val, uint8_t vd) noexcept {
    ctx.vfpu[fast::reg(vd, V_S, 0u)] = std::bit_cast<float>(rt_val);
}
inline uint32_t mfv(CpuContext& ctx, uint8_t vs) noexcept { return std::bit_cast<uint32_t>(ctx.vfpu[fast::reg(vs, V_S, 0u)]); }
void mtvc(CpuContext& ctx, uint32_t rt_val, uint8_t vfpu_creg) noexcept;
uint32_t mfvc(CpuContext& ctx, uint8_t vfpu_creg) noexcept;

// Move / Constants / Initializers
void vmov_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
[[gnu::always_inline]] inline void vmov(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vmov_slow(ctx, sz, vd, vs);
    fast::map2(ctx, sz, sz, vd, vs, vs, [](float a, float) { return a; });
}
void vzero_slow(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;
[[gnu::always_inline]] inline void vzero(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vzero_slow(ctx, sz, vd);
    for (uint32_t i = 0; i < sz; ++i) ctx.vfpu[fast::reg(vd, sz, i)] = 0.0f;
}
void vone(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;
void vidt(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;
void vmidt(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;
void vcst(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t cst_idx) noexcept;
void vfim(CpuContext& ctx, uint8_t vt, uint16_t half_imm) noexcept;

// Arithmetic & Component-wise
void vadd_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
[[gnu::always_inline]] inline void vadd(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vadd_slow(ctx, sz, vd, vs, vt);
    fast::map2(ctx, sz, sz, vd, vs, vt, [](float a, float b) { return a + b; });
}
void vsub_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
[[gnu::always_inline]] inline void vsub(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vsub_slow(ctx, sz, vd, vs, vt);
    fast::map2(ctx, sz, sz, vd, vs, vt, [](float a, float b) { return a - b; });
}
void vmul_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
[[gnu::always_inline]] inline void vmul(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vmul_slow(ctx, sz, vd, vs, vt);
    fast::map2(ctx, sz, sz, vd, vs, vt, [](float a, float b) { return a * b; });
}
void vdiv(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vscl_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
[[gnu::always_inline]] inline void vscl(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vscl_slow(ctx, sz, vd, vs, vt);
    fast::map2(ctx, sz, V_S, vd, vs, vt, [](float a, float b) { return a * b; });
}
void vdot_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
[[gnu::always_inline]] inline void vdot(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (!fast::no_prefixes(ctx)) [[unlikely]] return vdot_slow(ctx, sz, vd, vs, vt);
    float acc = 0.0f;
    for (uint32_t i = 0; i < sz; ++i) acc += ctx.vfpu[fast::reg(vs, sz, i)] * ctx.vfpu[fast::reg(vt, sz, i)];
    ctx.vfpu[fast::reg(vd, V_S, 0u)] = acc;
}
void vneg(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vocp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vmin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vmax(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vsrt1(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;
void vsrt2(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;
void vsrt3(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;
void vsrt4(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;

// Math / Transcendental
void vsqrt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vrsq(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vrcp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vnrcp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vcos(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vsin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vasin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vlog2(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vexp2(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;

// Matrix / Quaternion / Cross
void vqmul(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vcrsp(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vtfm2(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vtfm3(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vtfm4(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vhtfm2(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vhtfm3(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vhtfm4(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vmmul(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;

// Comparisons / Conditional Moves / Branches
void vcmp(CpuContext& ctx, VSize sz, uint8_t cond, uint8_t vs, uint8_t vt) noexcept;
void vslt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vsge(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept;
void vcmovt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t imm3) noexcept;
void vcmovf(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t imm3) noexcept;
[[nodiscard]] bool bvf(const CpuContext& ctx, uint8_t imm3) noexcept;
[[nodiscard]] bool bvt(const CpuContext& ctx, uint8_t imm3) noexcept;
[[nodiscard]] bool bvfl(const CpuContext& ctx, uint8_t imm3) noexcept;
[[nodiscard]] bool bvtl(const CpuContext& ctx, uint8_t imm3) noexcept;

// Conversions & Random
void vf2id(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept;
void vf2iz(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept;
void vf2in(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept;
void vf2iu(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept;
void vi2f(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept;
void vc2i(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;
void vs2i(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept;
void vi2uc(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept;
void vrnds(CpuContext& ctx, uint8_t vs) noexcept;
void vrndf1(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;
void vrndf2(CpuContext& ctx, VSize sz, uint8_t vd) noexcept;

} // namespace vfpu
} // namespace psp_hle
