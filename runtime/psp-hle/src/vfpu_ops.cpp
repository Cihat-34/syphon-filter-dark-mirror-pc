#include "psp_hle/vfpu_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace psp_hle::vfpu {

namespace {

constexpr float kHalfPi = 1.57079632679489661923f;

inline uint32_t f2u(float f) noexcept {
    return std::bit_cast<uint32_t>(f);
}

inline float u2f(uint32_t u) noexcept {
    return std::bit_cast<float>(u);
}

/// A vector register is `first`, `first + step`, ... in the register file.
struct VecSpan {
    uint32_t first, step;
};

inline VecSpan vec_span(uint8_t vreg, VSize sz) noexcept {
    const uint32_t mtx = ((vreg >> 2) & 7u) * 16u, line = vreg & 3u;
    if (sz == V_S) return {mtx + line * 4u + ((vreg >> 5) & 3u), 0u};
    const uint32_t base = ((vreg >> 6) & 1u) * (sz == V_P ? 2u : sz == V_T ? 1u : 0u);
    if (vreg & 0x20u) return {mtx + base * 4u + line, 4u};
    return {mtx + line * 4u + base, 1u};
}

inline void get_vec_indices_impl(uint8_t vreg, VSize sz, uint8_t out_idx[4]) noexcept {
    const VecSpan v = vec_span(vreg, sz);
    for (uint32_t i = 0; i < static_cast<uint32_t>(sz); ++i) out_idx[i] = static_cast<uint8_t>(v.first + i * v.step);
}

/// 2^e for the small exponents used by the int/float conversions.
inline float pow2f(int e) noexcept {
    return u2f(static_cast<uint32_t>(127 + e) << 23);
}

inline float pfx_const_value(uint32_t code) noexcept {
    switch (code & 7u) {
        case 0: return 0.0f;
        case 1: return 1.0f;
        case 2: return 2.0f;
        case 3: return 0.5f;
        case 4: return 3.0f;
        case 5: return 1.0f / 3.0f;
        case 6: return 0.25f;
        case 7: return 1.0f / 6.0f;
        default: return 0.0f;
    }
}

inline void read_src_raw(const CpuContext& ctx, uint8_t vreg, VSize sz, float out[4]) noexcept {
    const VecSpan v = vec_span(vreg, sz);
    const float*  p = &ctx.vfpu[v.first];
    switch (sz) {
        case V_Q: out[3] = p[3u * v.step]; [[fallthrough]];
        case V_T: out[2] = p[2u * v.step]; [[fallthrough]];
        case V_P: out[1] = p[v.step]; [[fallthrough]];
        default:  out[0] = p[0];
    }
}

/// Swizzle / abs / constant / negate of source lane `i`.
[[gnu::always_inline]] inline float prefixed_lane(const float* p, uint32_t step, uint32_t n, uint32_t pfx, uint32_t i) noexcept {
    const uint32_t swz    = (pfx >> (i * 2u)) & 3u;
    const uint32_t is_abs = (pfx >> (8u + i)) & 1u;
    uint32_t       bits;
    if ((pfx >> (12u + i)) & 1u) {
        bits = f2u(pfx_const_value((is_abs << 2) | swz));
    } else {
        bits = f2u(p[(swz < n ? swz : 0u) * step]) & ~(is_abs << 31);
    }
    return u2f(bits ^ (((pfx >> (16u + i)) & 1u) << 31));
}

[[gnu::noinline]] void read_src_swizzled(const float* p, uint32_t step, uint32_t n, uint32_t pfx, float out[4]) noexcept {
    switch (n) {
        case 4u: out[3] = prefixed_lane(p, step, n, pfx, 3u); [[fallthrough]];
        case 3u: out[2] = prefixed_lane(p, step, n, pfx, 2u); [[fallthrough]];
        case 2u: out[1] = prefixed_lane(p, step, n, pfx, 1u); [[fallthrough]];
        default: out[0] = prefixed_lane(p, step, n, pfx, 0u);
    }
}

inline void read_src_prefixed(const CpuContext& ctx, uint8_t vreg, VSize sz, uint32_t pfx, float out[4]) noexcept {
    // Only the lanes this size reads matter: the generated code often leaves a full-width prefix value in place.
    const uint32_t n     = static_cast<uint32_t>(sz);
    const uint32_t lanes = (1u << n) - 1u;
    if ((((pfx ^ 0xE4u) & ((1u << (2u * n)) - 1u)) | (pfx & ((lanes << 8) | (lanes << 12) | (lanes << 16)))) == 0u) {
        read_src_raw(ctx, vreg, sz, out);
        return;
    }
    const VecSpan v = vec_span(vreg, sz);
    if (n == 1u) {
        out[0] = prefixed_lane(&ctx.vfpu[v.first], 0u, 1u, pfx, 0u);
        return;
    }
    read_src_swizzled(&ctx.vfpu[v.first], v.step, n, pfx, out);
}

inline void write_dst_raw(CpuContext& ctx, uint8_t vd, VSize sz, const float vals[4]) noexcept {
    const VecSpan v = vec_span(vd, sz);
    float*        p = &ctx.vfpu[v.first];
    p[0] = vals[0];
    if (sz >= V_P) p[v.step] = vals[1];
    if (sz >= V_T) p[2u * v.step] = vals[2];
    if (sz >= V_Q) p[3u * v.step] = vals[3];
}

[[gnu::noinline]] void write_dst_masked(CpuContext& ctx, uint8_t vd, VSize sz, const float vals[4], uint32_t dpfx) noexcept {
    const VecSpan v = vec_span(vd, sz);
    float*        p = &ctx.vfpu[v.first];
    for (uint32_t i = 0; i < static_cast<uint32_t>(sz); ++i) {
        if ((dpfx >> (8u + i)) & 1u) continue;
        float x = vals[i];
        const uint32_t sat = (dpfx >> (i * 2u)) & 3u;
        if (sat == 1u) {
            x = std::clamp(x, 0.0f, 1.0f);
        } else if (sat == 3u) {
            x = std::clamp(x, -1.0f, 1.0f);
        }
        p[i * v.step] = x;
    }
}

inline void write_dst_prefixed(CpuContext& ctx, uint8_t vd, VSize sz, const float vals[4]) noexcept {
    const uint32_t dpfx = ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX];
    if (dpfx == 0u) {
        write_dst_raw(ctx, vd, sz, vals);
    } else {
        write_dst_masked(ctx, vd, sz, vals, dpfx);
    }
}

inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            return u2f(sign);
        }
        // Subnormal half -> normalized float
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return u2f(sign | (e << 23) | (m << 13));
    }
    if (exp == 31u) {
        return u2f(sign | 0x7F800000u | (mant << 13));
    }
    return u2f(sign | ((exp + (127u - 15u)) << 23) | (mant << 13));
}

inline void vtfm_impl(CpuContext& ctx, int n, uint8_t vd, uint8_t vs, uint8_t vt, bool homogeneous) noexcept {
    float vec[4]{};
    read_src_raw(ctx, vt, static_cast<VSize>(homogeneous ? (n - 1) : n), vec);
    if (homogeneous) {
        vec[n - 1] = 1.0f;
    }
    // PSP Allegrex VFPU hardware quirk: vtfm/vhtfm (like vmmul) reads `vs` with its transpose bit inverted.
    uint8_t midx[16]{};
    get_matrix_indices(static_cast<uint8_t>(vs ^ 0x20u), static_cast<VSize>(n), midx);
    float res[4]{};
    for (int row = 0; row < n; ++row) {
        float acc = 0.0f;
        for (int col = 0; col < n; ++col) {
            acc += ctx.vfpu[midx[col * n + row]] * vec[col];
        }
        res[row] = acc;
    }
    write_dst_raw(ctx, vd, static_cast<VSize>(n), res);
    reset_prefixes(ctx);
}

inline uint32_t rcx_next(CpuContext& ctx) noexcept {
    // Clean-room xorshift/LCG mixing over RCX0..RCX7
    uint32_t& s = ctx.vfpu_ctrl[VFPU_CTRL_RCX0];
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    if (s == 0) s = 0x3F800001u;
    return s;
}

} // namespace

void get_reg_indices(uint8_t vreg, VSize vsize, uint8_t out_idx[4]) noexcept {
    get_vec_indices_impl(vreg, vsize, out_idx);
}

void get_matrix_indices(uint8_t mreg, VSize vsize, uint8_t out_idx[16]) noexcept {
    const uint8_t mtx       = (mreg >> 2) & 7u;
    const bool    transpose = ((mreg >> 5) & 1u) != 0;
    const int     n         = static_cast<int>(vsize);
    const uint8_t base_col  = mreg & 3u;
    const uint8_t base_row  = (n == 2) ? static_cast<uint8_t>((mreg >> 5) & 2u)
                            : (n == 3) ? static_cast<uint8_t>((mreg >> 6) & 1u)
                            : 0u;

    for (int col = 0; col < n; ++col) {
        const uint8_t c = static_cast<uint8_t>((base_col + col) & 3u);
        for (int row = 0; row < n; ++row) {
            const uint8_t r = static_cast<uint8_t>((base_row + row) & 3u);
            if (!transpose) {
                out_idx[col * n + row] = static_cast<uint8_t>(mtx * 16u + c * 4u + r);
            } else {
                out_idx[col * n + row] = static_cast<uint8_t>(mtx * 16u + r * 4u + c);
            }
        }
    }
}

void vnop(CpuContext& /*ctx*/) noexcept {}

void lv_s(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_S, idx);
    ctx.vfpu[idx[0]] = mem.read_f32(addr & ~3u);
}

void sv_s(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_S, idx);
    mem.write_f32(addr & ~3u, ctx.vfpu[idx[0]]);
}

void lv_q_slow(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_Q, idx);
    const uint32_t aligned = addr & ~0xFu;
    for (int i = 0; i < 4; ++i) {
        ctx.vfpu[idx[i]] = mem.read_f32(aligned + static_cast<uint32_t>(i * 4));
    }
}

void sv_q_slow(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_Q, idx);
    const uint32_t aligned = addr & ~0xFu;
    for (int i = 0; i < 4; ++i) {
        mem.write_f32(aligned + static_cast<uint32_t>(i * 4), ctx.vfpu[idx[i]]);
    }
}

void ulv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_Q, idx);
    for (int i = 0; i < 4; ++i) {
        ctx.vfpu[idx[i]] = mem.read_f32(addr + static_cast<uint32_t>(i * 4));
    }
}

void usv_q(CpuContext& ctx, GuestMemory& mem, uint8_t vt, uint32_t addr) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_Q, idx);
    for (int i = 0; i < 4; ++i) {
        mem.write_f32(addr + static_cast<uint32_t>(i * 4), ctx.vfpu[idx[i]]);
    }
}

void mtvc(CpuContext& ctx, uint32_t rt_val, uint8_t vfpu_creg) noexcept {
    if (vfpu_creg < 16u) {
        ctx.vfpu_ctrl[vfpu_creg] = rt_val;
    }
}

uint32_t mfvc(CpuContext& ctx, uint8_t vfpu_creg) noexcept {
    return (vfpu_creg < 16u) ? ctx.vfpu_ctrl[vfpu_creg] : 0u;
}

void vmov_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    write_dst_prefixed(ctx, vd, sz, s);
    reset_prefixes(ctx);
}

void vzero_slow(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    const float z[4]{0.0f, 0.0f, 0.0f, 0.0f};
    write_dst_prefixed(ctx, vd, sz, z);
    reset_prefixes(ctx);
}

void vone(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    const float o[4]{1.0f, 1.0f, 1.0f, 1.0f};
    write_dst_prefixed(ctx, vd, sz, o);
    reset_prefixes(ctx);
}

void vidt(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    float v[4]{0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t lane = vd & 3u;
    if (lane < static_cast<uint8_t>(sz)) {
        v[lane] = 1.0f;
    }
    write_dst_prefixed(ctx, vd, sz, v);
    reset_prefixes(ctx);
}

void vmidt(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    uint8_t midx[16]{};
    get_matrix_indices(vd, sz, midx);
    const int n = static_cast<int>(sz);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            ctx.vfpu[midx[col * n + row]] = (col == row) ? 1.0f : 0.0f;
        }
    }
    reset_prefixes(ctx);
}

void vcst(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t cst_idx) noexcept {
    float c = 0.0f;
    switch (cst_idx & 0x1Fu) {
        case 1:  c = std::numeric_limits<float>::max(); break;
        case 2:  c = 1.4142135623730951f; break;   // sqrt(2)
        case 3:  c = 0.7071067811865475f; break;   // sqrt(0.5)
        case 4:  c = 1.1283791670955126f; break;   // 2/sqrt(pi)
        case 5:  c = 0.6366197723675814f; break;   // 2/pi
        case 6:  c = 0.3183098861837907f; break;   // 1/pi
        case 7:  c = 0.7853981633974483f; break;   // pi/4
        case 8:  c = 1.5707963267948966f; break;   // pi/2
        case 9:  c = 3.1415926535897932f; break;   // pi
        case 10: c = 2.7182818284590452f; break;   // e
        case 11: c = 1.4426950408889634f; break;   // log2(e)
        case 12: c = 0.4342944819032518f; break;   // log10(e)
        case 13: c = 0.6931471805599453f; break;   // ln(2)
        case 14: c = 2.3025850929940457f; break;   // ln(10)
        case 15: c = 6.2831853071795865f; break;   // 2*pi
        case 16: c = 0.5235987755982989f; break;   // pi/6
        case 17: c = 0.3010299956639812f; break;   // log10(2)
        case 18: c = 3.3219280948873623f; break;   // log2(10)
        case 19: c = 0.8660254037844386f; break;   // sqrt(3)/2
        default: c = 0.0f; break;
    }
    const float vals[4]{c, c, c, c};
    write_dst_prefixed(ctx, vd, sz, vals);
    reset_prefixes(ctx);
}

void vfim(CpuContext& ctx, uint8_t vt, uint16_t half_imm) noexcept {
    const float f = half_to_float(half_imm);
    uint8_t idx[4]{};
    get_vec_indices_impl(vt, V_S, idx);
    ctx.vfpu[idx[0]] = f;
    reset_prefixes(ctx);
}

void vadd_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = s[i] + t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vsub_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = s[i] - t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vmul_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = s[i] * t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vdiv(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = s[i] / t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vscl_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, V_S, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = s[i] * t[0];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vdot_slow(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    float acc = 0.0f;
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        acc += s[i] * t[i];
    }
    const float d[4]{acc, 0.0f, 0.0f, 0.0f};
    write_dst_prefixed(ctx, vd, V_S, d);
    reset_prefixes(ctx);
}

void vneg(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = -s[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vocp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = 1.0f - s[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vmin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = (s[i] < t[i]) ? s[i] : t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vmax(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = (s[i] > t[i]) ? s[i] : t[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vsrt1(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, V_Q, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    const float d[4]{std::min(s[0], s[1]), std::max(s[0], s[1]), std::min(s[2], s[3]), std::max(s[2], s[3])};
    write_dst_prefixed(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vsrt2(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, V_Q, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    const float d[4]{std::min(s[0], s[3]), std::min(s[1], s[2]), std::max(s[1], s[2]), std::max(s[0], s[3])};
    write_dst_prefixed(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vsrt3(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, V_Q, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    const float d[4]{std::max(s[0], s[1]), std::min(s[0], s[1]), std::max(s[2], s[3]), std::min(s[2], s[3])};
    write_dst_prefixed(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vsrt4(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, V_Q, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    const float d[4]{std::max(s[0], s[3]), std::max(s[1], s[2]), std::min(s[1], s[2]), std::min(s[0], s[3])};
    write_dst_prefixed(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vsqrt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = std::sqrt(s[i]);
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vrsq(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = 1.0f / std::sqrt(s[i]);
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vrcp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = 1.0f / s[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vnrcp(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = -1.0f / s[i];
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vcos(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        d[i] = std::cos(s[i] * kHalfPi);
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vsin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        d[i] = std::sin(s[i] * kHalfPi);
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vasin(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        d[i] = std::asin(s[i]) / kHalfPi;
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vlog2(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = std::log2(s[i]);
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vexp2(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    for (int i = 0; i < static_cast<int>(sz); ++i) d[i] = std::exp2(s[i]);
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vqmul(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{};
    read_src_raw(ctx, vs, V_Q, s);
    read_src_raw(ctx, vt, V_Q, t);
    const float d[4]{
        s[3] * t[0] + s[0] * t[3] + s[1] * t[2] - s[2] * t[1],
        s[3] * t[1] - s[0] * t[2] + s[1] * t[3] + s[2] * t[0],
        s[3] * t[2] + s[0] * t[1] - s[1] * t[0] + s[2] * t[3],
        s[3] * t[3] - s[0] * t[0] - s[1] * t[1] - s[2] * t[2]
    };
    write_dst_raw(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vcrsp(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{};
    read_src_raw(ctx, vs, V_T, s);
    read_src_raw(ctx, vt, V_T, t);
    const float d[4]{
        s[1] * t[2] - s[2] * t[1],
        s[2] * t[0] - s[0] * t[2],
        s[0] * t[1] - s[1] * t[0],
        0.0f
    };
    write_dst_raw(ctx, vd, V_T, d);
    reset_prefixes(ctx);
}

void vtfm2(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 2, vd, vs, vt, false); }
void vtfm3(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 3, vd, vs, vt, false); }
void vtfm4(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 4, vd, vs, vt, false); }
void vhtfm2(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 2, vd, vs, vt, true); }
void vhtfm3(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 3, vd, vs, vt, true); }
void vhtfm4(CpuContext& ctx, uint8_t vd, uint8_t vs, uint8_t vt) noexcept { vtfm_impl(ctx, 4, vd, vs, vt, true); }

void vmmul(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    if (sz == V_Q && ((vd | vs | vt) & 3u) == 0u) {
        // Same sums in the same order as below, with the 4x4 index tables folded away.
        // Bit 5 selects row/column storage; `vs` is read with it inverted (see quirk below).
        const float*   sm = &ctx.vfpu[((vs >> 2) & 7u) * 16u];
        const float*   tm = &ctx.vfpu[((vt >> 2) & 7u) * 16u];
        const uint32_t sk = (vs & 0x20u) ? 4u : 1u, sr = (vs & 0x20u) ? 1u : 4u;
        const uint32_t tc = (vt & 0x20u) ? 1u : 4u, tk = (vt & 0x20u) ? 4u : 1u;
        float          r[16];
        for (uint32_t col = 0; col < 4u; ++col) {
            for (uint32_t row = 0; row < 4u; ++row) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < 4u; ++k) acc += sm[k * sk + row * sr] * tm[col * tc + k * tk];
                r[col * 4u + row] = acc;
            }
        }
        float* dm = &ctx.vfpu[((vd >> 2) & 7u) * 16u];
        for (uint32_t col = 0; col < 4u; ++col) {
            for (uint32_t row = 0; row < 4u; ++row) dm[(vd & 0x20u) ? row * 4u + col : col * 4u + row] = r[col * 4u + row];
        }
        reset_prefixes(ctx);
        return;
    }
    // PSP Allegrex VFPU hardware quirk: vmmul reads `vs` with its transpose bit inverted.
    uint8_t midx_s[16]{}, midx_t[16]{}, midx_d[16]{};
    get_matrix_indices(static_cast<uint8_t>(vs ^ 0x20u), sz, midx_s);
    get_matrix_indices(vt, sz, midx_t);
    get_matrix_indices(vd, sz, midx_d);

    const int n = static_cast<int>(sz);
    float out[16]{};
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            float acc = 0.0f;
            for (int k = 0; k < n; ++k) {
                acc += ctx.vfpu[midx_s[k * n + row]] * ctx.vfpu[midx_t[col * n + k]];
            }
            out[col * n + row] = acc;
        }
    }
    for (int i = 0; i < n * n; ++i) {
        ctx.vfpu[midx_d[i]] = out[i];
    }
    reset_prefixes(ctx);
}

void vcmp(CpuContext& ctx, VSize sz, uint8_t cond, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);

    uint32_t cc = ctx.vfpu_ctrl[VFPU_CTRL_CC] & ~0x3Fu;
    uint32_t any_bit = 0u;
    uint32_t all_bit = 1u;
    const int n = static_cast<int>(sz);

    for (int i = 0; i < n; ++i) {
        bool bit = false;
        const float a = s[i];
        const float b = t[i];
        switch (cond & 0xFu) {
            case 0:  bit = false; break;                                   // FL
            case 1:  bit = (a == b); break;                                // EQ
            case 2:  bit = (a < b); break;                                 // LT
            case 3:  bit = (a <= b); break;                                // LE
            case 4:  bit = true; break;                                    // TR
            case 5:  bit = (a != b); break;                                // NE
            case 6:  bit = (a >= b); break;                                // GE
            case 7:  bit = (a > b); break;                                 // GT
            case 8:  bit = (a == 0.0f); break;                             // EZ
            case 9:  bit = std::isnan(a); break;                           // EN
            case 10: bit = std::isinf(a); break;                           // EI
            case 11: bit = (std::isnan(a) || std::isinf(a)); break;        // ES
            case 12: bit = (a != 0.0f); break;                             // NZ
            case 13: bit = !std::isnan(a); break;                          // NN
            case 14: bit = !std::isinf(a); break;                          // NI
            case 15: bit = !(std::isnan(a) || std::isinf(a)); break;       // NS
            default: break;
        }
        if (bit) {
            cc |= (1u << i);
            any_bit = 1u;
        } else {
            all_bit = 0u;
        }
    }
    if (any_bit) cc |= (1u << 4);
    if (all_bit) cc |= (1u << 5);
    ctx.vfpu_ctrl[VFPU_CTRL_CC] = cc;
    reset_prefixes(ctx);
}

void vslt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        d[i] = (s[i] < t[i]) ? 1.0f : 0.0f;
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vsge(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t vt) noexcept {
    float s[4]{}, t[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    read_src_prefixed(ctx, vt, sz, ctx.vfpu_ctrl[VFPU_CTRL_TPREFIX], t);
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        d[i] = (s[i] >= t[i]) ? 1.0f : 0.0f;
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

namespace {
template <uint32_t MatchVal>
void vcmov_impl(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t imm3) noexcept {
    float s[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    uint8_t idx[4]{};
    get_vec_indices_impl(vd, sz, idx);
    const uint32_t cc   = ctx.vfpu_ctrl[VFPU_CTRL_CC];
    const uint32_t dpfx = ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX];
    const uint8_t  cond = imm3 & 7u;
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        bool take = false;
        if (cond < 6u) {
            take = ((cc >> cond) & 1u) == MatchVal;
        } else if (cond == 6u) {
            take = ((cc >> i) & 1u) == MatchVal;
        } else {
            take = (MatchVal == 1u);
        }
        if (!take) continue;
        if (((dpfx >> (8 + i)) & 1u) != 0) continue;
        float v = s[i];
        const uint32_t sat = (dpfx >> (i * 2)) & 3u;
        if (sat == 1u) v = std::clamp(v, 0.0f, 1.0f);
        else if (sat == 3u) v = std::clamp(v, -1.0f, 1.0f);
        ctx.vfpu[idx[i]] = v;
    }
    reset_prefixes(ctx);
}
} // namespace

void vcmovt(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t imm3) noexcept {
    vcmov_impl<1u>(ctx, sz, vd, vs, imm3);
}

void vcmovf(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t imm3) noexcept {
    vcmov_impl<0u>(ctx, sz, vd, vs, imm3);
}

bool bvf(const CpuContext& ctx, uint8_t imm3) noexcept {
    return !ctx.vfpu_cc(imm3);
}

bool bvt(const CpuContext& ctx, uint8_t imm3) noexcept {
    return ctx.vfpu_cc(imm3);
}

bool bvfl(const CpuContext& ctx, uint8_t imm3) noexcept {
    return !ctx.vfpu_cc(imm3);
}

bool bvtl(const CpuContext& ctx, uint8_t imm3) noexcept {
    return ctx.vfpu_cc(imm3);
}

namespace {
template <int Mode>
void vf2i_impl(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept {
    float s[4]{}, d[4]{};
    read_src_prefixed(ctx, vs, sz, ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX], s);
    const float mult = pow2f(static_cast<int>(scale & 31u));
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        const double scaled = static_cast<double>(s[i]) * static_cast<double>(mult);
        int32_t iv = 0;
        if (std::isnan(scaled)) {
            iv = 0x7FFFFFFF;
        } else if (scaled >= 2147483647.0) {
            iv = 0x7FFFFFFF;
        } else if (scaled <= -2147483648.0) {
            iv = static_cast<int32_t>(0x80000000u);
        } else {
            // In range, so the cast truncates; floor and ceil are one step away from it at most.
            if constexpr (Mode == 2) {
                iv = static_cast<int32_t>(std::nearbyint(scaled));
            } else {
                iv = static_cast<int32_t>(scaled);
                if constexpr (Mode == 0) iv -= (static_cast<double>(iv) > scaled) ? 1 : 0;
                else if constexpr (Mode == 3) iv += (static_cast<double>(iv) < scaled) ? 1 : 0;
            }
        }
        d[i] = u2f(static_cast<uint32_t>(iv));
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}
} // namespace

void vf2id(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept { vf2i_impl<0>(ctx, sz, vd, vs, scale); }
void vf2iz(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept { vf2i_impl<1>(ctx, sz, vd, vs, scale); }
void vf2in(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept { vf2i_impl<2>(ctx, sz, vd, vs, scale); }
void vf2iu(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept { vf2i_impl<3>(ctx, sz, vd, vs, scale); }

void vi2f(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs, uint8_t scale) noexcept {
    uint8_t idx[4]{};
    get_vec_indices_impl(vs, sz, idx);
    uint32_t raw[4]{};
    const int n = static_cast<int>(sz);
    for (int i = 0; i < n; ++i) {
        raw[i] = f2u(ctx.vfpu[idx[i]]);
    }
    const uint32_t pfx = ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX];
    const float mult = pow2f(-static_cast<int>(scale & 31u));
    float d[4]{};
    for (int i = 0; i < n; ++i) {
        const uint32_t swz = (pfx >> (i * 2)) & 3u;
        const bool is_abs  = ((pfx >> (8 + i)) & 1u) != 0;
        const bool is_cst  = ((pfx >> (12 + i)) & 1u) != 0;
        const bool is_neg  = ((pfx >> (16 + i)) & 1u) != 0;

        uint32_t bits = 0u;
        if (is_cst) {
            bits = f2u(pfx_const_value((static_cast<uint32_t>(is_abs) << 2) | swz));
        } else {
            bits = raw[swz < static_cast<uint32_t>(n) ? swz : 0u];
            if (is_abs) {
                bits &= 0x7FFFFFFFu;
            }
        }
        if (is_neg) {
            bits ^= 0x80000000u;
        }

        const int32_t iv = static_cast<int32_t>(bits);
        d[i] = static_cast<float>(iv) * mult;
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vc2i(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_raw(ctx, vs, V_S, s);
    const uint32_t raw = f2u(s[0]);
    const float d[4]{
        u2f(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw & 0xFFu)) << 24)),
        u2f(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>((raw >> 8) & 0xFFu)) << 24)),
        u2f(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>((raw >> 16) & 0xFFu)) << 24)),
        u2f(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>((raw >> 24) & 0xFFu)) << 24))
    };
    write_dst_prefixed(ctx, vd, V_Q, d);
    reset_prefixes(ctx);
}

void vs2i(CpuContext& ctx, VSize sz, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    // PSP Allegrex vs2i encodes the source vector size: .s (V_S -> V_P) or .p (V_P -> V_Q).
    const VSize in_sz  = (sz == V_P) ? V_P : V_S;
    const VSize out_sz = (sz == V_P) ? V_Q : V_P;
    read_src_raw(ctx, vs, in_sz, s);
    float d[4]{};
    const int in_n = static_cast<int>(in_sz);
    for (int i = 0; i < in_n; ++i) {
        const uint32_t raw = f2u(s[i]);
        d[i * 2 + 0] = u2f((raw & 0xFFFFu) << 16);
        d[i * 2 + 1] = u2f(raw & 0xFFFF0000u);
    }
    write_dst_prefixed(ctx, vd, out_sz, d);
    reset_prefixes(ctx);
}

void vi2uc(CpuContext& ctx, uint8_t vd, uint8_t vs) noexcept {
    float s[4]{};
    read_src_raw(ctx, vs, V_Q, s);
    uint32_t packed = 0;
    for (int i = 0; i < 4; ++i) {
        const int32_t v = static_cast<int32_t>(f2u(s[i]));
        const uint32_t uc = (v < 0) ? 0u : static_cast<uint32_t>(v >> 23) & 0xFFu;
        packed |= (uc << (i * 8));
    }
    const float d[4]{u2f(packed), 0.0f, 0.0f, 0.0f};
    write_dst_prefixed(ctx, vd, V_S, d);
    reset_prefixes(ctx);
}

void vrnds(CpuContext& ctx, uint8_t vs) noexcept {
    float s[4]{};
    read_src_raw(ctx, vs, V_S, s);
    const uint32_t seed = f2u(s[0]);
    ctx.vfpu_ctrl[VFPU_CTRL_RCX0] = seed ? seed : 0x3F800001u;
    reset_prefixes(ctx);
}

void vrndf1(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    float d[4]{};
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        const uint32_t r = rcx_next(ctx);
        d[i] = u2f(0x3F800000u | (r & 0x007FFFFFu)); // [1.0, 2.0)
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

void vrndf2(CpuContext& ctx, VSize sz, uint8_t vd) noexcept {
    float d[4]{};
    for (int i = 0; i < static_cast<int>(sz); ++i) {
        const uint32_t r = rcx_next(ctx);
        d[i] = u2f(0x40000000u | (r & 0x007FFFFFu)); // [2.0, 4.0)
    }
    write_dst_prefixed(ctx, vd, sz, d);
    reset_prefixes(ctx);
}

} // namespace psp_hle::vfpu
