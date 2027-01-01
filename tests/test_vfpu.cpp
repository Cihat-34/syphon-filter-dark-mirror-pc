#include "psp_hle/cpu_context.hpp"
#include "psp_hle/vfpu_ops.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace psp_hle;

#define SF_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

namespace {

bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_allegrex_helpers() {
    using namespace psp_hle::allegrex;
    SF_CHECK(rotr(0x12345678u, 8u) == 0x78123456u);
    SF_CHECK(wsbh(0x12345678u) == 0x34127856u);
    SF_CHECK(wsbw(0x12345678u) == 0x78563412u);
    SF_CHECK(bitrev(0x80000001u) == 0x80000001u);
    SF_CHECK(bitrev(0x12340000u) == 0x00002C48u);
    SF_CHECK(clz(0x00010000u) == 15u);
    SF_CHECK(clo(0xFFF00000u) == 12u);
    SF_CHECK(ext(0xABCD1234u, 8u, 8u) == 0x12u);
    SF_CHECK(ins(0xABCD0034u, 0xEFu, 8u, 8u) == 0xABCDEF34u);
    SF_CHECK(min_s32(-5, 3) == -5);
    SF_CHECK(max_s32(-5, 3) == 3);
    SF_CHECK(seb(0x80u) == 0xFFFFFF80u);
    SF_CHECK(seh(0x8000u) == 0xFFFF8000u);
}

void test_vfpu_memory_and_arith() {
    CpuContext ctx;
    GuestMemory mem;

    // C000 (vreg=0x00) and C010 (vreg=0x04)
    mem.write_f32(0x08800000u, 1.0f);
    mem.write_f32(0x08800004u, 2.0f);
    mem.write_f32(0x08800008u, 3.0f);
    mem.write_f32(0x0880000Cu, 4.0f);

    vfpu::lv_q(ctx, mem, 0x00u, 0x08800000u);
    SF_CHECK(approx(ctx.vfpu[0], 1.0f));
    SF_CHECK(approx(ctx.vfpu[3], 4.0f));

    vfpu::mtv(ctx, std::bit_cast<uint32_t>(5.0f), 0x01u); // S010 = vfpu[4]
    SF_CHECK(std::bit_cast<float>(vfpu::mfv(ctx, 0x01u)) == 5.0f);

    // vpfxs: negate x, abs y, const 2.0 in z, w->w
    // swz = (0 | (1<<2) | (0<<4) | (3<<6)) = 0xC4, abs = (1<<9), cst = (1<<14) (code=2->2.0), neg = (1<<16)
    const uint32_t pfx_s = 0x00010000u | (1u << 14) | (1u << 9) | (2u << 4) | 0xC4u;
    vfpu::vpfxs(ctx, pfx_s);
    // vpfxd: sat[0]=1 [0,1], mask[3]=1
    vfpu::vpfxd(ctx, (1u << 11) | 1u);

    ctx.vfpu[4] = 10.0f; ctx.vfpu[5] = 20.0f; ctx.vfpu[6] = 30.0f; ctx.vfpu[7] = 40.0f;
    ctx.vfpu[8] = 99.0f; ctx.vfpu[9] = 99.0f; ctx.vfpu[10] = 99.0f; ctx.vfpu[11] = 77.0f;
    vfpu::vadd(ctx, vfpu::V_Q, 0x02u, 0x00u, 0x01u); // C020 = C000 + C010
    // lane0: (-1.0 + 10.0) = 9.0 -> sat[0,1] = 1.0
    // lane1: (|2.0| + 20.0) = 22.0
    // lane2: (2.0 + 30.0) = 32.0
    // lane3: masked -> stays 77.0
    SF_CHECK(approx(ctx.vfpu[8], 1.0f));
    SF_CHECK(approx(ctx.vfpu[9], 22.0f));
    SF_CHECK(approx(ctx.vfpu[10], 32.0f));
    SF_CHECK(approx(ctx.vfpu[11], 77.0f));
    SF_CHECK(ctx.vfpu_ctrl[VFPU_CTRL_SPREFIX] == VFPU_PFX_IDENTITY);
    SF_CHECK(ctx.vfpu_ctrl[VFPU_CTRL_DPREFIX] == 0u);

    vfpu::sv_q(ctx, mem, 0x02u, 0x08800010u);
    SF_CHECK(approx(mem.read_f32(0x08800010u), 1.0f));
    SF_CHECK(approx(mem.read_f32(0x0880001Cu), 77.0f));

    // vdot & vscl & vcrsp
    vfpu::vdot(ctx, vfpu::V_T, 0x04u, 0x00u, 0x00u); // S100 (vfpu[16]) = 1+4+9 = 14
    SF_CHECK(approx(ctx.vfpu[16], 14.0f));
    vfpu::vscl(ctx, vfpu::V_Q, 0x03u, 0x00u, 0x01u); // C030 = C000 * S010 (10.0)
    SF_CHECK(approx(ctx.vfpu[12], 10.0f) && approx(ctx.vfpu[15], 40.0f));

    // vtfm4 & vmidt & vmmul
    vfpu::vmidt(ctx, vfpu::V_Q, 0x04u); // M100 = identity
    vfpu::vtfm4(ctx, 0x03u, 0x04u, 0x00u); // C030 = M100 * C000
    SF_CHECK(approx(ctx.vfpu[12], 1.0f) && approx(ctx.vfpu[15], 4.0f));

    vfpu::vmmul(ctx, vfpu::V_Q, 0x08u, 0x04u, 0x04u);
    SF_CHECK(approx(ctx.vfpu[32], 1.0f) && approx(ctx.vfpu[37], 1.0f));

    // vmmul hardware quirk: vs transpose bit is inverted (e.g. vmmul.q E000, M100, E200)
    // Load row-major A into M100 (C100..C130) with translation [10, 20, 30] in row 3
    for (int i = 0; i < 16; ++i) ctx.vfpu[16 + i] = 0.0f;
    ctx.vfpu[16] = 2.0f; ctx.vfpu[21] = 3.0f; ctx.vfpu[26] = -1.0f; ctx.vfpu[31] = 1.0f;
    ctx.vfpu[28] = 10.0f; ctx.vfpu[29] = 20.0f; ctx.vfpu[30] = 30.0f;
    // Load row-major B = Identity into M200 (C200..C230)
    vfpu::vmidt(ctx, vfpu::V_Q, 0x08u);
    // vmmul.q E000 (32), M100 (4), E200 (40) -> C000..C030 should equal A * B = A
    vfpu::vmmul(ctx, vfpu::V_Q, 32u, 4u, 40u);
    SF_CHECK(approx(ctx.vfpu[0], 2.0f) && approx(ctx.vfpu[5], 3.0f) && approx(ctx.vfpu[10], -1.0f));
    SF_CHECK(approx(ctx.vfpu[12], 10.0f) && approx(ctx.vfpu[13], 20.0f) && approx(ctx.vfpu[14], 30.0f));
    SF_CHECK(approx(ctx.vfpu[3], 0.0f) && approx(ctx.vfpu[7], 0.0f) && approx(ctx.vfpu[11], 0.0f) && approx(ctx.vfpu[15], 1.0f));

    // trig (half-circle units: 1.0 == pi/2)
    vfpu::vone(ctx, vfpu::V_S, 0x00u);
    vfpu::vsin(ctx, vfpu::V_S, 0x01u, 0x00u);
    vfpu::vcos(ctx, vfpu::V_S, 0x02u, 0x00u);
    SF_CHECK(approx(ctx.vfpu[4], 1.0f));
    SF_CHECK(approx(ctx.vfpu[8], 0.0f));
    vfpu::vasin(ctx, vfpu::V_S, 0x03u, 0x01u);
    SF_CHECK(approx(ctx.vfpu[12], 1.0f));

    // vcmp / bvt / bvf / vcmovt
    vfpu::vzero(ctx, vfpu::V_S, 0x00u);
    vfpu::vone(ctx, vfpu::V_S, 0x01u);
    vfpu::vcmp(ctx, vfpu::V_S, 2u /*LT*/, 0x00u, 0x01u);
    SF_CHECK(vfpu::bvt(ctx, 0u));
    SF_CHECK(!vfpu::bvf(ctx, 0u));
    vfpu::vcmovt(ctx, vfpu::V_S, 0x00u, 0x01u, 0u);
    SF_CHECK(approx(ctx.vfpu[0], 1.0f));

    // Conversions & random & sort
    vfpu::vfim(ctx, 0x00u, 0x3C00u); // half 1.0f
    SF_CHECK(approx(ctx.vfpu[0], 1.0f));
    vfpu::vf2iz(ctx, vfpu::V_S, 0x01u, 0x00u, 2u); // 1.0 * 4 = 4
    SF_CHECK(vfpu::mfv(ctx, 0x01u) == 4u);
    vfpu::vi2f(ctx, vfpu::V_S, 0x02u, 0x01u, 1u); // 4 / 2 = 2.0
    SF_CHECK(approx(ctx.vfpu[8], 2.0f));

    // vs2i.s: V_S (S400 = vreg 16u, vfpu[64]) -> V_P (vfpu[64..65]); preserve vfpu[66..67]
    const uint32_t packed_s = (static_cast<uint32_t>(static_cast<uint16_t>(int16_t{256})) << 16) |
                              static_cast<uint32_t>(static_cast<uint16_t>(int16_t{-100}));
    vfpu::mtv(ctx, packed_s, 16u); // S400
    vfpu::mtv(ctx, 0x11112222u, 80u); // S402 (vfpu[66])
    vfpu::mtv(ctx, 0x33334444u, 112u); // S403 (vfpu[67])
    vfpu::vs2i(ctx, vfpu::V_S, 16u, 16u);
    SF_CHECK(vfpu::mfv(ctx, 16u) == 0xFF9C0000u);
    SF_CHECK(vfpu::mfv(ctx, 48u) == 0x01000000u);
    SF_CHECK(vfpu::mfv(ctx, 80u) == 0x11112222u);
    SF_CHECK(vfpu::mfv(ctx, 112u) == 0x33334444u);

    // vs2i.p + vpfxs(0xF9) + vi2f(..., 23) + vmov(1.0f -> S403) mirroring fn_08c1ba90 hitbox decode
    ctx.vfpu[66] = 5.0f;
    ctx.vfpu[67] = 1.0f;
    const uint32_t w0 = (static_cast<uint32_t>(static_cast<uint16_t>(int16_t{-96})) << 16) | 0x1234u;
    const uint32_t w1 = (static_cast<uint32_t>(static_cast<uint16_t>(int16_t{-64})) << 16) |
                        static_cast<uint32_t>(static_cast<uint16_t>(int16_t{192}));
    vfpu::mtv(ctx, w0, 16u); // S400
    vfpu::mtv(ctx, w1, 48u); // S401
    vfpu::vs2i(ctx, vfpu::V_P, 16u, 16u);
    vfpu::vpfxs(ctx, 0x000000F9u);
    vfpu::vi2f(ctx, vfpu::V_Q, 16u, 16u, 23u);
    vfpu::vpfxs(ctx, 0x000010E5u);
    vfpu::vmov(ctx, vfpu::V_S, 112u, 112u);
    SF_CHECK(approx(ctx.vfpu[64], -96.0f / 128.0f));
    SF_CHECK(approx(ctx.vfpu[65], 192.0f / 128.0f));
    SF_CHECK(approx(ctx.vfpu[66], -64.0f / 128.0f));
    SF_CHECK(approx(ctx.vfpu[67], 1.0f));

    // vc2i + vi2f(..., 31)
    const uint32_t packed_c = (0x7Fu << 24) | (0xC0u << 16) | (0x40u << 8) | 0x80u;
    vfpu::mtv(ctx, packed_c, 18u); // S420 (vfpu[72])
    vfpu::vc2i(ctx, 18u, 18u);
    vfpu::vi2f(ctx, vfpu::V_Q, 18u, 18u, 31u);
    SF_CHECK(approx(ctx.vfpu[72], -1.0f));
    SF_CHECK(approx(ctx.vfpu[73], 0.5f));
    SF_CHECK(approx(ctx.vfpu[74], -0.5f));
    SF_CHECK(approx(ctx.vfpu[75], 127.0f / 128.0f));

    vfpu::vrnds(ctx, 0x01u);
    vfpu::vrndf1(ctx, vfpu::V_S, 0x00u);
    SF_CHECK(ctx.vfpu[0] >= 1.0f && ctx.vfpu[0] < 2.0f);
    vfpu::vrndf2(ctx, vfpu::V_S, 0x00u);
    SF_CHECK(ctx.vfpu[0] >= 2.0f && ctx.vfpu[0] < 4.0f);

    ctx.vfpu[0] = 4.0f; ctx.vfpu[1] = 1.0f; ctx.vfpu[2] = 3.0f; ctx.vfpu[3] = 2.0f;
    vfpu::vsrt1(ctx, 0x04u, 0x00u);
    SF_CHECK(approx(ctx.vfpu[16], 1.0f) && approx(ctx.vfpu[17], 4.0f) &&
           approx(ctx.vfpu[18], 2.0f) && approx(ctx.vfpu[19], 3.0f));
}

} // namespace

int main() {
    test_allegrex_helpers();
    test_vfpu_memory_and_arith();
    std::printf("[test_vfpu] PASS\n");
    return 0;
}
