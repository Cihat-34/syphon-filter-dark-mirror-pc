#include "psp_hle/ge_hle.hpp"

#include "psp_gfx/button_prompts.hpp"
#include "psp_gfx/texture_mods.hpp"
#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/display_hle.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/recomp_abi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#define PSP_GE_X86 1
#else
#define PSP_GE_X86 0
#endif

namespace psp_hle {
namespace {

constexpr int32_t SCE_GE_LIST_COMPLETED = 0;
constexpr int32_t SCE_GE_LIST_QUEUED    = 1;
constexpr int32_t SCE_GE_LIST_DRAWING   = 2;
constexpr int32_t SCE_GE_LIST_STALLING  = 3;
[[maybe_unused]] constexpr int32_t SCE_GE_LIST_PAUSED = 4;

constexpr int32_t SCE_KERNEL_ERROR_INVALID_ID = static_cast<int32_t>(0x800201A0u);
constexpr int32_t SCE_KERNEL_ERROR_INVALID_INDEX = static_cast<int32_t>(0x800201A2u);

enum GeCmd : uint8_t {
    GE_CMD_NOP               = 0x00,
    GE_CMD_VADDR             = 0x01,
    GE_CMD_IADDR             = 0x02,
    GE_CMD_PRIM              = 0x04,
    GE_CMD_BEZIER            = 0x05,
    GE_CMD_SPLINE            = 0x06,
    GE_CMD_BBOX              = 0x07,
    GE_CMD_JUMP              = 0x08,
    GE_CMD_BJUMP             = 0x09,
    GE_CMD_CALL              = 0x0A,
    GE_CMD_RET               = 0x0B,
    GE_CMD_END               = 0x0C,
    GE_CMD_SIGNAL            = 0x0E,
    GE_CMD_FINISH            = 0x0F,
    GE_CMD_BASE              = 0x10,
    GE_CMD_VERTEXTYPE        = 0x12,
    GE_CMD_OFFSETADDR        = 0x13,
    GE_CMD_ORIGINADDR        = 0x14,
    GE_CMD_REGION1           = 0x15,
    GE_CMD_REGION2           = 0x16,
    GE_CMD_LTE               = 0x17,
    GE_CMD_LTE0              = 0x18,
    GE_CMD_LTE1              = 0x19,
    GE_CMD_LTE2              = 0x1A,
    GE_CMD_LTE3              = 0x1B,
    GE_CMD_CLE               = 0x1C,
    GE_CMD_BCE               = 0x1D,
    GE_CMD_TME               = 0x1E,
    GE_CMD_FGE               = 0x1F,
    GE_CMD_DTE               = 0x20,
    GE_CMD_ABE               = 0x21,
    GE_CMD_ATE               = 0x22,
    GE_CMD_ZTE               = 0x23,
    GE_CMD_STE               = 0x24,
    GE_CMD_AAE               = 0x25,
    GE_CMD_PCE               = 0x26,
    GE_CMD_CTE               = 0x27,
    GE_CMD_LOE               = 0x28,
    GE_CMD_BONEMATRIXNUMBER  = 0x2A,
    GE_CMD_BONEMATRIXDATA    = 0x2B,
    GE_CMD_MW0               = 0x2C,
    GE_CMD_MW1               = 0x2D,
    GE_CMD_MW2               = 0x2E,
    GE_CMD_MW3               = 0x2F,
    GE_CMD_MW4               = 0x30,
    GE_CMD_MW5               = 0x31,
    GE_CMD_MW6               = 0x32,
    GE_CMD_MW7               = 0x33,
    GE_CMD_PATCHDIVISION     = 0x36,
    GE_CMD_PATCHPRIMITIVE    = 0x37,
    GE_CMD_PATCHFACING       = 0x38,
    GE_CMD_WORLDMATRIXNUMBER = 0x3A,
    GE_CMD_WORLDMATRIXDATA   = 0x3B,
    GE_CMD_VIEWMATRIXNUMBER  = 0x3C,
    GE_CMD_VIEWMATRIXDATA    = 0x3D,
    GE_CMD_PROJMATRIXNUMBER  = 0x3E,
    GE_CMD_PROJMATRIXDATA    = 0x3F,
    GE_CMD_TGENMATRIXNUMBER  = 0x40,
    GE_CMD_TGENMATRIXDATA    = 0x41,
    GE_CMD_XSCALE            = 0x42,
    GE_CMD_YSCALE            = 0x43,
    GE_CMD_ZSCALE            = 0x44,
    GE_CMD_XPOS              = 0x45,
    GE_CMD_YPOS              = 0x46,
    GE_CMD_ZPOS              = 0x47,
    GE_CMD_USCALE            = 0x48,
    GE_CMD_VSCALE            = 0x49,
    GE_CMD_UOFFSET           = 0x4A,
    GE_CMD_VOFFSET           = 0x4B,
    GE_CMD_OFFSETX           = 0x4C,
    GE_CMD_OFFSETY           = 0x4D,
    GE_CMD_SHADE             = 0x50,
    GE_CMD_REVERSENORMAL     = 0x51,
    GE_CMD_MATERIALUPDATE    = 0x53,
    GE_CMD_MATERIAL_EMISSIVE = 0x54,
    GE_CMD_MATERIAL_AMBIENT  = 0x55,
    GE_CMD_MATERIAL_DIFFUSE  = 0x56,
    GE_CMD_MATERIAL_SPECULAR = 0x57,
    GE_CMD_MATERIAL_ALPHA    = 0x58,
    GE_CMD_MATERIAL_SPEC_POW = 0x5B,
    GE_CMD_AMBIENTCOLOR      = 0x5C,
    GE_CMD_AMBIENTALPHA      = 0x5D,
    GE_CMD_LMODE             = 0x5E,
    GE_CMD_LTYPE0            = 0x5F,
    GE_CMD_LTYPE3            = 0x62,
    GE_CMD_LX0               = 0x63,
    GE_CMD_LZ3               = 0x6E,
    GE_CMD_LDX0              = 0x6F,
    GE_CMD_LDZ3              = 0x7A,
    GE_CMD_LKA0              = 0x7B,
    GE_CMD_LKC3              = 0x86,
    GE_CMD_LKS0              = 0x87,
    GE_CMD_LKS3              = 0x8A,
    GE_CMD_LKO0              = 0x8B,
    GE_CMD_LKO3              = 0x8E,
    GE_CMD_LAC0              = 0x8F,
    GE_CMD_LSC3              = 0x9A,
    GE_CMD_FFACE             = 0x9B,
    GE_CMD_FBP               = 0x9C,
    GE_CMD_FBW               = 0x9D,
    GE_CMD_ZBP               = 0x9E,
    GE_CMD_ZBW               = 0x9F,
    GE_CMD_TBP0              = 0xA0,
    GE_CMD_TBW0              = 0xA8,
    GE_CMD_CBP               = 0xB0,
    GE_CMD_CBW               = 0xB1,
    GE_CMD_XBP1              = 0xB2,
    GE_CMD_XBW1              = 0xB3,
    GE_CMD_XBP2              = 0xB4,
    GE_CMD_XBW2              = 0xB5,
    GE_CMD_TSIZE0            = 0xB8,
    GE_CMD_TMAP              = 0xC0,
    GE_CMD_TSHADE            = 0xC1,
    GE_CMD_TMODE             = 0xC2,
    GE_CMD_TPSM              = 0xC3,
    GE_CMD_CLOAD             = 0xC4,
    GE_CMD_CMODE             = 0xC5,
    GE_CMD_TFILTER           = 0xC6,
    GE_CMD_TWRAP             = 0xC7,
    GE_CMD_TLEVEL            = 0xC8,
    GE_CMD_TFUNC             = 0xC9,
    GE_CMD_TEC               = 0xCA,
    GE_CMD_TFLUSH            = 0xCB,
    GE_CMD_TSYNC             = 0xCC,
    GE_CMD_FOG1              = 0xCD,
    GE_CMD_FOG2              = 0xCE,
    GE_CMD_FOGCOLOR          = 0xCF,
    GE_CMD_PSM               = 0xD2,
    GE_CMD_CLEAR             = 0xD3,
    GE_CMD_SCISSOR1          = 0xD4,
    GE_CMD_SCISSOR2          = 0xD5,
    GE_CMD_MINZ              = 0xD6,
    GE_CMD_MAXZ              = 0xD7,
    GE_CMD_CTEST             = 0xD8,
    GE_CMD_CREF              = 0xD9,
    GE_CMD_CMSK              = 0xDA,
    GE_CMD_ATEST             = 0xDB,
    GE_CMD_STEST             = 0xDC,
    GE_CMD_SOP               = 0xDD,
    GE_CMD_ZTEST             = 0xDE,
    GE_CMD_BLEND             = 0xDF,
    GE_CMD_FIXA              = 0xE0,
    GE_CMD_FIXB              = 0xE1,
    GE_CMD_ZMSK              = 0xE7,
    GE_CMD_PMSKC             = 0xE8,
    GE_CMD_PMSKA             = 0xE9,
    GE_CMD_XSTART            = 0xEA,
    GE_CMD_XPOS1             = 0xEB,
    GE_CMD_XPOS2             = 0xEC,
    GE_CMD_XSIZE             = 0xEE,
};

[[nodiscard]] inline float f24_to_f32(uint32_t arg) noexcept {
    const uint32_t bits = (arg & 0x00FFFFFFu) << 8;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

[[nodiscard]] inline uint32_t decode_5650(uint16_t c) noexcept {
    const uint32_t r = ((c & 0x1Fu) * 255u + 15u) / 31u;
    const uint32_t g = (((c >> 5) & 0x3Fu) * 255u + 31u) / 63u;
    const uint32_t b = (((c >> 11) & 0x1Fu) * 255u + 15u) / 31u;
    return 0xFF000000u | (b << 16) | (g << 8) | r;
}

[[nodiscard]] inline uint32_t decode_5551(uint16_t c) noexcept {
    const uint32_t r = ((c & 0x1Fu) * 255u + 15u) / 31u;
    const uint32_t g = (((c >> 5) & 0x1Fu) * 255u + 15u) / 31u;
    const uint32_t b = (((c >> 10) & 0x1Fu) * 255u + 15u) / 31u;
    const uint32_t a = (c & 0x8000u) ? 0xFFu : 0x00u;
    return (a << 24) | (b << 16) | (g << 8) | r;
}

[[nodiscard]] inline uint32_t decode_4444(uint16_t c) noexcept {
    const uint32_t r = (c & 0x0Fu) * 17u;
    const uint32_t g = ((c >> 4) & 0x0Fu) * 17u;
    const uint32_t b = ((c >> 8) & 0x0Fu) * 17u;
    const uint32_t a = ((c >> 12) & 0x0Fu) * 17u;
    return (a << 24) | (b << 16) | (g << 8) | r;
}

[[nodiscard]] inline uint32_t align_up(uint32_t val, uint32_t align) noexcept {
    return (val + align - 1u) & ~(align - 1u);
}

struct GeCallback {
    uint32_t signal_func = 0;
    uint32_t signal_arg  = 0;
    uint32_t finish_func = 0;
    uint32_t finish_arg  = 0;
};

struct CallStackEntry {
    uint32_t pc          = 0;
    uint32_t offset_addr = 0;
};

struct GeDisplayList {
    int32_t  id           = 0;
    uint32_t start_addr   = 0;
    uint32_t pc           = 0;
    uint32_t stall_addr   = 0;
    int32_t  cbid         = -1;
    uint32_t context_addr = 0;
    int32_t  status       = SCE_GE_LIST_QUEUED;
    bool     finish_fired = false;
    std::array<CallStackEntry, 16> call_stack{};
    uint32_t call_depth   = 0;
};

struct GeHardwareState {
    std::array<uint32_t, 256> cmd_regs{};

    uint32_t base_addr   = 0;
    uint32_t offset_addr = 0;
    uint32_t vaddr       = 0;
    uint32_t iaddr       = 0;
    uint32_t vtype       = 0;

    // Viewport & Scissor
    float   xscale   = 240.0f;
    float   yscale   = -136.0f;
    float   zscale   = 32767.5f;
    float   xpos     = 2048.0f;
    float   ypos     = 2048.0f;
    float   zpos     = 32767.5f;
    float   offset_x = 1808.0f;
    float   offset_y = 1912.0f;
    float   uscale   = 1.0f;
    float   vscale   = 1.0f;
    float   uoffset  = 0.0f;
    float   voffset  = 0.0f;
    int32_t scissor_x1 = 0;
    int32_t scissor_y1 = 0;
    int32_t scissor_x2 = 479;
    int32_t scissor_y2 = 271;

    // Matrices (PSP 4x3 stored as 12 floats, proj as 16 floats)
    std::array<float, 12 * 8> bone_mtx{};
    std::array<float, 12>     world_mtx{1,0,0, 0,1,0, 0,0,1, 0,0,0};
    std::array<float, 12>     view_mtx{1,0,0, 0,1,0, 0,0,1, 0,0,0};
    std::array<float, 16>     proj_mtx{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    std::array<float, 12>     tgen_mtx{1,0,0, 0,1,0, 0,0,1, 0,0,0};
    std::array<float, 8>      morph_weights{1,0,0,0,0,0,0,0};
    uint32_t patch_div_u   = 4;
    uint32_t patch_div_v   = 4;
    uint32_t patch_prim    = 0;
    bool     patch_facing  = false;
    uint32_t bone_mtx_idx  = 0;
    uint32_t world_mtx_idx = 0;
    uint32_t view_mtx_idx  = 0;
    uint32_t proj_mtx_idx  = 0;
    uint32_t tgen_mtx_idx  = 0;

    // Render state
    bool     tex_enable   = false;
    bool     cull_enable  = false;
    bool     cull_cw      = true;
    bool     alpha_blend  = false;
    uint32_t blend_op     = 0;
    uint32_t blend_src    = 4;
    uint32_t blend_dst    = 5;
    uint32_t blend_fix_a  = 0x00FFFFFFu;
    uint32_t blend_fix_b  = 0x00000000u;
    bool     alpha_test   = false;
    uint32_t alpha_func   = 0;
    uint8_t  alpha_ref    = 0;
    uint8_t  alpha_mask   = 0xFFu;
    bool     color_test   = false;
    uint32_t color_func   = 0;
    uint32_t color_ref    = 0;
    uint32_t color_mask   = 0x00FFFFFFu;
    uint8_t  color_write_mask = 0x0Fu;
    bool     depth_test   = false;
    bool     depth_write  = true;
    uint32_t depth_func   = 2;
    bool     stencil_test  = false;
    uint32_t stencil_func  = 1;
    uint8_t  stencil_ref   = 0;
    uint8_t  stencil_mask  = 0xFFu;
    uint8_t  stencil_write_mask = 0xFFu;
    uint32_t stencil_sfail = 0;
    uint32_t stencil_zfail = 0;
    uint32_t stencil_zpass = 0;
    float    min_z        = 0.0f;
    float    max_z        = 1.0f;
    uint32_t ambient_col  = 0xFF000000u;
    bool     fog_enable   = false;
    float    fog_end      = 0.0f;
    float    fog_dist     = 0.0f;
    uint32_t fog_color    = 0x00000000u;
    bool     lighting_enable   = false;
    bool     smooth_shade      = true;
    bool     reverse_normal    = false;
    bool     light_enable[4]{};
    uint32_t light_mode        = 0;
    uint32_t material_update   = 0;
    uint32_t material_emissive = 0;
    uint32_t material_ambient  = 0xFFFFFFFFu;
    uint32_t material_diffuse  = 0xFFFFFFFFu;
    uint32_t material_specular = 0x00000000u;
    float    material_spec_pow = 0.0f;
    struct GeLight {
        uint32_t type = 0;
        float    x = 0.0f, y = 0.0f, z = 1.0f;
        float    sx = 0.0f, sy = 0.0f, sz = -1.0f;
        float    ka = 1.0f, kb = 0.0f, kc = 0.0f;
        float    spot_exp = 0.0f;
        float    spot_cutoff = 0.0f;
        uint32_t amb = 0u, diff = 0u, spec = 0u;
    };
    std::array<GeLight, 4> lights{};

    // Clear state
    bool     clear_mode   = false;
    uint32_t clear_flags  = 0;

    // Texture state
    uint32_t tex_addr[8]{};
    uint32_t tex_bufw[8]{};
    uint32_t tex_size[8]{};
    uint32_t tex_format   = 0;
    bool     tex_swizzle  = false;
    bool     tex_clamp_u  = false;
    bool     tex_clamp_v  = false;
    bool     tex_min_linear = false;
    bool     tex_mag_linear = false;
    uint32_t tex_func     = 0;
    bool     tex_tcc      = false;
    bool     tex_color_double = false;
    uint32_t tex_env_color = 0x00FFFFFFu;
    uint32_t tmap_mode     = 0;
    uint32_t tmap_src      = 0;
    uint32_t tshade_u      = 0;
    uint32_t tshade_v      = 0;
    bool     tex_dirty     = true;

    // CLUT state
    uint32_t clut_addr    = 0;
    uint32_t clut_mode    = 0;
    std::array<uint8_t, 64 * 32> clut_raw{};
    uint32_t clut_raw_bytes = 0;
    uint64_t clut_data_hash = 0;
    std::array<uint32_t, 512> clut_cache{};
    bool     clut_dirty       = true;
    bool     clut_cache_dirty = false;
    uint32_t tflush_epoch     = 1;

    // Block transfer state
    uint32_t xbp1 = 0, xbw1 = 0, xbp2 = 0, xbw2 = 0;
    uint32_t xpos1 = 0, xpos2 = 0, xsize = 0;

    // Framebuffer state
    uint32_t fbp = 0x04000000u;
    uint32_t fbw = 512u;
    uint32_t fb_psm = 3u;
    uint32_t known_main_fbps[2]{0u, 0u};
    uint32_t known_main_fbw = 512u;
    uint32_t known_main_psm = 3u;
    std::array<uint32_t, GuestMemory::EDRAM_SIZE / 4096u> edram_page_gen{};
    bool     bbox_result = true;

    // Texture decode cache
    struct CachedTex {
        uint32_t width               = 0;
        uint32_t height              = 0;
        uint64_t content_hash        = 0;
        uint64_t raw_hash            = 0;
        uint64_t sample_hash         = 0;
        uint32_t tflush_epoch        = 0;
        uint32_t hit_streak          = 0;
        uint64_t verified_exec_epoch = 0;
        uint64_t verified_ram_epoch  = 0;
        uint64_t edram_sig           = 0;
        size_t   edram_span          = 0;
        uint64_t last_use_seq        = 0;
        uint8_t  prompt              = 0; // button picture index, 0 = ordinary texture
        uint16_t mod                 = 0; // stand-in from the mods folder, 0 = none
        std::vector<uint32_t> pixels;
    };
    uint64_t exec_epoch      = 1;
    uint64_t ram_write_epoch = 1;
    uint64_t last_gfx_frame  = UINT64_MAX;
    std::unordered_map<uint64_t, CachedTex> tex_cache;
    uint64_t tex_lru_seq     = 0;
    uint64_t last_tex_key    = 0;
    uint64_t last_tex_mru_key = 0;
    CachedTex* last_tex_mru_ptr = nullptr;
    std::vector<uint8_t> unswizzle_scratch;

    // Static/immutable heavy vertex chunk cache (for lit/skinned/morphed draws)
    struct CachedVtxChunk {
        uint32_t vaddr               = 0;
        uint32_t vtype               = 0;
        uint32_t count               = 0;
        size_t   raw_bytes           = 0;
        uint64_t vstate_hash         = 0;
        uint64_t raw_hash            = 0;
        uint64_t verified_exec_epoch = 0;
        uint64_t verified_ram_epoch  = 0;
        uint64_t skip_until_frame    = 0;
        uint32_t hit_streak          = 0;
        uint32_t miss_streak         = 0;
        bool     populated           = false;
        uint64_t last_use_seq        = 0;
        psp_gfx::GeVertexBuffer verts;
    };
    std::unordered_map<uint64_t, CachedVtxChunk> vtx_cache;
    uint64_t vtx_lru_seq = 0;

    // Sync dirty flags & GPU-resident offscreen render target tracking
    struct GpuRtEntry {
        uint32_t fbp       = 0;
        uint32_t logical_w = 0;
        uint32_t logical_h = 0;
        uint32_t psm       = 3;
        uint64_t gpu_epoch = 0;
    };
    std::unordered_map<uint32_t, GpuRtEntry> gpu_rts;
    uint32_t last_synced_rt_fbp     = UINT32_MAX;
    uint32_t last_synced_rt_w       = 0;
    uint32_t last_synced_rt_h       = 0;
    bool     mtx_dirty              = true;
    bool     state_dirty            = true;
    bool     tex_desc_dirty         = true;
    bool     last_synced_tex_enable = false;
    uint64_t last_sent_tex_key      = 0;
    uint64_t last_sent_tex_hash     = 0;
    uint32_t last_sent_tex_flags    = UINT32_MAX;
    uint32_t last_sent_tex_func     = UINT32_MAX;
    struct EdramScreenVert { float x, y, u, v; uint32_t color; };
    std::vector<EdramScreenVert> edram_sv_scratch;
};

struct GeSystemState {
    GeHardwareState hw;
    std::unordered_map<int32_t, GeCallback>    callbacks;
    std::unordered_map<int32_t, GeDisplayList> lists;
    int32_t next_cbid = 0;
    int32_t next_qid  = 1;
    uint32_t edram_addr_translation = 0;
    psp_gfx::GeVertexBuffer verts_scratch;
    psp_gfx::GeVertexBuffer flat_scratch;
    psp_gfx::GeVertexBuffer patch_out_scratch;
    std::vector<psp_gfx::GeVertex> patch_grid_scratch;
};

GeSystemState& g_ge() {
    static GeSystemState s;
    return s;
}

[[nodiscard]] bool is_ge_prof_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("SF_GFX_PROF");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

struct GeProfStats {
    uint64_t lists = 0;
    uint64_t exec_ns = 0;
    uint64_t decode_v_ns = 0;
    uint64_t decode_v_cnt = 0;
    uint64_t prep_tex_calls = 0;
    uint64_t prep_tex_miss = 0;
    uint64_t prep_tex_ns = 0;
    uint64_t edram_calls = 0;
    uint64_t edram_ns = 0;
    std::chrono::steady_clock::time_point last_tp{};
};
GeProfStats g_ge_prof{};

[[nodiscard]] uint32_t effective_addr(const GeHardwareState& hw, uint32_t arg) noexcept {
    return (hw.base_addr | (arg & 0x00FFFFFFu)) + hw.offset_addr;
}

void invoke_ge_callback(uint32_t func_vaddr, int32_t id, uint32_t arg, CpuContext& ctx, GuestMemory& mem) {
    if (func_vaddr == 0) return;
    const CpuContext saved = ctx;
    ctx.gpr[29] = saved.gpr[29] - 32u;
    ctx.gpr[4]  = static_cast<uint32_t>(id);
    ctx.gpr[5]  = arg;
    ctx.gpr[31] = 0;
    dispatch_indirect(func_vaddr, ctx, mem);
    const bool halted = ctx.halted;
    ctx = saved;
    ctx.halted = halted;
    ++g_ge().hw.exec_epoch;
    ++g_ge().hw.ram_write_epoch;
}

void matrix4x3_to_4x4(const std::array<float, 12>& src, std::array<float, 16>& dst) noexcept {
    dst[0]  = src[0];  dst[1]  = src[1];  dst[2]  = src[2];  dst[3]  = 0.0f;
    dst[4]  = src[3];  dst[5]  = src[4];  dst[6]  = src[5];  dst[7]  = 0.0f;
    dst[8]  = src[6];  dst[9]  = src[7];  dst[10] = src[8];  dst[11] = 0.0f;
    dst[12] = src[9];  dst[13] = src[10]; dst[14] = src[11]; dst[15] = 1.0f;
}

[[nodiscard]] inline uint64_t avalanche64(uint64_t h) noexcept {
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return h;
}

[[nodiscard]] inline uint64_t hash_bytes_scalar(const uint8_t* p, size_t len, uint64_t seed) noexcept {
    if (len < 32u) {
        uint64_t h = seed ^ 14695981039346656037ull;
        while (len >= 8u) {
            uint64_t v = 0;
            std::memcpy(&v, p, 8u);
            h = (h ^ v) * 1099511628211ull;
            p += 8u;
            len -= 8u;
        }
        for (size_t i = 0; i < len; ++i) {
            h = (h ^ p[i]) * 1099511628211ull;
        }
        return avalanche64(h);
    }
    uint64_t h0 = seed ^ 14695981039346656037ull;
    uint64_t h1 = seed ^ 0x9E3779B97F4A7C15ull;
    uint64_t h2 = seed ^ 0xBF58476D1CE4E5B9ull;
    uint64_t h3 = seed ^ 0x94D049BB133111EBull;
    while (len >= 32u) {
        uint64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        std::memcpy(&v0, p + 0,  8u);
        std::memcpy(&v1, p + 8,  8u);
        std::memcpy(&v2, p + 16, 8u);
        std::memcpy(&v3, p + 24, 8u);
        h0 = (h0 ^ v0) * 1099511628211ull;
        h1 = (h1 ^ v1) * 11400714819323198485ull;
        h2 = (h2 ^ v2) * 0x9E3779B185EBCA87ull;
        h3 = (h3 ^ v3) * 0xC2B2AE3D27D4EB4Full;
        p += 32u;
        len -= 32u;
    }
    uint64_t h = (h0 ^ h1) + (h2 ^ h3);
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8u);
        h = (h ^ v) * 1099511628211ull;
        p += 8u;
        len -= 8u;
    }
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return avalanche64(h);
}

struct CpuSimdCaps {
    bool sse2 = false;
    bool avx2 = false;
};

[[nodiscard]] inline const CpuSimdCaps& cpu_simd_caps() noexcept {
    static const CpuSimdCaps caps = []() noexcept -> CpuSimdCaps {
        CpuSimdCaps c{};
#if PSP_GE_X86
#if defined(_MSC_VER)
        int info1[4]{};
        __cpuid(info1, 0);
        const int max_leaf = info1[0];
        if (max_leaf >= 1) {
            __cpuid(info1, 1);
            c.sse2 = (info1[3] & (1 << 26)) != 0;
            const bool osxsave = (info1[2] & (1 << 27)) != 0;
            const bool avx_bit = (info1[2] & (1 << 28)) != 0;
            if (osxsave && avx_bit && (_xgetbv(0) & 6) == 6 && max_leaf >= 7) {
                int info7[4]{};
                __cpuidex(info7, 7, 0);
                c.avx2 = (info7[1] & (1 << 5)) != 0;
            }
        }
#elif defined(__clang__) || defined(__GNUC__)
        c.sse2 = __builtin_cpu_supports("sse2");
        c.avx2 = __builtin_cpu_supports("avx2");
#endif
#endif
        return c;
    }();
    return caps;
}

#if PSP_GE_X86
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
uint64_t hash_bytes_sse2(const uint8_t* p, size_t len) noexcept {
    __m128i s0 = _mm_set_epi64x(static_cast<long long>(0x9E3779B97F4A7C15ull),
                                static_cast<long long>(14695981039346656037ull));
    __m128i s1 = _mm_set_epi64x(static_cast<long long>(0xD6E8FEB86659FD93ull),
                                static_cast<long long>(0xA0761D6478BD642Full));
    const __m128i mul_c = _mm_set1_epi64x(static_cast<long long>(0x9E3779B185EBCA87ull));
    while (len >= 32u) {
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        s0 = _mm_xor_si128(s0, d0);
        s1 = _mm_xor_si128(s1, d1);
        s0 = _mm_add_epi64(_mm_mul_epu32(s0, mul_c), _mm_slli_epi64(_mm_srli_epi64(s0, 32), 7));
        s1 = _mm_add_epi64(_mm_mul_epu32(s1, mul_c), _mm_slli_epi64(_mm_srli_epi64(s1, 32), 7));
        p += 32u;
        len -= 32u;
    }
    const __m128i comb = _mm_xor_si128(s0, s1);
    uint64_t lanes[2]{};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes), comb);
    const uint64_t seed = avalanche64(lanes[0] ^ (lanes[1] * 0xBF58476D1CE4E5B9ull));
    return hash_bytes_scalar(p, len, seed ^ static_cast<uint64_t>(len));
}

#if defined(__clang__) || defined(__GNUC__)
[[gnu::target("avx2")]] __attribute__((noinline))
#endif
uint64_t hash_bytes_avx2(const uint8_t* p, size_t len) noexcept {
    __m256i s0 = _mm256_set_epi64x(static_cast<long long>(0x9E3779B97F4A7C15ull),
                                   static_cast<long long>(0xBF58476D1CE4E5B9ull),
                                   static_cast<long long>(0x94D049BB133111EBull),
                                   static_cast<long long>(14695981039346656037ull));
    __m256i s1 = _mm256_set_epi64x(static_cast<long long>(0xD6E8FEB86659FD93ull),
                                   static_cast<long long>(0xA0761D6478BD642Full),
                                   static_cast<long long>(0xE7037ED1A0B428DBull),
                                   static_cast<long long>(0x8EBC6AF09C88C6E3ull));
    const __m256i mul_c = _mm256_set1_epi64x(static_cast<long long>(0x9E3779B185EBCA87ull));
    while (len >= 64u) {
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        s0 = _mm256_xor_si256(s0, d0);
        s1 = _mm256_xor_si256(s1, d1);
        const __m256i s0_hi = _mm256_srli_epi64(s0, 32);
        const __m256i s1_hi = _mm256_srli_epi64(s1, 32);
        s0 = _mm256_add_epi64(_mm256_mul_epu32(s0, mul_c), _mm256_slli_epi64(s0_hi, 7));
        s1 = _mm256_add_epi64(_mm256_mul_epu32(s1, mul_c), _mm256_slli_epi64(s1_hi, 7));
        s0 = _mm256_xor_si256(s0, _mm256_srli_epi64(s0, 31));
        s1 = _mm256_xor_si256(s1, _mm256_srli_epi64(s1, 31));
        p += 64u;
        len -= 64u;
    }
    const __m256i comb = _mm256_xor_si256(s0, s1);
    uint64_t lanes[4]{};
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), comb);
    const uint64_t seed = avalanche64(lanes[0] ^ (lanes[1] * 0x9E3779B97F4A7C15ull)) ^
                          avalanche64(lanes[2] ^ (lanes[3] * 0xBF58476D1CE4E5B9ull));
    return hash_bytes_scalar(p, len, seed ^ static_cast<uint64_t>(len));
}
#endif

[[nodiscard]] inline uint64_t hash_bytes_fast(const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
#if PSP_GE_X86
    const auto& caps = cpu_simd_caps();
    if (len >= 128u && caps.avx2) {
        return hash_bytes_avx2(p, len);
    }
    if (len >= 48u && caps.sse2) {
        return hash_bytes_sse2(p, len);
    }
#endif
    return hash_bytes_scalar(p, len, len);
}

[[nodiscard]] uint32_t normalize_ge_vram_addr(uint32_t addr) noexcept;

void decode_clut_cache(GeHardwareState& hw) {
    const uint32_t psm = hw.clut_mode & 0x3u;
    const uint32_t entry_bytes = (psm == 3u) ? 4u : 2u;
    const uint32_t max_entries = (psm == 3u) ? 256u : 512u;
    const uint32_t entries = std::min<uint32_t>(hw.clut_raw_bytes / entry_bytes, max_entries);
    for (uint32_t i = 0; i < entries; ++i) {
        switch (psm) {
            case 0: // 5650
                hw.clut_cache[i] = decode_5650(static_cast<uint16_t>(hw.clut_raw[i * 2u] | (hw.clut_raw[i * 2u + 1u] << 8)));
                break;
            case 1: // 5551
                hw.clut_cache[i] = decode_5551(static_cast<uint16_t>(hw.clut_raw[i * 2u] | (hw.clut_raw[i * 2u + 1u] << 8)));
                break;
            case 2: // 4444
                hw.clut_cache[i] = decode_4444(static_cast<uint16_t>(hw.clut_raw[i * 2u] | (hw.clut_raw[i * 2u + 1u] << 8)));
                break;
            case 3: { // 8888
                uint32_t c = 0;
                std::memcpy(&c, &hw.clut_raw[i * 4u], 4);
                hw.clut_cache[i] = c;
                break;
            }
        }
    }
    if (entries < hw.clut_cache.size()) {
        std::fill(hw.clut_cache.begin() + entries, hw.clut_cache.end(), 0u);
    }
    hw.clut_cache_dirty = false;
    hw.clut_dirty       = true;
}

void load_clut(GeHardwareState& hw, const GuestMemory& mem, uint32_t num_blocks) {
    const uint32_t addr = normalize_ge_vram_addr(hw.clut_addr);
    uint32_t bytes = std::min<uint32_t>(num_blocks * 32u, static_cast<uint32_t>(hw.clut_raw.size()));
    if (addr == 0 || bytes == 0 || !mem.is_valid(addr, 32u)) return;
    while (bytes > 0u && !mem.is_valid(addr, bytes)) {
        bytes -= 32u;
    }
    if (bytes == 0u) return;
    const uint8_t* src = mem.ptr(addr);
    if (hw.clut_raw_bytes == bytes && std::memcmp(hw.clut_raw.data(), src, bytes) == 0) {
        return;
    }
    std::memcpy(hw.clut_raw.data(), src, bytes);
    hw.clut_raw_bytes   = bytes;
    hw.clut_data_hash   = avalanche64(hash_bytes_fast(hw.clut_raw.data(), bytes) ^ (static_cast<uint64_t>(bytes) << 40));
    hw.clut_cache_dirty = true;
    hw.clut_dirty       = true;
}

void unswizzle_bytes(const uint8_t* src, size_t src_bytes, uint8_t* dst, uint32_t row_bytes, uint32_t height) {
    const uint32_t row_blocks = std::max(1u, (row_bytes + 15u) / 16u);
#if PSP_GE_X86
    const bool use_sse2 = cpu_simd_caps().sse2;
#endif
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t block_y = y / 8u;
        const uint32_t inner_y = y & 7u;
        uint8_t* dst_row = dst + static_cast<size_t>(y) * row_bytes;
        uint32_t x = 0;
#if PSP_GE_X86
        if (use_sse2) {
            for (; x + 16u <= row_bytes; x += 16u) {
                const uint32_t block_x = x / 16u;
                const uint32_t block_idx = block_y * row_blocks + block_x;
                const size_t src_off = (static_cast<size_t>(block_idx) * 8u + inner_y) * 16u;
                if (src_off + 16u <= src_bytes) {
                    const __m128i tile = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + src_off));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + x), tile);
                }
            }
        }
#endif
        for (; x < row_bytes; x += 16u) {
            const uint32_t block_x = x / 16u;
            const uint32_t block_idx = block_y * row_blocks + block_x;
            const size_t src_off = (static_cast<size_t>(block_idx) * 8u + inner_y) * 16u;
            const uint32_t copy_len = std::min<uint32_t>(16u, row_bytes - x);
            if (src_off + copy_len <= src_bytes) {
                std::memcpy(dst_row + x, src + src_off, copy_len);
            }
        }
    }
}

void decode_dxt_block_color(uint16_t c0, uint16_t c1, uint32_t bits, bool has_alpha_zero, uint32_t out[16]) {
    // DXT1/3/5 endpoints use standard S3TC RGB565 (R in bits 11..15, B in bits 0..4), unlike PSP BGR5650.
    auto decode_rgb565 = [](uint16_t c) noexcept -> uint32_t {
        const uint32_t r = (((c >> 11) & 0x1Fu) * 255u + 15u) / 31u;
        const uint32_t g = (((c >> 5) & 0x3Fu) * 255u + 31u) / 63u;
        const uint32_t b = ((c & 0x1Fu) * 255u + 15u) / 31u;
        return 0xFF000000u | (b << 16) | (g << 8) | r;
    };
    const uint32_t col0 = decode_rgb565(c0);
    const uint32_t col1 = decode_rgb565(c1);
    const uint8_t r0 = col0 & 0xFFu, g0 = (col0 >> 8) & 0xFFu, b0 = (col0 >> 16) & 0xFFu;
    const uint8_t r1 = col1 & 0xFFu, g1 = (col1 >> 8) & 0xFFu, b1 = (col1 >> 16) & 0xFFu;

    uint32_t palette[4]{};
    palette[0] = col0;
    palette[1] = col1;
    if (c0 > c1 || !has_alpha_zero) {
        palette[2] = 0xFF000000u | (((2u * b0 + b1 + 1u) / 3u) << 16) | (((2u * g0 + g1 + 1u) / 3u) << 8) | ((2u * r0 + r1 + 1u) / 3u);
        palette[3] = 0xFF000000u | (((b0 + 2u * b1 + 1u) / 3u) << 16) | (((g0 + 2u * g1 + 1u) / 3u) << 8) | ((r0 + 2u * r1 + 1u) / 3u);
    } else {
        palette[2] = 0xFF000000u | (((b0 + b1 + 1u) / 2u) << 16) | (((g0 + g1 + 1u) / 2u) << 8) | ((r0 + r1 + 1u) / 2u);
        palette[3] = 0x00000000u;
    }

    for (int i = 0; i < 16; ++i) {
        out[i] = palette[(bits >> (i * 2)) & 3u];
    }
}

uint32_t normalize_ge_vram_addr(uint32_t addr) noexcept {
    const uint32_t phys = addr & 0x1FFFFFFFu;
    if (phys >= GuestMemory::SCRATCHPAD_BASE &&
        phys < GuestMemory::SCRATCHPAD_BASE + GuestMemory::SCRATCHPAD_SIZE) {
        return phys;
    }
    if (phys >= GuestMemory::EDRAM_BASE && phys < GuestMemory::EDRAM_BASE + 0x00800000u) {
        return GuestMemory::EDRAM_BASE | (phys & (GuestMemory::EDRAM_SIZE - 1u));
    }
    if (phys < GuestMemory::EDRAM_SIZE) {
        return GuestMemory::EDRAM_BASE | phys;
    }
    if (phys >= 0x08000000u && phys < 0x0C000000u) {
        return phys;
    }
    return addr;
}

[[nodiscard]] uint64_t compute_tex_raw_hash(const GuestMemory& mem, uint32_t addr, uint32_t fmt,
                                            uint32_t width, uint32_t height, uint32_t bufw,
                                            bool swizzled) noexcept {
    if (fmt <= 7u) {
        uint32_t bpp = 32u;
        switch (fmt) {
            case 0: case 1: case 2: case 6: bpp = 16u; break;
            case 3: case 7:                 bpp = 32u; break;
            case 4:                         bpp = 4u;  break;
            case 5:                         bpp = 8u;  break;
            default:                        bpp = 32u; break;
        }
        const uint32_t row_bytes  = std::max<uint32_t>(1u, (bufw * bpp + 7u) / 8u);
        const uint32_t used_bytes = std::max<uint32_t>(1u, (std::min(width, bufw) * bpp + 7u) / 8u);
        if (swizzled) {
            const uint32_t row_blocks = std::max(1u, (row_bytes + 15u) / 16u);
            const uint32_t padded_h   = ((height + 7u) / 8u) * 8u;
            const size_t   swiz_bytes = static_cast<size_t>(row_blocks) * 16u * padded_h;
            size_t avail = swiz_bytes;
            if (!mem.is_valid(addr, swiz_bytes)) {
                avail = 0u;
                while (avail + 16u <= swiz_bytes && mem.is_valid(addr + static_cast<uint32_t>(avail), 16u)) {
                    avail += 16u;
                }
            }
            return avail ? hash_bytes_fast(mem.ptr(addr), avail) : 0ull;
        }
        const size_t span = (height > 0u) ? (static_cast<size_t>(height - 1u) * row_bytes + used_bytes) : 0u;
        if (span > 0u && used_bytes == row_bytes && mem.is_valid(addr, span)) {
            return hash_bytes_fast(mem.ptr(addr), span);
        }
        const uint8_t* base_ptr = mem.is_valid(addr, span) ? mem.ptr(addr) : nullptr;
        uint64_t h = 14695981039346656037ull;
        if (used_bytes >= 128u) {
            for (uint32_t y = 0; y < height; ++y) {
                const size_t row_off = static_cast<size_t>(y) * row_bytes;
                if (!base_ptr && !mem.is_valid(addr + static_cast<uint32_t>(row_off), used_bytes)) break;
                const uint8_t* row = base_ptr ? (base_ptr + row_off) : mem.ptr(addr + static_cast<uint32_t>(row_off));
                h ^= hash_bytes_fast(row, used_bytes);
                h *= 1099511628211ull;
            }
        } else {
            for (uint32_t y = 0; y < height; ++y) {
                const size_t row_off = static_cast<size_t>(y) * row_bytes;
                if (!base_ptr && !mem.is_valid(addr + static_cast<uint32_t>(row_off), used_bytes)) break;
                const uint8_t* row = base_ptr ? (base_ptr + row_off) : mem.ptr(addr + static_cast<uint32_t>(row_off));
                size_t rem = used_bytes;
                const uint8_t* rp = row;
                while (rem >= 8u) {
                    uint64_t v = 0;
                    std::memcpy(&v, rp, 8u);
                    h = (h ^ v) * 1099511628211ull;
                    rp += 8u;
                    rem -= 8u;
                }
                for (size_t i = 0; i < rem; ++i) {
                    h = (h ^ rp[i]) * 1099511628211ull;
                }
            }
        }
        return avalanche64(h);
    }
    if (fmt >= 8u && fmt <= 10u) {
        const uint32_t bw          = std::max(1u, width / 4u);
        const uint32_t bufw_blocks = std::max(1u, bufw / 4u);
        const uint32_t max_bx      = std::min(bw, bufw_blocks);
        const uint32_t bh          = std::max(1u, height / 4u);
        const uint32_t block_bytes = (fmt == 8u) ? 8u : 16u;
        const size_t   span        = (static_cast<size_t>(bh - 1u) * bufw_blocks + max_bx) * block_bytes;
        if (bw == bufw_blocks && mem.is_valid(addr, span)) {
            return hash_bytes_fast(mem.ptr(addr), span);
        }
        uint64_t h = 14695981039346656037ull;
        const size_t row_bytes = static_cast<size_t>(max_bx) * block_bytes;
        const size_t stride_bytes = static_cast<size_t>(bufw_blocks) * block_bytes;
        const uint8_t* base_ptr = mem.is_valid(addr, span) ? mem.ptr(addr) : nullptr;
        for (uint32_t by = 0; by < bh; ++by) {
            const size_t row_off = static_cast<size_t>(by) * stride_bytes;
            if (!base_ptr && !mem.is_valid(addr + static_cast<uint32_t>(row_off), row_bytes)) continue;
            const uint8_t* row = base_ptr ? (base_ptr + row_off) : mem.ptr(addr + static_cast<uint32_t>(row_off));
            h ^= hash_bytes_fast(row, row_bytes);
            h *= 1099511628211ull;
        }
        return h;
    }
    return 0ull;
}

[[nodiscard]] inline uint64_t calc_edram_sig(const GeHardwareState& hw, uint32_t addr, size_t byte_size) noexcept {
    if (addr < GuestMemory::EDRAM_BASE || addr >= GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE || byte_size == 0) {
        return 0ull;
    }
    const uint32_t start = addr - GuestMemory::EDRAM_BASE;
    const uint32_t clamped = static_cast<uint32_t>(std::min<size_t>(byte_size, GuestMemory::EDRAM_SIZE - start));
    if (clamped == 0u) return 0ull;
    const uint32_t p0 = start >> 12u;
    const uint32_t p1 = (start + clamped - 1u) >> 12u;
    uint64_t sig = 14695981039346656037ull;
    for (uint32_t p = p0; p <= p1; ++p) {
        sig ^= hw.edram_page_gen[p];
        sig *= 1099511628211ull;
    }
    return sig;
}

inline void mark_edram_dirty(GeHardwareState& hw, uint32_t addr, size_t byte_size) noexcept {
    if (addr < GuestMemory::EDRAM_BASE || addr >= GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE || byte_size == 0) {
        return;
    }
    const uint32_t start = addr - GuestMemory::EDRAM_BASE;
    const uint32_t clamped = static_cast<uint32_t>(std::min<size_t>(byte_size, GuestMemory::EDRAM_SIZE - start));
    if (clamped == 0u) return;
    const uint32_t p0 = start >> 12u;
    const uint32_t p1 = (start + clamped - 1u) >> 12u;
    for (uint32_t p = p0; p <= p1; ++p) {
        ++hw.edram_page_gen[p];
    }
}

[[nodiscard]] inline size_t estimate_tex_byte_span(uint32_t fmt, uint32_t width, uint32_t height,
                                                   uint32_t bufw, bool swizzled) noexcept {
    if (fmt <= 7u) {
        uint32_t bpp = 32u;
        switch (fmt) {
            case 0: case 1: case 2: case 6: bpp = 16u; break;
            case 3: case 7:                 bpp = 32u; break;
            case 4:                         bpp = 4u;  break;
            case 5:                         bpp = 8u;  break;
            default:                        bpp = 32u; break;
        }
        const uint32_t row_bytes = std::max<uint32_t>(1u, (bufw * bpp + 7u) / 8u);
        if (swizzled) {
            const uint32_t row_blocks = std::max(1u, (row_bytes + 15u) / 16u);
            const uint32_t padded_h   = ((height + 7u) / 8u) * 8u;
            return static_cast<size_t>(row_blocks) * 16u * padded_h;
        }
        const uint32_t used_bytes = std::max<uint32_t>(1u, (std::min(width, bufw) * bpp + 7u) / 8u);
        return (height > 0u) ? (static_cast<size_t>(height - 1u) * row_bytes + used_bytes) : 0u;
    }
    if (fmt >= 8u && fmt <= 10u) {
        const uint32_t bw          = std::max(1u, width / 4u);
        const uint32_t bufw_blocks = std::max(1u, bufw / 4u);
        const uint32_t max_bx      = std::min(bw, bufw_blocks);
        const uint32_t bh          = std::max(1u, height / 4u);
        const uint32_t block_bytes = (fmt == 8u) ? 8u : 16u;
        return (static_cast<size_t>(bh - 1u) * bufw_blocks + max_bx) * block_bytes;
    }
    return 0u;
}

[[nodiscard]] inline uint32_t canonical_tex_dim_log(uint32_t v) noexcept {
    return std::min<uint32_t>(v & 0xFu, 9u);
}

[[nodiscard]] inline uint32_t canonical_tex_dim(uint32_t v) noexcept {
    return 1u << canonical_tex_dim_log(v);
}

[[nodiscard]] inline uint64_t sync_ram_epoch(GeHardwareState& hw) noexcept {
    const uint64_t f = psp_gfx::get_gfx_backend().frame_count();
    if (f != hw.last_gfx_frame) {
        hw.last_gfx_frame = f;
        ++hw.ram_write_epoch;
    }
    return hw.ram_write_epoch;
}

[[nodiscard]] inline uint64_t compute_tex_sample_hash(const GuestMemory& mem, uint32_t addr, size_t span) noexcept {
    if (span < 128u || !mem.is_valid(addr, static_cast<uint32_t>(span))) {
        return 0ull;
    }
    const uint8_t* p = mem.ptr(addr);
    uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(span);
    auto mix_chunk = [&](size_t off, size_t len) noexcept {
        for (size_t i = 0; i + 8u <= len; i += 8u) {
            uint64_t v = 0;
            std::memcpy(&v, p + off + i, 8u);
            h = (h ^ v) * 1099511628211ull;
        }
    };
    if (span < 512u) {
        mix_chunk(0u, 32u);
        mix_chunk((span / 2u) & ~size_t(7u), 32u);
        mix_chunk(span - 32u, 32u);
    } else {
        mix_chunk(0u, 64u);
        mix_chunk(span - 64u, 64u);
        const size_t stride = span / 5u;
        for (size_t k = 1u; k <= 4u; ++k) {
            mix_chunk((k * stride) & ~size_t(7u), 16u);
        }
    }
    return avalanche64(h);
}

uint64_t prepare_texture(GeHardwareState& hw, const GuestMemory& mem,
                         const GeHardwareState::CachedTex** out_tex = nullptr) {
    const auto pt0 = is_ge_prof_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (is_ge_prof_enabled()) ++g_ge_prof.prep_tex_calls;
    if (out_tex) *out_tex = nullptr;
    const uint32_t tsize  = hw.tex_size[0] & 0x0F0Fu;
    const uint32_t width  = canonical_tex_dim(tsize);
    const uint32_t height = canonical_tex_dim(tsize >> 8);
    const uint32_t raw_addr = hw.tex_addr[0];
    const uint32_t bufw     = hw.tex_bufw[0] ? hw.tex_bufw[0] : width;
    const uint32_t key_bufw = (height == 1u) ? std::min(width, bufw) : bufw;
    const uint32_t addr     = (raw_addr != 0u || hw.tex_bufw[0] > 0u) ? normalize_ge_vram_addr(raw_addr) : 0u;

    if (addr == 0 || width == 0 || height == 0 || !mem.is_valid(addr, 4)) {
        hw.last_tex_key = 0;
        return 0;
    }

    auto mix64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    };
    const uint32_t fmt = hw.tex_format;
    uint64_t key = 14695981039346656037ull;
    key = mix64(key, (static_cast<uint64_t>(addr) << 32) | key_bufw);
    key = mix64(key, (static_cast<uint64_t>(width) << 32) | height);
    key = mix64(key, fmt | (hw.tex_swizzle ? 0x100u : 0u));
    if (fmt >= 4u && fmt <= 7u) {
        key = mix64(key, (static_cast<uint64_t>(hw.clut_mode & 0x001FFF7Fu) << 32) ^ hw.clut_data_hash);
    }
    const bool is_edram = (addr >= GuestMemory::EDRAM_BASE && addr < GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE);
    if (key == 0) key = 1;

    const size_t max_tex_cache_entries = []() noexcept -> size_t {
        const uint64_t vram_bytes = psp_gfx::get_gfx_backend().device_local_vram_bytes();
        const uint64_t vram_mb = std::max<uint64_t>(128ull, vram_bytes / (1024ull * 1024ull));
        return static_cast<size_t>(std::clamp<uint64_t>(4096ull + (vram_mb / 256ull) * 1024ull, 4096ull, 16384ull));
    }();
    const size_t   tex_span   = estimate_tex_byte_span(fmt, width, height, bufw, hw.tex_swizzle);
    const size_t   edram_span = is_edram ? tex_span : 0u;
    const uint64_t cur_esig   = is_edram ? calc_edram_sig(hw, addr, edram_span) : 0ull;
    const uint64_t cur_ram_epoch = is_edram ? 0ull : sync_ram_epoch(hw);

    auto finish_hit = [&](GeHardwareState::CachedTex& entry) noexcept -> uint64_t {
        entry.tflush_epoch = hw.tflush_epoch;
        if (!is_edram) entry.verified_ram_epoch = cur_ram_epoch;
        entry.last_use_seq = ++hw.tex_lru_seq;
        hw.last_tex_key     = key;
        hw.last_tex_mru_key = key;
        hw.last_tex_mru_ptr = &entry;
        hw.tex_dirty        = false;
        hw.clut_dirty       = false;
        if (out_tex) *out_tex = &entry;
        if (is_ge_prof_enabled()) {
            g_ge_prof.prep_tex_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - pt0).count();
        }
        return key;
    };

    if (hw.last_tex_mru_key == key && hw.last_tex_mru_ptr != nullptr) {
        auto& mru = *hw.last_tex_mru_ptr;
        if (!is_edram) {
            if (mru.tflush_epoch == hw.tflush_epoch || mru.verified_ram_epoch == cur_ram_epoch) {
                return finish_hit(mru);
            }
        } else if (mru.edram_sig == cur_esig && mru.tflush_epoch == hw.tflush_epoch) {
            return finish_hit(mru);
        }
    }

    uint64_t raw_h = 0;
    auto it = hw.tex_cache.find(key);
    if (it != hw.tex_cache.end()) {
        if (!is_edram) {
            if (it->second.tflush_epoch == hw.tflush_epoch ||
                it->second.verified_ram_epoch == cur_ram_epoch) {
                return finish_hit(it->second);
            }
            if (tex_span >= 128u && it->second.hit_streak >= 4u &&
                (it->second.hit_streak & 255u) != 0u && it->second.sample_hash != 0ull) {
                const uint64_t sh = compute_tex_sample_hash(mem, addr, tex_span);
                if (sh == it->second.sample_hash) {
                    ++it->second.hit_streak;
                    it->second.verified_exec_epoch = hw.exec_epoch;
                    return finish_hit(it->second);
                }
            }
            raw_h = compute_tex_raw_hash(mem, addr, fmt, width, height, bufw, hw.tex_swizzle);
            if (raw_h == it->second.raw_hash) {
                ++it->second.hit_streak;
                if (tex_span >= 128u && it->second.sample_hash == 0ull) {
                    it->second.sample_hash = compute_tex_sample_hash(mem, addr, tex_span);
                }
                it->second.verified_exec_epoch = hw.exec_epoch;
                return finish_hit(it->second);
            }
        } else if (it->second.edram_sig == cur_esig) {
            if (it->second.tflush_epoch == hw.tflush_epoch) {
                return finish_hit(it->second);
            }
            if (tex_span >= 128u && it->second.hit_streak >= 4u &&
                (it->second.hit_streak & 63u) != 0u && it->second.sample_hash != 0ull) {
                const uint64_t sh = compute_tex_sample_hash(mem, addr, tex_span);
                if (sh == it->second.sample_hash) {
                    ++it->second.hit_streak;
                    return finish_hit(it->second);
                }
            }
            raw_h = compute_tex_raw_hash(mem, addr, fmt, width, height, bufw, hw.tex_swizzle);
            if (raw_h == it->second.raw_hash) {
                ++it->second.hit_streak;
                if (tex_span >= 128u && it->second.sample_hash == 0ull) {
                    it->second.sample_hash = compute_tex_sample_hash(mem, addr, tex_span);
                }
                return finish_hit(it->second);
            }
        }
    } else {
        if (hw.tex_cache.size() >= max_tex_cache_entries) {
            hw.last_tex_mru_key = 0;
            hw.last_tex_mru_ptr = nullptr;
            // Progressive O(N) LRU sweep so full caches never degrade into repeated per-draw full scans.
            const uint64_t target_size = (max_tex_cache_entries > 512u) ? (max_tex_cache_entries - 512u) : (max_tex_cache_entries / 2u);
            static constexpr uint64_t kAgeWindows[] = {512u, 128u, 16u};
            for (uint64_t age : kAgeWindows) {
                if (hw.tex_cache.size() <= target_size) break;
                const uint64_t cutoff = (hw.tex_lru_seq > age) ? (hw.tex_lru_seq - age) : 0u;
                for (auto cit = hw.tex_cache.begin(); cit != hw.tex_cache.end() && hw.tex_cache.size() > target_size; ) {
                    if (cit->second.last_use_seq <= cutoff && cit->first != hw.last_tex_key) {
                        cit = hw.tex_cache.erase(cit);
                    } else {
                        ++cit;
                    }
                }
            }
        }
        raw_h = compute_tex_raw_hash(mem, addr, fmt, width, height, bufw, hw.tex_swizzle);
    }
    if (is_ge_prof_enabled()) ++g_ge_prof.prep_tex_miss;

    if (fmt >= 4u && fmt <= 7u && hw.clut_cache_dirty) {
        decode_clut_cache(hw);
    }

    GeHardwareState::CachedTex* entry_ptr = nullptr;
    if (it != hw.tex_cache.end()) {
        entry_ptr = &it->second;
    } else {
        auto [ins_it, inserted] = hw.tex_cache.emplace(key, GeHardwareState::CachedTex{});
        (void)inserted;
        entry_ptr = &ins_it->second;
    }
    auto& entry = *entry_ptr;
    entry.width               = width;
    entry.height              = height;
    entry.tflush_epoch        = hw.tflush_epoch;
    entry.verified_exec_epoch = hw.exec_epoch;
    entry.verified_ram_epoch  = cur_ram_epoch;
    entry.edram_sig           = cur_esig;
    entry.edram_span          = edram_span;
    entry.last_use_seq        = ++hw.tex_lru_seq;
    entry.raw_hash            = raw_h;
    entry.sample_hash         = (tex_span >= 128u) ? compute_tex_sample_hash(mem, addr, tex_span) : 0ull;
    entry.hit_streak          = 0u;
    entry.pixels.resize(static_cast<size_t>(width) * height);

    uint32_t bpp = 32;
    switch (fmt) {
        case 0: case 1: case 2: case 6: bpp = 16; break;
        case 3: case 7:                 bpp = 32; break;
        case 4:                         bpp = 4;  break;
        case 5:                         bpp = 8;  break;
        case 8: case 9: case 10:        bpp = 4;  break; // handled separately
        default:                        bpp = 32; break;
    }

    if (fmt <= 7) {
        const uint32_t row_bytes  = std::max<uint32_t>(1u, (bufw * bpp + 7u) / 8u);
        const uint32_t used_bytes = std::max<uint32_t>(1u, (std::min(width, bufw) * bpp + 7u) / 8u);
        const size_t total_bytes  = static_cast<size_t>(row_bytes) * height;
        const uint32_t row_blocks = std::max(1u, (row_bytes + 15u) / 16u);
        const uint32_t padded_h   = ((height + 7u) / 8u) * 8u;
        const size_t swiz_bytes   = static_cast<size_t>(row_blocks) * 16u * padded_h;
        const uint8_t* src_ptr = mem.ptr(addr);
        if (hw.tex_swizzle) {
            hw.unswizzle_scratch.resize(total_bytes);
            std::fill(hw.unswizzle_scratch.begin(), hw.unswizzle_scratch.end(), 0u);
            size_t avail = total_bytes;
            if (!mem.is_valid(addr, swiz_bytes)) {
                avail = 0u;
                while (avail + 16u <= swiz_bytes && mem.is_valid(addr + static_cast<uint32_t>(avail), 16u)) avail += 16u;
            } else {
                avail = swiz_bytes;
            }
            unswizzle_bytes(src_ptr, avail, hw.unswizzle_scratch.data(), row_bytes, height);
            src_ptr = hw.unswizzle_scratch.data();
        }

        const uint32_t clut_shift    = (hw.clut_mode >> 2) & 0x1Fu;
        const uint32_t clut_mask     = (hw.clut_mode >> 8) & 0xFFu;
        const uint32_t clut_psm      = hw.clut_mode & 0x3u;
        const uint32_t clut_start    = ((hw.clut_mode >> 16) & 0x1Fu) << 4;
        const uint32_t clut_idx_mask = (clut_psm == 3u) ? 0xFFu : 0x1FFu;
        const uint32_t max_x         = std::min(width, bufw);
        const size_t full_span       = (height > 0u) ? (static_cast<size_t>(height - 1u) * row_bytes + used_bytes) : 0u;
        const bool all_rows_valid    = hw.tex_swizzle || mem.is_valid(addr, full_span);
        if (!all_rows_valid || max_x < width) {
            std::fill(entry.pixels.begin(), entry.pixels.end(), 0xFFFFFFFFu);
        }

        for (uint32_t y = 0; y < height; ++y) {
            const size_t row_off = static_cast<size_t>(y) * row_bytes;
            if (!all_rows_valid && !mem.is_valid(addr + static_cast<uint32_t>(row_off), used_bytes)) {
                break;
            }
            const uint8_t* row = src_ptr + row_off;
            uint32_t* dst = entry.pixels.data() + static_cast<size_t>(y) * width;
            switch (fmt) {
                case 0:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        uint16_t v = 0;
                        std::memcpy(&v, row + x * 2u, 2);
                        dst[x] = decode_5650(v);
                    }
                    break;
                case 1:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        uint16_t v = 0;
                        std::memcpy(&v, row + x * 2u, 2);
                        dst[x] = decode_5551(v);
                    }
                    break;
                case 2:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        uint16_t v = 0;
                        std::memcpy(&v, row + x * 2u, 2);
                        dst[x] = decode_4444(v);
                    }
                    break;
                case 3:
                    std::memcpy(dst, row, static_cast<size_t>(max_x) * 4u);
                    break;
                case 4:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        const uint8_t byte = row[x >> 1];
                        const uint32_t idx = ((x & 1u) ? (byte >> 4) : (byte & 0x0Fu));
                        dst[x] = hw.clut_cache[(clut_start | ((idx >> clut_shift) & clut_mask)) & clut_idx_mask];
                    }
                    break;
                case 5:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        const uint32_t idx = row[x];
                        dst[x] = hw.clut_cache[(clut_start | ((idx >> clut_shift) & clut_mask)) & clut_idx_mask];
                    }
                    break;
                case 6:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        uint16_t idx = 0;
                        std::memcpy(&idx, row + x * 2u, 2);
                        dst[x] = hw.clut_cache[(clut_start | ((idx >> clut_shift) & clut_mask)) & clut_idx_mask];
                    }
                    break;
                case 7:
                    for (uint32_t x = 0; x < max_x; ++x) {
                        uint32_t idx = 0;
                        std::memcpy(&idx, row + x * 4u, 4);
                        dst[x] = hw.clut_cache[(clut_start | ((idx >> clut_shift) & clut_mask)) & clut_idx_mask];
                    }
                    break;
                default:
                    std::fill_n(dst, max_x, 0xFFFFFFFFu);
                    break;
            }
        }
    } else if (fmt == 8 || fmt == 9 || fmt == 10) {
        // PSP GE DXT1 / DXT3 / DXT5 (color bits + c0 + c1 come FIRST, alpha SECOND)
        const uint32_t bw          = std::max(1u, width / 4u);
        const uint32_t bufw_blocks = std::max(1u, bufw / 4u);
        const uint32_t max_bx      = std::min(bw, bufw_blocks);
        const uint32_t bh          = std::max(1u, height / 4u);
        const uint32_t block_bytes = (fmt == 8) ? 8u : 16u;
        if (max_bx * 4u < width || bh * 4u < height) {
            std::fill(entry.pixels.begin(), entry.pixels.end(), 0xFFFFFFFFu);
        }
        const uint8_t* src_ptr     = mem.ptr(addr);
        for (uint32_t by = 0; by < bh; ++by) {
            for (uint32_t bx = 0; bx < max_bx; ++bx) {
                const uint32_t blk_off = (by * bufw_blocks + bx) * block_bytes;
                if (!mem.is_valid(addr + blk_off, block_bytes)) continue;
                const uint8_t* blk = src_ptr + blk_off;
                uint32_t block_px[16]{};
                if (fmt == 8) {
                    uint32_t bits = 0;
                    uint16_t c0 = 0, c1 = 0;
                    std::memcpy(&bits, blk + 0, 4);
                    std::memcpy(&c0,   blk + 4, 2);
                    std::memcpy(&c1,   blk + 6, 2);
                    decode_dxt_block_color(c0, c1, bits, true, block_px);
                } else {
                    uint32_t bits = 0;
                    uint16_t c0 = 0, c1 = 0;
                    std::memcpy(&bits, blk + 0, 4);
                    std::memcpy(&c0,   blk + 4, 2);
                    std::memcpy(&c1,   blk + 6, 2);
                    decode_dxt_block_color(c0, c1, bits, false, block_px);
                    if (fmt == 9) {
                        uint64_t abits = 0;
                        std::memcpy(&abits, blk + 8, 8);
                        for (int i = 0; i < 16; ++i) {
                            const uint32_t a4 = static_cast<uint32_t>((abits >> (i * 4)) & 0xFu) * 17u;
                            block_px[i] = (block_px[i] & 0x00FFFFFFu) | (a4 << 24);
                        }
                    } else {
                        // PSP GE DXT5 layout: alphadata2 (u32, upper 32b) at +8, alphadata1 (u16, lower 16b) at +12
                        uint32_t abits_hi = 0;
                        uint16_t abits_lo = 0;
                        std::memcpy(&abits_hi, blk + 8, 4);
                        std::memcpy(&abits_lo, blk + 12, 2);
                        const uint64_t abits = (static_cast<uint64_t>(abits_hi) << 16) | abits_lo;
                        const uint8_t a0 = blk[14], a1 = blk[15];
                        uint8_t alphas[8]{a0, a1, 0, 0, 0, 0, 0, 0};
                        if (a0 > a1) {
                            for (int k = 0; k < 6; ++k) {
                                alphas[2 + k] = static_cast<uint8_t>(((6 - k) * a0 + (1 + k) * a1 + 3) / 7);
                            }
                        } else {
                            for (int k = 0; k < 4; ++k) {
                                alphas[2 + k] = static_cast<uint8_t>(((4 - k) * a0 + (1 + k) * a1 + 2) / 5);
                            }
                            alphas[6] = 0;
                            alphas[7] = 255;
                        }
                        for (int i = 0; i < 16; ++i) {
                            const uint32_t a8 = alphas[(abits >> (i * 3)) & 7u];
                            block_px[i] = (block_px[i] & 0x00FFFFFFu) | (a8 << 24);
                        }
                    }
                }
                for (uint32_t py = 0; py < 4; ++py) {
                    const uint32_t dy = by * 4u + py;
                    if (dy >= height) continue;
                    for (uint32_t px = 0; px < 4; ++px) {
                        const uint32_t dx = bx * 4u + px;
                        if (dx < width) {
                            entry.pixels[static_cast<size_t>(dy) * width + dx] = block_px[py * 4u + px];
                        }
                    }
                }
            }
        }
    } else {
        std::fill(entry.pixels.begin(), entry.pixels.end(), 0xFFFFFFFFu);
    }

    entry.content_hash = hash_bytes_fast(entry.pixels.data(), entry.pixels.size() * sizeof(uint32_t));
    entry.prompt       = psp_gfx::identify_prompt_texture(entry.pixels.data(), entry.width, entry.height);
    entry.mod          = entry.prompt ? 0u : psp_gfx::find_texture_mod(entry.pixels.data(), entry.width, entry.height);
    hw.tex_dirty        = false;
    hw.clut_dirty       = false;
    hw.last_tex_key     = key;
    hw.last_tex_mru_key = key;
    hw.last_tex_mru_ptr = &entry;
    if (out_tex) *out_tex = &entry;
    if (is_ge_prof_enabled()) {
        g_ge_prof.prep_tex_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - pt0).count();
    }
    return key;
}

[[nodiscard]] inline uint16_t read_u16_unaligned(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

[[nodiscard]] inline uint32_t read_u32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

[[nodiscard]] inline float read_f32_unaligned(const uint8_t* p) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
}

struct PreparedLight {
    bool enabled = false;
    uint32_t ltype = 0;
    uint32_t lkind = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float sx = 0.0f, sy = 0.0f, sz = -1.0f;
    float ka = 1.0f, kb = 0.0f, kc = 0.0f;
    float spot_cutoff = 0.0f, spot_exp = 0.0f;
    float ar = 0.0f, ag = 0.0f, ab = 0.0f;
    float dr = 0.0f, dg = 0.0f, db = 0.0f;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
};

struct PreparedVertexCtx {
    uint32_t tex_fmt = 0, col_fmt = 0, norm_fmt = 0, pos_fmt = 0, weight_fmt = 0, idx_fmt = 0;
    uint32_t weight_cnt = 0, morph_cnt = 1;
    bool     through = false;
    uint32_t w_sz = 0, t_sz = 0, c_sz = 0, n_sz = 0, p_sz = 0;
    uint32_t w_off = 0, t_off = 0, c_off = 0, n_off = 0, p_off = 0;
    uint32_t one_morph_stride = 0, vertex_stride = 0;
    uint32_t vaddr = 0, iaddr = 0;
    const uint8_t* seq_vptr = nullptr;
    const uint8_t* idx_ptr  = nullptr;

    float inv_tex_w = 1.0f, inv_tex_h = 1.0f;
    float uscale = 1.0f, vscale = 1.0f, uoffset = 0.0f, voffset = 0.0f;
    uint32_t tmap_mode = 0, tmap_src = 0;
    bool tex_enable = false;
    bool lighting_enable = false;
    bool any_light = false;
    bool any_pos_light = false;
    bool any_spec_light = false;
    uint32_t active_light_count = 0;
    bool need_world_normal = false;
    bool reverse_normal = false;
    uint32_t light_mode = 0;
    uint32_t ambient_col = 0xFF000000u;
    uint32_t material_ambient = 0xFFFFFFFFu;
    uint32_t material_emissive = 0u;
    float material_spec_pow = 0.0f;
    bool mat_upd_amb = false, mat_upd_diff = false, mat_upd_spec = false;
    float view_vx = 0.0f, view_vy = 0.0f, view_vz = 1.0f;
    float base_emis_r = 0.0f, base_emis_g = 0.0f, base_emis_b = 0.0f;
    float amb_col_r = 0.0f, amb_col_g = 0.0f, amb_col_b = 0.0f;
    float fix_amb_r = 0.0f, fix_amb_g = 0.0f, fix_amb_b = 0.0f;
    float fix_diff_r = 0.0f, fix_diff_g = 0.0f, fix_diff_b = 0.0f;
    float fix_spec_r = 0.0f, fix_spec_g = 0.0f, fix_spec_b = 0.0f;
    float tshade_ux = 0.0f, tshade_uy = 0.0f, tshade_uz = 0.0f;
    float tshade_vx = 0.0f, tshade_vy = 0.0f, tshade_vz = 0.0f;
    PreparedLight prep_lights[4]{};
    std::array<float, 12> world_mtx{};
    std::array<float, 12> tgen_mtx{};
    std::array<float, 12 * 8> bone_mtx{};
    std::array<float, 9 * 8> world_bone_rot{};
    std::array<float, 8> morph_weights{};
};

[[nodiscard]] inline float fast_rsqrt_pos(float x) noexcept {
#if PSP_GE_X86
    const __m128 vx = _mm_set_ss(x);
    const __m128 y0 = _mm_rsqrt_ss(vx);
    const float  y  = _mm_cvtss_f32(y0);
    return y * (1.5f - 0.5f * x * y * y);
#else
    return 1.0f / std::sqrt(x);
#endif
}

/// Direction, distance attenuation and N.L of all lights of a draw for one vertex. Every lane does exactly what the
/// one-light-at-a-time formula does, in the same order.
struct LightLanes {
    alignas(16) float x[4]{}, y[4]{}, z[4]{}, ka[4]{}, kb[4]{}, kc[4]{};
    alignas(16) uint32_t positional[4]{};
    // Results of eval().
    alignas(16) float lx[4], ly[4], lz[4], att[4], ndotl[4];

    explicit LightLanes(const PreparedVertexCtx& ctx) noexcept {
        for (uint32_t i = 0; i < ctx.active_light_count; ++i) {
            const PreparedLight& pl = ctx.prep_lights[i];
            x[i] = pl.x; y[i] = pl.y; z[i] = pl.z;
            ka[i] = pl.ka; kb[i] = pl.kb; kc[i] = pl.kc;
            positional[i] = (pl.ltype != 0u) ? 0xFFFFFFFFu : 0u;
        }
    }

    void eval(float wx, float wy, float wz, float nx, float ny, float nz) noexcept {
#if PSP_GE_X86
        const __m128 one = _mm_set1_ps(1.0f);
        const auto pick = [](__m128 m, __m128 a, __m128 b) noexcept { return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); };
        const __m128 px = _mm_load_ps(x), py = _mm_load_ps(y), pz = _mm_load_ps(z);
        const __m128 pos = _mm_load_ps(reinterpret_cast<const float*>(positional));
        const __m128 dx = _mm_sub_ps(px, _mm_set1_ps(wx)), dy = _mm_sub_ps(py, _mm_set1_ps(wy)), dz = _mm_sub_ps(pz, _mm_set1_ps(wz));
        const __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
        const __m128 far = _mm_cmpgt_ps(d2, _mm_set1_ps(1e-12f));
        const __m128 r0 = _mm_rsqrt_ps(d2); // same refinement as fast_rsqrt_pos
        const __m128 inv = _mm_mul_ps(r0, _mm_sub_ps(_mm_set1_ps(1.5f), _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5f), d2), r0), r0)));
        const __m128 dist = _mm_and_ps(far, _mm_mul_ps(d2, inv));
        const __m128 vx = pick(pos, _mm_and_ps(far, _mm_mul_ps(dx, inv)), px);
        const __m128 vy = pick(pos, _mm_and_ps(far, _mm_mul_ps(dy, inv)), py);
        const __m128 vz = pick(pos, pick(far, _mm_mul_ps(dz, inv), one), pz);
        const __m128 denom = _mm_add_ps(_mm_add_ps(_mm_load_ps(ka), _mm_mul_ps(_mm_load_ps(kb), dist)), _mm_mul_ps(_mm_load_ps(kc), d2));
        const __m128 fades = _mm_and_ps(pos, _mm_cmpgt_ps(denom, _mm_set1_ps(1e-6f)));
        _mm_store_ps(att, pick(fades, _mm_min_ps(_mm_div_ps(one, denom), one), one));
        _mm_store_ps(lx, vx); _mm_store_ps(ly, vy); _mm_store_ps(lz, vz);
        _mm_store_ps(ndotl, _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_set1_ps(nx), vx), _mm_mul_ps(_mm_set1_ps(ny), vy)), _mm_mul_ps(_mm_set1_ps(nz), vz)));
#else
        for (uint32_t i = 0; i < 4u; ++i) {
            const float dx = x[i] - wx, dy = y[i] - wy, dz = z[i] - wz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            const bool  far = d2 > 1e-12f, pos = positional[i] != 0u;
            const float inv = 1.0f / std::sqrt(far ? d2 : 1.0f);
            const float denom = ka[i] + kb[i] * (far ? d2 * inv : 0.0f) + kc[i] * d2;
            lx[i] = pos ? (far ? dx * inv : 0.0f) : x[i];
            ly[i] = pos ? (far ? dy * inv : 0.0f) : y[i];
            lz[i] = pos ? (far ? dz * inv : 1.0f) : z[i];
            att[i] = (pos && denom > 1e-6f) ? std::min(1.0f / denom, 1.0f) : 1.0f;
            ndotl[i] = nx * lx[i] + ny * ly[i] + nz * lz[i];
        }
#endif
    }
};

[[nodiscard]] inline float fast_pow_unit(float base, float exp) noexcept {
    if (exp <= 0.0f) return 1.0f;
    if (exp == 1.0f) return base;
    if (exp == 2.0f) return base * base;
    if (exp == 4.0f) {
        const float b2 = base * base;
        return b2 * b2;
    }
    if (exp <= 64.0f && std::floor(exp) == exp) {
        uint32_t e = static_cast<uint32_t>(exp);
        float res = 1.0f;
        float cur = base;
        while (e > 0u) {
            if (e & 1u) res *= cur;
            e >>= 1u;
            if (e > 0u) cur *= cur;
        }
        return res;
    }
    return (base > 1e-6f) ? std::exp2(exp * std::log2(base)) : 0.0f;
}

struct FastUnlitCtx {
    uint32_t tex_fmt, col_fmt, pos_fmt, c_sz, t_sz;
    uint32_t t_off, c_off, p_off, vertex_stride;
    const uint8_t* seq_vptr;
    float inv_tex_w, inv_tex_h, uscale, vscale, uoffset, voffset;
    uint32_t material_ambient;
    bool through;
};

template <uint32_t TexFmt, uint32_t ColFmt, uint32_t PosFmt, bool Through>
void decode_fast_unlit_range(const FastUnlitCtx& ctx, uint32_t start_i, uint32_t end_i,
                             psp_gfx::GeVertex* __restrict dst) noexcept {
    const uint8_t* ptr = ctx.seq_vptr + static_cast<size_t>(start_i) * ctx.vertex_stride;
    const uint32_t stride = ctx.vertex_stride;
    const uint32_t t_off  = ctx.t_off;
    const uint32_t c_off  = ctx.c_off;
    const uint32_t p_off  = ctx.p_off;
    const float inv_tw    = ctx.inv_tex_w;
    const float inv_th    = ctx.inv_tex_h;
    const float uscale    = ctx.uscale;
    const float vscale    = ctx.vscale;
    const float uoffset   = ctx.uoffset;
    const float voffset   = ctx.voffset;
    const uint32_t def_col = ctx.material_ambient;

    for (uint32_t i = start_i; i < end_i; ++i, ptr += stride) {
        psp_gfx::GeVertex gv{};
        gv.nx = 0.0f;
        gv.ny = 0.0f;
        gv.nz = 0.0f;
        gv.q  = 1.0f;

        if constexpr (TexFmt == 0) {
            gv.u = 0.0f;
            gv.v = 0.0f;
        } else if constexpr (TexFmt == 1) {
            const uint8_t* tp = ptr + t_off;
            if constexpr (Through) {
                gv.u = static_cast<float>(tp[0]) * inv_tw;
                gv.v = static_cast<float>(tp[1]) * inv_th;
            } else {
                gv.u = (static_cast<float>(tp[0]) * (1.0f / 128.0f)) * uscale + uoffset;
                gv.v = (static_cast<float>(tp[1]) * (1.0f / 128.0f)) * vscale + voffset;
            }
        } else if constexpr (TexFmt == 2) {
            const uint8_t* tp = ptr + t_off;
            const uint16_t ru = read_u16_unaligned(tp);
            const uint16_t rv = read_u16_unaligned(tp + 2);
            if constexpr (Through) {
                gv.u = static_cast<float>(static_cast<int16_t>(ru)) * inv_tw;
                gv.v = static_cast<float>(static_cast<int16_t>(rv)) * inv_th;
            } else {
                gv.u = (static_cast<float>(ru) * (1.0f / 32768.0f)) * uscale + uoffset;
                gv.v = (static_cast<float>(rv) * (1.0f / 32768.0f)) * vscale + voffset;
            }
        } else {
            const uint8_t* tp = ptr + t_off;
            const float fu = read_f32_unaligned(tp);
            const float fv = read_f32_unaligned(tp + 4);
            if constexpr (Through) {
                gv.u = fu * inv_tw;
                gv.v = fv * inv_th;
            } else {
                gv.u = fu * uscale + uoffset;
                gv.v = fv * vscale + voffset;
            }
        }

        if constexpr (ColFmt == 0) {
            gv.color = def_col;
        } else if constexpr (ColFmt == 4) {
            gv.color = decode_5650(read_u16_unaligned(ptr + c_off));
        } else if constexpr (ColFmt == 5) {
            gv.color = decode_5551(read_u16_unaligned(ptr + c_off));
        } else if constexpr (ColFmt == 6) {
            gv.color = decode_4444(read_u16_unaligned(ptr + c_off));
        } else {
            gv.color = read_u32_unaligned(ptr + c_off);
        }

        if constexpr (PosFmt == 0) {
            gv.x = 0.0f; gv.y = 0.0f; gv.z = 0.0f;
        } else if constexpr (PosFmt == 1) {
            const uint8_t* pp = ptr + p_off;
            const float px = static_cast<float>(static_cast<int8_t>(pp[0]));
            const float py = static_cast<float>(static_cast<int8_t>(pp[1]));
            const float pz = static_cast<float>(static_cast<int8_t>(pp[2]));
            if constexpr (Through) {
                gv.x = px; gv.y = py; gv.z = pz;
            } else {
                gv.x = px * (1.0f / 128.0f);
                gv.y = py * (1.0f / 128.0f);
                gv.z = pz * (1.0f / 128.0f);
            }
        } else if constexpr (PosFmt == 2) {
            const uint8_t* pp = ptr + p_off;
            const float px = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp)));
            const float py = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp + 2)));
            const uint16_t rz = read_u16_unaligned(pp + 4);
            if constexpr (Through) {
                gv.x = px; gv.y = py; gv.z = static_cast<float>(rz);
            } else {
                gv.x = px * (1.0f / 32768.0f);
                gv.y = py * (1.0f / 32768.0f);
                gv.z = static_cast<float>(static_cast<int16_t>(rz)) * (1.0f / 32768.0f);
            }
        } else {
            const uint8_t* pp = ptr + p_off;
            gv.x = read_f32_unaligned(pp);
            gv.y = read_f32_unaligned(pp + 4);
            gv.z = read_f32_unaligned(pp + 8);
        }

        dst[i] = gv;
    }
}

template <uint32_t TexFmt, uint32_t ColFmt, bool Through>
[[nodiscard]] bool dispatch_fast_unlit_pos(const FastUnlitCtx& ctx, uint32_t start_i, uint32_t end_i,
                                           psp_gfx::GeVertex* dst) noexcept {
    if (ctx.pos_fmt == 2u) {
        decode_fast_unlit_range<TexFmt, ColFmt, 2u, Through>(ctx, start_i, end_i, dst);
        return true;
    }
    if (ctx.pos_fmt == 3u) {
        decode_fast_unlit_range<TexFmt, ColFmt, 3u, Through>(ctx, start_i, end_i, dst);
        return true;
    }
    if (ctx.pos_fmt == 1u) {
        decode_fast_unlit_range<TexFmt, ColFmt, 1u, Through>(ctx, start_i, end_i, dst);
        return true;
    }
    return false;
}

template <uint32_t TexFmt, bool Through>
[[nodiscard]] bool dispatch_fast_unlit_col(const FastUnlitCtx& ctx, uint32_t start_i, uint32_t end_i,
                                           psp_gfx::GeVertex* dst) noexcept {
    if (ctx.c_sz == 0u) return dispatch_fast_unlit_pos<TexFmt, 0u, Through>(ctx, start_i, end_i, dst);
    switch (ctx.col_fmt) {
        case 4u: return dispatch_fast_unlit_pos<TexFmt, 4u, Through>(ctx, start_i, end_i, dst);
        case 5u: return dispatch_fast_unlit_pos<TexFmt, 5u, Through>(ctx, start_i, end_i, dst);
        case 6u: return dispatch_fast_unlit_pos<TexFmt, 6u, Through>(ctx, start_i, end_i, dst);
        case 7u: return dispatch_fast_unlit_pos<TexFmt, 7u, Through>(ctx, start_i, end_i, dst);
        default: return false;
    }
}

[[nodiscard]] bool try_decode_fast_unlit_range(const FastUnlitCtx& ctx, uint32_t start_i, uint32_t end_i,
                                               psp_gfx::GeVertex* dst) noexcept {
    if (ctx.through) {
        switch (ctx.tex_fmt) {
            case 0u: return dispatch_fast_unlit_col<0u, true>(ctx, start_i, end_i, dst);
            case 1u: return dispatch_fast_unlit_col<1u, true>(ctx, start_i, end_i, dst);
            case 2u: return dispatch_fast_unlit_col<2u, true>(ctx, start_i, end_i, dst);
            case 3u: return dispatch_fast_unlit_col<3u, true>(ctx, start_i, end_i, dst);
            default: return false;
        }
    }
    switch (ctx.tex_fmt) {
        case 0u: return dispatch_fast_unlit_col<0u, false>(ctx, start_i, end_i, dst);
        case 1u: return dispatch_fast_unlit_col<1u, false>(ctx, start_i, end_i, dst);
        case 2u: return dispatch_fast_unlit_col<2u, false>(ctx, start_i, end_i, dst);
        case 3u: return dispatch_fast_unlit_col<3u, false>(ctx, start_i, end_i, dst);
        default: return false;
    }
}

[[nodiscard]] bool try_decode_fast_unlit_range(const PreparedVertexCtx& ctx, uint32_t start_i, uint32_t end_i,
                                               psp_gfx::GeVertex* dst) noexcept {
    if (!ctx.seq_vptr || ctx.morph_cnt != 1u || ctx.w_sz != 0u || ctx.lighting_enable) {
        return false;
    }
    if (!ctx.through && ctx.tex_enable && ctx.tmap_mode != 0u) {
        return false;
    }
    if (!ctx.through && !ctx.tex_enable && ctx.t_sz != 0u && ctx.tmap_mode != 0u) {
        return false;
    }
    const FastUnlitCtx fctx{
        ctx.tex_fmt, ctx.col_fmt, ctx.pos_fmt, ctx.c_sz, ctx.t_sz,
        ctx.t_off, ctx.c_off, ctx.p_off, ctx.vertex_stride,
        ctx.seq_vptr, ctx.inv_tex_w, ctx.inv_tex_h,
        ctx.uscale, ctx.vscale, ctx.uoffset, ctx.voffset,
        ctx.material_ambient, ctx.through
    };
    return try_decode_fast_unlit_range(fctx, start_i, end_i, dst);
}

uint32_t decode_general_range(const PreparedVertexCtx& ctx, const GuestMemory& mem,
                              uint32_t start_i, uint32_t end_i,
                              psp_gfx::GeVertex* __restrict dst) noexcept {
    const uint32_t tex_fmt    = ctx.tex_fmt;
    const uint32_t col_fmt    = ctx.col_fmt;
    const uint32_t norm_fmt   = ctx.norm_fmt;
    const uint32_t pos_fmt    = ctx.pos_fmt;
    const uint32_t weight_fmt = ctx.weight_fmt;
    const uint32_t idx_fmt    = ctx.idx_fmt;
    const uint32_t weight_cnt = ctx.weight_cnt;
    const uint32_t morph_cnt  = ctx.morph_cnt;
    const bool     through    = ctx.through;
    const uint32_t w_sz = ctx.w_sz, t_sz = ctx.t_sz, c_sz = ctx.c_sz, n_sz = ctx.n_sz, p_sz = ctx.p_sz;
    const uint32_t w_off = ctx.w_off, t_off = ctx.t_off, c_off = ctx.c_off, n_off = ctx.n_off, p_off = ctx.p_off;
    const uint32_t one_morph_stride = ctx.one_morph_stride;
    const uint32_t vertex_stride    = ctx.vertex_stride;
    const float inv_tex_w = ctx.inv_tex_w, inv_tex_h = ctx.inv_tex_h;
    const uint8_t* const seq_vptr = ctx.seq_vptr;
    const uint8_t* const idx_ptr  = ctx.idx_ptr;

    auto decode_morph_target = [&](const uint8_t* target_ptr, float out_w[8],
                                   float& ou, float& ov,
                                   uint32_t& ocol_u32,
                                   float& or_, float& og, float& ob, float& oa,
                                   float& onx, float& ony, float& onz,
                                   float& ox, float& oy, float& oz,
                                   bool need_float_col) noexcept {
        if (w_sz) {
            const uint8_t* cur = target_ptr + w_off;
            for (uint32_t w_i = 0; w_i < weight_cnt && w_i < 8u; ++w_i) {
                if (weight_fmt == 1u) {
                    out_w[w_i] = static_cast<float>(cur[w_i]) * (1.0f / 128.0f);
                } else if (weight_fmt == 2u) {
                    out_w[w_i] = static_cast<float>(read_u16_unaligned(cur + w_i * 2u)) * (1.0f / 32768.0f);
                } else {
                    out_w[w_i] = read_f32_unaligned(cur + w_i * 4u);
                }
            }
        }
        if (t_sz) {
            const uint8_t* cur = target_ptr + t_off;
            if (tex_fmt == 1u) {
                const float u = static_cast<float>(cur[0]);
                const float v = static_cast<float>(cur[1]);
                ou = through ? (u * inv_tex_w) : (u * (1.0f / 128.0f));
                ov = through ? (v * inv_tex_h) : (v * (1.0f / 128.0f));
            } else if (tex_fmt == 2u) {
                const uint16_t ru = read_u16_unaligned(cur);
                const uint16_t rv = read_u16_unaligned(cur + 2);
                if (through) {
                    ou = static_cast<float>(static_cast<int16_t>(ru)) * inv_tex_w;
                    ov = static_cast<float>(static_cast<int16_t>(rv)) * inv_tex_h;
                } else {
                    ou = static_cast<float>(ru) * (1.0f / 32768.0f);
                    ov = static_cast<float>(rv) * (1.0f / 32768.0f);
                }
            } else {
                ou = read_f32_unaligned(cur);
                ov = read_f32_unaligned(cur + 4);
                if (through) {
                    ou *= inv_tex_w;
                    ov *= inv_tex_h;
                }
            }
        }
        if (c_sz) {
            const uint8_t* cur = target_ptr + c_off;
            uint32_t col = 0xFFFFFFFFu;
            if (col_fmt == 4u)      col = decode_5650(read_u16_unaligned(cur));
            else if (col_fmt == 5u) col = decode_5551(read_u16_unaligned(cur));
            else if (col_fmt == 6u) col = decode_4444(read_u16_unaligned(cur));
            else if (col_fmt == 7u) col = read_u32_unaligned(cur);
            ocol_u32 = col;
            if (need_float_col) {
                or_ = static_cast<float>(col & 0xFFu);
                og  = static_cast<float>((col >> 8) & 0xFFu);
                ob  = static_cast<float>((col >> 16) & 0xFFu);
                oa  = static_cast<float>((col >> 24) & 0xFFu);
            }
        } else {
            ocol_u32 = ctx.material_ambient;
            if (need_float_col) {
                or_ = static_cast<float>(ctx.material_ambient & 0xFFu);
                og  = static_cast<float>((ctx.material_ambient >> 8) & 0xFFu);
                ob  = static_cast<float>((ctx.material_ambient >> 16) & 0xFFu);
                oa  = static_cast<float>((ctx.material_ambient >> 24) & 0xFFu);
            }
        }
        if (n_sz) {
            const uint8_t* cur = target_ptr + n_off;
            if (norm_fmt == 1u) {
                onx = static_cast<float>(static_cast<int8_t>(cur[0])) * (1.0f / 128.0f);
                ony = static_cast<float>(static_cast<int8_t>(cur[1])) * (1.0f / 128.0f);
                onz = static_cast<float>(static_cast<int8_t>(cur[2])) * (1.0f / 128.0f);
            } else if (norm_fmt == 2u) {
                onx = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(cur))) * (1.0f / 32768.0f);
                ony = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(cur + 2))) * (1.0f / 32768.0f);
                onz = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(cur + 4))) * (1.0f / 32768.0f);
            } else {
                onx = read_f32_unaligned(cur);
                ony = read_f32_unaligned(cur + 4);
                onz = read_f32_unaligned(cur + 8);
            }
        }
        if (p_sz) {
            const uint8_t* cur = target_ptr + p_off;
            if (pos_fmt == 1u) {
                const float x = static_cast<float>(static_cast<int8_t>(cur[0]));
                const float y = static_cast<float>(static_cast<int8_t>(cur[1]));
                const float z = static_cast<float>(static_cast<int8_t>(cur[2]));
                ox = through ? x : (x * (1.0f / 128.0f));
                oy = through ? y : (y * (1.0f / 128.0f));
                oz = through ? z : (z * (1.0f / 128.0f));
            } else if (pos_fmt == 2u) {
                const float x = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(cur)));
                const float y = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(cur + 2)));
                const uint16_t rz = read_u16_unaligned(cur + 4);
                ox = through ? x : (x * (1.0f / 32768.0f));
                oy = through ? y : (y * (1.0f / 32768.0f));
                oz = through ? static_cast<float>(rz) : (static_cast<float>(static_cast<int16_t>(rz)) * (1.0f / 32768.0f));
            } else {
                ox = read_f32_unaligned(cur);
                oy = read_f32_unaligned(cur + 4);
                oz = read_f32_unaligned(cur + 8);
            }
        }
    };

    LightLanes lanes(ctx);
    uint32_t written = 0;
    for (uint32_t i = start_i; i < end_i; ++i) {
        uint32_t v_idx = i;
        if (idx_fmt == 1u && ctx.iaddr != 0u) {
            v_idx = idx_ptr ? idx_ptr[i] : mem.read8(ctx.iaddr + i);
        } else if (idx_fmt == 2u && ctx.iaddr != 0u) {
            v_idx = idx_ptr ? read_u16_unaligned(idx_ptr + i * 2u) : mem.read16(ctx.iaddr + i * 2u);
        }

        const uint8_t* base_ptr = nullptr;
        if (seq_vptr) {
            base_ptr = seq_vptr + static_cast<size_t>(v_idx) * vertex_stride;
        } else {
            const uint32_t base = ctx.vaddr + v_idx * vertex_stride;
            if (!mem.is_valid(base, vertex_stride)) {
                break;
            }
            base_ptr = mem.ptr(base);
        }

        psp_gfx::GeVertex gv;
        float weights[8]{};
        if (morph_cnt == 1u) {
            float dummy = 0.0f;
            uint32_t col_u32 = 0xFFFFFFFFu;
            decode_morph_target(base_ptr, weights, gv.u, gv.v, col_u32,
                                dummy, dummy, dummy, dummy,
                                gv.nx, gv.ny, gv.nz, gv.x, gv.y, gv.z, false);
            gv.color = col_u32;
        } else {
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
            gv.nx = gv.ny = gv.nz = 0.0f;
            for (uint32_t m = 0; m < morph_cnt; ++m) {
                const float mw = ctx.morph_weights[m];
                if (mw == 0.0f) continue;
                float tw[8]{}, tu = 0.0f, tv = 0.0f, tr = 0.0f, tg = 0.0f, tb = 0.0f, ta = 0.0f;
                float tnx = 0.0f, tny = 0.0f, tnz = 0.0f, tx = 0.0f, ty = 0.0f, tz = 0.0f;
                uint32_t dummy_col = 0;
                decode_morph_target(base_ptr + m * one_morph_stride, tw, tu, tv, dummy_col,
                                    tr, tg, tb, ta, tnx, tny, tnz, tx, ty, tz, true);
                for (uint32_t w_i = 0; w_i < weight_cnt && w_i < 8u; ++w_i) weights[w_i] += mw * tw[w_i];
                gv.u += mw * tu; gv.v += mw * tv;
                r += mw * tr; g += mw * tg; b += mw * tb; a += mw * ta;
                gv.nx += mw * tnx; gv.ny += mw * tny; gv.nz += mw * tnz;
                gv.x += mw * tx; gv.y += mw * ty; gv.z += mw * tz;
            }
            const uint32_t cr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(r + 0.5f), 0, 255));
            const uint32_t cg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(g + 0.5f), 0, 255));
            const uint32_t cb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(b + 0.5f), 0, 255));
            const uint32_t ca = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(a + 0.5f), 0, 255));
            gv.color = cr | (cg << 8) | (cb << 16) | (ca << 24);
        }
        if (!n_sz) {
            gv.nx = 0.0f; gv.ny = 0.0f; gv.nz = ctx.need_world_normal ? 1.0f : 0.0f;
        }

        if (p_sz && w_sz && !through) {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            float snx = 0.0f, sny = 0.0f, snz = 0.0f;
            const uint32_t cnt = std::min<uint32_t>(weight_cnt, 8u);
            for (uint32_t w_i = 0; w_i < cnt; ++w_i) {
                const float w = weights[w_i];
                if (w == 0.0f) continue;
                const float* m = &ctx.bone_mtx[w_i * 12u];
                sx += w * (m[0] * gv.x + m[3] * gv.y + m[6] * gv.z + m[9]);
                sy += w * (m[1] * gv.x + m[4] * gv.y + m[7] * gv.z + m[10]);
                sz += w * (m[2] * gv.x + m[5] * gv.y + m[8] * gv.z + m[11]);
                if (n_sz) {
                    snx += w * (m[0] * gv.nx + m[3] * gv.ny + m[6] * gv.nz);
                    sny += w * (m[1] * gv.nx + m[4] * gv.ny + m[7] * gv.nz);
                    snz += w * (m[2] * gv.nx + m[5] * gv.ny + m[8] * gv.nz);
                }
            }
            gv.x = sx;
            gv.y = sy;
            gv.z = sz;
            if (n_sz) {
                gv.nx = snx;
                gv.ny = sny;
                gv.nz = snz;
            }
        }
        float wnx = 0.0f, wny = 0.0f, wnz = 0.0f;
        if (ctx.need_world_normal) {
            const auto& wm = ctx.world_mtx;
            const float nsign = ctx.reverse_normal ? -1.0f : 1.0f;
            wnx = (wm[0] * gv.nx + wm[3] * gv.ny + wm[6] * gv.nz) * nsign;
            wny = (wm[1] * gv.nx + wm[4] * gv.ny + wm[7] * gv.nz) * nsign;
            wnz = (wm[2] * gv.nx + wm[5] * gv.ny + wm[8] * gv.nz) * nsign;
            const float nlen = std::sqrt(wnx * wnx + wny * wny + wnz * wnz);
            if (nlen > 1e-6f) {
                const float inv_n = 1.0f / nlen;
                wnx *= inv_n; wny *= inv_n; wnz *= inv_n;
            }
        }
        if (t_sz && !through && ctx.tmap_mode == 0u) {
            gv.u = gv.u * ctx.uscale + ctx.uoffset;
            gv.v = gv.v * ctx.vscale + ctx.voffset;
            gv.q = 1.0f;
        } else if (ctx.tex_enable && !through && ctx.tmap_mode == 1u) {
            float sx = gv.x, sy = gv.y, sz = gv.z;
            const float nsign = ctx.reverse_normal ? -1.0f : 1.0f;
            if (ctx.tmap_src == 1u) {
                sx = gv.u; sy = gv.v; sz = 0.0f;
            } else if (ctx.tmap_src == 2u) {
                const float len = std::sqrt(gv.nx * gv.nx + gv.ny * gv.ny + gv.nz * gv.nz);
                if (len > 1e-6f) {
                    const float inv_l = nsign / len;
                    sx = gv.nx * inv_l; sy = gv.ny * inv_l; sz = gv.nz * inv_l;
                } else {
                    sx = gv.nx * nsign; sy = gv.ny * nsign; sz = gv.nz * nsign;
                }
            } else if (ctx.tmap_src == 3u) {
                sx = gv.nx * nsign; sy = gv.ny * nsign; sz = gv.nz * nsign;
            }
            const auto& m = ctx.tgen_mtx;
            const float tu = m[0] * sx + m[3] * sy + m[6] * sz + m[9];
            const float tv = m[1] * sx + m[4] * sy + m[7] * sz + m[10];
            const float tw = m[2] * sx + m[5] * sy + m[8] * sz + m[11];
            gv.u = tu;
            gv.v = tv;
            gv.q = std::isfinite(tw) ? tw : 1.0f;
        } else if (ctx.tex_enable && !through && ctx.tmap_mode == 2u) {
            const float du = wnx * ctx.tshade_ux + wny * ctx.tshade_uy + wnz * ctx.tshade_uz;
            const float dv = wnx * ctx.tshade_vx + wny * ctx.tshade_vy + wnz * ctx.tshade_vz;
            gv.u = 0.5f + 0.5f * du;
            gv.v = 0.5f - 0.5f * dv;
            gv.q = 1.0f;
        } else {
            gv.q = 1.0f;
        }
        if (ctx.lighting_enable && !through) {
            const uint32_t mat_amb = ctx.mat_upd_amb ? gv.color : ctx.material_ambient;
            if (!ctx.any_light) {
                const uint32_t lr = std::min(255u, ((mat_amb & 0xFFu) * (ctx.ambient_col & 0xFFu) + 127u) / 255u + (ctx.material_emissive & 0xFFu));
                const uint32_t lg = std::min(255u, (((mat_amb >> 8) & 0xFFu) * ((ctx.ambient_col >> 8) & 0xFFu) + 127u) / 255u + ((ctx.material_emissive >> 8) & 0xFFu));
                const uint32_t lb = std::min(255u, (((mat_amb >> 16) & 0xFFu) * ((ctx.ambient_col >> 16) & 0xFFu) + 127u) / 255u + ((ctx.material_emissive >> 16) & 0xFFu));
                const uint32_t la = (((mat_amb >> 24) & 0xFFu) * ((ctx.ambient_col >> 24) & 0xFFu) + 127u) / 255u;
                gv.color = lr | (lg << 8) | (lb << 16) | (la << 24);
                gv.nx = 0.0f; gv.ny = 0.0f; gv.nz = 0.0f;
            } else {
                const float wx = ctx.any_pos_light ? (ctx.world_mtx[0] * gv.x + ctx.world_mtx[3] * gv.y + ctx.world_mtx[6] * gv.z + ctx.world_mtx[9]) : 0.0f;
                const float wy = ctx.any_pos_light ? (ctx.world_mtx[1] * gv.x + ctx.world_mtx[4] * gv.y + ctx.world_mtx[7] * gv.z + ctx.world_mtx[10]) : 0.0f;
                const float wz = ctx.any_pos_light ? (ctx.world_mtx[2] * gv.x + ctx.world_mtx[5] * gv.y + ctx.world_mtx[8] * gv.z + ctx.world_mtx[11]) : 0.0f;

                constexpr float kInv255 = 1.0f / 255.0f;
                const bool need_vcol = ctx.mat_upd_amb || ctx.mat_upd_diff || ctx.mat_upd_spec;
                const float vcol_r = need_vcol ? static_cast<float>(gv.color & 0xFFu) * kInv255 : 0.0f;
                const float vcol_g = need_vcol ? static_cast<float>((gv.color >> 8) & 0xFFu) * kInv255 : 0.0f;
                const float vcol_b = need_vcol ? static_cast<float>((gv.color >> 16) & 0xFFu) * kInv255 : 0.0f;
                const float ma_r = ctx.mat_upd_amb ? vcol_r : ctx.fix_amb_r;
                const float ma_g = ctx.mat_upd_amb ? vcol_g : ctx.fix_amb_g;
                const float ma_b = ctx.mat_upd_amb ? vcol_b : ctx.fix_amb_b;
                const float md_r = ctx.mat_upd_diff ? vcol_r : ctx.fix_diff_r;
                const float md_g = ctx.mat_upd_diff ? vcol_g : ctx.fix_diff_g;
                const float md_b = ctx.mat_upd_diff ? vcol_b : ctx.fix_diff_b;
                const float ms_r = ctx.mat_upd_spec ? vcol_r : ctx.fix_spec_r;
                const float ms_g = ctx.mat_upd_spec ? vcol_g : ctx.fix_spec_g;
                const float ms_b = ctx.mat_upd_spec ? vcol_b : ctx.fix_spec_b;

                float acc_r = ctx.base_emis_r + ma_r * ctx.amb_col_r;
                float acc_g = ctx.base_emis_g + ma_g * ctx.amb_col_g;
                float acc_b = ctx.base_emis_b + ma_b * ctx.amb_col_b;
                float spec_r = 0.0f, spec_g = 0.0f, spec_b = 0.0f;

                lanes.eval(wx, wy, wz, wnx, wny, wnz);
                for (uint32_t li = 0; li < ctx.active_light_count; ++li) {
                    const auto& pl = ctx.prep_lights[li];
                    const float lx = lanes.lx[li], ly = lanes.ly[li], lz = lanes.lz[li];
                    float att = lanes.att[li];
                    {
                        if (pl.ltype == 2u) {
                            const float scos = lx * pl.sx + ly * pl.sy + lz * pl.sz;
                            if (scos < pl.spot_cutoff || scos <= 0.0f) {
                                att = 0.0f;
                            } else if (pl.spot_exp > 0.0f) {
                                att *= fast_pow_unit(scos, pl.spot_exp);
                            }
                        }
                    }
                    if (att <= 0.0f) continue;

                    acc_r += att * pl.ar * ma_r;
                    acc_g += att * pl.ag * ma_g;
                    acc_b += att * pl.ab * ma_b;

                    const float ndotl = lanes.ndotl[li];
                    if (ndotl > 0.0f) {
                        const float df = (pl.lkind == 2u && ctx.material_spec_pow > 0.0f)
                            ? fast_pow_unit(ndotl, ctx.material_spec_pow)
                            : ((pl.lkind == 2u) ? 1.0f : ndotl);
                        const float adf = att * df;
                        acc_r += adf * pl.dr * md_r;
                        acc_g += adf * pl.dg * md_g;
                        acc_b += adf * pl.db * md_b;
                        if (pl.lkind == 1u || pl.lkind == 2u) {
                            float hx = lx + ctx.view_vx, hy = ly + ctx.view_vy, hz = lz + ctx.view_vz;
                            const float h2 = hx * hx + hy * hy + hz * hz;
                            if (h2 > 1e-12f) {
                                const float inv_h = fast_rsqrt_pos(h2);
                                hx *= inv_h; hy *= inv_h; hz *= inv_h;
                                const float ndoth = wnx * hx + wny * hy + wnz * hz;
                                if (ndoth > 0.0f) {
                                    const float sf = (ctx.material_spec_pow > 0.0f)
                                        ? fast_pow_unit(ndoth, ctx.material_spec_pow)
                                        : 1.0f;
                                    const float asf = att * sf;
                                    const float sr = asf * pl.sr * ms_r;
                                    const float sg = asf * pl.sg * ms_g;
                                    const float sb = asf * pl.sb * ms_b;
                                    if (ctx.light_mode == 1u) {
                                        spec_r += sr;
                                        spec_g += sg;
                                        spec_b += sb;
                                    } else {
                                        acc_r += sr;
                                        acc_g += sg;
                                        acc_b += sb;
                                    }
                                }
                            }
                        }
                    }
                }
                const uint32_t lr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_r * 255.0f + 0.5f), 0, 255));
                const uint32_t lg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_g * 255.0f + 0.5f), 0, 255));
                const uint32_t lb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_b * 255.0f + 0.5f), 0, 255));
                const uint32_t la = (((mat_amb >> 24) & 0xFFu) * ((ctx.ambient_col >> 24) & 0xFFu) + 127u) / 255u;
                gv.color = lr | (lg << 8) | (lb << 16) | (la << 24);
                if (ctx.light_mode == 1u) {
                    gv.nx = std::clamp(spec_r, 0.0f, 1.0f);
                    gv.ny = std::clamp(spec_g, 0.0f, 1.0f);
                    gv.nz = std::clamp(spec_b, 0.0f, 1.0f);
                } else {
                    gv.nx = 0.0f; gv.ny = 0.0f; gv.nz = 0.0f;
                }
            }
        } else {
            gv.nx = 0.0f; gv.ny = 0.0f; gv.nz = 0.0f;
        }
        dst[i] = gv;
        ++written;
    }
    return written;
}

[[nodiscard]] bool try_decode_fast_skinned_lit_range(const PreparedVertexCtx& ctx,
                                                     uint32_t start_i, uint32_t end_i,
                                                     psp_gfx::GeVertex* __restrict dst) noexcept {
    if (!ctx.seq_vptr || ctx.morph_cnt != 1u || ctx.idx_fmt != 0u || ctx.p_sz == 0u || ctx.through) {
        return false;
    }
    if (ctx.tex_enable && ctx.tmap_mode != 0u) {
        return false;
    }
    if (!ctx.tex_enable && ctx.t_sz != 0u && ctx.tmap_mode != 0u) {
        return false;
    }
    if (ctx.w_sz == 0u && !ctx.lighting_enable) {
        return false;
    }

    const uint32_t stride     = ctx.vertex_stride;
    const uint8_t* ptr        = ctx.seq_vptr + static_cast<size_t>(start_i) * stride;
    const uint32_t w_sz       = ctx.w_sz;
    const uint32_t w_fmt      = ctx.weight_fmt;
    const uint32_t w_cnt      = std::min<uint32_t>(ctx.weight_cnt, 8u);
    const uint32_t w_off      = ctx.w_off;
    const uint32_t t_sz       = ctx.t_sz;
    const uint32_t t_fmt      = ctx.tex_fmt;
    const uint32_t t_off      = ctx.t_off;
    const uint32_t c_sz       = ctx.c_sz;
    const uint32_t c_fmt      = ctx.col_fmt;
    const uint32_t c_off      = ctx.c_off;
    const uint32_t n_sz       = ctx.n_sz;
    const uint32_t n_fmt      = ctx.norm_fmt;
    const uint32_t n_off      = ctx.n_off;
    const uint32_t p_fmt      = ctx.pos_fmt;
    const uint32_t p_off      = ctx.p_off;
    const float    uscale     = ctx.uscale;
    const float    vscale     = ctx.vscale;
    const float    uoffset    = ctx.uoffset;
    const float    voffset    = ctx.voffset;
    const uint32_t def_col    = ctx.material_ambient;
    const bool     lit_en     = ctx.lighting_enable;
    const bool     any_light  = ctx.any_light;
    const bool     need_wn    = ctx.need_world_normal;
    const bool     has_pos_l  = ctx.any_pos_light;
    const bool     has_spec_l = ctx.any_spec_light;
    const bool     need_vcol  = ctx.mat_upd_amb || ctx.mat_upd_diff || ctx.mat_upd_spec;
    const uint32_t nlights    = ctx.active_light_count;
    const float    nsign      = ctx.reverse_normal ? -1.0f : 1.0f;
    const float*   wm         = ctx.world_mtx.data();

#if PSP_GE_X86
    alignas(16) __m128 bc0[8], bc1[8], bc2[8], bc3[8];
    alignas(16) __m128 br0[8], br1[8], br2[8];
    if (w_sz > 0u) {
        for (uint32_t w_i = 0; w_i < w_cnt; ++w_i) {
            const float* m = &ctx.bone_mtx[w_i * 12u];
            bc0[w_i] = _mm_set_ps(0.0f, m[2],  m[1],  m[0]);
            bc1[w_i] = _mm_set_ps(0.0f, m[5],  m[4],  m[3]);
            bc2[w_i] = _mm_set_ps(0.0f, m[8],  m[7],  m[6]);
            bc3[w_i] = _mm_set_ps(0.0f, m[11], m[10], m[9]);
            if (need_wn) {
                const float* r = &ctx.world_bone_rot[w_i * 9u];
                br0[w_i] = _mm_set_ps(0.0f, r[2], r[1], r[0]);
                br1[w_i] = _mm_set_ps(0.0f, r[5], r[4], r[3]);
                br2[w_i] = _mm_set_ps(0.0f, r[8], r[7], r[6]);
            }
        }
    }
#endif

    const bool fast_fixed_dir_diff = lit_en && any_light && !has_pos_l && !has_spec_l && !need_vcol;
    float base_r255 = 0.0f, base_g255 = 0.0f, base_b255 = 0.0f;
    float l_x[4]{}, l_y[4]{}, l_z[4]{};
    float l_dr255[4]{}, l_dg255[4]{}, l_db255[4]{};
    uint32_t fixed_la_shifted = 0u;
    if (fast_fixed_dir_diff) {
        float ar_sum = ctx.amb_col_r, ag_sum = ctx.amb_col_g, ab_sum = ctx.amb_col_b;
        for (uint32_t li = 0; li < nlights; ++li) {
            const auto& pl = ctx.prep_lights[li];
            l_x[li] = pl.x; l_y[li] = pl.y; l_z[li] = pl.z;
            ar_sum += pl.ar; ag_sum += pl.ag; ab_sum += pl.ab;
            l_dr255[li] = pl.dr * ctx.fix_diff_r * 255.0f;
            l_dg255[li] = pl.dg * ctx.fix_diff_g * 255.0f;
            l_db255[li] = pl.db * ctx.fix_diff_b * 255.0f;
        }
        base_r255 = (ctx.base_emis_r + ctx.fix_amb_r * ar_sum) * 255.0f + 0.5f;
        base_g255 = (ctx.base_emis_g + ctx.fix_amb_g * ag_sum) * 255.0f + 0.5f;
        base_b255 = (ctx.base_emis_b + ctx.fix_amb_b * ab_sum) * 255.0f + 0.5f;
        fixed_la_shifted = ((((ctx.material_ambient >> 24) & 0xFFu) * ((ctx.ambient_col >> 24) & 0xFFu) + 127u) / 255u) << 24;
    }

    LightLanes lanes(ctx);
    for (uint32_t i = start_i; i < end_i; ++i, ptr += stride) {
        psp_gfx::GeVertex gv{};
        gv.q = 1.0f;

        if (t_sz) {
            const uint8_t* tp = ptr + t_off;
            float u = 0.0f, v = 0.0f;
            if (t_fmt == 1u) {
                u = static_cast<float>(tp[0]) * (1.0f / 128.0f);
                v = static_cast<float>(tp[1]) * (1.0f / 128.0f);
            } else if (t_fmt == 2u) {
                u = static_cast<float>(read_u16_unaligned(tp)) * (1.0f / 32768.0f);
                v = static_cast<float>(read_u16_unaligned(tp + 2)) * (1.0f / 32768.0f);
            } else {
                u = read_f32_unaligned(tp);
                v = read_f32_unaligned(tp + 4);
            }
            gv.u = u * uscale + uoffset;
            gv.v = v * vscale + voffset;
        }

        uint32_t vcol = def_col;
        if (c_sz) {
            const uint8_t* cp = ptr + c_off;
            if (c_fmt == 4u)      vcol = decode_5650(read_u16_unaligned(cp));
            else if (c_fmt == 5u) vcol = decode_5551(read_u16_unaligned(cp));
            else if (c_fmt == 6u) vcol = decode_4444(read_u16_unaligned(cp));
            else if (c_fmt == 7u) vcol = read_u32_unaligned(cp);
        }
        gv.color = vcol;

        float lnx = 0.0f, lny = 0.0f, lnz = need_wn ? 1.0f : 0.0f;
        if (n_sz) {
            const uint8_t* np = ptr + n_off;
            if (n_fmt == 1u) {
                lnx = static_cast<float>(static_cast<int8_t>(np[0])) * (1.0f / 128.0f);
                lny = static_cast<float>(static_cast<int8_t>(np[1])) * (1.0f / 128.0f);
                lnz = static_cast<float>(static_cast<int8_t>(np[2])) * (1.0f / 128.0f);
            } else if (n_fmt == 2u) {
                lnx = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(np))) * (1.0f / 32768.0f);
                lny = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(np + 2))) * (1.0f / 32768.0f);
                lnz = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(np + 4))) * (1.0f / 32768.0f);
            } else {
                lnx = read_f32_unaligned(np);
                lny = read_f32_unaligned(np + 4);
                lnz = read_f32_unaligned(np + 8);
            }
        }

        float px = 0.0f, py = 0.0f, pz = 0.0f;
        {
            const uint8_t* pp = ptr + p_off;
            if (p_fmt == 1u) {
                px = static_cast<float>(static_cast<int8_t>(pp[0])) * (1.0f / 128.0f);
                py = static_cast<float>(static_cast<int8_t>(pp[1])) * (1.0f / 128.0f);
                pz = static_cast<float>(static_cast<int8_t>(pp[2])) * (1.0f / 128.0f);
            } else if (p_fmt == 2u) {
                px = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp))) * (1.0f / 32768.0f);
                py = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp + 2))) * (1.0f / 32768.0f);
                pz = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp + 4))) * (1.0f / 32768.0f);
            } else {
                px = read_f32_unaligned(pp);
                py = read_f32_unaligned(pp + 4);
                pz = read_f32_unaligned(pp + 8);
            }
        }

        float wnx = 0.0f, wny = 0.0f, wnz = 0.0f;
        if (w_sz > 0u) {
            const uint8_t* wp = ptr + w_off;
#if PSP_GE_X86
            __m128 spos = _mm_setzero_ps();
            __m128 snrm = _mm_setzero_ps();
            const __m128 vx = _mm_set1_ps(px);
            const __m128 vy = _mm_set1_ps(py);
            const __m128 vz = _mm_set1_ps(pz);
            const __m128 vnx = _mm_set1_ps(lnx);
            const __m128 vny = _mm_set1_ps(lny);
            const __m128 vnz = _mm_set1_ps(lnz);
            for (uint32_t w_i = 0; w_i < w_cnt; ++w_i) {
                float w = 0.0f;
                if (w_fmt == 1u)      w = static_cast<float>(wp[w_i]) * (1.0f / 128.0f);
                else if (w_fmt == 2u) w = static_cast<float>(read_u16_unaligned(wp + w_i * 2u)) * (1.0f / 32768.0f);
                else                  w = read_f32_unaligned(wp + w_i * 4u);
                if (w == 0.0f) continue;
                const __m128 vw = _mm_set1_ps(w);
                __m128 pacc = _mm_add_ps(_mm_mul_ps(bc0[w_i], vx), _mm_mul_ps(bc1[w_i], vy));
                pacc = _mm_add_ps(pacc, _mm_mul_ps(bc2[w_i], vz));
                pacc = _mm_add_ps(pacc, bc3[w_i]);
                spos = _mm_add_ps(spos, _mm_mul_ps(vw, pacc));
                if (need_wn) {
                    __m128 nacc = _mm_add_ps(_mm_mul_ps(br0[w_i], vnx), _mm_mul_ps(br1[w_i], vny));
                    nacc = _mm_add_ps(nacc, _mm_mul_ps(br2[w_i], vnz));
                    snrm = _mm_add_ps(snrm, _mm_mul_ps(vw, nacc));
                }
            }
            alignas(16) float p_arr[4]{};
            _mm_store_ps(p_arr, spos);
            gv.x = p_arr[0]; gv.y = p_arr[1]; gv.z = p_arr[2];
            if (need_wn) {
                alignas(16) float n_arr[4]{};
                _mm_store_ps(n_arr, snrm);
                wnx = n_arr[0]; wny = n_arr[1]; wnz = n_arr[2];
                const float n2 = wnx * wnx + wny * wny + wnz * wnz;
                if (n2 > 1e-12f) {
                    const float inv_n = fast_rsqrt_pos(n2);
                    wnx *= inv_n; wny *= inv_n; wnz *= inv_n;
                }
            }
#else
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            for (uint32_t w_i = 0; w_i < w_cnt; ++w_i) {
                float w = 0.0f;
                if (w_fmt == 1u)      w = static_cast<float>(wp[w_i]) * (1.0f / 128.0f);
                else if (w_fmt == 2u) w = static_cast<float>(read_u16_unaligned(wp + w_i * 2u)) * (1.0f / 32768.0f);
                else                  w = read_f32_unaligned(wp + w_i * 4u);
                if (w == 0.0f) continue;
                const float* m = &ctx.bone_mtx[w_i * 12u];
                sx += w * (m[0] * px + m[3] * py + m[6] * pz + m[9]);
                sy += w * (m[1] * px + m[4] * py + m[7] * pz + m[10]);
                sz += w * (m[2] * px + m[5] * py + m[8] * pz + m[11]);
                if (need_wn) {
                    const float* r = &ctx.world_bone_rot[w_i * 9u];
                    wnx += w * (r[0] * lnx + r[3] * lny + r[6] * lnz);
                    wny += w * (r[1] * lnx + r[4] * lny + r[7] * lnz);
                    wnz += w * (r[2] * lnx + r[5] * lny + r[8] * lnz);
                }
            }
            gv.x = sx; gv.y = sy; gv.z = sz;
            if (need_wn) {
                const float n2 = wnx * wnx + wny * wny + wnz * wnz;
                if (n2 > 1e-12f) {
                    const float inv_n = fast_rsqrt_pos(n2);
                    wnx *= inv_n; wny *= inv_n; wnz *= inv_n;
                }
            }
#endif
        } else {
            gv.x = px; gv.y = py; gv.z = pz;
            if (need_wn) {
                wnx = (wm[0] * lnx + wm[3] * lny + wm[6] * lnz) * nsign;
                wny = (wm[1] * lnx + wm[4] * lny + wm[7] * lnz) * nsign;
                wnz = (wm[2] * lnx + wm[5] * lny + wm[8] * lnz) * nsign;
                const float n2 = wnx * wnx + wny * wny + wnz * wnz;
                if (n2 > 1e-12f) {
                    const float inv_n = fast_rsqrt_pos(n2);
                    wnx *= inv_n; wny *= inv_n; wnz *= inv_n;
                }
            }
        }

        if (lit_en) {
            const uint32_t mat_amb = ctx.mat_upd_amb ? gv.color : ctx.material_ambient;
            if (!any_light) {
                const uint32_t lr = std::min(255u, ((mat_amb & 0xFFu) * (ctx.ambient_col & 0xFFu) + 127u) / 255u + (ctx.material_emissive & 0xFFu));
                const uint32_t lg = std::min(255u, (((mat_amb >> 8) & 0xFFu) * ((ctx.ambient_col >> 8) & 0xFFu) + 127u) / 255u + ((ctx.material_emissive >> 8) & 0xFFu));
                const uint32_t lb = std::min(255u, (((mat_amb >> 16) & 0xFFu) * ((ctx.ambient_col >> 16) & 0xFFu) + 127u) / 255u + ((ctx.material_emissive >> 16) & 0xFFu));
                const uint32_t la = (((mat_amb >> 24) & 0xFFu) * ((ctx.ambient_col >> 24) & 0xFFu) + 127u) / 255u;
                gv.color = lr | (lg << 8) | (lb << 16) | (la << 24);
            } else if (fast_fixed_dir_diff) {
                float r255 = base_r255;
                float g255 = base_g255;
                float b255 = base_b255;
                for (uint32_t li = 0; li < nlights; ++li) {
                    const float d = std::max(0.0f, wnx * l_x[li] + wny * l_y[li] + wnz * l_z[li]);
                    r255 += d * l_dr255[li];
                    g255 += d * l_dg255[li];
                    b255 += d * l_db255[li];
                }
                const uint32_t lr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(r255), 0, 255));
                const uint32_t lg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(g255), 0, 255));
                const uint32_t lb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(b255), 0, 255));
                gv.color = lr | (lg << 8) | (lb << 16) | fixed_la_shifted;
            } else {
                const float wx = has_pos_l ? (wm[0] * gv.x + wm[3] * gv.y + wm[6] * gv.z + wm[9]) : 0.0f;
                const float wy = has_pos_l ? (wm[1] * gv.x + wm[4] * gv.y + wm[7] * gv.z + wm[10]) : 0.0f;
                const float wz = has_pos_l ? (wm[2] * gv.x + wm[5] * gv.y + wm[8] * gv.z + wm[11]) : 0.0f;

                constexpr float kInv255 = 1.0f / 255.0f;
                const float vcol_r = need_vcol ? static_cast<float>(gv.color & 0xFFu) * kInv255 : 0.0f;
                const float vcol_g = need_vcol ? static_cast<float>((gv.color >> 8) & 0xFFu) * kInv255 : 0.0f;
                const float vcol_b = need_vcol ? static_cast<float>((gv.color >> 16) & 0xFFu) * kInv255 : 0.0f;
                const float ma_r = ctx.mat_upd_amb ? vcol_r : ctx.fix_amb_r;
                const float ma_g = ctx.mat_upd_amb ? vcol_g : ctx.fix_amb_g;
                const float ma_b = ctx.mat_upd_amb ? vcol_b : ctx.fix_amb_b;
                const float md_r = ctx.mat_upd_diff ? vcol_r : ctx.fix_diff_r;
                const float md_g = ctx.mat_upd_diff ? vcol_g : ctx.fix_diff_g;
                const float md_b = ctx.mat_upd_diff ? vcol_b : ctx.fix_diff_b;
                const float ms_r = has_spec_l ? (ctx.mat_upd_spec ? vcol_r : ctx.fix_spec_r) : 0.0f;
                const float ms_g = has_spec_l ? (ctx.mat_upd_spec ? vcol_g : ctx.fix_spec_g) : 0.0f;
                const float ms_b = has_spec_l ? (ctx.mat_upd_spec ? vcol_b : ctx.fix_spec_b) : 0.0f;

                float acc_r = ctx.base_emis_r + ma_r * ctx.amb_col_r;
                float acc_g = ctx.base_emis_g + ma_g * ctx.amb_col_g;
                float acc_b = ctx.base_emis_b + ma_b * ctx.amb_col_b;
                float spec_r = 0.0f, spec_g = 0.0f, spec_b = 0.0f;

                lanes.eval(wx, wy, wz, wnx, wny, wnz);
                for (uint32_t li = 0; li < nlights; ++li) {
                    const auto& pl = ctx.prep_lights[li];
                    const float lx = lanes.lx[li], ly = lanes.ly[li], lz = lanes.lz[li];
                    float att = lanes.att[li];
                    {
                        if (pl.ltype == 2u) {
                            const float scos = lx * pl.sx + ly * pl.sy + lz * pl.sz;
                            if (scos < pl.spot_cutoff || scos <= 0.0f) {
                                att = 0.0f;
                            } else if (pl.spot_exp > 0.0f) {
                                att *= fast_pow_unit(scos, pl.spot_exp);
                            }
                        }
                    }
                    if (att <= 0.0f) continue;

                    acc_r += att * pl.ar * ma_r;
                    acc_g += att * pl.ag * ma_g;
                    acc_b += att * pl.ab * ma_b;

                    const float ndotl = lanes.ndotl[li];
                    if (ndotl > 0.0f) {
                        const float df = (pl.lkind == 2u && ctx.material_spec_pow > 0.0f)
                            ? fast_pow_unit(ndotl, ctx.material_spec_pow)
                            : ((pl.lkind == 2u) ? 1.0f : ndotl);
                        const float adf = att * df;
                        acc_r += adf * pl.dr * md_r;
                        acc_g += adf * pl.dg * md_g;
                        acc_b += adf * pl.db * md_b;
                        if (pl.lkind == 1u || pl.lkind == 2u) {
                            float hx = lx + ctx.view_vx, hy = ly + ctx.view_vy, hz = lz + ctx.view_vz;
                            const float h2 = hx * hx + hy * hy + hz * hz;
                            if (h2 > 1e-12f) {
                                const float inv_h = fast_rsqrt_pos(h2);
                                hx *= inv_h; hy *= inv_h; hz *= inv_h;
                                const float ndoth = wnx * hx + wny * hy + wnz * hz;
                                if (ndoth > 0.0f) {
                                    const float sf = (ctx.material_spec_pow > 0.0f)
                                        ? fast_pow_unit(ndoth, ctx.material_spec_pow)
                                        : 1.0f;
                                    const float asf = att * sf;
                                    const float sr = asf * pl.sr * ms_r;
                                    const float sg = asf * pl.sg * ms_g;
                                    const float sb = asf * pl.sb * ms_b;
                                    if (ctx.light_mode == 1u) {
                                        spec_r += sr;
                                        spec_g += sg;
                                        spec_b += sb;
                                    } else {
                                        acc_r += sr;
                                        acc_g += sg;
                                        acc_b += sb;
                                    }
                                }
                            }
                        }
                    }
                }
                const uint32_t lr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_r * 255.0f + 0.5f), 0, 255));
                const uint32_t lg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_g * 255.0f + 0.5f), 0, 255));
                const uint32_t lb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(acc_b * 255.0f + 0.5f), 0, 255));
                const uint32_t la = (((mat_amb >> 24) & 0xFFu) * ((ctx.ambient_col >> 24) & 0xFFu) + 127u) / 255u;
                gv.color = lr | (lg << 8) | (lb << 16) | (la << 24);
                if (ctx.light_mode == 1u) {
                    gv.nx = std::clamp(spec_r, 0.0f, 1.0f);
                    gv.ny = std::clamp(spec_g, 0.0f, 1.0f);
                    gv.nz = std::clamp(spec_b, 0.0f, 1.0f);
                }
            }
        }
        dst[i] = gv;
    }
    return true;
}

void decode_vertex_range(const PreparedVertexCtx& ctx, const GuestMemory& mem,
                         uint32_t start_i, uint32_t end_i,
                         psp_gfx::GeVertex* dst) noexcept {
    if (start_i >= end_i) return;
    if (try_decode_fast_unlit_range(ctx, start_i, end_i, dst)) {
        return;
    }
    if (try_decode_fast_skinned_lit_range(ctx, start_i, end_i, dst)) {
        return;
    }
    const uint32_t written = decode_general_range(ctx, mem, start_i, end_i, dst);
    std::fill(dst + start_i + written, dst + end_i, psp_gfx::GeVertex{}); // unreadable vertices
}

class GeVertexWorkerPool {
public:
    GeVertexWorkerPool() = default;
    ~GeVertexWorkerPool() { shutdown(); }

    void ensure_started() {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(init_mtx_);
        if (started_.load(std::memory_order_relaxed)) return;
        const unsigned hc = std::thread::hardware_concurrency();
        const uint32_t nw = std::min<uint32_t>((hc > 1u) ? (hc - 1u) : 0u, 4u);
        num_workers_ = nw;
        stop_.store(false, std::memory_order_relaxed);
        workers_.reserve(nw);
        for (uint32_t wi = 0; wi < nw; ++wi) {
            workers_.emplace_back([this, wi]() { worker_loop(wi + 1u); });
        }
        if (nw > 0u && !atexit_registered_) {
            atexit_registered_ = true;
            std::atexit([]() { instance().shutdown(); });
        }
        started_.store(true, std::memory_order_release);
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(init_mtx_);
        if (!started_.load(std::memory_order_relaxed)) return;
        {
            std::lock_guard<std::mutex> jlk(job_mtx_);
            stop_.store(true, std::memory_order_release);
        }
        job_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        num_workers_ = 0u;
        started_.store(false, std::memory_order_release);
    }

    [[nodiscard]] uint32_t max_threads() const noexcept {
        return num_workers_ + 1u;
    }

    void parallel_decode(const PreparedVertexCtx& ctx, const GuestMemory& mem,
                         uint32_t count, psp_gfx::GeVertex* dst, uint32_t desired_threads) {
        ensure_started();
        const uint32_t total_threads = std::min<uint32_t>(desired_threads, num_workers_ + 1u);
        if (total_threads <= 1u || stop_.load(std::memory_order_relaxed)) {
            decode_vertex_range(ctx, mem, 0u, count, dst);
            return;
        }
        const uint32_t used_workers = total_threads - 1u;
        current_job_ = {&ctx, &mem, dst, count, total_threads};
        active_workers_.store(used_workers, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(job_mtx_);
            job_seq_.fetch_add(1u, std::memory_order_release);
        }
        job_cv_.notify_all();

        const uint32_t end0 = static_cast<uint32_t>(static_cast<uint64_t>(count) / total_threads);
        decode_vertex_range(ctx, mem, 0u, end0, dst);

        while (active_workers_.load(std::memory_order_acquire) != 0u) {
            cpu_relax();
        }
    }

    static GeVertexWorkerPool& instance() {
        static GeVertexWorkerPool pool;
        return pool;
    }

private:
    struct Job {
        const PreparedVertexCtx* ctx = nullptr;
        const GuestMemory* mem = nullptr;
        psp_gfx::GeVertex* dst = nullptr;
        uint32_t count = 0;
        uint32_t total_threads = 1;
    };

    static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen_seq = 0;
        while (true) {
            uint64_t cur_seq = job_seq_.load(std::memory_order_acquire);
            if (cur_seq == seen_seq) {
                for (int s = 0; s < 2048 && cur_seq == seen_seq && !stop_.load(std::memory_order_relaxed); ++s) {
                    cpu_relax();
                    cur_seq = job_seq_.load(std::memory_order_acquire);
                }
                if (cur_seq == seen_seq) {
                    std::unique_lock<std::mutex> lk(job_mtx_);
                    job_cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_relaxed) ||
                               job_seq_.load(std::memory_order_acquire) != seen_seq;
                    });
                    if (stop_.load(std::memory_order_relaxed)) break;
                    cur_seq = job_seq_.load(std::memory_order_acquire);
                }
            }
            seen_seq = cur_seq;
            if (stop_.load(std::memory_order_relaxed)) break;
            const Job j = current_job_;
            if (tid < j.total_threads) {
                const uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(j.count) * tid) / j.total_threads);
                const uint32_t end   = static_cast<uint32_t>((static_cast<uint64_t>(j.count) * (tid + 1u)) / j.total_threads);
                if (start < end) {
                    decode_vertex_range(*j.ctx, *j.mem, start, end, j.dst);
                }
                active_workers_.fetch_sub(1u, std::memory_order_release);
            }
        }
    }

    std::mutex init_mtx_;
    std::mutex job_mtx_;
    std::condition_variable job_cv_;
    std::vector<std::thread> workers_;
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_seq_{0};
    std::atomic<uint32_t> active_workers_{0};
    uint32_t num_workers_ = 0;
    bool atexit_registered_ = false;
    Job current_job_{};
};

void decode_vertices(GeHardwareState& hw, const GuestMemory& mem, uint32_t count,
                     psp_gfx::GeVertexBuffer& out) {
    out.clear();
    if (count == 0 || hw.vaddr == 0) return;
    const auto dv_t0 = is_ge_prof_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct DvScope {
        std::chrono::steady_clock::time_point t0;
        psp_gfx::GeVertexBuffer& out;
        ~DvScope() {
            if (is_ge_prof_enabled()) {
                g_ge_prof.decode_v_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                g_ge_prof.decode_v_cnt += out.size();
            }
        }
    } dv_scope{dv_t0, out};

    const uint32_t vt = hw.vtype;
    const uint32_t tex_fmt    = (vt >> 0) & 3u;
    const uint32_t col_fmt    = (vt >> 2) & 7u;
    const uint32_t norm_fmt   = (vt >> 5) & 3u;
    const uint32_t pos_fmt    = (vt >> 7) & 3u;
    const uint32_t weight_fmt = (vt >> 9) & 3u;
    const uint32_t idx_fmt    = (vt >> 11) & 3u;
    const uint32_t weight_cnt = (weight_fmt != 0u) ? (((vt >> 14) & 7u) + 1u) : 0u;
    const uint32_t morph_cnt  = ((vt >> 18) & 7u) + 1u;
    const bool     through    = (vt & (1u << 23)) != 0u;

    static constexpr uint32_t size_table[4] = {0, 1, 2, 4};
    uint32_t max_align = 1;
    auto track_align = [&](uint32_t a) {
        if (a > max_align) max_align = a;
    };

    const uint32_t w_sz = size_table[weight_fmt];
    const uint32_t t_sz = size_table[tex_fmt];
    const uint32_t n_sz = size_table[norm_fmt];
    const uint32_t p_sz = size_table[pos_fmt];
    uint32_t c_sz = 0;
    uint32_t c_align = 1;
    if (col_fmt >= 4u && col_fmt <= 6u) { c_sz = 2u; c_align = 2u; }
    else if (col_fmt == 7u)             { c_sz = 4u; c_align = 4u; }

    track_align(w_sz ? w_sz : 1u);
    track_align(t_sz ? t_sz : 1u);
    track_align(c_align);
    track_align(n_sz ? n_sz : 1u);
    track_align(p_sz ? p_sz : 1u);

    uint32_t v_off = 0;
    uint32_t w_off = 0, t_off = 0, c_off = 0, n_off = 0, p_off = 0;
    if (w_sz) { v_off = align_up(v_off, w_sz); w_off = v_off; v_off += w_sz * weight_cnt; }
    if (t_sz) { v_off = align_up(v_off, t_sz); t_off = v_off; v_off += t_sz * 2u; }
    if (c_sz) { v_off = align_up(v_off, c_align); c_off = v_off; v_off += c_sz; }
    if (n_sz) { v_off = align_up(v_off, n_sz); n_off = v_off; v_off += n_sz * 3u; }
    if (p_sz) { v_off = align_up(v_off, p_sz); p_off = v_off; v_off += p_sz * 3u; }
    const uint32_t one_morph_stride = align_up(v_off, max_align);
    const uint32_t vertex_stride    = one_morph_stride * morph_cnt;
    if (vertex_stride == 0u) return;

    const size_t seq_bytes = static_cast<size_t>(count) * vertex_stride;
    const uint8_t* seq_vptr = (idx_fmt == 0u && seq_bytes <= 0x10000000ull && mem.is_valid(hw.vaddr, static_cast<uint32_t>(seq_bytes)))
        ? mem.ptr(hw.vaddr) : nullptr;
    const uint8_t* idx_ptr  = (idx_fmt != 0u && hw.iaddr != 0u && mem.is_valid(hw.iaddr, count * ((idx_fmt == 2u) ? 2u : 1u)))
        ? mem.ptr(hw.iaddr) : nullptr;

    const bool any_light = hw.lighting_enable && !through &&
                           (hw.light_enable[0] || hw.light_enable[1] || hw.light_enable[2] || hw.light_enable[3]);
    const bool heavy_vtx = any_light || (w_sz > 0u && p_sz > 0u && !through) || (morph_cnt > 1u);

    static const uint32_t detected_hw_threads = []() noexcept -> uint32_t {
        return std::max(1u, std::thread::hardware_concurrency());
    }();
    const uint32_t unlit_par_thresh = (detected_hw_threads >= 2u)
        ? std::max<uint32_t>(3072u, 12288u / detected_hw_threads)
        : UINT32_MAX;

    // Zero-overhead fast path for small/medium sequential draws below the parallel threshold: unlit, or lit with
    // every light off (most of the level geometry), where only the ambient term is left.
    const bool ambient_only = hw.lighting_enable && !any_light && !through;
    if (seq_vptr != nullptr && morph_cnt == 1u && w_sz == 0u && (!hw.lighting_enable || ambient_only) &&
        (through || !hw.tex_enable || hw.tmap_mode == 0u) &&
        !(!through && !hw.tex_enable && t_sz != 0u && hw.tmap_mode != 0u) &&
        count < unlit_par_thresh) {
        const uint32_t tex_w = canonical_tex_dim(hw.tex_size[0]);
        const uint32_t tex_h = canonical_tex_dim(hw.tex_size[0] >> 8);
        const FastUnlitCtx fast_ctx{
            tex_fmt, col_fmt, pos_fmt, c_sz, t_sz,
            t_off, c_off, p_off, vertex_stride,
            seq_vptr, 1.0f / static_cast<float>(tex_w), 1.0f / static_cast<float>(tex_h),
            hw.uscale, hw.vscale, hw.uoffset, hw.voffset,
            hw.material_ambient, through
        };
        out.resize(count);
        if (try_decode_fast_unlit_range(fast_ctx, 0u, count, out.data())) {
            if (ambient_only) {
                const uint32_t amb = hw.ambient_col, emi = hw.material_emissive;
                auto lit = [amb, emi](uint32_t m) noexcept -> uint32_t {
                    auto ch = [=](uint32_t sh) noexcept {
                        return (((m >> sh) & 0xFFu) * ((amb >> sh) & 0xFFu) + 127u) / 255u;
                    };
                    auto rgb = [=](uint32_t sh) noexcept { return std::min(255u, ch(sh) + ((emi >> sh) & 0xFFu)) << sh; };
                    return rgb(0u) | rgb(8u) | rgb(16u) | (ch(24u) << 24);
                };
                if (c_sz && (hw.material_update & 1u)) {
                    for (uint32_t i = 0; i < count; ++i) out[i].color = lit(out[i].color);
                } else {
                    const uint32_t col = lit(hw.material_ambient);
                    for (uint32_t i = 0; i < count; ++i) out[i].color = col;
                }
            }
            hw.vaddr += static_cast<uint32_t>(seq_bytes);
            return;
        }
    }

    // Static/immutable lit RAM vertex chunk cache with 2-stage admission & dynamic-mesh thrash bypass
    const bool is_ram_vaddr = (hw.vaddr >= 0x08000000u && hw.vaddr < 0x0C000000u);
    const uint32_t canon_vt = vt & 0x009FFFFFu;
    uint64_t vcache_key = 0;
    uint64_t vstate_hash = 0;
    uint64_t raw_vhash = 0;
    bool vcache_bypass = false;
    bool should_populate_vcache = false;
    const bool use_vcache = is_ram_vaddr && any_light && (w_sz == 0u) && (morph_cnt == 1u) &&
                            seq_vptr != nullptr && count >= 32u && count <= 65535u;
    const uint64_t cur_frame = use_vcache ? psp_gfx::get_gfx_backend().frame_count() : 0ull;
    const uint64_t cur_ram_epoch = use_vcache ? sync_ram_epoch(hw) : 0ull;
    decltype(hw.vtx_cache)::iterator vit = hw.vtx_cache.end();
    if (use_vcache) {
        vcache_key = avalanche64((static_cast<uint64_t>(hw.vaddr) << 32) ^
                                 (static_cast<uint64_t>(canon_vt) << 12) ^ count);
        if (vcache_key == 0u) vcache_key = 1u;
        vit = hw.vtx_cache.find(vcache_key);
        if (vit != hw.vtx_cache.end() && vit->second.skip_until_frame > cur_frame) {
            vcache_bypass = true;
        }
    }
    if (use_vcache && !vcache_bypass) {
        auto mixv = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v;
            h *= 1099511628211ull;
            return h;
        };
        auto fbits = [](float f) noexcept -> uint64_t {
            uint32_t b = 0;
            if (f != 0.0f) std::memcpy(&b, &f, 4);
            return b;
        };
        vstate_hash = 14695981039346656037ull;
        vstate_hash = mixv(vstate_hash, canon_vt |
                                         (static_cast<uint64_t>(hw.tex_enable ? 1u : 0u) << 24) |
                                         (static_cast<uint64_t>(hw.tmap_mode) << 25) |
                                         (static_cast<uint64_t>(hw.tmap_src) << 27) |
                                         (static_cast<uint64_t>(hw.lighting_enable ? 1u : 0u) << 29) |
                                         (static_cast<uint64_t>(hw.light_mode) << 30) |
                                         (static_cast<uint64_t>(hw.reverse_normal ? 1u : 0u) << 31));
        vstate_hash = mixv(vstate_hash, (static_cast<uint64_t>(hw.material_update) << 32) | hw.ambient_col);
        vstate_hash = mixv(vstate_hash, (static_cast<uint64_t>(hw.material_emissive) << 32) | hw.material_ambient);
        if (t_sz && hw.tmap_mode == 0u) {
            vstate_hash ^= hash_bytes_fast(&hw.uscale, 16u);
            vstate_hash = mixv(vstate_hash, hw.tex_size[0] & 0x0F0Fu);
        } else if (hw.tex_enable && hw.tmap_mode == 1u) {
            vstate_hash ^= hash_bytes_fast(hw.tgen_mtx.data(), sizeof(hw.tgen_mtx));
        } else if (hw.tex_enable && hw.tmap_mode == 2u) {
            vstate_hash = mixv(vstate_hash, (static_cast<uint64_t>(hw.tshade_u) << 16) | hw.tshade_v);
            const auto& lu = hw.lights[hw.tshade_u & 3u];
            const auto& lv = hw.lights[hw.tshade_v & 3u];
            vstate_hash = mixv(vstate_hash, fbits(lu.x) ^ (fbits(lu.y) << 16) ^ (fbits(lu.z) << 32));
            vstate_hash = mixv(vstate_hash, fbits(lv.x) ^ (fbits(lv.y) << 16) ^ (fbits(lv.z) << 32));
        }
        vstate_hash ^= hash_bytes_fast(hw.world_mtx.data(), sizeof(hw.world_mtx));

        uint32_t light_mask = 0u;
        bool any_spec_light = false;
        for (int li = 0; li < 4; ++li) {
            if (!hw.light_enable[li]) continue;
            light_mask |= (1u << li);
            const auto& l = hw.lights[li];
            const uint32_t lk = l.type & 3u;
            if (lk == 1u || lk == 2u) any_spec_light = true;
            uint64_t lh = 14695981039346656037ull;
            lh = mixv(lh, l.type);
            lh = mixv(lh, fbits(l.x) | (fbits(l.y) << 32));
            lh = mixv(lh, fbits(l.z) | (fbits(l.sx) << 32));
            lh = mixv(lh, fbits(l.sy) | (fbits(l.sz) << 32));
            lh = mixv(lh, fbits(l.ka) | (fbits(l.kb) << 32));
            lh = mixv(lh, fbits(l.kc) | (fbits(l.spot_exp) << 32));
            lh = mixv(lh, fbits(l.spot_cutoff) | (static_cast<uint64_t>(l.amb) << 32));
            lh = mixv(lh, static_cast<uint64_t>(l.diff) | (static_cast<uint64_t>(l.spec) << 32));
            vstate_hash ^= avalanche64(lh) * static_cast<uint64_t>(li + 1);
        }
        vstate_hash = mixv(vstate_hash, light_mask);
        vstate_hash = mixv(vstate_hash, (static_cast<uint64_t>(hw.material_diffuse) << 32) | hw.material_specular);
        vstate_hash = mixv(vstate_hash, fbits(hw.material_spec_pow));
        if (any_spec_light) {
            // Only the normalized view Z column affects specular lighting.
            const float vlen = std::sqrt(hw.view_mtx[2] * hw.view_mtx[2] +
                                         hw.view_mtx[5] * hw.view_mtx[5] +
                                         hw.view_mtx[8] * hw.view_mtx[8]);
            const float inv_v = (vlen > 1e-6f) ? (1.0f / vlen) : 0.0f;
            vstate_hash = mixv(vstate_hash, fbits(hw.view_mtx[2] * inv_v));
            vstate_hash = mixv(vstate_hash, fbits(hw.view_mtx[5] * inv_v));
            vstate_hash = mixv(vstate_hash, fbits(hw.view_mtx[8] * inv_v));
        }

        if (vit != hw.vtx_cache.end() &&
            vit->second.vaddr == hw.vaddr &&
            vit->second.vtype == canon_vt &&
            vit->second.count == count &&
            vit->second.raw_bytes == seq_bytes) {
            if (vit->second.vstate_hash == vstate_hash) {
                if (vit->second.populated && vit->second.verified_ram_epoch == cur_ram_epoch) {
                    ++vit->second.hit_streak;
                    vit->second.miss_streak = 0u;
                    vit->second.last_use_seq = ++hw.vtx_lru_seq;
                    out.resize(count);
                    std::memcpy(out.data(), vit->second.verts.data(), count * sizeof(psp_gfx::GeVertex));
                    hw.vaddr += static_cast<uint32_t>(seq_bytes);
                    return;
                }
                raw_vhash = hash_bytes_fast(seq_vptr, seq_bytes);
                if (raw_vhash == vit->second.raw_hash) {
                    if (vit->second.populated) {
                        vit->second.verified_exec_epoch = hw.exec_epoch;
                        vit->second.verified_ram_epoch  = cur_ram_epoch;
                        ++vit->second.hit_streak;
                        vit->second.miss_streak         = 0u;
                        vit->second.last_use_seq        = ++hw.vtx_lru_seq;
                        out.resize(count);
                        std::memcpy(out.data(), vit->second.verts.data(), count * sizeof(psp_gfx::GeVertex));
                        hw.vaddr += static_cast<uint32_t>(seq_bytes);
                        return;
                    }
                    should_populate_vcache = true;
                } else {
                    vit->second.raw_hash            = raw_vhash;
                    vit->second.verified_exec_epoch = hw.exec_epoch;
                    vit->second.verified_ram_epoch  = cur_ram_epoch;
                    vit->second.hit_streak          = 0u;
                    ++vit->second.miss_streak;
                    vit->second.populated           = false;
                    vit->second.verts.clear();
                    vit->second.last_use_seq        = ++hw.vtx_lru_seq;
                    if (vit->second.miss_streak >= 3u) {
                        vit->second.skip_until_frame = cur_frame + 16ull;
                        vcache_bypass = true;
                    }
                }
            } else {
                vit->second.vstate_hash         = vstate_hash;
                vit->second.verified_exec_epoch = hw.exec_epoch;
                vit->second.verified_ram_epoch  = cur_ram_epoch;
                vit->second.hit_streak          = 0u;
                ++vit->second.miss_streak;
                vit->second.populated           = false;
                vit->second.verts.clear();
                vit->second.last_use_seq        = ++hw.vtx_lru_seq;
                if (vit->second.miss_streak >= 3u) {
                    vit->second.skip_until_frame = cur_frame + 16ull;
                    vcache_bypass = true;
                }
            }
        } else {
            raw_vhash = hash_bytes_fast(seq_vptr, seq_bytes);
        }
    }

    PreparedVertexCtx ctx{};
    ctx.tex_fmt    = tex_fmt;
    ctx.col_fmt    = col_fmt;
    ctx.norm_fmt   = norm_fmt;
    ctx.pos_fmt    = pos_fmt;
    ctx.weight_fmt = weight_fmt;
    ctx.idx_fmt    = idx_fmt;
    ctx.weight_cnt = weight_cnt;
    ctx.morph_cnt  = morph_cnt;
    ctx.through    = through;
    ctx.w_sz = w_sz; ctx.t_sz = t_sz; ctx.c_sz = c_sz; ctx.n_sz = n_sz; ctx.p_sz = p_sz;
    ctx.w_off = w_off; ctx.t_off = t_off; ctx.c_off = c_off; ctx.n_off = n_off; ctx.p_off = p_off;
    ctx.one_morph_stride = one_morph_stride;
    ctx.vertex_stride    = vertex_stride;
    ctx.vaddr = hw.vaddr;
    ctx.iaddr = hw.iaddr;
    ctx.seq_vptr = seq_vptr;
    ctx.idx_ptr  = idx_ptr;

    const uint32_t tex_w = canonical_tex_dim(hw.tex_size[0]);
    const uint32_t tex_h = canonical_tex_dim(hw.tex_size[0] >> 8);
    ctx.inv_tex_w = 1.0f / static_cast<float>(tex_w);
    ctx.inv_tex_h = 1.0f / static_cast<float>(tex_h);
    ctx.uscale = hw.uscale;
    ctx.vscale = hw.vscale;
    ctx.uoffset = hw.uoffset;
    ctx.voffset = hw.voffset;
    ctx.tmap_mode = hw.tmap_mode;
    ctx.tmap_src  = hw.tmap_src;
    ctx.tex_enable = hw.tex_enable;
    ctx.lighting_enable = hw.lighting_enable;
    ctx.any_light = any_light;
    ctx.need_world_normal = any_light || (hw.tex_enable && !through && hw.tmap_mode == 2u);
    ctx.reverse_normal = hw.reverse_normal;
    ctx.light_mode = hw.light_mode;
    ctx.ambient_col = hw.ambient_col;
    ctx.material_ambient = hw.material_ambient;
    ctx.material_emissive = hw.material_emissive;
    ctx.material_spec_pow = hw.material_spec_pow;
    ctx.mat_upd_amb  = c_sz && (hw.material_update & 1u);
    ctx.mat_upd_diff = c_sz && (hw.material_update & 2u);
    ctx.mat_upd_spec = c_sz && (hw.material_update & 4u);

    if (ctx.need_world_normal || any_light) {
        ctx.world_mtx = hw.world_mtx;
    }
    if (hw.tex_enable && !through && hw.tmap_mode == 1u) {
        ctx.tgen_mtx = hw.tgen_mtx;
    }
    if (hw.tex_enable && !through && hw.tmap_mode == 2u) {
        auto prep_tshade = [&](uint32_t li, float& ox, float& oy, float& oz) noexcept {
            const auto& l = hw.lights[li & 3u];
            const float len = std::sqrt(l.x * l.x + l.y * l.y + l.z * l.z);
            if (len > 1e-6f) {
                const float inv_l = 1.0f / len;
                ox = l.x * inv_l; oy = l.y * inv_l; oz = l.z * inv_l;
            }
        };
        prep_tshade(hw.tshade_u, ctx.tshade_ux, ctx.tshade_uy, ctx.tshade_uz);
        prep_tshade(hw.tshade_v, ctx.tshade_vx, ctx.tshade_vy, ctx.tshade_vz);
    }
    if (p_sz && w_sz && !through) {
        const uint32_t cnt_b = std::min<uint32_t>(weight_cnt, 8u);
        std::memcpy(ctx.bone_mtx.data(), hw.bone_mtx.data(), cnt_b * 12u * sizeof(float));
        if (ctx.need_world_normal) {
            const auto& wm = ctx.world_mtx;
            const float nsign = ctx.reverse_normal ? -1.0f : 1.0f;
            for (uint32_t b = 0; b < cnt_b; ++b) {
                const float* bm = &ctx.bone_mtx[b * 12u];
                float* r = &ctx.world_bone_rot[b * 9u];
                for (int c = 0; c < 3; ++c) {
                    const float bx = bm[c * 3 + 0], by = bm[c * 3 + 1], bz = bm[c * 3 + 2];
                    r[c * 3 + 0] = (wm[0] * bx + wm[3] * by + wm[6] * bz) * nsign;
                    r[c * 3 + 1] = (wm[1] * bx + wm[4] * by + wm[7] * bz) * nsign;
                    r[c * 3 + 2] = (wm[2] * bx + wm[5] * by + wm[8] * bz) * nsign;
                }
            }
        }
    }
    if (morph_cnt > 1u) {
        std::memcpy(ctx.morph_weights.data(), hw.morph_weights.data(), morph_cnt * sizeof(float));
    }

    auto ch_f_once = [](uint32_t c, uint32_t shift) noexcept -> float {
        return static_cast<float>((c >> shift) & 0xFFu) * (1.0f / 255.0f);
    };
    if (any_light) {
        ctx.base_emis_r = ch_f_once(hw.material_emissive, 0);
        ctx.base_emis_g = ch_f_once(hw.material_emissive, 8);
        ctx.base_emis_b = ch_f_once(hw.material_emissive, 16);
        ctx.amb_col_r = ch_f_once(hw.ambient_col, 0);
        ctx.amb_col_g = ch_f_once(hw.ambient_col, 8);
        ctx.amb_col_b = ch_f_once(hw.ambient_col, 16);
        ctx.fix_amb_r  = ch_f_once(hw.material_ambient, 0);
        ctx.fix_amb_g  = ch_f_once(hw.material_ambient, 8);
        ctx.fix_amb_b  = ch_f_once(hw.material_ambient, 16);
        ctx.fix_diff_r = ch_f_once(hw.material_diffuse, 0);
        ctx.fix_diff_g = ch_f_once(hw.material_diffuse, 8);
        ctx.fix_diff_b = ch_f_once(hw.material_diffuse, 16);
        ctx.fix_spec_r = ch_f_once(hw.material_specular, 0);
        ctx.fix_spec_g = ch_f_once(hw.material_specular, 8);
        ctx.fix_spec_b = ch_f_once(hw.material_specular, 16);
        uint32_t alc = 0;
        for (int li = 0; li < 4; ++li) {
            if (!hw.light_enable[li]) continue;
            const auto& l = hw.lights[li];
            auto& pl = ctx.prep_lights[alc++];
            pl.enabled = true;
            pl.ltype   = (l.type >> 8) & 3u;
            if (pl.ltype == 3u) pl.ltype = 0u;
            pl.lkind   = l.type & 3u;
            if (pl.ltype != 0u) ctx.any_pos_light = true;
            if (pl.lkind == 1u || pl.lkind == 2u) ctx.any_spec_light = true;
            pl.x = l.x; pl.y = l.y; pl.z = l.z;
            if (pl.ltype == 0u) {
                const float d = std::sqrt(pl.x * pl.x + pl.y * pl.y + pl.z * pl.z);
                if (d > 1e-6f) {
                    const float inv_d = 1.0f / d;
                    pl.x *= inv_d; pl.y *= inv_d; pl.z *= inv_d;
                }
            } else if (pl.ltype == 2u) {
                const float slen = std::sqrt(l.sx * l.sx + l.sy * l.sy + l.sz * l.sz);
                if (slen > 1e-6f) {
                    const float inv_s = 1.0f / slen;
                    pl.sx = l.sx * inv_s; pl.sy = l.sy * inv_s; pl.sz = l.sz * inv_s;
                }
            }
            pl.ka = l.ka; pl.kb = l.kb; pl.kc = l.kc;
            pl.spot_cutoff = l.spot_cutoff;
            pl.spot_exp    = l.spot_exp;
            pl.ar = ch_f_once(l.amb, 0);  pl.ag = ch_f_once(l.amb, 8);  pl.ab = ch_f_once(l.amb, 16);
            pl.dr = ch_f_once(l.diff, 0); pl.dg = ch_f_once(l.diff, 8); pl.db = ch_f_once(l.diff, 16);
            pl.sr = ch_f_once(l.spec, 0); pl.sg = ch_f_once(l.spec, 8); pl.sb = ch_f_once(l.spec, 16);
        }
        ctx.active_light_count = alc;
        if (ctx.any_spec_light) {
            const float vlen = std::sqrt(hw.view_mtx[2] * hw.view_mtx[2] +
                                         hw.view_mtx[5] * hw.view_mtx[5] +
                                         hw.view_mtx[8] * hw.view_mtx[8]);
            if (vlen > 1e-6f) {
                const float inv_v = 1.0f / vlen;
                ctx.view_vx = hw.view_mtx[2] * inv_v;
                ctx.view_vy = hw.view_mtx[5] * inv_v;
                ctx.view_vz = hw.view_mtx[8] * inv_v;
            }
        }
    }

    out.resize(count);
    psp_gfx::GeVertex* const out_ptr = out.data();

    const uint32_t pool_threads = std::min<uint32_t>(detected_hw_threads, 5u);
    const bool can_parallel = (pool_threads >= 2u) && ((seq_vptr != nullptr) || (idx_ptr != nullptr));
    const uint32_t par_thresh = heavy_vtx ? 1024u : unlit_par_thresh;
    if (can_parallel && count >= par_thresh) {
        auto& pool = GeVertexWorkerPool::instance();
        const uint32_t min_chunk = std::max<uint32_t>(
            heavy_vtx ? 512u : 512u,
            count / std::max<uint32_t>(1u, pool_threads * 2u));
        const uint32_t desired = std::clamp<uint32_t>(count / min_chunk, 1u, pool_threads);
        pool.parallel_decode(ctx, mem, count, out_ptr, desired);
    } else if (!try_decode_fast_unlit_range(ctx, 0u, count, out_ptr) &&
               !try_decode_fast_skinned_lit_range(ctx, 0u, count, out_ptr)) {
        const uint32_t written = decode_general_range(ctx, mem, 0u, count, out_ptr);
        if (written < count) {
            out.resize(written);
        }
    }

    if (use_vcache && !vcache_bypass && out.size() == count) {
        static const size_t max_vtx_cache_entries = []() noexcept -> size_t {
            const uint32_t cores = std::max(1u, std::thread::hardware_concurrency());
            return static_cast<size_t>(std::clamp<uint32_t>(1024u + cores * 512u, 1024u, 8192u));
        }();
        if (vit == hw.vtx_cache.end() && hw.vtx_cache.size() >= max_vtx_cache_entries) {
            const size_t target_size = (max_vtx_cache_entries > 512u) ? (max_vtx_cache_entries - 512u) : (max_vtx_cache_entries / 2u);
            static constexpr uint64_t kAgeWindows[] = {1024u, 256u, 32u};
            for (uint64_t age : kAgeWindows) {
                if (hw.vtx_cache.size() <= target_size) break;
                const uint64_t cutoff = (hw.vtx_lru_seq > age) ? (hw.vtx_lru_seq - age) : 0u;
                for (auto evit = hw.vtx_cache.begin(); evit != hw.vtx_cache.end() && hw.vtx_cache.size() > target_size; ) {
                    if (evit->second.last_use_seq <= cutoff) {
                        evit = hw.vtx_cache.erase(evit);
                    } else {
                        ++evit;
                    }
                }
            }
            vit = hw.vtx_cache.end();
        }
        auto& ventry = (vit != hw.vtx_cache.end()) ? vit->second : hw.vtx_cache[vcache_key];
        ventry.vaddr               = hw.vaddr;
        ventry.vtype               = canon_vt;
        ventry.count               = count;
        ventry.raw_bytes           = seq_bytes;
        ventry.vstate_hash         = vstate_hash;
        ventry.verified_exec_epoch = hw.exec_epoch;
        ventry.verified_ram_epoch  = cur_ram_epoch;
        ventry.last_use_seq        = ++hw.vtx_lru_seq;
        if (should_populate_vcache) {
            ventry.populated   = true;
            ventry.miss_streak = 0u;
            ventry.verts.resize(count);
            std::memcpy(ventry.verts.data(), out.data(), count * sizeof(psp_gfx::GeVertex));
        } else if (vit == hw.vtx_cache.end() || !ventry.populated) {
            ventry.raw_hash    = raw_vhash;
            ventry.populated   = false;
            ventry.hit_streak  = 0u;
            ventry.miss_streak = 0u;
            ventry.verts.clear();
        }
    }

    if (idx_fmt == 0u) {
        hw.vaddr += count * vertex_stride;
    } else if (idx_fmt == 1u) {
        hw.iaddr += count;
    } else if (idx_fmt == 2u) {
        hw.iaddr += count * 2u;
    }
}

void apply_flat_shade(uint32_t& prim_type, psp_gfx::GeVertexBuffer& verts,
                      psp_gfx::GeVertexBuffer& expanded) {
    auto copy_provoking = [](psp_gfx::GeVertex& dst, const psp_gfx::GeVertex& src) noexcept {
        dst.color = src.color;
        dst.nx = src.nx;
        dst.ny = src.ny;
        dst.nz = src.nz;
    };
    if (prim_type == 1u) {
        for (size_t i = 0; i + 1u < verts.size(); i += 2u) {
            copy_provoking(verts[i], verts[i + 1u]);
        }
    } else if (prim_type == 2u) {
        expanded.clear();
        if (verts.size() >= 2u) {
            expanded.reserve((verts.size() - 1u) * 2u);
            for (size_t i = 0; i + 1u < verts.size(); ++i) {
                psp_gfx::GeVertex a = verts[i];
                const auto& b = verts[i + 1u];
                copy_provoking(a, b);
                expanded.push_back(a);
                expanded.push_back(b);
            }
        }
        verts.swap(expanded);
        prim_type = 1u;
    } else if (prim_type == 3u) {
        for (size_t i = 0; i + 2u < verts.size(); i += 3u) {
            copy_provoking(verts[i], verts[i + 2u]);
            copy_provoking(verts[i + 1u], verts[i + 2u]);
        }
    } else if (prim_type == 4u) {
        expanded.clear();
        if (verts.size() >= 3u) {
            expanded.reserve((verts.size() - 2u) * 3u);
            for (size_t i = 0; i + 2u < verts.size(); ++i) {
                psp_gfx::GeVertex v0 = ((i & 1u) == 0u) ? verts[i] : verts[i + 1u];
                psp_gfx::GeVertex v1 = ((i & 1u) == 0u) ? verts[i + 1u] : verts[i];
                const auto& v2 = verts[i + 2u];
                copy_provoking(v0, v2);
                copy_provoking(v1, v2);
                expanded.push_back(v0);
                expanded.push_back(v1);
                expanded.push_back(v2);
            }
        }
        verts.swap(expanded);
        prim_type = 3u;
    } else if (prim_type == 5u) {
        expanded.clear();
        if (verts.size() >= 3u) {
            expanded.reserve((verts.size() - 2u) * 3u);
            for (size_t i = 1; i + 1u < verts.size(); ++i) {
                psp_gfx::GeVertex v0 = verts[0];
                psp_gfx::GeVertex v1 = verts[i];
                const auto& v2 = verts[i + 1u];
                copy_provoking(v0, v2);
                copy_provoking(v1, v2);
                expanded.push_back(v0);
                expanded.push_back(v1);
                expanded.push_back(v2);
            }
        }
        verts.swap(expanded);
        prim_type = 3u;
    } else if (prim_type == 6u) {
        for (size_t i = 0; i + 1u < verts.size(); i += 2u) {
            copy_provoking(verts[i], verts[i + 1u]);
        }
    }
}

void calc_offscreen_rt_dims(const GeHardwareState& hw, uint32_t& out_w, uint32_t& out_h) noexcept {
    const uint32_t bw   = (hw.fbw > 0u) ? std::clamp<uint32_t>(hw.fbw, 16u, 512u) : 512u;
    const uint32_t sc_h = (hw.scissor_y2 >= hw.scissor_y1 && hw.scissor_y2 > 0)
                              ? static_cast<uint32_t>(hw.scissor_y2 + 1)
                              : 272u;
    out_w = bw;
    out_h = std::clamp<uint32_t>(sc_h, 16u, 512u);
}

[[nodiscard]] bool is_offscreen_fbp(const GeHardwareState& hw) noexcept;

void sync_gfx_state(GeHardwareState& hw, const GuestMemory& mem, bool sync_tex = true) {
    auto& gfx = psp_gfx::get_gfx_backend();

    uint32_t target_fbp = 0u;
    uint32_t target_w   = 480u;
    uint32_t target_h   = 272u;
    if (is_offscreen_fbp(hw)) {
        target_fbp = hw.fbp;
        calc_offscreen_rt_dims(hw, target_w, target_h);
        auto& rt_ent = hw.gpu_rts[target_fbp];
        rt_ent.fbp       = target_fbp;
        rt_ent.logical_w = std::max(rt_ent.logical_w, target_w);
        rt_ent.logical_h = std::max(rt_ent.logical_h, target_h);
        rt_ent.psm       = hw.fb_psm;
        rt_ent.gpu_epoch = hw.exec_epoch;
        target_w = rt_ent.logical_w;
        target_h = rt_ent.logical_h;
    } else {
        if (hw.gpu_rts.erase(hw.fbp) > 0u) {
            gfx.ge_invalidate_rt(hw.fbp);
        }
        if (display_is_known_fbp(hw.fbp)) {
            if (hw.known_main_fbps[0] != hw.fbp && hw.known_main_fbps[1] != hw.fbp) {
                hw.known_main_fbps[1] = hw.known_main_fbps[0];
                hw.known_main_fbps[0] = hw.fbp;
            }
            hw.known_main_fbw = (hw.fbw > 0u) ? hw.fbw : 512u;
            hw.known_main_psm = hw.fb_psm;
        }
    }
    if (hw.last_synced_rt_fbp != target_fbp ||
        hw.last_synced_rt_w != target_w ||
        hw.last_synced_rt_h != target_h) {
        gfx.ge_set_render_target(target_fbp, target_w, target_h);
        hw.last_synced_rt_fbp = target_fbp;
        hw.last_synced_rt_w   = target_w;
        hw.last_synced_rt_h   = target_h;
    }

    if (hw.mtx_dirty) {
        psp_gfx::GeMatrices mats{};
        matrix4x3_to_4x4(hw.world_mtx, mats.world);
        matrix4x3_to_4x4(hw.view_mtx, mats.view);
        mats.proj = hw.proj_mtx;
        matrix4x3_to_4x4(hw.tgen_mtx, mats.tex);
        gfx.ge_set_matrices(mats);
        hw.mtx_dirty = false;
    }

    if (hw.state_dirty) {
        psp_gfx::GeRenderState rs{};
        rs.through_mode  = (hw.vtype & (1u << 23)) != 0;
        rs.depth_test    = hw.depth_test;
        rs.depth_write   = hw.depth_write;
        rs.depth_func    = hw.depth_func;
        rs.alpha_test    = hw.alpha_test;
        rs.alpha_func    = hw.alpha_func;
        rs.alpha_ref     = hw.alpha_ref;
        rs.alpha_mask    = hw.alpha_mask;
        rs.tex_tcc       = hw.tex_tcc;
        rs.tex_color_double = hw.tex_color_double;
        rs.tex_env_color = hw.tex_env_color;
        rs.color_test    = hw.color_test;
        rs.color_func    = hw.color_func;
        rs.color_ref     = hw.color_ref;
        rs.color_mask    = hw.color_mask;
        rs.color_write_mask = hw.color_write_mask;
        rs.alpha_blend   = hw.alpha_blend;
        rs.blend_op      = hw.blend_op;
        rs.blend_src     = hw.blend_src;
        rs.blend_dst     = hw.blend_dst;
        rs.blend_fix_a   = hw.blend_fix_a;
        rs.blend_fix_b   = hw.blend_fix_b;
        rs.cull_enable   = hw.cull_enable;
        rs.cull_cw       = hw.cull_cw;
        rs.scissor_x     = hw.scissor_x1;
        rs.scissor_y     = hw.scissor_y1;
        rs.scissor_w     = (hw.scissor_x2 >= hw.scissor_x1) ? (hw.scissor_x2 - hw.scissor_x1 + 1) : 0;
        rs.scissor_h     = (hw.scissor_y2 >= hw.scissor_y1) ? (hw.scissor_y2 - hw.scissor_y1 + 1) : 0;
        const float vw   = std::fabs(hw.xscale) * 2.0f;
        const float vh   = std::fabs(hw.yscale) * 2.0f;
        if (vw > 0.0f && vh > 0.0f) {
            rs.viewport_x = (hw.xpos - hw.offset_x) - std::fabs(hw.xscale);
            rs.viewport_y = (hw.ypos - hw.offset_y) - std::fabs(hw.yscale);
            rs.viewport_w = vw;
            rs.viewport_h = vh;
        }
        rs.min_z         = hw.min_z;
        rs.max_z         = hw.max_z;
        rs.zscale        = hw.zscale;
        rs.zpos          = hw.zpos;
        rs.x_flip        = hw.xscale < 0.0f;
        rs.y_flip        = hw.yscale < 0.0f;
        rs.stencil_test  = hw.stencil_test;
        rs.stencil_func  = hw.stencil_func;
        rs.stencil_ref        = hw.stencil_ref;
        rs.stencil_mask       = hw.stencil_mask;
        rs.stencil_write_mask = hw.stencil_write_mask;
        rs.stencil_sfail      = hw.stencil_sfail;
        rs.stencil_zfail = hw.stencil_zfail;
        rs.stencil_zpass = hw.stencil_zpass;
        rs.ambient_color = hw.ambient_col;
        rs.fog_enable    = hw.fog_enable;
        rs.fog_end       = hw.fog_end;
        rs.fog_dist      = hw.fog_dist;
        rs.fog_color     = hw.fog_color;
        gfx.ge_set_state(rs);
        hw.state_dirty = false;
    }

    if (sync_tex) {
        if (!hw.tex_enable) {
            if (hw.last_synced_tex_enable || hw.tex_desc_dirty) {
                psp_gfx::GeTextureDesc td{};
                td.enabled = false;
                gfx.ge_set_texture(td);
                hw.last_synced_tex_enable = false;
                hw.tex_desc_dirty = false;
                hw.last_sent_tex_key = 0;
            }
        } else if (hw.tex_dirty || hw.clut_dirty || hw.last_tex_key == 0 ||
                   hw.tex_desc_dirty || !hw.last_synced_tex_enable) {
            uint64_t key = 0;
            const GeHardwareState::CachedTex* cached = nullptr;
            const uint32_t raw_taddr_chk = hw.tex_addr[0];
            const uint32_t norm_taddr_chk = (raw_taddr_chk != 0u || hw.tex_bufw[0] > 0u) ? normalize_ge_vram_addr(raw_taddr_chk) : 0u;
            const bool can_bind_gpu_rt = !hw.tex_swizzle && (hw.tex_format <= 3u);
            const auto gpu_rt_it = (can_bind_gpu_rt && norm_taddr_chk != 0u) ? hw.gpu_rts.find(norm_taddr_chk) : hw.gpu_rts.end();
            const bool tex_is_main_disp = can_bind_gpu_rt && (norm_taddr_chk != 0u) && display_is_known_fbp(norm_taddr_chk);
            bool tex_matched_rt = (gpu_rt_it != hw.gpu_rts.end() || tex_is_main_disp);
            uint32_t rt_id = (gpu_rt_it != hw.gpu_rts.end()) ? gpu_rt_it->first : 1u;
            uint32_t rt_lw = (gpu_rt_it != hw.gpu_rts.end()) ? gpu_rt_it->second.logical_w : 480u;
            uint32_t rt_lh = (gpu_rt_it != hw.gpu_rts.end()) ? gpu_rt_it->second.logical_h : 272u;
            float uv_ox = 0.0f;
            float uv_oy = 0.0f;
            if (can_bind_gpu_rt && !tex_matched_rt &&
                norm_taddr_chk >= GuestMemory::EDRAM_BASE &&
                norm_taddr_chk < GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE) {
                for (uint32_t base : hw.known_main_fbps) {
                    if (base == 0u || norm_taddr_chk <= base) continue;
                    const uint32_t expected_stride = (hw.known_main_fbw > 0u) ? hw.known_main_fbw : 512u;
                    if (hw.tex_bufw[0] != expected_stride) continue;
                    const uint32_t bpp = (hw.tex_format == 3u) ? 4u : 2u;
                    const uint32_t max_bytes = expected_stride * 272u * bpp;
                    const uint32_t diff = norm_taddr_chk - base;
                    if (diff < max_bytes) {
                        const uint32_t px_off = diff / bpp;
                        const uint32_t ox = px_off % expected_stride;
                        const uint32_t oy = px_off / expected_stride;
                        if (ox < 480u && oy < 272u) {
                            tex_matched_rt = true;
                            rt_id = 1u;
                            rt_lw = 480u;
                            rt_lh = 272u;
                            uv_ox = static_cast<float>(ox) / 480.0f;
                            uv_oy = static_cast<float>(oy) / 272.0f;
                            break;
                        }
                    }
                }
                if (!tex_matched_rt) {
                    for (const auto& [rt_fbp, rt_ent] : hw.gpu_rts) {
                        if (norm_taddr_chk <= rt_fbp || rt_ent.logical_w == 0u || rt_ent.logical_h == 0u) continue;
                        const uint32_t expected_stride = rt_ent.logical_w;
                        if (hw.tex_bufw[0] != expected_stride) continue;
                        const uint32_t bpp = (hw.tex_format == 3u) ? 4u : 2u;
                        const uint32_t max_bytes = expected_stride * rt_ent.logical_h * bpp;
                        const uint32_t diff = norm_taddr_chk - rt_fbp;
                        if (diff < max_bytes) {
                            const uint32_t px_off = diff / bpp;
                            const uint32_t ox = px_off % expected_stride;
                            const uint32_t oy = px_off / expected_stride;
                            if (ox < rt_ent.logical_w && oy < rt_ent.logical_h) {
                                tex_matched_rt = true;
                                rt_id = rt_fbp;
                                rt_lw = rt_ent.logical_w;
                                rt_lh = rt_ent.logical_h;
                                uv_ox = static_cast<float>(ox) / static_cast<float>(rt_lw);
                                uv_oy = static_cast<float>(oy) / static_cast<float>(rt_lh);
                                break;
                            }
                        }
                    }
                }
            }
            if (tex_matched_rt) {
                const bool     through = (hw.vtype & (1u << 23)) != 0;
                const bool     lin_f   = through ? hw.tex_mag_linear : (hw.tex_min_linear || hw.tex_mag_linear);
                const uint32_t tfunc   = std::min<uint32_t>(hw.tex_func, 4u);
                const uint32_t tex_w   = canonical_tex_dim(hw.tex_size[0]);
                const uint32_t tex_h   = canonical_tex_dim(hw.tex_size[0] >> 8);
                const float uv_sx = (rt_lw > 0u)
                                        ? (static_cast<float>(tex_w) / static_cast<float>(rt_lw))
                                        : 1.0f;
                const float uv_sy = (rt_lh > 0u)
                                        ? (static_cast<float>(tex_h) / static_cast<float>(rt_lh))
                                        : 1.0f;
                gfx.ge_set_gpu_rt_texture(rt_id,
                                          static_cast<psp_gfx::GeTexFunc>(tfunc),
                                          hw.tex_clamp_u, hw.tex_clamp_v, lin_f, uv_sx, uv_sy, uv_ox, uv_oy);
                hw.last_synced_tex_enable = true;
                hw.last_sent_tex_key      = 0;
                hw.tex_dirty              = false;
                hw.clut_dirty             = false;
                hw.tex_desc_dirty         = false;
            } else {
                if (!hw.tex_dirty && !hw.clut_dirty && hw.last_tex_key != 0) {
                    auto it = hw.tex_cache.find(hw.last_tex_key);
                    if (it != hw.tex_cache.end()) {
                        const uint32_t raw_taddr = hw.tex_addr[0];
                        const uint32_t taddr = (raw_taddr != 0u || hw.tex_bufw[0] > 0u) ? normalize_ge_vram_addr(raw_taddr) : 0u;
                        const bool t_edram = (taddr >= GuestMemory::EDRAM_BASE && taddr < GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE);
                        if (!t_edram || it->second.edram_sig == calc_edram_sig(hw, taddr, it->second.edram_span)) {
                            it->second.last_use_seq = ++hw.tex_lru_seq;
                            key = hw.last_tex_key;
                            cached = &it->second;
                        }
                    }
                }
                if (key == 0) {
                    key = prepare_texture(hw, mem, &cached);
                }
                if (key != 0 && cached != nullptr) {
                    const bool through = (hw.vtype & (1u << 23)) != 0;
                    const bool lin_f   = through ? hw.tex_mag_linear : (hw.tex_min_linear || hw.tex_mag_linear);
                    const uint32_t tflags = (hw.tex_clamp_u ? 1u : 0u) | (hw.tex_clamp_v ? 2u : 0u) | (lin_f ? 4u : 0u);
                    const uint32_t tfunc  = std::min<uint32_t>(hw.tex_func, 4u);
                    if (!hw.last_synced_tex_enable ||
                        hw.last_sent_tex_key != key ||
                        hw.last_sent_tex_hash != cached->content_hash ||
                        hw.last_sent_tex_flags != tflags ||
                        hw.last_sent_tex_func != tfunc) {
                        psp_gfx::GeTextureDesc td{};
                        td.enabled       = true;
                        td.cache_key     = key;
                        td.content_hash  = cached->content_hash;
                        td.rgba_pixels   = cached->pixels.data();
                        td.width         = cached->width;
                        td.height        = cached->height;
                        td.clamp_u       = hw.tex_clamp_u;
                        td.clamp_v       = hw.tex_clamp_v;
                        td.linear_filter = lin_f;
                        td.tex_func      = static_cast<psp_gfx::GeTexFunc>(tfunc);
                        td.prompt        = cached->prompt;
                        td.mod           = cached->mod;
                        gfx.ge_set_texture(td);
                        hw.last_sent_tex_key   = key;
                        hw.last_sent_tex_hash  = cached->content_hash;
                        hw.last_sent_tex_flags = tflags;
                        hw.last_sent_tex_func  = tfunc;
                    }
                    hw.last_synced_tex_enable = true;
                } else {
                    if (hw.last_synced_tex_enable || hw.last_sent_tex_key != 0) {
                        psp_gfx::GeTextureDesc td{};
                        td.enabled = false;
                        gfx.ge_set_texture(td);
                        hw.last_sent_tex_key = 0;
                    }
                    hw.last_synced_tex_enable = false;
                }
                hw.tex_desc_dirty = false;
            }
        }
    }
}

[[nodiscard]] bool is_offscreen_fbp(const GeHardwareState& hw) noexcept {
    if (hw.fbp < GuestMemory::EDRAM_BASE || hw.fbp >= GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE) {
        return false;
    }
    if (hw.fbw > 0u && hw.fbw < 480u) {
        return true;
    }
    return !display_is_known_fbp(hw.fbp);
}

[[nodiscard]] uint32_t pack_edram_pixel(uint32_t rgba, uint32_t psm) noexcept {
    const uint32_t r = rgba & 0xFFu;
    const uint32_t g = (rgba >> 8) & 0xFFu;
    const uint32_t b = (rgba >> 16) & 0xFFu;
    const uint32_t a = (rgba >> 24) & 0xFFu;
    switch (psm & 3u) {
        case 0: return ((b >> 3) << 11) | ((g >> 2) << 5) | (r >> 3);
        case 1: return ((a >= 128u ? 1u : 0u) << 15) | ((b >> 3) << 10) | ((g >> 3) << 5) | (r >> 3);
        case 2: return ((a >> 4) << 12) | ((b >> 4) << 8) | ((g >> 4) << 4) | (r >> 4);
        default: return rgba;
    }
}

[[nodiscard]] uint32_t unpack_edram_pixel(uint32_t raw, uint32_t psm) noexcept {
    switch (psm & 3u) {
        case 0: return decode_5650(static_cast<uint16_t>(raw));
        case 1: return decode_5551(static_cast<uint16_t>(raw));
        case 2: return decode_4444(static_cast<uint16_t>(raw));
        default: return raw;
    }
}

void edram_write_pixel(GuestMemory& mem, uint32_t addr, uint32_t psm, uint32_t rgba) noexcept {
    const uint32_t packed = pack_edram_pixel(rgba, psm);
    if ((psm & 3u) == 3u) {
        mem.write32(addr, packed);
    } else {
        mem.write16(addr, static_cast<uint16_t>(packed));
    }
}

[[nodiscard]] uint32_t edram_read_pixel(const GuestMemory& mem, uint32_t addr, uint32_t psm) noexcept {
    const uint32_t raw = ((psm & 3u) == 3u) ? mem.read32(addr) : mem.read16(addr);
    return unpack_edram_pixel(raw, psm);
}

void edram_clear(GeHardwareState& hw, GuestMemory& mem, bool clr_color, bool clr_stencil, uint32_t col) {
    const uint8_t mask = (clr_color ? 7u : 0u) | (clr_stencil ? 8u : 0u);
    if (mask == 0u || hw.scissor_x2 < hw.scissor_x1 || hw.scissor_y2 < hw.scissor_y1) return;
    const uint32_t stride = hw.fbw ? hw.fbw : 128u;
    const uint32_t bpp    = ((hw.fb_psm & 3u) == 3u) ? 4u : 2u;
    const int32_t  x0     = std::max<int32_t>(0, hw.scissor_x1);
    const int32_t  y0     = std::max<int32_t>(0, hw.scissor_y1);
    const int32_t  x1     = std::min<int32_t>(static_cast<int32_t>(stride) - 1, hw.scissor_x2);
    const int32_t  y1     = std::min<int32_t>(271, hw.scissor_y2);
    if (x0 > x1 || y0 > y1) return;
    const uint32_t fb_psm = hw.fb_psm & 3u;
    const size_t   fb_span = (static_cast<size_t>(y1) * stride + static_cast<size_t>(x1) + 1u) * bpp;
    uint8_t* const fb_ptr = mem.is_valid(hw.fbp, fb_span) ? mem.ptr(hw.fbp) : nullptr;
    const uint32_t row_count = static_cast<uint32_t>(x1 - x0 + 1);
    if (fb_ptr && mask == 0x0Fu) {
        if (fb_psm == 3u) {
            for (int32_t y = y0; y <= y1; ++y) {
                auto* dst = reinterpret_cast<uint32_t*>(fb_ptr + (static_cast<size_t>(y) * stride + static_cast<size_t>(x0)) * 4u);
                std::fill_n(dst, row_count, col);
            }
        } else {
            const uint16_t packed16 = static_cast<uint16_t>(pack_edram_pixel(col, hw.fb_psm));
            for (int32_t y = y0; y <= y1; ++y) {
                auto* dst = reinterpret_cast<uint16_t*>(fb_ptr + (static_cast<size_t>(y) * stride + static_cast<size_t>(x0)) * 2u);
                std::fill_n(dst, row_count, packed16);
            }
        }
    } else {
        for (int32_t y = y0; y <= y1; ++y) {
            const uint32_t row_base = hw.fbp + static_cast<uint32_t>(y) * stride * bpp;
            if (!fb_ptr && !mem.is_valid(row_base + static_cast<uint32_t>(x1) * bpp, bpp)) break;
            for (int32_t x = x0; x <= x1; ++x) {
                const uint32_t addr = row_base + static_cast<uint32_t>(x) * bpp;
                uint32_t out = col;
                if (mask != 0x0Fu) {
                    const uint32_t dst = edram_read_pixel(mem, addr, hw.fb_psm);
                    out = (clr_color ? (col & 0x00FFFFFFu) : (dst & 0x00FFFFFFu)) |
                          (clr_stencil ? (col & 0xFF000000u) : (dst & 0xFF000000u));
                }
                edram_write_pixel(mem, addr, hw.fb_psm, out);
            }
        }
    }
    const uint32_t dirty_start = hw.fbp + static_cast<uint32_t>(y0) * stride * bpp;
    const size_t   dirty_bytes = (static_cast<size_t>(y1 - y0) * stride + row_count) * bpp;
    mark_edram_dirty(hw, dirty_start, dirty_bytes);
    hw.tex_dirty = true;
    hw.tex_desc_dirty = true;
}

[[nodiscard]] bool edram_alpha_pass(uint8_t a, uint32_t func, uint8_t ref, uint8_t mask) noexcept {
    const uint8_t ma = a & mask;
    const uint8_t mr = ref & mask;
    switch (func & 7u) {
        case 0: return false;
        case 1: return true;
        case 2: return ma == mr;
        case 3: return ma != mr;
        case 4: return ma < mr;
        case 5: return ma <= mr;
        case 6: return ma > mr;
        case 7: return ma >= mr;
        default: return true;
    }
}

[[nodiscard]] uint32_t edram_blend_pixel(const GeHardwareState& hw, uint32_t src, uint32_t dst) noexcept {
    auto blend_chan = [&](uint32_t sc, uint32_t dc, uint32_t sa, uint32_t da,
                          uint32_t fa_c, uint32_t fb_c) -> uint32_t {
        auto factor = [&](uint32_t mode, uint32_t fix_c, bool is_src) -> uint32_t {
            switch (mode) {
                case 0: return is_src ? dc : sc;
                case 1: return 255u - (is_src ? dc : sc);
                case 2: return sa;
                case 3: return 255u - sa;
                case 4: return da;
                case 5: return 255u - da;
                case 6: return std::min(255u, sa * 2u);
                case 7: return 255u - std::min(255u, sa * 2u);
                case 8: return std::min(255u, da * 2u);
                case 9: return 255u - std::min(255u, da * 2u);
                case 10: return fix_c;
                default: return is_src ? sa : (255u - sa);
            }
        };
        const uint32_t sf = factor(hw.blend_src, fa_c, true);
        const uint32_t df = factor(hw.blend_dst, fb_c, false);
        const uint32_t sv = (sc * sf + 127u) / 255u;
        const uint32_t dv = (dc * df + 127u) / 255u;
        switch (hw.blend_op) {
            case 0: return std::min(255u, sv + dv);
            case 1: return (sv > dv) ? (sv - dv) : 0u;
            case 2: return (dv > sv) ? (dv - sv) : 0u;
            case 3: return std::min(sc, dc);
            case 4: return std::max(sc, dc);
            case 5: return (sv > dv) ? (sv - dv) : (dv - sv);
            default: return std::min(255u, sv + dv);
        }
    };
    const uint32_t sa = (src >> 24) & 0xFFu;
    const uint32_t da = (dst >> 24) & 0xFFu;
    const uint32_t r = blend_chan(src & 0xFFu, dst & 0xFFu, sa, da, hw.blend_fix_a & 0xFFu, hw.blend_fix_b & 0xFFu);
    const uint32_t g = blend_chan((src >> 8) & 0xFFu, (dst >> 8) & 0xFFu, sa, da, (hw.blend_fix_a >> 8) & 0xFFu, (hw.blend_fix_b >> 8) & 0xFFu);
    const uint32_t b = blend_chan((src >> 16) & 0xFFu, (dst >> 16) & 0xFFu, sa, da, (hw.blend_fix_a >> 16) & 0xFFu, (hw.blend_fix_b >> 16) & 0xFFu);
    return r | (g << 8) | (b << 16) | (da << 24);
}

void edram_draw_prim(GeHardwareState& hw, GuestMemory& mem, uint32_t prim_type,
                     const psp_gfx::GeVertexBuffer& verts) {
    if (verts.empty() || hw.scissor_x2 < hw.scissor_x1 || hw.scissor_y2 < hw.scissor_y1) return;
    const uint32_t stride = hw.fbw ? hw.fbw : 128u;
    const uint32_t bpp    = ((hw.fb_psm & 3u) == 3u) ? 4u : 2u;
    const int32_t  sx0    = std::max<int32_t>(0, hw.scissor_x1);
    const int32_t  sy0    = std::max<int32_t>(0, hw.scissor_y1);
    const int32_t  sx1    = std::min<int32_t>(static_cast<int32_t>(stride) - 1, hw.scissor_x2);
    const int32_t  sy1    = std::min<int32_t>(271, hw.scissor_y2);
    if (sx0 > sx1 || sy0 > sy1) return;

    const GeHardwareState::CachedTex* tex = nullptr;
    if (hw.tex_enable) {
        if (!hw.tex_dirty && !hw.clut_dirty && hw.last_tex_key != 0) {
            auto it = hw.tex_cache.find(hw.last_tex_key);
            if (it != hw.tex_cache.end()) {
                const uint32_t raw_taddr = hw.tex_addr[0];
                const uint32_t taddr = (raw_taddr != 0u || hw.tex_bufw[0] > 0u) ? normalize_ge_vram_addr(raw_taddr) : 0u;
                const bool t_edram = (taddr >= GuestMemory::EDRAM_BASE && taddr < GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE);
                if (!t_edram || it->second.edram_sig == calc_edram_sig(hw, taddr, it->second.edram_span)) {
                    tex = &it->second;
                }
            }
        }
        if (!tex) {
            prepare_texture(hw, mem, &tex);
        }
        if (tex && (tex->width == 0 || tex->height == 0)) {
            tex = nullptr;
        }
    }

    const bool through = (hw.vtype & (1u << 23)) != 0;
    auto& sv = hw.edram_sv_scratch;
    sv.clear();
    sv.reserve(verts.size());
    const float vp_cx = hw.xpos - hw.offset_x;
    const float vp_cy = hw.ypos - hw.offset_y;
    if (through) {
        for (const auto& v : verts) {
            sv.push_back({v.x, v.y, v.u, v.v, v.color});
        }
    } else {
        std::array<float, 16> world{}, view{}, vw{}, mvp{};
        matrix4x3_to_4x4(hw.world_mtx, world);
        matrix4x3_to_4x4(hw.view_mtx, view);
        auto mul_mat = [](const float* a, const float* b, float* out) noexcept {
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    out[col * 4 + row] =
                        a[0 * 4 + row] * b[col * 4 + 0] +
                        a[1 * 4 + row] * b[col * 4 + 1] +
                        a[2 * 4 + row] * b[col * 4 + 2] +
                        a[3 * 4 + row] * b[col * 4 + 3];
                }
            }
        };
        mul_mat(view.data(), world.data(), vw.data());
        mul_mat(hw.proj_mtx.data(), vw.data(), mvp.data());
        for (const auto& v : verts) {
            GeHardwareState::EdramScreenVert p{v.x, v.y, v.u, v.v, v.color};
            const float cx = mvp[0] * v.x + mvp[4] * v.y + mvp[8] * v.z + mvp[12];
            const float cy = mvp[1] * v.x + mvp[5] * v.y + mvp[9] * v.z + mvp[13];
            const float cw = mvp[3] * v.x + mvp[7] * v.y + mvp[11] * v.z + mvp[15];
            if (std::fabs(cw) > 1e-6f) {
                p.x = vp_cx + (cx / cw) * hw.xscale;
                p.y = vp_cy + (cy / cw) * hw.yscale;
            }
            sv.push_back(p);
        }
    }

    const uint32_t tex_w = tex ? tex->width : 0u;
    const uint32_t tex_h = tex ? tex->height : 0u;
    const uint32_t tex_w_mask = (tex_w != 0 && (tex_w & (tex_w - 1u)) == 0) ? (tex_w - 1u) : 0u;
    const uint32_t tex_h_mask = (tex_h != 0 && (tex_h & (tex_h - 1u)) == 0) ? (tex_h - 1u) : 0u;
    const float tex_wf = static_cast<float>(tex_w);
    const float tex_hf = static_cast<float>(tex_h);

    const size_t fb_span_bytes = (static_cast<size_t>(sy1) * stride + static_cast<size_t>(sx1) + 1u) * bpp;
    uint8_t* const fb_base_ptr = mem.is_valid(hw.fbp, fb_span_bytes) ? mem.ptr(hw.fbp) : nullptr;
    const uint32_t fb_psm = hw.fb_psm & 3u;
    const bool needs_dst = hw.alpha_blend || hw.color_write_mask != 0x0Fu;

    auto fast_floor_i = [](float x) noexcept -> int32_t {
        const int32_t i = static_cast<int32_t>(x);
        return (x < static_cast<float>(i)) ? (i - 1) : i;
    };

    auto shade_pixel = [&](int32_t px, int32_t py, float u, float v, uint32_t vcol) {
        const size_t px_off = (static_cast<size_t>(py) * stride + static_cast<size_t>(px)) * bpp;
        if (!fb_base_ptr && !mem.is_valid(hw.fbp + static_cast<uint32_t>(px_off), bpp)) return;
        uint32_t col = vcol;
        if (tex) {
            auto wrap_coord = [&](float c, float dimf, uint32_t dim, uint32_t mask, bool clamp) noexcept -> uint32_t {
                const int32_t fl = fast_floor_i(c * dimf);
                if (clamp) {
                    return static_cast<uint32_t>(std::clamp(fl, 0, static_cast<int32_t>(dim) - 1));
                }
                if (mask != 0u) {
                    return static_cast<uint32_t>(fl) & mask;
                }
                const int32_t iw = fl % static_cast<int32_t>(dim);
                return static_cast<uint32_t>(iw < 0 ? iw + static_cast<int32_t>(dim) : iw);
            };
            const uint32_t tx = wrap_coord(u, tex_wf, tex_w, tex_w_mask, hw.tex_clamp_u);
            const uint32_t ty = wrap_coord(v, tex_hf, tex_h, tex_h_mask, hw.tex_clamp_v);
            const uint32_t tc = tex->pixels[static_cast<size_t>(ty) * tex_w + tx];
            const uint32_t tr = tc & 0xFFu, tg = (tc >> 8) & 0xFFu, tb = (tc >> 16) & 0xFFu, ta = (tc >> 24) & 0xFFu;
            const uint32_t vr = vcol & 0xFFu, vg = (vcol >> 8) & 0xFFu, vb = (vcol >> 16) & 0xFFu, va = (vcol >> 24) & 0xFFu;
            const uint32_t eff_a = hw.tex_tcc ? ((ta * va + 127u) / 255u) : va;
            if (hw.tex_func == 0u) {
                col = ((tr * vr + 127u) / 255u) | (((tg * vg + 127u) / 255u) << 8) | (((tb * vb + 127u) / 255u) << 16) | (eff_a << 24);
            } else if (hw.tex_func == 1u) {
                const uint32_t eff_ta = hw.tex_tcc ? ta : 255u;
                const uint32_t r = (vr * (255u - eff_ta) + tr * eff_ta + 127u) / 255u;
                const uint32_t g = (vg * (255u - eff_ta) + tg * eff_ta + 127u) / 255u;
                const uint32_t b = (vb * (255u - eff_ta) + tb * eff_ta + 127u) / 255u;
                col = r | (g << 8) | (b << 16) | (va << 24);
            } else if (hw.tex_func == 2u) {
                const uint32_t er = hw.tex_env_color & 0xFFu;
                const uint32_t eg = (hw.tex_env_color >> 8) & 0xFFu;
                const uint32_t eb = (hw.tex_env_color >> 16) & 0xFFu;
                const uint32_t r  = (vr * (255u - tr) + er * tr + 127u) / 255u;
                const uint32_t g  = (vg * (255u - tg) + eg * tg + 127u) / 255u;
                const uint32_t b  = (vb * (255u - tb) + eb * tb + 127u) / 255u;
                col = r | (g << 8) | (b << 16) | (eff_a << 24);
            } else if (hw.tex_func == 3u) {
                col = hw.tex_tcc ? tc : ((tc & 0x00FFFFFFu) | (vcol & 0xFF000000u));
            } else {
                const uint32_t r = std::min(255u, vr + tr);
                const uint32_t g = std::min(255u, vg + tg);
                const uint32_t b = std::min(255u, vb + tb);
                col = r | (g << 8) | (b << 16) | (eff_a << 24);
            }
            if (hw.tex_color_double) {
                const uint32_t r = std::min(255u, (col & 0xFFu) * 2u);
                const uint32_t g = std::min(255u, ((col >> 8) & 0xFFu) * 2u);
                const uint32_t b = std::min(255u, ((col >> 16) & 0xFFu) * 2u);
                col = (col & 0xFF000000u) | r | (g << 8) | (b << 16);
            }
        }
        if (hw.alpha_test && !edram_alpha_pass(static_cast<uint8_t>((col >> 24) & 0xFFu), hw.alpha_func, hw.alpha_ref, hw.alpha_mask)) {
            return;
        }
        if (hw.color_test) {
            const uint32_t cf = hw.color_func & 3u;
            if (cf == 0u) return;
            if (cf != 1u) {
                const uint32_t masked_col = col & hw.color_mask;
                const uint32_t masked_ref = hw.color_ref & hw.color_mask;
                if (cf == 2u && masked_col != masked_ref) return;
                if (cf == 3u && masked_col == masked_ref) return;
            }
        }
        if (needs_dst) {
            uint32_t raw_dst = 0u;
            if (fb_base_ptr) {
                if (fb_psm == 3u) std::memcpy(&raw_dst, fb_base_ptr + px_off, 4);
                else { uint16_t v16 = 0; std::memcpy(&v16, fb_base_ptr + px_off, 2); raw_dst = v16; }
            } else {
                const uint32_t addr = hw.fbp + static_cast<uint32_t>(px_off);
                raw_dst = (fb_psm == 3u) ? mem.read32(addr) : mem.read16(addr);
            }
            const uint32_t dst = unpack_edram_pixel(raw_dst, hw.fb_psm);
            if (hw.alpha_blend) {
                col = edram_blend_pixel(hw, col, dst);
            }
            if (hw.color_write_mask != 0x0Fu) {
                uint32_t out = dst;
                if (hw.color_write_mask & 1u) out = (out & ~0x000000FFu) | (col & 0x000000FFu);
                if (hw.color_write_mask & 2u) out = (out & ~0x0000FF00u) | (col & 0x0000FF00u);
                if (hw.color_write_mask & 4u) out = (out & ~0x00FF0000u) | (col & 0x00FF0000u);
                if (hw.color_write_mask & 8u) out = (out & ~0xFF000000u) | (col & 0xFF000000u);
                col = out;
            }
        }
        const uint32_t packed = pack_edram_pixel(col, hw.fb_psm);
        if (fb_base_ptr) {
            if (fb_psm == 3u) std::memcpy(fb_base_ptr + px_off, &packed, 4);
            else { const uint16_t p16 = static_cast<uint16_t>(packed); std::memcpy(fb_base_ptr + px_off, &p16, 2); }
        } else {
            const uint32_t addr = hw.fbp + static_cast<uint32_t>(px_off);
            if (fb_psm == 3u) mem.write32(addr, packed);
            else mem.write16(addr, static_cast<uint16_t>(packed));
        }
    };

    auto raster_tri = [&](const GeHardwareState::EdramScreenVert& a,
                          const GeHardwareState::EdramScreenVert& b,
                          const GeHardwareState::EdramScreenVert& c) {
        const float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if (std::fabs(area) < 1e-4f) return;
        const int32_t minx = std::max(sx0, static_cast<int32_t>(std::floor(std::min({a.x, b.x, c.x}))));
        const int32_t maxx = std::min(sx1, static_cast<int32_t>(std::ceil(std::max({a.x, b.x, c.x}))));
        const int32_t miny = std::max(sy0, static_cast<int32_t>(std::floor(std::min({a.y, b.y, c.y}))));
        const int32_t maxy = std::min(sy1, static_cast<int32_t>(std::ceil(std::max({a.y, b.y, c.y}))));
        if (minx > maxx || miny > maxy) return;
        const float inv_area = 1.0f / area;
        const float dw0_dx = -(c.y - b.y) * inv_area;
        const float dw0_dy =  (c.x - b.x) * inv_area;
        const float dw1_dx = -(a.y - c.y) * inv_area;
        const float dw1_dy =  (a.x - c.x) * inv_area;
        const float px0 = static_cast<float>(minx) + 0.5f;
        const float py0 = static_cast<float>(miny) + 0.5f;
        float w0_row = ((b.x - px0) * (c.y - py0) - (b.y - py0) * (c.x - px0)) * inv_area;
        float w1_row = ((c.x - px0) * (a.y - py0) - (c.y - py0) * (a.x - px0)) * inv_area;
        const bool same_col = (a.color == b.color && a.color == c.color);
        for (int32_t y = miny; y <= maxy; ++y) {
            float w0 = w0_row;
            float w1 = w1_row;
            for (int32_t x = minx; x <= maxx; ++x) {
                const float w2 = 1.0f - w0 - w1;
                if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                    const float u = w0 * a.u + w1 * b.u + w2 * c.u;
                    const float v = w0 * a.v + w1 * b.v + w2 * c.v;
                    uint32_t vcol = a.color;
                    if (!same_col) {
                        auto interp_c = [&](uint32_t shift) noexcept -> uint32_t {
                            const float f = w0 * ((a.color >> shift) & 0xFFu) + w1 * ((b.color >> shift) & 0xFFu) + w2 * ((c.color >> shift) & 0xFFu);
                            return static_cast<uint32_t>(std::clamp(static_cast<int32_t>(f + 0.5f), 0, 255));
                        };
                        vcol = interp_c(0) | (interp_c(8) << 8) | (interp_c(16) << 16) | (interp_c(24) << 24);
                    }
                    shade_pixel(x, y, u, v, vcol);
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
            }
            w0_row += dw0_dy;
            w1_row += dw1_dy;
        }
    };

    if (prim_type == 6u) {
        for (size_t i = 0; i + 1 < sv.size(); i += 2) {
            const auto& p0 = sv[i];
            const auto& p1 = sv[i + 1];
            const int32_t x0 = std::max(sx0, static_cast<int32_t>(std::floor(std::min(p0.x, p1.x))));
            const int32_t x1 = std::min(sx1, static_cast<int32_t>(std::ceil(std::max(p0.x, p1.x))) - 1);
            const int32_t y0 = std::max(sy0, static_cast<int32_t>(std::floor(std::min(p0.y, p1.y))));
            const int32_t y1 = std::min(sy1, static_cast<int32_t>(std::ceil(std::max(p0.y, p1.y))) - 1);
            if (x0 > x1 || y0 > y1) continue;
            const float dx = (p1.x - p0.x);
            const float dy = (p1.y - p0.y);
            const float du_dx = (std::fabs(dx) > 1e-4f) ? ((p1.u - p0.u) / dx) : 0.0f;
            const float u_start = (std::fabs(dx) > 1e-4f) ? (p0.u + (static_cast<float>(x0) + 0.5f - p0.x) * du_dx) : p0.u;
            const float dv_dy = (std::fabs(dy) > 1e-4f) ? ((p1.v - p0.v) / dy) : 0.0f;
            float v = (std::fabs(dy) > 1e-4f) ? (p0.v + (static_cast<float>(y0) + 0.5f - p0.y) * dv_dy) : p0.v;
            for (int32_t y = y0; y <= y1; ++y) {
                float u = u_start;
                for (int32_t x = x0; x <= x1; ++x) {
                    shade_pixel(x, y, u, v, p1.color);
                    u += du_dx;
                }
                v += dv_dy;
            }
        }
    } else if (prim_type == 3u) {
        for (size_t i = 0; i + 2 < sv.size(); i += 3) {
            raster_tri(sv[i], sv[i + 1], sv[i + 2]);
        }
    } else if (prim_type == 4u) {
        for (size_t i = 0; i + 2 < sv.size(); ++i) {
            raster_tri(sv[i], sv[i + 1], sv[i + 2]);
        }
    } else if (prim_type == 5u) {
        for (size_t i = 1; i + 1 < sv.size(); ++i) {
            raster_tri(sv[0], sv[i], sv[i + 1]);
        }
    }
    const uint32_t dirty_start = hw.fbp + static_cast<uint32_t>(sy0) * stride * bpp;
    const size_t   dirty_bytes = (static_cast<size_t>(sy1 - sy0) * stride + static_cast<size_t>(sx1 - sx0 + 1)) * bpp;
    mark_edram_dirty(hw, dirty_start, dirty_bytes);
    hw.tex_dirty = true;
    hw.tex_desc_dirty = true;
}

void execute_display_list(GeDisplayList& list, CpuContext& ctx, GuestMemory& mem) {
    auto& ge = g_ge();
    auto& hw = ge.hw;
    auto& gfx = psp_gfx::get_gfx_backend();

    if (list.status == SCE_GE_LIST_COMPLETED) {
        return;
    }
    ++hw.exec_epoch;
    const auto list_t0 = is_ge_prof_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct ExecScope {
        std::chrono::steady_clock::time_point t0;
        ~ExecScope() {
            if (!is_ge_prof_enabled()) return;
            const auto now = std::chrono::steady_clock::now();
            g_ge_prof.exec_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0).count();
            if (g_ge_prof.last_tp.time_since_epoch().count() == 0) {
                g_ge_prof.last_tp = now;
            } else {
                const double dt_s = std::chrono::duration<double>(now - g_ge_prof.last_tp).count();
                if (dt_s >= 1.0) {
                    std::fprintf(stderr,
                                 "[PROF_GE] dt=%.2fs lists=%llu exec=%.2fms dv=%.2fms(v=%llu) ptex=%.2fms(c=%llu,m=%llu) edram=%.2fms(c=%llu)\n",
                                 dt_s,
                                 static_cast<unsigned long long>(g_ge_prof.lists),
                                 g_ge_prof.exec_ns / 1e6,
                                 g_ge_prof.decode_v_ns / 1e6,
                                 static_cast<unsigned long long>(g_ge_prof.decode_v_cnt),
                                 g_ge_prof.prep_tex_ns / 1e6,
                                 static_cast<unsigned long long>(g_ge_prof.prep_tex_calls),
                                 static_cast<unsigned long long>(g_ge_prof.prep_tex_miss),
                                 g_ge_prof.edram_ns / 1e6,
                                 static_cast<unsigned long long>(g_ge_prof.edram_calls));
                    g_ge_prof = GeProfStats{};
                    g_ge_prof.last_tp = now;
                }
            }
        }
    } exec_scope{list_t0};
    if (is_ge_prof_enabled()) ++g_ge_prof.lists;
    list.status = SCE_GE_LIST_DRAWING;

    constexpr uint32_t kMaxCommands = 2'000'000u;
    uint32_t executed = 0;
    auto& verts      = ge.verts_scratch;
    auto& patch_out  = ge.patch_out_scratch;
    auto& patch_grid = ge.patch_grid_scratch;

    while (executed < kMaxCommands) {
        if (list.stall_addr != 0 && GuestMemory::mask_vaddr(list.pc) == GuestMemory::mask_vaddr(list.stall_addr)) {
            list.status = SCE_GE_LIST_STALLING;
            return;
        }
        if (!mem.is_valid(list.pc, 4)) {
            list.status = SCE_GE_LIST_COMPLETED;
            return;
        }

        const uint32_t word = mem.read32(list.pc);
        const uint32_t cur_pc = list.pc;
        list.pc += 4u;
        ++executed;

        const uint8_t  op  = static_cast<uint8_t>((word >> 24) & 0xFFu);
        const uint32_t arg = word & 0x00FFFFFFu;
        hw.cmd_regs[op] = arg;

        switch (op) {
            case GE_CMD_NOP:
                break;

            case GE_CMD_VADDR:
                hw.vaddr = normalize_ge_vram_addr(effective_addr(hw, arg));
                break;

            case GE_CMD_IADDR:
                hw.iaddr = normalize_ge_vram_addr(effective_addr(hw, arg));
                break;

            case GE_CMD_BASE:
                hw.base_addr = (arg & 0x00FF0000u) << 8;
                break;

            case GE_CMD_OFFSETADDR:
                hw.offset_addr = arg << 8;
                break;

            case GE_CMD_ORIGINADDR:
                hw.offset_addr = cur_pc - hw.base_addr;
                break;

            case GE_CMD_VERTEXTYPE:
                if (((hw.vtype ^ arg) & (1u << 23)) != 0u) {
                    hw.state_dirty = true;
                    hw.tex_desc_dirty = true;
                }
                hw.vtype = arg;
                break;

            case GE_CMD_BBOX: {
                const uint32_t count = arg & 0xFFFFu;
                if (count == 0u || hw.vaddr == 0u) {
                    hw.bbox_result = true;
                    break;
                }
                const uint32_t vt         = hw.vtype;
                const uint32_t tex_fmt    = (vt >> 0) & 3u;
                const uint32_t col_fmt    = (vt >> 2) & 7u;
                const uint32_t norm_fmt   = (vt >> 5) & 3u;
                const uint32_t pos_fmt    = (vt >> 7) & 3u;
                const uint32_t weight_fmt = (vt >> 9) & 3u;
                const uint32_t idx_fmt    = (vt >> 11) & 3u;
                const uint32_t weight_cnt = (weight_fmt != 0u) ? (((vt >> 14) & 7u) + 1u) : 0u;
                const uint32_t morph_cnt  = ((vt >> 18) & 7u) + 1u;
                const bool     through    = (vt & (1u << 23)) != 0u;

                static constexpr uint32_t kSzTbl[4] = {0u, 1u, 2u, 4u};
                const uint32_t w_sz = kSzTbl[weight_fmt];
                const uint32_t t_sz = kSzTbl[tex_fmt];
                const uint32_t n_sz = kSzTbl[norm_fmt];
                const uint32_t p_sz = kSzTbl[pos_fmt];
                const uint32_t c_sz = (col_fmt >= 4u && col_fmt <= 6u) ? 2u : (col_fmt == 7u ? 4u : 0u);
                const uint32_t c_align = (c_sz == 0u) ? 1u : c_sz;
                uint32_t max_align = std::max({1u, w_sz, t_sz, c_align, n_sz, p_sz});
                uint32_t off = 0u;
                if (w_sz) off = align_up(off, w_sz) + w_sz * weight_cnt;
                if (t_sz) off = align_up(off, t_sz) + t_sz * 2u;
                if (c_sz) off = align_up(off, c_align) + c_sz;
                if (n_sz) off = align_up(off, n_sz) + n_sz * 3u;
                uint32_t p_off = 0u;
                if (p_sz) { off = align_up(off, p_sz); p_off = off; off += p_sz * 3u; }
                const uint32_t stride = align_up(off, max_align) * morph_cnt;
                if (stride == 0u || p_sz == 0u) {
                    hw.bbox_result = true;
                    break;
                }

                std::array<float, 16> wm{}, vm{}, vw{}, mvp{};
                matrix4x3_to_4x4(hw.world_mtx, wm);
                matrix4x3_to_4x4(hw.view_mtx, vm);
                auto mul_m4 = [](const float* a, const float* b, float* o) noexcept {
                    for (int col = 0; col < 4; ++col) {
                        for (int row = 0; row < 4; ++row) {
                            o[col * 4 + row] =
                                a[0 * 4 + row] * b[col * 4 + 0] +
                                a[1 * 4 + row] * b[col * 4 + 1] +
                                a[2 * 4 + row] * b[col * 4 + 2] +
                                a[3 * 4 + row] * b[col * 4 + 3];
                        }
                    }
                };
                mul_m4(vm.data(), wm.data(), vw.data());
                mul_m4(hw.proj_mtx.data(), vw.data(), mvp.data());

                const uint8_t* seq_ptr = (idx_fmt == 0u && mem.is_valid(hw.vaddr, count * stride)) ? mem.ptr(hw.vaddr) : nullptr;
                const uint8_t* idx_ptr = (idx_fmt != 0u && hw.iaddr != 0u && mem.is_valid(hw.iaddr, count * (idx_fmt == 2u ? 2u : 1u))) ? mem.ptr(hw.iaddr) : nullptr;
                uint32_t all_out = 0x3Fu;
                uint32_t checked = 0u;
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t v_idx = i;
                    if (idx_fmt == 1u && hw.iaddr != 0u)      v_idx = idx_ptr ? idx_ptr[i] : mem.read8(hw.iaddr + i);
                    else if (idx_fmt == 2u && hw.iaddr != 0u) v_idx = idx_ptr ? read_u16_unaligned(idx_ptr + i * 2u) : mem.read16(hw.iaddr + i * 2u);
                    const uint8_t* vp = seq_ptr ? (seq_ptr + static_cast<size_t>(v_idx) * stride) : nullptr;
                    if (!vp) {
                        const uint32_t addr = hw.vaddr + v_idx * stride;
                        if (!mem.is_valid(addr, stride)) break;
                        vp = mem.ptr(addr);
                    }
                    const uint8_t* pp = vp + p_off;
                    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                    if (pos_fmt == 1u) {
                        const float s = through ? 1.0f : (1.0f / 128.0f);
                        vx = static_cast<float>(static_cast<int8_t>(pp[0])) * s;
                        vy = static_cast<float>(static_cast<int8_t>(pp[1])) * s;
                        vz = static_cast<float>(static_cast<int8_t>(pp[2])) * s;
                    } else if (pos_fmt == 2u) {
                        const float s = through ? 1.0f : (1.0f / 32768.0f);
                        vx = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp))) * s;
                        vy = static_cast<float>(static_cast<int16_t>(read_u16_unaligned(pp + 2))) * s;
                        const uint16_t rz = read_u16_unaligned(pp + 4);
                        vz = through ? static_cast<float>(rz) : (static_cast<float>(static_cast<int16_t>(rz)) * s);
                    } else {
                        vx = read_f32_unaligned(pp);
                        vy = read_f32_unaligned(pp + 4);
                        vz = read_f32_unaligned(pp + 8);
                    }
                    const float cx = mvp[0] * vx + mvp[4] * vy + mvp[8]  * vz + mvp[12];
                    const float cy = mvp[1] * vx + mvp[5] * vy + mvp[9]  * vz + mvp[13];
                    const float cz = mvp[2] * vx + mvp[6] * vy + mvp[10] * vz + mvp[14];
                    const float cw = mvp[3] * vx + mvp[7] * vy + mvp[11] * vz + mvp[15];
                    uint32_t out_mask = 0u;
                    if (cx < -cw) out_mask |= 1u;
                    if (cx >  cw) out_mask |= 2u;
                    if (cy < -cw) out_mask |= 4u;
                    if (cy >  cw) out_mask |= 8u;
                    if (cz < -cw) out_mask |= 16u;
                    if (cz >  cw) out_mask |= 32u;
                    all_out &= out_mask;
                    ++checked;
                }
                hw.bbox_result = (checked == 0u) || (all_out == 0u);
                if (idx_fmt == 0u)      hw.vaddr += count * stride;
                else if (idx_fmt == 1u) hw.iaddr += count;
                else if (idx_fmt == 2u) hw.iaddr += count * 2u;
                break;
            }

            case GE_CMD_JUMP:
                list.pc = effective_addr(hw, arg);
                break;

            case GE_CMD_BJUMP:
                if (!hw.bbox_result) {
                    list.pc = effective_addr(hw, arg);
                }
                break;

            case GE_CMD_CALL:
                if (list.call_depth < list.call_stack.size()) {
                    list.call_stack[list.call_depth++] = {list.pc, hw.offset_addr};
                }
                list.pc = effective_addr(hw, arg);
                break;

            case GE_CMD_RET:
                if (list.call_depth > 0u) {
                    const auto top = list.call_stack[--list.call_depth];
                    list.pc = top.pc;
                    hw.offset_addr = top.offset_addr;
                }
                break;

            case GE_CMD_SIGNAL: {
                const uint32_t behavior = (arg >> 16) & 0xFFu;
                const uint32_t sig_val  = arg & 0xFFFFu;
                uint32_t end_arg = 0u;
                // Consume paired END (0x0C) after SIGNAL on PSP GE
                if (mem.is_valid(list.pc, 4)) {
                    const uint32_t next_cmd = mem.read32(list.pc);
                    if (((next_cmd >> 24) & 0xFFu) == GE_CMD_END) {
                        end_arg = next_cmd & 0xFFFFu;
                        list.pc += 4u;
                    }
                }
                if (behavior == 0x10u || behavior == 0x12u) { // CALL / JUMP via SIGNAL
                    const uint32_t target = (sig_val << 16) | end_arg;
                    if (behavior == 0x10u && list.call_depth < list.call_stack.size()) {
                        list.call_stack[list.call_depth++] = {list.pc, hw.offset_addr};
                    }
                    if (target != 0u) list.pc = target;
                } else if (behavior == 0x11u) { // RET via SIGNAL
                    if (list.call_depth > 0u) {
                        const auto top = list.call_stack[--list.call_depth];
                        list.pc = top.pc;
                        hw.offset_addr = top.offset_addr;
                    }
                } else if (behavior >= 0x01u && behavior <= 0x03u) {
                    if (list.cbid >= 0) {
                        auto it = ge.callbacks.find(list.cbid);
                        if (it != ge.callbacks.end() && it->second.signal_func != 0) {
                            invoke_ge_callback(it->second.signal_func, static_cast<int32_t>(sig_val),
                                               it->second.signal_arg, ctx, mem);
                        }
                    }
                    if (behavior == 0x03u) {
                        list.status = SCE_GE_LIST_PAUSED;
                        return;
                    }
                }
                break;
            }

            case GE_CMD_FINISH:
                if (list.cbid >= 0) {
                    auto it = ge.callbacks.find(list.cbid);
                    if (it != ge.callbacks.end() && it->second.finish_func != 0) {
                        invoke_ge_callback(it->second.finish_func,
                                           static_cast<int32_t>(arg & 0xFFFFu),
                                           it->second.finish_arg, ctx, mem);
                    }
                }
                break;

            case GE_CMD_END:
                gfx.ge_flush();
                list.status = SCE_GE_LIST_COMPLETED;
                return;

            case GE_CMD_PRIM: {
                const uint32_t prim_type_raw = (arg >> 16) & 0x7u;
                const uint32_t count         = arg & 0xFFFFu;
                decode_vertices(hw, mem, count, verts);
                const bool cpu_fallback_offscreen = is_offscreen_fbp(hw) && !gfx.is_initialized();
                if (hw.clear_mode) {
                    const bool clr_color   = (hw.clear_flags & 1u) != 0;
                    const bool clr_stencil = (hw.clear_flags & 2u) != 0;
                    const bool clr_depth   = (hw.clear_flags & 4u) != 0;
                    const uint32_t col     = verts.empty() ? 0xFF000000u : verts.back().color;
                    const float    dep     = verts.empty() ? 1.0f : std::clamp(verts.back().z / 65535.0f, 0.0f, 1.0f);
                    const uint8_t  sten    = static_cast<uint8_t>((col >> 24) & 0xFFu);
                    if (cpu_fallback_offscreen) {
                        const auto et0 = is_ge_prof_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        edram_clear(hw, mem, clr_color, clr_stencil, col);
                        if (is_ge_prof_enabled()) {
                            ++g_ge_prof.edram_calls;
                            g_ge_prof.edram_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - et0).count();
                        }
                    } else {
                        int32_t saved_sx1 = hw.scissor_x1, saved_sy1 = hw.scissor_y1;
                        int32_t saved_sx2 = hw.scissor_x2, saved_sy2 = hw.scissor_y2;
                        bool adjusted_scissor = false;
                        if (verts.size() >= 2u) {
                            float min_x = verts[0].x, max_x = verts[0].x;
                            float min_y = verts[0].y, max_y = verts[0].y;
                            for (size_t vi = 1; vi < verts.size(); ++vi) {
                                min_x = std::min(min_x, verts[vi].x);
                                max_x = std::max(max_x, verts[vi].x);
                                min_y = std::min(min_y, verts[vi].y);
                                max_y = std::max(max_y, verts[vi].y);
                            }
                            if (max_x > min_x && max_y > min_y) {
                                const int32_t cx1 = std::max(hw.scissor_x1, static_cast<int32_t>(std::floor(min_x)));
                                const int32_t cy1 = std::max(hw.scissor_y1, static_cast<int32_t>(std::floor(min_y)));
                                const int32_t cx2 = std::min(hw.scissor_x2, static_cast<int32_t>(std::ceil(max_x)) - 1);
                                const int32_t cy2 = std::min(hw.scissor_y2, static_cast<int32_t>(std::ceil(max_y)) - 1);
                                if (cx1 != hw.scissor_x1 || cy1 != hw.scissor_y1 ||
                                    cx2 != hw.scissor_x2 || cy2 != hw.scissor_y2) {
                                    hw.scissor_x1 = cx1; hw.scissor_y1 = cy1;
                                    hw.scissor_x2 = cx2; hw.scissor_y2 = cy2;
                                    hw.state_dirty = true;
                                    adjusted_scissor = true;
                                }
                            }
                        }
                        sync_gfx_state(hw, mem, false);
                        gfx.ge_clear(clr_color, clr_depth, col, dep, clr_stencil, sten);
                        if (adjusted_scissor) {
                            hw.scissor_x1 = saved_sx1; hw.scissor_y1 = saved_sy1;
                            hw.scissor_x2 = saved_sx2; hw.scissor_y2 = saved_sy2;
                            hw.state_dirty = true;
                        }
                    }
                } else if (!verts.empty() && prim_type_raw <= 6u) {
                    uint32_t pt = prim_type_raw;
                    if (!hw.smooth_shade) {
                        apply_flat_shade(pt, verts, ge.flat_scratch);
                    }
                    if (!verts.empty()) {
                        if (cpu_fallback_offscreen) {
                            const auto et0 = is_ge_prof_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            edram_draw_prim(hw, mem, pt, verts);
                            if (is_ge_prof_enabled()) {
                                ++g_ge_prof.edram_calls;
                                g_ge_prof.edram_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - et0).count();
                            }
                        } else {
                            sync_gfx_state(hw, mem);
                            gfx.ge_draw_prim(static_cast<psp_gfx::GePrimType>(pt),
                                             verts.data(), static_cast<uint32_t>(verts.size()));
                        }
                    }
                }
                break;
            }

            case GE_CMD_BEZIER:
            case GE_CMD_SPLINE: {
                const uint32_t ucount = arg & 0xFFu;
                const uint32_t vcount = (arg >> 8) & 0xFFu;
                const uint32_t total  = ucount * vcount;
                if (ucount >= 4u && vcount >= 4u) {
                    decode_vertices(hw, mem, total, verts);
                    if (verts.size() >= total) {
                        const bool is_spline = (op == GE_CMD_SPLINE);
                        const uint32_t div_u = std::clamp(hw.patch_div_u, 1u, 16u);
                        const uint32_t div_v = std::clamp(hw.patch_div_v, 1u, 16u);
                        const uint32_t step  = is_spline ? 1u : 3u;
                        auto eval_basis = [is_spline](float t, float w[4]) noexcept {
                            const float it = 1.0f - t;
                            if (!is_spline) {
                                w[0] = it * it * it;
                                w[1] = 3.0f * t * it * it;
                                w[2] = 3.0f * t * t * it;
                                w[3] = t * t * t;
                            } else {
                                const float t2 = t * t, t3 = t2 * t;
                                w[0] = (it * it * it) / 6.0f;
                                w[1] = (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
                                w[2] = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
                                w[3] = t3 / 6.0f;
                            }
                        };
                        patch_out.clear();
                        for (uint32_t pv = 0; pv + 3u < vcount; pv += step) {
                            for (uint32_t pu = 0; pu + 3u < ucount; pu += step) {
                                patch_grid.resize((div_v + 1u) * (div_u + 1u));
                                auto& grid = patch_grid;
                                for (uint32_t j = 0; j <= div_v; ++j) {
                                    float bv[4]{};
                                    eval_basis(static_cast<float>(j) / static_cast<float>(div_v), bv);
                                    for (uint32_t i = 0; i <= div_u; ++i) {
                                        float bu[4]{};
                                        eval_basis(static_cast<float>(i) / static_cast<float>(div_u), bu);
                                        psp_gfx::GeVertex g{};
                                        float q = 0.0f, r = 0, gr = 0, b = 0, a = 0;
                                        for (uint32_t kj = 0; kj < 4u; ++kj) {
                                            for (uint32_t ki = 0; ki < 4u; ++ki) {
                                                const float w = bu[ki] * bv[kj];
                                                const auto& cp = verts[(pv + kj) * ucount + (pu + ki)];
                                                g.x += w * cp.x; g.y += w * cp.y; g.z += w * cp.z;
                                                g.u += w * cp.u; g.v += w * cp.v; q += w * cp.q;
                                                g.nx += w * cp.nx; g.ny += w * cp.ny; g.nz += w * cp.nz;
                                                r  += w * static_cast<float>(cp.color & 0xFFu);
                                                gr += w * static_cast<float>((cp.color >> 8) & 0xFFu);
                                                b  += w * static_cast<float>((cp.color >> 16) & 0xFFu);
                                                a  += w * static_cast<float>((cp.color >> 24) & 0xFFu);
                                            }
                                        }
                                        g.q = (std::isfinite(q) && q > 1e-6f) ? q : 1.0f;
                                        const uint32_t cr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(r + 0.5f), 0, 255));
                                        const uint32_t cg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(gr + 0.5f), 0, 255));
                                        const uint32_t cb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(b + 0.5f), 0, 255));
                                        const uint32_t ca = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(a + 0.5f), 0, 255));
                                        g.color = cr | (cg << 8) | (cb << 16) | (ca << 24);
                                        grid[j * (div_u + 1u) + i] = g;
                                    }
                                }
                                for (uint32_t j = 0; j < div_v; ++j) {
                                    for (uint32_t i = 0; i < div_u; ++i) {
                                        const auto& v00 = grid[j * (div_u + 1u) + i];
                                        const auto& v10 = grid[j * (div_u + 1u) + i + 1u];
                                        const auto& v01 = grid[(j + 1u) * (div_u + 1u) + i];
                                        const auto& v11 = grid[(j + 1u) * (div_u + 1u) + i + 1u];
                                        if (hw.patch_prim == 2u) {
                                            patch_out.push_back(v00);
                                        } else if (hw.patch_prim == 1u) {
                                            patch_out.push_back(v00); patch_out.push_back(v10);
                                            patch_out.push_back(v00); patch_out.push_back(v01);
                                        } else if (hw.patch_facing) {
                                            patch_out.push_back(v00); patch_out.push_back(v01); patch_out.push_back(v10);
                                            patch_out.push_back(v10); patch_out.push_back(v01); patch_out.push_back(v11);
                                        } else {
                                            patch_out.push_back(v00); patch_out.push_back(v10); patch_out.push_back(v01);
                                            patch_out.push_back(v10); patch_out.push_back(v11); patch_out.push_back(v01);
                                        }
                                    }
                                }
                            }
                        }
                        if (!patch_out.empty()) {
                            uint32_t pt = (hw.patch_prim == 2u) ? 0u : (hw.patch_prim == 1u) ? 1u : 3u;
                            if (!hw.smooth_shade) {
                                apply_flat_shade(pt, patch_out, ge.flat_scratch);
                            }
                            if (!patch_out.empty()) {
                                if (is_offscreen_fbp(hw) && !gfx.is_initialized()) {
                                    edram_draw_prim(hw, mem, pt, patch_out);
                                } else {
                                    sync_gfx_state(hw, mem);
                                    gfx.ge_draw_prim(static_cast<psp_gfx::GePrimType>(pt),
                                                     patch_out.data(), static_cast<uint32_t>(patch_out.size()));
                                }
                            }
                        }
                    }
                }
                break;
            }

            case GE_CMD_CLEAR:
                hw.clear_mode  = (arg & 1u) != 0;
                hw.clear_flags = (arg >> 8) & 7u;
                break;

            case GE_CMD_BONEMATRIXNUMBER:
                hw.bone_mtx_idx = arg % 96u;
                break;
            case GE_CMD_BONEMATRIXDATA:
                hw.bone_mtx[hw.bone_mtx_idx % 96u] = f24_to_f32(arg);
                hw.bone_mtx_idx = (hw.bone_mtx_idx + 1u) % 96u;
                break;
            case GE_CMD_MW0: case GE_CMD_MW1: case GE_CMD_MW2: case GE_CMD_MW3:
            case GE_CMD_MW4: case GE_CMD_MW5: case GE_CMD_MW6: case GE_CMD_MW7:
                hw.morph_weights[op - GE_CMD_MW0] = f24_to_f32(arg);
                break;
            case GE_CMD_PATCHDIVISION:
                hw.patch_div_u = std::max<uint32_t>(1u, arg & 0xFFu);
                hw.patch_div_v = std::max<uint32_t>(1u, (arg >> 8) & 0xFFu);
                break;
            case GE_CMD_PATCHPRIMITIVE:
                hw.patch_prim = arg & 3u;
                break;
            case GE_CMD_PATCHFACING:
                hw.patch_facing = (arg & 1u) != 0;
                break;

            case GE_CMD_WORLDMATRIXNUMBER:
                hw.world_mtx_idx = arg % 12u;
                break;
            case GE_CMD_WORLDMATRIXDATA: {
                const uint32_t idx = hw.world_mtx_idx % 12u;
                const float v = f24_to_f32(arg);
                if (hw.world_mtx[idx] != v) {
                    hw.world_mtx[idx] = v;
                    hw.mtx_dirty = true;
                }
                hw.world_mtx_idx = (hw.world_mtx_idx + 1u) % 12u;
                break;
            }

            case GE_CMD_VIEWMATRIXNUMBER:
                hw.view_mtx_idx = arg % 12u;
                break;
            case GE_CMD_VIEWMATRIXDATA: {
                const uint32_t idx = hw.view_mtx_idx % 12u;
                const float v = f24_to_f32(arg);
                if (hw.view_mtx[idx] != v) {
                    hw.view_mtx[idx] = v;
                    hw.mtx_dirty = true;
                }
                hw.view_mtx_idx = (hw.view_mtx_idx + 1u) % 12u;
                break;
            }

            case GE_CMD_PROJMATRIXNUMBER:
                hw.proj_mtx_idx = arg % 16u;
                break;
            case GE_CMD_PROJMATRIXDATA: {
                const uint32_t idx = hw.proj_mtx_idx % 16u;
                const float v = f24_to_f32(arg);
                if (hw.proj_mtx[idx] != v) {
                    hw.proj_mtx[idx] = v;
                    hw.mtx_dirty = true;
                }
                hw.proj_mtx_idx = (hw.proj_mtx_idx + 1u) % 16u;
                break;
            }

            case GE_CMD_TGENMATRIXNUMBER:
                hw.tgen_mtx_idx = arg % 12u;
                break;
            case GE_CMD_TGENMATRIXDATA: {
                const uint32_t idx = hw.tgen_mtx_idx % 12u;
                const float v = f24_to_f32(arg);
                if (hw.tgen_mtx[idx] != v) {
                    hw.tgen_mtx[idx] = v;
                    hw.mtx_dirty = true;
                }
                hw.tgen_mtx_idx = (hw.tgen_mtx_idx + 1u) % 12u;
                break;
            }

            case GE_CMD_XSCALE:  { const float v = f24_to_f32(arg); if (hw.xscale != v) { hw.xscale = v; hw.state_dirty = true; } break; }
            case GE_CMD_YSCALE:  { const float v = f24_to_f32(arg); if (hw.yscale != v) { hw.yscale = v; hw.state_dirty = true; } break; }
            case GE_CMD_ZSCALE:  { const float v = f24_to_f32(arg); if (hw.zscale != v) { hw.zscale = v; hw.state_dirty = true; } break; }
            case GE_CMD_XPOS:    { const float v = f24_to_f32(arg); if (hw.xpos != v) { hw.xpos = v; hw.state_dirty = true; } break; }
            case GE_CMD_YPOS:    { const float v = f24_to_f32(arg); if (hw.ypos != v) { hw.ypos = v; hw.state_dirty = true; } break; }
            case GE_CMD_ZPOS:    { const float v = f24_to_f32(arg); if (hw.zpos != v) { hw.zpos = v; hw.state_dirty = true; } break; }
            case GE_CMD_USCALE:  hw.uscale   = f24_to_f32(arg); break;
            case GE_CMD_VSCALE:  hw.vscale   = f24_to_f32(arg); break;
            case GE_CMD_UOFFSET: hw.uoffset  = f24_to_f32(arg); break;
            case GE_CMD_VOFFSET: hw.voffset  = f24_to_f32(arg); break;
            case GE_CMD_OFFSETX: { const float v = static_cast<float>(arg & 0xFFFFu) / 16.0f; if (hw.offset_x != v) { hw.offset_x = v; hw.state_dirty = true; } break; }
            case GE_CMD_OFFSETY: { const float v = static_cast<float>(arg & 0xFFFFu) / 16.0f; if (hw.offset_y != v) { hw.offset_y = v; hw.state_dirty = true; } break; }

            case GE_CMD_SCISSOR1: {
                const int32_t x1 = static_cast<int32_t>(arg & 0x3FFu);
                const int32_t y1 = static_cast<int32_t>((arg >> 10) & 0x3FFu);
                if (hw.scissor_x1 != x1 || hw.scissor_y1 != y1) {
                    hw.scissor_x1 = x1;
                    hw.scissor_y1 = y1;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_SCISSOR2: {
                const int32_t x2 = static_cast<int32_t>(arg & 0x3FFu);
                const int32_t y2 = static_cast<int32_t>((arg >> 10) & 0x3FFu);
                if (hw.scissor_x2 != x2 || hw.scissor_y2 != y2) {
                    hw.scissor_x2 = x2;
                    hw.scissor_y2 = y2;
                    hw.state_dirty = true;
                }
                break;
            }

            case GE_CMD_LTE: hw.lighting_enable = (arg & 1u) != 0; break;
            case GE_CMD_FGE: { const bool v = (arg & 1u) != 0; if (hw.fog_enable != v) { hw.fog_enable = v; hw.state_dirty = true; } break; }
            case GE_CMD_FOG1: { const float v = f24_to_f32(arg); if (hw.fog_end != v) { hw.fog_end = v; hw.state_dirty = true; } break; }
            case GE_CMD_FOG2: { const float v = f24_to_f32(arg); if (hw.fog_dist != v) { hw.fog_dist = v; hw.state_dirty = true; } break; }
            case GE_CMD_FOGCOLOR: { const uint32_t v = arg & 0x00FFFFFFu; if (hw.fog_color != v) { hw.fog_color = v; hw.state_dirty = true; } break; }
            case GE_CMD_LTE0:
            case GE_CMD_LTE1:
            case GE_CMD_LTE2:
            case GE_CMD_LTE3:
                hw.light_enable[op - GE_CMD_LTE0] = (arg & 1u) != 0;
                break;
            case GE_CMD_BCE: { const bool v = (arg & 1u) != 0; if (hw.cull_enable != v) { hw.cull_enable = v; hw.state_dirty = true; } break; }
            case GE_CMD_TME: { const bool v = (arg & 1u) != 0; if (hw.tex_enable != v) { hw.tex_enable = v; hw.tex_desc_dirty = true; } break; }
            case GE_CMD_ABE: { const bool v = (arg & 1u) != 0; if (hw.alpha_blend != v) { hw.alpha_blend = v; hw.state_dirty = true; } break; }
            case GE_CMD_ATE: { const bool v = (arg & 1u) != 0; if (hw.alpha_test != v) { hw.alpha_test = v; hw.state_dirty = true; } break; }
            case GE_CMD_CTE: { const bool v = (arg & 1u) != 0; if (hw.color_test != v) { hw.color_test = v; hw.state_dirty = true; } break; }
            case GE_CMD_ZTE: { const bool v = (arg & 1u) != 0; if (hw.depth_test != v) { hw.depth_test = v; hw.state_dirty = true; } break; }
            case GE_CMD_STE: { const bool v = (arg & 1u) != 0; if (hw.stencil_test != v) { hw.stencil_test = v; hw.state_dirty = true; } break; }
            case GE_CMD_ZMSK: { const bool v = (arg & 1u) == 0; if (hw.depth_write != v) { hw.depth_write = v; hw.state_dirty = true; } break; }
            case GE_CMD_PMSKC: {
                uint8_t rgb = 0;
                if ((arg & 0x0000FFu) != 0x0000FFu) rgb |= 1u;
                if ((arg & 0x00FF00u) != 0x00FF00u) rgb |= 2u;
                if ((arg & 0xFF0000u) != 0xFF0000u) rgb |= 4u;
                const uint8_t nwm = static_cast<uint8_t>((hw.color_write_mask & 8u) | rgb);
                if (hw.color_write_mask != nwm) {
                    hw.color_write_mask = nwm;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_PMSKA: {
                const uint8_t swm = static_cast<uint8_t>((~arg) & 0xFFu);
                const uint8_t a   = ((arg & 0xFFu) != 0xFFu) ? 8u : 0u;
                const uint8_t nwm = static_cast<uint8_t>((hw.color_write_mask & 7u) | a);
                if (hw.color_write_mask != nwm || hw.stencil_write_mask != swm) {
                    hw.color_write_mask   = nwm;
                    hw.stencil_write_mask = swm;
                    hw.state_dirty        = true;
                }
                break;
            }

            case GE_CMD_ATEST: {
                const uint32_t af = arg & 7u;
                const uint8_t  ar = static_cast<uint8_t>((arg >> 8) & 0xFFu);
                const uint8_t  am = static_cast<uint8_t>((arg >> 16) & 0xFFu);
                if (hw.alpha_func != af || hw.alpha_ref != ar || hw.alpha_mask != am) {
                    hw.alpha_func = af; hw.alpha_ref = ar; hw.alpha_mask = am;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_STEST: {
                const uint32_t sf = arg & 7u;
                const uint8_t  sr = static_cast<uint8_t>((arg >> 8) & 0xFFu);
                const uint8_t  sm = static_cast<uint8_t>((arg >> 16) & 0xFFu);
                if (hw.stencil_func != sf || hw.stencil_ref != sr || hw.stencil_mask != sm) {
                    hw.stencil_func = sf; hw.stencil_ref = sr; hw.stencil_mask = sm;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_SOP: {
                const uint32_t s0 = arg & 7u, s1 = (arg >> 8) & 7u, s2 = (arg >> 16) & 7u;
                if (hw.stencil_sfail != s0 || hw.stencil_zfail != s1 || hw.stencil_zpass != s2) {
                    hw.stencil_sfail = s0; hw.stencil_zfail = s1; hw.stencil_zpass = s2;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_CTEST: { const uint32_t v = arg & 3u; if (hw.color_func != v) { hw.color_func = v; hw.state_dirty = true; } break; }
            case GE_CMD_CREF:  { const uint32_t v = arg & 0x00FFFFFFu; if (hw.color_ref != v) { hw.color_ref = v; hw.state_dirty = true; } break; }
            case GE_CMD_CMSK:  { const uint32_t v = arg & 0x00FFFFFFu; if (hw.color_mask != v) { hw.color_mask = v; hw.state_dirty = true; } break; }
            case GE_CMD_ZTEST: { const uint32_t v = arg & 7u; if (hw.depth_func != v) { hw.depth_func = v; hw.state_dirty = true; } break; }
            case GE_CMD_BLEND: {
                const uint32_t bs = arg & 0xFu, bd = (arg >> 4) & 0xFu, bo = (arg >> 8) & 0x7u;
                if (hw.blend_src != bs || hw.blend_dst != bd || hw.blend_op != bo) {
                    hw.blend_src = bs; hw.blend_dst = bd; hw.blend_op = bo;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_FIXA: { const uint32_t v = arg & 0x00FFFFFFu; if (hw.blend_fix_a != v) { hw.blend_fix_a = v; hw.state_dirty = true; } break; }
            case GE_CMD_FIXB: { const uint32_t v = arg & 0x00FFFFFFu; if (hw.blend_fix_b != v) { hw.blend_fix_b = v; hw.state_dirty = true; } break; }
            case GE_CMD_MINZ: { const float v = static_cast<float>(arg & 0xFFFFu) / 65535.0f; if (hw.min_z != v) { hw.min_z = v; hw.state_dirty = true; } break; }
            case GE_CMD_MAXZ: { const float v = static_cast<float>(arg & 0xFFFFu) / 65535.0f; if (hw.max_z != v) { hw.max_z = v; hw.state_dirty = true; } break; }
            case GE_CMD_FFACE: { const bool v = (arg & 1u) == 0; if (hw.cull_cw != v) { hw.cull_cw = v; hw.state_dirty = true; } break; }
            case GE_CMD_SHADE:
                hw.smooth_shade = (arg & 1u) != 0;
                break;
            case GE_CMD_REVERSENORMAL:
                hw.reverse_normal = (arg & 1u) != 0;
                break;
            case GE_CMD_MATERIALUPDATE:
                hw.material_update = arg & 7u;
                break;
            case GE_CMD_MATERIAL_EMISSIVE:
                hw.material_emissive = arg & 0x00FFFFFFu;
                break;
            case GE_CMD_MATERIAL_AMBIENT:
                hw.material_ambient = (hw.material_ambient & 0xFF000000u) | (arg & 0x00FFFFFFu);
                break;
            case GE_CMD_MATERIAL_DIFFUSE:
                hw.material_diffuse = arg & 0x00FFFFFFu;
                break;
            case GE_CMD_MATERIAL_SPECULAR:
                hw.material_specular = arg & 0x00FFFFFFu;
                break;
            case GE_CMD_MATERIAL_ALPHA:
                hw.material_ambient = (hw.material_ambient & 0x00FFFFFFu) | ((arg & 0xFFu) << 24);
                break;
            case GE_CMD_MATERIAL_SPEC_POW:
                hw.material_spec_pow = f24_to_f32(arg);
                break;
            case GE_CMD_AMBIENTCOLOR: {
                const uint32_t v = (hw.ambient_col & 0xFF000000u) | (arg & 0x00FFFFFFu);
                if (hw.ambient_col != v) { hw.ambient_col = v; hw.state_dirty = true; }
                break;
            }
            case GE_CMD_AMBIENTALPHA: {
                const uint32_t v = (hw.ambient_col & 0x00FFFFFFu) | ((arg & 0xFFu) << 24);
                if (hw.ambient_col != v) { hw.ambient_col = v; hw.state_dirty = true; }
                break;
            }
            case GE_CMD_LMODE:
                hw.light_mode = arg & 1u;
                break;

            case GE_CMD_FBP:
                hw.fbp = normalize_ge_vram_addr((hw.fbp & 0xFF000000u) | (arg & 0x00FFFFFFu));
                break;
            case GE_CMD_FBW:
                hw.fbw = arg & 0xFFFFu;
                hw.fbp = normalize_ge_vram_addr((hw.fbp & 0x00FFFFFFu) | ((arg & 0x00FF0000u) << 8));
                break;
            case GE_CMD_PSM:
                hw.fb_psm = arg & 3u;
                break;

            case GE_CMD_TBP0: {
                const uint32_t na = (hw.tex_addr[0] & 0xFF000000u) | (arg & 0x00FFFFFFu);
                if (hw.tex_addr[0] != na) {
                    hw.tex_addr[0] = na;
                    hw.tex_dirty   = true;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TBW0: {
                const uint32_t nb = arg & 0xFFFFu;
                const uint32_t na = (hw.tex_addr[0] & 0x00FFFFFFu) | ((arg & 0x00FF0000u) << 8);
                if (hw.tex_bufw[0] != nb || hw.tex_addr[0] != na) {
                    hw.tex_bufw[0] = nb;
                    hw.tex_addr[0] = na;
                    hw.tex_dirty   = true;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TSIZE0: {
                const uint32_t ts = arg & 0x0F0Fu;
                if (hw.tex_size[0] != ts) {
                    hw.tex_size[0] = ts;
                    hw.tex_dirty   = true;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TMAP:
                hw.tmap_mode = arg & 3u;
                hw.tmap_src  = (arg >> 8) & 3u;
                break;
            case GE_CMD_TSHADE:
                hw.tshade_u = arg & 3u;
                hw.tshade_v = (arg >> 8) & 3u;
                break;
            case GE_CMD_TMODE: {
                const bool sw = (arg & 1u) != 0;
                if (hw.tex_swizzle != sw) {
                    hw.tex_swizzle = sw;
                    hw.tex_dirty   = true;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TPSM: {
                const uint32_t fmt = arg & 0xFu;
                if (hw.tex_format != fmt) {
                    hw.tex_format = fmt;
                    hw.tex_dirty  = true;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_CBP:
                hw.clut_addr  = (hw.clut_addr & 0xFF000000u) | (arg & 0x00FFFFFFu);
                break;
            case GE_CMD_CBW:
                hw.clut_addr  = (hw.clut_addr & 0x00FFFFFFu) | ((arg & 0x00FF0000u) << 8);
                break;
            case GE_CMD_CMODE: {
                const uint32_t cm = arg & 0x001FFF7Fu;
                if (hw.clut_mode != cm) {
                    hw.clut_mode        = cm;
                    hw.clut_cache_dirty = (hw.clut_raw_bytes > 0u);
                    hw.clut_dirty       = true;
                    hw.tex_desc_dirty   = true;
                }
                break;
            }
            case GE_CMD_CLOAD:
                load_clut(hw, mem, arg & 0xFFu);
                break;
            case GE_CMD_TFILTER: {
                const bool min_l = (arg & 1u) != 0;
                const bool mag_l = ((arg >> 8) & 1u) != 0;
                if (hw.tex_min_linear != min_l || hw.tex_mag_linear != mag_l) {
                    hw.tex_min_linear = min_l;
                    hw.tex_mag_linear = mag_l;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TWRAP: {
                const bool cu = (arg & 1u) != 0;
                const bool cv = ((arg >> 8) & 1u) != 0;
                if (hw.tex_clamp_u != cu || hw.tex_clamp_v != cv) {
                    hw.tex_clamp_u = cu;
                    hw.tex_clamp_v = cv;
                    hw.tex_desc_dirty = true;
                }
                break;
            }
            case GE_CMD_TFUNC: {
                const uint32_t tf = arg & 7u;
                const bool tcc    = (arg & 0x100u) != 0;
                const bool dbl    = (arg & 0x10000u) != 0;
                if (hw.tex_tcc != tcc) {
                    hw.tex_tcc = tcc;
                    hw.state_dirty = true;
                }
                if (hw.tex_func != tf) {
                    hw.tex_func = tf;
                    hw.tex_desc_dirty = true;
                }
                if (hw.tex_color_double != dbl) {
                    hw.tex_color_double = dbl;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_TEC: {
                const uint32_t ec = arg & 0x00FFFFFFu;
                if (hw.tex_env_color != ec) {
                    hw.tex_env_color = ec;
                    hw.state_dirty = true;
                }
                break;
            }
            case GE_CMD_TFLUSH:
                ++hw.tflush_epoch;
                hw.tex_dirty = true;
                hw.tex_desc_dirty = true;
                break;

            case GE_CMD_XBP1:
                hw.xbp1 = normalize_ge_vram_addr((hw.xbp1 & 0xFF000000u) | (arg & 0x00FFFFFFu));
                break;
            case GE_CMD_XBW1:
                hw.xbw1 = arg & 0xFFFFu;
                hw.xbp1 = normalize_ge_vram_addr((hw.xbp1 & 0x00FFFFFFu) | ((arg & 0x00FF0000u) << 8));
                break;
            case GE_CMD_XBP2:
                hw.xbp2 = normalize_ge_vram_addr((hw.xbp2 & 0xFF000000u) | (arg & 0x00FFFFFFu));
                break;
            case GE_CMD_XBW2:
                hw.xbw2 = arg & 0xFFFFu;
                hw.xbp2 = normalize_ge_vram_addr((hw.xbp2 & 0x00FFFFFFu) | ((arg & 0x00FF0000u) << 8));
                break;
            case GE_CMD_XPOS1: hw.xpos1 = arg; break;
            case GE_CMD_XPOS2: hw.xpos2 = arg; break;
            case GE_CMD_XSIZE: hw.xsize = arg; break;
            case GE_CMD_XSTART: {
                const uint32_t bpp = (arg & 1u) ? 4u : 2u;
                const uint32_t sx  = hw.xpos1 & 0x3FFu;
                const uint32_t sy  = (hw.xpos1 >> 10) & 0x3FFu;
                const uint32_t dx  = hw.xpos2 & 0x3FFu;
                const uint32_t dy  = (hw.xpos2 >> 10) & 0x3FFu;
                const uint32_t w   = (hw.xsize & 0x3FFu) + 1u;
                const uint32_t h   = ((hw.xsize >> 10) & 0x3FFu) + 1u;
                const uint32_t sbw = hw.xbw1 ? hw.xbw1 : w;
                const uint32_t dbw = hw.xbw2 ? hw.xbw2 : w;
                if (hw.xbp1 != 0u && hw.xbp2 != 0u) {
                    const bool src_is_disp = display_is_known_fbp(hw.xbp1);
                    const bool src_is_gpu  = src_is_disp || (hw.gpu_rts.find(hw.xbp1) != hw.gpu_rts.end());
                    const bool dst_is_disp = display_is_known_fbp(hw.xbp2);
                    const bool dst_is_edram = (hw.xbp2 >= GuestMemory::EDRAM_BASE &&
                                               hw.xbp2 < GuestMemory::EDRAM_BASE + GuestMemory::EDRAM_SIZE);
                    if (gfx.is_initialized() && src_is_gpu && dst_is_edram) {
                        const uint32_t src_rt = src_is_disp ? 0u : hw.xbp1;
                        const uint32_t dst_rt = dst_is_disp ? 0u : hw.xbp2;
                        uint32_t dst_w = 480u;
                        uint32_t dst_h = 272u;
                        if (dst_rt != 0u) {
                            auto& dent = hw.gpu_rts[dst_rt];
                            dent.fbp       = dst_rt;
                            dent.logical_w = std::max<uint32_t>(dent.logical_w, std::clamp<uint32_t>(dbw, 16u, 512u));
                            dent.logical_h = std::max<uint32_t>(dent.logical_h, std::clamp<uint32_t>(dy + h, 16u, 512u));
                            dent.psm       = hw.fb_psm;
                            dent.gpu_epoch = hw.exec_epoch;
                            dst_w = dent.logical_w;
                            dst_h = dent.logical_h;
                        }
                        gfx.ge_copy_rt(src_rt, sx, sy, w, h, dst_rt, dst_w, dst_h, dx, dy);
                    } else {
                        if (hw.gpu_rts.erase(hw.xbp2) > 0 && gfx.is_initialized()) {
                            gfx.ge_invalidate_rt(hw.xbp2);
                        }
                        const uint32_t row_bytes = w * bpp;
                        for (uint32_t y = 0; y < h; ++y) {
                            const uint32_t s_addr = hw.xbp1 + ((sy + y) * sbw + sx) * bpp;
                            const uint32_t d_addr = hw.xbp2 + ((dy + y) * dbw + dx) * bpp;
                            if (mem.is_valid(s_addr, row_bytes) && mem.is_valid(d_addr, row_bytes)) {
                                std::memmove(mem.ptr(d_addr), mem.ptr(s_addr), row_bytes);
                            }
                        }
                        const uint32_t d_start = hw.xbp2 + (dy * dbw + dx) * bpp;
                        const size_t   d_bytes = (static_cast<size_t>(h - 1u) * dbw + w) * bpp;
                        mark_edram_dirty(hw, d_start, d_bytes);
                        if (!dst_is_edram) {
                            ++hw.ram_write_epoch;
                        }
                        ++hw.exec_epoch;
                        ++hw.tflush_epoch;
                        hw.tex_dirty = true;
                        hw.tex_desc_dirty = true;
                    }
                }
                break;
            }

            default:
                if (op >= GE_CMD_LTYPE0 && op <= GE_CMD_LTYPE3) {
                    hw.lights[op - GE_CMD_LTYPE0].type = arg;
                } else if (op >= GE_CMD_LX0 && op <= GE_CMD_LZ3) {
                    const uint32_t d = op - GE_CMD_LX0;
                    auto& l = hw.lights[d / 3u];
                    const float v = f24_to_f32(arg);
                    if (d % 3u == 0u) l.x = v; else if (d % 3u == 1u) l.y = v; else l.z = v;
                } else if (op >= GE_CMD_LDX0 && op <= GE_CMD_LDZ3) {
                    const uint32_t d = op - GE_CMD_LDX0;
                    auto& l = hw.lights[d / 3u];
                    const float v = f24_to_f32(arg);
                    if (d % 3u == 0u) l.sx = v; else if (d % 3u == 1u) l.sy = v; else l.sz = v;
                } else if (op >= GE_CMD_LKA0 && op <= GE_CMD_LKC3) {
                    const uint32_t d = op - GE_CMD_LKA0;
                    auto& l = hw.lights[d / 3u];
                    const float v = f24_to_f32(arg);
                    if (d % 3u == 0u) l.ka = v; else if (d % 3u == 1u) l.kb = v; else l.kc = v;
                } else if (op >= GE_CMD_LKS0 && op <= GE_CMD_LKS3) {
                    hw.lights[op - GE_CMD_LKS0].spot_exp = f24_to_f32(arg);
                } else if (op >= GE_CMD_LKO0 && op <= GE_CMD_LKO3) {
                    hw.lights[op - GE_CMD_LKO0].spot_cutoff = f24_to_f32(arg);
                } else if (op >= GE_CMD_LAC0 && op <= GE_CMD_LSC3) {
                    const uint32_t d = op - GE_CMD_LAC0;
                    auto& l = hw.lights[d / 3u];
                    const uint32_t c = arg & 0x00FFFFFFu;
                    if (d % 3u == 0u) l.amb = c; else if (d % 3u == 1u) l.diff = c; else l.spec = c;
                }
                break;
        }
    }
    list.status = SCE_GE_LIST_COMPLETED;
}

// --- HLE NID Handlers ---

void hle_sceGeEdramGetAddr(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = GuestMemory::EDRAM_BASE;
}

void hle_sceGeEdramGetSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = GuestMemory::EDRAM_SIZE;
}

void hle_sceGeEdramSetAddrTranslation(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t prev = g_ge().edram_addr_translation;
    g_ge().edram_addr_translation = ctx.gpr[4];
    ctx.gpr[2] = prev;
}

void hle_sceGeSetCallback(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t cb_addr = ctx.gpr[4];
    if (!mem.is_valid(cb_addr, 16)) {
        ctx.gpr[2] = static_cast<uint32_t>(-1);
        return;
    }
    GeCallback cb{};
    cb.signal_func = mem.read32(cb_addr + 0);
    cb.signal_arg  = mem.read32(cb_addr + 4);
    cb.finish_func = mem.read32(cb_addr + 8);
    cb.finish_arg  = mem.read32(cb_addr + 12);

    auto& ge = g_ge();
    const int32_t cbid = ge.next_cbid++;
    ge.callbacks[cbid] = cb;
    ctx.gpr[2] = static_cast<uint32_t>(cbid);
}

void hle_sceGeUnsetCallback(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t cbid = static_cast<int32_t>(ctx.gpr[4]);
    g_ge().callbacks.erase(cbid);
    ctx.gpr[2] = 0;
}

void hle_sceGeListEnQueue(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t list_addr  = ctx.gpr[4];
    const uint32_t stall_addr = ctx.gpr[5];
    const int32_t  cbid       = static_cast<int32_t>(ctx.gpr[6]);
    const uint32_t arg_addr   = ctx.gpr[7];

    auto& ge = g_ge();
    const int32_t qid = ge.next_qid++;
    GeDisplayList list{};
    list.id         = qid;
    list.start_addr = list_addr;
    list.pc         = list_addr;
    list.stall_addr = stall_addr;
    list.cbid       = cbid;
    if (arg_addr != 0 && mem.is_valid(arg_addr, 8)) {
        list.context_addr = mem.read32(arg_addr + 4);
    }

    auto [it, inserted] = ge.lists.emplace(qid, std::move(list));
    (void)inserted;
    execute_display_list(it->second, ctx, mem);
    ctx.gpr[2] = static_cast<uint32_t>(qid);
}

void hle_sceGeListEnQueueHead(CpuContext& ctx, GuestMemory& mem) {
    hle_sceGeListEnQueue(ctx, mem);
}

void hle_sceGeListUpdateStallAddr(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  qid        = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t stall_addr = ctx.gpr[5];

    auto& ge = g_ge();
    auto it = ge.lists.find(qid);
    if (it == ge.lists.end()) {
        ctx.gpr[2] = static_cast<uint32_t>(SCE_KERNEL_ERROR_INVALID_ID);
        return;
    }
    it->second.stall_addr = stall_addr;
    execute_display_list(it->second, ctx, mem);
    ctx.gpr[2] = 0;
}

void hle_sceGeListSync(CpuContext& ctx, GuestMemory& mem) {
    const int32_t qid       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t sync_type = static_cast<int32_t>(ctx.gpr[5]);

    auto& ge = g_ge();
    auto it = ge.lists.find(qid);
    if (it == ge.lists.end()) {
        ctx.gpr[2] = static_cast<uint32_t>(SCE_GE_LIST_COMPLETED);
        return;
    }

    if (it->second.status != SCE_GE_LIST_COMPLETED && sync_type == 0) {
        // Force completion if blocking sync is requested so we never hang
        it->second.stall_addr = 0;
        execute_display_list(it->second, ctx, mem);
    }
    ctx.gpr[2] = static_cast<uint32_t>(it->second.status);
}

void hle_sceGeDrawSync(CpuContext& ctx, GuestMemory& mem) {
    const int32_t sync_type = static_cast<int32_t>(ctx.gpr[4]);
    auto& ge = g_ge();
    for (auto& [id, list] : ge.lists) {
        (void)id;
        if (list.status != SCE_GE_LIST_COMPLETED && sync_type == 0) {
            list.stall_addr = 0;
            execute_display_list(list, ctx, mem);
        }
    }
    psp_gfx::get_gfx_backend().ge_flush();
    ctx.gpr[2] = static_cast<uint32_t>(SCE_GE_LIST_COMPLETED);
}

void hle_sceGeListDeQueue(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t qid = static_cast<int32_t>(ctx.gpr[4]);
    g_ge().lists.erase(qid);
    ctx.gpr[2] = 0;
}

void hle_sceGeGetMtx(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  type     = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t dst_addr = ctx.gpr[5];
    const auto& hw = g_ge().hw;

    if (type >= 0 && type <= 7) {
        mem.write_bytes(dst_addr, &hw.bone_mtx[static_cast<size_t>(type) * 12u], 12u * sizeof(float));
    } else if (type == 8) {
        mem.write_bytes(dst_addr, hw.world_mtx.data(), 12u * sizeof(float));
    } else if (type == 9) {
        mem.write_bytes(dst_addr, hw.view_mtx.data(), 12u * sizeof(float));
    } else if (type == 10) {
        mem.write_bytes(dst_addr, hw.proj_mtx.data(), 16u * sizeof(float));
    } else if (type == 11) {
        mem.write_bytes(dst_addr, hw.tgen_mtx.data(), 12u * sizeof(float));
    } else {
        ctx.gpr[2] = static_cast<uint32_t>(SCE_KERNEL_ERROR_INVALID_INDEX);
        return;
    }
    ctx.gpr[2] = 0;
}

void hle_sceGeSaveContext(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t dst_addr = ctx.gpr[4];
    if (mem.is_valid(dst_addr, 2048)) {
        mem.write_bytes(dst_addr, g_ge().hw.cmd_regs.data(), 256u * sizeof(uint32_t));
    }
    ctx.gpr[2] = 0;
}

void hle_sceGeRestoreContext(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t src_addr = ctx.gpr[4];
    if (mem.is_valid(src_addr, 2048)) {
        auto& hw = g_ge().hw;
        mem.read_bytes(src_addr, hw.cmd_regs.data(), 256u * sizeof(uint32_t));
        hw.mtx_dirty = true;
        hw.state_dirty = true;
        hw.tex_dirty = true;
        hw.tex_desc_dirty = true;
    }
    ctx.gpr[2] = 0;
}

void hle_sceGeGetCmd(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t cmd = ctx.gpr[4] & 0xFFu;
    ctx.gpr[2] = g_ge().hw.cmd_regs[cmd];
}

void hle_sceGeBreak(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0;
}

void hle_sceGeContinue(CpuContext& ctx, GuestMemory& mem) {
    auto& ge = g_ge();
    for (auto& [id, list] : ge.lists) {
        (void)id;
        if (list.status == SCE_GE_LIST_PAUSED) {
            list.status = SCE_GE_LIST_DRAWING;
            execute_display_list(list, ctx, mem);
        }
    }
    ctx.gpr[2] = 0;
}

} // namespace

void init_ge_hle() {
    auto& ge = g_ge();
    ge = GeSystemState{};
    ge.hw.tex_cache.reserve(8192u);
    ge.hw.vtx_cache.reserve(2048u);
    ge.hw.gpu_rts.reserve(32u);
    ge.hw.unswizzle_scratch.reserve(256u * 1024u);
    ge.hw.edram_sv_scratch.reserve(512u);
    ge.verts_scratch.reserve(4096u);
    ge.flat_scratch.reserve(4096u);
    ge.patch_out_scratch.reserve(1024u);
    ge.patch_grid_scratch.reserve(512u);
}

void register_ge_hle() {
    auto& table = NidTable::global();
    table.register_handler(0xE47E40E4u, "sceGe_user", "sceGeEdramGetAddr",            hle_sceGeEdramGetAddr);
    table.register_handler(0x1F6752ADu, "sceGe_user", "sceGeEdramGetSize",            hle_sceGeEdramGetSize);
    table.register_handler(0xB77905EAu, "sceGe_user", "sceGeEdramSetAddrTranslation", hle_sceGeEdramSetAddrTranslation);
    table.register_handler(0xA4FC06A4u, "sceGe_user", "sceGeSetCallback",             hle_sceGeSetCallback);
    table.register_handler(0x05DB22CEu, "sceGe_user", "sceGeUnsetCallback",           hle_sceGeUnsetCallback);
    table.register_handler(0xAB49E76Au, "sceGe_user", "sceGeListEnQueue",             hle_sceGeListEnQueue);
    table.register_handler(0x1C0D95A6u, "sceGe_user", "sceGeListEnQueueHead",         hle_sceGeListEnQueueHead);
    table.register_handler(0xE0D68148u, "sceGe_user", "sceGeListUpdateStallAddr",     hle_sceGeListUpdateStallAddr);
    table.register_handler(0x03444EB4u, "sceGe_user", "sceGeListSync",                hle_sceGeListSync);
    table.register_handler(0xB287BD61u, "sceGe_user", "sceGeDrawSync",                hle_sceGeDrawSync);
    table.register_handler(0x0BF608FBu, "sceGe_user", "sceGeListDeQueue",             hle_sceGeListDeQueue);
    table.register_handler(0x57C8945Bu, "sceGe_user", "sceGeGetMtx",                  hle_sceGeGetMtx);
    table.register_handler(0x438A385Au, "sceGe_user", "sceGeSaveContext",             hle_sceGeSaveContext);
    table.register_handler(0x4C06E472u, "sceGe_user", "sceGeRestoreContext",          hle_sceGeRestoreContext);
    table.register_handler(0xDC93CFEFu, "sceGe_user", "sceGeGetCmd",                  hle_sceGeGetCmd);
    table.register_handler(0xB448EC0Du, "sceGe_user", "sceGeBreak",                   hle_sceGeBreak);
    table.register_handler(0xA923E602u, "sceGe_user", "sceGeContinue",                hle_sceGeContinue);
}

} // namespace psp_hle
