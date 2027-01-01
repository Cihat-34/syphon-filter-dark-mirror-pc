#include "psp_hle/display_hle.hpp"

#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/ge_hle.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace psp_hle {

namespace {

using SteadyClock = std::chrono::steady_clock;
constexpr std::chrono::nanoseconds kVblankPeriodNs{16'683'333}; // 59.94 Hz
constexpr std::chrono::nanoseconds kMaxVblankLagNs{20'000'000};   // cap catch-up slack at ~1.2 frames to prevent multi-frame bursts
constexpr std::chrono::nanoseconds kSpinWindowHighResNs{1'000'000}; // ~1.0 ms spin with high-res waitable timer
constexpr std::chrono::nanoseconds kSpinWindowFallbackNs{1'500'000};

class HighResWaiter {
public:
    HighResWaiter() noexcept {
#ifdef _WIN32
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
    }
    ~HighResWaiter() {
#ifdef _WIN32
        if (timer_ != nullptr) {
            CloseHandle(timer_);
            timer_ = nullptr;
        }
#endif
    }
    HighResWaiter(const HighResWaiter&) = delete;
    HighResWaiter& operator=(const HighResWaiter&) = delete;

    [[nodiscard]] bool has_high_res_timer() const noexcept {
#ifdef _WIN32
        return timer_ != nullptr;
#else
        return false;
#endif
    }

    void sleep_for_ns(int64_t ns) const noexcept {
        if (ns <= 0) return;
#ifdef _WIN32
        if (timer_ != nullptr) {
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>(ns / 100LL);
            if (due.QuadPart < 0 && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(timer_, INFINITE);
                return;
            }
        }
#endif
        std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
    }

private:
#ifdef _WIN32
    HANDLE timer_ = nullptr;
#endif
};

[[nodiscard]] bool is_fps_unlocked() noexcept {
    static const bool unlocked = []() noexcept {
        const char* env = std::getenv("SF_UNLOCK_FPS");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return unlocked;
}

[[nodiscard]] bool is_gfx_prof_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("SF_GFX_PROF");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

uint32_t prof_setfb_cnt   = 0;
uint32_t prof_waitvbl_cnt = 0;
uint32_t prof_pace_cnt    = 0;
int64_t  prof_pace_sleep_ns = 0;
uint32_t prof_late_cnt      = 0; // frames that reached the vblank after their deadline
int64_t  prof_late_max_ns   = 0;
SteadyClock::time_point prof_disp_last_tp{};

int32_t  g_mode         = 0;
uint32_t g_width        = 480u;
uint32_t g_height       = 272u;
uint32_t g_topaddr      = 0u;
uint32_t g_known_fbp[2] = {0x04000000u, 0x04044000u};
uint32_t g_known_fbp_idx = 0u;
uint32_t g_bufferwidth  = 512u;
uint32_t g_pixelformat            = 3u; // PSM_8888
uint32_t g_vcount                 = 0u;
uint32_t g_last_present_vcount    = UINT32_MAX;
bool     g_presented_since_vblank = false;
bool     g_has_vblank_anchor      = false;
uint64_t g_epoch_virtual_us       = 0u;
SteadyClock::time_point g_epoch_real_tp{};
SteadyClock::time_point g_last_vblank_tp{};

uint32_t current_hcount_from_clock() noexcept {
    if (g_last_vblank_tp.time_since_epoch().count() == 0) {
        return 0u;
    }
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        SteadyClock::now() - g_last_vblank_tp).count();
    if (elapsed_ns <= 0) return 0u;
    const uint64_t phase_ns = static_cast<uint64_t>(elapsed_ns) % static_cast<uint64_t>(kVblankPeriodNs.count());
    return static_cast<uint32_t>((phase_ns * 272ull) / static_cast<uint64_t>(kVblankPeriodNs.count()));
}

void hle_sceDisplaySetMode(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_mode   = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t w = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t h = static_cast<int32_t>(ctx.gpr[6]);
    g_width  = (w > 0) ? static_cast<uint32_t>(w) : 480u;
    g_height = (h > 0) ? static_cast<uint32_t>(h) : 272u;
    ctx.gpr[2] = 0u;
}

void hle_sceDisplayGetMode(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t pmode   = ctx.gpr[4];
    const uint32_t pwidth  = ctx.gpr[5];
    const uint32_t pheight = ctx.gpr[6];
    if (pmode != 0u && mem.is_valid(pmode, 4)) {
        mem.write32(pmode, static_cast<uint32_t>(g_mode));
    }
    if (pwidth != 0u && mem.is_valid(pwidth, 4)) {
        mem.write32(pwidth, g_width);
    }
    if (pheight != 0u && mem.is_valid(pheight, 4)) {
        mem.write32(pheight, g_height);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceDisplaySetFrameBuf(CpuContext& ctx, GuestMemory& mem) {
    ++prof_setfb_cnt;
    g_topaddr     = ctx.gpr[4];
    if (g_topaddr != 0u) {
        const uint32_t norm = 0x04000000u | (g_topaddr & 0x001FFFFFu);
        if (g_known_fbp[0] != norm && g_known_fbp[1] != norm) {
            g_known_fbp[g_known_fbp_idx & 1u] = norm;
            ++g_known_fbp_idx;
        }
    }
    const int32_t bw = static_cast<int32_t>(ctx.gpr[5]);
    g_bufferwidth = (bw > 0) ? static_cast<uint32_t>(bw) : 512u;
    g_pixelformat = ctx.gpr[6] & 3u;

    auto& gfx = psp_gfx::get_gfx_backend();
    if (gfx.is_initialized()) {
        // Pace tight 2D/briefing/FMV loops that call sceDisplaySetFrameBuf without WaitVblankStart
        // so they cannot present at 700+ FPS or outrun 59.94 Hz (1.0x real-time) when not unlocked.
        while (g_last_present_vcount == g_vcount && !is_fps_unlocked() &&
               !gfx.should_quit() && !ctx.halted) {
            kernel_wait_vblank();
        }
        if (gfx.should_quit()) {
            ctx.halted = true;
        } else {
            psp_gfx::FramebufferDesc fb{};
            fb.data         = (g_topaddr != 0u) ? mem.ptr(g_topaddr) : nullptr;
            fb.buffer_width = g_bufferwidth;
            fb.width        = g_width;
            fb.height       = g_height;
            fb.format       = static_cast<psp_gfx::PspPixelFormat>(g_pixelformat);
            gfx.present_framebuffer(fb, false);
            g_presented_since_vblank = true;
            g_last_present_vcount    = g_vcount;

            if (gfx.should_quit()) {
                ctx.halted = true;
            }
        }
    }

    ctx.gpr[2] = 0u;
}

void hle_sceDisplayGetFrameBuf(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t ptopaddr     = ctx.gpr[4];
    const uint32_t pbufferwidth = ctx.gpr[5];
    const uint32_t ppixelformat = ctx.gpr[6];
    if (ptopaddr != 0u && mem.is_valid(ptopaddr, 4)) {
        mem.write32(ptopaddr, g_topaddr);
    }
    if (pbufferwidth != 0u && mem.is_valid(pbufferwidth, 4)) {
        mem.write32(pbufferwidth, g_bufferwidth);
    }
    if (ppixelformat != 0u && mem.is_valid(ppixelformat, 4)) {
        mem.write32(ppixelformat, g_pixelformat);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceDisplayWaitVblankStart(CpuContext& ctx, GuestMemory& /*mem*/) {
    ++prof_waitvbl_cnt;

    auto& gfx = psp_gfx::get_gfx_backend();
    if (gfx.is_initialized()) {
        if (gfx.should_quit()) {
            ctx.halted = true;
        } else if (!g_presented_since_vblank) {
            if (!gfx.poll_events() || gfx.should_quit()) {
                ctx.halted = true;
            } else {
                gfx.present_frame();
            }
        }
    }
    g_presented_since_vblank = false;

    if (!ctx.halted) {
        kernel_wait_vblank();
    }
    ctx.gpr[2] = 0u;
}

void hle_sceDisplayWaitVblankStartCB(CpuContext& ctx, GuestMemory& mem) {
    {
        CpuContext cb_ctx = ctx;
        NidTable::global().dispatch(0x349d6d6cu, "ThreadManForUser", "sceKernelCheckCallback", cb_ctx, mem);
        if (cb_ctx.halted) ctx.halted = true;
    }
    hle_sceDisplayWaitVblankStart(ctx, mem);
}

void hle_sceDisplayGetVcount(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_vcount;
}

void hle_sceDisplayIsVblank(CpuContext& ctx, GuestMemory& /*mem*/) {
    // PSP VBlank occupies the final ~16 scanlines of the 272-line 59.94 Hz frame.
    ctx.gpr[2] = (current_hcount_from_clock() >= 256u) ? 1u : 0u;
}

void hle_sceDisplayGetFramePerSec(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.fpr[0] = 59.94005994f;
    ctx.gpr[2] = 0u;
}

void hle_sceDisplayGetAccumulatedHcount(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_vcount * 272u + current_hcount_from_clock();
}

void hle_sceDisplayGetCurrentHcount(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = current_hcount_from_clock();
}

} // namespace

void init_display_hle() {
    g_mode        = 0;
    g_width       = 480u;
    g_height      = 272u;
    g_topaddr     = 0u;
    g_known_fbp[0] = 0x04000000u;
    g_known_fbp[1] = 0x04044000u;
    g_known_fbp_idx = 0u;
    g_bufferwidth = 512u;
    g_pixelformat            = 3u;
    g_vcount                 = 0u;
    g_last_present_vcount    = UINT32_MAX;
    g_presented_since_vblank = false;
    g_has_vblank_anchor      = false;
    g_epoch_virtual_us       = 0u;
    g_epoch_real_tp          = {};
    g_last_vblank_tp         = {};
}

void display_pace_vblank(uint64_t virtual_time_us) {
    ++g_vcount;
    const auto pace_t0 = SteadyClock::now();
    g_last_vblank_tp = pace_t0;

    auto& gfx = psp_gfx::get_gfx_backend();
    if (!gfx.is_initialized() || gfx.should_quit()) {
        return;
    }
    const bool prof     = is_gfx_prof_enabled();
    const bool unlocked = is_fps_unlocked();
    if (unlocked && !prof) {
        return;
    }
    ++prof_pace_cnt;
    if (!unlocked) {
        static HighResWaiter waiter;
        const auto spin_win = waiter.has_high_res_timer() ? kSpinWindowHighResNs : kSpinWindowFallbackNs;
        const auto now      = pace_t0;

        if (!g_has_vblank_anchor || virtual_time_us < g_epoch_virtual_us) {
            g_epoch_real_tp     = now;
            g_epoch_virtual_us  = virtual_time_us;
            g_has_vblank_anchor = true;
        } else {
            const auto target_tp =
                g_epoch_real_tp + std::chrono::microseconds(virtual_time_us - g_epoch_virtual_us);
            if (prof && now > target_tp + std::chrono::milliseconds(1)) {
                ++prof_late_cnt;
                prof_late_max_ns = std::max<int64_t>(
                    prof_late_max_ns, std::chrono::duration_cast<std::chrono::nanoseconds>(now - target_tp).count());
            }
            if (now > target_tp + kMaxVblankLagNs) {
                // Re-anchor after extended OS stalls or heavy disc I/O to avoid catch-up bursts.
                g_epoch_real_tp    = now;
                g_epoch_virtual_us = virtual_time_us;
            } else if (now < target_tp) {
                const auto remaining = target_tp - now;
                if (remaining > spin_win) {
                    waiter.sleep_for_ns((remaining - spin_win).count());
                }
                while (SteadyClock::now() < target_tp) {
#ifdef _WIN32
                    YieldProcessor();
#else
                    std::this_thread::yield();
#endif
                }
                g_last_vblank_tp = SteadyClock::now();
            }
        }
    }
    if (is_gfx_prof_enabled()) {
        const auto pace_t1 = SteadyClock::now();
        prof_pace_sleep_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(pace_t1 - pace_t0).count();
        if (prof_disp_last_tp.time_since_epoch().count() == 0) {
            prof_disp_last_tp = pace_t1;
        } else {
            const double dt_s = std::chrono::duration<double>(pace_t1 - prof_disp_last_tp).count();
            if (dt_s >= 1.0) {
                std::fprintf(stderr,
                             "[PROF_DISP] dt=%.2fs pace=%.1f/s setfb=%.1f/s waitvbl=%.1f/s avg_pace_sleep=%.2fms late=%u max_late=%.1fms\n",
                             dt_s, prof_pace_cnt / dt_s, prof_setfb_cnt / dt_s, prof_waitvbl_cnt / dt_s,
                             prof_pace_cnt ? (prof_pace_sleep_ns / 1e6 / prof_pace_cnt) : 0.0,
                             prof_late_cnt, prof_late_max_ns / 1e6);
                prof_late_cnt    = 0;
                prof_late_max_ns = 0;
                prof_pace_cnt = prof_setfb_cnt = prof_waitvbl_cnt = 0;
                prof_pace_sleep_ns = 0;
                prof_disp_last_tp = pace_t1;
            }
        }
    }
}

bool display_is_known_fbp(uint32_t normalized_fbp) noexcept {
    return normalized_fbp == g_known_fbp[0] || normalized_fbp == g_known_fbp[1];
}

uint32_t display_pixel_format() noexcept {
    return g_pixelformat;
}

void register_display_hle() {
    auto& nids = NidTable::global();
    nids.register_handler(0x0e20f177u, "sceDisplay", "sceDisplaySetMode", hle_sceDisplaySetMode);
    nids.register_handler(0xdea197d4u, "sceDisplay", "sceDisplayGetMode", hle_sceDisplayGetMode);
    nids.register_handler(0x289d82feu, "sceDisplay", "sceDisplaySetFrameBuf", hle_sceDisplaySetFrameBuf);
    nids.register_handler(0xeeda2e54u, "sceDisplay", "sceDisplayGetFrameBuf", hle_sceDisplayGetFrameBuf);
    nids.register_handler(0x984c27e7u, "sceDisplay", "sceDisplayWaitVblankStart", hle_sceDisplayWaitVblankStart);
    nids.register_handler(0x46f186c3u, "sceDisplay", "sceDisplayWaitVblankStartCB", hle_sceDisplayWaitVblankStartCB);
    nids.register_handler(0x36cdfadeu, "sceDisplay", "sceDisplayWaitVblank", hle_sceDisplayWaitVblankStart);
    nids.register_handler(0x8eb9ec49u, "sceDisplay", "sceDisplayWaitVblankCB", hle_sceDisplayWaitVblankStartCB);
    nids.register_handler(0x9c6eaad7u, "sceDisplay", "sceDisplayGetVcount", hle_sceDisplayGetVcount);
    nids.register_handler(0x4d4e10ecu, "sceDisplay", "sceDisplayIsVblank", hle_sceDisplayIsVblank);
    nids.register_handler(0xdba6c4c4u, "sceDisplay", "sceDisplayGetFramePerSec", hle_sceDisplayGetFramePerSec);
    nids.register_handler(0x773dd3a3u, "sceDisplay", "sceDisplayGetAccumulatedHcount", hle_sceDisplayGetAccumulatedHcount);
    nids.register_handler(0x210eab3au, "sceDisplay", "sceDisplayGetCurrentHcount", hle_sceDisplayGetCurrentHcount);
}

} // namespace psp_hle
