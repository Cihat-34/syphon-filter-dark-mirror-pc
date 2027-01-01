#include "psp_hle/aim_hook.hpp"
#include "psp_hle/ctrl_hle.hpp"

#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/nid_table.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace psp_hle {

namespace {

uint32_t g_sampling_cycle = 0u;
uint32_t g_sampling_mode  = 0u; // 0 = digital (PSP_CTRL_MODE_DIGITAL), 1 = analog (PSP_CTRL_MODE_ANALOG)
uint32_t g_timestamp      = 0u;
uint32_t g_prev_buttons   = 0u;
uint32_t g_latch_make     = 0u;
uint32_t g_latch_break    = 0u;
uint32_t g_latch_press    = 0u;
uint32_t g_latch_release       = 0u;
uint32_t g_patched_ctrl_obj    = 0u;
uint32_t g_last_logged_buttons = 0xFFFFFFFFu;
bool     g_prev_cutscene       = true;
float    g_last_pad_dz         = 20.0f;
auto     g_start_time          = std::chrono::steady_clock::now();

struct OrigCamSensTable {
    bool     valid             = false;
    bool     patched           = false;
    float    min_max[3][4]{};  // [entry][yaw_min, yaw_max, pitch_min, pitch_max]
    float    accel[4]{};       // 0x08E118C4, 0x08E118CC, 0x08E118D4, 0x08E118DC
    float    decel[4]{};       // 0x08E118C8, 0x08E118D0, 0x08E118D8, 0x08E118E0
    uint32_t sticky_los_frames = 50u; // 0x08E116AC (stickyLOSFrames)
    float    sticky_speed[2]{};       // 0x08E116B4 (3rdP), 0x08E116FC (1stP)
    float    sticky_accel[2]{};       // 0x08E116B8 (3rdP), 0x08E11700 (1stP)
};
OrigCamSensTable g_cam_sens{};

static float read_f32(GuestMemory& mem, uint32_t addr) noexcept {
    return std::bit_cast<float>(mem.read32(addr));
}

static void write_f32(GuestMemory& mem, uint32_t addr, float v) noexcept {
    mem.write32(addr, std::bit_cast<uint32_t>(v));
}

static bool is_valid_guest_ram(uint32_t addr, uint32_t bytes) noexcept {
    return addr >= 0x08800000u && addr <= (0x0C000000u - bytes) && (addr & 3u) == 0u;
}

static bool chan_has_action(GuestMemory& mem, uint32_t chan_addr, uint32_t act) noexcept {
    const uint32_t cnt = std::min(mem.read32(chan_addr + 180u), 15u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (mem.read32(chan_addr + i * 12u) == act) {
            return true;
        }
    }
    return false;
}

struct CtrlActionSlot {
    uint32_t action_id = 0xFFFFFFFFu;
    uint32_t unk4      = 0xFFFFFFFFu;
    uint32_t flags     = 0u;
    bool     valid     = false;
};

static CtrlActionSlot remove_chan_action(GuestMemory& mem, uint32_t chan_addr, uint32_t act) noexcept {
    CtrlActionSlot out{};
    const uint32_t cnt = std::min(mem.read32(chan_addr + 180u), 15u);
    for (uint32_t s = 0u; s < cnt; ++s) {
        const uint32_t slot = chan_addr + s * 12u;
        if (mem.read32(slot) == act) {
            out.action_id = act;
            out.unk4      = mem.read32(slot + 4u);
            out.flags     = mem.read32(slot + 8u);
            out.valid     = true;
            for (uint32_t k = s + 1u; k < cnt; ++k) {
                const uint32_t dst = chan_addr + (k - 1u) * 12u;
                const uint32_t src = chan_addr + k * 12u;
                mem.write32(dst + 0u, mem.read32(src + 0u));
                mem.write32(dst + 4u, mem.read32(src + 4u));
                mem.write32(dst + 8u, mem.read32(src + 8u));
            }
            const uint32_t last = chan_addr + (cnt - 1u) * 12u;
            mem.write32(last + 0u, 0xFFFFFFFFu);
            mem.write32(last + 4u, 0xFFFFFFFFu);
            mem.write32(last + 8u, 0u);
            mem.write32(chan_addr + 180u, cnt - 1u);
            break;
        }
    }
    return out;
}

static void append_chan_action(GuestMemory& mem, uint32_t chan_addr, const CtrlActionSlot& item) noexcept {
    if (!item.valid) return;
    const uint32_t cnt = mem.read32(chan_addr + 180u);
    if (cnt >= 15u) return;
    const uint32_t slot = chan_addr + cnt * 12u;
    mem.write32(slot + 0u, item.action_id);
    mem.write32(slot + 4u, item.unk4);
    mem.write32(slot + 8u, item.flags);
    mem.write32(chan_addr + 180u, cnt + 1u);
}

static bool sync_direct_analog_preset(GuestMemory& mem, const psp_gfx::GfxBackend& gfx,
                                     bool* out_ctrl_ready = nullptr) noexcept {
    constexpr uint32_t kInputMgrPtrAddr = 0x08E38A00u;
    constexpr uint32_t kChanBaseOffset  = 0x188u;
    constexpr uint32_t kChanStride      = 0xC4u;
    constexpr uint32_t kActionsArrOff   = 3768u;
    constexpr uint32_t kActionsMaxOff   = 3772u;
    constexpr uint32_t kMinActions      = 17u; // actions_arr holds channel pointers 0..16

    const uint32_t mgr = mem.read32(kInputMgrPtrAddr);
    if (!is_valid_guest_ram(mgr, 32u)) {
        if (out_ctrl_ready) *out_ctrl_ready = false;
        return false;
    }
    const uint32_t ctrl_obj = mem.read32(mgr + 24u);
    if (!is_valid_guest_ram(ctrl_obj, 3856u)) {
        if (out_ctrl_ready) *out_ctrl_ready = false;
        return false;
    }
    const uint32_t actions_arr = mem.read32(ctrl_obj + kActionsArrOff);
    const uint16_t max_actions = mem.read16(ctrl_obj + kActionsMaxOff);
    if (max_actions < kMinActions || !is_valid_guest_ram(actions_arr, kMinActions * 4u)) {
        if (out_ctrl_ready) *out_ctrl_ready = false;
        return false;
    }
    if (out_ctrl_ready) *out_ctrl_ready = true;

    auto chan_addr = [ctrl_obj](uint32_t ch) noexcept -> uint32_t {
        return ctrl_obj + kChanBaseOffset + ch * kChanStride;
    };

    struct ActionRemap {
        uint32_t action_id;
        uint32_t std_chan;
        uint32_t adv_chan;
    };
    static constexpr ActionRemap kRemaps[] = {
        { 0u, 13u,  3u}, // Move Forward: Ly- <-> Triangle
        { 1u, 14u,  2u}, // Move Back:    Ly+ <-> Cross
        { 2u,  4u, 15u}, // Look Left:    Square <-> Lx-
        { 3u,  5u, 16u}, // Look Right:   Circle <-> Lx+
        { 4u,  3u, 13u}, // Look Up:      Triangle <-> Ly-
        { 5u,  2u, 14u}, // Look Down:    Cross <-> Ly+
        { 6u, 15u,  4u}, // Strafe Left:  Lx- <-> Square
        { 7u, 16u,  5u}, // Strafe Right: Lx+ <-> Circle
    };

    static constexpr ActionRemap kTraversalRemaps[] = {
        { 0x44u, 13u, 3u}, // RTL Rope/Tightrope/Rappel Forward/Up:  Ly- <-> Triangle (W)
        { 0x45u, 14u, 2u}, // RTL Rope/Tightrope/Rappel Back/Down:   Ly+ <-> Cross    (S)
        { 0x46u, 16u, 5u}, // RTL Rope/Tightrope/Rappel Right:       Lx+ <-> Circle   (D)
        { 0x47u, 15u, 4u}, // RTL Rope/Tightrope/Rappel Left:        Lx- <-> Square   (A)
        { 0x52u, 13u, 3u}, // Ledge traversal Up:                    Ly- <-> Triangle (W)
        { 0x53u, 13u, 3u}, // Ledge Climb Up / Vault:                Ly- <-> Triangle (W)
        { 0x54u, 14u, 2u}, // Ledge Drop Down:                       Ly+ <-> Cross    (S)
    };

    auto check_preset = [&](bool adv) noexcept -> bool {
        for (const auto& r : kRemaps) {
            const uint32_t ch = adv ? r.adv_chan : r.std_chan;
            if (!chan_has_action(mem, chan_addr(ch), r.action_id)) {
                return false;
            }
        }
        return true;
    };

    const bool is_standard = check_preset(false);
    const bool is_advanced = check_preset(true);

    const bool is_modern   = (gfx.control_profile() == psp_gfx::ControlProfile::MODERN_KBM_GAMEPAD);
    const bool want_analog = is_modern;

    const bool apply_adv  = want_analog && is_standard;
    const bool revert_std = (!want_analog && g_patched_ctrl_obj == ctrl_obj) && is_advanced;
    if (apply_adv || revert_std) {
        CtrlActionSlot moved[sizeof(kRemaps) / sizeof(kRemaps[0])]{};
        for (size_t r = 0; r < sizeof(kRemaps) / sizeof(kRemaps[0]); ++r) {
            const uint32_t src_c = apply_adv ? kRemaps[r].std_chan : kRemaps[r].adv_chan;
            moved[r] = remove_chan_action(mem, chan_addr(src_c), kRemaps[r].action_id);
        }
        for (size_t r = 0; r < sizeof(kRemaps) / sizeof(kRemaps[0]); ++r) {
            const uint32_t dst_c = apply_adv ? kRemaps[r].adv_chan : kRemaps[r].std_chan;
            append_chan_action(mem, chan_addr(dst_c), moved[r]);
        }
        g_patched_ctrl_obj = apply_adv ? ctrl_obj : 0u;
    }

    const bool result_adv = apply_adv ? true : (revert_std ? false : is_advanced);
    if (want_analog && result_adv) {
        for (const auto& r : kTraversalRemaps) {
            const uint32_t src_a = chan_addr(r.std_chan);
            const uint32_t dst_a = chan_addr(r.adv_chan);
            if (chan_has_action(mem, src_a, r.action_id) && !chan_has_action(mem, dst_a, r.action_id)) {
                append_chan_action(mem, dst_a, remove_chan_action(mem, src_a, r.action_id));
            }
        }
    } else if (revert_std) {
        for (const auto& r : kTraversalRemaps) {
            const uint32_t src_a = chan_addr(r.adv_chan);
            const uint32_t dst_a = chan_addr(r.std_chan);
            if (chan_has_action(mem, src_a, r.action_id) && !chan_has_action(mem, dst_a, r.action_id)) {
                append_chan_action(mem, dst_a, remove_chan_action(mem, src_a, r.action_id));
            }
        }
    }

    return result_adv;
}

// The game screen is a widget on the GUI canvas; dialogs (pause menu, Yes/No box, keypad) take the canvas'
// first-responder slot while they are open, so whoever holds it receives the pad.
static psp_gfx::GfxBackend::GuestUi detect_guest_ui(GuestMemory& mem) noexcept {
    using Ui = psp_gfx::GfxBackend::GuestUi;
    constexpr uint32_t kHudPtrAddr = 0x08E39AA8u, kGameScreenVt = 0x08E43500u, kGameCanvasVt = 0x08E3E234u;
    constexpr uint32_t kItemWheelVt = 0x08E43628u; // weapon / gear wheel: held open during play, has its own mapping
    const uint32_t hud = mem.read32(kHudPtrAddr);
    if (!is_valid_guest_ram(hud, 0x124u)) return Ui::NO_SCREEN;
    const uint32_t screen = mem.read32(hud + 0x120u);
    if (!is_valid_guest_ram(screen, 0x4A8u) || mem.read32(screen) != kGameScreenVt) return Ui::NO_SCREEN;
    const uint32_t canvas = mem.read32(screen + 0x14u);
    if (canvas == 0u) return Ui::NO_SCREEN; // built but not opened yet: loadout screen before a mission
    if (!is_valid_guest_ram(canvas, 0x2Cu) || mem.read32(canvas) != kGameCanvasVt) return Ui::UNKNOWN;
    const uint32_t keypad = mem.read32(screen + 0x4A4u);
    if (is_valid_guest_ram(keypad, 0x10u) && (mem.read16(keypad + 0xCu) & 2u) != 0u) return Ui::KEYPAD;
    // A closed keypad keeps the slot, so compare the top-level window the responder belongs to.
    uint32_t w = mem.read32(canvas + 0x18u);
    for (int depth = 0; depth < 8 && is_valid_guest_ram(w, 0x18u); ++depth) {
        const uint32_t parent = mem.read32(w + 0x14u);
        if (parent == canvas) return (w == screen || mem.read32(w) == kItemWheelVt) ? Ui::GAMEPLAY : Ui::DIALOG;
        w = parent;
    }
    return Ui::UNKNOWN;
}

// A few texts spell a button out ("PRESS THE START BUTTON"). Their copies in guest RAM are reworded in place, always
// with the same length, a slice per call while no gameplay is on screen. The second half is the Turkish mod, in the
// game's own code page (tools/ceviri): \xa5 = S cedilla, \xbf = s cedilla, \xab = I with dot, \xb2 = c cedilla.
static void sync_prompt_words(GuestMemory& mem, const psp_gfx::GfxBackend::PromptWords& words) {
    if (!words.active) return;
    static std::string s_map_word = "SELECT button"; // last keyboard wording, kept so it can be found again
    static std::string s_map_word_tr = "SELECT tu\xbfuna bas.";
    if (!words.gamepad && words.map_key != 0 && s_map_word == "SELECT button") {
        s_map_word    = std::string(1, words.map_key) + " (radio) key";
        s_map_word_tr = std::string("klavyeden ") + words.map_key + " tu\xbfla.";
    }
    struct Rule { std::string_view psp, keyboard, pad; };
    const Rule rules[] = {
        {"PRESS THE START BUTTON", "PRESS THE ENTER BUTTON", "PRESS THE START BUTTON"},
        {"[Press X to Continue]",  "[ENTER to Continue..]",  words.cross_a ? "[Press A to Continue]" : "[Press X to Continue]"},
        {"Press X...",             "Hit ENTER.",             words.cross_a ? "Press A..." : "Press X..."},
        {"SELECT button",          words.map_key != 0 ? std::string_view(s_map_word) : "SELECT button", "Back/View btn"},
        {"START TU\xa5UNA BAS", "ENTER TU\xa5UNA BAS", "START TU\xa5UNA BAS"},
        {"[Devam Etmek \xab\xb2in X'e Bas.]", "[Devam \xab\xb2in ENTER'a Bas...]",
         words.cross_a ? "[Devam Etmek \xab\xb2in A'ya Bas]" : "[Devam Etmek \xab\xb2in X'e Bas.]"},
        {"X'e bas ...", "ENTER'a bas", words.cross_a ? "A'ya bas..." : "X'e bas ..."},
        {"SELECT tu\xbfuna bas.", words.map_key != 0 ? std::string_view(s_map_word_tr) : "SELECT tu\xbfuna bas.", "Back/View'a bas..."},
    };
    constexpr uint32_t kFirst = 0x800000u, kSlice = 0x100000u, kLongest = 32u; // user RAM, bytes per call
    static uint32_t s_pos = kFirst;
    uint8_t* const ram   = mem.ram_data();
    const uint32_t begin = s_pos;
    const uint32_t end   = std::min(begin + kSlice + kLongest, GuestMemory::RAM_SIZE);
    s_pos = (begin + kSlice >= GuestMemory::RAM_SIZE) ? kFirst : begin + kSlice;
    struct Swap { std::string_view from, to; };
    Swap swaps[std::size(rules) * 4u];
    size_t count = 0;
    for (const Rule& r : rules) {
        const std::string_view want = words.gamepad ? r.pad : r.keyboard;
        std::string_view known[] = {r.psp, r.keyboard, r.pad, r.psp};
        if (r.psp == "SELECT button") known[3] = s_map_word;
        if (r.psp == "SELECT tu\xbfuna bas.") known[3] = s_map_word_tr;
        for (size_t k = 0; k < std::size(known); ++k) {
            if (known[k] == want || known[k].size() != want.size()) continue;
            if (std::find(known, known + k, known[k]) == known + k) swaps[count++] = {known[k], want};
        }
    }
    // One pass for all phrases, stepping by how far the shared prefix window can move (Horspool).
    constexpr uint32_t kWindow = 10u; // length of the shortest phrase
    uint8_t skip[256];
    std::memset(skip, kWindow, sizeof(skip));
    for (size_t k = 0; k < count; ++k) {
        for (uint32_t i = 0; i + 1u < kWindow; ++i) {
            uint8_t& step = skip[static_cast<uint8_t>(swaps[k].from[i])];
            step = std::min(step, static_cast<uint8_t>(kWindow - 1u - i));
        }
    }
    for (uint32_t p = begin; p + kLongest <= end; p += skip[ram[p + kWindow - 1u]]) {
        for (size_t k = 0; k < count; ++k) {
            const std::string_view from = swaps[k].from;
            if (ram[p] != static_cast<uint8_t>(from[0]) || std::memcmp(ram + p, from.data(), from.size()) != 0) continue;
            std::memcpy(ram + p, swaps[k].to.data(), from.size());
            break;
        }
    }
}

static bool sync_cinematic_state(GuestMemory& mem) noexcept {
    constexpr uint32_t kCinematicSysPtrAddr = 0x08E3AB20u;
    const uint32_t cin = mem.read32(kCinematicSysPtrAddr);
    if (!is_valid_guest_ram(cin, 56u)) {
        return false;
    }
    // Enable SKIPPABLE_CUTSCENES override (cin+40) so unwatched in-engine/orbiting cinematics can skip on Cross.
    if (mem.read8(cin + 40u) == 0u) {
        mem.write8(cin + 40u, 1u);
    }
    return (mem.read8(cin + 34u) != 0u) || (mem.read32(cin + 12u) != 0u);
}

static void sync_camera_sensitivity_table(GuestMemory& mem, const psp_gfx::GfxBackend& gfx) noexcept {
    constexpr uint32_t kCamTableAddr         = 0x08EC50B8u;
    constexpr uint32_t kCamEntryStride       = 0x18u;
    constexpr uint32_t kAccelAddrs[4]        = {0x08E118C4u, 0x08E118CCu, 0x08E118D4u, 0x08E118DCu};
    constexpr uint32_t kDecelAddrs[4]        = {0x08E118C8u, 0x08E118D0u, 0x08E118D8u, 0x08E118E0u};
    constexpr uint32_t kStickyLosAddr        = 0x08E116ACu;
    constexpr uint32_t kStickySpeedAddrs[2]  = {0x08E116B4u, 0x08E116FCu};
    constexpr uint32_t kStickyAccelAddrs[2]  = {0x08E116B8u, 0x08E11700u};

    if (!is_valid_guest_ram(kCamTableAddr, kCamEntryStride * 3u) ||
        !is_valid_guest_ram(kStickyLosAddr, 4u)) {
        return;
    }
    for (uint32_t addr : kAccelAddrs) {
        if (!is_valid_guest_ram(addr, 4u)) {
            return;
        }
    }
    for (uint32_t addr : kDecelAddrs) {
        if (!is_valid_guest_ram(addr, 4u)) {
            return;
        }
    }
    for (uint32_t i = 0; i < 2u; ++i) {
        if (!is_valid_guest_ram(kStickySpeedAddrs[i], 4u) ||
            !is_valid_guest_ram(kStickyAccelAddrs[i], 4u)) {
            return;
        }
    }

    const float y0_min = read_f32(mem, kCamTableAddr + 0u);
    const float y0_max = read_f32(mem, kCamTableAddr + 4u);
    const float p0_min = read_f32(mem, kCamTableAddr + 12u);
    const float p0_max = read_f32(mem, kCamTableAddr + 16u);
    const float a0     = read_f32(mem, kAccelAddrs[0]);
    if (!std::isfinite(y0_min) || !std::isfinite(y0_max) ||
        !std::isfinite(p0_min) || !std::isfinite(p0_max) || !std::isfinite(a0)) {
        return;
    }

    const bool reloaded_vanilla = g_cam_sens.patched && (a0 < 400.0f);
    if (!g_cam_sens.patched || reloaded_vanilla) {
        if (!(10.0f <= y0_min && y0_min < y0_max && y0_max <= 720.0f) ||
            !(10.0f <= p0_min && p0_min < p0_max && p0_max <= 720.0f) ||
            !(0.5f <= a0 && a0 <= 120.0f)) {
            return;
        }
    } else {
        if (!(10.0f <= y0_min && y0_min < y0_max && y0_max <= 1000.0f) ||
            !(10.0f <= p0_min && p0_min < p0_max && p0_max <= 1000.0f) ||
            !(0.5f <= a0 && a0 <= 1000.0f)) {
            return;
        }
    }

    if (!g_cam_sens.valid || reloaded_vanilla) {
        for (uint32_t e = 0; e < 3u; ++e) {
            const uint32_t base = kCamTableAddr + e * kCamEntryStride;
            g_cam_sens.min_max[e][0] = read_f32(mem, base + 0u);
            g_cam_sens.min_max[e][1] = read_f32(mem, base + 4u);
            g_cam_sens.min_max[e][2] = read_f32(mem, base + 12u);
            g_cam_sens.min_max[e][3] = read_f32(mem, base + 16u);
        }
        for (uint32_t i = 0; i < 4u; ++i) {
            g_cam_sens.accel[i] = read_f32(mem, kAccelAddrs[i]);
            g_cam_sens.decel[i] = read_f32(mem, kDecelAddrs[i]);
        }
        g_cam_sens.sticky_los_frames = mem.read32(kStickyLosAddr);
        for (uint32_t i = 0; i < 2u; ++i) {
            g_cam_sens.sticky_speed[i] = read_f32(mem, kStickySpeedAddrs[i]);
            g_cam_sens.sticky_accel[i] = read_f32(mem, kStickyAccelAddrs[i]);
        }
        g_cam_sens.valid   = true;
        g_cam_sens.patched = false;
    }

    if (gfx.control_profile() == psp_gfx::ControlProfile::MODERN_KBM_GAMEPAD) {
        for (uint32_t i = 0; i < 4u; ++i) {
            write_f32(mem, kAccelAddrs[i], 500.0f);
            write_f32(mem, kDecelAddrs[i], 500.0f);
        }
        mem.write32(kStickyLosAddr, 75u);
        write_f32(mem, kStickySpeedAddrs[0], 0.55f); // 3rdP magnetic reticle slowdown on enemies/switches/locks
        write_f32(mem, kStickySpeedAddrs[1], 0.42f); // 1stP magnetic reticle slowdown
        write_f32(mem, kStickyAccelAddrs[0], 500.0f);
        write_f32(mem, kStickyAccelAddrs[1], 500.0f);

        const float by_max_base = std::clamp(g_cam_sens.min_max[0][1] * 1.85f, 200.0f, 340.0f);
        const float bp_max_base = std::clamp(g_cam_sens.min_max[0][3] * 1.65f, 160.0f, 260.0f);
        for (uint32_t e = 0; e < 3u; ++e) {
            const float yr = (g_cam_sens.min_max[0][1] > 1.0f)
                ? std::clamp(g_cam_sens.min_max[e][1] / g_cam_sens.min_max[0][1], 0.5f, 2.5f) : 1.0f;
            const float pr = (g_cam_sens.min_max[0][3] > 1.0f)
                ? std::clamp(g_cam_sens.min_max[e][3] / g_cam_sens.min_max[0][3], 0.5f, 2.5f) : 1.0f;
            const float y_max = by_max_base * yr;
            const float y_min = y_max - 0.5f;
            const float p_max = bp_max_base * pr;
            const float p_min = p_max - 0.5f;
            const uint32_t base = kCamTableAddr + e * kCamEntryStride;
            write_f32(mem, base + 0u,  y_min);
            write_f32(mem, base + 4u,  y_max);
            write_f32(mem, base + 12u, p_min);
            write_f32(mem, base + 16u, p_max);
        }
        g_cam_sens.patched = true;
    } else if (g_cam_sens.patched && g_cam_sens.valid) {
        for (uint32_t e = 0; e < 3u; ++e) {
            const uint32_t base = kCamTableAddr + e * kCamEntryStride;
            write_f32(mem, base + 0u,  g_cam_sens.min_max[e][0]);
            write_f32(mem, base + 4u,  g_cam_sens.min_max[e][1]);
            write_f32(mem, base + 12u, g_cam_sens.min_max[e][2]);
            write_f32(mem, base + 16u, g_cam_sens.min_max[e][3]);
        }
        for (uint32_t i = 0; i < 4u; ++i) {
            write_f32(mem, kAccelAddrs[i], g_cam_sens.accel[i]);
            write_f32(mem, kDecelAddrs[i], g_cam_sens.decel[i]);
        }
        mem.write32(kStickyLosAddr, g_cam_sens.sticky_los_frames);
        for (uint32_t i = 0; i < 2u; ++i) {
            write_f32(mem, kStickySpeedAddrs[i], g_cam_sens.sticky_speed[i]);
            write_f32(mem, kStickyAccelAddrs[i], g_cam_sens.sticky_accel[i]);
        }
        g_cam_sens.patched = false;
    }
}

static float detect_guest_pad_deadzone(const CpuContext& ctx, GuestMemory& mem) noexcept {
    constexpr uint32_t kPspPadUpdateRa = 0x08B83128u;
    if (ctx.gpr[31] == kPspPadUpdateRa && is_valid_guest_ram(ctx.gpr[16], 0x28u)) {
        const float dz = read_f32(mem, ctx.gpr[16] + 0x18u);
        if (std::isfinite(dz) && dz >= 0.0f && dz <= 64.0f) {
            g_last_pad_dz = dz;
        }
    }
    return g_last_pad_dz;
}

static bool detect_guest_zoomed_aim(GuestMemory& mem) noexcept {
    constexpr uint32_t kCamMgrPtrAddr = 0x08E949FCu;
    const uint32_t cam_mgr = mem.read32(kCamMgrPtrAddr);
    if (!is_valid_guest_ram(cam_mgr, 628u)) {
        return false;
    }
    const uint32_t active_cam = mem.read32(cam_mgr + 624u);
    if (!is_valid_guest_ram(active_cam, 72u)) {
        return false;
    }
    const float half_fov = read_f32(mem, active_cam + 68u);
    return std::isfinite(half_fov) && half_fov > 0.02f && half_fov < 0.50f;
}

void read_pad_impl(CpuContext& ctx, GuestMemory& mem, bool update_latch) {
    const uint32_t pad_vaddr = ctx.gpr[4];
    const int32_t  count     = static_cast<int32_t>(ctx.gpr[5]);
    if (pad_vaddr == 0u || count <= 0) {
        ctx.gpr[2] = 0u;
        return;
    }

    uint32_t buttons = 0u;
    uint8_t  lx      = 128u;
    uint8_t  ly      = 128u;

    bool is_cutscene = false;
    auto& gfx = psp_gfx::get_gfx_backend();
    if (gfx.is_initialized()) {
        bool guest_ctrl_ready = false;
        const bool guest_adv        = sync_direct_analog_preset(mem, gfx, &guest_ctrl_ready);
        const bool guest_cinematic  = sync_cinematic_state(mem);
        const bool  guest_zoomed_aim = guest_ctrl_ready && !guest_cinematic && detect_guest_zoomed_aim(mem);
        const float guest_pad_dz     = detect_guest_pad_deadzone(ctx, mem);
        gfx.set_ctrl_runtime_state(g_sampling_mode != 0u, guest_adv, guest_ctrl_ready, guest_cinematic, guest_zoomed_aim, guest_pad_dz);
        gfx.set_guest_ui(detect_guest_ui(mem));
        sync_prompt_words(mem, gfx.prompt_words());
        gfx.sample_ctrl_input(update_latch);
        if (guest_ctrl_ready) {
            sync_camera_sensitivity_table(mem, gfx);
        }
        if (gfx.should_quit()) {
            ctx.halted = true;
        }
        buttons = gfx.get_psp_pad_buttons();
        lx      = gfx.get_analog_x();
        ly      = gfx.get_analog_y();
        if (gfx.control_profile() == psp_gfx::ControlProfile::MODERN_KBM_GAMEPAD) {
            is_cutscene = gfx.is_cutscene_active();
            if (is_cutscene) {
                // Allow Select (Radio Message), Start (Space/Enter/Start skip), Cross, and Square (Gamepad X skip) in CUTSCENE.
                buttons &= (0x00000001u | 0x00000008u | 0x00004000u | 0x00008000u);
                lx = 128u;
                ly = 128u;
            } else if (!gfx.is_in_game_tps()) {
                lx = 128u;
                ly = 128u;
            }
        }
        static const bool s_ctrl_debug = []() noexcept {
            const char* env = std::getenv("SF_CTRL_DEBUG");
            return env != nullptr && std::strcmp(env, "1") == 0;
        }();
        if (s_ctrl_debug && buttons != g_last_logged_buttons) {
            g_last_logged_buttons = buttons;
            std::printf("[ctrl] scene=%s buttons=0x%08X (%s)\n",
                        gfx.scene_mode_name(), buttons, update_latch ? "read" : "peek");
        }
    }

    debug_apply_pad(mem, buttons, lx, ly);

    const bool exited_cutscene = g_prev_cutscene && !is_cutscene;
    g_prev_cutscene            = is_cutscene;

    const auto now = std::chrono::steady_clock::now();
    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - g_start_time).count());
    g_timestamp = static_cast<uint32_t>(elapsed_us);

    if (exited_cutscene) {
        // Drop any stale cutscene skip latch bits when control transitions to gameplay/menus.
        g_latch_make    = 0u;
        g_latch_break   = 0u;
        g_latch_press   = 0u;
        g_latch_release = ~buttons;
        g_prev_buttons  = buttons;
    } else if (update_latch || (is_cutscene && buttons != g_prev_buttons)) {
        const uint32_t changed = buttons ^ g_prev_buttons;
        g_latch_make    |= (changed & buttons);
        g_latch_break   |= (changed & ~buttons);
        g_latch_press   |= buttons;
        g_latch_release |= ~buttons;
        g_prev_buttons   = buttons;
    }

    // SceCtrlData: TimeStamp(4), Buttons(4), Lx(1), Ly(1), Rsrv[6](6) = 16 bytes
    for (int32_t i = 0; i < count; ++i) {
        const uint32_t addr = pad_vaddr + static_cast<uint32_t>(i) * 16u;
        if (!mem.is_valid(addr, 16)) {
            break;
        }
        mem.write32(addr + 0u, g_timestamp);
        mem.write32(addr + 4u, buttons);
        mem.write8(addr + 8u, lx);
        mem.write8(addr + 9u, ly);
        mem.write8(addr + 10u, 0u);
        mem.write8(addr + 11u, 0u);
        mem.write32(addr + 12u, 0u);
    }

    ctx.gpr[2] = static_cast<uint32_t>(count);
}

void hle_sceCtrlSetSamplingCycle(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_sampling_cycle = ctx.gpr[4];
    ctx.gpr[2]       = 0u;
}

void hle_sceCtrlGetSamplingCycle(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t pcycle = ctx.gpr[4];
    if (pcycle != 0u && mem.is_valid(pcycle, 4)) {
        mem.write32(pcycle, g_sampling_cycle);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceCtrlSetSamplingMode(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t prev = g_sampling_mode;
    g_sampling_mode     = ctx.gpr[4];
    ctx.gpr[2]          = prev;
}

void hle_sceCtrlGetSamplingMode(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t pmode = ctx.gpr[4];
    if (pmode != 0u && mem.is_valid(pmode, 4)) {
        mem.write32(pmode, g_sampling_mode);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceCtrlPeekBufferPositive(CpuContext& ctx, GuestMemory& mem) {
    read_pad_impl(ctx, mem, false);
}

void hle_sceCtrlReadBufferPositive(CpuContext& ctx, GuestMemory& mem) {
    read_pad_impl(ctx, mem, true);
}

void hle_sceCtrlPeekLatch(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t latch_vaddr = ctx.gpr[4];
    if (latch_vaddr != 0u && mem.is_valid(latch_vaddr, 16)) {
        mem.write32(latch_vaddr + 0u, g_latch_make);
        mem.write32(latch_vaddr + 4u, g_latch_break);
        mem.write32(latch_vaddr + 8u, g_latch_press);
        mem.write32(latch_vaddr + 12u, g_latch_release);
    }
    ctx.gpr[2] = 1u;
}

void hle_sceCtrlReadLatch(CpuContext& ctx, GuestMemory& mem) {
    hle_sceCtrlPeekLatch(ctx, mem);
    g_latch_make    = 0u;
    g_latch_break   = 0u;
    g_latch_press   = 0u;
    g_latch_release = 0u;
}

void hle_sceCtrlSetIdleCancelThreshold(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

} // namespace

void init_ctrl_hle() {
    g_sampling_cycle      = 0u;
    g_sampling_mode       = 0u;
    g_timestamp           = 0u;
    g_prev_buttons        = 0u;
    g_latch_make          = 0u;
    g_latch_break         = 0u;
    g_latch_press         = 0u;
    g_latch_release       = 0u;
    g_patched_ctrl_obj    = 0u;
    g_last_logged_buttons = 0xFFFFFFFFu;
    g_prev_cutscene       = true;
    g_last_pad_dz         = 20.0f;
    g_cam_sens            = {};
    g_start_time          = std::chrono::steady_clock::now();
}

void register_ctrl_hle() {
    auto& nids = NidTable::global();
    nids.register_handler(0x6a2774f3u, "sceCtrl", "sceCtrlSetSamplingCycle", hle_sceCtrlSetSamplingCycle);
    nids.register_handler(0x02baad91u, "sceCtrl", "sceCtrlGetSamplingCycle", hle_sceCtrlGetSamplingCycle);
    nids.register_handler(0x1f4011e6u, "sceCtrl", "sceCtrlSetSamplingMode", hle_sceCtrlSetSamplingMode);
    nids.register_handler(0xda6b76a1u, "sceCtrl", "sceCtrlGetSamplingMode", hle_sceCtrlGetSamplingMode);
    nids.register_handler(0x3a622550u, "sceCtrl", "sceCtrlPeekBufferPositive", hle_sceCtrlPeekBufferPositive);
    nids.register_handler(0x1f803938u, "sceCtrl", "sceCtrlReadBufferPositive", hle_sceCtrlReadBufferPositive);
    nids.register_handler(0xb1d0e5cdu, "sceCtrl", "sceCtrlPeekLatch", hle_sceCtrlPeekLatch);
    nids.register_handler(0x0b588501u, "sceCtrl", "sceCtrlReadLatch", hle_sceCtrlReadLatch);
    nids.register_handler(0xa7144800u, "sceCtrl", "sceCtrlSetIdleCancelThreshold", hle_sceCtrlSetIdleCancelThreshold);
}

} // namespace psp_hle
