#include "psp_gfx/gfx_backend.hpp"
#include "psp_gfx/button_prompts.hpp"
#include "psp_gfx/texture_mods.hpp"
#include "shaders_spv.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#define PSP_GFX_X86 1
#else
#define PSP_GFX_X86 0
#endif

namespace psp_gfx {

namespace {

[[nodiscard]] std::string to_lower_ascii_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

[[nodiscard]] std::string trim_ascii_copy(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

struct GpNameEntry {
    uint8_t     code;
    bool        is_axis;
    const char* token;
    const char* label_en;
    const char* label_tr;
};

constexpr GpNameEntry kGpTable[] = {
    {SDL_GAMEPAD_BUTTON_SOUTH,          false, "south",   "A",        "A"},
    {SDL_GAMEPAD_BUTTON_EAST,           false, "east",    "B",        "B"},
    {SDL_GAMEPAD_BUTTON_WEST,           false, "west",    "X",        "X"},
    {SDL_GAMEPAD_BUTTON_NORTH,          false, "north",   "Y",        "Y"},
    {SDL_GAMEPAD_BUTTON_LEFT_SHOULDER,  false, "lb",      "LB",       "LB"},
    {SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, false, "rb",      "RB",       "RB"},
    {SDL_GAMEPAD_AXIS_LEFT_TRIGGER,     true,  "lt",      "LT",       "LT"},
    {SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,    true,  "rt",      "RT",       "RT"},
    {SDL_GAMEPAD_BUTTON_LEFT_STICK,     false, "l3",      "L3",       "L3"},
    {SDL_GAMEPAD_BUTTON_RIGHT_STICK,    false, "r3",      "R3",       "R3"},
    {SDL_GAMEPAD_BUTTON_START,          false, "start",   "Start",    "Start"},
    {SDL_GAMEPAD_BUTTON_BACK,           false, "back",    "Back",     "Geri"},
    {SDL_GAMEPAD_BUTTON_DPAD_UP,        false, "dpad_up", "D-Up",     "D-Yukarı"},
    {SDL_GAMEPAD_BUTTON_DPAD_DOWN,      false, "dpad_dn", "D-Down",   "D-Aşağı"},
    {SDL_GAMEPAD_BUTTON_DPAD_LEFT,      false, "dpad_lt", "D-Left",   "D-Sol"},
    {SDL_GAMEPAD_BUTTON_DPAD_RIGHT,     false, "dpad_rt", "D-Right",  "D-Sağ"},
};

} // namespace

InputBindings default_input_bindings() noexcept {
    InputBindings b{};
    auto set = [&](BindAction act, InputBindKbm kbm, InputBindGp gp) {
        b[static_cast<size_t>(act)] = ActionBindingPair{kbm, gp};
    };
    set(BindAction::MOVE_UP,        {KbmBindKind::KEY, SDL_SCANCODE_W},             {});
    set(BindAction::MOVE_DOWN,      {KbmBindKind::KEY, SDL_SCANCODE_S},             {});
    set(BindAction::MOVE_LEFT,      {KbmBindKind::KEY, SDL_SCANCODE_A},             {});
    set(BindAction::MOVE_RIGHT,     {KbmBindKind::KEY, SDL_SCANCODE_D},             {});
    set(BindAction::WALK,           {KbmBindKind::KEY, SDL_SCANCODE_LSHIFT},        {});
    set(BindAction::FIRE,           {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_LEFT},   {GpBindKind::AXIS_POS, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER});
    set(BindAction::AIM,            {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_RIGHT},  {GpBindKind::AXIS_POS, SDL_GAMEPAD_AXIS_LEFT_TRIGGER});
    set(BindAction::INTERACT,       {KbmBindKind::KEY, SDL_SCANCODE_SPACE},         {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_SOUTH});
    set(BindAction::RELOAD,         {KbmBindKind::KEY, SDL_SCANCODE_R},             {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_WEST});
    set(BindAction::CROUCH,         {KbmBindKind::KEY, SDL_SCANCODE_LCTRL},         {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_EAST});
    set(BindAction::VISOR,          {KbmBindKind::KEY, SDL_SCANCODE_TAB},           {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_NORTH});
    set(BindAction::WEAPON_CYCLE,   {KbmBindKind::KEY, SDL_SCANCODE_Q},             {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER});
    set(BindAction::ACTION_ITEM,    {KbmBindKind::KEY, SDL_SCANCODE_G},             {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER});
    set(BindAction::MAP_OBJECTIVES, {KbmBindKind::KEY, SDL_SCANCODE_V},             {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_BACK});
    set(BindAction::PAUSE,          {KbmBindKind::KEY, SDL_SCANCODE_ESCAPE},        {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_START});
    set(BindAction::MENU_CONFIRM,   {KbmBindKind::KEY, SDL_SCANCODE_RETURN},        {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_SOUTH});
    set(BindAction::MENU_BACK,      {KbmBindKind::KEY, SDL_SCANCODE_ESCAPE},        {GpBindKind::BUTTON, SDL_GAMEPAD_BUTTON_EAST});
    return b;
}

const char* bind_action_ini_key(BindAction action) noexcept {
    switch (action) {
        case BindAction::MOVE_UP:        return "move_up";
        case BindAction::MOVE_DOWN:      return "move_down";
        case BindAction::MOVE_LEFT:      return "move_left";
        case BindAction::MOVE_RIGHT:     return "move_right";
        case BindAction::WALK:           return "walk";
        case BindAction::FIRE:           return "fire";
        case BindAction::AIM:            return "aim";
        case BindAction::INTERACT:       return "interact";
        case BindAction::RELOAD:         return "reload";
        case BindAction::CROUCH:         return "crouch";
        case BindAction::VISOR:          return "visor";
        case BindAction::WEAPON_CYCLE:   return "weapon_cycle";
        case BindAction::ACTION_ITEM:    return "action_item";
        case BindAction::MAP_OBJECTIVES: return "map_objectives";
        case BindAction::PAUSE:          return "pause";
        case BindAction::MENU_CONFIRM:   return "menu_confirm";
        case BindAction::MENU_BACK:      return "menu_back";
        default:                         return "";
    }
}

std::string format_kbm_bind(const InputBindKbm& b) {
    if (b.kind == KbmBindKind::NONE) return "none";
    if (b.kind == KbmBindKind::MOUSE_BUTTON) {
        switch (b.code) {
            case SDL_BUTTON_LEFT:   return "mouse:left";
            case SDL_BUTTON_MIDDLE: return "mouse:middle";
            case SDL_BUTTON_RIGHT:  return "mouse:right";
            case SDL_BUTTON_X1:     return "mouse:x1";
            case SDL_BUTTON_X2:     return "mouse:x2";
            default:                return "mouse:" + std::to_string(b.code);
        }
    }
    if (b.kind == KbmBindKind::MOUSE_WHEEL) {
        if (b.code == 2u) return "wheel:up";
        if (b.code == 3u) return "wheel:down";
        return "wheel:any";
    }
    return "key:" + std::to_string(b.code);
}

std::string format_gp_bind(const InputBindGp& b) {
    if (b.kind == GpBindKind::NONE) return "none";
    const bool want_axis = (b.kind == GpBindKind::AXIS_POS);
    for (const auto& e : kGpTable) {
        if (e.is_axis == want_axis && e.code == b.code) {
            return std::string("gp:") + e.token;
        }
    }
    return std::string(want_axis ? "gp_axis:" : "gp_btn:") + std::to_string(b.code);
}

bool parse_kbm_bind(std::string_view s, InputBindKbm& out) noexcept {
    const std::string t = to_lower_ascii_copy(trim_ascii_copy(s));
    if (t.empty() || t == "none") {
        out = {KbmBindKind::NONE, 0u};
        return true;
    }
    if (t == "mouse:left" || t == "lmb")   { out = {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_LEFT};   return true; }
    if (t == "mouse:right" || t == "rmb")  { out = {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_RIGHT};  return true; }
    if (t == "mouse:middle" || t == "mmb") { out = {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_MIDDLE}; return true; }
    if (t == "mouse:x1" || t == "mb4")     { out = {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_X1};     return true; }
    if (t == "mouse:x2" || t == "mb5")     { out = {KbmBindKind::MOUSE_BUTTON, SDL_BUTTON_X2};     return true; }
    if (t.rfind("mouse:", 0) == 0) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(t.c_str() + 6, &end, 10);
        if (end != t.c_str() + 6 && *end == '\0' && v > 0 && v <= 16) {
            out = {KbmBindKind::MOUSE_BUTTON, static_cast<uint32_t>(v)};
            return true;
        }
    }
    if (t == "wheel:up")   { out = {KbmBindKind::MOUSE_WHEEL, 2u}; return true; }
    if (t == "wheel:down") { out = {KbmBindKind::MOUSE_WHEEL, 3u}; return true; }
    if (t == "wheel:any" || t == "wheel") { out = {KbmBindKind::MOUSE_WHEEL, 1u}; return true; }
    if (t.rfind("key:", 0) == 0) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(t.c_str() + 4, &end, 10);
        if (end != t.c_str() + 4 && *end == '\0' && v < SDL_SCANCODE_COUNT) {
            out = {KbmBindKind::KEY, static_cast<uint32_t>(v)};
            return true;
        }
        const SDL_Scancode sc = SDL_GetScancodeFromName(t.substr(4).c_str());
        if (sc != SDL_SCANCODE_UNKNOWN) {
            out = {KbmBindKind::KEY, static_cast<uint32_t>(sc)};
            return true;
        }
    }
    return false;
}

bool parse_gp_bind(std::string_view s, InputBindGp& out) noexcept {
    const std::string t = to_lower_ascii_copy(trim_ascii_copy(s));
    if (t.empty() || t == "none") {
        out = {GpBindKind::NONE, 0u};
        return true;
    }
    if (t.rfind("gp:", 0) == 0) {
        const std::string_view tok = std::string_view(t).substr(3);
        for (const auto& e : kGpTable) {
            if (tok == e.token) {
                out = {e.is_axis ? GpBindKind::AXIS_POS : GpBindKind::BUTTON, e.code};
                return true;
            }
        }
    }
    if (t.rfind("gp_axis:", 0) == 0 || t.rfind("gp_btn:", 0) == 0) {
        const bool is_axis = (t.rfind("gp_axis:", 0) == 0);
        const char* num = t.c_str() + (is_axis ? 8 : 7);
        char* end = nullptr;
        const unsigned long v = std::strtoul(num, &end, 10);
        if (end != num && *end == '\0' && v < 64) {
            out = {is_axis ? GpBindKind::AXIS_POS : GpBindKind::BUTTON, static_cast<uint8_t>(v)};
            return true;
        }
    }
    return false;
}

std::string display_kbm_bind(const InputBindKbm& b, bool tr) {
    if (b.kind == KbmBindKind::NONE) return tr ? "Yok" : "None";
    if (b.kind == KbmBindKind::MOUSE_BUTTON) {
        switch (b.code) {
            case SDL_BUTTON_LEFT:   return tr ? "Sol Tık"  : "LMB";
            case SDL_BUTTON_RIGHT:  return tr ? "Sağ Tık"  : "RMB";
            case SDL_BUTTON_MIDDLE: return tr ? "Orta Tık" : "MMB";
            case SDL_BUTTON_X1:     return "Mouse 4";
            case SDL_BUTTON_X2:     return "Mouse 5";
            default:                return "Mouse " + std::to_string(b.code);
        }
    }
    if (b.kind == KbmBindKind::MOUSE_WHEEL) {
        if (b.code == 2u) return tr ? "Tekerlek ↑" : "Wheel Up";
        if (b.code == 3u) return tr ? "Tekerlek ↓" : "Wheel Down";
        return tr ? "Tekerlek" : "Mouse Wheel";
    }
    const SDL_Scancode sc = static_cast<SDL_Scancode>(b.code);
    switch (sc) {
        case SDL_SCANCODE_LSHIFT:    return "L-Shift";
        case SDL_SCANCODE_RSHIFT:    return "R-Shift";
        case SDL_SCANCODE_LCTRL:     return "L-Ctrl";
        case SDL_SCANCODE_RCTRL:     return "R-Ctrl";
        case SDL_SCANCODE_LALT:      return "L-Alt";
        case SDL_SCANCODE_RALT:      return "R-Alt";
        case SDL_SCANCODE_SPACE:     return tr ? "Boşluk" : "Space";
        case SDL_SCANCODE_RETURN:    return "Enter";
        case SDL_SCANCODE_ESCAPE:    return "Esc";
        case SDL_SCANCODE_TAB:       return "Tab";
        case SDL_SCANCODE_BACKSPACE: return "Backspace";
        default: break;
    }
    const char* name = SDL_GetScancodeName(sc);
    return (name && *name) ? std::string(name) : ("Key " + std::to_string(b.code));
}

std::string display_gp_bind(const InputBindGp& b, bool tr) {
    if (b.kind == GpBindKind::NONE) return tr ? "Yok" : "None";
    const bool want_axis = (b.kind == GpBindKind::AXIS_POS);
    for (const auto& e : kGpTable) {
        if (e.is_axis == want_axis && e.code == b.code) {
            return tr ? e.label_tr : e.label_en;
        }
    }
    return (want_axis ? "Axis " : "Btn ") + std::to_string(b.code);
}

namespace {

constexpr uint32_t kPspWidth  = 480;
constexpr uint32_t kPspHeight = 272;
constexpr uint32_t kMaxFramesInFlight = 2;

// Standard PSP SceCtrlButtons bits
constexpr uint32_t kPspCtrlSelect   = 0x000001u;
constexpr uint32_t kPspCtrlStart    = 0x000008u;
constexpr uint32_t kPspCtrlUp       = 0x000010u;
constexpr uint32_t kPspCtrlRight    = 0x000020u;
constexpr uint32_t kPspCtrlDown     = 0x000040u;
constexpr uint32_t kPspCtrlLeft     = 0x000080u;
constexpr uint32_t kPspCtrlLTrigger = 0x000100u;
constexpr uint32_t kPspCtrlRTrigger = 0x000200u;
constexpr uint32_t kPspCtrlTriangle = 0x001000u;
constexpr uint32_t kPspCtrlCircle   = 0x002000u;
constexpr uint32_t kPspCtrlCross    = 0x004000u;
constexpr uint32_t kPspCtrlSquare   = 0x008000u;

struct GePushConstants {
    float    mvp[16];
    int32_t  alpha_func[4];    // x=packed alpha test, y=flags, z=color_ref, w=color_mask
    float    fog_vw_z[4];      // view_z row * fog2, w=(vw_z.w + fog1) * fog2
    uint32_t packed_colors[4]; // x=tex_env_color, y=blend_fix_a, z=fog_color, w=0
    float    uv_scales[4];     // x=uv_scale_x, y=uv_scale_y
};
static_assert(sizeof(GePushConstants) == 128);

struct BlitPushConstants {
    float dst_rect[4]; // xy = offset, zw = scale
};
static_assert(sizeof(BlitPushConstants) == 16);

struct GePipelineKey {
    uint8_t  topology    = 0; // 0=POINT, 1=LINE, 2=TRIANGLE
    uint8_t  depth_test  = 0;
    uint8_t  depth_write = 1;
    uint8_t  depth_func  = 2;
    uint8_t  alpha_blend = 0;
    uint8_t  blend_op    = 0;
    uint8_t  blend_src   = 4;
    uint8_t  blend_dst   = 5;
    uint8_t  fix_src_mode = 1; // 0=zero, 1=one, 2=const
    uint8_t  fix_dst_mode = 0; // 0=zero, 1=one, 2=const, 3=1-const
    uint8_t  cull_enable = 0;
    uint8_t  cull_cw     = 1;
    uint8_t  color_write_mask = 0x0Fu;
    uint8_t  stencil_test  = 0;
    uint8_t  stencil_func  = 1;
    uint8_t  stencil_ref   = 0;
    uint8_t  stencil_mask  = 0xFFu;
    uint8_t  stencil_write_mask = 0xFFu;
    uint8_t  stencil_sfail = 0;
    uint8_t  stencil_zfail = 0;
    uint8_t  stencil_zpass = 0;

    bool operator==(const GePipelineKey& o) const noexcept {
        return std::memcmp(this, &o, sizeof(GePipelineKey)) == 0;
    }
};

// Render states the game was seen using (menus, training, three missions); compiled up front even on the first run.
// Fields in GePipelineKey order.
constexpr GePipelineKey kKnownPipelines[] = {
    {2, 0, 0, 1, 1, 0, 2, 3, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 2, 3, 0, 0, 0, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 2, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 2, 10, 0, 1, 0, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 10, 10, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 10, 10, 1, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 2, 10, 10, 1, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 1, 0, 0, 4, 5, 0, 0, 0, 0, 8, 1, 1, 0, 255, 255, 1, 1, 1},
    {2, 1, 0, 1, 0, 0, 4, 5, 0, 0, 0, 0, 8, 1, 1, 0, 255, 255, 4, 4, 4},
    {2, 1, 0, 1, 0, 0, 4, 5, 0, 0, 0, 0, 15, 1, 3, 0, 255, 255, 0, 0, 0},
    {2, 1, 0, 1, 1, 0, 2, 3, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 1, 1, 0, 2, 3, 0, 0, 0, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 1, 1, 0, 2, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 0, 2, 3, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 0, 2, 3, 0, 0, 1, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 0, 2, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 0, 10, 10, 2, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 2, 0, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 2, 10, 10, 2, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 1, 1, 0, 2, 3, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 1, 1, 0, 2, 3, 0, 0, 0, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 2, 3, 0, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 2, 3, 0, 0, 0, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 2, 3, 0, 0, 1, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 2, 3, 0, 0, 1, 0, 15, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 10, 10, 2, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 2, 2, 10, 0, 1, 1, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 1, 7, 1, 0, 0, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 1, 0, 7, 1, 0, 0, 10, 0, 1, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
    {2, 0, 0, 1, 1, 0, 10, 10, 1, 0, 0, 0, 7, 0, 1, 0, 255, 0, 0, 0, 0},
};

struct GePipelineKeyHash {
    size_t operator()(const GePipelineKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&k);
        for (size_t i = 0; i < sizeof(GePipelineKey); ++i) {
            h ^= bytes[i];
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GeDrawBatch {
    bool                 is_clear = false;
    bool                 is_rt_copy = false;
    bool                 is_persp_3d = false;
    bool                 clear_color = false;
    bool                 clear_depth = false;
    bool                 clear_stencil = false;
    uint8_t              clear_stencil_val = 0;
    uint32_t             clear_color_abgr = 0;
    float                clear_depth_val = 1.0f;

    uint32_t             rt_fbp = 0;
    uint16_t             rt_w   = kPspWidth;
    uint16_t             rt_h   = kPspHeight;

    GePipelineKey        pipe_key{};
    std::array<float,16> mvp{};
    GeRenderState        state{};
    uint64_t             tex_key = 0;
    VkDescriptorSet      tex_ds = VK_NULL_HANDLE;
    bool                 tex_enabled = false;
    uint8_t              tex_samp_idx = 0;
    GeTexFunc            tex_func = GeTexFunc::MODULATE;
    uint32_t             tex_rt_fbp = 0;
    uint8_t              tex_rt_sampler_cfg = 0;
    bool                 tex_rt_self_snap = false;
    bool                 uv_projective = false;
    float                uv_scale_x = 1.0f;
    float                uv_scale_y = 1.0f;
    float                uv_offset_x = 0.0f;
    float                uv_offset_y = 0.0f;
    bool                 fix_a_premul = false;
    bool                 fog_enable = false;
    std::array<float, 4> fog_vw_z{0.0f, 0.0f, 0.0f, 1.0f};
    uint32_t             first_vertex = 0;
    uint32_t             vertex_count = 0;     // as drawn: indices for an indexed batch
    uint32_t             first_index = 0;
    bool                 indexed = false;

    uint32_t             copy_src_fbp = 0;
    uint16_t             copy_sx = 0;
    uint16_t             copy_sy = 0;
    uint16_t             copy_w  = 0;
    uint16_t             copy_h  = 0;
    uint16_t             copy_dx = 0;
    uint16_t             copy_dy = 0;
};

[[nodiscard]] inline float canon_zero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] inline bool clamp_scissor_to_rt(GeRenderState& st, uint16_t rt_w, uint16_t rt_h) noexcept {
    const int32_t x0 = std::clamp<int32_t>(st.scissor_x, 0, rt_w);
    const int32_t y0 = std::clamp<int32_t>(st.scissor_y, 0, rt_h);
    const int32_t x1 = std::clamp<int32_t>(st.scissor_x + st.scissor_w, x0, rt_w);
    const int32_t y1 = std::clamp<int32_t>(st.scissor_y + st.scissor_h, y0, rt_h);
    st.scissor_x = x0;
    st.scissor_y = y0;
    st.scissor_w = x1 - x0;
    st.scissor_h = y1 - y0;
    return st.scissor_w > 0 && st.scissor_h > 0;
}

[[nodiscard]] inline bool batch_can_discard_zero_alpha(const GeDrawBatch& b) noexcept {
    return b.pipe_key.alpha_blend && !b.pipe_key.depth_write && !b.pipe_key.stencil_test &&
           !b.state.color_test && (b.pipe_key.blend_op == 0u || b.pipe_key.blend_op == 2u) &&
           (b.pipe_key.blend_src == 2u || b.pipe_key.blend_src == 6u) &&
           (b.pipe_key.blend_dst == 3u || b.pipe_key.blend_dst == 7u ||
            (b.pipe_key.blend_dst == 10u && b.pipe_key.fix_dst_mode == 1u));
}

[[nodiscard]] bool can_coalesce_ge_batches(const GeDrawBatch& prev, const GeDrawBatch& b) noexcept {
    if (prev.is_clear || b.is_clear || prev.is_rt_copy || b.is_rt_copy) return false;
    if (prev.rt_fbp != b.rt_fbp || prev.rt_w != b.rt_w || prev.rt_h != b.rt_h) return false;
    if (prev.indexed != b.indexed) return false;
    if (b.indexed ? prev.first_index + prev.vertex_count != b.first_index
                  : prev.first_vertex + prev.vertex_count != b.first_vertex) return false;
    if (!(prev.pipe_key == b.pipe_key)) return false;
    if (prev.tex_enabled != b.tex_enabled) return false;
    if (b.tex_enabled) {
        const bool snap_mismatch =
            (prev.tex_rt_self_snap != b.tex_rt_self_snap) ||
            (b.tex_rt_self_snap && !b.is_persp_3d);
        if (prev.tex_rt_fbp != b.tex_rt_fbp ||
            prev.tex_rt_sampler_cfg != b.tex_rt_sampler_cfg ||
            snap_mismatch ||
            prev.uv_projective != b.uv_projective ||
            prev.uv_scale_x != b.uv_scale_x || prev.uv_scale_y != b.uv_scale_y ||
            prev.uv_offset_x != b.uv_offset_x || prev.uv_offset_y != b.uv_offset_y ||
            prev.tex_key != b.tex_key || prev.tex_samp_idx != b.tex_samp_idx ||
            prev.tex_func != b.tex_func ||
            prev.state.tex_tcc != b.state.tex_tcc ||
            prev.state.tex_color_double != b.state.tex_color_double ||
            (b.tex_func == GeTexFunc::BLEND && prev.state.tex_env_color != b.state.tex_env_color)) {
            return false;
        }
    }
    if (prev.fix_a_premul != b.fix_a_premul) return false;
    if (b.pipe_key.alpha_blend) {
        const bool need_fix_a = b.fix_a_premul || (b.pipe_key.blend_src == 10u && b.pipe_key.fix_src_mode == 2u);
        const bool need_fix_b = (b.pipe_key.blend_dst == 10u && b.pipe_key.fix_dst_mode >= 2u);
        if ((need_fix_a && prev.state.blend_fix_a != b.state.blend_fix_a) ||
            (need_fix_b && prev.state.blend_fix_b != b.state.blend_fix_b)) {
            return false;
        }
    }
    if (prev.is_persp_3d != b.is_persp_3d) return false;
    if (prev.state.through_mode != b.state.through_mode) return false;
    if (!b.is_persp_3d) {
        // Keep 2D/ortho HUD, modal, keypad, inventory, and pause overlay batches distinguishable.
        if (prev.vertex_count + b.vertex_count > 1024u) return false;
        if (b.pipe_key.topology == 2u && ((prev.vertex_count % 6u) == 0u) != ((b.vertex_count % 6u) == 0u)) {
            return false;
        }
    }
    if (!b.state.through_mode &&
        (prev.state.viewport_x != b.state.viewport_x ||
         prev.state.viewport_y != b.state.viewport_y ||
         prev.state.viewport_w != b.state.viewport_w ||
         prev.state.viewport_h != b.state.viewport_h)) {
        return false;
    }
    if (prev.state.scissor_x != b.state.scissor_x ||
        prev.state.scissor_y != b.state.scissor_y ||
        prev.state.scissor_w != b.state.scissor_w ||
        prev.state.scissor_h != b.state.scissor_h) {
        return false;
    }
    if (prev.state.alpha_test != b.state.alpha_test) return false;
    if (b.state.alpha_test &&
        (prev.state.alpha_func != b.state.alpha_func ||
         prev.state.alpha_ref != b.state.alpha_ref ||
         prev.state.alpha_mask != b.state.alpha_mask)) {
        return false;
    }
    if (prev.state.color_test != b.state.color_test) return false;
    if (b.state.color_test &&
        (prev.state.color_func != b.state.color_func ||
         prev.state.color_ref != b.state.color_ref ||
         prev.state.color_mask != b.state.color_mask)) {
        return false;
    }
    if (prev.fog_enable != b.fog_enable) return false;
    if (b.fog_enable &&
        (prev.state.fog_color != b.state.fog_color ||
         std::memcmp(prev.fog_vw_z.data(), b.fog_vw_z.data(), sizeof(prev.fog_vw_z)) != 0)) {
        return false;
    }
    return std::memcmp(prev.mvp.data(), b.mvp.data(), sizeof(prev.mvp)) == 0;
}

struct CachedTexture {
    VkImage         image             = VK_NULL_HANDLE;
    VkDeviceMemory  memory            = VK_NULL_HANDLE;
    int32_t         slab_index        = -1;
    VkImageView     view              = VK_NULL_HANDLE;
    VkSampler       sampler           = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> descs{};
    uint32_t        width             = 0;
    uint32_t        height            = 0;
    uint64_t        content_hash      = 0;
    uint64_t        last_used_frame   = 0;
    uint64_t        last_upload_frame = UINT64_MAX;
    uint64_t        last_bound_frame  = UINT64_MAX;
    bool            ever_uploaded     = false;
};

struct TexMemorySlab {
    VkDeviceMemory mem           = VK_NULL_HANDLE;
    VkDeviceSize   size          = 0;
    VkDeviceSize   offset        = 0;
    uint32_t       mem_type      = 0;
    uint32_t       active_allocs = 0;
};

struct GpuRenderTarget {
    uint32_t        fbp             = 0;
    uint32_t        width           = kPspWidth;
    uint32_t        height          = kPspHeight;
    VkImage         color_img       = VK_NULL_HANDLE;
    VkDeviceMemory  color_mem       = VK_NULL_HANDLE;
    VkImageView     color_view      = VK_NULL_HANDLE;
    VkImage         snap_img        = VK_NULL_HANDLE;
    VkDeviceMemory  snap_mem        = VK_NULL_HANDLE;
    VkImageView     snap_view       = VK_NULL_HANDLE;
    VkImage         depth_img       = VK_NULL_HANDLE;
    VkDeviceMemory  depth_mem       = VK_NULL_HANDLE;
    VkImageView     depth_view      = VK_NULL_HANDLE;
    VkFramebuffer   framebuffer     = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> descs{};
    std::array<VkDescriptorSet, 8> snap_descs{};
    uint64_t        last_used_frame = 0;
};

[[nodiscard]] inline bool cpu_has_sse2() noexcept {
    static const bool has_sse2 = []() noexcept -> bool {
#if PSP_GFX_X86
#if defined(_MSC_VER)
        int info[4]{};
        __cpuid(info, 1);
        return (info[3] & (1 << 26)) != 0;
#elif defined(__clang__) || defined(__GNUC__)
        return __builtin_cpu_supports("sse2");
#else
        return false;
#endif
#else
        return false;
#endif
    }();
    return has_sse2;
}

void mat4_mul_scalar(const float* a, const float* b, float* out) noexcept {
    float tmp[16];
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            tmp[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

#if PSP_GFX_X86
void mat4_mul_sse2(const float* a, const float* b, float* out) noexcept {
    const __m128 c0 = _mm_loadu_ps(a + 0);
    const __m128 c1 = _mm_loadu_ps(a + 4);
    const __m128 c2 = _mm_loadu_ps(a + 8);
    const __m128 c3 = _mm_loadu_ps(a + 12);
    float tmp[16];
    for (int col = 0; col < 4; ++col) {
        const float* bc = b + col * 4;
        __m128 r = _mm_mul_ps(c0, _mm_set1_ps(bc[0]));
        r = _mm_add_ps(r, _mm_mul_ps(c1, _mm_set1_ps(bc[1])));
        r = _mm_add_ps(r, _mm_mul_ps(c2, _mm_set1_ps(bc[2])));
        r = _mm_add_ps(r, _mm_mul_ps(c3, _mm_set1_ps(bc[3])));
        _mm_storeu_ps(tmp + col * 4, r);
    }
    std::memcpy(out, tmp, sizeof(tmp));
}
#endif

void mat4_mul(const float* a, const float* b, float* out) noexcept {
#if PSP_GFX_X86
    if (cpu_has_sse2()) {
        mat4_mul_sse2(a, b, out);
        return;
    }
#endif
    mat4_mul_scalar(a, b, out);
}

VkCompareOp to_vk_compare(uint32_t ge_func) noexcept {
    switch (ge_func & 7u) {
        case 0: return VK_COMPARE_OP_NEVER;
        case 1: return VK_COMPARE_OP_ALWAYS;
        case 2: return VK_COMPARE_OP_EQUAL;
        case 3: return VK_COMPARE_OP_NOT_EQUAL;
        case 4: return VK_COMPARE_OP_LESS;
        case 5: return VK_COMPARE_OP_LESS_OR_EQUAL;
        case 6: return VK_COMPARE_OP_GREATER;
        case 7: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        default: return VK_COMPARE_OP_ALWAYS;
    }
}

VkStencilOp to_vk_stencil_op(uint32_t ge_op) noexcept {
    switch (ge_op & 7u) {
        case 0: return VK_STENCIL_OP_KEEP;
        case 1: return VK_STENCIL_OP_ZERO;
        case 2: return VK_STENCIL_OP_REPLACE;
        case 3: return VK_STENCIL_OP_INVERT;
        case 4: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 5: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkBlendOp to_vk_blend_op(uint32_t op) noexcept {
    switch (op) {
        case 0: return VK_BLEND_OP_ADD;
        case 1: return VK_BLEND_OP_SUBTRACT;
        case 2: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 3: return VK_BLEND_OP_MIN;
        case 4: return VK_BLEND_OP_MAX;
        case 5: return VK_BLEND_OP_ADD; // GU_ABS
        default: return VK_BLEND_OP_ADD;
    }
}

VkBlendFactor to_vk_blend_factor(uint32_t f, uint8_t fix_mode, bool is_src, bool dual_src) noexcept {
    switch (f) {
        case 0:  return is_src ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_SRC_COLOR;
        case 1:  return is_src ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 2:  return VK_BLEND_FACTOR_SRC_ALPHA;
        case 3:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 4:  return VK_BLEND_FACTOR_DST_ALPHA;
        case 5:  return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 6:  return dual_src ? VK_BLEND_FACTOR_SRC1_ALPHA : VK_BLEND_FACTOR_SRC_ALPHA;
        case 7:  return dual_src ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 8:  return VK_BLEND_FACTOR_DST_ALPHA;
        case 9:  return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 10:
            if (fix_mode == 0) return VK_BLEND_FACTOR_ZERO;
            if (fix_mode == 1) return VK_BLEND_FACTOR_ONE;
            if (fix_mode == 3) return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
            return VK_BLEND_FACTOR_CONSTANT_COLOR;
        default: return is_src ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    }
}

void convert_psp_fb_to_rgba8888(const FramebufferDesc& fb, uint32_t* dst) noexcept {
    const uint32_t w = std::min(fb.width, kPspWidth);
    const uint32_t h = std::min(fb.height, kPspHeight);
    const uint32_t stride = fb.buffer_width > 0 ? fb.buffer_width : 512;

    if (fb.format == PspPixelFormat::PSM_8888) {
        const auto* src = static_cast<const uint32_t*>(fb.data);
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(dst + y * kPspWidth, src + y * stride, w * sizeof(uint32_t));
        }
        return;
    }

    const auto* src16 = static_cast<const uint16_t*>(fb.data);
    for (uint32_t y = 0; y < h; ++y) {
        const uint16_t* row = src16 + y * stride;
        uint32_t* out = dst + y * kPspWidth;
        if (fb.format == PspPixelFormat::PSM_5650) {
            for (uint32_t x = 0; x < w; ++x) {
                const uint16_t p = row[x];
                const uint32_t r = ((p & 0x001Fu) * 255u + 15u) / 31u;
                const uint32_t g = (((p >> 5) & 0x003Fu) * 255u + 31u) / 63u;
                const uint32_t b = (((p >> 11) & 0x001Fu) * 255u + 15u) / 31u;
                out[x] = 0xFF000000u | (b << 16) | (g << 8) | r;
            }
        } else if (fb.format == PspPixelFormat::PSM_5551) {
            for (uint32_t x = 0; x < w; ++x) {
                const uint16_t p = row[x];
                const uint32_t r = ((p & 0x001Fu) * 255u + 15u) / 31u;
                const uint32_t g = (((p >> 5) & 0x001Fu) * 255u + 15u) / 31u;
                const uint32_t b = (((p >> 10) & 0x001Fu) * 255u + 15u) / 31u;
                const uint32_t a = (p & 0x8000u) ? 0xFFu : 0x00u;
                out[x] = (a << 24) | (b << 16) | (g << 8) | r;
            }
        } else { // PSM_4444
            for (uint32_t x = 0; x < w; ++x) {
                const uint16_t p = row[x];
                const uint32_t r = (p & 0x000Fu) * 17u;
                const uint32_t g = ((p >> 4) & 0x000Fu) * 17u;
                const uint32_t b = ((p >> 8) & 0x000Fu) * 17u;
                const uint32_t a = ((p >> 12) & 0x000Fu) * 17u;
                out[x] = (a << 24) | (b << 16) | (g << 8) | r;
            }
        }
    }
}

bool cpu_fb_has_visible_pixels(const FramebufferDesc& fb) noexcept {
    if (fb.data == nullptr || fb.width == 0u || fb.height == 0u) {
        return false;
    }
    const uint32_t w      = std::min(fb.width, kPspWidth);
    const uint32_t h      = std::min(fb.height, kPspHeight);
    const uint32_t stride = fb.buffer_width > 0u ? fb.buffer_width : 512u;
    const uint32_t step_x = std::max(1u, w / 8u);
    const uint32_t step_y = std::max(1u, h / 8u);

    if (fb.format == PspPixelFormat::PSM_8888) {
        const auto* src32 = static_cast<const uint32_t*>(fb.data);
        for (uint32_t y = 0u; y < h; y += step_y) {
            const uint32_t* row = src32 + y * stride;
            for (uint32_t x = 0u; x < w; x += step_x) {
                if ((row[x] & 0x00FFFFFFu) != 0u) return true;
            }
        }
        return false;
    }

    const auto* src16 = static_cast<const uint16_t*>(fb.data);
    for (uint32_t y = 0u; y < h; y += step_y) {
        const uint16_t* row = src16 + y * stride;
        for (uint32_t x = 0u; x < w; x += step_x) {
            const uint16_t p = row[x];
            if (fb.format == PspPixelFormat::PSM_5650) {
                if (p != 0u) return true;
            } else if (fb.format == PspPixelFormat::PSM_5551) {
                if ((p & 0x7FFFu) != 0u) return true;
            } else { // PSM_4444
                if ((p & 0x0FFFu) != 0u) return true;
            }
        }
    }
    return false;
}

} // namespace

struct GfxBackend::Impl {
    GfxConfig cfg{};
    bool initialized = false;
    bool quit_requested = false;
    uint64_t total_frames = 0;

    // Input state
    uint32_t       pad_buttons = 0;
    uint8_t        analog_x    = 128;
    uint8_t        analog_y    = 128;
    SDL_Gamepad*   gamepad     = nullptr;
    SDL_JoystickID gamepad_id  = 0;

    // SDL3
    SDL_Window* window = nullptr;

    // Vulkan core
    VkInstance               instance       = VK_NULL_HANDLE;
    VkSurfaceKHR             surface        = VK_NULL_HANDLE;
    VkPhysicalDevice                 phys_device    = VK_NULL_HANDLE;
    VkDevice                         device         = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties phys_mem_props{};
    VkPhysicalDeviceLimits           phys_limits{};
    uint64_t                         vram_bytes             = 0;
    uint32_t                         hw_threads             = 1;
    uint32_t                         max_image_dim_2d       = 4096;
    uint32_t                         desc_pool_max_sets     = 16384;
    size_t                           tex_cache_soft_cap     = 8192;
    size_t                           tex_cache_hard_cap     = 12288;
    size_t                           tex_staging_init_bytes = 4u * 1024u * 1024u;
    VkDeviceSize                     tex_slab_size          = 16ull * 1024ull * 1024ull;
    size_t                           ge_vb_init_verts       = 131072;
    bool                             depth_clamp_supported    = false;
    bool                             dual_src_blend_supported = false;
    uint32_t                 gfx_family     = 0;
    uint32_t                 present_family = 0;
    VkQueue                  gfx_queue      = VK_NULL_HANDLE;
    VkQueue                  present_queue  = VK_NULL_HANDLE;

    // Swapchain
    VkSwapchainKHR           swapchain       = VK_NULL_HANDLE;
    VkFormat                 swapchain_fmt   = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D               swapchain_ext   = {960, 544};
    std::vector<VkImage>     swap_images;
    std::vector<VkImageView> swap_views;
    VkRenderPass             swap_render_pass = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swap_fbs;
    bool                     swapchain_dirty = false;

    // Frame sync & commands
    VkCommandPool            cmd_pool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, kMaxFramesInFlight> cmd_bufs{};
    std::array<VkSemaphore, kMaxFramesInFlight>     img_avail_sems{};
    std::array<VkSemaphore, kMaxFramesInFlight>     render_done_sems{};
    std::array<VkFence, kMaxFramesInFlight>         in_flight_fences{};
    uint32_t                 cur_frame = 0;

    // Descriptor layout & pool
    VkDescriptorSetLayout    tex_desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool         desc_pool       = VK_NULL_HANDLE;

    // Blit pipeline
    VkPipelineLayout         blit_pipe_layout = VK_NULL_HANDLE;
    VkPipeline               blit_pipeline    = VK_NULL_HANDLE;
    VkSampler                blit_sampler     = VK_NULL_HANDLE;

    // CPU Framebuffer texture & staging
    VkImage                  cpu_fb_image    = VK_NULL_HANDLE;
    VkDeviceMemory           cpu_fb_mem      = VK_NULL_HANDLE;
    VkImageView              cpu_fb_view     = VK_NULL_HANDLE;
    VkDescriptorSet          cpu_fb_desc     = VK_NULL_HANDLE;
    VkBuffer                 cpu_fb_staging  = VK_NULL_HANDLE;
    VkDeviceMemory           cpu_fb_stag_mem = VK_NULL_HANDLE;
    void*                    cpu_fb_mapped   = nullptr;
    bool                     cpu_fb_dirty    = false;

    // GE offscreen render target (configurable internal resolution, >= 480x272)
    uint32_t                 ge_render_w     = kPspWidth;
    uint32_t                 ge_render_h     = kPspHeight;
    VkImage                        ge_color_img      = VK_NULL_HANDLE;
    VkDeviceMemory                 ge_color_mem      = VK_NULL_HANDLE;
    VkImageView                    ge_color_view     = VK_NULL_HANDLE;
    VkDescriptorSet                ge_color_desc     = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> ge_main_rt_descs{};
    VkImage                        ge_main_snap_img  = VK_NULL_HANDLE;
    VkDeviceMemory                 ge_main_snap_mem  = VK_NULL_HANDLE;
    VkImageView                    ge_main_snap_view = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> ge_main_snap_descs{};
    VkImage                  ge_depth_img    = VK_NULL_HANDLE;
    VkDeviceMemory           ge_depth_mem    = VK_NULL_HANDLE;
    VkImageView              ge_depth_view   = VK_NULL_HANDLE;
    VkFormat                 ge_depth_fmt    = VK_FORMAT_D32_SFLOAT;
    bool                     ge_has_stencil  = false;
    VkRenderPass             ge_render_pass          = VK_NULL_HANDLE;
    VkRenderPass             ge_render_pass_clear    = VK_NULL_HANDLE;
    VkRenderPass             ge_render_pass_clear_cd = VK_NULL_HANDLE;
    VkFramebuffer            ge_framebuffer          = VK_NULL_HANDLE;

    // GE pipeline & dynamic VB
    VkPipelineCache          ge_pipe_cache   = VK_NULL_HANDLE;
    VkPipelineLayout         ge_pipe_layout  = VK_NULL_HANDLE;
    VkShaderModule           ge_vert_mod     = VK_NULL_HANDLE;
    VkShaderModule           ge_frag_mod     = VK_NULL_HANDLE;
    std::unordered_map<GePipelineKey, VkPipeline, GePipelineKeyHash> ge_pipelines;

    // Known pipelines and those met in earlier runs are compiled on a background thread at start-up; compiling one when its effect
    // first shows up (explosions, smoke, glass) stalls that frame for up to ~100 ms.
    static constexpr const char* kPipelineListFile = "sfdm_pipelines.bin";
    std::vector<GePipelineKey> ge_listed_keys; // fixed once the warm-up thread runs
    std::thread              ge_warm_thread;
    std::atomic<bool>        ge_warm_stop{false};
    std::mutex               ge_warm_mutex;
    std::vector<std::pair<GePipelineKey, VkPipeline>> ge_warm_ready; // guarded by ge_warm_mutex

    std::array<VkBuffer, kMaxFramesInFlight>       ge_vbs{};
    std::array<VkDeviceMemory, kMaxFramesInFlight> ge_vb_mems{};
    std::array<size_t, kMaxFramesInFlight>         ge_vb_capacities{};
    std::array<void*, kMaxFramesInFlight>          ge_vb_mapped{};
    std::array<VkBuffer, kMaxFramesInFlight>       ge_ibs{};
    std::array<VkDeviceMemory, kMaxFramesInFlight> ge_ib_mems{};
    std::array<size_t, kMaxFramesInFlight>         ge_ib_capacities{};
    std::array<void*, kMaxFramesInFlight>          ge_ib_mapped{};

    // Texture cache
    struct PendingTexUpload {
        VkImage  image          = VK_NULL_HANDLE;
        uint32_t width          = 0;
        uint32_t height         = 0;
        size_t   offset         = 0;
        bool     from_undefined = true;
    };
    struct RetiredTexture {
        CachedTexture tex{};
        uint64_t      retire_frame = 0;
    };
    struct RetiredGpuRt {
        GpuRenderTarget rt{};
        uint64_t        retire_frame = 0;
    };
    std::unordered_map<uint64_t, CachedTexture>    tex_cache;
    std::vector<TexMemorySlab>                     tex_slabs;
    std::array<VkSampler, 8>                       shared_ge_samplers{};
    std::unordered_map<uint32_t, GpuRenderTarget>  offscreen_rts;
    std::vector<RetiredGpuRt>                      retired_rts;
    CachedTexture                                  default_white_tex{};
    VkDescriptorSet                                default_white_desc = VK_NULL_HANDLE;
    std::vector<uint8_t>                           pending_tex_bytes;
    std::vector<PendingTexUpload>                  pending_tex_uploads;
    std::array<VkBuffer, kMaxFramesInFlight>       tex_staging_bufs{};
    std::array<VkDeviceMemory, kMaxFramesInFlight> tex_staging_mems{};
    std::array<size_t, kMaxFramesInFlight>         tex_staging_caps{};
    std::array<void*, kMaxFramesInFlight>          tex_staging_mapped{};
    std::vector<RetiredTexture>                    retired_textures;
    std::vector<GeVertex>                          ge_clip_scratch;
    std::vector<VkImageMemoryBarrier>              tex_barriers_scratch;
    uint64_t                                       last_poll_ns = 0;
    uint64_t                                       last_tex_evict_frame = 0;
    std::chrono::steady_clock::time_point          hud_last_tp{};
    uint64_t                                       hud_last_frames = 0;

    // Current GE state & queued batches
    GeMatrices               ge_matrices{};
    GeRenderState            ge_state{};
    uint32_t                 ge_active_rt_fbp    = 0;
    uint16_t                 ge_active_rt_w      = kPspWidth;
    uint16_t                 ge_active_rt_h      = kPspHeight;
    uint64_t                 ge_bound_tex_key      = 0;
    uint64_t                 ge_bound_tex_raw_key  = 0;
    uint64_t                 ge_bound_tex_hash     = 0;
    uint8_t                  ge_bound_tex_samp_idx = 0;
    VkDescriptorSet          ge_bound_tex_ds       = VK_NULL_HANDLE;
    bool                     ge_bound_tex_marked   = false;
    uint64_t                 ge_bound_tex_frame    = UINT64_MAX;
    bool                     ge_tex_enabled      = false;
    GeTexFunc                ge_tex_func         = GeTexFunc::MODULATE;
    uint32_t                 ge_bound_tex_rt_fbp = 0;
    uint8_t                  ge_bound_tex_sampler_cfg = 0;
    float                    ge_bound_tex_uv_sx  = 1.0f;
    float                    ge_bound_tex_uv_sy  = 1.0f;
    float                    ge_bound_tex_uv_ox  = 0.0f;
    float                    ge_bound_tex_uv_oy  = 0.0f;
    uint32_t                 ge_bound_tex_wrap_w = 0; // Size of a filtered, repeating texture; 0 = nothing wraps
    uint32_t                 ge_bound_tex_wrap_h = 0;
    bool                     ge_raw_mvp_dirty   = true;
    GeDrawBatch              ge_template{};             // see ge_draw_prim; dropped by every state setter
    uint64_t                 ge_template_frame  = 0;
    GePrimType               ge_template_type   = GePrimType::POINTS;
    bool                     ge_template_valid  = false;
    bool                     ge_template_pruned = false;
    bool                     ge_final_mvp_dirty = true;
    std::array<float, 16>    ge_cached_raw_mvp{};
    std::array<float, 16>    ge_cached_final_mvp{};
    std::array<float, 4>     ge_cached_vw_z{0.0f, 0.0f, 1.0f, 0.0f};
    bool                     ge_cached_x_flip   = false;
    bool                     ge_cached_y_flip   = false;
    float                    ge_cached_zscale   = 32767.5f;
    float                    ge_cached_zpos     = 32767.5f;
    GeVertexBuffer           ge_vertices;
    std::vector<uint32_t>    ge_indices;
    std::vector<GeDrawBatch> ge_batches;
    bool                     ge_drew_this_frame = false;
    bool                     ge_ever_drew       = false;
    enum class SceneMode : uint8_t {
        CUTSCENE    = 0, // Boot, CPU FB loading, PMF/MPEG videos & cutscenes, letterboxed cutscenes
        TITLE_START = 1, // Title / Logos / "PRESS THE START BUTTON"
        MENU_UI     = 2, // Main Menu, Options, Mission Select, Interactive 2D Briefing, Pause Menu
        IN_GAME_TPS = 3, // Active 3D perspective TPS gameplay
    };

    std::array<bool, SDL_SCANCODE_COUNT>     key_down{};
    std::array<bool, SDL_SCANCODE_COUNT>     key_pending_press{};
    std::array<uint64_t, SDL_SCANCODE_COUNT> key_latch_min_until_ns{};
    std::array<uint64_t, SDL_SCANCODE_COUNT> key_latch_until_ns{};
    bool     relative_mouse_mode          = false;
    bool     user_unlocked_mouse          = false;
    bool     esc_consumed_capture         = false;
    bool     mouse_lmb_down               = false;
    bool     mouse_rmb_down               = false;
    bool     mouse_lmb_pending            = false;
    bool     mouse_rmb_pending            = false;
    bool     suppress_lmb_until_release   = false;
    bool     suppress_rmb_until_release   = false;
    uint64_t mouse_lmb_until_ns           = 0;
    uint64_t mouse_rmb_until_ns           = 0;
    bool     wheel_up_pending             = false;
    bool     wheel_down_pending           = false;
    uint64_t wheel_up_until_ns            = 0;
    uint64_t wheel_down_until_ns          = 0;
    bool     last_frame_used_ge           = false;
    bool     last_frame_has_depth_3d      = false;
    uint32_t last_frame_3d_verts          = 0;
    uint32_t last_frame_persp_verts       = 0;
    bool     last_frame_letterbox         = false;
    bool     last_frame_hud_active        = false;
    uint8_t  hud_confirm_frames           = 0;
    uint8_t  hud_absent_frames            = 0;
    uint64_t mouse_unlock_settle_until_ns = 0;
    uint64_t cutscene_entry_settle_until_ns = 0;
    bool     last_frame_pause_overlay     = false;
    bool     pause_saw_overlay            = false;
    uint8_t  pause_overlay_clear_frames   = 0;
    bool     last_frame_modal_ui          = false;
    uint8_t  modal_ui_confirm_frames      = 0;
    uint8_t  modal_ui_absent_frames       = 0;
    float    modal_mouse_accum_x          = 0.0f;
    float    modal_mouse_accum_y          = 0.0f;
    uint32_t modal_mouse_pulse_btn        = 0;
    uint64_t modal_mouse_pulse_until_ns   = 0;
    uint64_t modal_mouse_cooldown_until_ns = 0;
    uint64_t mpeg_active_until_frame      = 0;
    uint64_t mpeg_active_until_ns         = 0;
    uint64_t mpeg_last_notify_ns          = 0;
    std::vector<uint32_t> picture_pixels; // see ge_draw_picture
    uint64_t picture_serial               = 0;
    uint32_t no_ge_present_streak         = 0;
    uint32_t no_ge_wait_streak            = 0;
    bool     clear_ge_color_on_next_draw  = false;
    uint64_t pending_pause_start_ns       = 0;
    uint64_t cutscene_skip_pulse_until_ns = 0;
    uint64_t cutscene_skip_hard_until_ns  = 0;
    uint32_t cutscene_skip_pulse_btns     = 0;
    uint8_t  cutscene_skip_polls_left     = 0;
    uint8_t  cutscene_skip_active_mask    = 0;
    uint8_t  cutscene_skip_prev_mask      = 0x1Fu;
    bool     guest_sampling_analog        = false;
    bool     guest_advanced_active        = false;
    bool     guest_ctrl_ready             = true;
    GuestUi  guest_ui                     = GuestUi::UNKNOWN;
    bool     menu_exit_wait_release       = false; // pad face button that closed a dialog is still held
    bool     guest_cinematic_active       = false;
    bool     guest_zoomed_aim             = false;
    float    guest_pad_deadzone           = 20.0f;
    bool     title_passed                 = false;
    bool     title_confirm_seen           = false;
    uint64_t title_confirm_frame          = 0;
    bool     pause_menu_active            = false;
    bool     pause_key_prev               = false;
    bool     pause_wait_release           = false;
    bool     skip_wait_release            = false;
    bool     back_wait_release            = false;
    SceneMode last_scene_mode             = SceneMode::CUTSCENE;
    bool     visor_was_held               = false;
    bool     visor_wheel_opened           = false;
    uint32_t visor_active_wheel_btn       = 0;
    float    visor_vec_x                  = 0.0f;
    float    visor_vec_y                  = 0.0f;
    int8_t   visor_dir_snap               = 0; // 0=none, 1=Top(Tri), 2=TopRight(R), 3=Right(Cir), 4=Bottom(Cross), 5=Left(Sq), 6=TopLeft(L)
    struct MouseAxisAim {
        float    accum          = 0.0f;
        float    vel            = 0.0f;
        float    pwm_phase      = 0.0f;
        bool     pwm_idle       = true;
        int8_t   active_dir     = 0;
        uint64_t hold_until_ns  = 0;
        uint64_t last_motion_ns = 0;
    };
    MouseAxisAim mouse_aim_x{};
    MouseAxisAim mouse_aim_y{};
    float    raw_mouse_dx               = 0.0f;
    float    direct_look_dx             = 0.0f; // counts waiting for consume_look_input()
    float    direct_look_dy             = 0.0f;
    uint64_t direct_look_consumer_ns    = 0;    // last consume_look_input() call
    bool     debug_mouse_captured       = false;
    bool     debug_mouse_rmb            = false;
    float    debug_mouse_dx             = 0.0f;
    float    debug_mouse_dy             = 0.0f;
    bool     direct_look_active         = false;
    float    direct_stick_x             = 0.0f; // shaped right stick for consume_look_input()
    float    direct_stick_y             = 0.0f;
    bool     direct_look_gamepad        = false;
    bool     debug_stick_on             = false;
    float    debug_stick_x              = 0.0f;
    float    debug_stick_y              = 0.0f;
    float    raw_mouse_dy               = 0.0f;
    uint32_t mouse_face_look_btns       = 0;
    float    analog_look_vx             = 0.0f;
    float    analog_look_vy             = 0.0f;
    int      analog_look_ax             = 128;
    int      analog_look_ay             = 128;
    float    aim_dt_ema                 = 1.0f / 30.0f;
    uint64_t last_analog_motion_ns      = 0;
    float    gamepad_pwm_x              = 0.0f;
    float    gamepad_pwm_y              = 0.0f;
    bool     gamepad_pwm_idle_x         = true;
    bool     gamepad_pwm_idle_y         = true;
    uint32_t visor_select_buttons       = 0;
    uint64_t visor_held_since_ns        = 0;
    uint32_t visor_commit_buttons       = 0;
    uint8_t  visor_commit_polls_left    = 0;
    uint64_t visor_commit_until_ns      = 0;
    bool     prev_in_modal_ui           = false;
    bool     prev_wheel_open            = false;
    uint64_t last_aim_step_ns           = 0;
    uint64_t last_input_ns              = 0;

    // --- Helpers ---
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const noexcept {
        for (uint32_t i = 0; i < phys_mem_props.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) &&
                (phys_mem_props.memoryTypes[i].propertyFlags & props) == props) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                       VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size  = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bi, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buf, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize  = req.size;
        ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, props);
        if (ai.memoryTypeIndex == UINT32_MAX) return false;
        if (vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS) return false;
        vkBindBufferMemory(device, buf, mem, 0);
        return true;
    }

    bool create_image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                      VkImageAspectFlags aspect, VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.extent = {w, h, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.format = fmt;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.usage = usage;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateImage(device, &ii, nullptr, &img) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, img, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX) return false;
        if (vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS) return false;
        vkBindImageMemory(device, img, mem, 0);

        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange.aspectMask = aspect;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        return vkCreateImageView(device, &vi, nullptr, &view) == VK_SUCCESS;
    }

    VkShaderModule create_shader_module(const uint32_t* code, size_t word_count) {
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = word_count * sizeof(uint32_t);
        ci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(device, &ci, nullptr, &mod);
        return mod;
    }

    VkCommandBuffer begin_one_shot() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmd_pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(device, &ai, &cmd);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        return cmd;
    }

    void end_one_shot(VkCommandBuffer cmd) {
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(gfx_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(gfx_queue);
        vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);
    }

    void transition_image_layout(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                                 VkImageLayout old_layout, VkImageLayout new_layout,
                                 VkAccessFlags src_access, VkAccessFlags dst_access,
                                 VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange.aspectMask = aspect;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.layerCount = 1;
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    VkDescriptorSet alloc_tex_descriptor(VkImageView view, VkSampler sampler) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &tex_desc_layout;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;

        VkDescriptorImageInfo ii{};
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ii.imageView = view;
        ii.sampler = sampler;

        VkWriteDescriptorSet wr{};
        wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr.dstSet = ds;
        wr.dstBinding = 0;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr.descriptorCount = 1;
        wr.pImageInfo = &ii;
        vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);
        return ds;
    }

    bool init_vulkan_instance() {
        Uint32 sdl_ext_count = 0;
        const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);
        if (!sdl_exts) {
            std::fprintf(stderr, "[psp_gfx] SDL_Vulkan_GetInstanceExtensions failed: %s\n", SDL_GetError());
            return false;
        }
        std::vector<const char*> exts(sdl_exts, sdl_exts + sdl_ext_count);
        std::vector<const char*> layers;
        const bool want_validation = cfg.enable_validation || (std::getenv("PSP_GFX_VALIDATION") != nullptr);
        if (want_validation) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
        }

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Syphon Filter: Dark Mirror";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app.pEngineName = "psp_gfx";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        ci.ppEnabledExtensionNames = exts.data();
        ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

        VkResult res = vkCreateInstance(&ci, nullptr, &instance);
        if (res != VK_SUCCESS && want_validation) {
            // Retry without validation layer if not installed
            ci.enabledLayerCount = 0;
            ci.ppEnabledLayerNames = nullptr;
            res = vkCreateInstance(&ci, nullptr, &instance);
        }
        if (res != VK_SUCCESS) {
            std::fprintf(stderr, "[psp_gfx] vkCreateInstance failed (%d)\n", static_cast<int>(res));
            return false;
        }
        return true;
    }

    bool init_device() {
        uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        if (dev_count == 0) {
            std::fprintf(stderr, "[psp_gfx] No Vulkan physical devices found\n");
            return false;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

        int best_score = -1;
        uint64_t best_vram = 0;
        for (VkPhysicalDevice d : devs) {
            uint32_t qf_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qf_count, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qf_count);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qf_count, qfs.data());

            uint32_t gfx_q = UINT32_MAX, pres_q = UINT32_MAX;
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) gfx_q = i;
                VkBool32 present_sup = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(d, i, surface, &present_sup);
                if (present_sup) pres_q = i;
                if (gfx_q != UINT32_MAX && pres_q != UINT32_MAX) break;
            }
            if (gfx_q == UINT32_MAX || pres_q == UINT32_MAX) continue;

            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);
            VkPhysicalDeviceMemoryProperties mprops{};
            vkGetPhysicalDeviceMemoryProperties(d, &mprops);
            uint64_t dev_vram = 0;
            for (uint32_t h = 0; h < mprops.memoryHeapCount; ++h) {
                if (mprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    dev_vram += mprops.memoryHeaps[h].size;
                }
            }
            const int type_bonus =
                (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)   ? 100000 :
                (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 20000 :
                (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)    ? 10000 : 1000;
            const int vram_score = static_cast<int>(std::min<uint64_t>(dev_vram / (1024ull * 1024ull), 65536ull));
            const int score = type_bonus + vram_score;
            if (score > best_score) {
                best_score = score;
                best_vram = dev_vram;
                phys_device = d;
                gfx_family = gfx_q;
                present_family = pres_q;
            }
        }
        if (phys_device == VK_NULL_HANDLE) {
            std::fprintf(stderr, "[psp_gfx] No suitable Vulkan GPU found\n");
            return false;
        }
        VkPhysicalDeviceProperties sel_props{};
        vkGetPhysicalDeviceProperties(phys_device, &sel_props);
        vkGetPhysicalDeviceMemoryProperties(phys_device, &phys_mem_props);
        phys_limits = sel_props.limits;
        max_image_dim_2d = phys_limits.maxImageDimension2D;
        vram_bytes = best_vram;
        if (vram_bytes == 0) {
            for (uint32_t h = 0; h < phys_mem_props.memoryHeapCount; ++h) {
                vram_bytes = std::max<uint64_t>(vram_bytes, phys_mem_props.memoryHeaps[h].size);
            }
        }
        hw_threads = std::max(1u, std::thread::hardware_concurrency());

        // Derive caches, descriptor pool, staging, VB, and slab budgets dynamically from VRAM, limits & CPU cores.
        const uint64_t vram_mb = std::max<uint64_t>(128ull, vram_bytes / (1024ull * 1024ull));
        const uint32_t lim_samplers = (phys_limits.maxDescriptorSetSampledImages > 0u)
                                          ? std::min<uint32_t>(phys_limits.maxDescriptorSetSampledImages, 65536u)
                                          : 32768u;
        desc_pool_max_sets     = static_cast<uint32_t>(std::clamp<uint64_t>(8192ull + (vram_mb / 256ull) * 2048ull, 8192ull, std::min<uint32_t>(32768u, lim_samplers)));
        tex_cache_soft_cap     = static_cast<size_t>(desc_pool_max_sets / 2u);
        tex_cache_hard_cap     = static_cast<size_t>((desc_pool_max_sets * 3u) / 4u);
        tex_staging_init_bytes = std::clamp<size_t>(static_cast<size_t>(vram_mb / 128ull), 2u, 16u) * (1024u * 1024u);
        tex_slab_size          = std::clamp<VkDeviceSize>(vram_mb / 32ull, 4ull, 64ull) * (1024ull * 1024ull);
        ge_vb_init_verts       = static_cast<size_t>(std::clamp<uint64_t>(65536ull + static_cast<uint64_t>(hw_threads) * 16384ull, 65536ull, 262144ull));

        float prio = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> qcis;
        VkDeviceQueueCreateInfo q1{};
        q1.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q1.queueFamilyIndex = gfx_family;
        q1.queueCount = 1;
        q1.pQueuePriorities = &prio;
        qcis.push_back(q1);
        if (present_family != gfx_family) {
            VkDeviceQueueCreateInfo q2 = q1;
            q2.queueFamilyIndex = present_family;
            qcis.push_back(q2);
        }

        const char* dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
        VkPhysicalDeviceFeatures supported_feats{};
        vkGetPhysicalDeviceFeatures(phys_device, &supported_feats);
        depth_clamp_supported    = (supported_feats.depthClamp == VK_TRUE);
        dual_src_blend_supported = (supported_feats.dualSrcBlend == VK_TRUE);
        VkPhysicalDeviceFeatures feats{};
        feats.depthClamp   = depth_clamp_supported ? VK_TRUE : VK_FALSE;
        feats.dualSrcBlend = dual_src_blend_supported ? VK_TRUE : VK_FALSE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
        dci.pQueueCreateInfos = qcis.data();
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = dev_exts;
        dci.pEnabledFeatures = &feats;

        if (vkCreateDevice(phys_device, &dci, nullptr, &device) != VK_SUCCESS) {
            std::fprintf(stderr, "[psp_gfx] vkCreateDevice failed\n");
            return false;
        }
        vkGetDeviceQueue(device, gfx_family, 0, &gfx_queue);
        vkGetDeviceQueue(device, present_family, 0, &present_queue);
        return true;
    }

    bool create_swapchain() {
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_device, surface, &caps);

        uint32_t fmt_count = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(phys_device, surface, &fmt_count, nullptr);
        std::vector<VkSurfaceFormatKHR> fmts(fmt_count);
        vkGetPhysicalDeviceSurfaceFormatsKHR(phys_device, surface, &fmt_count, fmts.data());

        VkSurfaceFormatKHR chosen = fmts[0];
        bool found_fmt = false;
        for (const auto& f : fmts) {
            if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
                f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = f;
                found_fmt = true;
                break;
            }
        }
        if (!found_fmt) {
            for (const auto& f : fmts) {
                if (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM ||
                    f.format == VK_FORMAT_A8B8G8R8_UNORM_PACK32) {
                    chosen = f;
                    break;
                }
            }
        }
        swapchain_fmt = chosen.format;

        if (caps.currentExtent.width != UINT32_MAX) {
            swapchain_ext = caps.currentExtent;
        } else {
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(window, &w, &h);
            swapchain_ext.width = std::clamp(static_cast<uint32_t>(w), caps.minImageExtent.width, caps.maxImageExtent.width);
            swapchain_ext.height = std::clamp(static_cast<uint32_t>(h), caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        if (swapchain_ext.width == 0 || swapchain_ext.height == 0) return false;

        uint32_t img_count = std::max<uint32_t>(3u, caps.minImageCount + 1u);
        if (caps.maxImageCount > 0 && img_count > caps.maxImageCount) {
            img_count = caps.maxImageCount;
        }

        const char* env_unlock = std::getenv("SF_UNLOCK_FPS");
        const char* env_vsync  = std::getenv("SF_VSYNC");
        const bool unlocked = (env_unlock != nullptr && std::strcmp(env_unlock, "1") == 0);
        const bool want_vsync = cfg.vsync && !unlocked && !(env_vsync != nullptr && std::strcmp(env_vsync, "0") == 0);

        VkPresentModeKHR pmode = VK_PRESENT_MODE_FIFO_KHR;
        {
            uint32_t pm_count = 0;
            vkGetPhysicalDeviceSurfacePresentModesKHR(phys_device, surface, &pm_count, nullptr);
            std::vector<VkPresentModeKHR> pms(pm_count);
            vkGetPhysicalDeviceSurfacePresentModesKHR(phys_device, surface, &pm_count, pms.data());
            auto has_pmode = [&](VkPresentModeKHR m) {
                return std::find(pms.begin(), pms.end(), m) != pms.end();
            };
            if (!want_vsync) {
                if (has_pmode(VK_PRESENT_MODE_IMMEDIATE_KHR))         pmode = VK_PRESENT_MODE_IMMEDIATE_KHR;
                else if (has_pmode(VK_PRESENT_MODE_MAILBOX_KHR))      pmode = VK_PRESENT_MODE_MAILBOX_KHR;
                else if (has_pmode(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) pmode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
            } else {
                if (has_pmode(VK_PRESENT_MODE_MAILBOX_KHR))           pmode = VK_PRESENT_MODE_MAILBOX_KHR;
                else if (has_pmode(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) pmode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
            }
        }

        VkSwapchainCreateInfoKHR sci{};
        sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        sci.surface = surface;
        sci.minImageCount = img_count;
        sci.imageFormat = chosen.format;
        sci.imageColorSpace = chosen.colorSpace;
        sci.imageExtent = swapchain_ext;
        sci.imageArrayLayers = 1;
        sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (shot_interval() != 0u) sci.imageUsage |= caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        uint32_t qfs[] = {gfx_family, present_family};
        if (gfx_family != present_family) {
            sci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            sci.queueFamilyIndexCount = 2;
            sci.pQueueFamilyIndices = qfs;
        } else {
            sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }
        sci.preTransform = caps.currentTransform;
        sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sci.presentMode = pmode;
        sci.clipped = VK_TRUE;

        if (vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain) != VK_SUCCESS) return false;
        if (const char* prof_env = std::getenv("SF_GFX_PROF"); prof_env && std::strcmp(prof_env, "1") == 0) {
            const char* pm_name = "OTHER";
            if (pmode == VK_PRESENT_MODE_FIFO_KHR) pm_name = "FIFO";
            else if (pmode == VK_PRESENT_MODE_FIFO_RELAXED_KHR) pm_name = "FIFO_RELAXED";
            else if (pmode == VK_PRESENT_MODE_MAILBOX_KHR) pm_name = "MAILBOX";
            else if (pmode == VK_PRESENT_MODE_IMMEDIATE_KHR) pm_name = "IMMEDIATE";
            std::fprintf(stderr, "[psp_gfx] Swapchain %ux%u (minImages=%u) presentMode=%s (vsync=%d)\n",
                         swapchain_ext.width, swapchain_ext.height, img_count, pm_name, want_vsync ? 1 : 0);
        }

        vkGetSwapchainImagesKHR(device, swapchain, &img_count, nullptr);
        swap_images.resize(img_count);
        vkGetSwapchainImagesKHR(device, swapchain, &img_count, swap_images.data());

        swap_views.resize(img_count);
        for (uint32_t i = 0; i < img_count; ++i) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = swap_images[i];
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = swapchain_fmt;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vi.subresourceRange.levelCount = 1;
            vi.subresourceRange.layerCount = 1;
            vkCreateImageView(device, &vi, nullptr, &swap_views[i]);
        }

        if (swap_render_pass == VK_NULL_HANDLE) {
            VkAttachmentDescription col{};
            col.format = swapchain_fmt;
            col.samples = VK_SAMPLE_COUNT_1_BIT;
            col.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            col.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            col.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            col.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            col.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

            VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;

            VkSubpassDependency dep{};
            dep.srcSubpass = VK_SUBPASS_EXTERNAL;
            dep.dstSubpass = 0;
            dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &col;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            rpi.dependencyCount = 1;
            rpi.pDependencies = &dep;
            vkCreateRenderPass(device, &rpi, nullptr, &swap_render_pass);
        }

        swap_fbs.resize(img_count);
        for (uint32_t i = 0; i < img_count; ++i) {
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = swap_render_pass;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &swap_views[i];
            fbi.width = swapchain_ext.width;
            fbi.height = swapchain_ext.height;
            fbi.layers = 1;
            vkCreateFramebuffer(device, &fbi, nullptr, &swap_fbs[i]);
        }
        return true;
    }

    void destroy_swapchain() {
        for (auto fb : swap_fbs) vkDestroyFramebuffer(device, fb, nullptr);
        swap_fbs.clear();
        for (auto iv : swap_views) vkDestroyImageView(device, iv, nullptr);
        swap_views.clear();
        if (swapchain != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device, swapchain, nullptr);
            swapchain = VK_NULL_HANDLE;
        }
    }

    bool recreate_swapchain() {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(window, &w, &h);
        if (w == 0 || h == 0) return false;
        vkDeviceWaitIdle(device);
        destroy_swapchain();
        swapchain_dirty = false;
        return create_swapchain();
    }

    void clamp_internal_resolution(uint32_t req_w, uint32_t req_h,
                                   uint32_t& out_w, uint32_t& out_h) const noexcept {
        const uint32_t max_dim = max_image_dim_2d > 0 ? max_image_dim_2d : 4096u;
        const uint32_t w = (req_w == 0u) ? kPspWidth : req_w;
        const uint32_t h = (req_h == 0u) ? kPspHeight : req_h;
        out_w = std::clamp(w, kPspWidth, max_dim);
        out_h = std::clamp(h, kPspHeight, max_dim);
    }

    void destroy_ge_targets() {
        if (device == VK_NULL_HANDLE) return;
        if (ge_framebuffer != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(device, ge_framebuffer, nullptr);
            ge_framebuffer = VK_NULL_HANDLE;
        }
        if (ge_depth_view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, ge_depth_view, nullptr);
            ge_depth_view = VK_NULL_HANDLE;
        }
        if (ge_depth_img != VK_NULL_HANDLE) {
            vkDestroyImage(device, ge_depth_img, nullptr);
            ge_depth_img = VK_NULL_HANDLE;
        }
        if (ge_depth_mem != VK_NULL_HANDLE) {
            vkFreeMemory(device, ge_depth_mem, nullptr);
            ge_depth_mem = VK_NULL_HANDLE;
        }
        if (ge_main_snap_view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, ge_main_snap_view, nullptr);
            ge_main_snap_view = VK_NULL_HANDLE;
        }
        if (ge_main_snap_img != VK_NULL_HANDLE) {
            vkDestroyImage(device, ge_main_snap_img, nullptr);
            ge_main_snap_img = VK_NULL_HANDLE;
        }
        if (ge_main_snap_mem != VK_NULL_HANDLE) {
            vkFreeMemory(device, ge_main_snap_mem, nullptr);
            ge_main_snap_mem = VK_NULL_HANDLE;
        }
        if (ge_color_view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, ge_color_view, nullptr);
            ge_color_view = VK_NULL_HANDLE;
        }
        if (ge_color_img != VK_NULL_HANDLE) {
            vkDestroyImage(device, ge_color_img, nullptr);
            ge_color_img = VK_NULL_HANDLE;
        }
        if (ge_color_mem != VK_NULL_HANDLE) {
            vkFreeMemory(device, ge_color_mem, nullptr);
            ge_color_mem = VK_NULL_HANDLE;
        }
    }

    void create_ge_targets() {
        create_image(ge_render_w, ge_render_h, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, ge_color_img, ge_color_mem, ge_color_view);
        if (ge_color_desc == VK_NULL_HANDLE) {
            ge_color_desc = alloc_tex_descriptor(ge_color_view, blit_sampler);
        } else {
            VkDescriptorImageInfo ii{};
            ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ii.imageView   = ge_color_view;
            ii.sampler     = blit_sampler;
            VkWriteDescriptorSet wr{};
            wr.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr.dstSet          = ge_color_desc;
            wr.dstBinding      = 0;
            wr.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            wr.descriptorCount = 1;
            wr.pImageInfo      = &ii;
            vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);
        }
        for (size_t i = 0; i < ge_main_rt_descs.size(); ++i) {
            if (ge_main_rt_descs[i] != VK_NULL_HANDLE) {
                VkDescriptorImageInfo ii{};
                ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                ii.imageView   = ge_color_view;
                ii.sampler     = shared_ge_samplers[i];
                VkWriteDescriptorSet wr{};
                wr.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr.dstSet          = ge_main_rt_descs[i];
                wr.dstBinding      = 0;
                wr.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                wr.descriptorCount = 1;
                wr.pImageInfo      = &ii;
                vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);
            }
        }

        const VkImageAspectFlags ds_aspect = VK_IMAGE_ASPECT_DEPTH_BIT |
                                             (ge_has_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        create_image(ge_render_w, ge_render_h, ge_depth_fmt,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     ds_aspect, ge_depth_img, ge_depth_mem, ge_depth_view);

        VkCommandBuffer cmd = begin_one_shot();
        transition_image_layout(cmd, ge_color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue ccv{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange csr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, ge_color_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ccv, 1, &csr);
        transition_image_layout(cmd, ge_color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        transition_image_layout(cmd, ge_depth_img, ds_aspect,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearDepthStencilValue cdv{1.0f, 0};
        VkImageSubresourceRange dsr{ds_aspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, ge_depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cdv, 1, &dsr);
        transition_image_layout(cmd, ge_depth_img, ds_aspect,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        end_one_shot(cmd);

        VkImageView fb_views[2] = {ge_color_view, ge_depth_view};
        VkFramebufferCreateInfo gfbi{};
        gfbi.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        gfbi.renderPass      = ge_render_pass;
        gfbi.attachmentCount = 2;
        gfbi.pAttachments    = fb_views;
        gfbi.width           = ge_render_w;
        gfbi.height          = ge_render_h;
        gfbi.layers          = 1;
        vkCreateFramebuffer(device, &gfbi, nullptr, &ge_framebuffer);
    }

    bool recreate_ge_targets(uint32_t req_w, uint32_t req_h) {
        uint32_t new_w = kPspWidth;
        uint32_t new_h = kPspHeight;
        clamp_internal_resolution(req_w, req_h, new_w, new_h);
        if (new_w == ge_render_w && new_h == ge_render_h) return true;
        ge_render_w = new_w;
        ge_render_h = new_h;
        cfg.internal_width = new_w;
        cfg.internal_height = new_h;
        if (!initialized || cfg.headless || device == VK_NULL_HANDLE) return true;
        vkDeviceWaitIdle(device);
        destroy_ge_targets();
        create_ge_targets();
        return true;
    }

    bool init_pipelines_and_targets() {
        // Descriptor set layout (binding 0 = sampler2D)
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dsl{};
        dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl.bindingCount = 1;
        dsl.pBindings = &b;
        vkCreateDescriptorSetLayout(device, &dsl, nullptr, &tex_desc_layout);

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, desc_pool_max_sets};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpi.maxSets = desc_pool_max_sets;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        vkCreateDescriptorPool(device, &dpi, nullptr, &desc_pool);

        // Shared 8 sampler variants (clamp_u | clamp_v<<1 | linear<<2) for GPU render targets
        for (uint32_t si = 0; si < 8u; ++si) {
            VkSamplerCreateInfo gsci{};
            gsci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            const bool lin = (si & 4u) != 0;
            gsci.magFilter = lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            gsci.minFilter = lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            gsci.addressModeU = (si & 1u) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
            gsci.addressModeV = (si & 2u) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
            gsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            vkCreateSampler(device, &gsci, nullptr, &shared_ge_samplers[si]);
        }

        // Blit sampler & pipeline
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(device, &sci, nullptr, &blit_sampler);

        VkPushConstantRange blit_pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(BlitPushConstants)};
        VkPipelineLayoutCreateInfo bpl{};
        bpl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        bpl.setLayoutCount = 1;
        bpl.pSetLayouts = &tex_desc_layout;
        bpl.pushConstantRangeCount = 1;
        bpl.pPushConstantRanges = &blit_pcr;
        vkCreatePipelineLayout(device, &bpl, nullptr, &blit_pipe_layout);

        VkShaderModule bv = create_shader_module(shaders::kFbBlitVertSpv.data(), shaders::kFbBlitVertSpv.size());
        VkShaderModule bf = create_shader_module(shaders::kFbBlitFragSpv.data(), shaders::kFbBlitFragSpv.size());

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = bv;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = bf;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.depthClampEnable = depth_clamp_supported ? VK_TRUE : VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 3;
        dyn.pDynamicStates = dyn_states;

        VkGraphicsPipelineCreateInfo gpi{};
        gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vi;
        gpi.pInputAssemblyState = &ia;
        gpi.pViewportState = &vp;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pColorBlendState = &cb;
        gpi.pDynamicState = &dyn;
        gpi.layout = blit_pipe_layout;
        gpi.renderPass = swap_render_pass;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpi, nullptr, &blit_pipeline);
        vkDestroyShaderModule(device, bv, nullptr);
        vkDestroyShaderModule(device, bf, nullptr);

        // CPU FB image + staging
        create_image(kPspWidth, kPspHeight, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, cpu_fb_image, cpu_fb_mem, cpu_fb_view);
        cpu_fb_desc = alloc_tex_descriptor(cpu_fb_view, blit_sampler);
        create_buffer(kPspWidth * kPspHeight * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      cpu_fb_staging, cpu_fb_stag_mem);
        vkMapMemory(device, cpu_fb_stag_mem, 0, VK_WHOLE_SIZE, 0, &cpu_fb_mapped);
        std::memset(cpu_fb_mapped, 0, kPspWidth * kPspHeight * 4);

        // GE depth format probe (needed before GE RenderPass)
        ge_depth_fmt = VK_FORMAT_D32_SFLOAT;
        ge_has_stencil = false;
        for (VkFormat cand : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT}) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys_device, cand, &fp);
            if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0) {
                ge_depth_fmt = cand;
                ge_has_stencil = true;
                break;
            }
        }

        // Transition initial layout for CPU FB (stays native 480x272)
        VkCommandBuffer cmd = begin_one_shot();
        transition_image_layout(cmd, cpu_fb_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                0, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        end_one_shot(cmd);

        // GE RenderPass (LOAD_OP_LOAD so multiple batches/clears accumulate cleanly)
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format = ge_depth_fmt;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = ge_has_stencil ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = ge_has_stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription gsub{};
        gsub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        gsub.colorAttachmentCount = 1;
        gsub.pColorAttachments = &cref;
        gsub.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo grpi{};
        grpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        grpi.attachmentCount = 2;
        grpi.pAttachments = atts;
        grpi.subpassCount = 1;
        grpi.pSubpasses = &gsub;
        grpi.dependencyCount = 2;
        grpi.pDependencies = deps;
        vkCreateRenderPass(device, &grpi, nullptr, &ge_render_pass);

        // Compatible GE RenderPass with LOAD_OP_CLEAR for full-screen clear fast path
        VkAttachmentDescription clear_atts[2] = {atts[0], atts[1]};
        clear_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        clear_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        if (ge_has_stencil) clear_atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        VkRenderPassCreateInfo grpi_clear = grpi;
        grpi_clear.pAttachments = clear_atts;
        vkCreateRenderPass(device, &grpi_clear, nullptr, &ge_render_pass_clear);

        // Compatible GE RenderPass clearing Color+Depth while preserving Stencil
        VkAttachmentDescription clear_cd_atts[2] = {atts[0], atts[1]};
        clear_cd_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        clear_cd_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        VkRenderPassCreateInfo grpi_clear_cd = grpi;
        grpi_clear_cd.pAttachments = clear_cd_atts;
        vkCreateRenderPass(device, &grpi_clear_cd, nullptr, &ge_render_pass_clear_cd);

        clamp_internal_resolution(cfg.internal_width, cfg.internal_height, ge_render_w, ge_render_h);
        create_ge_targets();

        // GE Pipeline Layout & Shader Modules
        VkPushConstantRange ge_pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GePushConstants)};
        VkPipelineLayoutCreateInfo gpl{};
        gpl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        gpl.setLayoutCount = 1;
        gpl.pSetLayouts = &tex_desc_layout;
        gpl.pushConstantRangeCount = 1;
        gpl.pPushConstantRanges = &ge_pcr;
        vkCreatePipelineLayout(device, &gpl, nullptr, &ge_pipe_layout);

        ge_vert_mod = create_shader_module(shaders::kGePrimVertSpv.data(), shaders::kGePrimVertSpv.size());
        ge_frag_mod = create_shader_module(shaders::kGePrimFragSpv.data(), shaders::kGePrimFragSpv.size());
        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        vkCreatePipelineCache(device, &pcci, nullptr, &ge_pipe_cache);

        // Default 1x1 white texture & hardware-scaled pool reservations
        tex_cache.reserve(tex_cache_soft_cap);
        ge_batches.reserve(4096);
        ge_vertices.reserve(ge_vb_init_verts);
        pending_tex_bytes.reserve(512 * 1024);
        pending_tex_uploads.reserve(64);
        ge_clip_scratch.reserve(1024);
        tex_barriers_scratch.reserve(128);
        retired_textures.reserve(256);
        retired_rts.reserve(16);
        offscreen_rts.reserve(32);
        ge_pipelines.reserve(128);
        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            ensure_ge_vb_capacity(fi, ge_vb_init_verts);
            ensure_tex_staging_capacity(fi, tex_staging_init_bytes);
        }
        uint32_t white = 0xFFFFFFFFu;
        upload_texture_to_cache(0, 1ULL, &white, 1, 1, false, false, false, &default_white_desc);
        default_white_tex = tex_cache[0];
        if (default_white_desc == VK_NULL_HANDLE) {
            default_white_desc = default_white_tex.descs[0];
        }
        start_pipeline_warmup();
        return true;
    }

    ~Impl() {
        ge_warm_stop.store(true, std::memory_order_relaxed);
        if (ge_warm_thread.joinable()) ge_warm_thread.join();
    }

    static std::vector<GePipelineKey> load_pipeline_list() {
        std::vector<GePipelineKey> keys(std::begin(kKnownPipelines), std::end(kKnownPipelines));
        if (std::FILE* f = std::fopen(kPipelineListFile, "rb")) {
            GePipelineKey k;
            while (keys.size() < 512u && std::fread(&k, sizeof(k), 1, f) == 1) {
                if (k.topology <= 2u && std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
            }
            std::fclose(f);
        }
        return keys;
    }

    void start_pipeline_warmup() {
        ge_listed_keys = load_pipeline_list();
        ge_warm_thread = std::thread([this] {
            for (const GePipelineKey& k : ge_listed_keys) {
                if (ge_warm_stop.load(std::memory_order_relaxed)) return;
                const VkPipeline p = build_ge_pipeline(k);
                if (p == VK_NULL_HANDLE) continue;
                std::lock_guard lock(ge_warm_mutex);
                ge_warm_ready.emplace_back(k, p);
            }
        });
    }

    void collect_warm_pipelines() {
        std::lock_guard lock(ge_warm_mutex);
        for (const auto& [k, p] : ge_warm_ready) {
            if (!ge_pipelines.emplace(k, p).second) vkDestroyPipeline(device, p, nullptr); // drawn before it was ready
        }
        ge_warm_ready.clear();
    }

    void stop_pipeline_warmup() {
        ge_warm_stop.store(true, std::memory_order_relaxed);
        if (ge_warm_thread.joinable()) ge_warm_thread.join();
        collect_warm_pipelines();
    }

    VkPipeline get_or_create_ge_pipeline(const GePipelineKey& key) {
        auto it = ge_pipelines.find(key);
        if (it != ge_pipelines.end()) return it->second;
        collect_warm_pipelines();
        it = ge_pipelines.find(key);
        if (it != ge_pipelines.end()) return it->second;

        const VkPipeline pipe = build_ge_pipeline(key);
        ge_pipelines[key] = pipe;
        if (pipe != VK_NULL_HANDLE &&
            std::find(ge_listed_keys.begin(), ge_listed_keys.end(), key) == ge_listed_keys.end()) {
            if (std::FILE* f = std::fopen(kPipelineListFile, "ab")) {
                std::fwrite(&key, sizeof(key), 1, f);
                std::fclose(f);
            }
        }
        return pipe;
    }

    // Touches only objects that are fixed after init, so the warm-up thread may call it too.
    VkPipeline build_ge_pipeline(const GePipelineKey& key) const {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = ge_vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = ge_frag_mod;
        stages[1].pName = "main";

        VkVertexInputBindingDescription bind{0, sizeof(GeVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[4]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GeVertex, x)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GeVertex, nx)},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GeVertex, u)},
            {3, 0, VK_FORMAT_R8G8B8A8_UNORM,   offsetof(GeVertex, color)},
        };
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 4;
        vi.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = (key.topology == 0) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                    : (key.topology == 1) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                          : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.depthClampEnable = depth_clamp_supported ? VK_TRUE : VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = key.cull_enable ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        rs.frontFace = key.cull_cw ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        rs.depthBiasEnable = VK_TRUE; // see the draw-order bias in the batch recorder

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = key.depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = key.depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = to_vk_compare(key.depth_func);
        ds.stencilTestEnable = (ge_has_stencil && key.stencil_test) ? VK_TRUE : VK_FALSE;
        ds.front.compareOp   = to_vk_compare(key.stencil_func);
        ds.front.failOp      = to_vk_stencil_op(key.stencil_sfail);
        ds.front.depthFailOp = to_vk_stencil_op(key.stencil_zfail);
        ds.front.passOp      = to_vk_stencil_op(key.stencil_zpass);
        ds.front.compareMask = key.stencil_mask;
        ds.front.writeMask   = key.stencil_write_mask;
        ds.front.reference   = key.stencil_ref;
        ds.back              = ds.front;

        VkPipelineColorBlendAttachmentState cba{};
        VkColorComponentFlags cwm = 0;
        if (key.color_write_mask & 1u) cwm |= VK_COLOR_COMPONENT_R_BIT;
        if (key.color_write_mask & 2u) cwm |= VK_COLOR_COMPONENT_G_BIT;
        if (key.color_write_mask & 4u) cwm |= VK_COLOR_COMPONENT_B_BIT;
        if (key.color_write_mask & 8u) cwm |= VK_COLOR_COMPONENT_A_BIT;
        cba.colorWriteMask = cwm;
        cba.blendEnable = key.alpha_blend ? VK_TRUE : VK_FALSE;
        cba.colorBlendOp = to_vk_blend_op(key.blend_op);
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.srcColorBlendFactor = to_vk_blend_factor(key.blend_src, key.fix_src_mode, true, dual_src_blend_supported);
        cba.dstColorBlendFactor = to_vk_blend_factor(key.blend_dst, key.fix_dst_mode, false, dual_src_blend_supported);
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                                       VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 4;
        dyn.pDynamicStates = dyn_states;

        VkGraphicsPipelineCreateInfo gpi{};
        gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vi;
        gpi.pInputAssemblyState = &ia;
        gpi.pViewportState = &vp;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pDepthStencilState = &ds;
        gpi.pColorBlendState = &cb;
        gpi.pDynamicState = &dyn;
        gpi.layout = ge_pipe_layout;
        gpi.renderPass = ge_render_pass;

        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pres = vkCreateGraphicsPipelines(device, ge_pipe_cache, 1, &gpi, nullptr, &pipe);
        if (pres != VK_SUCCESS) {
            std::fprintf(stderr, "[psp_gfx] vkCreateGraphicsPipelines FAILED (%d)!\n", static_cast<int>(pres));
        }
        return pipe;
    }

    bool alloc_cached_texture_image(uint32_t w, uint32_t h, CachedTexture& ct) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.extent = {w, h, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateImage(device, &ii, nullptr, &ct.image) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, ct.image, &req);
        const uint32_t mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_type == UINT32_MAX) return false;

        const VkDeviceSize align = std::max<VkDeviceSize>(
            req.alignment, std::max<VkDeviceSize>(phys_limits.bufferImageGranularity, 1ull));
        auto align_up = [](VkDeviceSize v, VkDeviceSize a) noexcept -> VkDeviceSize {
            return ((v + a - 1ull) / a) * a;
        };

        int32_t chosen_slab = -1;
        VkDeviceSize chosen_off = 0;
        for (size_t si = 0; si < tex_slabs.size(); ++si) {
            auto& s = tex_slabs[si];
            if (s.mem != VK_NULL_HANDLE && s.mem_type == mem_type) {
                const VkDeviceSize off = align_up(s.offset, align);
                if (off + req.size <= s.size) {
                    chosen_slab = static_cast<int32_t>(si);
                    chosen_off = off;
                    break;
                }
            }
        }
        if (chosen_slab < 0) {
            TexMemorySlab ns{};
            ns.size = std::max<VkDeviceSize>(tex_slab_size, align_up(req.size, align));
            ns.mem_type = mem_type;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = ns.size;
            ai.memoryTypeIndex = mem_type;
            if (vkAllocateMemory(device, &ai, nullptr, &ns.mem) == VK_SUCCESS) {
                chosen_slab = static_cast<int32_t>(tex_slabs.size());
                chosen_off = 0;
                tex_slabs.push_back(ns);
            }
        }

        if (chosen_slab >= 0) {
            auto& s = tex_slabs[static_cast<size_t>(chosen_slab)];
            if (vkBindImageMemory(device, ct.image, s.mem, chosen_off) != VK_SUCCESS) return false;
            s.offset = chosen_off + req.size;
            ++s.active_allocs;
            ct.slab_index = chosen_slab;
            ct.memory = VK_NULL_HANDLE;
        } else {
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = mem_type;
            if (vkAllocateMemory(device, &ai, nullptr, &ct.memory) != VK_SUCCESS) return false;
            if (vkBindImageMemory(device, ct.image, ct.memory, 0) != VK_SUCCESS) return false;
            ct.slab_index = -1;
        }

        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = ct.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        return vkCreateImageView(device, &vi, nullptr, &ct.view) == VK_SUCCESS;
    }

    void destroy_cached_texture(CachedTexture& ct) {
        for (auto& ds : ct.descs) {
            if (ds != VK_NULL_HANDLE) {
                vkFreeDescriptorSets(device, desc_pool, 1, &ds);
                ds = VK_NULL_HANDLE;
            }
        }
        if (ct.sampler != VK_NULL_HANDLE) vkDestroySampler(device, ct.sampler, nullptr);
        if (ct.view != VK_NULL_HANDLE) vkDestroyImageView(device, ct.view, nullptr);
        if (ct.image != VK_NULL_HANDLE) vkDestroyImage(device, ct.image, nullptr);
        if (ct.slab_index >= 0 && static_cast<size_t>(ct.slab_index) < tex_slabs.size()) {
            auto& s = tex_slabs[static_cast<size_t>(ct.slab_index)];
            if (s.active_allocs > 0 && --s.active_allocs == 0) {
                s.offset = 0; // Reuse freed slab immediately when all old textures are evicted
            }
        } else if (ct.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, ct.memory, nullptr);
        }
        ct.slab_index = -1;
        ct.memory = VK_NULL_HANDLE;
    }

    void destroy_gpu_rt(GpuRenderTarget& rt) {
        if (device == VK_NULL_HANDLE) return;
        for (auto& ds : rt.descs) {
            if (ds != VK_NULL_HANDLE) {
                vkFreeDescriptorSets(device, desc_pool, 1, &ds);
                ds = VK_NULL_HANDLE;
            }
        }
        for (auto& ds : rt.snap_descs) {
            if (ds != VK_NULL_HANDLE) {
                vkFreeDescriptorSets(device, desc_pool, 1, &ds);
                ds = VK_NULL_HANDLE;
            }
        }
        if (rt.framebuffer != VK_NULL_HANDLE) { vkDestroyFramebuffer(device, rt.framebuffer, nullptr); rt.framebuffer = VK_NULL_HANDLE; }
        if (rt.snap_view != VK_NULL_HANDLE) { vkDestroyImageView(device, rt.snap_view, nullptr); rt.snap_view = VK_NULL_HANDLE; }
        if (rt.snap_img != VK_NULL_HANDLE) { vkDestroyImage(device, rt.snap_img, nullptr); rt.snap_img = VK_NULL_HANDLE; }
        if (rt.snap_mem != VK_NULL_HANDLE) { vkFreeMemory(device, rt.snap_mem, nullptr); rt.snap_mem = VK_NULL_HANDLE; }
        if (rt.depth_view != VK_NULL_HANDLE) { vkDestroyImageView(device, rt.depth_view, nullptr); rt.depth_view = VK_NULL_HANDLE; }
        if (rt.depth_img != VK_NULL_HANDLE) { vkDestroyImage(device, rt.depth_img, nullptr); rt.depth_img = VK_NULL_HANDLE; }
        if (rt.depth_mem != VK_NULL_HANDLE) { vkFreeMemory(device, rt.depth_mem, nullptr); rt.depth_mem = VK_NULL_HANDLE; }
        if (rt.color_view != VK_NULL_HANDLE) { vkDestroyImageView(device, rt.color_view, nullptr); rt.color_view = VK_NULL_HANDLE; }
        if (rt.color_img != VK_NULL_HANDLE) { vkDestroyImage(device, rt.color_img, nullptr); rt.color_img = VK_NULL_HANDLE; }
        if (rt.color_mem != VK_NULL_HANDLE) { vkFreeMemory(device, rt.color_mem, nullptr); rt.color_mem = VK_NULL_HANDLE; }
    }

    void flush_retired_rts(bool flush_all) {
        if (retired_rts.empty()) return;
        size_t keep = 0;
        for (size_t i = 0; i < retired_rts.size(); ++i) {
            auto& entry = retired_rts[i];
            if (flush_all || total_frames >= entry.retire_frame + kMaxFramesInFlight) {
                destroy_gpu_rt(entry.rt);
            } else {
                retired_rts[keep++] = entry;
            }
        }
        retired_rts.resize(keep);
    }

    void canonicalize_rt_dims(uint32_t rt_fbp, uint32_t req_w, uint32_t req_h,
                              uint16_t& out_w, uint16_t& out_h) const noexcept {
        if (rt_fbp == 0u) {
            out_w = static_cast<uint16_t>(kPspWidth);
            out_h = static_cast<uint16_t>(kPspHeight);
        } else {
            const uint32_t max_d = std::min<uint32_t>(max_image_dim_2d, 512u);
            out_w = static_cast<uint16_t>(std::clamp(req_w, 16u, max_d));
            out_h = static_cast<uint16_t>(std::clamp(req_h, 16u, max_d));
        }
    }

    GpuRenderTarget* get_or_create_gpu_rt(VkCommandBuffer cmd, uint32_t fbp, uint32_t req_w, uint32_t req_h) {
        if (fbp == 0) return nullptr;
        uint16_t cw = 0, ch = 0;
        canonicalize_rt_dims(fbp, req_w, req_h, cw, ch);
        const uint32_t w = cw;
        const uint32_t h = ch;
        auto it = offscreen_rts.find(fbp);
        if (it != offscreen_rts.end()) {
            if (it->second.width == w && it->second.height == h && it->second.framebuffer != VK_NULL_HANDLE) {
                it->second.last_used_frame = total_frames;
                return &it->second;
            }
            retired_rts.push_back({it->second, total_frames});
            it->second = GpuRenderTarget{};
        }
        GpuRenderTarget& rt = offscreen_rts[fbp];
        rt.fbp = fbp;
        rt.width = w;
        rt.height = h;
        rt.last_used_frame = total_frames;

        create_image(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, rt.color_img, rt.color_mem, rt.color_view);
        const VkImageAspectFlags ds_aspect = VK_IMAGE_ASPECT_DEPTH_BIT |
                                             (ge_has_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        create_image(w, h, ge_depth_fmt,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     ds_aspect, rt.depth_img, rt.depth_mem, rt.depth_view);

        VkImageView fb_views[2] = {rt.color_view, rt.depth_view};
        VkFramebufferCreateInfo gfbi{};
        gfbi.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        gfbi.renderPass      = ge_render_pass;
        gfbi.attachmentCount = 2;
        gfbi.pAttachments    = fb_views;
        gfbi.width           = w;
        gfbi.height          = h;
        gfbi.layers          = 1;
        vkCreateFramebuffer(device, &gfbi, nullptr, &rt.framebuffer);

        // Transition initial undefined RT attachments directly on active command buffer (zero stalls).
        transition_image_layout(cmd, rt.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue ccv{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange csr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, rt.color_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ccv, 1, &csr);
        transition_image_layout(cmd, rt.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

        transition_image_layout(cmd, rt.depth_img, ds_aspect,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearDepthStencilValue cdv{1.0f, 0};
        VkImageSubresourceRange dsr{ds_aspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, rt.depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cdv, 1, &dsr);
        transition_image_layout(cmd, rt.depth_img, ds_aspect,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        return &rt;
    }

    VkDescriptorSet get_gpu_rt_descriptor(VkCommandBuffer cmd, uint32_t fbp, uint8_t sampler_cfg, bool use_snap) {
        const uint8_t cfg_idx = sampler_cfg & 7u;
        if (fbp == 1u) {
            (void)cmd;
            if (!use_snap) {
                if (ge_color_view == VK_NULL_HANDLE) return default_white_desc;
                if (ge_main_rt_descs[cfg_idx] == VK_NULL_HANDLE) {
                    ge_main_rt_descs[cfg_idx] = alloc_tex_descriptor(ge_color_view, shared_ge_samplers[cfg_idx]);
                }
                return ge_main_rt_descs[cfg_idx] ? ge_main_rt_descs[cfg_idx] : default_white_desc;
            }
            if (ge_main_snap_view == VK_NULL_HANDLE) return default_white_desc;
            if (ge_main_snap_descs[cfg_idx] == VK_NULL_HANDLE) {
                ge_main_snap_descs[cfg_idx] = alloc_tex_descriptor(ge_main_snap_view, shared_ge_samplers[cfg_idx]);
            }
            return ge_main_snap_descs[cfg_idx] ? ge_main_snap_descs[cfg_idx] : default_white_desc;
        }
        auto it = offscreen_rts.find(fbp);
        if (it == offscreen_rts.end()) {
            return default_white_desc;
        }
        GpuRenderTarget& rt = it->second;
        rt.last_used_frame = total_frames;
        if (!use_snap) {
            if (rt.descs[cfg_idx] == VK_NULL_HANDLE) {
                rt.descs[cfg_idx] = alloc_tex_descriptor(rt.color_view, shared_ge_samplers[cfg_idx]);
            }
            return rt.descs[cfg_idx] ? rt.descs[cfg_idx] : default_white_desc;
        }
        (void)cmd;
        if (rt.snap_view == VK_NULL_HANDLE) return default_white_desc;
        if (rt.snap_descs[cfg_idx] == VK_NULL_HANDLE) {
            rt.snap_descs[cfg_idx] = alloc_tex_descriptor(rt.snap_view, shared_ge_samplers[cfg_idx]);
        }
        return rt.snap_descs[cfg_idx] ? rt.snap_descs[cfg_idx] : default_white_desc;
    }

    void snapshot_gpu_rt(VkCommandBuffer cmd, GpuRenderTarget& rt) {
        const bool first_init = (rt.snap_img == VK_NULL_HANDLE);
        if (first_init) {
            create_image(rt.width, rt.height, VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, rt.snap_img, rt.snap_mem, rt.snap_view);
        }
        transition_image_layout(cmd, rt.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        transition_image_layout(cmd, rt.snap_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                first_init ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                first_init ? 0 : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                first_init ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {rt.width, rt.height, 1};
        vkCmdCopyImage(cmd, rt.color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       rt.snap_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        transition_image_layout(cmd, rt.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        transition_image_layout(cmd, rt.snap_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }

    void snapshot_main_rt(VkCommandBuffer cmd) {
        if (ge_color_img == VK_NULL_HANDLE) return;
        const bool first_init = (ge_main_snap_img == VK_NULL_HANDLE);
        if (first_init) {
            create_image(ge_render_w, ge_render_h, VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, ge_main_snap_img, ge_main_snap_mem, ge_main_snap_view);
            for (size_t i = 0; i < ge_main_snap_descs.size(); ++i) {
                if (ge_main_snap_descs[i] != VK_NULL_HANDLE) {
                    VkDescriptorImageInfo ii{};
                    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    ii.imageView   = ge_main_snap_view;
                    ii.sampler     = shared_ge_samplers[i];
                    VkWriteDescriptorSet wr{};
                    wr.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    wr.dstSet          = ge_main_snap_descs[i];
                    wr.dstBinding      = 0;
                    wr.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    wr.descriptorCount = 1;
                    wr.pImageInfo      = &ii;
                    vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);
                }
            }
        }
        transition_image_layout(cmd, ge_color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        transition_image_layout(cmd, ge_main_snap_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                first_init ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                first_init ? 0 : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                first_init ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {ge_render_w, ge_render_h, 1};
        vkCmdCopyImage(cmd, ge_color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       ge_main_snap_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        transition_image_layout(cmd, ge_color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        transition_image_layout(cmd, ge_main_snap_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }

    void flush_retired_textures(bool flush_all) {
        if (retired_textures.empty()) return;
        size_t keep = 0;
        for (size_t i = 0; i < retired_textures.size(); ++i) {
            auto& rt = retired_textures[i];
            if (flush_all || total_frames >= rt.retire_frame + kMaxFramesInFlight) {
                destroy_cached_texture(rt.tex);
            } else {
                retired_textures[keep++] = rt;
            }
        }
        retired_textures.resize(keep);
    }

    void ensure_tex_staging_capacity(uint32_t frame_idx, size_t total_bytes) {
        if (total_bytes <= tex_staging_caps[frame_idx]) return;
        if (tex_staging_bufs[frame_idx] != VK_NULL_HANDLE) {
            vkUnmapMemory(device, tex_staging_mems[frame_idx]);
            vkDestroyBuffer(device, tex_staging_bufs[frame_idx], nullptr);
            vkFreeMemory(device, tex_staging_mems[frame_idx], nullptr);
        }
        const size_t new_cap = std::max<size_t>(total_bytes * 2, tex_staging_init_bytes);
        create_buffer(new_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      tex_staging_bufs[frame_idx], tex_staging_mems[frame_idx]);
        vkMapMemory(device, tex_staging_mems[frame_idx], 0, VK_WHOLE_SIZE, 0, &tex_staging_mapped[frame_idx]);
        tex_staging_caps[frame_idx] = new_cap;
    }

    void flush_pending_tex_uploads(VkCommandBuffer cmd, uint32_t frame_idx) {
        if (pending_tex_uploads.empty()) return;
        const size_t total_bytes = pending_tex_bytes.size();
        ensure_tex_staging_capacity(frame_idx, total_bytes);
        std::memcpy(tex_staging_mapped[frame_idx], pending_tex_bytes.data(), total_bytes);

        tex_barriers_scratch.resize(pending_tex_uploads.size());
        for (size_t i = 0; i < pending_tex_uploads.size(); ++i) {
            const auto& up = pending_tex_uploads[i];
            VkImageMemoryBarrier& b = tex_barriers_scratch[i];
            b = {};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = up.from_undefined ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = up.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            b.srcAccessMask = up.from_undefined ? 0 : VK_ACCESS_SHADER_READ_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(tex_barriers_scratch.size()), tex_barriers_scratch.data());

        for (const auto& up : pending_tex_uploads) {
            VkBufferImageCopy reg{};
            reg.bufferOffset = up.offset;
            reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            reg.imageSubresource.layerCount = 1;
            reg.imageExtent = {up.width, up.height, 1};
            vkCmdCopyBufferToImage(cmd, tex_staging_bufs[frame_idx], up.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        }

        for (size_t i = 0; i < pending_tex_uploads.size(); ++i) {
            VkImageMemoryBarrier& b = tex_barriers_scratch[i];
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        }
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(tex_barriers_scratch.size()), tex_barriers_scratch.data());

        pending_tex_uploads.clear();
        pending_tex_bytes.clear();
    }

    void evict_stale_textures() {
        if (tex_cache.size() <= tex_cache_soft_cap) return;
        if (tex_cache.size() < tex_cache_hard_cap && total_frames < last_tex_evict_frame + 30) return;
        last_tex_evict_frame = total_frames;
        for (auto it = tex_cache.begin(); it != tex_cache.end(); ) {
            if (it->first != 0 && it->second.last_used_frame + 180 < total_frames) {
                retired_textures.push_back({it->second, total_frames});
                it = tex_cache.erase(it);
            } else {
                ++it;
            }
        }
        // Progressive O(N) LRU sweep well below desc_pool_max_sets to prevent descriptor exhaustion
        // without O(N^2) oldest-entry linear scans during high-altitude streaming zones.
        const size_t hard_target = (tex_cache_hard_cap > 256u) ? (tex_cache_hard_cap - 256u) : (tex_cache_hard_cap / 2u);
        static constexpr uint64_t kAgeWindows[] = {64u, 16u, 4u, 1u};
        for (uint64_t age : kAgeWindows) {
            if (tex_cache.size() < hard_target) break;
            for (auto it = tex_cache.begin(); it != tex_cache.end() && tex_cache.size() >= hard_target; ) {
                if (it->first != 0 && it->second.last_used_frame + age <= total_frames) {
                    retired_textures.push_back({it->second, total_frames});
                    it = tex_cache.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    VkDescriptorSet get_or_alloc_cached_tex_desc(CachedTexture& ct, uint32_t samp_idx) {
        const uint32_t idx = samp_idx & 7u;
        if (ct.descs[idx] == VK_NULL_HANDLE && ct.view != VK_NULL_HANDLE) {
            ct.descs[idx] = alloc_tex_descriptor(ct.view, shared_ge_samplers[idx]);
        }
        return ct.descs[idx] ? ct.descs[idx] : default_white_desc;
    }

    uint64_t upload_texture_to_cache(uint64_t slot_key, uint64_t content_hash,
                                     const uint32_t* pixels, uint32_t w, uint32_t h,
                                     bool clamp_u, bool clamp_v, bool linear,
                                     VkDescriptorSet* out_ds = nullptr, bool* out_marked = nullptr) {
        if (out_ds) *out_ds = default_white_desc;
        if (out_marked) *out_marked = false;
        if (!pixels || w == 0 || h == 0) return 0;

        const uint32_t samp_idx = (clamp_u ? 1u : 0u) | (clamp_v ? 2u : 0u) | (linear ? 4u : 0u);

        auto enqueue_upload = [&](CachedTexture& ct, bool from_undefined) {
            const size_t bytes = static_cast<size_t>(w) * h * 4;
            const size_t off   = (pending_tex_bytes.size() + 3u) & ~size_t(3u);
            pending_tex_bytes.resize(off + bytes);
            std::memcpy(pending_tex_bytes.data() + off, pixels, bytes);
            pending_tex_uploads.push_back({ct.image, w, h, off, from_undefined});
            ct.content_hash      = content_hash;
            ct.last_upload_frame = total_frames;
            ct.ever_uploaded     = true;
        };

        uint64_t target_key = slot_key;
        auto it = tex_cache.find(slot_key);
        if (it != tex_cache.end()) {
            if (it->second.width == w && it->second.height == h) {
                it->second.last_used_frame = total_frames;
                if (it->second.content_hash == content_hash) {
                    if (out_ds) *out_ds = get_or_alloc_cached_tex_desc(it->second, samp_idx);
                    if (out_marked) *out_marked = (it->second.last_bound_frame == total_frames);
                    return slot_key;
                }
                if (it->second.last_upload_frame != total_frames &&
                    it->second.last_bound_frame != total_frames) {
                    enqueue_upload(it->second, !it->second.ever_uploaded);
                    if (out_ds) *out_ds = get_or_alloc_cached_tex_desc(it->second, samp_idx);
                    return slot_key;
                }
                target_key = slot_key ^ (content_hash * 1099511628211ULL);
                if (target_key == 0 || target_key == slot_key) target_key ^= 0x517CC1B727220A95ULL;
                auto ait = tex_cache.find(target_key);
                if (ait != tex_cache.end() && ait->second.width == w && ait->second.height == h) {
                    ait->second.last_used_frame = total_frames;
                    if (ait->second.content_hash == content_hash) {
                        if (out_ds) *out_ds = get_or_alloc_cached_tex_desc(ait->second, samp_idx);
                        if (out_marked) *out_marked = (ait->second.last_bound_frame == total_frames);
                        return target_key;
                    }
                    if (ait->second.last_upload_frame != total_frames &&
                        ait->second.last_bound_frame != total_frames) {
                        enqueue_upload(ait->second, !ait->second.ever_uploaded);
                        if (out_ds) *out_ds = get_or_alloc_cached_tex_desc(ait->second, samp_idx);
                        return target_key;
                    }
                    retired_textures.push_back({ait->second, total_frames});
                    tex_cache.erase(ait);
                }
            } else {
                retired_textures.push_back({it->second, total_frames});
                tex_cache.erase(it);
            }
        }
        evict_stale_textures();

        CachedTexture ct{};
        ct.width = w;
        ct.height = h;
        ct.last_used_frame = total_frames;

        alloc_cached_texture_image(w, h, ct);

        ct.sampler = VK_NULL_HANDLE; // Non-owning: uses shared_ge_samplers[]
        VkDescriptorSet ds = get_or_alloc_cached_tex_desc(ct, samp_idx);
        enqueue_upload(ct, true);
        tex_cache[target_key] = ct;
        if (out_ds) *out_ds = ds;
        return target_key;
    }

    void ensure_ge_vb_capacity(uint32_t frame_idx, size_t vert_count) {
        if (vert_count <= ge_vb_capacities[frame_idx]) return;
        if (ge_vbs[frame_idx] != VK_NULL_HANDLE) {
            vkUnmapMemory(device, ge_vb_mems[frame_idx]);
            vkDestroyBuffer(device, ge_vbs[frame_idx], nullptr);
            vkFreeMemory(device, ge_vb_mems[frame_idx], nullptr);
        }
        ge_vb_capacities[frame_idx] = std::max<size_t>(vert_count * 2, 4096);
        create_buffer(ge_vb_capacities[frame_idx] * sizeof(GeVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      ge_vbs[frame_idx], ge_vb_mems[frame_idx]);
        vkMapMemory(device, ge_vb_mems[frame_idx], 0, VK_WHOLE_SIZE, 0, &ge_vb_mapped[frame_idx]);
    }

    void destroy_ge_ib(uint32_t frame_idx) {
        if (ge_ibs[frame_idx] == VK_NULL_HANDLE) return;
        vkUnmapMemory(device, ge_ib_mems[frame_idx]);
        vkDestroyBuffer(device, ge_ibs[frame_idx], nullptr);
        vkFreeMemory(device, ge_ib_mems[frame_idx], nullptr);
        ge_ibs[frame_idx] = VK_NULL_HANDLE;
        ge_ib_mems[frame_idx] = VK_NULL_HANDLE;
        ge_ib_mapped[frame_idx] = nullptr;
        ge_ib_capacities[frame_idx] = 0;
    }

    void ensure_ge_ib_capacity(uint32_t frame_idx, size_t index_count) {
        if (index_count <= ge_ib_capacities[frame_idx]) return;
        destroy_ge_ib(frame_idx);
        ge_ib_capacities[frame_idx] = std::max<size_t>(index_count * 2, 65536);
        create_buffer(ge_ib_capacities[frame_idx] * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      ge_ibs[frame_idx], ge_ib_mems[frame_idx]);
        vkMapMemory(device, ge_ib_mems[frame_idx], 0, VK_WHOLE_SIZE, 0, &ge_ib_mapped[frame_idx]);
    }

    void record_ge_batches(VkCommandBuffer cmd, uint32_t frame_idx) {
        if (ge_batches.empty()) return;

        if (!ge_vertices.empty()) {
            ensure_ge_vb_capacity(frame_idx, ge_vertices.size());
            std::memcpy(ge_vb_mapped[frame_idx], ge_vertices.data(), ge_vertices.size() * sizeof(GeVertex));
        }
        if (!ge_indices.empty()) {
            ensure_ge_ib_capacity(frame_idx, ge_indices.size());
            std::memcpy(ge_ib_mapped[frame_idx], ge_indices.data(), ge_indices.size() * sizeof(uint32_t));
        }

        size_t seg_start = 0;
        while (seg_start < ge_batches.size()) {
            if (ge_batches[seg_start].is_rt_copy) {
                const auto& cb = ge_batches[seg_start];
                VkImage src_img = ge_color_img;
                uint32_t sw = ge_render_w, sh = ge_render_h;
                float s_scale_x = static_cast<float>(ge_render_w) / static_cast<float>(kPspWidth);
                float s_scale_y = static_cast<float>(ge_render_h) / static_cast<float>(kPspHeight);
                if (cb.copy_src_fbp != 0) {
                    auto sit = offscreen_rts.find(cb.copy_src_fbp);
                    if (sit == offscreen_rts.end() || sit->second.color_img == VK_NULL_HANDLE) {
                        ++seg_start;
                        continue;
                    }
                    src_img = sit->second.color_img;
                    sw = sit->second.width;
                    sh = sit->second.height;
                    s_scale_x = 1.0f;
                    s_scale_y = 1.0f;
                }

                VkImage dst_img = ge_color_img;
                uint32_t dw = ge_render_w, dh = ge_render_h;
                float d_scale_x = static_cast<float>(ge_render_w) / static_cast<float>(kPspWidth);
                float d_scale_y = static_cast<float>(ge_render_h) / static_cast<float>(kPspHeight);
                GpuRenderTarget* dst_rt = nullptr;
                if (cb.rt_fbp != 0) {
                    dst_rt = get_or_create_gpu_rt(cmd, cb.rt_fbp, cb.rt_w, cb.rt_h);
                    if (!dst_rt || dst_rt->color_img == VK_NULL_HANDLE) {
                        ++seg_start;
                        continue;
                    }
                    dst_img = dst_rt->color_img;
                    dw = dst_rt->width;
                    dh = dst_rt->height;
                    d_scale_x = 1.0f;
                    d_scale_y = 1.0f;
                }

                if (src_img == dst_img) {
                    if (dst_rt) {
                        snapshot_gpu_rt(cmd, *dst_rt);
                        src_img = dst_rt->snap_img;
                    } else {
                        ++seg_start;
                        continue;
                    }
                }

                const int32_t sx0 = std::clamp(static_cast<int32_t>(std::lround(cb.copy_sx * s_scale_x)), 0, static_cast<int32_t>(sw));
                const int32_t sy0 = std::clamp(static_cast<int32_t>(std::lround(cb.copy_sy * s_scale_y)), 0, static_cast<int32_t>(sh));
                const int32_t sx1 = std::clamp(static_cast<int32_t>(std::lround((cb.copy_sx + cb.copy_w) * s_scale_x)), sx0, static_cast<int32_t>(sw));
                const int32_t sy1 = std::clamp(static_cast<int32_t>(std::lround((cb.copy_sy + cb.copy_h) * s_scale_y)), sy0, static_cast<int32_t>(sh));
                const int32_t dx0 = std::clamp(static_cast<int32_t>(std::lround(cb.copy_dx * d_scale_x)), 0, static_cast<int32_t>(dw));
                const int32_t dy0 = std::clamp(static_cast<int32_t>(std::lround(cb.copy_dy * d_scale_y)), 0, static_cast<int32_t>(dh));
                const int32_t dx1 = std::clamp(static_cast<int32_t>(std::lround((cb.copy_dx + cb.copy_w) * d_scale_x)), dx0, static_cast<int32_t>(dw));
                const int32_t dy1 = std::clamp(static_cast<int32_t>(std::lround((cb.copy_dy + cb.copy_h) * d_scale_y)), dy0, static_cast<int32_t>(dh));

                if (sx1 > sx0 && sy1 > sy0 && dx1 > dx0 && dy1 > dy0) {
                    transition_image_layout(cmd, src_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    transition_image_layout(cmd, dst_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    blit.srcOffsets[0] = {sx0, sy0, 0};
                    blit.srcOffsets[1] = {sx1, sy1, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    blit.dstOffsets[0] = {dx0, dy0, 0};
                    blit.dstOffsets[1] = {dx1, dy1, 1};
                    vkCmdBlitImage(cmd, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                    transition_image_layout(cmd, src_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    transition_image_layout(cmd, dst_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                }
                ++seg_start;
                continue;
            }

            const uint32_t seg_rt_fbp = ge_batches[seg_start].rt_fbp;
            const uint16_t seg_rt_w   = ge_batches[seg_start].rt_w;
            const uint16_t seg_rt_h   = ge_batches[seg_start].rt_h;
            if (ge_batches[seg_start].tex_rt_self_snap) {
                if (seg_rt_fbp != 0) {
                    GpuRenderTarget* self_rt = get_or_create_gpu_rt(cmd, seg_rt_fbp, seg_rt_w, seg_rt_h);
                    if (self_rt) snapshot_gpu_rt(cmd, *self_rt);
                } else if (ge_batches[seg_start].tex_rt_fbp == 1u) {
                    snapshot_main_rt(cmd);
                }
            }

            const bool seg_3d_snap =
                ge_batches[seg_start].tex_rt_self_snap && ge_batches[seg_start].is_persp_3d;
            const uint32_t seg_snap_fbp = ge_batches[seg_start].tex_rt_fbp;
            size_t seg_end = seg_start + 1;
            while (seg_end < ge_batches.size()) {
                const auto& nb = ge_batches[seg_end];
                if (nb.is_rt_copy || nb.rt_fbp != seg_rt_fbp || nb.rt_w != seg_rt_w || nb.rt_h != seg_rt_h) break;
                if (nb.tex_rt_self_snap) {
                    if (!(seg_3d_snap && nb.is_persp_3d && nb.tex_rt_fbp == seg_snap_fbp)) {
                        break; // Snapshot cleanly outside render pass before next feedback draw
                    }
                }
                ++seg_end;
            }

            VkFramebuffer seg_fb   = ge_framebuffer;
            uint32_t      fb_w     = ge_render_w;
            uint32_t      fb_h     = ge_render_h;
            uint32_t      log_w    = kPspWidth;
            uint32_t      log_h    = kPspHeight;
            if (seg_rt_fbp != 0) {
                GpuRenderTarget* rt = get_or_create_gpu_rt(cmd, seg_rt_fbp, seg_rt_w, seg_rt_h);
                if (!rt || rt->framebuffer == VK_NULL_HANDLE) {
                    seg_start = seg_end;
                    continue;
                }
                seg_fb = rt->framebuffer;
                fb_w   = rt->width;
                fb_h   = rt->height;
                log_w  = rt->width;
                log_h  = rt->height;
            }

            size_t draw_start = seg_start;
            VkClearValue rp_clears[2]{};
            VkRenderPass chosen_rp = ge_render_pass;
            if (ge_batches[seg_start].is_clear) {
                const auto& b0 = ge_batches[seg_start];
                const bool full_scissor =
                    b0.state.scissor_x <= 0 && b0.state.scissor_y <= 0 &&
                    b0.state.scissor_x + b0.state.scissor_w >= static_cast<int32_t>(log_w) &&
                    b0.state.scissor_y + b0.state.scissor_h >= static_cast<int32_t>(log_h);
                if (full_scissor && b0.clear_color && b0.clear_depth) {
                    const uint32_t c = b0.clear_color_abgr;
                    rp_clears[0].color.float32[0] = (c & 0xFFu) / 255.0f;
                    rp_clears[0].color.float32[1] = ((c >> 8) & 0xFFu) / 255.0f;
                    rp_clears[0].color.float32[2] = ((c >> 16) & 0xFFu) / 255.0f;
                    rp_clears[0].color.float32[3] = ((c >> 24) & 0xFFu) / 255.0f;
                    rp_clears[1].depthStencil = {b0.clear_depth_val, b0.clear_stencil_val};
                    if ((b0.clear_stencil || !ge_has_stencil) && ge_render_pass_clear != VK_NULL_HANDLE) {
                        chosen_rp = ge_render_pass_clear;
                        draw_start = seg_start + 1;
                    } else if (!b0.clear_stencil && ge_render_pass_clear_cd != VK_NULL_HANDLE) {
                        chosen_rp = ge_render_pass_clear_cd;
                        draw_start = seg_start + 1;
                    }
                }
            }
            if (clear_ge_color_on_next_draw && seg_rt_fbp == 0) {
                if (chosen_rp == ge_render_pass && ge_render_pass_clear != VK_NULL_HANDLE) {
                    rp_clears[0].color.float32[0] = 0.0f;
                    rp_clears[0].color.float32[1] = 0.0f;
                    rp_clears[0].color.float32[2] = 0.0f;
                    rp_clears[0].color.float32[3] = 1.0f;
                    rp_clears[1].depthStencil = {1.0f, 0u};
                    chosen_rp = ge_render_pass_clear;
                }
                clear_ge_color_on_next_draw = false;
            }

            VkRenderPassBeginInfo rpbi{};
            rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpbi.renderPass = chosen_rp;
            rpbi.framebuffer = seg_fb;
            rpbi.renderArea = {{0, 0}, {fb_w, fb_h}};
            if (chosen_rp != ge_render_pass) {
                rpbi.clearValueCount = 2;
                rpbi.pClearValues = rp_clears;
            }
            vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            const float scale_x = static_cast<float>(fb_w) / static_cast<float>(log_w);
            const float scale_y = static_cast<float>(fb_h) / static_cast<float>(log_h);
            const auto scale_scissor = [&](const GeRenderState& st) noexcept -> VkRect2D {
                const int32_t px0 = std::clamp(st.scissor_x, 0, static_cast<int32_t>(log_w));
                const int32_t py0 = std::clamp(st.scissor_y, 0, static_cast<int32_t>(log_h));
                const int32_t px1 = std::clamp(st.scissor_x + st.scissor_w, px0, static_cast<int32_t>(log_w));
                const int32_t py1 = std::clamp(st.scissor_y + st.scissor_h, py0, static_cast<int32_t>(log_h));
                if (px1 <= px0 || py1 <= py0) {
                    return VkRect2D{{0, 0}, {0, 0}};
                }
                const int32_t sx = std::clamp(static_cast<int32_t>(std::floor(static_cast<float>(px0) * scale_x)),
                                              0, static_cast<int32_t>(fb_w));
                const int32_t sy = std::clamp(static_cast<int32_t>(std::floor(static_cast<float>(py0) * scale_y)),
                                              0, static_cast<int32_t>(fb_h));
                const int32_t ex = std::clamp(static_cast<int32_t>(std::ceil(static_cast<float>(px1) * scale_x)),
                                              sx, static_cast<int32_t>(fb_w));
                const int32_t ey = std::clamp(static_cast<int32_t>(std::ceil(static_cast<float>(py1) * scale_y)),
                                              sy, static_cast<int32_t>(fb_h));
                return VkRect2D{{sx, sy}, {static_cast<uint32_t>(ex - sx), static_cast<uint32_t>(ey - sy)}};
            };

            VkDeviceSize vb_offset = 0;
            if (ge_vbs[frame_idx] != VK_NULL_HANDLE) {
                vkCmdBindVertexBuffers(cmd, 0, 1, &ge_vbs[frame_idx], &vb_offset);
            }
            if (!ge_indices.empty()) {
                vkCmdBindIndexBuffer(cmd, ge_ibs[frame_idx], 0, VK_INDEX_TYPE_UINT32);
            }

            VkPipeline      last_pipe       = VK_NULL_HANDLE;
            GePipelineKey   last_pipe_key{};
            bool            has_last_pipe   = false;
            VkDescriptorSet last_ds         = VK_NULL_HANDLE;
            bool            has_last_tex    = false;
            bool            last_tex_en     = false;
            uint64_t        last_tex_key    = 0;
            uint32_t        last_tex_rt_fbp = 0;
            uint8_t         last_tex_rt_cfg = 0;
            bool            last_tex_snap   = false;
            bool            has_vp          = false;
            VkViewport      last_vp{};
            bool            has_sc          = false;
            VkRect2D        last_sc{};
            bool            has_bc          = false;
            float           last_bc[4]{};
            bool            has_last_pc     = false;
            float           last_z_bias     = 0.0f;
            vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
            GePushConstants last_pc{};

            for (size_t bi = draw_start; bi < seg_end; ++bi) {
                const auto& b = ge_batches[bi];
                if (b.is_clear) {
                    const uint8_t clr_cwm =
                        (b.clear_color ? 7u : 0u) | (b.clear_stencil ? 8u : 0u);
                    const bool clr_d = b.clear_depth;
                    const bool clr_s = b.clear_stencil && ge_has_stencil;

                    VkClearAttachment atts[2]{};
                    uint32_t att_cnt = 0;
                    if (clr_cwm == 0x0Fu) {
                        atts[att_cnt].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                        atts[att_cnt].colorAttachment = 0;
                        const uint32_t c = b.clear_color_abgr;
                        atts[att_cnt].clearValue.color.float32[0] = (c & 0xFFu) / 255.0f;
                        atts[att_cnt].clearValue.color.float32[1] = ((c >> 8) & 0xFFu) / 255.0f;
                        atts[att_cnt].clearValue.color.float32[2] = ((c >> 16) & 0xFFu) / 255.0f;
                        atts[att_cnt].clearValue.color.float32[3] = ((c >> 24) & 0xFFu) / 255.0f;
                        ++att_cnt;
                    }
                    if (clr_d || clr_s) {
                        atts[att_cnt].aspectMask = (clr_d ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
                                                   (clr_s ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
                        atts[att_cnt].clearValue.depthStencil = {b.clear_depth_val, b.clear_stencil_val};
                        ++att_cnt;
                    }
                    const VkRect2D sc = scale_scissor(b.state);
                    if (sc.extent.width > 0 && sc.extent.height > 0) {
                        if (att_cnt > 0) {
                            VkClearRect rect{sc, 0, 1};
                            vkCmdClearAttachments(cmd, att_cnt, atts, 1, &rect);
                        }
                        if (clr_cwm != 0u && clr_cwm != 0x0Fu && b.vertex_count > 0) {
                            if (!has_last_pipe || !(b.pipe_key == last_pipe_key)) {
                                VkPipeline pipe = get_or_create_ge_pipeline(b.pipe_key);
                                if (pipe != last_pipe) {
                                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                                    last_pipe = pipe;
                                }
                                last_pipe_key = b.pipe_key;
                                has_last_pipe = true;
                            }
                            VkViewport vp{0.0f, 0.0f, static_cast<float>(fb_w), static_cast<float>(fb_h), 0.0f, 1.0f};
                            if (!has_vp || std::memcmp(&vp, &last_vp, sizeof(vp)) != 0) {
                                vkCmdSetViewport(cmd, 0, 1, &vp);
                                last_vp = vp;
                                has_vp = true;
                            }
                            if (!has_sc || std::memcmp(&sc, &last_sc, sizeof(sc)) != 0) {
                                vkCmdSetScissor(cmd, 0, 1, &sc);
                                last_sc = sc;
                                has_sc = true;
                            }
                            if (last_ds != default_white_desc) {
                                last_ds = default_white_desc;
                                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ge_pipe_layout, 0, 1, &last_ds, 0, nullptr);
                                has_last_tex = false;
                            }
                            if (last_z_bias != 0.0f) {
                                vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
                                last_z_bias = 0.0f;
                            }
                            GePushConstants pc{};
                            std::memcpy(pc.mvp, b.mvp.data(), sizeof(pc.mvp));
                            pc.fog_vw_z[3] = 1.0f;
                            pc.uv_scales[0] = 1.0f;
                            pc.uv_scales[1] = 1.0f;
                            vkCmdPushConstants(cmd, ge_pipe_layout,
                                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                               0, sizeof(GePushConstants), &pc);
                            has_last_pc = false;
                            vkCmdDraw(cmd, b.vertex_count, 1, b.first_vertex, 0);
                        }
                    }
                    continue;
                }

                if (b.vertex_count == 0) continue;

                // The PSP compares 16-bit depth, so surfaces lying in the same plane tie and GEQUAL/LEQUAL lets the later
                // one win. With a finer depth buffer rounding noise decides per pixel and draws stripes. Moving each draw
                // a little closer than the previous ones restores the tie rule: 1/16 step of a 24-bit buffer per draw, one
                // PSP depth step after 4096 draws. The slope part covers the rasterizer's sub-pixel vertex snapping.
                const float z_sign = (!b.is_persp_3d || !b.pipe_key.depth_test) ? 0.0f
                                     : (b.pipe_key.depth_func == 7u) ? 1.0f
                                     : (b.pipe_key.depth_func == 5u) ? -1.0f : 0.0f;
                const float z_bias = z_sign * static_cast<float>((&b - ge_batches.data()) / 8 + 1);
                if (z_bias != last_z_bias) {
                    vkCmdSetDepthBias(cmd, z_bias * 0.5f, 0.0f, z_bias / 512.0f);
                    last_z_bias = z_bias;
                }

                if (!has_last_pipe || !(b.pipe_key == last_pipe_key)) {
                    VkPipeline pipe = get_or_create_ge_pipeline(b.pipe_key);
                    if (pipe != last_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        last_pipe = pipe;
                    }
                    last_pipe_key = b.pipe_key;
                    has_last_pipe = true;
                }

                VkViewport vp{};
                vp.x = b.state.through_mode ? 0.0f : (b.state.viewport_x * scale_x);
                vp.y = b.state.through_mode ? 0.0f : (b.state.viewport_y * scale_y);
                vp.width = b.state.through_mode ? static_cast<float>(fb_w) : (b.state.viewport_w * scale_x);
                vp.height = b.state.through_mode ? static_cast<float>(fb_h) : (b.state.viewport_h * scale_y);
                vp.minDepth = 0.0f;
                vp.maxDepth = 1.0f;
                if (!has_vp || std::memcmp(&vp, &last_vp, sizeof(vp)) != 0) {
                    vkCmdSetViewport(cmd, 0, 1, &vp);
                    last_vp = vp;
                    has_vp = true;
                }

                const VkRect2D sc = scale_scissor(b.state);
                if (!has_sc || std::memcmp(&sc, &last_sc, sizeof(sc)) != 0) {
                    vkCmdSetScissor(cmd, 0, 1, &sc);
                    last_sc = sc;
                    has_sc = true;
                }

                const bool uses_const_blend =
                    b.pipe_key.alpha_blend &&
                    ((b.pipe_key.blend_src == 10 && b.pipe_key.fix_src_mode >= 2) ||
                     (b.pipe_key.blend_dst == 10 && b.pipe_key.fix_dst_mode >= 2));
                if (uses_const_blend) {
                    const uint32_t fix_col = (b.pipe_key.blend_src == 10 && b.pipe_key.fix_src_mode == 2)
                                                 ? b.state.blend_fix_a : b.state.blend_fix_b;
                    const float bc[4] = {
                        (fix_col & 0xFFu) / 255.0f,
                        ((fix_col >> 8) & 0xFFu) / 255.0f,
                        ((fix_col >> 16) & 0xFFu) / 255.0f,
                        1.0f
                    };
                    if (!has_bc || std::memcmp(bc, last_bc, sizeof(bc)) != 0) {
                        vkCmdSetBlendConstants(cmd, bc);
                        std::memcpy(last_bc, bc, sizeof(bc));
                        has_bc = true;
                    }
                }

                const bool tex_changed =
                    !has_last_tex || b.tex_enabled != last_tex_en ||
                    (b.tex_enabled && (b.tex_rt_fbp != last_tex_rt_fbp ||
                                       (b.tex_rt_fbp != 0 && (b.tex_rt_sampler_cfg != last_tex_rt_cfg || b.tex_rt_self_snap != last_tex_snap)) ||
                                       (b.tex_rt_fbp == 0 && (b.tex_key != last_tex_key || (b.tex_ds != VK_NULL_HANDLE && b.tex_ds != last_ds)))));
                if (tex_changed) {
                    VkDescriptorSet ds = default_white_desc;
                    if (b.tex_enabled) {
                        if (b.tex_rt_fbp != 0) {
                            ds = get_gpu_rt_descriptor(cmd, b.tex_rt_fbp, b.tex_rt_sampler_cfg, b.tex_rt_self_snap);
                        } else if (b.tex_ds != VK_NULL_HANDLE) {
                            ds = b.tex_ds;
                        } else {
                            auto it = tex_cache.find(b.tex_key);
                            if (it != tex_cache.end()) {
                                ds = get_or_alloc_cached_tex_desc(it->second, b.tex_samp_idx);
                            }
                        }
                    }
                    if (ds != last_ds) {
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ge_pipe_layout, 0, 1, &ds, 0, nullptr);
                        last_ds = ds;
                    }
                    has_last_tex    = true;
                    last_tex_en     = b.tex_enabled;
                    last_tex_key    = b.tex_key;
                    last_tex_rt_fbp = b.tex_rt_fbp;
                    last_tex_rt_cfg = b.tex_rt_sampler_cfg;
                    last_tex_snap   = b.tex_rt_self_snap;
                }

                const bool can_discard_zero_alpha = batch_can_discard_zero_alpha(b);
                const bool uv_has_xform = b.tex_enabled &&
                    (b.uv_scale_x != 1.0f || b.uv_scale_y != 1.0f ||
                     b.uv_offset_x != 0.0f || b.uv_offset_y != 0.0f);

                GePushConstants pc{};
                std::memcpy(pc.mvp, b.mvp.data(), sizeof(pc.mvp));
                pc.alpha_func[0] = static_cast<int32_t>(
                    (b.state.alpha_func & 7u) |
                    (static_cast<uint32_t>(b.state.alpha_ref) << 8) |
                    (static_cast<uint32_t>(b.state.alpha_mask) << 16));
                pc.alpha_func[1] = (b.state.color_test ? 1 : 0) |
                                   (static_cast<int32_t>(b.state.color_func & 3u) << 1) |
                                   (b.tex_enabled ? 8 : 0) |
                                   (b.state.tex_tcc ? 16 : 0) |
                                   (b.state.tex_color_double ? 32 : 0) |
                                   (b.fix_a_premul ? 64 : 0) |
                                   (can_discard_zero_alpha ? 128 : 0) |
                                   ((b.tex_rt_sampler_cfg & 1u) ? 256 : 0) |
                                   ((b.tex_rt_sampler_cfg & 2u) ? 512 : 0) |
                                   ((b.tex_rt_fbp != 0u && !b.state.through_mode) ? 1024 : 0) |
                                   (b.state.alpha_test ? 2048 : 0) |
                                   ((static_cast<int32_t>(b.tex_func) & 7) << 12) |
                                   (b.fog_enable ? 32768 : 0) |
                                   (b.uv_projective ? 65536 : 0) |
                                   (uv_has_xform ? 131072 : 0);
                pc.alpha_func[2] = static_cast<int32_t>(b.state.color_ref & 0x00FFFFFFu);
                pc.alpha_func[3] = static_cast<int32_t>(b.state.color_mask & 0x00FFFFFFu);
                std::memcpy(pc.fog_vw_z, b.fog_vw_z.data(), sizeof(pc.fog_vw_z));
                pc.packed_colors[0] = (b.tex_enabled && b.tex_func == GeTexFunc::BLEND)
                                          ? (b.state.tex_env_color & 0x00FFFFFFu) : 0u;
                pc.packed_colors[1] = b.fix_a_premul
                                          ? (b.state.blend_fix_a & 0x00FFFFFFu) : 0u;
                pc.packed_colors[2] = b.fog_enable
                                          ? (b.state.fog_color & 0x00FFFFFFu) : 0u;
                pc.packed_colors[3] = 0u;
                pc.uv_scales[0] = b.tex_enabled ? b.uv_scale_x : 1.0f;
                pc.uv_scales[1] = b.tex_enabled ? b.uv_scale_y : 1.0f;
                pc.uv_scales[2] = b.tex_enabled ? b.uv_offset_x : 0.0f;
                pc.uv_scales[3] = b.tex_enabled ? b.uv_offset_y : 0.0f;
                if (!has_last_pc || std::memcmp(&pc, &last_pc, sizeof(pc)) != 0) {
                    vkCmdPushConstants(cmd, ge_pipe_layout,
                                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                       0, sizeof(GePushConstants), &pc);
                    last_pc = pc;
                    has_last_pc = true;
                }

                if (b.indexed) {
                    vkCmdDrawIndexed(cmd, b.vertex_count, 1, b.first_index, 0, 0);
                } else {
                    vkCmdDraw(cmd, b.vertex_count, 1, b.first_vertex, 0);
                }
            }

            vkCmdEndRenderPass(cmd);
            seg_start = seg_end;
        }
        ge_batches.clear();
        ge_vertices.clear();
        ge_indices.clear();
    }

    void present_internal(bool use_ge_target) {
        if (!initialized || cfg.headless) return;
        if (swapchain_dirty && !recreate_swapchain()) return;

        static const bool prof_enabled = []() noexcept {
            const char* env = std::getenv("SF_GFX_PROF");
            return env != nullptr && std::strcmp(env, "1") == 0;
        }();
        using Clock = std::chrono::steady_clock;
        struct GfxProf {
            uint64_t frames = 0;
            uint64_t fence_ns = 0;
            uint64_t acq_ns = 0;
            uint64_t tex_ns = 0;
            uint64_t rec_ns = 0;
            uint64_t sub_ns = 0;
            uint64_t pres_ns = 0;
            uint64_t batches = 0;
            uint64_t verts = 0;
            uint64_t tex_ups = 0;
            uint64_t tex_bytes = 0;
            Clock::time_point last_tp{};
        };
        static GfxProf prof{};
        const auto t0 = prof_enabled ? Clock::now() : Clock::time_point{};

        vkWaitForFences(device, 1, &in_flight_fences[cur_frame], VK_TRUE, UINT64_MAX);
        const auto t1 = prof_enabled ? Clock::now() : Clock::time_point{};
        flush_retired_textures(false);
        flush_retired_rts(false);
        if (!offscreen_rts.empty() && (total_frames & 63u) == 0u) {
            for (auto rit = offscreen_rts.begin(); rit != offscreen_rts.end(); ) {
                if (rit->second.last_used_frame + 180u < total_frames) {
                    retired_rts.push_back({rit->second, total_frames});
                    rit = offscreen_rts.erase(rit);
                } else {
                    ++rit;
                }
            }
        }

        uint32_t img_idx = 0;
        VkResult acq = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX,
                                             img_avail_sems[cur_frame], VK_NULL_HANDLE, &img_idx);
        const auto t2 = prof_enabled ? Clock::now() : Clock::time_point{};
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            recreate_swapchain();
            return;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) return;

        vkResetFences(device, 1, &in_flight_fences[cur_frame]);
        VkCommandBuffer cmd = cmd_bufs[cur_frame];
        vkResetCommandBuffer(cmd, 0);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);

        if (prof_enabled) {
            prof.tex_ups += pending_tex_uploads.size();
            prof.tex_bytes += pending_tex_bytes.size();
        }
        flush_pending_tex_uploads(cmd, cur_frame);
        const auto t3 = prof_enabled ? Clock::now() : Clock::time_point{};

        const uint64_t now_ns = SDL_GetTicksNS();
        bool frame_has_full_2d_menu = false;
        if (use_ge_target) {
            const bool frame_used_ge = ge_drew_this_frame && !ge_batches.empty();
            if (frame_used_ge) {
                no_ge_present_streak = 0;
                no_ge_wait_streak    = 0;
                if (mpeg_active_until_frame != 0u && now_ns >= mpeg_last_notify_ns + 80'000'000ULL) {
                    mpeg_active_until_frame = 0;
                    mpeg_active_until_ns    = 0;
                }
            }
            bool has_depth_3d = false;
            uint32_t verts_3d = 0;
            uint32_t persp_verts = 0;
            uint32_t persp_main_verts = 0;
            uint32_t persp_main_lb_verts = 0;
            size_t last_persp_idx = SIZE_MAX;
            if (frame_used_ge) {
                for (size_t bi = 0; bi < ge_batches.size(); ++bi) {
                    const auto& b = ge_batches[bi];
                    if (b.is_clear || b.is_rt_copy) continue;
                    if (!b.state.through_mode && b.vertex_count >= 3u) {
                        verts_3d += b.vertex_count;
                        // Perspective projection has non-zero w-row coefficients (m[3], m[7], m[11]);
                        // Bend Engine's 2D logos, Title ("PRESS THE START BUTTON"), and Menus are orthographic.
                        const bool is_persp = b.is_persp_3d;
                        if (is_persp) {
                            persp_verts += b.vertex_count;
                            if (b.rt_w == kPspWidth && b.rt_h == kPspHeight) {
                                persp_main_verts += b.vertex_count;
                                const bool sc_lb = (b.state.scissor_y >= 12 &&
                                                    (b.state.scissor_y + b.state.scissor_h) <= 260);
                                const bool vp_lb = (b.state.viewport_h > 0.0f &&
                                                    b.state.viewport_y >= 12.0f &&
                                                    (b.state.viewport_y + b.state.viewport_h) <= 260.0f);
                                if (sc_lb || vp_lb) {
                                    persp_main_lb_verts += b.vertex_count;
                                }
                                last_persp_idx = bi;
                            }
                        }
                        if (b.state.depth_test && b.state.depth_write) {
                            has_depth_3d = true;
                        }
                    }
                }
            }
            bool has_top_bar = false;
            bool has_bot_bar = false;
            bool has_pause_dim = false;
            bool has_menu_backdrop = false;
            bool has_hud_top_left = false;
            bool has_hud_bot_right = false;
            bool has_hud_top_right = false;
            uint32_t center_ui_quads = 0;
            uint32_t post_persp_2d_batches = 0;
            uint32_t post_persp_2d_verts = 0;
            if (frame_used_ge && persp_main_verts >= 64u) {
                for (size_t bi = 0; bi < ge_batches.size(); ++bi) {
                    const auto& b = ge_batches[bi];
                    if (b.rt_w != kPspWidth || b.rt_h != kPspHeight || b.is_rt_copy) continue;
                    if (b.is_clear) {
                        if (b.clear_color && b.state.scissor_w >= 440) {
                            const uint32_t cr = b.clear_color_abgr & 0xFFu;
                            const uint32_t cg = (b.clear_color_abgr >> 8) & 0xFFu;
                            const uint32_t cb = (b.clear_color_abgr >> 16) & 0xFFu;
                            if (std::max(cr, std::max(cg, cb)) <= 24u) {
                                const int32_t ey = b.state.scissor_y + b.state.scissor_h;
                                if (b.state.scissor_y <= 8 && ey >= 16 && ey <= 68) has_top_bar = true;
                                if (b.state.scissor_y >= 204 && b.state.scissor_y <= 256 && ey >= 264) has_bot_bar = true;
                            }
                        }
                        continue;
                    }
                    if (b.is_persp_3d) continue;
                    if (bi <= last_persp_idx && has_top_bar && has_bot_bar) continue;
                    if (bi > last_persp_idx) {
                        ++post_persp_2d_batches;
                        post_persp_2d_verts += b.vertex_count;
                    }
                    if (b.vertex_count >= 2u && b.vertex_count <= 1024u &&
                        (static_cast<size_t>(b.first_vertex) + b.vertex_count) <= ge_vertices.size()) {
                        uint32_t step = b.vertex_count;
                        if (b.pipe_key.topology == 2) {
                            if ((b.vertex_count % 6u) == 0u)      step = 6u;
                            else if ((b.vertex_count % 3u) == 0u) step = 3u;
                        } else if (b.pipe_key.topology == 1 && (b.vertex_count % 2u) == 0u) {
                            step = 2u;
                        }
                        for (uint32_t off = 0; off < b.vertex_count; off += step) {
                            float min_x = 1e6f, max_x = -1e6f, min_y = 1e6f, max_y = -1e6f;
                            uint32_t max_rgb = 0u;
                            uint32_t min_a = 255u, max_a = 0u;
                            bool valid_vtx = true;
                            for (uint32_t vi = 0; vi < step; ++vi) {
                                const auto& v = ge_vertices[b.first_vertex + off + vi];
                                float sx = v.x;
                                float sy = v.y;
                                if (!b.state.through_mode) {
                                    const float cx = b.mvp[0]*v.x + b.mvp[4]*v.y + b.mvp[8]*v.z  + b.mvp[12];
                                    const float cy = b.mvp[1]*v.x + b.mvp[5]*v.y + b.mvp[9]*v.z  + b.mvp[13];
                                    const float cw = b.mvp[3]*v.x + b.mvp[7]*v.y + b.mvp[11]*v.z + b.mvp[15];
                                    if (std::abs(cw) < 1e-5f) { valid_vtx = false; break; }
                                    sx = b.state.viewport_x + ((cx / cw) * 0.5f + 0.5f) * b.state.viewport_w;
                                    sy = b.state.viewport_y + ((cy / cw) * 0.5f + 0.5f) * b.state.viewport_h;
                                }
                                min_x = std::min(min_x, sx);
                                max_x = std::max(max_x, sx);
                                min_y = std::min(min_y, sy);
                                max_y = std::max(max_y, sy);
                                const uint32_t cr = v.color & 0xFFu;
                                const uint32_t cg = (v.color >> 8) & 0xFFu;
                                const uint32_t cb = (v.color >> 16) & 0xFFu;
                                const uint32_t ca = (v.color >> 24) & 0xFFu;
                                max_rgb = std::max(max_rgb, std::max(cr, std::max(cg, cb)));
                                min_a = std::min(min_a, ca);
                                max_a = std::max(max_a, ca);
                            }
                            if (!valid_vtx) continue;
                            const float qw = max_x - min_x;
                            const float qh = max_y - min_y;
                            if (qw >= 440.0f && max_rgb <= 32u && min_a >= 180u) {
                                if (min_y <= 8.0f && max_y >= 16.0f && max_y <= 68.0f) {
                                    has_top_bar = true;
                                }
                                if (min_y >= 204.0f && min_y <= 256.0f && max_y >= 264.0f) {
                                    has_bot_bar = true;
                                }
                            }
                            if (bi > last_persp_idx) {
                                if (!b.state.depth_write && b.pipe_key.alpha_blend &&
                                    qw >= 360.0f && qh >= 180.0f &&
                                    max_rgb <= 96u && min_a >= 28u && max_a <= 235u) {
                                    has_pause_dim = true;
                                }
                                if (!b.state.depth_write && qw >= 300.0f && qh >= 160.0f && max_a >= 120u) {
                                    has_menu_backdrop = true;
                                }
                                if (qw >= 4.0f && qw <= 200.0f && qh >= 4.0f && qh <= 96.0f && max_a >= 100u) {
                                    if (max_x <= 185.0f && max_y <= 92.0f) {
                                        has_hud_top_left = true;
                                    }
                                    if (min_x >= 295.0f && min_y >= 180.0f) {
                                        has_hud_bot_right = true;
                                    }
                                    if (min_x >= 310.0f && max_y <= 92.0f) {
                                        has_hud_top_right = true;
                                    }
                                }
                                if (qw >= 18.0f && qw <= 260.0f && qh >= 16.0f && qh <= 180.0f &&
                                    max_a >= 100u && min_x >= 60.0f && max_x <= 420.0f &&
                                    min_y >= 16.0f && max_y <= 256.0f) {
                                    ++center_ui_quads;
                                }
                            }
                        }
                    }
                }
            }
            last_frame_used_ge       = frame_used_ge;
            last_frame_has_depth_3d  = has_depth_3d;
            last_frame_3d_verts      = verts_3d;
            last_frame_persp_verts   = persp_verts;
            const bool scissored_lb  = (persp_main_verts >= 64u) && (persp_main_lb_verts * 10u >= persp_main_verts * 7u);
            last_frame_letterbox     = (persp_main_verts >= 64u) && (scissored_lb || (has_top_bar && has_bot_bar));
            const bool aiming_or_scoped = (persp_main_verts >= 64u) && !last_frame_letterbox &&
                !guest_cinematic_active && !pause_menu_active && (guest_zoomed_aim || mouse_rmb_down);
            last_frame_pause_overlay = (persp_main_verts >= 64u) && !last_frame_letterbox && !aiming_or_scoped &&
                has_pause_dim && (post_persp_2d_batches >= 6u) && (post_persp_2d_verts >= 48u);
            const int hud_corners =
                (has_hud_top_left ? 1 : 0) + (has_hud_bot_right ? 1 : 0) + (has_hud_top_right ? 1 : 0);
            const bool has_gameplay_hud =
                (persp_main_verts >= 64u) && !last_frame_letterbox &&
                !has_pause_dim && !last_frame_pause_overlay && (hud_corners >= 2);
            const bool has_any_hud_corner =
                (persp_main_verts >= 64u) && !last_frame_letterbox &&
                !has_pause_dim && !last_frame_pause_overlay && (hud_corners >= 1);
            if (!last_frame_hud_active) {
                if (has_gameplay_hud) {
                    if (hud_confirm_frames < 255u) ++hud_confirm_frames;
                    hud_absent_frames     = 0;
                    last_frame_hud_active = (hud_confirm_frames >= 3u);
                } else {
                    hud_confirm_frames = 0;
                }
            } else {
                if (has_any_hud_corner || aiming_or_scoped) {
                    hud_absent_frames = 0;
                } else if (last_frame_letterbox || ++hud_absent_frames >= 8u) {
                    last_frame_hud_active = false;
                    hud_confirm_frames    = 0;
                    hud_absent_frames     = 0;
                }
            }
            frame_has_full_2d_menu = has_menu_backdrop && (post_persp_2d_batches >= 8u) &&
                (post_persp_2d_verts >= 64u) && !aiming_or_scoped && !has_gameplay_hud;
            const bool has_modal_ui = (persp_main_verts >= 64u) && !last_frame_letterbox &&
                !guest_cinematic_active && !pause_menu_active && !last_frame_pause_overlay &&
                !aiming_or_scoped && (hud_corners == 0) && (center_ui_quads >= 6u);
            if (hud_corners >= 1 || aiming_or_scoped || last_frame_letterbox ||
                guest_cinematic_active || pause_menu_active || last_frame_pause_overlay) {
                last_frame_modal_ui    = false;
                modal_ui_confirm_frames = 0;
                modal_ui_absent_frames  = 0;
            } else if (!last_frame_modal_ui) {
                if (has_modal_ui) {
                    if (modal_ui_confirm_frames < 255u) ++modal_ui_confirm_frames;
                    modal_ui_absent_frames = 0;
                    last_frame_modal_ui = (modal_ui_confirm_frames >= 2u);
                } else {
                    modal_ui_confirm_frames = 0;
                }
            } else {
                if (has_modal_ui) {
                    modal_ui_absent_frames = 0;
                } else if (++modal_ui_absent_frames >= 2u) {
                    last_frame_modal_ui    = false;
                    modal_ui_confirm_frames = 0;
                    modal_ui_absent_frames  = 0;
                }
            }
            if (prof_enabled) {
                prof.batches += ge_batches.size();
                prof.verts += ge_vertices.size();
            }
            record_ge_batches(cmd, cur_frame);
        } else {
            last_frame_used_ge          = false;
            last_frame_has_depth_3d     = false;
            last_frame_3d_verts         = 0;
            last_frame_persp_verts      = 0;
            last_frame_letterbox        = false;
            last_frame_hud_active       = false;
            hud_confirm_frames          = 0;
            hud_absent_frames           = 0;
            last_frame_pause_overlay    = false;
            last_frame_modal_ui         = false;
            modal_ui_confirm_frames     = 0;
            modal_ui_absent_frames      = 0;
            if (cpu_fb_dirty) {
                transition_image_layout(cmd, cpu_fb_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy reg{};
                reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                reg.imageSubresource.layerCount = 1;
                reg.imageExtent = {kPspWidth, kPspHeight, 1};
                vkCmdCopyBufferToImage(cmd, cpu_fb_staging, cpu_fb_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
                transition_image_layout(cmd, cpu_fb_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                cpu_fb_dirty = false;
            }
        }
        const bool mpeg_now = is_mpeg_active_now(now_ns);
        if (!last_frame_used_ge || last_frame_persp_verts < 64u || last_frame_letterbox ||
            !guest_sampling_analog || !guest_ctrl_ready || mpeg_now) {
            pause_menu_active          = false;
            pause_saw_overlay          = false;
            pause_overlay_clear_frames = 0;
        } else {
            if (guest_ui == GuestUi::GAMEPLAY) {
                // The guest has no menu open: a dark fade (death) is not a pause overlay, and Start pressed while the
                // guest ignores it must not leave the controls in the menu layout.
                last_frame_pause_overlay = false;
                last_frame_modal_ui      = false;
                frame_has_full_2d_menu   = false;
                if (pause_menu_active && !pause_saw_overlay && ++pause_overlay_clear_frames >= 30u) {
                    pause_saw_overlay = true;
                }
            } else if (guest_ui >= GuestUi::DIALOG && pause_menu_active) {
                pause_saw_overlay = true;
            }
            if (last_frame_pause_overlay || (pause_menu_active && (frame_has_full_2d_menu || guest_ui >= GuestUi::DIALOG))) {
                if (last_frame_pause_overlay) pause_saw_overlay = true;
                pause_overlay_clear_frames = 0;
            } else if (pause_menu_active && pause_saw_overlay) {
                if (++pause_overlay_clear_frames >= 2u) {
                    pause_menu_active          = false;
                    pause_saw_overlay          = false;
                    pause_overlay_clear_frames = 0;
                    esc_consumed_capture       = false;
                    user_unlocked_mouse        = false;
                    pending_pause_start_ns     = 0;
                }
            } else if (!(pause_menu_active && guest_ui == GuestUi::GAMEPLAY)) {
                pause_overlay_clear_frames = 0;
            }
        }
        if (last_frame_persp_verts >= 64u && !mpeg_now && !last_frame_letterbox &&
            !guest_cinematic_active && guest_sampling_analog && guest_ctrl_ready) {
            title_passed = true;
        }
        const auto t4 = prof_enabled ? Clock::now() : Clock::time_point{};

        // Blit to swapchain preserving 480:272 aspect ratio
        VkClearValue clear_val{{{0.0f, 0.0f, 0.0f, 1.0f}}};
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = swap_render_pass;
        rpbi.framebuffer = swap_fbs[img_idx];
        rpbi.renderArea = {{0, 0}, swapchain_ext};
        rpbi.clearValueCount = 1;
        rpbi.pClearValues = &clear_val;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blit_pipeline);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(swapchain_ext.width), static_cast<float>(swapchain_ext.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, swapchain_ext};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);

        VkDescriptorSet src_ds = use_ge_target ? ge_color_desc : cpu_fb_desc;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blit_pipe_layout, 0, 1, &src_ds, 0, nullptr);

        const float win_aspect = static_cast<float>(swapchain_ext.width) / static_cast<float>(swapchain_ext.height);
        constexpr float psp_aspect = static_cast<float>(kPspWidth) / static_cast<float>(kPspHeight);
        BlitPushConstants bpc{{0.0f, 0.0f, 1.0f, 1.0f}};
        if (win_aspect > psp_aspect) {
            bpc.dst_rect[2] = psp_aspect / win_aspect;
        } else {
            bpc.dst_rect[3] = win_aspect / psp_aspect;
        }
        vkCmdPushConstants(cmd, blit_pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDraw(cmd, 6, 1, 0, 0);

        vkCmdEndRenderPass(cmd);
        const bool shot = shot_interval() != 0u && (total_frames % shot_interval()) == 0u &&
                          record_shot(cmd, swap_images[img_idx]);
        vkEndCommandBuffer(cmd);

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail_sems[cur_frame];
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &render_done_sems[cur_frame];
        const auto t5 = prof_enabled ? Clock::now() : Clock::time_point{};
        vkQueueSubmit(gfx_queue, 1, &si, in_flight_fences[cur_frame]);
        const auto t6 = prof_enabled ? Clock::now() : Clock::time_point{};
        if (shot) write_shot(static_cast<uint32_t>(total_frames));

        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_done_sems[cur_frame];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &img_idx;
        VkResult pres = vkQueuePresentKHR(present_queue, &pi);
        const auto t7 = prof_enabled ? Clock::now() : Clock::time_point{};
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            swapchain_dirty = true;
        }

        if (prof_enabled) {
            ++prof.frames;
            prof.fence_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            prof.acq_ns   += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
            prof.tex_ns   += std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count();
            prof.rec_ns   += std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3).count();
            prof.sub_ns   += std::chrono::duration_cast<std::chrono::nanoseconds>(t6 - t5).count();
            prof.pres_ns  += std::chrono::duration_cast<std::chrono::nanoseconds>(t7 - t6).count();
            if (prof.last_tp.time_since_epoch().count() == 0) {
                prof.last_tp = t7;
            } else {
                const double dt_s = std::chrono::duration<double>(t7 - prof.last_tp).count();
                if (dt_s >= 1.0) {
                    const double inv_f = prof.frames ? (1.0 / (prof.frames * 1e6)) : 0.0;
                    std::fprintf(stderr,
                                 "[GFX_PROF] res=%ux%u fps=%.1f (n=%llu) fence=%.2fms acq=%.2fms tex=%.2fms rec=%.2fms sub=%.2fms pres=%.2fms batches=%.1f/f verts=%.0f/f texup=%.1f/f(%.1fKB/f)\n",
                                 ge_render_w, ge_render_h,
                                 prof.frames / dt_s,
                                 static_cast<unsigned long long>(prof.frames),
                                 prof.fence_ns * inv_f, prof.acq_ns * inv_f, prof.tex_ns * inv_f,
                                 prof.rec_ns * inv_f, prof.sub_ns * inv_f, prof.pres_ns * inv_f,
                                 prof.frames ? (static_cast<double>(prof.batches) / prof.frames) : 0.0,
                                 prof.frames ? (static_cast<double>(prof.verts) / prof.frames) : 0.0,
                                 prof.frames ? (static_cast<double>(prof.tex_ups) / prof.frames) : 0.0,
                                 prof.frames ? (static_cast<double>(prof.tex_bytes) / (1024.0 * prof.frames)) : 0.0);
                    prof = GfxProf{};
                    prof.last_tp = t7;
                }
            }
        }

        cur_frame = (cur_frame + 1) % kMaxFramesInFlight;
        ++total_frames;
        ge_drew_this_frame = false;

        // Lightweight throttled 1s window-title FPS/mode display when SF_SHOW_STATUS_HUD=1
        if (window != nullptr) {
            const auto now_hud = Clock::now();
            if (hud_last_tp.time_since_epoch().count() == 0) {
                hud_last_tp = now_hud;
                hud_last_frames = total_frames;
            } else {
                const double dt_s = std::chrono::duration<double>(now_hud - hud_last_tp).count();
                if (dt_s >= 1.0) {
                    const char* hud_env = std::getenv("SF_SHOW_STATUS_HUD");
                    if (hud_env != nullptr && std::strcmp(hud_env, "1") == 0) {
                        const double fps = static_cast<double>(total_frames - hud_last_frames) / dt_s;
                        const char* unl_env = std::getenv("SF_UNLOCK_FPS");
                        const bool unlocked = (unl_env != nullptr && std::strcmp(unl_env, "1") == 0);
                        const uint32_t scale = std::max(1u, ge_render_w / kPspWidth);
                        char title_buf[160];
                        std::snprintf(title_buf, sizeof(title_buf),
                                      "Syphon Filter: Dark Mirror | %.1f FPS | %ux%u (%ux) | %s | %s",
                                      fps, ge_render_w, ge_render_h, scale,
                                      unlocked ? "Unlocked" : "59.94Hz",
                                      cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD ? "MODERN" : "PSP");
                        SDL_SetWindowTitle(window, title_buf);
                    }
                    hud_last_tp = now_hud;
                    hud_last_frames = total_frames;
                }
            }
        }
    }

    static float clamp_sensitivity(float s) noexcept {
        if (!std::isfinite(s)) return 1.0f;
        return std::clamp(s, 0.05f, 10.0f);
    }

    static float clamp_deadzone(float dz) noexcept {
        if (!std::isfinite(dz)) return 0.15f;
        return std::clamp(dz, 0.0f, 0.90f);
    }

    void reset_visor_state() noexcept {
        visor_was_held             = false;
        visor_wheel_opened         = false;
        visor_active_wheel_btn     = 0;
        visor_vec_x                = 0.0f;
        visor_vec_y                = 0.0f;
        visor_dir_snap             = 0;
        visor_select_buttons       = 0;
        visor_held_since_ns        = 0;
        visor_commit_buttons       = 0;
        visor_commit_polls_left    = 0;
        visor_commit_until_ns      = 0;
    }

    void clear_cutscene_skip_pulse() noexcept {
        cutscene_skip_pulse_until_ns = 0;
        cutscene_skip_hard_until_ns  = 0;
        cutscene_skip_polls_left     = 0;
        cutscene_skip_active_mask    = 0;
        cutscene_skip_pulse_btns     = 0;
    }

    void clear_mouse_wheel_latches() noexcept {
        wheel_up_pending           = false;
        wheel_down_pending         = false;
        wheel_up_until_ns          = 0;
        wheel_down_until_ns        = 0;
        mouse_lmb_pending          = false;
        mouse_rmb_pending          = false;
        mouse_lmb_until_ns         = 0;
        mouse_rmb_until_ns         = 0;
    }

    void reset_mouse_look_state() noexcept {
        direct_look_dx             = 0.0f;
        direct_look_dy             = 0.0f;
        direct_look_active         = false;
        direct_stick_x             = 0.0f;
        direct_stick_y             = 0.0f;
        mouse_aim_x                = {};
        mouse_aim_y                = {};
        raw_mouse_dx               = 0.0f;
        raw_mouse_dy               = 0.0f;
        mouse_face_look_btns       = 0;
        analog_look_vx             = 0.0f;
        analog_look_vy             = 0.0f;
        analog_look_ax             = 128;
        analog_look_ay             = 128;
        aim_dt_ema                 = 1.0f / 30.0f;
        last_analog_motion_ns      = 0;
        gamepad_pwm_x              = 0.0f;
        gamepad_pwm_y              = 0.0f;
        gamepad_pwm_idle_x         = true;
        gamepad_pwm_idle_y         = true;
        last_aim_step_ns           = 0;
        modal_mouse_accum_x        = 0.0f;
        modal_mouse_accum_y        = 0.0f;
        modal_mouse_pulse_btn      = 0;
        modal_mouse_pulse_until_ns = 0;
        modal_mouse_cooldown_until_ns = 0;
        clear_mouse_wheel_latches();
        mouse_lmb_down             = false;
        mouse_rmb_down             = false;
        suppress_lmb_until_release = false;
        suppress_rmb_until_release = false;
        reset_visor_state();
    }

    bool is_mpeg_active_now(uint64_t now_ns) const noexcept {
        return (mpeg_active_until_frame != 0u && total_frames <= mpeg_active_until_frame &&
                now_ns < mpeg_active_until_ns);
    }

    void clear_cpu_fb_black() noexcept {
        if (cpu_fb_mapped != nullptr) {
            std::fill_n(static_cast<uint32_t*>(cpu_fb_mapped),
                        static_cast<size_t>(kPspWidth) * kPspHeight, 0xFF000000u);
            cpu_fb_dirty = true;
        }
    }

    SceneMode current_scene_mode() const noexcept {
        const bool mpeg_now = is_mpeg_active_now(SDL_GetTicksNS());
        const bool in_3d_cinematic = guest_cinematic_active && (last_frame_persp_verts >= 64u);
        if (last_frame_used_ge && !mpeg_now && guest_ui >= GuestUi::DIALOG) {
            return SceneMode::MENU_UI; // keypad, Yes/No box, pause menu
        }
        if (!last_frame_used_ge || mpeg_now || last_frame_letterbox || in_3d_cinematic) {
            return SceneMode::CUTSCENE;
        }
        if (last_frame_persp_verts < 64u) {
            return title_passed ? SceneMode::MENU_UI : SceneMode::TITLE_START;
        }
        if (pause_menu_active || last_frame_pause_overlay) {
            return SceneMode::MENU_UI;
        }
        if (!guest_sampling_analog || !guest_ctrl_ready) {
            return SceneMode::CUTSCENE;
        }
        if (guest_ui == GuestUi::NO_SCREEN) {
            return SceneMode::MENU_UI; // 3D front-end screen (loadout)
        }
        return SceneMode::IN_GAME_TPS;
    }

    // --- Button prompts: which key, mouse or gamepad picture stands in for a PSP button right now ---
    PromptPictures prompt_pictures;
    TextureMods    texture_mods;
    bool           prompt_gamepad  = false; // last device the player really used
    float          prompt_mouse_px = 0.0f;  // mouse travel since the gamepad was last used

    [[nodiscard]] bool prompt_uses_gamepad() const noexcept {
        static const char* const s_force = std::getenv("SF_PROMPTS"); // tests: "gamepad" or "keyboard"
        return s_force ? std::strcmp(s_force, "gamepad") == 0 : (prompt_gamepad && gamepad != nullptr);
    }

    void note_prompt_device(const SDL_Event& ev) noexcept {
        switch (ev.type) {
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_WHEEL:
                prompt_gamepad = false;
                break;
            case SDL_EVENT_MOUSE_MOTION: // a nudged desk must not flip the pictures
                if (prompt_gamepad) {
                    prompt_mouse_px += std::abs(ev.motion.xrel) + std::abs(ev.motion.yrel);
                    if (prompt_mouse_px > 60.0f) prompt_gamepad = false;
                }
                break;
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
                prompt_gamepad  = true;
                prompt_mouse_px = 0.0f;
                break;
            case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                if (std::abs(static_cast<int>(ev.gaxis.value)) > 16000) {
                    prompt_gamepad  = true;
                    prompt_mouse_px = 0.0f;
                }
                break;
            case SDL_EVENT_GAMEPAD_REMOVED:
                prompt_gamepad = false;
                break;
            default: break;
        }
    }

    [[nodiscard]] static std::string prompt_key_name(SDL_Scancode sc) {
        switch (sc) {
            case SDL_SCANCODE_SPACE:     return "key_space";
            case SDL_SCANCODE_RETURN:
            case SDL_SCANCODE_KP_ENTER:  return "key_enter";
            case SDL_SCANCODE_ESCAPE:    return "key_esc";
            case SDL_SCANCODE_TAB:       return "key_tab";
            case SDL_SCANCODE_LSHIFT:
            case SDL_SCANCODE_RSHIFT:    return "key_shift";
            case SDL_SCANCODE_LCTRL:
            case SDL_SCANCODE_RCTRL:     return "key_ctrl";
            case SDL_SCANCODE_LALT:
            case SDL_SCANCODE_RALT:      return "key_alt";
            case SDL_SCANCODE_LGUI:
            case SDL_SCANCODE_RGUI:      return "key_win";
            case SDL_SCANCODE_BACKSPACE: return "key_backspace";
            default: break;
        }
        // The letter printed on the key depends on the keyboard layout.
        const SDL_Keycode code = SDL_GetKeyFromScancode(sc, SDL_KMOD_NONE, false);
        if ((code >= 'a' && code <= 'z') || (code >= '0' && code <= '9')) return std::string("key_") + static_cast<char>(code);
        if (code > 0x20u && code < 0x250u) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "key_u%04x", static_cast<unsigned>(code));
            return buf;
        }
        return "key_" + to_lower_ascii_copy(SDL_GetScancodeName(sc)); // F1, Home, PageUp, Up ...
    }

    [[nodiscard]] std::string prompt_pad_name(SDL_GamepadButton btn) const {
        switch (SDL_GetGamepadButtonLabel(gamepad, btn)) { // printed label: Xbox, PlayStation or Nintendo order
            case SDL_GAMEPAD_BUTTON_LABEL_A:        return "pad_a";
            case SDL_GAMEPAD_BUTTON_LABEL_B:        return "pad_b";
            case SDL_GAMEPAD_BUTTON_LABEL_X:        return "pad_x";
            case SDL_GAMEPAD_BUTTON_LABEL_Y:        return "pad_y";
            case SDL_GAMEPAD_BUTTON_LABEL_CROSS:    return "pad_cross";
            case SDL_GAMEPAD_BUTTON_LABEL_CIRCLE:   return "pad_circle";
            case SDL_GAMEPAD_BUTTON_LABEL_SQUARE:   return "pad_square";
            case SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE: return "pad_triangle";
            default: break;
        }
        const bool ps = prompt_pad_is_playstation();
        switch (btn) {
            case SDL_GAMEPAD_BUTTON_SOUTH:          return "pad_a";
            case SDL_GAMEPAD_BUTTON_EAST:           return "pad_b";
            case SDL_GAMEPAD_BUTTON_WEST:           return "pad_x";
            case SDL_GAMEPAD_BUTTON_NORTH:          return "pad_y";
            case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER:  return ps ? "pad_l1" : "pad_lb";
            case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: return ps ? "pad_r1" : "pad_rb";
            case SDL_GAMEPAD_BUTTON_LEFT_STICK:     return "pad_l3";
            case SDL_GAMEPAD_BUTTON_RIGHT_STICK:    return "pad_r3";
            case SDL_GAMEPAD_BUTTON_START:          return "pad_start";
            case SDL_GAMEPAD_BUTTON_BACK:           return "pad_back";
            default:                                return {}; // D-pad: the game's own picture already fits
        }
    }

    [[nodiscard]] bool prompt_pad_is_playstation() const noexcept {
        const SDL_GamepadType t = SDL_GetGamepadType(gamepad);
        return t == SDL_GAMEPAD_TYPE_PS3 || t == SDL_GAMEPAD_TYPE_PS4 || t == SDL_GAMEPAD_TYPE_PS5;
    }

    [[nodiscard]] std::string prompt_action_name(BindAction act, bool pad) const {
        const auto& pair = cfg.bindings[static_cast<size_t>(act)];
        if (pad) {
            if (pair.gp.kind == GpBindKind::BUTTON) return prompt_pad_name(static_cast<SDL_GamepadButton>(pair.gp.code));
            if (pair.gp.kind == GpBindKind::AXIS_POS) {
                const bool ps = prompt_pad_is_playstation();
                if (pair.gp.code == SDL_GAMEPAD_AXIS_LEFT_TRIGGER)  return ps ? "pad_l2" : "pad_lt";
                if (pair.gp.code == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) return ps ? "pad_r2" : "pad_rt";
            }
            return {};
        }
        switch (pair.kbm.kind) {
            case KbmBindKind::KEY: return prompt_key_name(static_cast<SDL_Scancode>(pair.kbm.code));
            case KbmBindKind::MOUSE_BUTTON:
                return pair.kbm.code == SDL_BUTTON_LEFT ? "mouse_left" : pair.kbm.code == SDL_BUTTON_RIGHT ? "mouse_right"
                     : pair.kbm.code == SDL_BUTTON_MIDDLE ? "mouse_middle" : pair.kbm.code == SDL_BUTTON_X1 ? "mouse_x1" : "mouse_x2";
            case KbmBindKind::MOUSE_WHEEL:
                return pair.kbm.code == 2u ? "mouse_wheel_up" : pair.kbm.code == 3u ? "mouse_wheel_down" : "mouse_wheel";
            default: return {};
        }
    }

    /// Mirrors update_input(): the picture must name the input that reaches the guest as this PSP button in this scene.
    /// Empty = keep the game's own picture.
    [[nodiscard]] std::string prompt_picture_name(PromptIcon icon) const {
        const bool pad = prompt_uses_gamepad();
        auto key = [&](SDL_Scancode sc, SDL_GamepadButton btn) { return pad ? prompt_pad_name(btn) : prompt_key_name(sc); };
        auto act = [&](BindAction a) { return prompt_action_name(a, pad); };
        auto arrows = [&](const char* name) { return pad ? std::string() : std::string(name); };
        const bool psp_layout = (cfg.control_profile == ControlProfile::PSP_ORIGINAL);
        const SceneMode scene = current_scene_mode();

        if (!psp_layout && scene == SceneMode::IN_GAME_TPS && visor_wheel_opened) { // weapon / gear wheel: pick by direction
            switch (icon) {
                case PromptIcon::TRIANGLE: return pad ? "pad_ls_up"    : act(BindAction::MOVE_UP);
                case PromptIcon::CROSS:    return pad ? "pad_ls_down"  : act(BindAction::MOVE_DOWN);
                case PromptIcon::SQUARE:   return pad ? "pad_ls_left"  : act(BindAction::MOVE_LEFT);
                case PromptIcon::CIRCLE:   return pad ? "pad_ls_right" : act(BindAction::MOVE_RIGHT);
                default: break;
            }
        }
        if (!psp_layout && scene == SceneMode::IN_GAME_TPS && !last_frame_modal_ui) {
            const bool zoom_wheel = !pad && (guest_zoomed_aim || mouse_rmb_down);
            switch (icon) {
                case PromptIcon::UP:       return zoom_wheel ? "mouse_wheel_up"   : act(BindAction::INTERACT);
                case PromptIcon::DOWN:     return zoom_wheel ? "mouse_wheel_down" : act(BindAction::CROUCH);
                case PromptIcon::UP_DOWN:  return arrows(zoom_wheel ? "mouse_wheel" : "arrows_updown");
                case PromptIcon::LEFT:     return act(BindAction::VISOR);
                case PromptIcon::RIGHT:    return act(BindAction::WEAPON_CYCLE);
                case PromptIcon::LEFT_RIGHT: return arrows("arrows_leftright");
                case PromptIcon::DPAD:     return arrows("arrows");
                case PromptIcon::LTRIGGER: return act(BindAction::AIM);
                case PromptIcon::RTRIGGER: return act(BindAction::FIRE);
                case PromptIcon::SELECT:   return act(BindAction::MAP_OBJECTIVES);
                case PromptIcon::START:    return act(BindAction::PAUSE);
                case PromptIcon::CROSS:    return pad ? std::string() : prompt_key_name(SDL_SCANCODE_RETURN);
                default:                   return {}; // Triangle, Circle and Square only turn the camera here
            }
        }
        switch (icon) { // menus, dialogs, cutscenes
            case PromptIcon::CROSS:
                return psp_layout ? key(SDL_SCANCODE_RETURN, SDL_GAMEPAD_BUTTON_SOUTH) : act(BindAction::MENU_CONFIRM);
            case PromptIcon::CIRCLE:   return key(SDL_SCANCODE_BACKSPACE, SDL_GAMEPAD_BUTTON_EAST);
            case PromptIcon::SQUARE:   return key(psp_layout ? SDL_SCANCODE_A : SDL_SCANCODE_F, SDL_GAMEPAD_BUTTON_WEST);
            case PromptIcon::TRIANGLE: return key(psp_layout ? SDL_SCANCODE_S : SDL_SCANCODE_ESCAPE, SDL_GAMEPAD_BUTTON_NORTH);
            case PromptIcon::LTRIGGER: return key(SDL_SCANCODE_Q, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
            case PromptIcon::RTRIGGER: return key(SDL_SCANCODE_E, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
            case PromptIcon::SELECT:
                return psp_layout ? key(SDL_SCANCODE_TAB, SDL_GAMEPAD_BUTTON_BACK) : act(BindAction::MAP_OBJECTIVES);
            case PromptIcon::START:    return key(psp_layout ? SDL_SCANCODE_SPACE : SDL_SCANCODE_RETURN, SDL_GAMEPAD_BUTTON_START);
            case PromptIcon::DPAD:     return arrows("arrows");
            case PromptIcon::LEFT_RIGHT: return arrows("arrows_leftright");
            case PromptIcon::UP_DOWN:  return arrows("arrows_updown");
            case PromptIcon::UP:       return arrows("key_up");
            case PromptIcon::DOWN:     return arrows("key_down");
            case PromptIcon::LEFT:     return arrows("key_left");
            case PromptIcon::RIGHT:    return arrows("key_right");
            default:                   return {};
        }
    }

    [[nodiscard]] const PromptPictures::Picture* prompt_picture(uint8_t prompt) {
        const std::string name = prompt_picture_name(prompt_icon(prompt));
        if (name.empty()) return nullptr;
        const PromptPictures::Picture& pic = prompt_pictures.get(prompt, name, (ge_render_h + kPspHeight - 1u) / kPspHeight);
        return pic.rgba.empty() ? nullptr : &pic;
    }

    // SF_DEBUG_SHOTS=N: with SF_DEBUG_DIR, every Nth presented frame is written to that folder as raw BGRA.
    [[nodiscard]] static uint32_t shot_interval() noexcept {
        static const uint32_t s_interval = []() noexcept -> uint32_t {
            const char* env = std::getenv("SF_DEBUG_SHOTS");
            return (env != nullptr && std::getenv("SF_DEBUG_DIR") != nullptr)
                       ? static_cast<uint32_t>(std::strtoul(env, nullptr, 10)) : 0u;
        }();
        return s_interval;
    }

    VkBuffer       shot_buf = VK_NULL_HANDLE;
    VkDeviceMemory shot_mem = VK_NULL_HANDLE;
    VkDeviceSize   shot_cap = 0;

    bool record_shot(VkCommandBuffer cmd, VkImage image) {
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(swapchain_ext.width) * swapchain_ext.height * 4u;
        if (shot_cap < bytes) {
            if (shot_buf) vkDestroyBuffer(device, shot_buf, nullptr);
            if (shot_mem) vkFreeMemory(device, shot_mem, nullptr);
            shot_buf = VK_NULL_HANDLE;
            shot_mem = VK_NULL_HANDLE;
            shot_cap = 0;
            if (!create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               shot_buf, shot_mem)) return false;
            shot_cap = bytes;
        }
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {swapchain_ext.width, swapchain_ext.height, 1};
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shot_buf, 1, &reg);
        std::swap(b.oldLayout, b.newLayout);
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = 0;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
        return true;
    }

    void write_shot(uint32_t frame) {
        vkQueueWaitIdle(gfx_queue);
        void* px = nullptr;
        if (vkMapMemory(device, shot_mem, 0, VK_WHOLE_SIZE, 0, &px) != VK_SUCCESS) return;
        const std::string path = std::string(std::getenv("SF_DEBUG_DIR")) + "/shot_" + std::to_string(frame) + "_" +
            std::to_string(swapchain_ext.width) + "x" + std::to_string(swapchain_ext.height) + ".bgra";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(px, 4, static_cast<size_t>(swapchain_ext.width) * swapchain_ext.height, f);
            std::fclose(f);
        }
        vkUnmapMemory(device, shot_mem);
    }

    // SF_BACKGROUND=1: unattended test runs keep the window out of sight, unfocused and off the taskbar.
    [[nodiscard]] static bool background_run() noexcept {
        static const bool s_background = []() noexcept {
            const char* env = std::getenv("SF_BACKGROUND");
            return env != nullptr && std::strcmp(env, "1") == 0;
        }();
        return s_background;
    }

    void show_window() noexcept {
        if (background_run()) {
            SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
            // Keep one corner pixel on the desktop: a fully off-screen window is never composed or captured.
            int w = 0, h = 0;
            SDL_GetWindowSize(window, &w, &h);
            SDL_SetWindowPosition(window, 1 - w, 1 - h);
            SDL_ShowWindow(window);
        } else {
            SDL_ShowWindow(window);
            SDL_RaiseWindow(window);
        }
        SDL_SyncWindow(window);
    }

    void set_relative_mouse_mode(bool enabled) noexcept {
        // Unattended debug runs must never raise the window or grab the desktop mouse.
        static const bool s_unattended = std::getenv("SF_DEBUG_DIR") != nullptr;
        if ((s_unattended || background_run()) && enabled) return;
        if (!window || cfg.headless) {
            relative_mouse_mode = false;
            return;
        }
        const bool actual_rel = SDL_GetWindowRelativeMouseMode(window);
        if (relative_mouse_mode != enabled || actual_rel != enabled) {
            if (enabled) {
                SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SYSTEM_SCALE, "0");
                SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SPEED_SCALE, "1.0");
                SDL_RaiseWindow(window);
                SDL_HideCursor();
            }
            SDL_SetWindowMouseGrab(window, enabled);
            SDL_SetWindowRelativeMouseMode(window, enabled);
            if (enabled) {
                SDL_SyncWindow(window);
                SDL_HideCursor();
            } else {
                SDL_ShowCursor();
            }
            relative_mouse_mode = SDL_GetWindowRelativeMouseMode(window);
            // Discard any cursor-warp delta generated during mode transition.
            SDL_GetRelativeMouseState(nullptr, nullptr);
            if (!relative_mouse_mode) {
                reset_mouse_look_state();
            } else {
                mouse_aim_x           = {};
                mouse_aim_y           = {};
                raw_mouse_dx          = 0.0f;
                raw_mouse_dy          = 0.0f;
                analog_look_vx           = 0.0f;
                analog_look_vy           = 0.0f;
                analog_look_ax           = 128;
                analog_look_ay           = 128;
                last_analog_motion_ns    = 0;
                gamepad_pwm_x         = 0.0f;
                gamepad_pwm_y         = 0.0f;
                gamepad_pwm_idle_x    = true;
                gamepad_pwm_idle_y    = true;
                last_aim_step_ns      = 0;
                reset_visor_state();
            }
        }
    }

    void set_fullscreen_impl(bool enabled) noexcept {
        cfg.fullscreen = enabled;
        if (!window || cfg.headless) return;
        SDL_SetWindowFullscreen(window, enabled);
        SDL_SyncWindow(window);
        SDL_RaiseWindow(window);
        swapchain_dirty = true;
        SDL_GetRelativeMouseState(nullptr, nullptr);
        raw_mouse_dx = 0.0f;
        raw_mouse_dy = 0.0f;
        if (relative_mouse_mode) {
            set_relative_mouse_mode(true);
        }
    }

    void open_first_gamepad() {
        if (gamepad) {
            if (SDL_GamepadConnected(gamepad)) return;
            close_gamepad();
        }
        int count = 0;
        SDL_JoystickID* ids = SDL_GetGamepads(&count);
        if (ids) {
            for (int i = 0; i < count; ++i) {
                gamepad = SDL_OpenGamepad(ids[i]);
                if (gamepad) {
                    gamepad_id = ids[i];
                    SDL_RumbleGamepad(gamepad, 0, 0, 0);
                    std::printf("[psp_gfx] Opened gamepad: %s\n", SDL_GetGamepadName(gamepad));
                    break;
                }
            }
            SDL_free(ids);
        }
    }

    void close_gamepad() {
        if (gamepad) {
            if (SDL_GamepadConnected(gamepad)) {
                SDL_RumbleGamepad(gamepad, 0, 0, 0);
            }
            SDL_CloseGamepad(gamepad);
            gamepad = nullptr;
            gamepad_id = 0;
        }
    }

    void apply_left_stick_to_face_buttons(uint32_t& b, float dz) const noexcept {
        if (!gamepad) return;
        const float nx = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTX)) / 32768.0f, -1.0f, 1.0f);
        const float ny = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTY)) / 32768.0f, -1.0f, 1.0f);
        if (nx < -dz) b |= kPspCtrlSquare;
        if (nx >  dz) b |= kPspCtrlCircle;
        if (ny < -dz) b |= kPspCtrlTriangle;
        if (ny >  dz) b |= kPspCtrlCross;
    }

    void apply_left_stick(int& ax, int& ay, float dz) const noexcept {
        if (!gamepad || (ax != 128 || ay != 128)) return;
        const float nx = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTX)) / 32768.0f, -1.0f, 1.0f);
        const float ny = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTY)) / 32768.0f, -1.0f, 1.0f);
        const float mag = std::sqrt(nx * nx + ny * ny);
        if (mag > dz && dz < 0.999f) {
            const float scaled = std::min(1.0f, (mag - dz) / (1.0f - dz));
            const float sx = (nx / mag) * scaled;
            const float sy = (ny / mag) * scaled;
            ax = std::clamp(static_cast<int>(std::lround(128.0f + sx * 128.0f)), 0, 255);
            ay = std::clamp(static_cast<int>(std::lround(128.0f + sy * 128.0f)), 0, 255);
        }
    }

    static int eval_pwm_axis(float drive, float& phase, bool& was_idle) noexcept {
        if (std::abs(drive) < 0.001f) {
            phase    = 0.0f;
            was_idle = true;
            return 0;
        }
        if (was_idle) {
            was_idle = false;
            phase = std::copysign(0.12f, drive);
        } else if (drive * phase < 0.0f) {
            phase = 0.0f;
        }
        phase += drive;
        if (phase >= 0.5f) {
            phase = std::min(phase - 1.0f, 0.5f);
            return 1;
        }
        if (phase <= -0.5f) {
            phase = std::max(phase + 1.0f, -0.5f);
            return -1;
        }
        return 0;
    }

    // Smooth 360-degree radial look helper: decomposes filtered 2D motion into unit direction
    // (ux, uy) scaled by radial speed duty so diagonal angles never snap onto a 4-way grid.
    static void step_mouse_look_2d(MouseAxisAim& st_x, MouseAxisAim& st_y,
                                   float dx_scaled, float dy_scaled,
                                   float dt, uint64_t now_ns,
                                   int& out_dir_x, int& out_dir_y) noexcept {
        dt = std::isfinite(dt) ? std::clamp(dt, 0.002f, 0.033333f) : (1.0f / 60.0f);
        auto update_axis = [&](MouseAxisAim& st, float sd) noexcept {
            if ((sd > 0.08f && st.accum < 0.0f) || (sd < -0.08f && st.accum > 0.0f) ||
                (sd > 0.14f && st.active_dir < 0) || (sd < -0.14f && st.active_dir > 0)) {
                st.accum         = 0.0f;
                st.vel           = 0.0f;
                st.pwm_phase     = 0.0f;
                st.pwm_idle      = true;
                st.active_dir    = 0;
                st.hold_until_ns = 0;
            }
            const float inst_vel  = (dt > 0.0f) ? (sd / dt) : 0.0f;
            const float vel_alpha = 1.0f - std::exp(-dt / 0.012f);
            if (std::abs(sd) > 0.01f) {
                st.accum = std::clamp(st.accum + sd, -200.0f, 200.0f);
                st.vel += (inst_vel - st.vel) * vel_alpha;
                if (std::abs(sd) > 0.02f) st.last_motion_ns = now_ns;
            } else {
                st.vel *= std::exp(-dt / 0.014f);
                if (std::abs(st.vel) < 2.0f) st.vel = 0.0f;
            }
            const bool idle = (st.last_motion_ns == 0) ||
                              (now_ns > st.last_motion_ns && (now_ns - st.last_motion_ns) > 20'000'000ULL);
            if (idle && st.accum != 0.0f) {
                st.accum *= std::exp(-dt / 0.014f);
                if (std::abs(st.accum) < 0.02f) st.accum = 0.0f;
            }
        };

        // Ignore sub-pixel optical jitter when completely idle so static screens never drift
        if (st_x.active_dir == 0 && st_y.active_dir == 0 &&
            st_x.accum == 0.0f && st_y.accum == 0.0f &&
            std::hypot(dx_scaled, dy_scaled) < 0.25f) {
            st_x.vel *= std::exp(-dt / 0.016f);
            st_y.vel *= std::exp(-dt / 0.016f);
            eval_pwm_axis(0.0f, st_x.pwm_phase, st_x.pwm_idle);
            eval_pwm_axis(0.0f, st_y.pwm_phase, st_y.pwm_idle);
            out_dir_x = 0;
            out_dir_y = 0;
            return;
        }

        update_axis(st_x, dx_scaled);
        update_axis(st_y, dy_scaled);

        const float vx = (std::abs(st_x.vel) >= 1.5f) ? st_x.vel : (st_x.accum * 24.0f);
        const float vy = (std::abs(st_y.vel) >= 1.5f) ? st_y.vel : (st_y.accum * 24.0f);
        const float vmag = std::hypot(vx, vy);
        const float amag = std::hypot(st_x.accum, st_y.accum);
        constexpr float kFullVelPxPerSec    = 560.0f;
        constexpr float kAccumFullDeflectPx = 14.0f;
        const float raw_drive = std::clamp(std::max(vmag / kFullVelPxPerSec, amag / kAccumFullDeflectPx), 0.0f, 1.0f);
        const float speed_duty = (raw_drive > 0.0f) ? std::pow(raw_drive, 0.80f) : 0.0f;

        if (speed_duty < 0.04f || vmag < 1e-4f) {
            eval_pwm_axis(0.0f, st_x.pwm_phase, st_x.pwm_idle);
            eval_pwm_axis(0.0f, st_y.pwm_phase, st_y.pwm_idle);
            st_x.active_dir = 0;
            st_y.active_dir = 0;
            out_dir_x = 0;
            out_dir_y = 0;
            return;
        }

        const float ux = vx / vmag;
        const float uy = vy / vmag;
        const float drive_x = ux * speed_duty;
        const float drive_y = uy * speed_duty;
        const float dt_scale = std::clamp(dt * 60.0f, 0.12f, 2.0f);

        out_dir_x = (std::abs(drive_x) >= 0.94f)
            ? ((drive_x > 0.0f) ? 1 : -1)
            : eval_pwm_axis((std::abs(drive_x) < 0.03f) ? 0.0f : (drive_x * dt_scale), st_x.pwm_phase, st_x.pwm_idle);
        out_dir_y = (std::abs(drive_y) >= 0.94f)
            ? ((drive_y > 0.0f) ? 1 : -1)
            : eval_pwm_axis((std::abs(drive_y) < 0.03f) ? 0.0f : (drive_y * dt_scale), st_y.pwm_phase, st_y.pwm_idle);

        auto drain_axis = [&](MouseAxisAim& st, float comp_duty, int dir) noexcept {
            const float drain_rate = 100.0f + std::abs(st.vel) * 0.88f + std::abs(st.accum) * 5.0f;
            const float drain = std::min(std::abs(st.accum), drain_rate * std::max(0.15f, std::abs(comp_duty)) * dt);
            st.accum -= std::copysign(drain, st.accum);
            if (std::abs(st.accum) < 0.015f) st.accum = 0.0f;
            st.active_dir = static_cast<int8_t>(dir);
        };
        drain_axis(st_x, drive_x, out_dir_x);
        drain_axis(st_y, drive_y, out_dir_y);
    }

    bool is_key_active(SDL_Scancode sc, const bool* keys, int num_keys,
                       uint64_t now_ns, bool allow_latch) const noexcept {
        const size_t idx = static_cast<size_t>(sc);
        const bool live_held = (keys != nullptr && static_cast<int>(idx) < num_keys)
            ? keys[idx]
            : ((idx < key_down.size()) && key_down[idx]);
        const bool latched = allow_latch && (idx < key_pending_press.size()) &&
                             key_pending_press[idx] && (now_ns < key_latch_until_ns[idx]);
        return live_held || latched;
    }

    static constexpr bool action_allows_mouse(BindAction act) noexcept {
        switch (act) {
        case BindAction::FIRE:
        case BindAction::AIM:
        case BindAction::WEAPON_CYCLE:
        case BindAction::CROUCH:
        case BindAction::VISOR:
        case BindAction::ACTION_ITEM:
        case BindAction::MAP_OBJECTIVES:
            return true;
        default:
            // Never permit mouse buttons or wheel to emit Cross, Start, Square, or movement/menu actions.
            return false;
        }
    }

    bool is_kbm_bind_active(const InputBindKbm& kb, const bool* keys, int num_keys,
                            uint64_t now_ns, bool allow_latch, bool allow_unlatched_mouse,
                            bool allow_mouse_kind = true) const noexcept {
        if (kb.kind == KbmBindKind::KEY) {
            const SDL_Scancode sc = static_cast<SDL_Scancode>(kb.code);
            if (is_key_active(sc, keys, num_keys, now_ns, allow_latch)) return true;
            if (sc == SDL_SCANCODE_LSHIFT && is_key_active(SDL_SCANCODE_RSHIFT, keys, num_keys, now_ns, allow_latch)) return true;
            if (sc == SDL_SCANCODE_LCTRL && is_key_active(SDL_SCANCODE_RCTRL, keys, num_keys, now_ns, allow_latch)) return true;
            if (sc == SDL_SCANCODE_RETURN && is_key_active(SDL_SCANCODE_KP_ENTER, keys, num_keys, now_ns, allow_latch)) return true;
            return false;
        }
        if (!allow_mouse_kind) return false;
        const bool allow_mouse =
            (current_scene_mode() == SceneMode::IN_GAME_TPS) &&
            relative_mouse_mode && (window != nullptr) && SDL_GetWindowRelativeMouseMode(window);
        if (kb.kind == KbmBindKind::MOUSE_BUTTON && (allow_mouse || (allow_unlatched_mouse && current_scene_mode() == SceneMode::IN_GAME_TPS))) {
            const SDL_MouseButtonFlags mstate = SDL_GetMouseState(nullptr, nullptr);
            if (kb.code == SDL_BUTTON_LEFT) {
                const bool held = mouse_lmb_down || ((mstate & SDL_BUTTON_LMASK) != 0);
                const bool tap  = allow_latch && mouse_lmb_pending && (now_ns < mouse_lmb_until_ns);
                return (held && !suppress_lmb_until_release) || tap;
            }
            if (kb.code == SDL_BUTTON_RIGHT) {
                const bool held = mouse_rmb_down || ((mstate & SDL_BUTTON_RMASK) != 0);
                const bool tap  = allow_latch && mouse_rmb_pending && (now_ns < mouse_rmb_until_ns);
                return (held && !suppress_rmb_until_release) || tap;
            }
            return (mstate & SDL_BUTTON_MASK(kb.code)) != 0;
        }
        if (kb.kind == KbmBindKind::MOUSE_WHEEL && allow_mouse) {
            const bool wup = wheel_up_pending && (now_ns < wheel_up_until_ns);
            const bool wdn = wheel_down_pending && (now_ns < wheel_down_until_ns);
            if (kb.code == 2u) return wup;
            if (kb.code == 3u) return wdn;
            return wup || wdn;
        }
        return false;
    }

    bool is_gp_bind_active(const InputBindGp& gp) const noexcept {
        if (!gamepad || gp.kind == GpBindKind::NONE) return false;
        if (gp.kind == GpBindKind::BUTTON) {
            return SDL_GetGamepadButton(gamepad, static_cast<SDL_GamepadButton>(gp.code));
        }
        if (gp.kind == GpBindKind::AXIS_POS) {
            constexpr int16_t kTriggerThresh = static_cast<int16_t>(0.25f * 32767.0f);
            return SDL_GetGamepadAxis(gamepad, static_cast<SDL_GamepadAxis>(gp.code)) > kTriggerThresh;
        }
        return false;
    }

    bool is_action_active(BindAction act, const bool* keys, int num_keys,
                          uint64_t now_ns, bool allow_latch = true) const noexcept {
        const auto& bnd = cfg.bindings[static_cast<size_t>(act)];
        return is_kbm_bind_active(bnd.kbm, keys, num_keys, now_ns, allow_latch, false,
                                  action_allows_mouse(act)) ||
               is_gp_bind_active(bnd.gp);
    }

    uint32_t active_radial_wheel_button(const bool* keys, int num_keys, uint64_t now_ns) const noexcept {
        const bool visor_held =
            is_action_active(BindAction::VISOR, keys, num_keys, now_ns, false) ||
            is_action_active(BindAction::ACTION_ITEM, keys, num_keys, now_ns, false) ||
            (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT));
        if (visor_held) return kPspCtrlLeft;
        const bool cycle_is_wheel =
            (cfg.bindings[static_cast<size_t>(BindAction::WEAPON_CYCLE)].kbm.kind == KbmBindKind::MOUSE_WHEEL);
        const bool weapon_held =
            (!cycle_is_wheel && is_action_active(BindAction::WEAPON_CYCLE, keys, num_keys, now_ns, false)) ||
            (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT));
        if (weapon_held) return kPspCtrlRight;
        return 0u;
    }

    bool sync_radial_wheel_hold(uint32_t wheel_btn, uint64_t now_ns) noexcept {
        if (wheel_btn == 0u) return false;
        if (!visor_was_held || visor_active_wheel_btn != wheel_btn) {
            visor_was_held          = true;
            visor_wheel_opened      = false;
            visor_active_wheel_btn  = wheel_btn;
            visor_held_since_ns     = now_ns;
            visor_select_buttons    = 0;
            visor_commit_buttons    = 0;
            visor_commit_polls_left = 0;
            visor_commit_until_ns   = 0;
            visor_vec_x             = 0.0f;
            visor_vec_y             = 0.0f;
            visor_dir_snap          = 0;
        }
        const bool opened = (visor_held_since_ns != 0u) && (now_ns >= visor_held_since_ns + 150'000'000ULL);
        if (opened && !visor_wheel_opened) {
            visor_wheel_opened   = true;
            visor_vec_x          = 0.0f;
            visor_vec_y          = 0.0f;
            visor_dir_snap       = 0;
            visor_select_buttons = 0;
            raw_mouse_dx         = 0.0f;
            raw_mouse_dy         = 0.0f;
            mouse_aim_x          = {};
            mouse_aim_y          = {};
            gamepad_pwm_x        = 0.0f;
            gamepad_pwm_y        = 0.0f;
            gamepad_pwm_idle_x   = true;
            gamepad_pwm_idle_y   = true;
            analog_look_vx       = 0.0f;
            analog_look_vy       = 0.0f;
            analog_look_ax       = 128;
            analog_look_ay       = 128;
        }
        return visor_wheel_opened;
    }

    void update_visor_release_commit(const bool* keys, int num_keys, uint64_t now_ns) noexcept {
        if (visor_was_held && visor_wheel_opened) {
            const bool wasd_dir =
                is_action_active(BindAction::MOVE_UP, keys, num_keys, now_ns, false)    ||
                is_action_active(BindAction::MOVE_DOWN, keys, num_keys, now_ns, false)  ||
                is_action_active(BindAction::MOVE_LEFT, keys, num_keys, now_ns, false)  ||
                is_action_active(BindAction::MOVE_RIGHT, keys, num_keys, now_ns, false) ||
                is_key_active(SDL_SCANCODE_L, keys, num_keys, now_ns, false);
            if (!wasd_dir && visor_select_buttons != 0u && visor_active_wheel_btn != 0u) {
                visor_commit_buttons    = visor_active_wheel_btn | visor_select_buttons;
                visor_commit_polls_left = 2u;
                visor_commit_until_ns   = now_ns + 35'000'000ULL;
            }
        }
        visor_select_buttons   = 0;
        visor_was_held         = false;
        visor_wheel_opened     = false;
        visor_active_wheel_btn = 0;
        visor_held_since_ns    = 0;
        visor_vec_x            = 0.0f;
        visor_vec_y            = 0.0f;
        visor_dir_snap         = 0;
    }

    void step_look_aim(uint64_t now_ns) noexcept {
        if (cfg.control_profile != ControlProfile::MODERN_KBM_GAMEPAD ||
            current_scene_mode() != SceneMode::IN_GAME_TPS) {
            reset_mouse_look_state();
            return;
        }

        const uint64_t raw_dt_ns = (last_aim_step_ns != 0 && now_ns > last_aim_step_ns)
            ? (now_ns - last_aim_step_ns) : 0ULL;
        const float step_dt = (raw_dt_ns > 0ULL)
            ? std::clamp(static_cast<float>(raw_dt_ns) * 1e-9f, 0.002f, 0.033333f)
            : (1.0f / 60.0f);
        if (raw_dt_ns > 0ULL) {
            const float raw_s = static_cast<float>(raw_dt_ns) * 1e-9f;
            if (raw_s >= 0.008f && raw_s <= 0.100f) {
                const float clamped_s = std::clamp(raw_s, 0.016f, 0.045f);
                aim_dt_ema = 0.88f * aim_dt_ema + 0.12f * clamped_s;
            }
        }
        const float eff_aim_dt = std::clamp(aim_dt_ema, 0.016f, 0.045f);
        last_aim_step_ns = now_ns;
        if (debug_mouse_captured) {
            raw_mouse_dx   = std::exchange(debug_mouse_dx, 0.0f);
            raw_mouse_dy   = std::exchange(debug_mouse_dy, 0.0f);
        }
        raw_mouse_dx = std::isfinite(raw_mouse_dx) ? std::clamp(raw_mouse_dx, -2000.0f, 2000.0f) : 0.0f;
        raw_mouse_dy = std::isfinite(raw_mouse_dy) ? std::clamp(raw_mouse_dy, -2000.0f, 2000.0f) : 0.0f;

        int num_keys = 0;
        const bool* keys = SDL_GetKeyboardState(&num_keys);
        const bool win_rel = debug_mouse_captured ||
                             (relative_mouse_mode && (window != nullptr) &&
                              SDL_GetWindowRelativeMouseMode(window) &&
                              (now_ns >= mouse_unlock_settle_until_ns));
        direct_look_active = false;
        direct_stick_x     = 0.0f;
        direct_stick_y     = 0.0f;
        if (!win_rel) {
            direct_look_dx           = 0.0f;
            direct_look_dy           = 0.0f;
            raw_mouse_dx             = 0.0f;
            raw_mouse_dy             = 0.0f;
            mouse_face_look_btns     = 0;
            mouse_aim_x              = {};
            mouse_aim_y              = {};
            analog_look_vx           = 0.0f;
            analog_look_vy           = 0.0f;
            analog_look_ax           = 128;
            analog_look_ay           = 128;
            visor_vec_x              = 0.0f;
            visor_vec_y              = 0.0f;
            visor_dir_snap           = 0;
        }
        const uint32_t wheel_btn = active_radial_wheel_button(keys, num_keys, now_ns);
        const bool wheel_open    = (wheel_btn != 0u) ? sync_radial_wheel_hold(wheel_btn, now_ns) : false;

        // Radial Wheel Selection (Tab/G/DPad-Left = Gadgets/Visor/Medkit, Q/DPad-Right = Weapons):
        // Apply radial deadzone + 6-sector angular snapping with hysteresis only once the wheel is genuinely held open (>= 150ms).
        if (wheel_open) {
            constexpr float kVisorClampRadius = 32.0f;
            const float visor_sens = clamp_sensitivity(cfg.mouse_sensitivity);
            if (win_rel) {
                visor_vec_x += raw_mouse_dx * visor_sens * clamp_sensitivity(cfg.mouse_sensitivity_x);
                visor_vec_y += raw_mouse_dy * visor_sens * clamp_sensitivity(cfg.mouse_sensitivity_y);
                const float vr = std::hypot(visor_vec_x, visor_vec_y);
                if (vr > kVisorClampRadius && vr > 1e-4f) {
                    const float scale = kVisorClampRadius / vr;
                    visor_vec_x *= scale;
                    visor_vec_y *= scale;
                }
            }
            raw_mouse_dx = 0.0f;
            raw_mouse_dy = 0.0f;

            float sx = visor_vec_x / kVisorClampRadius;
            float sy = visor_vec_y / kVisorClampRadius;
            if (gamepad) {
                const float dz = clamp_deadzone(cfg.gamepad_deadzone);
                const float rx = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTX)) / 32768.0f, -1.0f, 1.0f);
                const float ry = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTY)) / 32768.0f, -1.0f, 1.0f);
                if (std::hypot(rx, ry) > std::max(dz, 0.25f)) {
                    sx = rx;
                    sy = ry;
                }
            }

            const float mag = std::hypot(sx, sy);
            constexpr float kEnterNorm = 0.28f;
            constexpr float kExitNorm  = 0.12f;
            if (mag < ((visor_dir_snap == 0) ? kEnterNorm : kExitNorm)) {
                visor_dir_snap = 0;
            } else {
                const float angle_deg = std::atan2(sy, sx) * (180.0f / 3.14159265f);
                const bool keep_cur =
                    (visor_dir_snap == 1 && angle_deg >= -123.0f && angle_deg <= -57.0f) ||
                    (visor_dir_snap == 2 && angle_deg >= -73.0f  && angle_deg <= -7.0f)  ||
                    (visor_dir_snap == 3 && angle_deg >= -23.0f  && angle_deg <= 68.0f)  ||
                    (visor_dir_snap == 4 && angle_deg >= 52.0f   && angle_deg <= 128.0f) ||
                    (visor_dir_snap == 5 && (angle_deg >= 112.0f || angle_deg <= -157.0f)) ||
                    (visor_dir_snap == 6 && angle_deg >= -173.0f && angle_deg <= -107.0f);
                if (!keep_cur) {
                    if      (angle_deg >= -115.0f && angle_deg < -65.0f) visor_dir_snap = 1; // Top (Triangle)
                    else if (angle_deg >= -65.0f  && angle_deg < -15.0f) visor_dir_snap = 2; // Top-Right (RTrigger)
                    else if (angle_deg >= -15.0f  && angle_deg < 60.0f)  visor_dir_snap = 3; // Right (Circle)
                    else if (angle_deg >= 60.0f   && angle_deg < 120.0f) visor_dir_snap = 4; // Bottom (Cross)
                    else if (angle_deg >= 120.0f  || angle_deg < -165.0f) visor_dir_snap = 5; // Left (Square)
                    else                                                  visor_dir_snap = 6; // Top-Left (LTrigger / Medkit)
                }
            }

            const bool wasd_dir =
                is_action_active(BindAction::MOVE_UP, keys, num_keys, now_ns, false)    ||
                is_action_active(BindAction::MOVE_DOWN, keys, num_keys, now_ns, false)  ||
                is_action_active(BindAction::MOVE_LEFT, keys, num_keys, now_ns, false)  ||
                is_action_active(BindAction::MOVE_RIGHT, keys, num_keys, now_ns, false) ||
                is_key_active(SDL_SCANCODE_L, keys, num_keys, now_ns, false);
            if (wasd_dir) {
                visor_vec_x    = 0.0f;
                visor_vec_y    = 0.0f;
                visor_dir_snap = 0;
            }

            uint32_t vbtns = 0;
            if (!wasd_dir) {
                if      (visor_dir_snap == 1) vbtns = kPspCtrlTriangle; // Top (Slot 0: Off / Wpn 2)
                else if (visor_dir_snap == 2) vbtns = kPspCtrlRTrigger; // Top-Right (Slot 1: EDSU / Wpn 5)
                else if (visor_dir_snap == 3) vbtns = kPspCtrlCircle;   // Right (Slot 2: Flashlight / Wpn 3)
                else if (visor_dir_snap == 4) vbtns = kPspCtrlCross;    // Bottom (Slot 3: Night Vision / Wpn 6)
                else if (visor_dir_snap == 5) vbtns = kPspCtrlSquare;   // Left (Slot 4: X-Ray / Wpn 0)
                else if (visor_dir_snap == 6) vbtns = kPspCtrlLTrigger; // Top-Left (Slot 5: Medkit L / Wpn 4)
            }
            visor_select_buttons     = vbtns;
            analog_look_vx           = 0.0f;
            analog_look_vy           = 0.0f;
            analog_look_ax           = 128;
            analog_look_ay           = 128;
            return;
        }
        if (wheel_btn == 0u) {
            update_visor_release_commit(keys, num_keys, now_ns);
        }

        if (last_frame_modal_ui && wheel_btn == 0u) {
            const float msens = clamp_sensitivity(cfg.mouse_sensitivity);
            if (win_rel) {
                modal_mouse_accum_x = std::clamp(modal_mouse_accum_x + raw_mouse_dx * msens * clamp_sensitivity(cfg.mouse_sensitivity_x), -96.0f, 96.0f);
                modal_mouse_accum_y = std::clamp(modal_mouse_accum_y + raw_mouse_dy * msens * clamp_sensitivity(cfg.mouse_sensitivity_y), -96.0f, 96.0f);
            } else {
                modal_mouse_accum_x = 0.0f;
                modal_mouse_accum_y = 0.0f;
            }
            raw_mouse_dx             = 0.0f;
            raw_mouse_dy             = 0.0f;
            mouse_aim_x              = {};
            mouse_aim_y              = {};
            analog_look_vx           = 0.0f;
            analog_look_vy           = 0.0f;
            analog_look_ax           = 128;
            analog_look_ay           = 128;
            if (now_ns >= modal_mouse_cooldown_until_ns) {
                const float ax_abs = std::abs(modal_mouse_accum_x);
                const float ay_abs = std::abs(modal_mouse_accum_y);
                if (std::max(ax_abs, ay_abs) >= 24.0f) {
                    if (ax_abs >= ay_abs) {
                        modal_mouse_pulse_btn = (modal_mouse_accum_x > 0.0f) ? kPspCtrlRight : kPspCtrlLeft;
                    } else {
                        modal_mouse_pulse_btn = (modal_mouse_accum_y > 0.0f) ? kPspCtrlDown : kPspCtrlUp;
                    }
                    modal_mouse_pulse_until_ns    = now_ns + 45'000'000ULL;
                    modal_mouse_cooldown_until_ns = now_ns + 110'000'000ULL;
                    modal_mouse_accum_x           = 0.0f;
                    modal_mouse_accum_y           = 0.0f;
                }
            }
            return;
        }
        modal_mouse_accum_x        = 0.0f;
        modal_mouse_accum_y        = 0.0f;
        modal_mouse_pulse_btn      = 0;
        modal_mouse_pulse_until_ns = 0;

        const float base_sens  = clamp_sensitivity(cfg.mouse_sensitivity);
        const float axis_sx    = clamp_sensitivity(cfg.mouse_sensitivity_x);
        const float axis_sy    = clamp_sensitivity(cfg.mouse_sensitivity_y);
        const float eff_sens_x = base_sens * axis_sx;
        const float eff_sens_y = base_sens * axis_sy;
        const float inv_x_sign = cfg.invert_x ? -1.0f : 1.0f;
        const float inv_y_sign = cfg.invert_y ? -1.0f : 1.0f;
        const float signed_dx  = raw_mouse_dx * inv_x_sign;
        const float signed_dy  = raw_mouse_dy * inv_y_sign;

        // Drive Modern camera look via analog stick (Lx, Ly) when Direct Analog preset is active,
        // or via 2D face-button PWM fallback if guest is still on a face-look preset.
        const bool direct_consumer = direct_look_consumer_ns != 0 && now_ns >= direct_look_consumer_ns &&
                                     (now_ns - direct_look_consumer_ns) < 100'000'000ULL;
        if (guest_advanced_active && win_rel && direct_consumer) {
            // The guest camera hook turns counts into an exact angle; keep the stick centred.
            direct_look_active   = true;
            direct_look_dx      += signed_dx * eff_sens_x;
            direct_look_dy      += signed_dy * eff_sens_y;
            mouse_face_look_btns = 0;
            analog_look_vx       = 0.0f;
            analog_look_vy       = 0.0f;
            analog_look_ax       = 128;
            analog_look_ay       = 128;
        } else if (guest_advanced_active && win_rel) {
            direct_look_dx = 0.0f;
            direct_look_dy = 0.0f;
            mouse_face_look_btns = 0;
            const float aim_scale = guest_zoomed_aim ? 0.55f : (mouse_rmb_down ? 0.72f : 1.0f);
            float lock_dx = signed_dx;
            float lock_dy = signed_dy;
            if (mouse_rmb_down && !guest_zoomed_aim && std::hypot(lock_dx, lock_dy) < 2.5f) {
                lock_dx = 0.0f;
                lock_dy = 0.0f;
            }
            const float vx_raw = (lock_dx * eff_sens_x * aim_scale) / eff_aim_dt;
            const float vy_raw = (lock_dy * eff_sens_y * aim_scale) / eff_aim_dt;
            const float mag    = std::hypot(vx_raw, vy_raw);

            if (mag > 0.5f) {
                last_analog_motion_ns = now_ns;
                constexpr float kFullDeflectPxPerSec = 640.0f;
                const float dz_edge = std::clamp(guest_pad_deadzone, 0.0f, 64.0f);
                const float norm    = std::clamp(mag / kFullDeflectPxPerSec, 0.0f, 1.0f);
                const float deflect = dz_edge + (127.0f - dz_edge) * norm;
                analog_look_vx = (vx_raw / mag) * deflect;
                analog_look_vy = (vy_raw / mag) * deflect;
            } else {
                analog_look_vx = 0.0f;
                analog_look_vy = 0.0f;
            }

            analog_look_ax = std::clamp(static_cast<int>(std::lround(128.0f + analog_look_vx)), 0, 255);
            analog_look_ay = std::clamp(static_cast<int>(std::lround(128.0f + analog_look_vy)), 0, 255);
        } else if (!guest_advanced_active && win_rel) {
            analog_look_vx           = 0.0f;
            analog_look_vy           = 0.0f;
            analog_look_ax           = 128;
            analog_look_ay           = 128;
            int dir_x = 0, dir_y = 0;
            step_mouse_look_2d(mouse_aim_x, mouse_aim_y,
                               signed_dx * eff_sens_x, signed_dy * eff_sens_y,
                               step_dt, now_ns, dir_x, dir_y);
            uint32_t fb = 0;
            if (dir_x < 0) fb |= kPspCtrlSquare;
            else if (dir_x > 0) fb |= kPspCtrlCircle;
            if (dir_y < 0) fb |= kPspCtrlTriangle;
            else if (dir_y > 0) fb |= kPspCtrlCross;
            mouse_face_look_btns = fb;
        } else {
            analog_look_vx           = 0.0f;
            analog_look_vy           = 0.0f;
            analog_look_ax           = 128;
            analog_look_ay           = 128;
            mouse_face_look_btns     = 0;
        }
        if (raw_mouse_dx != 0.0f || raw_mouse_dy != 0.0f) direct_look_gamepad = false;
        raw_mouse_dx = 0.0f;
        raw_mouse_dy = 0.0f;

        // Right stick: a turn rate for the guest camera hook. The guest's own stick path is unusable here, its speed
        // table is patched for mouse emulation and turns at nearly full speed on the slightest push.
        if (guest_advanced_active && (gamepad || debug_stick_on) && direct_consumer) {
            const float dz = clamp_deadzone(cfg.gamepad_deadzone);
            const float rx = debug_stick_on ? debug_stick_x
                : std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTX)) / 32767.0f, -1.0f, 1.0f);
            const float ry = debug_stick_on ? debug_stick_y
                : std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTY)) / 32767.0f, -1.0f, 1.0f);
            const float mag = std::hypot(rx, ry);
            direct_look_active = true;
            if (mag > dz && dz < 0.95f) {
                const float scaled = std::min(1.0f, (mag - dz) / (0.97f - dz)); // worn sticks do not reach 1.0
                const float rate   = std::pow(scaled, 1.8f) * std::clamp(cfg.gamepad_sensitivity, 0.1f, 5.0f);
                direct_stick_x      = (rx / mag) * rate * inv_x_sign;
                direct_stick_y      = (ry / mag) * rate * inv_y_sign;
                direct_look_gamepad = true;
            }
        } else if (guest_advanced_active && gamepad && analog_look_ax == 128 && analog_look_ay == 128) {
            const float dz = clamp_deadzone(cfg.gamepad_deadzone);
            const float rx = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTX)) / 32768.0f, -1.0f, 1.0f) * inv_x_sign;
            const float ry = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTY)) / 32768.0f, -1.0f, 1.0f) * inv_y_sign;
            const float mag = std::sqrt(rx * rx + ry * ry);
            if (mag > dz && dz < 0.999f) {
                const float scaled = std::min(1.0f, (mag - dz) / (1.0f - dz));
                const float curved = std::pow(scaled, 1.45f);
                analog_look_ax = std::clamp(static_cast<int>(std::lround(128.0f + (rx / mag) * curved * 127.0f)), 0, 255);
                analog_look_ay = std::clamp(static_cast<int>(std::lround(128.0f + (ry / mag) * curved * 127.0f)), 0, 255);
            }
        }
    }

    void flush_pause_resume_latches() noexcept {
        auto flush_sc = [&](SDL_Scancode sc) noexcept {
            const size_t idx = static_cast<size_t>(sc);
            if (idx < key_pending_press.size()) {
                key_pending_press[idx]      = false;
                key_latch_min_until_ns[idx] = 0;
                key_latch_until_ns[idx]     = 0;
            }
        };
        flush_sc(SDL_SCANCODE_ESCAPE);
        flush_sc(SDL_SCANCODE_SPACE);
        flush_sc(SDL_SCANCODE_RETURN);
        flush_sc(SDL_SCANCODE_KP_ENTER);
        flush_sc(SDL_SCANCODE_R);
        const auto& pause_kbm = cfg.bindings[static_cast<size_t>(BindAction::PAUSE)].kbm;
        if (pause_kbm.kind == KbmBindKind::KEY) flush_sc(static_cast<SDL_Scancode>(pause_kbm.code));
        const auto& back_kbm = cfg.bindings[static_cast<size_t>(BindAction::MENU_BACK)].kbm;
        if (back_kbm.kind == KbmBindKind::KEY) flush_sc(static_cast<SDL_Scancode>(back_kbm.code));
        const auto& act_kbm = cfg.bindings[static_cast<size_t>(BindAction::INTERACT)].kbm;
        if (act_kbm.kind == KbmBindKind::KEY) flush_sc(static_cast<SDL_Scancode>(act_kbm.code));
        const auto& rel_kbm = cfg.bindings[static_cast<size_t>(BindAction::RELOAD)].kbm;
        if (rel_kbm.kind == KbmBindKind::KEY) flush_sc(static_cast<SDL_Scancode>(rel_kbm.code));
        pending_pause_start_ns = 0;
        clear_mouse_wheel_latches();
        reset_visor_state();
        clear_cutscene_skip_pulse();
    }

    void reset_gameplay_transition_state(uint64_t now_ns, bool reset_modal_flags, bool reacquire_mouse) noexcept {
        key_pending_press.fill(false);
        key_latch_min_until_ns.fill(0);
        key_latch_until_ns.fill(0);
        pending_pause_start_ns        = 0;
        esc_consumed_capture          = false;
        user_unlocked_mouse           = false;
        back_wait_release             = false;
        skip_wait_release             = false;
        clear_cutscene_skip_pulse();
        reset_mouse_look_state();
        if (reset_modal_flags) {
            last_frame_modal_ui     = false;
            modal_ui_confirm_frames = 0;
            modal_ui_absent_frames  = 0;
            prev_in_modal_ui        = false;
        }
        prev_wheel_open = false;
        const SDL_MouseButtonFlags ms = SDL_GetMouseState(nullptr, nullptr);
        mouse_lmb_down             = ((ms & SDL_BUTTON_LMASK) != 0);
        mouse_rmb_down             = ((ms & SDL_BUTTON_RMASK) != 0);
        suppress_lmb_until_release = mouse_lmb_down;
        suppress_rmb_until_release = mouse_rmb_down;
        if (reacquire_mouse) {
            set_relative_mouse_mode(true);
            SDL_GetRelativeMouseState(nullptr, nullptr);
            mouse_unlock_settle_until_ns = now_ns + 40'000'000ULL;
        }
    }

    void update_input(uint64_t now_ns, bool consume_latches) {
        uint32_t b = 0;
        int ax = 128;
        int ay = 128;
        last_input_ns = now_ns;

        int num_keys = 0;
        const bool* keys = SDL_GetKeyboardState(&num_keys);
        auto is_key = [&](SDL_Scancode sc) -> bool {
            return is_key_active(sc, keys, num_keys, now_ns, true);
        };
        auto is_raw_key = [&](SDL_Scancode sc) -> bool {
            return is_key_active(sc, keys, num_keys, now_ns, false);
        };
        auto is_act_kbm = [&](BindAction act, bool allow_latch = true) -> bool {
            return is_kbm_bind_active(cfg.bindings[static_cast<size_t>(act)].kbm,
                                      keys, num_keys, now_ns, allow_latch, false,
                                      action_allows_mouse(act));
        };
        auto is_act_gp = [&](BindAction act) -> bool {
            return is_gp_bind_active(cfg.bindings[static_cast<size_t>(act)].gp);
        };
        auto is_act = [&](BindAction act, bool allow_latch = true) -> bool {
            return is_act_kbm(act, allow_latch) || is_act_gp(act);
        };

        const float dz = clamp_deadzone(cfg.gamepad_deadzone);

        if (cfg.control_profile == ControlProfile::PSP_ORIGINAL) {
            if (is_key(SDL_SCANCODE_UP))    b |= kPspCtrlUp;
            if (is_key(SDL_SCANCODE_DOWN))  b |= kPspCtrlDown;
            if (is_key(SDL_SCANCODE_LEFT))  b |= kPspCtrlLeft;
            if (is_key(SDL_SCANCODE_RIGHT)) b |= kPspCtrlRight;

            if (is_key(SDL_SCANCODE_Z) || is_key(SDL_SCANCODE_RETURN) || is_key(SDL_SCANCODE_KP_ENTER)) {
                b |= kPspCtrlCross;
            }
            if (is_key(SDL_SCANCODE_X) || is_key(SDL_SCANCODE_BACKSPACE) || is_key(SDL_SCANCODE_ESCAPE)) {
                b |= kPspCtrlCircle;
            }
            if (is_key(SDL_SCANCODE_A) || is_key(SDL_SCANCODE_C)) b |= kPspCtrlSquare;
            if (is_key(SDL_SCANCODE_S) || is_key(SDL_SCANCODE_V)) b |= kPspCtrlTriangle;
            if (is_key(SDL_SCANCODE_Q))     b |= kPspCtrlLTrigger;
            if (is_key(SDL_SCANCODE_E))     b |= kPspCtrlRTrigger;
            if (is_key(SDL_SCANCODE_SPACE)) b |= kPspCtrlStart;
            if (is_key(SDL_SCANCODE_TAB))   b |= kPspCtrlSelect;

            if (gamepad) {
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_UP))        b |= kPspCtrlUp;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_DOWN))      b |= kPspCtrlDown;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))      b |= kPspCtrlLeft;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT))     b |= kPspCtrlRight;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_SOUTH))          b |= kPspCtrlCross;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_EAST))           b |= kPspCtrlCircle;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_WEST))           b |= kPspCtrlSquare;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_NORTH))          b |= kPspCtrlTriangle;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))  b |= kPspCtrlLTrigger;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER)) b |= kPspCtrlRTrigger;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_START))          b |= kPspCtrlStart;
                if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_BACK))           b |= kPspCtrlSelect;
                apply_left_stick(ax, ay, dz);
            }
        } else {
            SceneMode scene = current_scene_mode();
            const bool gp_south = gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_SOUTH);
            const bool gp_start = gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_START);
            const bool gp_east  = gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_EAST);
            const bool gp_west  = gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_WEST);
            const bool gp_north = gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_NORTH);

            if (scene != last_scene_mode) {
                const SceneMode prev_scene = last_scene_mode;
                if (scene == SceneMode::CUTSCENE) {
                    key_pending_press.fill(false);
                    key_latch_min_until_ns.fill(0);
                    key_latch_until_ns.fill(0);
                    cutscene_skip_prev_mask        = 0x0Fu;
                    const bool keep_active_pulse   =
                        (cutscene_skip_pulse_btns != 0u) &&
                        ((now_ns < cutscene_skip_pulse_until_ns) ||
                         (cutscene_skip_polls_left > 0u && now_ns < cutscene_skip_hard_until_ns) ||
                         (cutscene_skip_active_mask != 0u));
                    if (!keep_active_pulse) {
                        clear_cutscene_skip_pulse();
                    }
                    cutscene_entry_settle_until_ns = now_ns + 40'000'000ULL;
                } else {
                    clear_cutscene_skip_pulse();
                }
                mouse_lmb_pending  = false;
                mouse_rmb_pending  = false;
                wheel_up_pending   = false;
                wheel_down_pending = false;
                reset_mouse_look_state();
                if (prev_scene != SceneMode::IN_GAME_TPS && scene == SceneMode::IN_GAME_TPS) {
                    pause_menu_active          = false;
                    pause_saw_overlay          = false;
                    pause_overlay_clear_frames = 0;
                    pause_wait_release         = true;
                    menu_exit_wait_release     = (prev_scene == SceneMode::MENU_UI);
                    reset_gameplay_transition_state(now_ns, true, true);
                } else {
                    prev_in_modal_ui  = false;
                    prev_wheel_open   = false;
                    back_wait_release = (scene == SceneMode::CUTSCENE);
                }
                skip_wait_release = (scene == SceneMode::CUTSCENE);
                if (prev_scene == SceneMode::IN_GAME_TPS && scene == SceneMode::MENU_UI) {
                    // The button that opened the keypad / dialog must not also press something in it.
                    skip_wait_release = true;
                    back_wait_release = true;
                }
                last_scene_mode   = scene;
            }

            if (scene != SceneMode::IN_GAME_TPS && relative_mouse_mode) {
                set_relative_mouse_mode(false);
            }

            const auto& menu_confirm_kbm = cfg.bindings[static_cast<size_t>(BindAction::MENU_CONFIRM)].kbm;
            const bool menu_confirm_key_held =
                (menu_confirm_kbm.kind == KbmBindKind::KEY) &&
                is_kbm_bind_active(menu_confirm_kbm, keys, num_keys, now_ns, false, false);
            const bool confirm_or_skip_held =
                is_raw_key(SDL_SCANCODE_RETURN) || is_raw_key(SDL_SCANCODE_KP_ENTER) ||
                is_raw_key(SDL_SCANCODE_SPACE)  ||
                gp_south || gp_west || gp_start ||
                menu_confirm_key_held || is_act_gp(BindAction::MENU_CONFIRM);
            const bool settle_elapsed =
                (scene != SceneMode::CUTSCENE) || (now_ns >= cutscene_entry_settle_until_ns);
            if (skip_wait_release && settle_elapsed && !confirm_or_skip_held) {
                skip_wait_release       = false;
                cutscene_skip_prev_mask = 0u;
            }

            const bool any_back_held =
                is_act_kbm(BindAction::MENU_BACK, false) || is_act_kbm(BindAction::PAUSE, false) ||
                is_raw_key(SDL_SCANCODE_ESCAPE) ||
                gp_east || gp_north || is_act_gp(BindAction::MENU_BACK);
            if (back_wait_release && !any_back_held) {
                back_wait_release = false;
            }

            const bool pause_req_now = is_act(BindAction::PAUSE, false) || gp_start;
            const bool pause_held_any = pause_req_now || is_raw_key(SDL_SCANCODE_ESCAPE);
            if (pause_wait_release && !pause_held_any) {
                pause_wait_release = false;
            }
            const bool pause_rising = pause_req_now && !pause_key_prev;
            pause_key_prev = pause_req_now;

            if (pause_rising && !skip_wait_release && !pause_wait_release) {
                if (scene == SceneMode::IN_GAME_TPS) {
                    pause_menu_active          = true;
                    pause_saw_overlay          = false;
                    pause_overlay_clear_frames = 0;
                    set_relative_mouse_mode(false);
                    reset_mouse_look_state();
                    clear_cutscene_skip_pulse();
                    scene                      = SceneMode::MENU_UI;
                    last_scene_mode            = scene;
                    pending_pause_start_ns     = std::max(pending_pause_start_ns, now_ns + 100'000'000ULL);
                    skip_wait_release          = true;
                    back_wait_release          = true;
                } else if (pause_menu_active && (gp_start || !pause_saw_overlay)) {
                    pause_menu_active          = false;
                    pause_saw_overlay          = false;
                    pause_overlay_clear_frames = 0;
                    scene                      = current_scene_mode();
                    last_scene_mode            = scene;
                    reset_gameplay_transition_state(now_ns, true, scene == SceneMode::IN_GAME_TPS);
                    pause_wait_release         = true;
                    if (gp_start) {
                        b |= kPspCtrlStart;
                    }
                }
            }

            const bool pause_pulse = (now_ns < pending_pause_start_ns);
            const bool select_now =
                is_act(BindAction::MAP_OBJECTIVES) ||
                is_key(SDL_SCANCODE_V) ||
                (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_BACK));
            const uint8_t raw_skip_mask =
                ((is_raw_key(SDL_SCANCODE_RETURN) || is_raw_key(SDL_SCANCODE_KP_ENTER)) ? 0x01u : 0u) |
                (is_raw_key(SDL_SCANCODE_SPACE)                                          ? 0x02u : 0u) |
                (gp_start                                                                ? 0x04u : 0u) |
                (gp_west                                                                 ? 0x08u : 0u);
            const uint8_t latched_key_mask =
                ((is_key(SDL_SCANCODE_RETURN) || is_key(SDL_SCANCODE_KP_ENTER)) ? 0x01u : 0u) |
                (is_key(SDL_SCANCODE_SPACE)                                      ? 0x02u : 0u);
            const uint8_t cur_skip_mask = raw_skip_mask | latched_key_mask;

            if (scene == SceneMode::CUTSCENE) {
                prev_in_modal_ui = false;
                prev_wheel_open  = false;
                // Cutscenes & In-Engine Cinematics: disable mouse, wheel, sticks, and all keys/buttons except
                // Select (V / Back for Radio Message) and clean rising-edge Space / Enter / Gamepad Start / X.
                ax                     = 128;
                ay                     = 128;
                reset_visor_state();
                raw_mouse_dx           = 0.0f;
                raw_mouse_dy           = 0.0f;
                mouse_lmb_down         = false;
                mouse_rmb_down         = false;
                mouse_lmb_pending      = false;
                mouse_rmb_pending      = false;
                mouse_lmb_until_ns     = 0;
                mouse_rmb_until_ns     = 0;
                wheel_up_pending       = false;
                wheel_down_pending     = false;
                wheel_up_until_ns      = 0;
                wheel_down_until_ns    = 0;
                pending_pause_start_ns = 0;
                SDL_GetRelativeMouseState(nullptr, nullptr);

                if (select_now) b |= kPspCtrlSelect;

                if (skip_wait_release) {
                    cutscene_skip_prev_mask   = raw_skip_mask;
                    cutscene_skip_active_mask = 0;
                } else {
                    const uint8_t rising_mask = static_cast<uint8_t>(cur_skip_mask & ~cutscene_skip_prev_mask);
                    cutscene_skip_prev_mask   = cur_skip_mask;
                    cutscene_skip_active_mask = static_cast<uint8_t>((cutscene_skip_active_mask | rising_mask) & cur_skip_mask);
                    if (rising_mask != 0u) {
                        uint32_t sb = 0;
                        if (rising_mask & 0x07u) sb |= (kPspCtrlStart | kPspCtrlCross); // Space / Enter / Gamepad Start
                        if (rising_mask & 0x08u) sb |= kPspCtrlSquare;                  // Gamepad X
                        cutscene_skip_pulse_btns     = sb;
                        cutscene_skip_pulse_until_ns = std::max(cutscene_skip_pulse_until_ns, now_ns + 120'000'000ULL);
                        cutscene_skip_hard_until_ns  = std::max(cutscene_skip_hard_until_ns,  now_ns + 600'000'000ULL);
                        cutscene_skip_polls_left     = std::max<uint8_t>(cutscene_skip_polls_left, 5u);
                    }
                }
                const bool pulse_active =
                    (cutscene_skip_pulse_btns != 0u) &&
                    ((now_ns < cutscene_skip_pulse_until_ns) ||
                     (cutscene_skip_polls_left > 0u && now_ns < cutscene_skip_hard_until_ns) ||
                     (cutscene_skip_active_mask != 0u));
                if (pulse_active) {
                    b |= cutscene_skip_pulse_btns;
                    if (consume_latches && cutscene_skip_polls_left > 0u) {
                        --cutscene_skip_polls_left;
                    }
                } else {
                    cutscene_skip_pulse_until_ns = 0;
                    cutscene_skip_hard_until_ns  = 0;
                    cutscene_skip_polls_left     = 0;
                    cutscene_skip_pulse_btns     = 0;
                }
            } else if (scene == SceneMode::TITLE_START || scene == SceneMode::MENU_UI) {
                prev_in_modal_ui = false;
                prev_wheel_open  = false;
                // Title ("PRESS THE START BUTTON") & Menu UI / Pause Menu / Inventory Mode:
                // - Confirm/Start: Enter & Space reliably fire kPspCtrlStart | kPspCtrlCross on Title (and Cross in Menus)
                // - Navigate: WASD + Arrows, Mouse movement/wheel (in MENU_UI), L/R tabs (Q/E, L/R, [/]), Gamepad
                // - Back: Esc (Triangle), Backspace / RMB (Circle), Gamepad B (Circle) & Y (Triangle)
                ax                   = 128;
                ay                   = 128;
                reset_visor_state();
                raw_mouse_dx         = 0.0f;
                raw_mouse_dy        = 0.0f;
                mouse_lmb_down      = false;
                mouse_rmb_down      = false;
                if (scene == SceneMode::TITLE_START) {
                    mouse_lmb_pending             = false;
                    mouse_rmb_pending             = false;
                    mouse_lmb_until_ns            = 0;
                    mouse_rmb_until_ns            = 0;
                    wheel_up_pending              = false;
                    wheel_down_pending            = false;
                    wheel_up_until_ns             = 0;
                    wheel_down_until_ns           = 0;
                    modal_mouse_accum_x           = 0.0f;
                    modal_mouse_accum_y           = 0.0f;
                    modal_mouse_pulse_btn         = 0;
                    modal_mouse_pulse_until_ns    = 0;
                    modal_mouse_cooldown_until_ns = 0;
                }
                SDL_GetRelativeMouseState(nullptr, nullptr);
                if (pause_pulse) b |= kPspCtrlStart;

                if (is_key(SDL_SCANCODE_UP)    || is_act_kbm(BindAction::MOVE_UP))    b |= kPspCtrlUp;
                if (is_key(SDL_SCANCODE_DOWN)  || is_act_kbm(BindAction::MOVE_DOWN))  b |= kPspCtrlDown;
                if (is_key(SDL_SCANCODE_LEFT)  || is_act_kbm(BindAction::MOVE_LEFT))  b |= kPspCtrlLeft;
                if (is_key(SDL_SCANCODE_RIGHT) || is_act_kbm(BindAction::MOVE_RIGHT)) b |= kPspCtrlRight;

                if (scene == SceneMode::MENU_UI) {
                    if (now_ns >= modal_mouse_cooldown_until_ns) {
                        const float ax_abs = std::abs(modal_mouse_accum_x);
                        const float ay_abs = std::abs(modal_mouse_accum_y);
                        if (std::max(ax_abs, ay_abs) >= 28.0f) {
                            if (ax_abs >= ay_abs) {
                                modal_mouse_pulse_btn = (modal_mouse_accum_x > 0.0f) ? kPspCtrlRight : kPspCtrlLeft;
                            } else {
                                modal_mouse_pulse_btn = (modal_mouse_accum_y > 0.0f) ? kPspCtrlDown : kPspCtrlUp;
                            }
                            modal_mouse_pulse_until_ns    = now_ns + 45'000'000ULL;
                            modal_mouse_cooldown_until_ns = now_ns + 110'000'000ULL;
                            modal_mouse_accum_x           = 0.0f;
                            modal_mouse_accum_y           = 0.0f;
                        }
                    }
                    if (modal_mouse_pulse_btn != 0u && now_ns < modal_mouse_pulse_until_ns) {
                        b |= modal_mouse_pulse_btn;
                    } else {
                        modal_mouse_pulse_btn      = 0;
                        modal_mouse_pulse_until_ns = 0;
                    }
                    if (wheel_up_pending && (now_ns < wheel_up_until_ns))     b |= kPspCtrlUp;
                    if (wheel_down_pending && (now_ns < wheel_down_until_ns)) b |= kPspCtrlDown;
                    if (is_key(SDL_SCANCODE_Q) || is_key(SDL_SCANCODE_L) || is_key(SDL_SCANCODE_LEFTBRACKET) ||
                        (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))) {
                        b |= kPspCtrlLTrigger;
                    }
                    if (is_key(SDL_SCANCODE_E) || is_key(SDL_SCANCODE_R) || is_key(SDL_SCANCODE_RIGHTBRACKET) ||
                        (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER))) {
                        b |= kPspCtrlRTrigger;
                    }
                }

                const bool enter_or_space_now =
                    is_key(SDL_SCANCODE_RETURN) || is_key(SDL_SCANCODE_KP_ENTER) ||
                    is_key(SDL_SCANCODE_SPACE);
                const bool confirm_kbm_now = is_act_kbm(BindAction::MENU_CONFIRM, true) || enter_or_space_now;
                const bool confirm_now     = confirm_kbm_now || gp_south || is_act_gp(BindAction::MENU_CONFIRM);

                if (scene == SceneMode::TITLE_START) {
                    // Never allow skip_wait_release or frame-count suppression to block Enter/Space on Title Screen.
                    if (enter_or_space_now || confirm_now || gp_start) {
                        b |= kPspCtrlStart | kPspCtrlCross;
                        if (total_frames >= 170u) {
                            title_confirm_seen = true;
                            if (title_confirm_frame == 0u) {
                                title_confirm_frame = total_frames;
                            }
                        }
                    }
                    if (title_confirm_seen && !confirm_now && !gp_start &&
                        total_frames >= (title_confirm_frame + 10u)) {
                        title_passed = true;
                    }
                } else {
                    // Always pass Enter/Space directly without skip_wait_release suppression in non-pause 2D menus;
                    // when paused over 3D gameplay, keep Space as Cross only so resuming never re-triggers Start.
                    if (enter_or_space_now && !(guest_ui >= GuestUi::DIALOG && skip_wait_release)) {
                        const bool in_pause_overlay = (pause_menu_active || last_frame_pause_overlay ||
                                                       guest_ui >= GuestUi::DIALOG);
                        b |= in_pause_overlay ? kPspCtrlCross : (kPspCtrlStart | kPspCtrlCross);
                    }
                    if (!skip_wait_release) {
                        if (confirm_now) b |= kPspCtrlCross;
                        if (gp_start)    b |= kPspCtrlStart;
                    }
                    if (mouse_lmb_pending && (now_ns < mouse_lmb_until_ns)) {
                        b |= kPspCtrlCross;
                    }
                }

                if (!back_wait_release) {
                    if (is_act_kbm(BindAction::MENU_BACK, false) ||
                        is_raw_key(SDL_SCANCODE_ESCAPE) ||
                        is_act_gp(BindAction::VISOR) || gp_north) {
                        b |= kPspCtrlTriangle;
                    }
                    if (is_act_gp(BindAction::MENU_BACK) || gp_east ||
                        (scene == SceneMode::MENU_UI &&
                         (is_key(SDL_SCANCODE_BACKSPACE) || (mouse_rmb_pending && now_ns < mouse_rmb_until_ns)))) {
                        b |= (guest_ui == GuestUi::KEYPAD) ? kPspCtrlTriangle : kPspCtrlCircle; // keypad: Triangle closes
                    }
                }
                // Square: "Finished" on the loadout screen.
                if (!skip_wait_release && (is_key(SDL_SCANCODE_F) || gp_west)) b |= kPspCtrlSquare;
                if (select_now) {
                    b |= kPspCtrlSelect;
                }
                if (gamepad) {
                    if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_UP))    b |= kPspCtrlUp;
                    if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_DOWN))  b |= kPspCtrlDown;
                    if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))  b |= kPspCtrlLeft;
                    if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT)) b |= kPspCtrlRight;

                    const float lx_n = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTX)) / 32768.0f, -1.0f, 1.0f);
                    const float ly_n = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTY)) / 32768.0f, -1.0f, 1.0f);
                    constexpr float kMenuStickThresh = 0.45f;
                    if (lx_n < -kMenuStickThresh) b |= kPspCtrlLeft;
                    if (lx_n >  kMenuStickThresh) b |= kPspCtrlRight;
                    if (ly_n < -kMenuStickThresh) b |= kPspCtrlUp;
                    if (ly_n >  kMenuStickThresh) b |= kPspCtrlDown;
                }
            } else {
                // In-Game TPS Mode
                if (!user_unlocked_mouse && window != nullptr &&
                    (!relative_mouse_mode || !SDL_GetWindowRelativeMouseMode(window))) {
                    set_relative_mouse_mode(true);
                }
                const bool use_direct_analog = guest_advanced_active;

                const bool mv_u = is_act_kbm(BindAction::MOVE_UP);
                const bool mv_d = is_act_kbm(BindAction::MOVE_DOWN);
                const bool mv_l = is_act_kbm(BindAction::MOVE_LEFT);
                const bool mv_r = is_act_kbm(BindAction::MOVE_RIGHT);

                const uint32_t wheel_btn_now = active_radial_wheel_button(keys, num_keys, now_ns);
                const bool wheel_open_now    = (wheel_btn_now != 0u) ? sync_radial_wheel_hold(wheel_btn_now, now_ns) : false;
                const bool in_modal_ui       = last_frame_modal_ui && !wheel_open_now && (wheel_btn_now == 0u);

                if (prev_in_modal_ui && !in_modal_ui) {
                    reset_gameplay_transition_state(now_ns, false, true);
                } else if (prev_wheel_open && !wheel_open_now) {
                    update_visor_release_commit(keys, num_keys, now_ns);
                    constexpr SDL_Scancode kWheelScancodes[] = {
                        SDL_SCANCODE_W, SDL_SCANCODE_A, SDL_SCANCODE_S, SDL_SCANCODE_D,
                        SDL_SCANCODE_L, SDL_SCANCODE_TAB, SDL_SCANCODE_Q, SDL_SCANCODE_G,
                        SDL_SCANCODE_UP, SDL_SCANCODE_DOWN, SDL_SCANCODE_LEFT, SDL_SCANCODE_RIGHT
                    };
                    for (SDL_Scancode sc : kWheelScancodes) {
                        const size_t idx = static_cast<size_t>(sc);
                        if (idx < key_pending_press.size()) {
                            key_pending_press[idx]      = false;
                            key_latch_min_until_ns[idx] = 0;
                            key_latch_until_ns[idx]     = 0;
                        }
                    }
                    raw_mouse_dx         = 0.0f;
                    raw_mouse_dy         = 0.0f;
                    mouse_face_look_btns = 0;
                    mouse_aim_x          = {};
                    mouse_aim_y          = {};
                    analog_look_vx           = 0.0f;
                    analog_look_vy           = 0.0f;
                    analog_look_ax           = 128;
                    analog_look_ay           = 128;
                    SDL_GetRelativeMouseState(nullptr, nullptr);
                    user_unlocked_mouse  = false;
                    esc_consumed_capture = false;
                    if (!relative_mouse_mode) {
                        set_relative_mouse_mode(true);
                    }
                }
                prev_in_modal_ui = in_modal_ui;
                prev_wheel_open  = wheel_open_now;

                // Clear released LMB/RMB suppressors cleanly even outside captured branch
                const SDL_MouseButtonFlags mstate_cur = SDL_GetMouseState(nullptr, nullptr);
                if (!mouse_lmb_down && ((mstate_cur & SDL_BUTTON_LMASK) == 0)) suppress_lmb_until_release = false;
                if (!mouse_rmb_down && ((mstate_cur & SDL_BUTTON_RMASK) == 0)) suppress_rmb_until_release = false;

                const bool wup = wheel_up_pending && (now_ns < wheel_up_until_ns);
                const bool wdn = wheel_down_pending && (now_ns < wheel_down_until_ns);

                if (in_modal_ui) {
                    update_visor_release_commit(keys, num_keys, now_ns);
                    visor_commit_buttons    = 0;
                    visor_commit_polls_left = 0;
                    visor_commit_until_ns   = 0;
                    ax = 128;
                    ay = 128;
                    if (mv_u || is_key(SDL_SCANCODE_UP))    b |= kPspCtrlUp;
                    if (mv_d || is_key(SDL_SCANCODE_DOWN))  b |= kPspCtrlDown;
                    if (mv_l || is_key(SDL_SCANCODE_LEFT))  b |= kPspCtrlLeft;
                    if (mv_r || is_key(SDL_SCANCODE_RIGHT)) b |= kPspCtrlRight;
                    if (modal_mouse_pulse_btn != 0u && now_ns < modal_mouse_pulse_until_ns) {
                        b |= modal_mouse_pulse_btn;
                    } else {
                        modal_mouse_pulse_btn      = 0;
                        modal_mouse_pulse_until_ns = 0;
                    }
                    if (wup) b |= kPspCtrlLeft;
                    if (wdn) b |= kPspCtrlRight;
                    if (is_key(SDL_SCANCODE_RETURN) || is_key(SDL_SCANCODE_KP_ENTER) ||
                        is_act(BindAction::INTERACT) || is_act(BindAction::FIRE)) {
                        b |= kPspCtrlCross;
                    }
                    if (is_key(SDL_SCANCODE_BACKSPACE) || is_act(BindAction::AIM)) {
                        b |= kPspCtrlCircle;
                    }
                    if (is_key(SDL_SCANCODE_Q) || is_key(SDL_SCANCODE_L) || is_key(SDL_SCANCODE_LEFTBRACKET) ||
                        (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))) {
                        b |= kPspCtrlLTrigger;
                    }
                    if (is_key(SDL_SCANCODE_E) || is_key(SDL_SCANCODE_R) || is_key(SDL_SCANCODE_RIGHTBRACKET) ||
                        (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER))) {
                        b |= kPspCtrlRTrigger;
                    }
                    if (select_now) b |= kPspCtrlSelect;
                    if (!pause_wait_release && is_act(BindAction::PAUSE, false)) b |= kPspCtrlStart;
                    if (gamepad) {
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_UP))    b |= kPspCtrlUp;
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_DOWN))  b |= kPspCtrlDown;
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))  b |= kPspCtrlLeft;
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT)) b |= kPspCtrlRight;
                        if (gp_south) b |= kPspCtrlCross;
                        if (gp_east)  b |= kPspCtrlCircle;
                        const float lx_n = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTX)) / 32768.0f, -1.0f, 1.0f);
                        const float ly_n = std::clamp(static_cast<float>(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTY)) / 32768.0f, -1.0f, 1.0f);
                        constexpr float kModalStickThresh = 0.45f;
                        if (lx_n < -kModalStickThresh) b |= kPspCtrlLeft;
                        if (lx_n >  kModalStickThresh) b |= kPspCtrlRight;
                        if (ly_n < -kModalStickThresh) b |= kPspCtrlUp;
                        if (ly_n >  kModalStickThresh) b |= kPspCtrlDown;
                    }
                } else {
                    if (wheel_open_now) {
                        visor_commit_buttons    = 0;
                        visor_commit_polls_left = 0;
                        visor_commit_until_ns   = 0;
                        const bool w_u = is_act_kbm(BindAction::MOVE_UP, false);
                        const bool w_d = is_act_kbm(BindAction::MOVE_DOWN, false);
                        const bool w_l = is_act_kbm(BindAction::MOVE_LEFT, false);
                        const bool w_r = is_act_kbm(BindAction::MOVE_RIGHT, false);
                        const bool key_l_med = is_raw_key(SDL_SCANCODE_L);
                        if (key_l_med || (w_u && w_l)) {
                            b |= kPspCtrlLTrigger; // Slot 5 (Top-Left: Medkit L / Weapon Slot 4)
                        } else if (w_u && w_r) {
                            b |= kPspCtrlRTrigger; // Slot 1 (Top-Right: EDSU / Weapon Slot 5)
                        } else {
                            if (w_u) b |= kPspCtrlTriangle; // Slot 0 (Top)
                            if (w_d) b |= kPspCtrlCross;    // Slot 3 (Bottom)
                            if (w_l) b |= kPspCtrlSquare;   // Slot 4 (Left)
                            if (w_r) b |= kPspCtrlCircle;   // Slot 2 (Right)
                        }
                        ax = 128;
                        ay = 128;
                        if (!(w_u || w_d || w_l || w_r || key_l_med) && visor_select_buttons != 0u &&
                            visor_active_wheel_btn == wheel_btn_now) {
                            b |= visor_select_buttons;
                        }
                    } else {
                        if (wheel_btn_now == 0u) {
                            update_visor_release_commit(keys, num_keys, now_ns);
                        }
                        if (use_direct_analog) {
                            if (mv_u) b |= kPspCtrlTriangle;
                            if (mv_d) b |= kPspCtrlCross;
                            if (mv_l) b |= kPspCtrlSquare;
                            if (mv_r) b |= kPspCtrlCircle;
                            ax = analog_look_ax;
                            ay = analog_look_ay;
                        } else {
                            b |= mouse_face_look_btns;
                            const int move_x = (mv_r ? 1 : 0) - (mv_l ? 1 : 0);
                            const int move_y = (mv_d ? 1 : 0) - (mv_u ? 1 : 0);
                            if (move_x != 0 || move_y != 0) {
                                const bool walk_mod = is_act_kbm(BindAction::WALK);
                                const float mag = walk_mod ? 58.0f : 128.0f;
                                const float len = std::sqrt(static_cast<float>(move_x * move_x + move_y * move_y));
                                const float nx = static_cast<float>(move_x) / len;
                                const float ny = static_cast<float>(move_y) / len;
                                ax = std::clamp(static_cast<int>(std::lround(128.0f + nx * mag)), 0, 255);
                                ay = std::clamp(static_cast<int>(std::lround(128.0f + ny * mag)), 0, 255);
                            }
                        }
                        if (wheel_btn_now == 0u && visor_commit_buttons != 0u &&
                            !is_act(BindAction::FIRE, false) && !is_act(BindAction::AIM, false) &&
                            !is_act(BindAction::PAUSE, false) &&
                            (visor_commit_polls_left > 0u || now_ns < visor_commit_until_ns)) {
                            b |= visor_commit_buttons;
                            if (consume_latches && visor_commit_polls_left > 0u) {
                                --visor_commit_polls_left;
                            }
                        } else {
                            visor_commit_buttons    = 0;
                            visor_commit_polls_left = 0;
                            visor_commit_until_ns   = 0;
                        }
                        if (is_key(SDL_SCANCODE_UP))    b |= kPspCtrlUp;
                        if (is_key(SDL_SCANCODE_DOWN))  b |= kPspCtrlDown;
                        if (is_key(SDL_SCANCODE_LEFT))  b |= kPspCtrlLeft;
                        if (is_key(SDL_SCANCODE_RIGHT)) b |= kPspCtrlRight;
                        if (is_key(SDL_SCANCODE_RETURN) || is_key(SDL_SCANCODE_KP_ENTER)) b |= kPspCtrlCross;
                    }

                    const bool aim_held = is_act(BindAction::AIM);
                    const bool wheel_used_for_zoom = aim_held && (wup || wdn);
                    const bool cycle_is_wheel =
                        (cfg.bindings[static_cast<size_t>(BindAction::WEAPON_CYCLE)].kbm.kind == KbmBindKind::MOUSE_WHEEL);

                    if (is_act(BindAction::FIRE))           b |= kPspCtrlRTrigger;
                    if (aim_held)                            b |= kPspCtrlLTrigger;
                    // Climb / Crawl / Top D-Pad Interact (Space / Gamepad A) strictly on BindAction::INTERACT.
                    if (is_act(BindAction::INTERACT))       b |= kPspCtrlUp;
                    // Reload (R / Gamepad X) strictly on BindAction::RELOAD (PSP Standard uses D-Pad Up; never Square/Look Left).
                    if (is_act(BindAction::RELOAD))         b |= kPspCtrlUp;
                    if (is_act(BindAction::CROUCH))         b |= kPspCtrlDown;
                    if (is_act(BindAction::VISOR))          b |= kPspCtrlLeft;
                    if (is_act(BindAction::ACTION_ITEM))    b |= kPspCtrlLeft;
                    if (!(wheel_used_for_zoom && cycle_is_wheel) && is_act(BindAction::WEAPON_CYCLE)) {
                        b |= kPspCtrlRight;
                    }
                    if (select_now) b |= kPspCtrlSelect;
                    if (!pause_wait_release && is_act(BindAction::PAUSE, false)) {
                        b |= kPspCtrlStart;
                    }

                    // Mouse wheel: Weapon Cycle (D-Pad Right) by default, or Aim Zoom (Up/Down) while holding Aim
                    if (wup || wdn) {
                        if (aim_held) {
                            b |= wup ? kPspCtrlUp : kPspCtrlDown;
                        } else if (!cycle_is_wheel) {
                            b |= kPspCtrlRight;
                        }
                    }

                    // Modern Gamepad D-Pad & Stick TPS mapping (cancel legacy PSP face/D-Pad-Up/Down/R3 fallbacks)
                    if (gamepad) {
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))  b |= kPspCtrlLeft;
                        if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT)) b |= kPspCtrlRight;

                        if (wheel_open_now || use_direct_analog) {
                            apply_left_stick_to_face_buttons(b, dz);
                        } else {
                            apply_left_stick(ax, ay, dz);
                        }
                    }
                    if (menu_exit_wait_release) {
                        menu_exit_wait_release = gp_south || gp_east || gp_west || gp_north;
                        if (menu_exit_wait_release) b &= ~(kPspCtrlUp | kPspCtrlDown | kPspCtrlLeft | kPspCtrlRight);
                    }
                }
            }
        }

        if (consume_latches) {
            for (size_t i = 0; i < key_pending_press.size(); ++i) {
                if (key_pending_press[i] && now_ns >= key_latch_min_until_ns[i]) {
                    key_pending_press[i] = false;
                }
            }
            mouse_lmb_pending      = false;
            mouse_rmb_pending      = false;
            wheel_up_pending       = false;
            wheel_down_pending     = false;
            pending_pause_start_ns = 0;
        }

        pad_buttons = b;
        analog_x = static_cast<uint8_t>(ax);
        analog_y = static_cast<uint8_t>(ay);
    }

    void set_control_profile_impl(ControlProfile profile) noexcept {
        if (cfg.control_profile == profile) return;
        cfg.control_profile = profile;
        if (profile == ControlProfile::PSP_ORIGINAL) {
            set_relative_mouse_mode(false);
        }
        esc_consumed_capture = false;
        key_pending_press.fill(false);
        reset_mouse_look_state();
    }

    static float step_sensitivity_value(float cur, float delta) noexcept {
        const float stepped = std::round((clamp_sensitivity(cur) + delta) * 20.0f) / 20.0f;
        return std::clamp(stepped, 0.10f, 10.0f);
    }

    void drain_events(uint64_t now_ns) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            note_prompt_device(ev);
            if (ev.type == SDL_EVENT_QUIT || ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
                quit_requested = true;
            } else if (ev.type == SDL_EVENT_WINDOW_RESIZED || ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                swapchain_dirty = true;
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                if (!ev.key.repeat && ev.key.scancode == SDL_SCANCODE_F10) {
                    // Next larger step, then back to native.
                    uint32_t next_w = kPspWidth;
                    uint32_t next_h = kPspHeight;
                    constexpr uint32_t kSteps[][2] = {{1920u, 1088u}, {2560u, 1452u}, {3840u, 2176u}};
                    for (const auto& step : kSteps) {
                        if (ge_render_w < step[0]) {
                            next_w = step[0];
                            next_h = step[1];
                            break;
                        }
                    }
                    if (recreate_ge_targets(next_w, next_h)) {
                        std::printf("[psp_gfx] GE internal resolution: %ux%u (%.2fx)\n",
                                    ge_render_w, ge_render_h,
                                    static_cast<double>(ge_render_w) / static_cast<double>(kPspWidth));
                    }
                } else if (!ev.key.repeat && ev.key.scancode == SDL_SCANCODE_F9) {
                    // Only allow F9 to promote PSP_ORIGINAL -> MODERN_KBM_GAMEPAD; do not fall back to legacy PSP controls mid-game.
                    if (cfg.control_profile == ControlProfile::PSP_ORIGINAL) {
                        set_control_profile_impl(ControlProfile::MODERN_KBM_GAMEPAD);
                        std::printf("[psp_gfx] Control profile: MODERN_KBM_GAMEPAD\n");
                    }
                } else if (!ev.key.repeat && ev.key.scancode == SDL_SCANCODE_F4 &&
                           (ev.key.mod & SDL_KMOD_ALT) == 0) {
                    if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD) {
                        if ((ev.key.mod & SDL_KMOD_SHIFT) != 0) {
                            cfg.invert_x = !cfg.invert_x;
                        } else {
                            cfg.invert_y = !cfg.invert_y;
                        }
                        reset_mouse_look_state();
                        std::printf("[psp_gfx] Axis invert: X=%s, Y=%s\n",
                                    cfg.invert_x ? "ON" : "OFF",
                                    cfg.invert_y ? "ON" : "OFF");
                    }
                } else if (!ev.key.repeat && ev.key.scancode == SDL_SCANCODE_F5) {
                    if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD) {
                        cfg.mouse_aim_mode = (cfg.mouse_aim_mode == MouseAimMode::DIRECT_ANALOG)
                            ? MouseAimMode::STANDARD_FACE_LOOK
                            : MouseAimMode::DIRECT_ANALOG;
                        reset_mouse_look_state();
                        std::printf("[psp_gfx] Mouse aim mode: %s\n",
                                    cfg.mouse_aim_mode == MouseAimMode::DIRECT_ANALOG
                                        ? "DIRECT_ANALOG"
                                        : "STANDARD_FACE_LOOK");
                    }
                } else if (!ev.key.repeat && ev.key.scancode == SDL_SCANCODE_F8) {
                    if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD) {
                        const bool next_rel = !relative_mouse_mode;
                        user_unlocked_mouse = !next_rel;
                        set_relative_mouse_mode(next_rel);
                        if (next_rel && pause_menu_active) {
                            pause_menu_active = false;
                        }
                        std::printf("[psp_gfx] Relative mouse mode: %s\n",
                                    relative_mouse_mode ? "ON" : "OFF");
                    }
                } else if (!ev.key.repeat &&
                           (ev.key.scancode == SDL_SCANCODE_F11 ||
                            (ev.key.scancode == SDL_SCANCODE_RETURN && (ev.key.mod & SDL_KMOD_ALT) != 0))) {
                    set_fullscreen_impl(!cfg.fullscreen);
                    std::printf("[psp_gfx] Fullscreen: %s\n", cfg.fullscreen ? "ON" : "OFF");
                    continue;
                } else if (!ev.key.repeat && (ev.key.scancode == SDL_SCANCODE_F6 || ev.key.scancode == SDL_SCANCODE_F7)) {
                    const float delta = (ev.key.scancode == SDL_SCANCODE_F7) ? 0.10f : -0.10f;
                    cfg.mouse_sensitivity = step_sensitivity_value(cfg.mouse_sensitivity, delta);
                    std::printf("[psp_gfx] Mouse sensitivity: %.2f (X=%.2f, Y=%.2f)\n",
                                cfg.mouse_sensitivity,
                                clamp_sensitivity(cfg.mouse_sensitivity_x),
                                clamp_sensitivity(cfg.mouse_sensitivity_y));
                }
                const size_t idx = static_cast<size_t>(ev.key.scancode);
                if (idx < key_down.size()) {
                    key_down[idx] = true;
                    if (!ev.key.repeat) {
                        key_pending_press[idx]      = true;
                        key_latch_min_until_ns[idx] = std::max(key_latch_min_until_ns[idx], now_ns + 55'000'000ULL);
                        key_latch_until_ns[idx]     = std::max(key_latch_until_ns[idx],     now_ns + 120'000'000ULL);
                    }
                }
            } else if (ev.type == SDL_EVENT_KEY_UP) {
                if (ev.key.scancode == SDL_SCANCODE_ESCAPE) {
                    esc_consumed_capture = false;
                }
                const size_t idx = static_cast<size_t>(ev.key.scancode);
                if (idx < key_down.size()) {
                    key_down[idx] = false;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                const SceneMode ev_scene = current_scene_mode();
                const bool in_gameplay =
                    (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD) &&
                    (ev_scene == SceneMode::IN_GAME_TPS);
                if (!in_gameplay) {
                    if (window) SDL_RaiseWindow(window);
                    mouse_lmb_down     = false;
                    mouse_rmb_down     = false;
                    if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD &&
                        ev_scene == SceneMode::MENU_UI) {
                        if (ev.button.button == SDL_BUTTON_LEFT) {
                            mouse_lmb_pending  = true;
                            mouse_lmb_until_ns = std::max(mouse_lmb_until_ns, now_ns + 100'000'000ULL);
                        } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                            mouse_rmb_pending  = true;
                            mouse_rmb_until_ns = std::max(mouse_rmb_until_ns, now_ns + 100'000'000ULL);
                        }
                    } else {
                        mouse_lmb_pending  = false;
                        mouse_rmb_pending  = false;
                        mouse_lmb_until_ns = 0;
                        mouse_rmb_until_ns = 0;
                    }
                    if (ev.button.button == SDL_BUTTON_LEFT)  suppress_lmb_until_release = true;
                    if (ev.button.button == SDL_BUTTON_RIGHT) suppress_rmb_until_release = true;
                } else {
                    const bool win_rel = (window != nullptr) && SDL_GetWindowRelativeMouseMode(window);
                    if (ev.button.button == SDL_BUTTON_LEFT) {
                        mouse_lmb_down = true;
                        user_unlocked_mouse = false;
                        if (!relative_mouse_mode || !win_rel) {
                            set_relative_mouse_mode(true);
                            suppress_lmb_until_release = true;
                        } else if (!suppress_lmb_until_release) {
                            mouse_lmb_pending = true;
                            mouse_lmb_until_ns = std::max(mouse_lmb_until_ns, now_ns + 100'000'000ULL);
                        }
                    } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                        mouse_rmb_down = true;
                        user_unlocked_mouse = false;
                        if (!relative_mouse_mode || !win_rel) {
                            set_relative_mouse_mode(true);
                            suppress_rmb_until_release = true;
                        } else if (!suppress_rmb_until_release) {
                            mouse_rmb_pending = true;
                            mouse_rmb_until_ns = std::max(mouse_rmb_until_ns, now_ns + 100'000'000ULL);
                        }
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    mouse_lmb_down = false;
                    suppress_lmb_until_release = false;
                } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                    mouse_rmb_down = false;
                    suppress_rmb_until_release = false;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION) {
                if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD &&
                    current_scene_mode() == SceneMode::MENU_UI && !relative_mouse_mode) {
                    const float msens = clamp_sensitivity(cfg.mouse_sensitivity);
                    if (std::isfinite(ev.motion.xrel) && std::isfinite(ev.motion.yrel)) {
                        modal_mouse_accum_x = std::clamp(modal_mouse_accum_x + ev.motion.xrel * msens * clamp_sensitivity(cfg.mouse_sensitivity_x), -96.0f, 96.0f);
                        modal_mouse_accum_y = std::clamp(modal_mouse_accum_y + ev.motion.yrel * msens * clamp_sensitivity(cfg.mouse_sensitivity_y), -96.0f, 96.0f);
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                const SceneMode ev_scene = current_scene_mode();
                if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD &&
                    (ev_scene == SceneMode::IN_GAME_TPS || ev_scene == SceneMode::MENU_UI)) {
                    const float wy = (ev.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) ? -ev.wheel.y : ev.wheel.y;
                    if (wy > 0.0f) {
                        wheel_up_pending   = true;
                        wheel_up_until_ns  = std::max(wheel_up_until_ns, now_ns + 100'000'000ULL);
                        wheel_down_pending = false;
                        wheel_down_until_ns = 0;
                    } else if (wy < 0.0f) {
                        wheel_down_pending  = true;
                        wheel_down_until_ns = std::max(wheel_down_until_ns, now_ns + 100'000'000ULL);
                        wheel_up_pending    = false;
                        wheel_up_until_ns   = 0;
                    }
                } else {
                    wheel_up_pending    = false;
                    wheel_down_pending  = false;
                    wheel_up_until_ns   = 0;
                    wheel_down_until_ns = 0;
                }
            } else if (ev.type == SDL_EVENT_WINDOW_FOCUS_GAINED) {
                reset_gameplay_transition_state(now_ns, true, current_scene_mode() == SceneMode::IN_GAME_TPS);
                int num_keys = 0;
                const bool* keys = SDL_GetKeyboardState(&num_keys);
                const bool esc_now = (keys != nullptr && SDL_SCANCODE_ESCAPE < num_keys && keys[SDL_SCANCODE_ESCAPE]);
                if (esc_now) {
                    pause_wait_release = true;
                    back_wait_release  = true;
                }
                if (current_scene_mode() == SceneMode::CUTSCENE) {
                    skip_wait_release = true;
                }
            } else if (ev.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                key_down.fill(false);
                key_pending_press.fill(false);
                key_latch_min_until_ns.fill(0);
                key_latch_until_ns.fill(0);
                pending_pause_start_ns = 0;
                esc_consumed_capture = false;
                clear_cutscene_skip_pulse();
                set_relative_mouse_mode(false);
                reset_mouse_look_state();
            } else if (ev.type == SDL_EVENT_GAMEPAD_ADDED) {
                if (gamepad && !SDL_GamepadConnected(gamepad)) {
                    close_gamepad();
                }
                if (!gamepad) {
                    gamepad = SDL_OpenGamepad(ev.gdevice.which);
                    if (gamepad) {
                        gamepad_id = ev.gdevice.which;
                        SDL_RumbleGamepad(gamepad, 0, 0, 0);
                        std::printf("[psp_gfx] Gamepad connected: %s\n", SDL_GetGamepadName(gamepad));
                    } else {
                        open_first_gamepad();
                    }
                }
            } else if (ev.type == SDL_EVENT_GAMEPAD_REMOVED) {
                if (gamepad && ev.gdevice.which == gamepad_id) {
                    std::printf("[psp_gfx] Gamepad disconnected\n");
                    close_gamepad();
                    open_first_gamepad();
                }
            }
        }
        {
            int sync_num_keys = 0;
            const bool* sync_keys = SDL_GetKeyboardState(&sync_num_keys);
            if (sync_keys != nullptr) {
                const size_t limit = std::min(key_down.size(), static_cast<size_t>(sync_num_keys));
                for (size_t i = 0; i < limit; ++i) {
                    key_down[i] = sync_keys[i];
                }
            }
            const SDL_MouseButtonFlags mstate_sync = SDL_GetMouseState(nullptr, nullptr);
            if ((mstate_sync & SDL_BUTTON_LMASK) == 0) {
                mouse_lmb_down             = false;
                suppress_lmb_until_release = false;
            }
            if ((mstate_sync & SDL_BUTTON_RMASK) == 0) {
                mouse_rmb_down             = false;
                suppress_rmb_until_release = false;
            }
        }
        SDL_UpdateGamepads();
        const SceneMode post_scene = current_scene_mode();
        const bool win_rel = (window != nullptr) && SDL_GetWindowRelativeMouseMode(window);
        if (!win_rel && relative_mouse_mode) {
            relative_mouse_mode = false;
            reset_mouse_look_state();
        }
        if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD &&
            post_scene != SceneMode::IN_GAME_TPS && relative_mouse_mode) {
            set_relative_mouse_mode(false);
        }
        if (cfg.control_profile == ControlProfile::MODERN_KBM_GAMEPAD &&
            relative_mouse_mode && win_rel && post_scene == SceneMode::IN_GAME_TPS) {
            float rx = 0.0f;
            float ry = 0.0f;
            SDL_GetRelativeMouseState(&rx, &ry);
            if (std::isfinite(rx)) raw_mouse_dx = std::clamp(raw_mouse_dx + rx, -2000.0f, 2000.0f);
            if (std::isfinite(ry)) raw_mouse_dy = std::clamp(raw_mouse_dy + ry, -2000.0f, 2000.0f);
        } else {
            SDL_GetRelativeMouseState(nullptr, nullptr);
            raw_mouse_dx = 0.0f;
            raw_mouse_dy = 0.0f;
        }
    }
};

GfxBackend::GfxBackend() : impl_(std::make_unique<Impl>()) {}
GfxBackend::~GfxBackend() { shutdown(); }

bool GfxBackend::init(const GfxConfig& cfg) {
    if (impl_->initialized) return true;
    impl_->cfg = cfg;
    impl_->cfg.mouse_sensitivity = Impl::clamp_sensitivity(cfg.mouse_sensitivity);
    impl_->cfg.gamepad_deadzone  = Impl::clamp_deadzone(cfg.gamepad_deadzone);
    impl_->quit_requested = false;
    impl_->last_input_ns = 0;
    impl_->last_poll_ns = 0;
    impl_->relative_mouse_mode = false;
    impl_->user_unlocked_mouse = false;
    impl_->esc_consumed_capture = false;
    impl_->key_down.fill(false);
    impl_->key_pending_press.fill(false);
    impl_->key_latch_min_until_ns.fill(0);
    impl_->key_latch_until_ns.fill(0);
    impl_->last_frame_used_ge = false;
    impl_->last_frame_has_depth_3d = false;
    impl_->last_frame_3d_verts = 0;
    impl_->last_frame_persp_verts = 0;
    impl_->last_frame_letterbox = false;
    impl_->last_frame_hud_active = false;
    impl_->hud_confirm_frames = 0;
    impl_->hud_absent_frames = 0;
    impl_->mouse_unlock_settle_until_ns = 0;
    impl_->cutscene_entry_settle_until_ns = SDL_GetTicksNS() + 40'000'000ULL;
    impl_->last_frame_pause_overlay = false;
    impl_->pause_saw_overlay = false;
    impl_->pause_overlay_clear_frames = 0;
    impl_->last_frame_modal_ui = false;
    impl_->modal_ui_confirm_frames = 0;
    impl_->modal_ui_absent_frames = 0;
    impl_->mpeg_active_until_frame = 0;
    impl_->mpeg_active_until_ns = 0;
    impl_->mpeg_last_notify_ns = 0;
    impl_->no_ge_present_streak = 0;
    impl_->no_ge_wait_streak = 0;
    impl_->clear_ge_color_on_next_draw = false;
    impl_->pending_pause_start_ns = 0;
    impl_->cutscene_skip_pulse_until_ns = 0;
    impl_->cutscene_skip_hard_until_ns = 0;
    impl_->cutscene_skip_pulse_btns = 0;
    impl_->cutscene_skip_polls_left = 0;
    impl_->cutscene_skip_active_mask = 0;
    impl_->cutscene_skip_prev_mask = 0x1Fu;
    impl_->guest_sampling_analog = false;
    impl_->guest_advanced_active = false;
    impl_->guest_ctrl_ready = true;
    impl_->guest_cinematic_active = false;
    impl_->guest_zoomed_aim = false;
    impl_->title_passed = false;
    impl_->title_confirm_seen = false;
    impl_->title_confirm_frame = 0;
    impl_->pause_menu_active = false;
    impl_->pause_key_prev = false;
    impl_->pause_wait_release = false;
    impl_->skip_wait_release = true;
    impl_->back_wait_release = false;
    impl_->last_scene_mode = Impl::SceneMode::CUTSCENE;
    impl_->reset_mouse_look_state();

    if (cfg.headless) {
        impl_->clamp_internal_resolution(cfg.internal_width, cfg.internal_height,
                                         impl_->ge_render_w, impl_->ge_render_h);
        impl_->initialized = true;
        return true;
    }

    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        std::fprintf(stderr, "[psp_gfx] SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }

    if (Impl::background_run()) impl_->cfg.fullscreen = false;
    const SDL_WindowFlags win_flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE |
        (impl_->cfg.fullscreen ? SDL_WINDOW_FULLSCREEN : 0u) |
        (Impl::background_run() ? (SDL_WINDOW_HIDDEN | SDL_WINDOW_NOT_FOCUSABLE | SDL_WINDOW_UTILITY) : 0u);
    impl_->window = SDL_CreateWindow(
        cfg.title ? cfg.title : "Syphon Filter: Dark Mirror",
        static_cast<int>(cfg.window_width),
        static_cast<int>(cfg.window_height),
        win_flags);
    if (!impl_->window) {
        std::fprintf(stderr, "[psp_gfx] SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return false;
    }
    if (impl_->cfg.fullscreen) {
        SDL_SetWindowFullscreen(impl_->window, true);
    }
    impl_->show_window();

    if (!impl_->init_vulkan_instance()) { shutdown(); return false; }
    if (!SDL_Vulkan_CreateSurface(impl_->window, impl_->instance, nullptr, &impl_->surface)) {
        std::fprintf(stderr, "[psp_gfx] SDL_Vulkan_CreateSurface failed: %s\n", SDL_GetError());
        shutdown();
        return false;
    }
    if (!impl_->init_device()) { shutdown(); return false; }
    if (!impl_->create_swapchain()) { shutdown(); return false; }

    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = impl_->gfx_family;
    vkCreateCommandPool(impl_->device, &cpi, nullptr, &impl_->cmd_pool);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = impl_->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kMaxFramesInFlight;
    vkAllocateCommandBuffers(impl_->device, &cbai, impl_->cmd_bufs.data());

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        vkCreateSemaphore(impl_->device, &sci, nullptr, &impl_->img_avail_sems[i]);
        vkCreateSemaphore(impl_->device, &sci, nullptr, &impl_->render_done_sems[i]);
        vkCreateFence(impl_->device, &fci, nullptr, &impl_->in_flight_fences[i]);
    }

    if (!impl_->init_pipelines_and_targets()) { shutdown(); return false; }

    impl_->open_first_gamepad();
    if (impl_->cfg.fullscreen) {
        SDL_SetWindowFullscreen(impl_->window, true);
    }
    impl_->show_window();
    if (impl_->cfg.fullscreen) {
        int pw = 0, ph = 0;
        SDL_GetWindowSizeInPixels(impl_->window, &pw, &ph);
        if (pw > 0 && ph > 0 &&
            (static_cast<uint32_t>(pw) != impl_->swapchain_ext.width ||
             static_cast<uint32_t>(ph) != impl_->swapchain_ext.height)) {
            impl_->recreate_swapchain();
        }
    }
    SDL_PumpEvents();
    impl_->initialized = true;
    std::printf("[psp_gfx] Initialized SDL3 + Vulkan (window=%ux%u, ge=%ux%u [%.2fx])\n",
                impl_->swapchain_ext.width, impl_->swapchain_ext.height,
                impl_->ge_render_w, impl_->ge_render_h,
                static_cast<double>(impl_->ge_render_w) / static_cast<double>(kPspWidth));
    return true;
}

void GfxBackend::shutdown() {
    if (!impl_) return;
    if (impl_->cfg.headless) {
        impl_->initialized = false;
        return;
    }

    if (impl_->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(impl_->device);

        for (auto& [k, ct] : impl_->tex_cache) {
            if (ct.sampler != VK_NULL_HANDLE) vkDestroySampler(impl_->device, ct.sampler, nullptr);
            if (ct.view != VK_NULL_HANDLE) vkDestroyImageView(impl_->device, ct.view, nullptr);
            if (ct.image != VK_NULL_HANDLE) vkDestroyImage(impl_->device, ct.image, nullptr);
            if (ct.memory != VK_NULL_HANDLE) vkFreeMemory(impl_->device, ct.memory, nullptr);
        }
        impl_->flush_retired_textures(true);
        impl_->pending_tex_uploads.clear();
        impl_->pending_tex_bytes.clear();
        impl_->tex_cache.clear();
        for (auto& slab : impl_->tex_slabs) {
            if (slab.mem != VK_NULL_HANDLE) {
                vkFreeMemory(impl_->device, slab.mem, nullptr);
                slab.mem = VK_NULL_HANDLE;
            }
        }
        impl_->tex_slabs.clear();

        for (auto& [fbp, rt] : impl_->offscreen_rts) {
            impl_->destroy_gpu_rt(rt);
        }
        impl_->offscreen_rts.clear();
        impl_->flush_retired_rts(true);
        for (auto& smp : impl_->shared_ge_samplers) {
            if (smp != VK_NULL_HANDLE) {
                vkDestroySampler(impl_->device, smp, nullptr);
                smp = VK_NULL_HANDLE;
            }
        }

        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            if (impl_->tex_staging_bufs[fi] != VK_NULL_HANDLE) {
                vkUnmapMemory(impl_->device, impl_->tex_staging_mems[fi]);
                vkDestroyBuffer(impl_->device, impl_->tex_staging_bufs[fi], nullptr);
                vkFreeMemory(impl_->device, impl_->tex_staging_mems[fi], nullptr);
                impl_->tex_staging_bufs[fi] = VK_NULL_HANDLE;
            }
            impl_->destroy_ge_ib(fi);
            if (impl_->ge_vbs[fi] != VK_NULL_HANDLE) {
                vkUnmapMemory(impl_->device, impl_->ge_vb_mems[fi]);
                vkDestroyBuffer(impl_->device, impl_->ge_vbs[fi], nullptr);
                vkFreeMemory(impl_->device, impl_->ge_vb_mems[fi], nullptr);
                impl_->ge_vbs[fi] = VK_NULL_HANDLE;
            }
        }
        impl_->stop_pipeline_warmup();
        for (auto& [k, p] : impl_->ge_pipelines) vkDestroyPipeline(impl_->device, p, nullptr);
        impl_->ge_pipelines.clear();
        if (impl_->ge_pipe_cache != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(impl_->device, impl_->ge_pipe_cache, nullptr);
            impl_->ge_pipe_cache = VK_NULL_HANDLE;
        }
        if (impl_->ge_vert_mod != VK_NULL_HANDLE) vkDestroyShaderModule(impl_->device, impl_->ge_vert_mod, nullptr);
        if (impl_->ge_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(impl_->device, impl_->ge_frag_mod, nullptr);
        if (impl_->ge_pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, impl_->ge_pipe_layout, nullptr);
        impl_->destroy_ge_targets();
        impl_->ge_color_desc = VK_NULL_HANDLE;
        impl_->ge_main_rt_descs.fill(VK_NULL_HANDLE);
        impl_->ge_main_snap_descs.fill(VK_NULL_HANDLE);
        if (impl_->ge_render_pass_clear_cd != VK_NULL_HANDLE) {
            vkDestroyRenderPass(impl_->device, impl_->ge_render_pass_clear_cd, nullptr);
            impl_->ge_render_pass_clear_cd = VK_NULL_HANDLE;
        }
        if (impl_->ge_render_pass_clear != VK_NULL_HANDLE) {
            vkDestroyRenderPass(impl_->device, impl_->ge_render_pass_clear, nullptr);
            impl_->ge_render_pass_clear = VK_NULL_HANDLE;
        }
        if (impl_->ge_render_pass != VK_NULL_HANDLE) {
            vkDestroyRenderPass(impl_->device, impl_->ge_render_pass, nullptr);
            impl_->ge_render_pass = VK_NULL_HANDLE;
        }

        if (impl_->shot_buf != VK_NULL_HANDLE) vkDestroyBuffer(impl_->device, impl_->shot_buf, nullptr);
        if (impl_->shot_mem != VK_NULL_HANDLE) vkFreeMemory(impl_->device, impl_->shot_mem, nullptr);
        impl_->shot_buf = VK_NULL_HANDLE;
        impl_->shot_mem = VK_NULL_HANDLE;
        impl_->shot_cap = 0;
        if (impl_->cpu_fb_staging != VK_NULL_HANDLE) {
            vkUnmapMemory(impl_->device, impl_->cpu_fb_stag_mem);
            vkDestroyBuffer(impl_->device, impl_->cpu_fb_staging, nullptr);
            vkFreeMemory(impl_->device, impl_->cpu_fb_stag_mem, nullptr);
            impl_->cpu_fb_staging = VK_NULL_HANDLE;
        }
        if (impl_->cpu_fb_view != VK_NULL_HANDLE) vkDestroyImageView(impl_->device, impl_->cpu_fb_view, nullptr);
        if (impl_->cpu_fb_image != VK_NULL_HANDLE) vkDestroyImage(impl_->device, impl_->cpu_fb_image, nullptr);
        if (impl_->cpu_fb_mem != VK_NULL_HANDLE) vkFreeMemory(impl_->device, impl_->cpu_fb_mem, nullptr);

        if (impl_->blit_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(impl_->device, impl_->blit_pipeline, nullptr);
        if (impl_->blit_pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, impl_->blit_pipe_layout, nullptr);
        if (impl_->blit_sampler != VK_NULL_HANDLE) vkDestroySampler(impl_->device, impl_->blit_sampler, nullptr);
        if (impl_->desc_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(impl_->device, impl_->desc_pool, nullptr);
        if (impl_->tex_desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl_->device, impl_->tex_desc_layout, nullptr);

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            if (impl_->img_avail_sems[i] != VK_NULL_HANDLE) vkDestroySemaphore(impl_->device, impl_->img_avail_sems[i], nullptr);
            if (impl_->render_done_sems[i] != VK_NULL_HANDLE) vkDestroySemaphore(impl_->device, impl_->render_done_sems[i], nullptr);
            if (impl_->in_flight_fences[i] != VK_NULL_HANDLE) vkDestroyFence(impl_->device, impl_->in_flight_fences[i], nullptr);
        }
        if (impl_->cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(impl_->device, impl_->cmd_pool, nullptr);

        impl_->destroy_swapchain();
        if (impl_->swap_render_pass != VK_NULL_HANDLE) vkDestroyRenderPass(impl_->device, impl_->swap_render_pass, nullptr);
        vkDestroyDevice(impl_->device, nullptr);
        impl_->device = VK_NULL_HANDLE;
    }

    if (impl_->surface != VK_NULL_HANDLE && impl_->instance != VK_NULL_HANDLE) {
        SDL_Vulkan_DestroySurface(impl_->instance, impl_->surface, nullptr);
        impl_->surface = VK_NULL_HANDLE;
    }
    if (impl_->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(impl_->instance, nullptr);
        impl_->instance = VK_NULL_HANDLE;
    }
    impl_->close_gamepad();
    impl_->set_relative_mouse_mode(false);
    if (impl_->window) {
        if (impl_->cfg.fullscreen) {
            SDL_SetWindowFullscreen(impl_->window, false);
            SDL_SyncWindow(impl_->window);
        }
        SDL_DestroyWindow(impl_->window);
        impl_->window = nullptr;
        SDL_Quit();
    }
    impl_->initialized = false;
}

bool GfxBackend::is_initialized() const noexcept { return impl_->initialized; }

bool GfxBackend::poll_events() {
    if (!impl_->initialized || impl_->cfg.headless) return !impl_->quit_requested;
    const uint64_t now_ns = SDL_GetTicksNS();
    impl_->last_poll_ns = now_ns;
    impl_->drain_events(now_ns);
    impl_->update_input(now_ns, false);
    return !impl_->quit_requested;
}

void GfxBackend::sample_ctrl_input(bool consume_latches) {
    if (!impl_->initialized || impl_->cfg.headless) return;
    const uint64_t now_ns = SDL_GetTicksNS();
    impl_->last_poll_ns = now_ns;
    impl_->drain_events(now_ns);
    if (consume_latches ||
        impl_->last_aim_step_ns == 0 ||
        (now_ns > impl_->last_aim_step_ns && (now_ns - impl_->last_aim_step_ns) >= 16'000'000ULL)) {
        impl_->step_look_aim(now_ns);
    }
    impl_->update_input(now_ns, consume_latches);
}

void GfxBackend::notify_mpeg_video_active(bool active) noexcept {
    if (!impl_) return;
    if (!active) {
        impl_->mpeg_active_until_frame = 0;
        impl_->mpeg_active_until_ns    = 0;
        return;
    }
    const uint64_t now_ns = SDL_GetTicksNS();
    impl_->mpeg_last_notify_ns    = now_ns;
    impl_->mpeg_active_until_frame = impl_->total_frames + 12u;
    impl_->mpeg_active_until_ns    = now_ns + 450'000'000ULL;
}

void GfxBackend::set_ctrl_runtime_state(bool sampling_analog, bool guest_advanced_active,
                                        bool guest_ctrl_ready, bool guest_cinematic_active,
                                        bool guest_zoomed_aim, float guest_pad_deadzone) noexcept {
    if (!impl_) return;
    impl_->guest_sampling_analog  = sampling_analog;
    impl_->guest_advanced_active  = guest_advanced_active;
    impl_->guest_ctrl_ready       = guest_ctrl_ready;
    impl_->guest_cinematic_active = guest_cinematic_active;
    impl_->guest_zoomed_aim       = guest_zoomed_aim;
    impl_->guest_pad_deadzone     = std::clamp(guest_pad_deadzone, 0.0f, 64.0f);
}

GfxBackend::PromptWords GfxBackend::prompt_words() const {
    PromptWords w;
    if (!impl_ || impl_->cfg.control_profile == ControlProfile::PSP_ORIGINAL) return w;
    w.active  = impl_->current_scene_mode() != Impl::SceneMode::IN_GAME_TPS;
    w.gamepad = impl_->prompt_uses_gamepad();
    if (!w.active) return w;
    if (w.gamepad) {
        w.cross_a = impl_->prompt_action_name(BindAction::MENU_CONFIRM, true) == "pad_a";
    } else {
        const std::string key = impl_->prompt_action_name(BindAction::MAP_OBJECTIVES, false);
        if (key.size() == 5u && key.rfind("key_", 0) == 0) {
            w.map_key = static_cast<char>(std::toupper(static_cast<unsigned char>(key[4])));
        }
    }
    return w;
}

void GfxBackend::set_guest_ui(GuestUi ui) noexcept {
    if (impl_) impl_->guest_ui = ui;
}

GfxBackend::LookInput GfxBackend::consume_look_input() noexcept {
    LookInput out{};
    if (!impl_ || !impl_->initialized) return out;
    impl_->direct_look_consumer_ns = SDL_GetTicksNS();
    out.active   = impl_->direct_look_active && is_in_game_tps();
    out.aim_held = impl_->mouse_rmb_down || impl_->debug_mouse_rmb ||
                   impl_->is_gp_bind_active(impl_->cfg.bindings[static_cast<size_t>(BindAction::AIM)].gp);
    out.gamepad  = impl_->direct_look_gamepad;
    if (out.active) {
        out.stick_x = impl_->direct_stick_x;
        out.stick_y = impl_->direct_stick_y;
        out.dx = impl_->direct_look_dx;
        out.dy = impl_->direct_look_dy;
    }
    impl_->direct_look_dx = 0.0f;
    impl_->direct_look_dy = 0.0f;
    return out;
}

void GfxBackend::debug_inject_mouse(float dx, float dy, bool rmb) noexcept {
    if (!impl_) return;
    impl_->debug_mouse_captured = true;
    impl_->debug_mouse_dx       = dx;
    impl_->debug_mouse_dy       = dy;
    impl_->debug_mouse_rmb      = rmb;
}

void GfxBackend::debug_inject_stick(float x, float y, bool aim) noexcept {
    if (!impl_) return;
    impl_->debug_stick_on  = true;
    impl_->debug_stick_x   = x;
    impl_->debug_stick_y   = y;
    impl_->debug_mouse_rmb = aim;
}

bool GfxBackend::is_in_game_tps() const noexcept {
    return impl_ && impl_->initialized &&
           (impl_->current_scene_mode() == Impl::SceneMode::IN_GAME_TPS);
}

bool GfxBackend::is_cutscene_active() const noexcept {
    return impl_ && impl_->initialized &&
           (impl_->current_scene_mode() == Impl::SceneMode::CUTSCENE);
}

const char* GfxBackend::scene_mode_name() const noexcept {
    if (!impl_ || !impl_->initialized) return "UNINIT";
    switch (impl_->current_scene_mode()) {
        case Impl::SceneMode::CUTSCENE:    return "CUTSCENE";
        case Impl::SceneMode::TITLE_START: return "TITLE_START";
        case Impl::SceneMode::MENU_UI:     return "MENU_UI";
        case Impl::SceneMode::IN_GAME_TPS: return "IN_GAME_TPS";
        default:                           return "UNKNOWN";
    }
}

bool GfxBackend::should_quit() const noexcept { return impl_->quit_requested; }
uint32_t GfxBackend::get_psp_pad_buttons() const noexcept { return impl_->pad_buttons; }
uint8_t GfxBackend::get_analog_x() const noexcept { return impl_->analog_x; }
uint8_t GfxBackend::get_analog_y() const noexcept { return impl_->analog_y; }

void GfxBackend::set_fullscreen(bool enabled) noexcept {
    impl_->set_fullscreen_impl(enabled);
}

bool GfxBackend::is_fullscreen() const noexcept {
    return impl_->cfg.fullscreen;
}

void GfxBackend::set_control_profile(ControlProfile profile) noexcept {
    impl_->set_control_profile_impl(profile);
}

ControlProfile GfxBackend::control_profile() const noexcept {
    return impl_->cfg.control_profile;
}

void GfxBackend::set_mouse_aim_mode(MouseAimMode mode) noexcept {
    if (impl_->cfg.mouse_aim_mode == mode) return;
    impl_->cfg.mouse_aim_mode = mode;
    impl_->reset_mouse_look_state();
}

MouseAimMode GfxBackend::mouse_aim_mode() const noexcept {
    return impl_->cfg.mouse_aim_mode;
}

void GfxBackend::set_mouse_sensitivity(float sensitivity) noexcept {
    impl_->cfg.mouse_sensitivity = Impl::clamp_sensitivity(sensitivity);
}

float GfxBackend::mouse_sensitivity() const noexcept {
    return Impl::clamp_sensitivity(impl_->cfg.mouse_sensitivity);
}

void GfxBackend::set_mouse_sensitivity_x(float sensitivity) noexcept {
    impl_->cfg.mouse_sensitivity_x = Impl::clamp_sensitivity(sensitivity);
}

float GfxBackend::mouse_sensitivity_x() const noexcept {
    return Impl::clamp_sensitivity(impl_->cfg.mouse_sensitivity_x);
}

void GfxBackend::set_mouse_sensitivity_y(float sensitivity) noexcept {
    impl_->cfg.mouse_sensitivity_y = Impl::clamp_sensitivity(sensitivity);
}

float GfxBackend::mouse_sensitivity_y() const noexcept {
    return Impl::clamp_sensitivity(impl_->cfg.mouse_sensitivity_y);
}

void GfxBackend::set_invert_x(bool invert) noexcept {
    impl_->cfg.invert_x = invert;
}

bool GfxBackend::invert_x() const noexcept {
    return impl_->cfg.invert_x;
}

void GfxBackend::set_invert_y(bool invert) noexcept {
    impl_->cfg.invert_y = invert;
}

bool GfxBackend::invert_y() const noexcept {
    return impl_->cfg.invert_y;
}

void GfxBackend::set_gamepad_deadzone(float deadzone) noexcept {
    impl_->cfg.gamepad_deadzone = Impl::clamp_deadzone(deadzone);
}

float GfxBackend::gamepad_deadzone() const noexcept {
    return Impl::clamp_deadzone(impl_->cfg.gamepad_deadzone);
}

void GfxBackend::set_input_bindings(const InputBindings& b) noexcept {
    impl_->cfg.bindings = b;
}

const InputBindings& GfxBackend::input_bindings() const noexcept {
    return impl_->cfg.bindings;
}

void GfxBackend::set_gamepad_rumble(uint16_t low_freq, uint16_t high_freq, uint32_t duration_ms) noexcept {
    if (!impl_->initialized || impl_->cfg.headless || !impl_->gamepad) return;
    if (!SDL_GamepadConnected(impl_->gamepad)) return;
    SDL_RumbleGamepad(impl_->gamepad, low_freq, high_freq, duration_ms);
}
uint64_t GfxBackend::frame_count() const noexcept { return impl_->total_frames; }
bool GfxBackend::ge_ever_drew() const noexcept { return impl_->ge_ever_drew; }

bool GfxBackend::set_internal_resolution(uint32_t width, uint32_t height) {
    return impl_->recreate_ge_targets(width, height);
}

uint32_t GfxBackend::internal_width() const noexcept { return impl_->ge_render_w; }
uint32_t GfxBackend::internal_height() const noexcept { return impl_->ge_render_h; }

void GfxBackend::present_framebuffer(const FramebufferDesc& fb, bool force_cpu_fb) {
    if (!impl_->initialized) return;
    poll_events();
    if (impl_->cfg.headless) {
        ++impl_->total_frames;
        impl_->ge_batches.clear();
        impl_->ge_vertices.clear();
        impl_->ge_indices.clear();
        impl_->ge_drew_this_frame = false;
        return;
    }

    impl_->no_ge_wait_streak = 0;
    if (impl_->ge_drew_this_frame && !force_cpu_fb) {
        impl_->no_ge_present_streak = 0;
        impl_->present_internal(true);
        return;
    }
    if (fb.data == nullptr) {
        impl_->no_ge_present_streak        = 0;
        impl_->ge_ever_drew                = false;
        impl_->clear_ge_color_on_next_draw = true;
        impl_->clear_cpu_fb_black();
        impl_->present_internal(false);
        return;
    }

    ++impl_->no_ge_present_streak;
    const bool has_cpu_pixels = cpu_fb_has_visible_pixels(fb);
    const bool switch_to_cpu =
        force_cpu_fb || !impl_->ge_ever_drew ||
        (impl_->no_ge_present_streak >= 2u && has_cpu_pixels) ||
        (impl_->no_ge_present_streak >= 10u);
    if (switch_to_cpu) {
        if (impl_->cpu_fb_mapped != nullptr) {
            convert_psp_fb_to_rgba8888(fb, static_cast<uint32_t*>(impl_->cpu_fb_mapped));
            impl_->cpu_fb_dirty = true;
        }
        impl_->ge_ever_drew                = false;
        impl_->clear_ge_color_on_next_draw = true;
        impl_->present_internal(false);
    } else {
        impl_->present_internal(true);
    }
}

void GfxBackend::present_frame() {
    if (!impl_->initialized) return;
    poll_events();
    if (impl_->cfg.headless) {
        ++impl_->total_frames;
        impl_->ge_batches.clear();
        impl_->ge_vertices.clear();
        impl_->ge_indices.clear();
        impl_->ge_drew_this_frame = false;
        return;
    }
    if (impl_->ge_drew_this_frame || impl_->cpu_fb_dirty || impl_->total_frames == 0) {
        impl_->no_ge_wait_streak = 0;
        impl_->present_internal(impl_->ge_drew_this_frame || impl_->ge_ever_drew);
        return;
    }
    ++impl_->no_ge_wait_streak;
    if (impl_->swapchain_dirty || (impl_->no_ge_wait_streak >= 10u && (impl_->no_ge_wait_streak % 4u) == 0u)) {
        impl_->present_internal(impl_->ge_ever_drew);
    }
}

void GfxBackend::ge_clear(bool clear_color, bool clear_depth, uint32_t color_abgr, float depth,
                          bool clear_stencil, uint8_t stencil_val) {
    if (!impl_->initialized || (!clear_color && !clear_depth && !clear_stencil)) return;
    const uint32_t effective_col = (color_abgr & 0x00FFFFFFu) | (static_cast<uint32_t>(stencil_val) << 24);
    GeDrawBatch b{};
    b.is_clear = true;
    b.clear_color = clear_color;
    b.clear_depth = clear_depth;
    b.clear_stencil = clear_stencil;
    b.clear_stencil_val = stencil_val;
    b.clear_color_abgr = effective_col;
    b.clear_depth_val = depth;
    b.rt_fbp = impl_->ge_active_rt_fbp;
    b.rt_w   = impl_->ge_active_rt_w;
    b.rt_h   = impl_->ge_active_rt_h;
    b.state  = impl_->ge_state;
    if (!clamp_scissor_to_rt(b.state, b.rt_w, b.rt_h)) return;

    const uint8_t clr_cwm = (clear_color ? 7u : 0u) | (clear_stencil ? 8u : 0u);
    if (clr_cwm != 0u && clr_cwm != 0x0Fu) {
        const uint32_t first = static_cast<uint32_t>(impl_->ge_vertices.size());
        const auto mk = [&](float x, float y) noexcept -> GeVertex {
            GeVertex v{};
            v.x = x;
            v.y = y;
            v.color = effective_col;
            return v;
        };
        const float w = static_cast<float>(b.rt_w);
        const float h = static_cast<float>(b.rt_h);
        impl_->ge_vertices.push_back(mk(0.0f, 0.0f));
        impl_->ge_vertices.push_back(mk(w,    0.0f));
        impl_->ge_vertices.push_back(mk(w,    h));
        impl_->ge_vertices.push_back(mk(0.0f, 0.0f));
        impl_->ge_vertices.push_back(mk(w,    h));
        impl_->ge_vertices.push_back(mk(0.0f, h));
        b.first_vertex = first;
        b.vertex_count = 6;
        b.pipe_key.topology = 2;
        b.pipe_key.depth_test = 0;
        b.pipe_key.depth_write = 0;
        b.pipe_key.alpha_blend = 0;
        b.pipe_key.cull_enable = 0;
        b.pipe_key.stencil_test = 0;
        b.pipe_key.color_write_mask = clr_cwm;
        b.mvp = {
            2.0f / w, 0.0f,     0.0f, 0.0f,
            0.0f,     2.0f / h, 0.0f, 0.0f,
            0.0f,     0.0f,     1.0f, 0.0f,
           -1.0f,    -1.0f,     0.0f, 1.0f
        };
    }

    impl_->ge_batches.push_back(b);
    impl_->ge_drew_this_frame = true;
    impl_->ge_ever_drew = true;
}

void GfxBackend::ge_set_matrices(const GeMatrices& matrices) {
    impl_->ge_template_valid = false;
    if (std::memcmp(impl_->ge_matrices.world.data(), matrices.world.data(), sizeof(matrices.world)) != 0 ||
        std::memcmp(impl_->ge_matrices.view.data(), matrices.view.data(), sizeof(matrices.view)) != 0 ||
        std::memcmp(impl_->ge_matrices.proj.data(), matrices.proj.data(), sizeof(matrices.proj)) != 0) {
        impl_->ge_raw_mvp_dirty   = true;
        impl_->ge_final_mvp_dirty = true;
    }
    impl_->ge_matrices = matrices;
}

void GfxBackend::ge_set_state(const GeRenderState& state) {
    impl_->ge_template_valid = false;
    if (state.x_flip != impl_->ge_cached_x_flip ||
        state.y_flip != impl_->ge_cached_y_flip ||
        state.zscale != impl_->ge_cached_zscale ||
        state.zpos   != impl_->ge_cached_zpos) {
        impl_->ge_final_mvp_dirty = true;
    }
    impl_->ge_state = state;
}

void GfxBackend::ge_set_texture(const GeTextureDesc& tex) {
    if (tex.enabled && tex.prompt != 0u) {
        GeTextureDesc sub = tex;
        sub.prompt = 0;
        if (const auto* pic = impl_->prompt_picture(tex.prompt)) {
            sub.cache_key     = pic->hash;
            sub.content_hash  = pic->hash;
            sub.rgba_pixels   = pic->rgba.data();
            sub.width         = pic->width;
            sub.height        = pic->height;
            sub.linear_filter = true;
        }
        ge_set_texture(sub);
        return;
    }
    if (tex.enabled && tex.mod != 0u) {
        GeTextureDesc sub = tex;
        sub.mod = 0;
        const auto& pic = impl_->texture_mods.get(tex.mod, (impl_->ge_render_h + kPspHeight - 1u) / kPspHeight);
        if (!pic.rgba.empty()) {
            sub.cache_key     = pic.hash;
            sub.content_hash  = pic.hash;
            sub.rgba_pixels   = pic.rgba.data();
            sub.width         = pic.width;
            sub.height        = pic.height;
            sub.linear_filter = true;
        }
        ge_set_texture(sub);
        return;
    }
    impl_->ge_template_valid = false;
    impl_->ge_bound_tex_rt_fbp = 0;
    impl_->ge_bound_tex_uv_sx  = 1.0f;
    impl_->ge_bound_tex_uv_sy  = 1.0f;
    impl_->ge_bound_tex_uv_ox  = 0.0f;
    impl_->ge_bound_tex_uv_oy  = 0.0f;
    impl_->ge_bound_tex_wrap_w = (tex.enabled && tex.linear_filter && !tex.clamp_u) ? tex.width : 0u;
    impl_->ge_bound_tex_wrap_h = (tex.enabled && tex.linear_filter && !tex.clamp_v) ? tex.height : 0u;
    if (!tex.enabled) {
        impl_->ge_tex_enabled       = false;
        impl_->ge_tex_func          = tex.tex_func;
        impl_->ge_bound_tex_key     = 0;
        impl_->ge_bound_tex_raw_key = 0;
        impl_->ge_bound_tex_hash    = 0;
        impl_->ge_bound_tex_samp_idx = 0;
        impl_->ge_bound_tex_ds      = impl_->default_white_desc;
        impl_->ge_bound_tex_marked  = true;
        return;
    }
    impl_->ge_tex_func = tex.tex_func;
    const uint8_t samp_idx = static_cast<uint8_t>((tex.clamp_u ? 1u : 0u) |
                                                  (tex.clamp_v ? 2u : 0u) |
                                                  (tex.linear_filter ? 4u : 0u));
    if (tex.rgba_pixels && tex.width > 0 && tex.height > 0 &&
        impl_->initialized && !impl_->cfg.headless) {
        const uint64_t slot_key = (tex.cache_key != 0u) ? tex.cache_key : 1ULL;
        if (impl_->ge_tex_enabled &&
            impl_->ge_bound_tex_rt_fbp == 0 &&
            impl_->ge_bound_tex_frame == impl_->total_frames &&
            impl_->ge_bound_tex_raw_key == slot_key &&
            impl_->ge_bound_tex_hash == tex.content_hash &&
            impl_->ge_bound_tex_samp_idx == samp_idx &&
            impl_->ge_bound_tex_ds != VK_NULL_HANDLE) {
            return;
        }
        VkDescriptorSet ds = impl_->default_white_desc;
        bool marked = false;
        const uint64_t actual_key = impl_->upload_texture_to_cache(
            slot_key, tex.content_hash, tex.rgba_pixels, tex.width, tex.height,
            tex.clamp_u, tex.clamp_v, tex.linear_filter, &ds, &marked);
        impl_->ge_tex_enabled        = true;
        impl_->ge_bound_tex_key      = actual_key;
        impl_->ge_bound_tex_raw_key  = slot_key;
        impl_->ge_bound_tex_hash     = tex.content_hash;
        impl_->ge_bound_tex_samp_idx = samp_idx;
        impl_->ge_bound_tex_ds       = ds;
        impl_->ge_bound_tex_marked   = marked;
        impl_->ge_bound_tex_frame    = impl_->total_frames;
    } else {
        impl_->ge_tex_enabled        = true;
        impl_->ge_bound_tex_key      = tex.cache_key;
        impl_->ge_bound_tex_raw_key  = tex.cache_key;
        impl_->ge_bound_tex_hash     = tex.content_hash;
        impl_->ge_bound_tex_samp_idx = samp_idx;
        impl_->ge_bound_tex_ds       = VK_NULL_HANDLE;
        impl_->ge_bound_tex_marked   = false;
    }
}

void GfxBackend::ge_draw_picture(const uint32_t* rgba, uint32_t stride) {
    if (!impl_->initialized || impl_->cfg.headless || rgba == nullptr || stride < kPspWidth) return;
    auto& s = *impl_;
    s.picture_pixels.resize(static_cast<size_t>(kPspWidth) * kPspHeight);
    for (uint32_t y = 0; y < kPspHeight; ++y) {
        std::memcpy(s.picture_pixels.data() + static_cast<size_t>(y) * kPspWidth,
                    rgba + static_cast<size_t>(y) * stride, kPspWidth * sizeof(uint32_t));
    }

    // The interpreter only sends what changed since its last draw, so everything touched here is put back.
    const GeRenderState   state       = s.ge_state;
    const uint32_t        rt_fbp      = s.ge_active_rt_fbp;
    const uint16_t        rt_w        = s.ge_active_rt_w;
    const uint16_t        rt_h        = s.ge_active_rt_h;
    const uint64_t        tex_key     = s.ge_bound_tex_key;
    const uint64_t        tex_raw_key = s.ge_bound_tex_raw_key;
    const uint64_t        tex_hash    = s.ge_bound_tex_hash;
    const uint8_t         tex_samp    = s.ge_bound_tex_samp_idx;
    const VkDescriptorSet tex_ds      = s.ge_bound_tex_ds;
    const uint64_t        tex_frame   = s.ge_bound_tex_frame;
    const bool            tex_enabled = s.ge_tex_enabled;
    const GeTexFunc       tex_func    = s.ge_tex_func;
    const uint32_t        tex_rt      = s.ge_bound_tex_rt_fbp;
    const uint8_t         tex_rt_cfg  = s.ge_bound_tex_sampler_cfg;
    const std::array<float, 4>    tex_uv{s.ge_bound_tex_uv_sx, s.ge_bound_tex_uv_sy, s.ge_bound_tex_uv_ox, s.ge_bound_tex_uv_oy};
    const std::array<uint32_t, 2> tex_wrap{s.ge_bound_tex_wrap_w, s.ge_bound_tex_wrap_h};

    s.ge_active_rt_fbp = 0;
    s.ge_active_rt_w   = kPspWidth;
    s.ge_active_rt_h   = kPspHeight;
    GeRenderState plain{};
    plain.through_mode = true;
    ge_set_state(plain);

    GeTextureDesc td{};
    td.enabled      = true;
    td.cache_key    = 0x4D4F56494550ull; // One texture, refilled for every picture
    td.content_hash = ++s.picture_serial;
    td.rgba_pixels  = s.picture_pixels.data();
    td.width        = kPspWidth;
    td.height       = kPspHeight;
    td.clamp_u      = true;
    td.clamp_v      = true;
    td.tex_func     = GeTexFunc::REPLACE;
    ge_set_texture(td);

    GeVertex corner[2]{};
    corner[1].x = static_cast<float>(kPspWidth);
    corner[1].y = static_cast<float>(kPspHeight);
    corner[1].u = 1.0f;
    corner[1].v = 1.0f;
    ge_draw_prim(GePrimType::SPRITES, corner, 2);

    s.ge_active_rt_fbp         = rt_fbp;
    s.ge_active_rt_w           = rt_w;
    s.ge_active_rt_h           = rt_h;
    s.ge_bound_tex_key         = tex_key;
    s.ge_bound_tex_raw_key     = tex_raw_key;
    s.ge_bound_tex_hash        = tex_hash;
    s.ge_bound_tex_samp_idx    = tex_samp;
    s.ge_bound_tex_ds          = tex_ds;
    s.ge_bound_tex_marked      = false;
    s.ge_bound_tex_frame       = tex_frame;
    s.ge_tex_enabled           = tex_enabled;
    s.ge_tex_func              = tex_func;
    s.ge_bound_tex_rt_fbp      = tex_rt;
    s.ge_bound_tex_sampler_cfg = tex_rt_cfg;
    s.ge_bound_tex_uv_sx       = tex_uv[0];
    s.ge_bound_tex_uv_sy       = tex_uv[1];
    s.ge_bound_tex_uv_ox       = tex_uv[2];
    s.ge_bound_tex_uv_oy       = tex_uv[3];
    s.ge_bound_tex_wrap_w      = tex_wrap[0];
    s.ge_bound_tex_wrap_h      = tex_wrap[1];
    ge_set_state(state);
}

void GfxBackend::ge_set_render_target(uint32_t rt_fbp, uint32_t logical_w, uint32_t logical_h) {
    impl_->ge_template_valid = false;
    if (!impl_->initialized) return;
    impl_->ge_active_rt_fbp = rt_fbp;
    impl_->canonicalize_rt_dims(rt_fbp, logical_w, logical_h, impl_->ge_active_rt_w, impl_->ge_active_rt_h);
}

void GfxBackend::ge_set_gpu_rt_texture(uint32_t rt_fbp, GeTexFunc tex_func, bool clamp_u, bool clamp_v,
                                       bool linear_filter, float uv_scale_x, float uv_scale_y,
                                       float uv_offset_x, float uv_offset_y) {
    impl_->ge_template_valid = false;
    if (!impl_->initialized || rt_fbp == 0u) return;
    impl_->ge_tex_enabled           = true;
    impl_->ge_tex_func              = tex_func;
    impl_->ge_bound_tex_rt_fbp      = rt_fbp;
    impl_->ge_bound_tex_sampler_cfg = static_cast<uint8_t>((clamp_u ? 1u : 0u) | (clamp_v ? 2u : 0u) | (linear_filter ? 4u : 0u));
    impl_->ge_bound_tex_uv_sx       = canon_zero((uv_scale_x > 0.0f) ? uv_scale_x : 1.0f);
    impl_->ge_bound_tex_uv_sy       = canon_zero((uv_scale_y > 0.0f) ? uv_scale_y : 1.0f);
    impl_->ge_bound_tex_uv_ox       = canon_zero(uv_offset_x);
    impl_->ge_bound_tex_uv_oy       = canon_zero(uv_offset_y);
    impl_->ge_bound_tex_key         = 0;
    impl_->ge_bound_tex_raw_key     = 0;
    impl_->ge_bound_tex_hash        = 0;
    impl_->ge_bound_tex_samp_idx    = 0;
    impl_->ge_bound_tex_ds          = VK_NULL_HANDLE;
    impl_->ge_bound_tex_marked      = true;
    impl_->ge_bound_tex_wrap_w      = 0u;
    impl_->ge_bound_tex_wrap_h      = 0u;
}

void GfxBackend::ge_copy_rt(uint32_t src_fbp, uint32_t sx, uint32_t sy, uint32_t w, uint32_t h,
                            uint32_t dst_fbp, uint32_t dst_w, uint32_t dst_h, uint32_t dx, uint32_t dy) {
    if (!impl_->initialized || w == 0u || h == 0u) return;
    if (src_fbp == dst_fbp && sx == dx && sy == dy) return;
    GeDrawBatch b{};
    b.is_rt_copy   = true;
    b.copy_src_fbp = src_fbp;
    b.copy_sx      = static_cast<uint16_t>(sx);
    b.copy_sy      = static_cast<uint16_t>(sy);
    b.copy_w       = static_cast<uint16_t>(w);
    b.copy_h       = static_cast<uint16_t>(h);
    b.rt_fbp       = dst_fbp;
    impl_->canonicalize_rt_dims(dst_fbp, dst_w, dst_h, b.rt_w, b.rt_h);
    b.copy_dx      = static_cast<uint16_t>(dx);
    b.copy_dy      = static_cast<uint16_t>(dy);
    impl_->ge_batches.push_back(b);
    impl_->ge_drew_this_frame = true;
    impl_->ge_ever_drew = true;
}

void GfxBackend::ge_invalidate_rt(uint32_t rt_fbp) {
    impl_->ge_template_valid = false;
    if (!impl_->initialized || rt_fbp == 0u) return;
    auto it = impl_->offscreen_rts.find(rt_fbp);
    if (it != impl_->offscreen_rts.end()) {
        impl_->retired_rts.push_back({it->second, impl_->total_frames});
        impl_->offscreen_rts.erase(it);
    }
}

uint64_t GfxBackend::device_local_vram_bytes() const noexcept {
    return impl_ ? impl_->vram_bytes : 0ull;
}

uint32_t GfxBackend::hardware_concurrency_threads() const noexcept {
    return impl_ ? impl_->hw_threads : std::max(1u, std::thread::hardware_concurrency());
}

/// Menu frames are flat panels cut into several quads whose shared edges differ by a fraction of a PSP pixel (one ends
/// at x=270.83, the next starts at 270.93). At 480x272 both land on the same pixel; at higher resolutions the fraction
/// shows as a seam and a step in the frame lines. Puts such panels back on the PSP pixel grid. Only orthographic batches
/// made entirely of axis-aligned triangles qualify, and at least one has to be panel sized, which leaves text glyphs
/// alone. On success the vertices are in NDC and the caller has to use an identity matrix.
static bool snap_flat_panels(GeVertex* v, uint32_t count, const std::array<float, 16>& m, const GeRenderState& st,
                             uint32_t wrap_w, uint32_t wrap_h) {
    constexpr float kAligned  = 0.5f;  // PSP pixels; frame pieces are modelled with a tilt of up to 0.3
    constexpr float kMinPanel = 24.0f; // the smallest frame piece (episode title cap) is 24.5 wide
    if (count < 3u || m[15] <= 0.0f || st.viewport_w <= 0.0f || st.viewport_h <= 0.0f) return false;
    const float inv_w = 1.0f / m[15];
    const float hw = st.viewport_w * 0.5f, hh = st.viewport_h * 0.5f;
    auto screen_x = [&](const GeVertex& p) { return st.viewport_x + ((m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12]) * inv_w + 1.0f) * hw; };
    auto screen_y = [&](const GeVertex& p) { return st.viewport_y + ((m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13]) * inv_w + 1.0f) * hh; };
    bool panel = false;
    for (uint32_t i = 0; i + 2u < count; i += 3u) {
        const float x[3] = {screen_x(v[i]), screen_x(v[i + 1u]), screen_x(v[i + 2u])};
        const float y[3] = {screen_y(v[i]), screen_y(v[i + 1u]), screen_y(v[i + 2u])};
        const float dx[3] = {std::fabs(x[0] - x[1]), std::fabs(x[1] - x[2]), std::fabs(x[2] - x[0])};
        const float dy[3] = {std::fabs(y[0] - y[1]), std::fabs(y[1] - y[2]), std::fabs(y[2] - y[0])};
        if (std::min({dx[0], dx[1], dx[2]}) > kAligned || std::min({dy[0], dy[1], dy[2]}) > kAligned) return false;
        panel |= std::max({dx[0], dx[1], dx[2]}) >= kMinPanel || std::max({dy[0], dy[1], dy[2]}) >= kMinPanel;
    }
    if (!panel) return false;

    // Edges that nearly line up get one common pixel, otherwise a slight tilt across a rounding limit becomes a step.
    struct Grid {
        std::array<float, 64> pos;
        uint32_t used = 0;
        float snap(float p) {
            for (uint32_t k = 0; k < used; ++k) {
                if (std::fabs(pos[k] - p) <= kAligned) return std::round(pos[k]);
            }
            if (used < pos.size()) pos[used++] = p;
            return std::round(p);
        }
    } grid_x, grid_y;
    static thread_local std::vector<std::array<float, 2>> snapped;
    snapped.resize(count);
    for (uint32_t i = 0; i < count; ++i) snapped[i] = {grid_x.snap(screen_x(v[i])), grid_y.snap(screen_y(v[i]))};
    for (uint32_t i = 0; i + 2u < count; i += 3u) { // a line thinner than a pixel must not vanish
        for (uint32_t a = 0; a < 2u; ++a) {
            if (snapped[i][a] == snapped[i + 1u][a] && snapped[i][a] == snapped[i + 2u][a]) return false;
        }
    }

    // A repeating texture blends in its opposite edge within half a texel of the border. The PSP never samples that
    // close at 480x272, higher resolutions do and draw it as a faint line along the piece. Borders outside the screen
    // stay as they are, moving them would only shift the picture.
    bool inset_u = wrap_w > 1u, inset_v = wrap_h > 1u;
    for (uint32_t i = 0; i < count; ++i) {
        inset_u = inset_u && v[i].u >= -0.002f && v[i].u <= 1.002f;
        inset_v = inset_v && v[i].v >= -0.002f && v[i].v <= 1.002f;
    }
    const float tu = inset_u ? 0.5f / static_cast<float>(wrap_w) : 0.0f;
    const float tv = inset_v ? 0.5f / static_cast<float>(wrap_h) : 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        const float sz = (m[2] * v[i].x + m[6] * v[i].y + m[10] * v[i].z + m[14]) * inv_w;
        v[i].x = (snapped[i][0] - st.viewport_x) / hw - 1.0f;
        v[i].y = (snapped[i][1] - st.viewport_y) / hh - 1.0f;
        v[i].z = sz;
        const bool on_x = snapped[i][0] > st.viewport_x && snapped[i][0] < st.viewport_x + st.viewport_w;
        const bool on_y = snapped[i][1] > st.viewport_y && snapped[i][1] < st.viewport_y + st.viewport_h;
        if (inset_u && on_x) v[i].u = std::clamp(v[i].u, tu, 1.0f - tu);
        if (inset_v && on_y) v[i].v = std::clamp(v[i].v, tv, 1.0f - tv);
    }
    return true;
}

void GfxBackend::ge_draw_prim(GePrimType type, const GeVertex* vertices, uint32_t vertex_count) {
    if (!impl_->initialized || !vertices || vertex_count == 0) return;

    uint8_t topo = 2; // TRIANGLE_LIST
    size_t reserve_extra = vertex_count;
    switch (type) {
        case GePrimType::POINTS:
            topo = 0;
            break;
        case GePrimType::LINES:
            topo = 1;
            break;
        case GePrimType::LINE_STRIP:
            topo = 1;
            reserve_extra = (vertex_count > 1u) ? static_cast<size_t>(vertex_count - 1u) * 2u : 0u;
            break;
        case GePrimType::TRIANGLES:
            topo = 2;
            break;
        case GePrimType::TRIANGLE_STRIP:
        case GePrimType::TRIANGLE_FAN:
            topo = 2;
            reserve_extra = (vertex_count > 2u) ? static_cast<size_t>(vertex_count - 2u) * 3u : 0u;
            break;
        case GePrimType::SPRITES:
            topo = 2;
            reserve_extra = static_cast<size_t>(vertex_count / 2u) * 6u;
            break;
    }
    if (reserve_extra == 0u) return;

    // Everything in a batch except its vertices depends only on the GE state, so runs of small draws with no state
    // change in between (most of the level geometry) share one prepared batch.
    GeDrawBatch b;
    if (impl_->ge_template_valid && impl_->ge_template_type == type && impl_->ge_template_frame == impl_->total_frames) {
        if (impl_->ge_template_pruned) return;
        b = impl_->ge_template;
    } else {
        impl_->ge_template_valid  = true;
        impl_->ge_template_pruned = true; // unless the state survives the early returns below
        impl_->ge_template_type   = type;
        impl_->ge_template_frame  = impl_->total_frames;

        b.is_clear = false;
        b.rt_fbp   = impl_->ge_active_rt_fbp;
        b.rt_w     = impl_->ge_active_rt_w;
        b.rt_h     = impl_->ge_active_rt_h;
        b.state    = impl_->ge_state;
        if (!clamp_scissor_to_rt(b.state, b.rt_w, b.rt_h)) return;

        // Canonicalize alpha test & prune impossible draws
        b.state.alpha_func &= 7u;
        if (b.state.alpha_test) {
            if (b.state.alpha_func == 0u) {
                return;
            } else if (b.state.alpha_func == 1u) {
                b.state.alpha_test = false;
            } else if (b.state.alpha_mask == 0u) {
                if (b.state.alpha_func == 2u || b.state.alpha_func == 5u || b.state.alpha_func == 7u) {
                    b.state.alpha_test = false;
                } else {
                    return;
                }
            } else {
                b.state.alpha_ref &= b.state.alpha_mask;
            }
        }
        if (!b.state.alpha_test) {
            b.state.alpha_func = 1u;
            b.state.alpha_ref  = 0u;
            b.state.alpha_mask = 0xFFu;
        }

        // Canonicalize color test & prune impossible draws
        b.state.color_func &= 3u;
        b.state.color_mask &= 0x00FFFFFFu;
        b.state.color_ref  &= 0x00FFFFFFu;
        if (b.state.color_test) {
            if (b.state.color_func == 0u) {
                return;
            } else if (b.state.color_func == 1u) {
                b.state.color_test = false;
            } else if (b.state.color_mask == 0u) {
                if (b.state.color_func == 2u) {
                    b.state.color_test = false;
                } else {
                    return;
                }
            } else {
                b.state.color_ref &= b.state.color_mask;
            }
        }
        if (!b.state.color_test) {
            b.state.color_func = 1u;
            b.state.color_ref  = 0u;
            b.state.color_mask = 0x00FFFFFFu;
        }

        // Canonicalize GePipelineKey
        b.pipe_key.topology    = topo;
        b.pipe_key.depth_test  = b.state.depth_test ? 1u : 0u;
        b.pipe_key.depth_write = (b.state.depth_test && b.state.depth_write) ? 1u : 0u;
        b.pipe_key.depth_func  = b.pipe_key.depth_test ? static_cast<uint8_t>(b.state.depth_func & 7u) : 1u;
        b.pipe_key.alpha_blend = b.state.alpha_blend ? 1u : 0u;
        if (b.pipe_key.alpha_blend) {
            b.pipe_key.blend_op  = static_cast<uint8_t>(b.state.blend_op & 7u);
            b.pipe_key.blend_src = static_cast<uint8_t>(b.state.blend_src & 0xFu);
            b.pipe_key.blend_dst = static_cast<uint8_t>(b.state.blend_dst & 0xFu);
            if (b.pipe_key.blend_op == 3u || b.pipe_key.blend_op == 4u) {
                b.pipe_key.blend_src    = 0u;
                b.pipe_key.blend_dst    = 0u;
                b.pipe_key.fix_src_mode = 0u;
                b.pipe_key.fix_dst_mode = 0u;
            } else {
                auto classify_fix = [](uint32_t c) noexcept -> uint8_t {
                    c &= 0x00FFFFFFu;
                    if (c == 0u) return 0u;
                    if (c == 0x00FFFFFFu) return 1u;
                    return 2u;
                };
                b.pipe_key.fix_src_mode = (b.pipe_key.blend_src == 10u) ? classify_fix(b.state.blend_fix_a) : 0u;
                b.pipe_key.fix_dst_mode = (b.pipe_key.blend_dst == 10u) ? classify_fix(b.state.blend_fix_b) : 0u;
                if (b.pipe_key.blend_src == 10u && b.pipe_key.blend_dst == 10u &&
                    b.pipe_key.fix_src_mode == 2u && b.pipe_key.fix_dst_mode == 2u) {
                    const uint32_t fa = b.state.blend_fix_a & 0x00FFFFFFu;
                    const uint32_t fb = b.state.blend_fix_b & 0x00FFFFFFu;
                    if (fb == ((~fa) & 0x00FFFFFFu)) {
                        b.pipe_key.fix_dst_mode = 3u;
                    } else if (fa != fb) {
                        b.pipe_key.fix_src_mode = 1u;
                        b.fix_a_premul = true;
                    }
                }
            }
        } else {
            b.pipe_key.blend_op     = 0u;
            b.pipe_key.blend_src    = 4u;
            b.pipe_key.blend_dst    = 5u;
            b.pipe_key.fix_src_mode = 0u;
            b.pipe_key.fix_dst_mode = 0u;
        }

        const bool st_en = b.state.stencil_test && impl_->ge_has_stencil;
        b.pipe_key.stencil_test = st_en ? 1u : 0u;
        if (st_en) {
            b.pipe_key.stencil_func       = static_cast<uint8_t>(b.state.stencil_func & 7u);
            b.pipe_key.stencil_ref        = b.state.stencil_ref;
            b.pipe_key.stencil_mask       = b.state.stencil_mask;
            b.pipe_key.stencil_write_mask = b.state.stencil_write_mask;
            b.pipe_key.stencil_sfail      = static_cast<uint8_t>(b.state.stencil_sfail & 7u);
            b.pipe_key.stencil_zfail      = static_cast<uint8_t>(b.state.stencil_zfail & 7u);
            b.pipe_key.stencil_zpass      = static_cast<uint8_t>(b.state.stencil_zpass & 7u);
        } else {
            b.pipe_key.stencil_func       = 1u;
            b.pipe_key.stencil_ref        = 0u;
            b.pipe_key.stencil_mask       = 0xFFu;
            b.pipe_key.stencil_write_mask = 0u;
            b.pipe_key.stencil_sfail      = 0u;
            b.pipe_key.stencil_zfail      = 0u;
            b.pipe_key.stencil_zpass      = 0u;
        }

        b.pipe_key.cull_enable = (b.state.through_mode || type == GePrimType::SPRITES || topo != 2u)
                                     ? 0u : (b.state.cull_enable ? 1u : 0u);
        if (b.pipe_key.cull_enable) {
            const bool flips_winding = (b.state.x_flip != b.state.y_flip);
            b.pipe_key.cull_cw = (!b.state.through_mode && flips_winding)
                                     ? (b.state.cull_cw ? 0u : 1u)
                                     : (b.state.cull_cw ? 1u : 0u);
        } else {
            b.pipe_key.cull_cw = 0u;
        }
        b.pipe_key.color_write_mask = b.state.color_write_mask & 0x0Fu;

        if (b.pipe_key.color_write_mask == 0u && !b.pipe_key.depth_write && !b.pipe_key.stencil_test) {
            return;
        }

        // Canonicalize texture state
        b.tex_enabled = impl_->ge_tex_enabled;
        if (b.tex_enabled) {
            b.tex_rt_fbp = impl_->ge_bound_tex_rt_fbp;
            if (b.tex_rt_fbp != 0u) {
                b.tex_rt_sampler_cfg = impl_->ge_bound_tex_sampler_cfg;
                b.tex_rt_self_snap   = (b.tex_rt_fbp == b.rt_fbp || (b.tex_rt_fbp == 1u && b.rt_fbp == 0u));
                b.tex_key            = 0u;
                b.tex_ds             = VK_NULL_HANDLE;
                b.tex_samp_idx       = 0u;
            } else {
                b.tex_rt_sampler_cfg = 0u;
                b.tex_rt_self_snap   = false;
                b.tex_key            = impl_->ge_bound_tex_key;
                b.tex_ds             = impl_->ge_bound_tex_ds;
                b.tex_samp_idx       = impl_->ge_bound_tex_samp_idx;
                if (b.tex_key != 0u && !impl_->ge_bound_tex_marked) {
                    auto tit = impl_->tex_cache.find(b.tex_key);
                    if (tit != impl_->tex_cache.end()) {
                        tit->second.last_bound_frame = impl_->total_frames;
                        if (b.tex_ds == VK_NULL_HANDLE) {
                            b.tex_ds = impl_->get_or_alloc_cached_tex_desc(tit->second, b.tex_samp_idx);
                        }
                    }
                    impl_->ge_bound_tex_marked = true;
                }
            }
            b.tex_func    = impl_->ge_tex_func;
            b.uv_scale_x  = canon_zero(impl_->ge_bound_tex_uv_sx);
            b.uv_scale_y  = canon_zero(impl_->ge_bound_tex_uv_sy);
            b.uv_offset_x = canon_zero(impl_->ge_bound_tex_uv_ox);
            b.uv_offset_y = canon_zero(impl_->ge_bound_tex_uv_oy);
            if (b.tex_func != GeTexFunc::BLEND) {
                b.state.tex_env_color = 0u;
            }
        } else {
            b.tex_rt_fbp             = 0u;
            b.tex_rt_sampler_cfg     = 0u;
            b.tex_rt_self_snap       = false;
            b.tex_key                = 0u;
            b.tex_ds                 = impl_->default_white_desc;
            b.tex_samp_idx           = 0u;
            b.tex_func               = GeTexFunc::MODULATE;
            b.uv_scale_x             = 1.0f;
            b.uv_scale_y             = 1.0f;
            b.uv_offset_x            = 0.0f;
            b.uv_offset_y            = 0.0f;
            b.state.tex_tcc          = false;
            b.state.tex_color_double = false;
            b.state.tex_env_color    = 0u;
        }

        if (b.state.through_mode) {
            b.uv_projective = false;
            b.fog_enable    = false;
            b.fog_vw_z      = {0.0f, 0.0f, 0.0f, 1.0f};
            // Ortho 0..rt_w, 0..rt_h, 0..65535 -> Vulkan NDC (-1..1, -1..1, 0..1)
            const float inv_w = 2.0f / static_cast<float>(b.rt_w ? b.rt_w : kPspWidth);
            const float inv_h = 2.0f / static_cast<float>(b.rt_h ? b.rt_h : kPspHeight);
            b.mvp = {
                inv_w, 0.0f,  0.0f,            0.0f,
                0.0f,  inv_h, 0.0f,            0.0f,
                0.0f,  0.0f,  1.0f / 65535.0f, 0.0f,
               -1.0f, -1.0f,  0.0f,            1.0f
            };
        } else {
            if (impl_->ge_raw_mvp_dirty) {
                float vw[16];
                mat4_mul(impl_->ge_matrices.view.data(), impl_->ge_matrices.world.data(), vw);
                mat4_mul(impl_->ge_matrices.proj.data(), vw, impl_->ge_cached_raw_mvp.data());
                impl_->ge_cached_vw_z     = {vw[2], vw[6], vw[10], vw[14]};
                impl_->ge_raw_mvp_dirty   = false;
                impl_->ge_final_mvp_dirty = true;
            }
            const auto& raw_mvp = impl_->ge_cached_raw_mvp;
            b.is_persp_3d = (std::abs(raw_mvp[3]) + std::abs(raw_mvp[7]) + std::abs(raw_mvp[11])) > 1e-4f;

            const float f1 = b.state.fog_end;
            const float f2 = b.state.fog_dist;
            if (b.state.fog_enable && std::isfinite(f1) && std::isfinite(f2) && std::abs(f2) > 1e-9f) {
                b.fog_enable = true;
                const auto& vwz = impl_->ge_cached_vw_z;
                b.fog_vw_z = {
                    canon_zero(vwz[0] * f2),
                    canon_zero(vwz[1] * f2),
                    canon_zero(vwz[2] * f2),
                    canon_zero((vwz[3] + f1) * f2)
                };
            } else {
                b.fog_enable = false;
                b.fog_vw_z   = {0.0f, 0.0f, 0.0f, 1.0f};
            }

            if (impl_->ge_final_mvp_dirty ||
                b.state.x_flip != impl_->ge_cached_x_flip ||
                b.state.y_flip != impl_->ge_cached_y_flip ||
                b.state.zscale != impl_->ge_cached_zscale ||
                b.state.zpos   != impl_->ge_cached_zpos) {
                auto& fm = impl_->ge_cached_final_mvp;
                fm = raw_mvp;
                if (b.state.x_flip) {
                    fm[0]  = -fm[0];
                    fm[4]  = -fm[4];
                    fm[8]  = -fm[8];
                    fm[12] = -fm[12];
                }
                if (b.state.y_flip) {
                    fm[1]  = -fm[1];
                    fm[5]  = -fm[5];
                    fm[9]  = -fm[9];
                    fm[13] = -fm[13];
                }
                // Remap Z from OpenGL/PSP [-1, 1] via zscale/zpos to Vulkan [0, 1]
                const float zs = b.state.zscale / 65535.0f;
                const float zp = b.state.zpos   / 65535.0f;
                fm[2]  = zs * fm[2]  + zp * fm[3];
                fm[6]  = zs * fm[6]  + zp * fm[7];
                fm[10] = zs * fm[10] + zp * fm[11];
                fm[14] = zs * fm[14] + zp * fm[15];
                for (float& m : fm) m = canon_zero(m);

                impl_->ge_cached_x_flip   = b.state.x_flip;
                impl_->ge_cached_y_flip   = b.state.y_flip;
                impl_->ge_cached_zscale   = b.state.zscale;
                impl_->ge_cached_zpos     = b.state.zpos;
                impl_->ge_final_mvp_dirty = false;
            }
        }

        impl_->ge_template        = b;
        impl_->ge_template_pruned = false;
    }

    const bool can_skip_zero_a =
        batch_can_discard_zero_alpha(b) &&
        !(b.tex_enabled && b.state.tex_tcc && b.tex_func == GeTexFunc::REPLACE);

    const uint32_t first = static_cast<uint32_t>(impl_->ge_vertices.size());
    b.first_vertex = first;

    // Any vertex behind the near or w = 0 plane sends the draw through the CPU clipper below.
    bool needs_clip = false;
    if (!b.state.through_mode && type != GePrimType::SPRITES && topo == 2u && reserve_extra >= 3u) {
        const auto& m = impl_->ge_cached_raw_mvp;
        const float c0 = m[2] + m[3], c1 = m[6] + m[7], c2 = m[10] + m[11], c3 = m[14] + m[15];
        for (uint32_t k = 0; k < vertex_count; ++k) {
            const GeVertex& v = vertices[k];
            const float near_d = c0 * v.x + c1 * v.y + c2 * v.z + c3;
            const float cw     = m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15];
            if (near_d < 0.0f || cw < 1e-4f) {
                needs_clip = true;
                break;
            }
        }
    }

    // 3D strips and fans that nothing below rewrites: store each vertex once and index the triangles, in the same
    // order the expanded list would have. Small blended effects stay expanded because they get baked to NDC.
    const bool bakes_effect = b.pipe_key.alpha_blend && !b.pipe_key.depth_write && reserve_extra <= 96u;
    if ((type == GePrimType::TRIANGLE_STRIP || type == GePrimType::TRIANGLE_FAN) && vertex_count >= 4u &&
        !b.state.through_mode && b.is_persp_3d && !needs_clip && !bakes_effect) {
        impl_->ge_vertices.resize(first + static_cast<size_t>(vertex_count));
        std::memcpy(impl_->ge_vertices.data() + first, vertices, vertex_count * sizeof(GeVertex));
        const size_t first_index = impl_->ge_indices.size();
        impl_->ge_indices.resize(first_index + reserve_extra);
        uint32_t* ix = impl_->ge_indices.data() + first_index;
        if (type == GePrimType::TRIANGLE_STRIP) {
            for (uint32_t i = 0; i + 2 < vertex_count; ++i, ix += 3) {
                ix[0] = first + i + (i & 1u);
                ix[1] = first + i + 1u - (i & 1u);
                ix[2] = first + i + 2u;
            }
        } else {
            for (uint32_t i = 1; i + 1 < vertex_count; ++i, ix += 3) {
                ix[0] = first;
                ix[1] = first + i;
                ix[2] = first + i + 1u;
            }
        }
        b.indexed       = true;
        b.first_index   = static_cast<uint32_t>(first_index);
        b.vertex_count  = static_cast<uint32_t>(reserve_extra);
        b.uv_projective = true;
        b.mvp           = impl_->ge_cached_final_mvp;
        if (!impl_->ge_batches.empty() && can_coalesce_ge_batches(impl_->ge_batches.back(), b)) {
            impl_->ge_batches.back().vertex_count += b.vertex_count;
        } else {
            impl_->ge_batches.push_back(b);
        }
        impl_->ge_drew_this_frame = true;
        impl_->ge_ever_drew = true;
        return;
    }

    impl_->ge_vertices.resize(first + reserve_extra);
    GeVertex* dst = impl_->ge_vertices.data() + first;

    if (type == GePrimType::SPRITES) {
        b.uv_projective = false;
        uint32_t emitted = 0u;
        if (b.state.through_mode) {
            const float sc_x0 = static_cast<float>(b.state.scissor_x);
            const float sc_y0 = static_cast<float>(b.state.scissor_y);
            const float sc_x1 = static_cast<float>(b.state.scissor_x + b.state.scissor_w);
            const float sc_y1 = static_cast<float>(b.state.scissor_y + b.state.scissor_h);
            for (uint32_t i = 0; i + 1 < vertex_count; i += 2) {
                const GeVertex& tl = vertices[i];
                const GeVertex& br = vertices[i + 1];
                if (tl.x == br.x || tl.y == br.y) continue;
                if (can_skip_zero_a && (br.color >> 24) == 0u) continue;
                const float min_x = std::min(tl.x, br.x);
                const float max_x = std::max(tl.x, br.x);
                const float min_y = std::min(tl.y, br.y);
                const float max_y = std::max(tl.y, br.y);
                if (max_x <= sc_x0 || min_x >= sc_x1 || max_y <= sc_y0 || min_y >= sc_y1) continue;
                GeVertex v00{tl.x, tl.y, br.z, br.nx, br.ny, br.nz, tl.u, tl.v, 1.0f, br.color};
                GeVertex v10{br.x, tl.y, br.z, br.nx, br.ny, br.nz, br.u, tl.v, 1.0f, br.color};
                GeVertex v11{br.x, br.y, br.z, br.nx, br.ny, br.nz, br.u, br.v, 1.0f, br.color};
                GeVertex v01{tl.x, br.y, br.z, br.nx, br.ny, br.nz, tl.u, br.v, 1.0f, br.color};
                *dst++ = v00;
                *dst++ = v10;
                *dst++ = v11;
                *dst++ = v00;
                *dst++ = v11;
                *dst++ = v01;
                emitted += 6u;
            }
            impl_->ge_vertices.resize(first + emitted);
            if (emitted == 0u) return;
            b.vertex_count = emitted;
        } else {
            const auto& fm = impl_->ge_cached_final_mvp;
            float sprite_fog_sum = 0.0f;
            uint32_t sprite_fog_cnt = 0u;
            for (uint32_t i = 0; i + 1 < vertex_count; i += 2) {
                const GeVertex& tl = vertices[i];
                const GeVertex& br = vertices[i + 1];
                if (can_skip_zero_a && (br.color >> 24) == 0u) continue;
                const float cx0 = fm[0] * tl.x + fm[4] * tl.y + fm[8]  * tl.z + fm[12];
                const float cy0 = fm[1] * tl.x + fm[5] * tl.y + fm[9]  * tl.z + fm[13];
                const float cw0 = fm[3] * tl.x + fm[7] * tl.y + fm[11] * tl.z + fm[15];
                const float cx1 = fm[0] * br.x + fm[4] * br.y + fm[8]  * br.z + fm[12];
                const float cy1 = fm[1] * br.x + fm[5] * br.y + fm[9]  * br.z + fm[13];
                const float cz1 = fm[2] * br.x + fm[6] * br.y + fm[10] * br.z + fm[14];
                const float cw1 = fm[3] * br.x + fm[7] * br.y + fm[11] * br.z + fm[15];
                if (cw0 <= 1e-5f || cw1 <= 1e-5f) continue;

                const float nx0 = cx0 / cw0;
                const float ny0 = cy0 / cw0;
                const float nx1 = cx1 / cw1;
                const float ny1 = cy1 / cw1;
                if (nx0 == nx1 || ny0 == ny1) continue;
                if (std::max(nx0, nx1) < -1.0f || std::min(nx0, nx1) > 1.0f ||
                    std::max(ny0, ny1) < -1.0f || std::min(ny0, ny1) > 1.0f) {
                    continue;
                }
                const float nz1 = std::clamp(cz1 / cw1, 0.0f, 1.0f);

                const uint32_t sprite_col = br.color;
                if (b.fog_enable) {
                    const float fog_f = std::clamp(
                        b.fog_vw_z[0] * br.x + b.fog_vw_z[1] * br.y +
                        b.fog_vw_z[2] * br.z + b.fog_vw_z[3],
                        0.0f, 1.0f);
                    sprite_fog_sum += fog_f;
                    ++sprite_fog_cnt;
                }

                GeVertex v00{nx0, ny0, nz1, br.nx, br.ny, br.nz, tl.u, tl.v, 1.0f, sprite_col};
                GeVertex v10{nx1, ny0, nz1, br.nx, br.ny, br.nz, br.u, tl.v, 1.0f, sprite_col};
                GeVertex v11{nx1, ny1, nz1, br.nx, br.ny, br.nz, br.u, br.v, 1.0f, sprite_col};
                GeVertex v01{nx0, ny1, nz1, br.nx, br.ny, br.nz, tl.u, br.v, 1.0f, sprite_col};
                *dst++ = v00;
                *dst++ = v10;
                *dst++ = v11;
                *dst++ = v00;
                *dst++ = v11;
                *dst++ = v01;
                emitted += 6u;
            }
            impl_->ge_vertices.resize(first + emitted);
            if (emitted == 0u) return;
            b.vertex_count = emitted;
            if (b.fog_enable && sprite_fog_cnt > 0u) {
                const float q_fog = std::round((sprite_fog_sum / static_cast<float>(sprite_fog_cnt)) * 64.0f) * (1.0f / 64.0f);
                if (q_fog >= 0.995f) {
                    b.fog_enable = false;
                    b.fog_vw_z   = {0.0f, 0.0f, 0.0f, 1.0f};
                } else {
                    b.fog_enable = true;
                    b.fog_vw_z   = {0.0f, 0.0f, 0.0f, canon_zero(q_fog)};
                }
            } else {
                b.fog_enable = false;
                b.fog_vw_z   = {0.0f, 0.0f, 0.0f, 1.0f};
            }
            b.mvp = {
                1.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f
            };
        }
    } else {
        switch (type) {
            case GePrimType::POINTS:
            case GePrimType::LINES:
            case GePrimType::TRIANGLES:
                std::memcpy(dst, vertices, vertex_count * sizeof(GeVertex));
                break;
            case GePrimType::LINE_STRIP:
                for (uint32_t i = 0; i + 1 < vertex_count; ++i) {
                    *dst++ = vertices[i];
                    *dst++ = vertices[i + 1];
                }
                break;
            case GePrimType::TRIANGLE_STRIP:
                for (uint32_t i = 0; i + 2 < vertex_count; ++i) {
                    if ((i & 1u) == 0u) {
                        *dst++ = vertices[i];
                        *dst++ = vertices[i + 1];
                        *dst++ = vertices[i + 2];
                    } else {
                        *dst++ = vertices[i + 1];
                        *dst++ = vertices[i];
                        *dst++ = vertices[i + 2];
                    }
                }
                break;
            case GePrimType::TRIANGLE_FAN:
                for (uint32_t i = 1; i + 1 < vertex_count; ++i) {
                    *dst++ = vertices[0];
                    *dst++ = vertices[i];
                    *dst++ = vertices[i + 1];
                }
                break;
            default:
                break;
        }
        const uint32_t added = static_cast<uint32_t>(reserve_extra);
        b.vertex_count = added;

        if (!b.state.through_mode) {
            b.uv_projective = true;
            const auto& raw_mvp = impl_->ge_cached_raw_mvp;
            if (topo == 2 && added >= 3) {
                const float m2 = raw_mvp[2], m6 = raw_mvp[6], m10 = raw_mvp[10], m14 = raw_mvp[14];
                const float m3 = raw_mvp[3], m7 = raw_mvp[7], m11 = raw_mvp[11], m15 = raw_mvp[15];
                auto clip_zw = [&](const GeVertex& v, float& cz, float& cw) noexcept {
                    cz = m2 * v.x + m6 * v.y + m10 * v.z + m14;
                    cw = m3 * v.x + m7 * v.y + m11 * v.z + m15;
                };
                if (needs_clip) {
                    struct ClipVert {
                        GeVertex v{};
                        float cz = 0.0f;
                        float cw = 1.0f;
                    };
                    auto lerp_vert = [](const ClipVert& a, const ClipVert& c, float t) noexcept -> ClipVert {
                        ClipVert o{};
                        o.v.x  = a.v.x  + (c.v.x  - a.v.x)  * t;
                        o.v.y  = a.v.y  + (c.v.y  - a.v.y)  * t;
                        o.v.z  = a.v.z  + (c.v.z  - a.v.z)  * t;
                        o.v.u  = a.v.u  + (c.v.u  - a.v.u)  * t;
                        o.v.v  = a.v.v  + (c.v.v  - a.v.v)  * t;
                        o.v.q  = a.v.q  + (c.v.q  - a.v.q)  * t;
                        o.v.nx = a.v.nx + (c.v.nx - a.v.nx) * t;
                        o.v.ny = a.v.ny + (c.v.ny - a.v.ny) * t;
                        o.v.nz = a.v.nz + (c.v.nz - a.v.nz) * t;
                        o.cz   = a.cz   + (c.cz   - a.cz)   * t;
                        o.cw   = a.cw   + (c.cw   - a.cw)   * t;
                        auto lc = [&](uint32_t sh) noexcept -> uint32_t {
                            const float ca = static_cast<float>((a.v.color >> sh) & 0xFFu);
                            const float cc = static_cast<float>((c.v.color >> sh) & 0xFFu);
                            return static_cast<uint32_t>(std::clamp(static_cast<int32_t>(ca + (cc - ca) * t + 0.5f), 0, 255));
                        };
                        o.v.color = lc(0) | (lc(8) << 8) | (lc(16) << 16) | (lc(24) << 24);
                        return o;
                    };
                    auto clip_plane = [&](ClipVert* poly, int& poly_cnt, auto&& dist_fn) {
                        if (poly_cnt < 3) { poly_cnt = 0; return; }
                        ClipVert out[16];
                        int out_cnt = 0;
                        for (int i = 0; i < poly_cnt; ++i) {
                            const ClipVert& p0 = poly[i];
                            const ClipVert& p1 = poly[(i + 1 == poly_cnt) ? 0 : (i + 1)];
                            const float d0 = dist_fn(p0);
                            const float d1 = dist_fn(p1);
                            if (d0 >= 0.0f) {
                                if (out_cnt < 16) out[out_cnt++] = p0;
                                if (d1 < 0.0f && out_cnt < 16) out[out_cnt++] = lerp_vert(p0, p1, d0 / (d0 - d1));
                            } else if (d1 >= 0.0f && out_cnt < 16) {
                                out[out_cnt++] = lerp_vert(p0, p1, d0 / (d0 - d1));
                            }
                        }
                        for (int i = 0; i < out_cnt; ++i) poly[i] = out[i];
                        poly_cnt = out_cnt;
                    };

                    auto& clipped = impl_->ge_clip_scratch;
                    clipped.clear();
                    clipped.reserve(added);
                    ClipVert poly[16];
                    for (uint32_t k = 0; k + 2 < added; k += 3) {
                        const GeVertex& p0 = impl_->ge_vertices[first + k];
                        const GeVertex& p1 = impl_->ge_vertices[first + k + 1];
                        const GeVertex& p2 = impl_->ge_vertices[first + k + 2];
                        float z0, w0, z1, w1, z2, w2;
                        clip_zw(p0, z0, w0);
                        clip_zw(p1, z1, w1);
                        clip_zw(p2, z2, w2);
                        const float n0 = z0 + w0, n1 = z1 + w1, n2 = z2 + w2;
                        const float e0 = w0 - 1e-4f, e1 = w1 - 1e-4f, e2 = w2 - 1e-4f;
                        // Fast reject triangles completely behind near/w=0 planes
                        if ((n0 < 0.0f && n1 < 0.0f && n2 < 0.0f) ||
                            (e0 < 0.0f && e1 < 0.0f && e2 < 0.0f)) {
                            continue;
                        }
                        // Fast accept triangles completely inside near/w=0 planes (zero clipping overhead)
                        if (n0 >= 0.0f && n1 >= 0.0f && n2 >= 0.0f &&
                            e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                            clipped.push_back(p0);
                            clipped.push_back(p1);
                            clipped.push_back(p2);
                            continue;
                        }
                        poly[0] = {p0, z0, w0};
                        poly[1] = {p1, z1, w1};
                        poly[2] = {p2, z2, w2};
                        int poly_cnt = 3;
                        clip_plane(poly, poly_cnt, [](const ClipVert& cv) noexcept {
                            return cv.cz + cv.cw;
                        });
                        clip_plane(poly, poly_cnt, [](const ClipVert& cv) noexcept {
                            return cv.cw - 1e-4f;
                        });
                        for (int p = 1; p + 1 < poly_cnt; ++p) {
                            clipped.push_back(poly[0].v);
                            clipped.push_back(poly[p].v);
                            clipped.push_back(poly[p + 1].v);
                        }
                    }
                    impl_->ge_vertices.resize(first + clipped.size());
                    if (!clipped.empty()) {
                        std::memcpy(impl_->ge_vertices.data() + first, clipped.data(), clipped.size() * sizeof(GeVertex));
                    }
                    b.vertex_count = static_cast<uint32_t>(clipped.size());
                    if (b.vertex_count == 0) return;
                }
            }
            b.mvp = impl_->ge_cached_final_mvp;

            if (topo == 2u && !b.is_persp_3d && !b.fog_enable && b.vertex_count <= 512u &&
                snap_flat_panels(impl_->ge_vertices.data() + first, b.vertex_count, b.mvp, b.state,
                                 impl_->ge_bound_tex_wrap_w, impl_->ge_bound_tex_wrap_h)) {
                b.mvp = {
                    1.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 1.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 1.0f
                };
            }

            // Coalesce small 3D particle/flash/tracer/effect triangle batches by baking MVP into NDC.
            if (topo == 2u && b.is_persp_3d && b.pipe_key.alpha_blend && !b.pipe_key.depth_write &&
                !b.fog_enable && !b.tex_rt_self_snap && b.vertex_count >= 3u && b.vertex_count <= 96u) {
                GeVertex* pv = impl_->ge_vertices.data() + first;
                if (can_skip_zero_a) {
                    bool all_zero_a = true;
                    for (uint32_t vi = 0; vi < b.vertex_count; ++vi) {
                        if ((pv[vi].color >> 24) != 0u) {
                            all_zero_a = false;
                            break;
                        }
                    }
                    if (all_zero_a) {
                        impl_->ge_vertices.resize(first);
                        return;
                    }
                }
                const auto& fm = impl_->ge_cached_final_mvp;
                bool can_bake = true;
                float max_cw = 0.0f;
                for (uint32_t vi = 0; vi < b.vertex_count; ++vi) {
                    const GeVertex& v = pv[vi];
                    const float cz = fm[2] * v.x + fm[6] * v.y + fm[10] * v.z + fm[14];
                    const float cw = fm[3] * v.x + fm[7] * v.y + fm[11] * v.z + fm[15];
                    if (cw <= 1e-4f || v.q <= 1e-6f) {
                        can_bake = false;
                        break;
                    }
                    const float nz = cz / cw;
                    if (nz < 0.0f || nz > 1.0f) {
                        can_bake = false;
                        break;
                    }
                    max_cw = std::max(max_cw, cw);
                }
                if (can_bake && max_cw > 1e-4f) {
                    for (uint32_t vi = 0; vi < b.vertex_count; ++vi) {
                        GeVertex& v = pv[vi];
                        const float cx = fm[0] * v.x + fm[4] * v.y + fm[8]  * v.z + fm[12];
                        const float cy = fm[1] * v.x + fm[5] * v.y + fm[9]  * v.z + fm[13];
                        const float cz = fm[2] * v.x + fm[6] * v.y + fm[10] * v.z + fm[14];
                        const float cw = fm[3] * v.x + fm[7] * v.y + fm[11] * v.z + fm[15];
                        const float inv_w = 1.0f / cw;
                        const float q_scale = max_cw * inv_w;
                        v.x = canon_zero(cx * inv_w);
                        v.y = canon_zero(cy * inv_w);
                        v.z = canon_zero(cz * inv_w);
                        v.u = v.u * q_scale;
                        v.v = v.v * q_scale;
                        v.q = v.q * q_scale;
                    }
                    b.mvp = {
                        1.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 1.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 1.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 1.0f
                    };
                }
            }
        } else {
            b.uv_projective = false;
        }
    }

    if (!impl_->ge_batches.empty() && can_coalesce_ge_batches(impl_->ge_batches.back(), b)) {
        impl_->ge_batches.back().vertex_count += b.vertex_count;
    } else {
        impl_->ge_batches.push_back(b);
    }
    impl_->ge_drew_this_frame = true;
    impl_->ge_ever_drew = true;
}

void GfxBackend::ge_flush() {
    // Batches are recorded on the next present_frame() / present_framebuffer()
}

GfxBackend& get_gfx_backend() {
    static GfxBackend instance;
    return instance;
}

} // namespace psp_gfx
