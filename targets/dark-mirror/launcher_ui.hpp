#pragma once

#include "psp_gfx/gfx_backend.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sfdm_launcher {

enum class LauncherLanguage : uint8_t {
    EN = 0,
    TR = 1,
};

enum class LauncherResolution : uint8_t {
    NATIVE    = 0, // 480x272
    HD_720P   = 1, // 1280x726
    FHD_1080P = 2, // 1920x1088
    QHD_1440P = 3, // 2560x1452
    UHD_4K    = 4, // 3840x2176
};

enum class LauncherControlProfile : uint8_t {
    PSP_ORIGINAL       = 0,
    MODERN_KBM_GAMEPAD = 1,
};

enum class LauncherControlDirection : uint8_t {
    NORMAL  = 0, // WASD & Left Stick move (Lx/Ly); Mouse & Right Stick look
    SWAPPED = 1, // Direct Analog look on Lx/Ly; Face buttons move
};

struct LauncherConfig {
    std::string              iso_path;            // UTF-8
    LauncherLanguage         language            = LauncherLanguage::EN;
    LauncherResolution       resolution          = LauncherResolution::FHD_1080P;
    LauncherControlProfile   controls            = LauncherControlProfile::MODERN_KBM_GAMEPAD;
    bool                     hud_status          = true;
    bool                     fullscreen          = false;
    float                    mouse_sensitivity   = 1.0f;
    float                    mouse_sensitivity_x = 1.0f;
    float                    mouse_sensitivity_y = 1.0f;
    bool                     invert_x            = false;
    bool                     invert_y            = false;
    bool                     aim_assist          = true;  // mouse and gamepad
    bool                     discord_status      = true;  // mission name on the Discord profile
    std::string              discord_app_id;              // ini only, empty = built-in id
    LauncherControlDirection control_direction   = LauncherControlDirection::NORMAL;
    float                    gamepad_deadzone    = 0.15f;
    float                    gamepad_sensitivity = 1.0f; // ini only
    psp_gfx::InputBindings   bindings            = psp_gfx::default_input_bindings();
};

struct LauncherResult {
    bool           should_launch = false;
    LauncherConfig config;
};

/// What the launcher needs to know about an ISO file. The file is only ever read.
struct IsoCheck {
    enum class Status : uint8_t { NONE, MISSING, UNREADABLE, WRONG_GAME, OK };
    Status               status = Status::NONE;
    std::string          disc_id;
    std::vector<uint8_t> pic1_png;
};
using IsoChecker = std::function<IsoCheck(const std::string& utf8_path)>;

/// Resolve sfdm_launcher.ini path (working directory first, else next to executable).
std::string resolve_ini_path();

/// Load persisted launcher defaults from sfdm_launcher.ini if present.
bool load_launcher_config(LauncherConfig& out_cfg, const std::string& ini_path = {});

/// Persist launcher settings to sfdm_launcher.ini.
bool save_launcher_config(const LauncherConfig& cfg, const std::string& ini_path = {});

/// Convert LauncherResolution enum to internal GE render width/height.
void resolution_to_dimensions(LauncherResolution res, uint32_t& out_w, uint32_t& out_h) noexcept;

/// Display the 1280x720 High-DPI SDL3 pre-game launcher window and return user's choices.
/// The game can only be started with an ISO that check_iso accepts; the choice is saved to the ini at once.
/// Destroys its SDL3 window/renderer cleanly before returning.
LauncherResult run_launcher_ui(const LauncherConfig& initial_cfg,
                               const IsoChecker& check_iso,
                               const std::string& expected_disc_id,
                               bool cli_res_overridden = false);

} // namespace sfdm_launcher
