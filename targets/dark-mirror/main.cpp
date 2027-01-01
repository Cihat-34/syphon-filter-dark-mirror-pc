#include "bend_common/target_config.hpp"
#include "discord_presence.hpp"
#include "launcher_ui.hpp"
#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/aim_hook.hpp"
#include "psp_hle/audio_hle.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/ctrl_hle.hpp"
#include "psp_hle/display_hle.hpp"
#include "psp_hle/ge_hle.hpp"
#include "psp_hle/io_hle.hpp"
#include "psp_hle/iso_reader.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/prx_loader.hpp"
#include "psp_hle/recomp_abi.hpp"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_messagebox.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#if defined(SF_HAS_GENERATED)
extern void register_recomp_functions();
#endif

namespace {

constexpr uint32_t kPspNativeWidth  = 480;
constexpr uint32_t kPspNativeHeight = 272;

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool parse_uint(std::string_view sv, uint32_t& out) {
    if (sv.empty()) return false;
    for (unsigned char c : sv) {
        if (!std::isdigit(c)) return false;
    }
    const std::string s(sv);
    char* end = nullptr;
    const unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v == 0 || v > 65535ul) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_scale_spec(std::string_view raw, uint32_t& out_w, uint32_t& out_h) {
    std::string s = to_lower_ascii(raw);
    if (!s.empty() && s.back() == 'x') s.pop_back();
    uint32_t scale = 0;
    if (!parse_uint(s, scale) || scale < 1u || scale > 16u) return false;
    out_w = kPspNativeWidth * scale;
    out_h = kPspNativeHeight * scale;
    return true;
}

bool parse_res_spec(std::string_view raw, uint32_t& out_w, uint32_t& out_h) {
    const std::string s = to_lower_ascii(raw);
    if (s == "native" || s == "psp") {
        out_w = kPspNativeWidth;
        out_h = kPspNativeHeight;
        return true;
    }
    if (s == "720p") {
        out_w = 1280u;
        out_h = 726u;
        return true;
    }
    if (s == "1080p" || s == "fhd") {
        out_w = 1920u;
        out_h = 1088u;
        return true;
    }
    if (s == "2k" || s == "1440p" || s == "qhd") {
        out_w = 2560u;
        out_h = 1452u;
        return true;
    }
    if (s == "4k" || s == "2160p" || s == "uhd") {
        out_w = 3840u;
        out_h = 2176u;
        return true;
    }
    const size_t x_pos = s.find('x');
    if (x_pos != std::string::npos) {
        if (x_pos == s.size() - 1) {
            return parse_scale_spec(s, out_w, out_h);
        }
        uint32_t w = 0, h = 0;
        if (parse_uint(std::string_view(s).substr(0, x_pos), w) &&
            parse_uint(std::string_view(s).substr(x_pos + 1), h)) {
            out_w = w;
            out_h = h;
            return true;
        }
    }
    return false;
}

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

bool parse_float_ascii(std::string_view sv, float& out) {
    const std::string trimmed = trim_ascii(sv);
    if (trimmed.empty()) return false;
    char* end = nullptr;
    const float v = std::strtof(trimmed.c_str(), &end);
    if (end == trimmed.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

struct InputTuningConfig {
    psp_gfx::MouseAimMode  mouse_aim_mode      = psp_gfx::MouseAimMode::STANDARD_FACE_LOOK;
    float                  mouse_sensitivity   = 1.0f;
    float                  mouse_sensitivity_x = 1.0f;
    float                  mouse_sensitivity_y = 1.0f;
    bool                   invert_x            = false;
    bool                   invert_y            = false;
    float                  gamepad_deadzone    = 0.15f;
    float                  gamepad_sensitivity = 1.0f;
    psp_gfx::InputBindings bindings            = psp_gfx::default_input_bindings();
};

void load_input_tuning_from_ini(InputTuningConfig& cfg, const std::string& ini_path) {
    if (ini_path.empty()) return;
    std::ifstream in(ini_path);
    if (!in.is_open()) return;

    std::string line;
    while (std::getline(in, line)) {
        const std::string trimmed = trim_ascii(line);
        if (trimmed.empty() || trimmed[0] == ';' || trimmed[0] == '#' || trimmed[0] == '[') {
            continue;
        }
        const size_t eq = trimmed.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = to_lower_ascii(trim_ascii(std::string_view(trimmed).substr(0, eq)));
        const std::string val = trim_ascii(std::string_view(trimmed).substr(eq + 1));

        if (key == "mouse_aim_mode" || key == "control_direction") {
            const std::string lower_val = to_lower_ascii(val);
            if (lower_val == "analog" || lower_val == "direct_analog" ||
                lower_val == "advanced" || lower_val == "swapped") {
                cfg.mouse_aim_mode = psp_gfx::MouseAimMode::DIRECT_ANALOG;
            } else if (lower_val == "standard" || lower_val == "face" || lower_val == "normal") {
                cfg.mouse_aim_mode = psp_gfx::MouseAimMode::STANDARD_FACE_LOOK;
            }
            continue;
        }
        if (key == "invert_x" || key == "invert_y") {
            const std::string lower_val = to_lower_ascii(val);
            const bool on = (lower_val == "1" || lower_val == "true" || lower_val == "on" || lower_val == "yes");
            const bool off = (lower_val == "0" || lower_val == "false" || lower_val == "off" || lower_val == "no");
            if (on || off) {
                if (key == "invert_x") cfg.invert_x = on;
                else cfg.invert_y = on;
            }
            continue;
        }

        if (key.rfind("bind_kbm_", 0) == 0 || key.rfind("bind_gp_", 0) == 0) {
            const bool is_kbm = (key.rfind("bind_kbm_", 0) == 0);
            const std::string_view suffix = std::string_view(key).substr(is_kbm ? 9 : 8);
            for (size_t i = 0; i < static_cast<size_t>(psp_gfx::BindAction::COUNT); ++i) {
                const auto act = static_cast<psp_gfx::BindAction>(i);
                if (suffix == psp_gfx::bind_action_ini_key(act)) {
                    if (is_kbm) {
                        psp_gfx::InputBindKbm kb{};
                        if (psp_gfx::parse_kbm_bind(val, kb)) cfg.bindings[i].kbm = kb;
                    } else {
                        psp_gfx::InputBindGp gp{};
                        if (psp_gfx::parse_gp_bind(val, gp)) cfg.bindings[i].gp = gp;
                    }
                    break;
                }
            }
            continue;
        }
        float parsed = 0.0f;
        if (!parse_float_ascii(val, parsed)) continue;
        if (key == "mouse_sensitivity") {
            cfg.mouse_sensitivity = std::clamp(parsed, 0.05f, 10.0f);
        } else if (key == "mouse_sensitivity_x") {
            cfg.mouse_sensitivity_x = std::clamp(parsed, 0.05f, 10.0f);
        } else if (key == "mouse_sensitivity_y") {
            cfg.mouse_sensitivity_y = std::clamp(parsed, 0.05f, 10.0f);
        } else if (key == "gamepad_deadzone") {
            cfg.gamepad_deadzone = std::clamp(parsed, 0.0f, 0.90f);
        } else if (key == "gamepad_sensitivity") {
            cfg.gamepad_sensitivity = std::clamp(parsed, 0.1f, 5.0f);
        }
    }
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--iso <path-to-iso>] [--target <target.toml>] [--verify-iso] [--headless] [--no-launcher] [--max-yields <N>] [--res <mode>] [--res-scale <N>]\n"
                 "Options:\n"
                 "  --no-launcher       Skip pre-game launcher UI (uses sfdm_launcher.ini / CLI defaults)\n"
                 "  --res <mode>        Internal GE render resolution: native (480x272), 720p (1280x726), 1080p (1920x1088, default), 2k (2560x1452), 4k (3840x2176), Nx, or WxH\n"
                 "  --res-scale <N>     Integer GE scale factor N in [1..16] (480*N x 272*N; default: 4)\n"
                 "Environment:\n"
                 "  SF_RES              Default for --res (overridden by CLI)\n"
                 "  SF_INTERNAL_SCALE   Default for --res-scale (overridden by CLI)\n"
                 "  SF_SHOW_STATUS_HUD  1/0 to show/hide FPS & mode status HUD (saved in sfdm_launcher.ini)\n"
                 "  SF_MOUSE_AIM_MODE   standard (WASD->Lx/Ly, default) | analog (swapped direct analog)\n"
                 "  SF_CONTROL_DIRECTION normal | swapped (same as SF_MOUSE_AIM_MODE)\n"
                 "  SF_MOUSE_SENS       Master mouse sensitivity multiplier [0.05..10.0]\n"
                 "  SF_MOUSE_SENS_X     Horizontal (yaw) mouse sensitivity multiplier [0.05..10.0]\n"
                 "  SF_MOUSE_SENS_Y     Vertical (pitch) mouse sensitivity multiplier [0.05..10.0]\n"
                 "  SF_MOUSE_INVERT_X   1/0 to invert horizontal camera look\n"
                 "  SF_MOUSE_INVERT_Y   1/0 to invert vertical camera look\n"
                 "  SF_AIM_ASSIST       1/0 aim assist for mouse and gamepad (saved in sfdm_launcher.ini)\n"
                 "  SF_GAMEPAD_DEADZONE Analog stick radial deadzone [0.0..0.90]\n"
                 "Hotkeys:\n"
                 "  F4 / Shift+F4       Toggle Invert Y / Invert X camera look\n"
                 "  F5                  Toggle Control Direction (Normal WASD->Lx/Ly <-> Direct Analog)\n"
                 "  F6 / F7             Decrease / Increase mouse sensitivity\n"
                 "  F8 / F9             Toggle relative mouse capture / Switch control profile\n"
                 "  F10                 Cycle GE internal resolution (Native 480x272 -> 1080p 1920x1088 -> 2K 2560x1452 -> 4K 3840x2176)\n"
                 "  P / Enter / Start   Intentional menu confirm / cutscene skip (WASD/mouse never auto-skip)\n",
                 argv0);
}

[[maybe_unused]] void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

} // namespace

std::string path_to_utf8(const std::filesystem::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

// Read-only look at an ISO: is it there, readable, and the game this program was built from?
sfdm_launcher::IsoCheck check_game_iso(const std::string& utf8_path, const std::string& disc_id, bool want_picture) {
    using Status = sfdm_launcher::IsoCheck::Status;
    sfdm_launcher::IsoCheck out;
    if (utf8_path.empty()) return out;
    std::error_code ec;
    const std::filesystem::path path(std::u8string(utf8_path.begin(), utf8_path.end()));
    if (!std::filesystem::is_regular_file(path, ec)) {
        out.status = Status::MISSING;
        return out;
    }
    psp_hle::IsoReader    iso;
    psp_hle::ParamSfoInfo sfo;
    if (!iso.open(utf8_path) || !iso.read_param_sfo(sfo)) {
        out.status = Status::UNREADABLE;
        return out;
    }
    out.disc_id = sfo.disc_id;
    out.status  = (sfo.disc_id == disc_id) ? Status::OK : Status::WRONG_GAME;
    if (want_picture && out.status == Status::OK) iso.read_file("PSP_GAME/PIC1.PNG", out.pic1_png);
    return out;
}

// Looks for the game in the working folder, next to the executable, and one folder below each.
std::string find_game_iso(const std::string& disc_id) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> dirs{fs::current_path(ec)};
    if (const char* base = SDL_GetBasePath()) {
        const std::string b(base);
        dirs.emplace_back(std::u8string(b.begin(), b.end()));
    }
    const auto scan = [&](const fs::path& dir, std::vector<fs::path>* subdirs) -> std::string {
        std::error_code e;
        for (fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, e), end; !e && it != end; it.increment(e)) {
            std::error_code e2;
            if (it->is_directory(e2)) {
                if (subdirs) subdirs->push_back(it->path());
            } else if (to_lower_ascii(path_to_utf8(it->path().extension())) == ".iso") {
                const std::string p = path_to_utf8(it->path());
                if (check_game_iso(p, disc_id, false).status == sfdm_launcher::IsoCheck::Status::OK) return p;
            }
        }
        return {};
    };
    for (const fs::path& dir : dirs) {
        std::vector<fs::path> subdirs;
        if (std::string p = scan(dir, &subdirs); !p.empty()) return p;
        for (const fs::path& sub : subdirs) {
            if (std::string p = scan(sub, nullptr); !p.empty()) return p;
        }
    }
    return {};
}

int main(int argc, char** argv) {
    std::string iso_path;
    std::string target_path;
    bool verify_only = false;
    bool headless = false;
    bool no_launcher = false;
    bool cli_res_overridden = false;
    bool cli_fullscreen_set = false;
    bool cli_fullscreen     = false;
    uint64_t max_yields = 0;
    uint32_t internal_w = 1920u; // Default 1080p (4x PSP = 1920x1088)
    uint32_t internal_h = 1088u;

    sfdm_launcher::LauncherConfig launcher_cfg;
    if (sfdm_launcher::load_launcher_config(launcher_cfg)) {
        sfdm_launcher::resolution_to_dimensions(launcher_cfg.resolution, internal_w, internal_h);
    }

    InputTuningConfig input_tuning;
    load_input_tuning_from_ini(input_tuning, sfdm_launcher::resolve_ini_path());
    auto apply_env_float = [](const char* name, float min_v, float max_v, float& dst) {
        if (const char* env_val = std::getenv(name); env_val && *env_val) {
            float parsed = 0.0f;
            if (parse_float_ascii(env_val, parsed)) {
                dst = std::clamp(parsed, min_v, max_v);
            } else {
                std::fprintf(stderr, "[sf_dark_mirror] Ignoring invalid %s='%s'\n", name, env_val);
            }
        }
    };
    const char* env_aim = std::getenv("SF_CONTROL_DIRECTION");
    if (!env_aim || !*env_aim) env_aim = std::getenv("SF_MOUSE_AIM_MODE");
    const bool env_aim_set = (env_aim != nullptr && *env_aim != '\0');
    if (env_aim_set) {
        const std::string aim_str = to_lower_ascii(env_aim);
        if (aim_str == "analog" || aim_str == "direct_analog" ||
            aim_str == "advanced" || aim_str == "swapped") {
            input_tuning.mouse_aim_mode = psp_gfx::MouseAimMode::DIRECT_ANALOG;
        } else if (aim_str == "standard" || aim_str == "face" || aim_str == "normal") {
            input_tuning.mouse_aim_mode = psp_gfx::MouseAimMode::STANDARD_FACE_LOOK;
        } else {
            std::fprintf(stderr, "[sf_dark_mirror] Ignoring invalid control direction '%s'\n", env_aim);
        }
    }
    auto apply_env_bool = [](const char* name, bool& dst) -> bool {
        if (const char* env_val = std::getenv(name); env_val && *env_val) {
            const std::string v = to_lower_ascii(env_val);
            if (v == "1" || v == "true" || v == "on" || v == "yes") {
                dst = true;
                return true;
            }
            if (v == "0" || v == "false" || v == "off" || v == "no") {
                dst = false;
                return true;
            }
            std::fprintf(stderr, "[sf_dark_mirror] Ignoring invalid %s='%s'\n", name, env_val);
        }
        return false;
    };
    const bool env_invert_x_set = apply_env_bool("SF_MOUSE_INVERT_X", input_tuning.invert_x);
    const bool env_invert_y_set = apply_env_bool("SF_MOUSE_INVERT_Y", input_tuning.invert_y);
    bool env_fullscreen = false;
    const bool env_fullscreen_set = apply_env_bool("SF_FULLSCREEN", env_fullscreen);
    const bool env_mouse_sens_set = (std::getenv("SF_MOUSE_SENS") != nullptr);
    apply_env_float("SF_MOUSE_SENS", 0.05f, 10.0f, input_tuning.mouse_sensitivity);
    apply_env_float("SF_MOUSE_SENS_X", 0.05f, 10.0f, input_tuning.mouse_sensitivity_x);
    apply_env_float("SF_MOUSE_SENS_Y", 0.05f, 10.0f, input_tuning.mouse_sensitivity_y);
    apply_env_float("SF_GAMEPAD_DEADZONE", 0.0f, 0.90f, input_tuning.gamepad_deadzone);

    if (const char* env_res = std::getenv("SF_RES"); env_res && *env_res) {
        if (!parse_res_spec(env_res, internal_w, internal_h)) {
            std::fprintf(stderr, "[sf_dark_mirror] Ignoring invalid SF_RES='%s'\n", env_res);
        }
    }
    if (const char* env_scale = std::getenv("SF_INTERNAL_SCALE"); env_scale && *env_scale) {
        if (!parse_scale_spec(env_scale, internal_w, internal_h)) {
            std::fprintf(stderr, "[sf_dark_mirror] Ignoring invalid SF_INTERNAL_SCALE='%s'\n", env_scale);
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--iso" && i + 1 < argc) {
            iso_path = argv[++i];
        } else if (arg == "--target" && i + 1 < argc) {
            target_path = argv[++i];
        } else if (arg == "--verify-iso") {
            verify_only = true;
        } else if (arg == "--headless") {
            headless = true;
        } else if (arg == "--no-launcher") {
            no_launcher = true;
        } else if (arg == "--fullscreen") {
            cli_fullscreen_set = true;
            cli_fullscreen     = true;
        } else if (arg == "--windowed") {
            cli_fullscreen_set = true;
            cli_fullscreen     = false;
        } else if (arg == "--max-yields" && i + 1 < argc) {
            max_yields = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--res" && i + 1 < argc) {
            const char* val = argv[++i];
            if (!parse_res_spec(val, internal_w, internal_h)) {
                std::fprintf(stderr, "Invalid --res value: %s\n", val);
                print_usage(argv[0]);
                return 1;
            }
            cli_res_overridden = true;
        } else if (arg.rfind("--res=", 0) == 0) {
            const std::string_view val = arg.substr(6);
            if (!parse_res_spec(val, internal_w, internal_h)) {
                std::fprintf(stderr, "Invalid --res value: %.*s\n", static_cast<int>(val.size()), val.data());
                print_usage(argv[0]);
                return 1;
            }
            cli_res_overridden = true;
        } else if (arg == "--res-scale" && i + 1 < argc) {
            const char* val = argv[++i];
            if (!parse_scale_spec(val, internal_w, internal_h)) {
                std::fprintf(stderr, "Invalid --res-scale value: %s (expected 1..16)\n", val);
                print_usage(argv[0]);
                return 1;
            }
            cli_res_overridden = true;
        } else if (arg.rfind("--res-scale=", 0) == 0) {
            const std::string_view val = arg.substr(12);
            if (!parse_scale_spec(val, internal_w, internal_h)) {
                std::fprintf(stderr, "Invalid --res-scale value: %.*s (expected 1..16)\n",
                             static_cast<int>(val.size()), val.data());
                print_usage(argv[0]);
                return 1;
            }
            cli_res_overridden = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    bend_common::BendTargetConfig cfg = bend_common::BendTargetConfig::dark_mirror_default();
    if (!target_path.empty()) {
        std::string err;
        if (!bend_common::BendTargetConfig::load_from_toml(target_path, cfg, &err)) {
            std::fprintf(stderr, "[sf_dark_mirror] Failed to load target config: %s\n", err.c_str());
            return 1;
        }
    }

    // Which ISO: --iso, else the one chosen in the launcher, else one lying next to the game.
    if (!iso_path.empty()) {
        std::error_code ec;
        const std::filesystem::path abs = std::filesystem::absolute(std::filesystem::path(iso_path), ec);
        if (!ec) iso_path = path_to_utf8(abs);
    } else {
        iso_path = launcher_cfg.iso_path;
        if (check_game_iso(iso_path, cfg.disc_id, false).status != sfdm_launcher::IsoCheck::Status::OK) {
            if (const std::string found = find_game_iso(cfg.disc_id); !found.empty()) iso_path = found;
        }
    }

#if defined(SF_HAS_GENERATED)
    bool launcher_ran = false;
    if (!headless && !no_launcher && !verify_only) {
        launcher_cfg.iso_path = iso_path;
        const sfdm_launcher::LauncherResult launcher_res = sfdm_launcher::run_launcher_ui(
            launcher_cfg,
            [&](const std::string& path) { return check_game_iso(path, cfg.disc_id, true); },
            cfg.disc_id, cli_res_overridden);
        if (!launcher_res.should_launch) {
            std::printf("[sf_dark_mirror] Launch cancelled by user.\n");
            return 0;
        }
        launcher_cfg = launcher_res.config;
        iso_path     = launcher_cfg.iso_path;
        launcher_ran = true;
        if (!cli_res_overridden) {
            sfdm_launcher::resolution_to_dimensions(launcher_cfg.resolution, internal_w, internal_h);
        }
    }
#endif

    if (iso_path.empty()) {
        std::fprintf(stderr, "[sf_dark_mirror] No game ISO: pass --iso <path> or choose one in the launcher.\n");
        return 1;
    }

    psp_hle::IsoReader iso;
    std::string err;
    if (!iso.open(iso_path, &err)) {
        std::fprintf(stderr, "[sf_dark_mirror] ISO open failed: %s\n", err.c_str());
        return 1;
    }

    psp_hle::ParamSfoInfo sfo;
    if (!iso.read_param_sfo(sfo, &err)) {
        std::fprintf(stderr, "[sf_dark_mirror] PARAM.SFO parse failed: %s\n", err.c_str());
        return 1;
    }

    if (sfo.disc_id != cfg.disc_id) {
        std::fprintf(stderr,
                     "[sf_dark_mirror] DISC_ID mismatch: expected '%s', got '%s'\n",
                     cfg.disc_id.c_str(), sfo.disc_id.c_str());
        return 1;
    }

    auto mem = std::make_unique<psp_hle::GuestMemory>();
    psp_hle::LoadedPrx prx;
    if (!psp_hle::load_prx_from_iso(iso, cfg.boot_path, cfg.base_addr, *mem, prx, &err)) {
        std::fprintf(stderr, "[sf_dark_mirror] PRX load failed: %s\n", err.c_str());
        return 1;
    }

    for (const auto& imp : prx.imports) {
        psp_hle::register_nid_stub(imp.stub_vaddr, imp.nid, imp.library.c_str(), nullptr);
    }

    std::printf("[sf_dark_mirror] Verified BYOG ISO: DISC_ID=%s TITLE=\"%s\" CPU=%uMHz\n",
                sfo.disc_id.c_str(), sfo.title.c_str(), cfg.cpu_mhz);
    std::printf("[sf_dark_mirror] Loaded %s at 0x%08X (entry=0x%08X, relocs=%u, exports=%zu, imports=%zu)\n",
                cfg.boot_path.c_str(),
                prx.base_addr,
                prx.entry_vaddr,
                prx.relocations_applied,
                prx.exports.size(),
                prx.imports.size());

    if (verify_only) {
        return 0;
    }

#if defined(SF_HAS_GENERATED)
    if (launcher_ran || std::getenv("SF_SHOW_STATUS_HUD") == nullptr) {
        set_env_var("SF_SHOW_STATUS_HUD", launcher_cfg.hud_status ? "1" : "0");
    }
    if (launcher_ran || std::getenv("SF_AIM_ASSIST") == nullptr) {
        set_env_var("SF_AIM_ASSIST", launcher_cfg.aim_assist ? "1" : "0");
    }
    if (launcher_ran || !env_mouse_sens_set) {
        input_tuning.mouse_sensitivity = std::clamp(launcher_cfg.mouse_sensitivity, 0.05f, 10.0f);
        char sens_buf[32];
        std::snprintf(sens_buf, sizeof(sens_buf), "%.2f", static_cast<double>(input_tuning.mouse_sensitivity));
        set_env_var("SF_MOUSE_SENS", sens_buf);
    }
    if (launcher_ran || !env_invert_x_set) {
        input_tuning.invert_x = launcher_cfg.invert_x;
    }
    if (launcher_ran || !env_invert_y_set) {
        input_tuning.invert_y = launcher_cfg.invert_y;
    }
    if (launcher_ran || !env_aim_set) {
        input_tuning.mouse_aim_mode =
            (launcher_cfg.control_direction == sfdm_launcher::LauncherControlDirection::SWAPPED)
                ? psp_gfx::MouseAimMode::DIRECT_ANALOG
                : psp_gfx::MouseAimMode::STANDARD_FACE_LOOK;
    }
    input_tuning.bindings = launcher_cfg.bindings;

    // User memory starts right after the module, as on hardware. The game sizes its main heap from what is free;
    // starting at a fixed 0x09000000 withheld about 1.1 MB and later missions ran out of memory while loading.
    const uint32_t heap_start_vaddr = (prx.base_addr + prx.image_size + 0xFFu) & ~0xFFu;

    psp_hle::init_kernel_hle(heap_start_vaddr);
    psp_hle::init_io_hle(&iso);
    psp_hle::init_display_hle();
    psp_hle::init_ctrl_hle();
    psp_hle::init_audio_hle();
    psp_hle::init_ge_hle();
    psp_hle::register_kernel_hle();
    psp_hle::register_io_hle();
    psp_hle::register_display_hle();
    psp_hle::register_ctrl_hle();
    psp_hle::register_audio_hle();
    psp_hle::register_ge_hle();

    register_recomp_functions();
    psp_hle::install_aim_hooks();
    std::printf("[sf_dark_mirror] Registered %zu recompiled functions; heap_start=0x%08X; invoking module_start at 0x%08X\n",
                psp_hle::recomp_function_count(), heap_start_vaddr, prx.entry_vaddr);

    SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SYSTEM_SCALE, "0");
    SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SPEED_SCALE, "1.0");

    psp_gfx::GfxConfig gfx_cfg;
    gfx_cfg.headless            = headless;
    gfx_cfg.fullscreen          = cli_fullscreen_set
                                      ? cli_fullscreen
                                      : (launcher_ran ? launcher_cfg.fullscreen
                                                      : (env_fullscreen_set ? env_fullscreen : launcher_cfg.fullscreen));
    gfx_cfg.internal_width      = internal_w;
    gfx_cfg.internal_height     = internal_h;
    gfx_cfg.control_profile     = (launcher_cfg.controls == sfdm_launcher::LauncherControlProfile::PSP_ORIGINAL)
                                      ? psp_gfx::ControlProfile::PSP_ORIGINAL
                                      : psp_gfx::ControlProfile::MODERN_KBM_GAMEPAD;
    gfx_cfg.mouse_aim_mode      = input_tuning.mouse_aim_mode;
    gfx_cfg.mouse_sensitivity   = input_tuning.mouse_sensitivity;
    gfx_cfg.mouse_sensitivity_x = input_tuning.mouse_sensitivity_x;
    gfx_cfg.mouse_sensitivity_y = input_tuning.mouse_sensitivity_y;
    gfx_cfg.invert_x            = input_tuning.invert_x;
    gfx_cfg.invert_y            = input_tuning.invert_y;
    gfx_cfg.gamepad_deadzone    = input_tuning.gamepad_deadzone;
    gfx_cfg.gamepad_sensitivity = input_tuning.gamepad_sensitivity;
    gfx_cfg.bindings            = input_tuning.bindings;
    if (!psp_gfx::get_gfx_backend().init(gfx_cfg)) {
        std::fprintf(stderr, "[sf_dark_mirror] Failed to initialize SDL3/Vulkan graphics backend\n");
        if (!headless) {
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Syphon Filter: Dark Mirror",
                                     "Could not start the graphics. A graphics card and driver with Vulkan support are required.",
                                     nullptr);
        }
        return 1;
    }

    // Hidden test runs (SF_BACKGROUND) must not appear on the user's profile; they may name a pipe of their own.
    constexpr const char*   kDiscordAppId = "1588671663111676098"; // public id, discord.com/developers
    sfdm_discord::Presence  discord;
    if (launcher_cfg.discord_status && (std::getenv("SF_BACKGROUND") == nullptr || std::getenv("SF_DISCORD_PIPE") != nullptr)) {
        psp_hle::set_disc_open_listener([&discord](std::string_view path) { discord.on_file_opened(path); });
        discord.start(launcher_cfg.discord_app_id.empty() ? kDiscordAppId : launcher_cfg.discord_app_id,
                      launcher_cfg.language == sfdm_launcher::LauncherLanguage::TR);
    }

    psp_hle::CpuContext ctx;
    ctx.gpr[29] = 0x09FFF000u; // initial user stack top
    ctx.gpr[28] = prx.gp_vaddr;
    ctx.gpr[4]  = 0u;          // argc = 0
    ctx.gpr[5]  = 0u;          // argp = nullptr
    ctx.pc      = prx.entry_vaddr;

    psp_hle::dispatch_indirect(prx.entry_vaddr, ctx, *mem);
    std::printf("[sf_dark_mirror] module_start returned v0=0x%08X halted=%s\n",
                ctx.gpr[2], ctx.halted ? "true" : "false");

    if (!ctx.halted && !psp_gfx::get_gfx_backend().should_quit()) {
        std::printf("[sf_dark_mirror] Starting kernel scheduler (max_yields=%llu)\n",
                    static_cast<unsigned long long>(max_yields));
        psp_hle::kernel_run_scheduler(ctx, *mem, max_yields);
        std::printf("[sf_dark_mirror] Scheduler finished (halted=%s)\n",
                    ctx.halted ? "true" : "false");
    }

    psp_hle::set_disc_open_listener({});
    discord.stop();
    psp_hle::shutdown_audio_hle();
    psp_gfx::get_gfx_backend().shutdown();
    return 0;
#else
    (void)headless;
    (void)no_launcher;
    (void)cli_res_overridden;
    (void)max_yields;
    std::fprintf(stderr,
                 "[sf_dark_mirror] Built without generated/dark_mirror sources; run allegrex_recomp and reconfigure CMake.\n");
    return 1;
#endif
}
