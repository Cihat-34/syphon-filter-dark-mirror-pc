#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psp_gfx {

/// PSP display / GE framebuffer pixel formats (matches SCE_DISPLAY_PIXEL_FORMAT_*).
enum class PspPixelFormat : uint32_t {
    PSM_5650 = 0, // RGB565 (16-bit)
    PSM_5551 = 1, // ABGR1555 (16-bit)
    PSM_4444 = 2, // ABGR4444 (16-bit)
    PSM_8888 = 3, // ABGR8888 (32-bit)
};

/// PSP GE primitive types (matches GU_POINTS .. GU_SPRITES).
enum class GePrimType : uint32_t {
    POINTS         = 0,
    LINES          = 1,
    LINE_STRIP     = 2,
    TRIANGLES      = 3,
    TRIANGLE_STRIP = 4,
    TRIANGLE_FAN   = 5,
    SPRITES        = 6,
};

/// PSP GE texture environment / blend function.
enum class GeTexFunc : uint32_t {
    MODULATE = 0,
    DECAL    = 1,
    BLEND    = 2,
    REPLACE  = 3,
    ADD      = 4,
};

/// Unpacked vertex passed from GE display list interpreter to Vulkan backend.
struct GeVertex {
    float    x = 0.0f;
    float    y = 0.0f;
    float    z = 0.0f;
    float    nx = 0.0f;
    float    ny = 0.0f;
    float    nz = 0.0f;
    float    u = 0.0f;
    float    v = 0.0f;
    float    q = 1.0f;
    uint32_t color = 0xFFFFFFFFu; // ABGR8888 (PSP native)
};

/// Leaves elements added by resize(n) uninitialized. Vertex buffers are resized and then fully overwritten for
/// every draw, so filling them with defaults first only burns memory bandwidth.
template <typename T>
struct NoInitAllocator : std::allocator<T> {
    template <typename U>
    struct rebind {
        using other = NoInitAllocator<U>;
    };
    NoInitAllocator() noexcept = default;
    template <typename U>
    NoInitAllocator(const NoInitAllocator<U>&) noexcept {}
    template <typename U>
    void construct(U*) noexcept {}
    template <typename U, typename A0, typename... A>
    void construct(U* p, A0&& a0, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A0>(a0), std::forward<A>(a)...);
    }
};
using GeVertexBuffer = std::vector<GeVertex, NoInitAllocator<GeVertex>>;

/// Decoded RGBA8888 texture upload descriptor for GE draws.
struct GeTextureDesc {
    bool           enabled       = false;
    uint64_t       cache_key     = 0;       // Unique key (e.g. tex_addr ^ (clut_addr << 32))
    uint64_t       content_hash  = 0;       // Precomputed FNV-1a hash of decoded pixels
    const uint32_t* rgba_pixels  = nullptr; // Decoded RGBA8888 (ABGR32) pixels, width * height
    uint32_t       width         = 0;
    uint32_t       height        = 0;
    bool           clamp_u       = false;
    bool           clamp_v       = false;
    bool           linear_filter = true;
    GeTexFunc      tex_func      = GeTexFunc::MODULATE;
    uint8_t        prompt        = 0;       // Button picture index (identify_prompt_texture), 0 = ordinary texture
    uint16_t       mod           = 0;       // Stand-in from the mods folder (find_texture_mod), 0 = none
};

/// Current GE pipeline & rasterization state.
struct GeRenderState {
    bool     through_mode  = false; // True = 2D screen-space coords (480x272), bypasses MVP
    bool     depth_test    = false;
    bool     depth_write   = true;
    uint32_t depth_func    = 2;     // GE_COMP_*: 0=NEVER,1=ALWAYS,2=EQUAL,3=NOTEQUAL,4=LESS,5=LEQUAL,6=GREATER,7=GEQUAL
    bool     alpha_test    = false;
    uint32_t alpha_func    = 0;
    uint8_t  alpha_ref     = 0;
    uint8_t  alpha_mask    = 0xFFu;
    bool     tex_tcc       = true;
    bool     tex_color_double = false;
    uint32_t tex_env_color = 0x00FFFFFFu;
    bool     color_test    = false;
    uint32_t color_func    = 0;
    uint32_t color_ref     = 0;
    uint32_t color_mask    = 0x00FFFFFFu;
    uint8_t  color_write_mask = 0x0Fu;
    bool     alpha_blend   = false;
    uint32_t blend_op      = 0;     // 0=ADD, 1=SUB, 2=REV_SUB, 3=MIN, 4=MAX, 5=ABS
    uint32_t blend_src     = 4;     // GE blend factor
    uint32_t blend_dst     = 5;     // GE blend factor
    uint32_t blend_fix_a   = 0x00FFFFFFu;
    uint32_t blend_fix_b   = 0x00000000u;
    bool     cull_enable   = false;
    bool     cull_cw       = true;
    int32_t  scissor_x     = 0;
    int32_t  scissor_y     = 0;
    int32_t  scissor_w     = 480;
    int32_t  scissor_h     = 272;
    float    viewport_x    = 0.0f;
    float    viewport_y    = 0.0f;
    float    viewport_w    = 480.0f;
    float    viewport_h    = 272.0f;
    float    min_z         = 0.0f;
    float    max_z         = 1.0f;
    float    zscale        = 32767.5f;
    float    zpos          = 32767.5f;
    bool     x_flip        = false;
    bool     y_flip        = true;
    bool     stencil_test  = false;
    uint32_t stencil_func  = 1;
    uint8_t  stencil_ref   = 0;
    uint8_t  stencil_mask  = 0xFFu;
    uint8_t  stencil_write_mask = 0xFFu;
    uint32_t stencil_sfail = 0;
    uint32_t stencil_zfail = 0;
    uint32_t stencil_zpass = 0;
    uint32_t ambient_color = 0xFFFFFFFFu; // ABGR8888
    bool     fog_enable    = false;
    float    fog_end       = 0.0f; // GE_CMD_FOG1
    float    fog_dist      = 0.0f; // GE_CMD_FOG2
    uint32_t fog_color     = 0x00000000u; // GE_CMD_FOGCOLOR (0x00BBGGRR)
};

/// 4x4 column-major matrices for GE 3D transform.
struct GeMatrices {
    std::array<float, 16> world{
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1
    };
    std::array<float, 16> view{
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1
    };
    std::array<float, 16> proj{
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1
    };
    std::array<float, 16> tex{
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1
    };
};

/// PSP framebuffer descriptor passed from sceDisplaySetFrameBuf.
struct FramebufferDesc {
    const void*    data         = nullptr; // Host pointer to guest VRAM/RAM framebuffer
    uint32_t       buffer_width = 512;     // Stride in pixels
    uint32_t       width        = 480;
    uint32_t       height       = 272;
    PspPixelFormat format       = PspPixelFormat::PSM_8888;
};

/// Host-to-PSP input mapping profile.
enum class ControlProfile : uint8_t {
    PSP_ORIGINAL       = 0,
    MODERN_KBM_GAMEPAD = 1,
};

/// How PC mouse look maps to Syphon Filter: Dark Mirror PSP controls in Modern mode.
enum class MouseAimMode : uint8_t {
    STANDARD_FACE_LOOK = 0, // Game Options = Standard: WASD -> Lx/Ly, Mouse -> smooth 360 look
    DIRECT_ANALOG      = 1, // Direct 360-degree analog look (auto-patched in runtime) + WASD movement
};

/// Rebindable actions across In-Game TPS and Menu/UI modes.
enum class BindAction : uint8_t {
    MOVE_UP = 0,
    MOVE_DOWN,
    MOVE_LEFT,
    MOVE_RIGHT,
    WALK,
    FIRE,
    AIM,
    INTERACT,
    RELOAD,
    CROUCH,
    VISOR,
    WEAPON_CYCLE,
    ACTION_ITEM,
    MAP_OBJECTIVES,
    PAUSE,
    MENU_CONFIRM,
    MENU_BACK,
    COUNT
};

enum class KbmBindKind : uint8_t {
    NONE         = 0,
    KEY          = 1, // code = SDL_Scancode
    MOUSE_BUTTON = 2, // code = SDL_BUTTON_* (1=LMB,2=MMB,3=RMB,4=X1,5=X2)
    MOUSE_WHEEL  = 3, // code = 1 (Any), 2 (Wheel Up), 3 (Wheel Down)
};

enum class GpBindKind : uint8_t {
    NONE     = 0,
    BUTTON   = 1, // code = SDL_GamepadButton
    AXIS_POS = 2, // code = SDL_GamepadAxis (e.g. LeftTrigger/RightTrigger)
};

struct InputBindKbm {
    KbmBindKind kind = KbmBindKind::NONE;
    uint32_t    code = 0u;
    bool operator==(const InputBindKbm&) const noexcept = default;
};

struct InputBindGp {
    GpBindKind kind = GpBindKind::NONE;
    uint8_t    code = 0u;
    bool operator==(const InputBindGp&) const noexcept = default;
};

struct ActionBindingPair {
    InputBindKbm kbm{};
    InputBindGp  gp{};
    bool operator==(const ActionBindingPair&) const noexcept = default;
};

using InputBindings = std::array<ActionBindingPair, static_cast<size_t>(BindAction::COUNT)>;

[[nodiscard]] InputBindings default_input_bindings() noexcept;
[[nodiscard]] const char* bind_action_ini_key(BindAction action) noexcept;
[[nodiscard]] std::string format_kbm_bind(const InputBindKbm& b);
[[nodiscard]] std::string format_gp_bind(const InputBindGp& b);
[[nodiscard]] bool parse_kbm_bind(std::string_view s, InputBindKbm& out) noexcept;
[[nodiscard]] bool parse_gp_bind(std::string_view s, InputBindGp& out) noexcept;
[[nodiscard]] std::string display_kbm_bind(const InputBindKbm& b, bool tr = false);
[[nodiscard]] std::string display_gp_bind(const InputBindGp& b, bool tr = false);

/// Configuration for SDL3 + Vulkan backend initialization.
struct GfxConfig {
    uint32_t       window_width      = 960;
    uint32_t       window_height     = 544;
    const char*    title             = "Syphon Filter: Dark Mirror (PC Recomp)";
    bool           enable_validation = false;
    bool           vsync             = true;
    bool           headless          = false;
    bool           fullscreen        = false;
    uint32_t       internal_width    = 1920; // Default 1080p (4x PSP = 1920x1088)
    uint32_t       internal_height   = 1088;
    ControlProfile control_profile     = ControlProfile::MODERN_KBM_GAMEPAD;
    MouseAimMode   mouse_aim_mode      = MouseAimMode::STANDARD_FACE_LOOK;
    float          mouse_sensitivity   = 1.0f;
    float          mouse_sensitivity_x = 1.0f;
    float          mouse_sensitivity_y = 1.0f;
    bool           invert_x            = false;
    bool           invert_y            = false;
    float          gamepad_deadzone    = 0.15f;
    float          gamepad_sensitivity = 1.0f;
    InputBindings  bindings            = default_input_bindings();
};

/// SDL3 windowing + Vulkan rendering backend for PSP display & GE output.
class GfxBackend {
public:
    GfxBackend();
    ~GfxBackend();

    GfxBackend(const GfxBackend&) = delete;
    GfxBackend& operator=(const GfxBackend&) = delete;

    /// Initialize SDL3 window and Vulkan device/swapchain.
    bool init(const GfxConfig& cfg = {});

    /// Destroy Vulkan resources and SDL3 window.
    void shutdown();

    [[nodiscard]] bool is_initialized() const noexcept;

    /// Poll SDL3 events (quit, window resize, keyboard/gamepad). Returns false if quit requested.
    bool poll_events();

    /// Drain SDL events unthrottled, advance mouse/gamepad look state, and optionally consume single-frame tap latches.
    void sample_ctrl_input(bool consume_latches);

    /// Notify backend of active sceMpeg video/cutscene decoding & current sceCtrl runtime flags.
    void notify_mpeg_video_active(bool active) noexcept;
    // Which guest widget owns the pad (read from guest RAM): UNKNOWN falls back to the frame heuristics.
    // NO_SCREEN: the game screen is not open, so a 3D view is a front-end menu (the loadout screen shows the agent in 3D).
    enum class GuestUi : uint8_t { UNKNOWN, NO_SCREEN, GAMEPLAY, DIALOG, KEYPAD };
    void set_guest_ui(GuestUi ui) noexcept;
    /// What button names inside the game's texts should say right now (button_prompts.hpp covers the pictures).
    struct PromptWords {
        bool active   = false; // menus, dialogs and loading screens only
        bool gamepad  = false;
        bool cross_a  = false; // the confirm button of this gamepad is labelled A
        char map_key  = 0;     // one-character key bound to "map / radio message", 0 = none
    };
    [[nodiscard]] PromptWords prompt_words() const;
    void set_ctrl_runtime_state(bool sampling_analog, bool guest_advanced_active,
                                bool guest_ctrl_ready = true,
                                bool guest_cinematic_active = false,
                                bool guest_zoomed_aim = false,
                                float guest_pad_deadzone = 20.0f) noexcept;
    /// Mouse look gathered since the last call, in sensitivity-scaled counts (+x right, +y down).
    /// While a consumer keeps calling this, mouse look bypasses the analog stick entirely.
    struct LookInput {
        float dx       = 0.0f;
        float dy       = 0.0f;
        float stick_x  = 0.0f;  ///< right stick after deadzone and curve, [-1, 1]: a turn rate, not a distance
        float stick_y  = 0.0f;
        bool  aim_held = false; ///< right mouse button or the gamepad aim binding
        bool  active   = false; ///< modern profile, in gameplay, mouse captured or gamepad connected
        bool  gamepad  = false; ///< the stick was the last device to move the view
    };
    [[nodiscard]] LookInput consume_look_input() noexcept;
    /// Debug only: feed mouse counts as if the window had captured the mouse.
    void debug_inject_mouse(float dx, float dy, bool rmb) noexcept;
    /// Debug only: raw right-stick position in [-1, 1], as if a gamepad were connected.
    void debug_inject_stick(float x, float y, bool aim) noexcept;
    [[nodiscard]] bool is_in_game_tps() const noexcept;
    [[nodiscard]] bool is_cutscene_active() const noexcept;
    [[nodiscard]] const char* scene_mode_name() const noexcept;

    [[nodiscard]] bool should_quit() const noexcept;

    /// Return current PSP button bitmask (SCE_CTRL_*) mapped from keyboard/gamepad.
    [[nodiscard]] uint32_t get_psp_pad_buttons() const noexcept;

    /// Return analog stick axes in PSP range [0..255] (128 = center).
    [[nodiscard]] uint8_t get_analog_x() const noexcept;
    [[nodiscard]] uint8_t get_analog_y() const noexcept;

    /// Runtime control profile and input tuning setters/getters.
    void set_fullscreen(bool enabled) noexcept;
    [[nodiscard]] bool is_fullscreen() const noexcept;
    void set_control_profile(ControlProfile profile) noexcept;
    [[nodiscard]] ControlProfile control_profile() const noexcept;
    void set_mouse_aim_mode(MouseAimMode mode) noexcept;
    [[nodiscard]] MouseAimMode mouse_aim_mode() const noexcept;
    void set_mouse_sensitivity(float sensitivity) noexcept;
    [[nodiscard]] float mouse_sensitivity() const noexcept;
    void set_mouse_sensitivity_x(float sensitivity) noexcept;
    [[nodiscard]] float mouse_sensitivity_x() const noexcept;
    void set_mouse_sensitivity_y(float sensitivity) noexcept;
    [[nodiscard]] float mouse_sensitivity_y() const noexcept;
    void set_invert_x(bool invert) noexcept;
    [[nodiscard]] bool invert_x() const noexcept;
    void set_invert_y(bool invert) noexcept;
    [[nodiscard]] bool invert_y() const noexcept;
    void set_gamepad_deadzone(float deadzone) noexcept;
    [[nodiscard]] float gamepad_deadzone() const noexcept;
    void set_input_bindings(const InputBindings& b) noexcept;
    [[nodiscard]] const InputBindings& input_bindings() const noexcept;

    /// Trigger gamepad rumble (safe no-op when headless or no gamepad is connected).
    void set_gamepad_rumble(uint16_t low_freq, uint16_t high_freq, uint32_t duration_ms) noexcept;

    /// Upload and present a PSP CPU/EDRAM framebuffer (from sceDisplaySetFrameBuf).
    /// If GE primitives were rendered this frame, presents the Vulkan GE render target instead
    /// unless force_cpu_fb is true.
    void present_framebuffer(const FramebufferDesc& fb, bool force_cpu_fb = false);

    /// Present the current frame (e.g. on sceDisplayWaitVblankStart if no new framebuffer pointer).
    void present_frame();

    // --- GE Hardware Rendering Interface (called by ge-interpreter) ---

    /// Clear the GE offscreen color and/or depth/stencil buffer.
    void ge_clear(bool clear_color, bool clear_depth, uint32_t color_abgr, float depth = 1.0f,
                  bool clear_stencil = false, uint8_t stencil_val = 0);

    /// Update GE 4x4 transform matrices.
    void ge_set_matrices(const GeMatrices& matrices);

    /// Update GE pipeline/rasterization state.
    void ge_set_state(const GeRenderState& state);

    /// Bind/update decoded RGBA8888 texture for subsequent GE draws.
    void ge_set_texture(const GeTextureDesc& tex);

    /// Switch active GE render target (0 = main 480x272 display target, nonzero = GPU-resident EDRAM FBP).
    void ge_set_render_target(uint32_t rt_fbp, uint32_t logical_w, uint32_t logical_h);

    /// Bind an existing GPU-resident offscreen render target directly as a sampled texture (no CPU readback).
    void ge_set_gpu_rt_texture(uint32_t rt_fbp, GeTexFunc tex_func, bool clamp_u, bool clamp_v,
                               bool linear_filter, float uv_scale_x, float uv_scale_y,
                               float uv_offset_x = 0.0f, float uv_offset_y = 0.0f);

    /// Copy/blit between GPU-resident render targets (src_fbp/dst_fbp 0 = main GE target).
    void ge_copy_rt(uint32_t src_fbp, uint32_t sx, uint32_t sy, uint32_t w, uint32_t h,
                    uint32_t dst_fbp, uint32_t dst_w, uint32_t dst_h, uint32_t dx, uint32_t dy);

    /// Release GPU-resident offscreen target resources for an overwritten EDRAM buffer.
    void ge_invalidate_rt(uint32_t rt_fbp);

    /// Query detected device-local Vulkan VRAM (bytes) and host hardware thread count.
    [[nodiscard]] uint64_t device_local_vram_bytes() const noexcept;
    [[nodiscard]] uint32_t hardware_concurrency_threads() const noexcept;

    /// Submit a batch of GE vertices for rendering into the GE offscreen render target.
    void ge_draw_prim(GePrimType type, const GeVertex* vertices, uint32_t vertex_count);

    /// Fill the display target with a 480x272 picture that the game copied into display memory by itself (movies).
    /// Leaves the GE state set through the calls above unchanged.
    void ge_draw_picture(const uint32_t* rgba, uint32_t stride);

    /// Flush queued GE draw commands for the current frame.
    void ge_flush();

    /// Total frames presented since init().
    [[nodiscard]] uint64_t frame_count() const noexcept;

    /// True once at least one GE draw or clear has been submitted.
    [[nodiscard]] bool ge_ever_drew() const noexcept;

    /// Set internal GE offscreen render resolution (clamped to >= 480x272 and GPU limits).
    bool set_internal_resolution(uint32_t width, uint32_t height);

    [[nodiscard]] uint32_t internal_width() const noexcept;
    [[nodiscard]] uint32_t internal_height() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Global singleton backend used by HLE modules (sceDisplay, sceGe) and main.
[[nodiscard]] GfxBackend& get_gfx_backend();

} // namespace psp_gfx
