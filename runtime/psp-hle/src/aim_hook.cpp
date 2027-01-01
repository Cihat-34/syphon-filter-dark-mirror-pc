#include "psp_hle/aim_hook.hpp"
#include "psp_hle/recomp_abi.hpp"

#include "psp_gfx/gfx_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace psp_hle {

namespace {

// Camera-control listener update methods. All are virtual, so every call goes through
// dispatch_indirect() and can be wrapped without touching generated code.
constexpr std::array<uint32_t, 8> kListenerUpdates = {
    0x08A184D4u, 0x08A18CACu, 0x08A19084u, 0x08A1A810u,
    0x08A1AB38u, 0x08A1B084u, 0x08A1D470u, 0x08A1EB5Cu,
};
std::array<RecompFn, kListenerUpdates.size()> g_original{};

// Guest layout (UCUS-98641).
constexpr uint32_t kObjMagic       = 0xBEBAAFDEu; // cObject +4 while the object is alive
constexpr uint32_t kListenerCtl    = 12u;         // listener -> control object
constexpr uint32_t kListenerVel    = 112u;        // listener angular velocity: x = pitch, z = yaw (rad/s)
constexpr uint32_t kCtlRayDir      = 0x30u;       // reticle ray, rebuilt by the guest every frame
constexpr uint32_t kCtlRayPos      = 0x50u;
constexpr uint32_t kCtlCamMgr      = 232u;
constexpr uint32_t kMgrPlayer      = 40u;
constexpr uint32_t kMgrCamera      = 624u;
constexpr uint32_t kCamHalfFov     = 68u;
constexpr uint32_t kCamMatrix      = 0x1120u;     // rows: right, forward, up, position
constexpr uint32_t kObjContainer   = 12u;
constexpr uint32_t kObjVtable      = 16u;
constexpr uint32_t kObjNode        = 0x38u;       // shared transform; world position at +0x40
constexpr uint32_t kHumanHealth    = 0x1Cu;       // same field on every object
constexpr uint32_t kHumanHip       = 0x180u;
constexpr uint32_t kHumanFeet      = 0x1A0u;
constexpr uint32_t kVtIsHostile    = 0x2A0u;      // bool isHostile(target); team table lookup
// Scripted level objects. Locks and switches that must be shot carry a few hit points and drop to zero once hit;
// barrels, glass, lamps and loudspeakers belong to other classes.
constexpr uint32_t kVtInteract     = 0x08E3EA14u;
constexpr uint32_t kVtGameObject   = 0x08E3ECE4u;
constexpr uint32_t kVtNiEvent      = 0x08E4E388u;       // animated props; also gas pipes, card readers, crates
constexpr uint32_t kNiName         = 0xCAu;             // inline name: NI_UNI_Switch, NI_REFB_Latch, ...
constexpr uint32_t kFnRaycast      = 0x08A5DBC4u; // the guest's own reticle ray test
constexpr uint32_t kFnRayWeaponArg = 0x0891214Cu;

// The guest rotates the camera by velocity * dt * kGuestGain (measured, constant from 0.03 to 5 rad/s).
constexpr float kGuestGain      = 2.2516f;
constexpr float kRadPerCount    = 0.10f * 3.14159265f / 180.0f; // sensitivity 1.0
constexpr float kBaseHalfFovTan = 0.6370f;                      // unzoomed third person camera
constexpr float kStickYawRate   = 3.6f;                         // rad/s with the stick fully pushed, sensitivity 1.0
constexpr float kStickPitchRate = 2.1f;
constexpr float kStickAimScale  = 0.60f;                        // while the aim button is held

struct Vec3 { float x, y, z; };
Vec3  operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3  lerp(Vec3 a, Vec3 b, float t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
float length(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
float yaw_of(Vec3 v) { return std::atan2(v.y, v.x); }
float pitch_of(Vec3 v) { return std::atan2(v.z, std::hypot(v.x, v.y)); }
float wrap_pi(float a) { return std::remainder(a, 2.0f * 3.14159265f); }

bool  in_ram(uint32_t a) { return a >= 0x08800000u && a < 0x0A000000u && (a & 3u) == 0u; }
Vec3  read_vec3(GuestMemory& mem, uint32_t a) { return {mem.read_f32(a), mem.read_f32(a + 4u), mem.read_f32(a + 8u)}; }
bool  finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

const std::string& debug_dir() {
    static const std::string dir = [] {
        const char* env = std::getenv("SF_DEBUG_DIR");
        return std::string(env ? env : "");
    }();
    return dir;
}

bool aim_assist_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("SF_AIM_ASSIST");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return on;
}

/// Calls guest code on a scratch copy of the CPU state, below the live stack frame.
uint32_t call_guest(const CpuContext& ctx, GuestMemory& mem, uint32_t fn, const std::array<uint32_t, 7>& args,
                    uint32_t stack_bytes = 0x400u) {
    CpuContext c = ctx;
    c.gpr[29] = (ctx.gpr[29] - stack_bytes) & ~0xFu;
    for (uint32_t i = 0; i < args.size(); ++i) c.gpr[4u + i] = args[i];
    dispatch_indirect(fn, c, mem);
    return c.gpr[2];
}

bool is_hostile(const CpuContext& ctx, GuestMemory& mem, uint32_t player, uint32_t target) {
    const uint32_t slot = mem.read32(player + kObjVtable) + kVtIsHostile;
    if (!in_ram(slot)) return false;
    const auto adjust = static_cast<int32_t>(static_cast<int16_t>(mem.read16(slot)));
    return call_guest(ctx, mem, mem.read32(slot + 4u), {player + static_cast<uint32_t>(adjust), target}) != 0u;
}

/// Asks the guest's reticle ray test what lies between `from` and `to`; true when it is `target`.
bool has_line_of_sight(const CpuContext& ctx, GuestMemory& mem, uint32_t player, uint32_t target, Vec3 from, Vec3 to) {
    const Vec3  d    = to - from;
    const float dist = length(d);
    if (dist < 1.0f) return true;
    const Vec3  f{d.x / dist, d.y / dist, d.z / dist};
    const float h = std::max(std::hypot(f.x, f.y), 1e-4f);
    const Vec3  r{f.y / h, -f.x / h, 0.0f};
    const Vec3  u{r.y * f.z - r.z * f.y, r.z * f.x - r.x * f.z, r.x * f.y - r.y * f.x};

    const uint32_t params = (ctx.gpr[29] - 0x200u) & ~0xFu;
    const uint32_t matrix = params + 0x80u;
    const Vec3     rows[4] = {r, f, u, from};
    for (uint32_t i = 0; i < 4u; ++i) {
        mem.write_f32(matrix + i * 16u + 0u, rows[i].x);
        mem.write_f32(matrix + i * 16u + 4u, rows[i].y);
        mem.write_f32(matrix + i * 16u + 8u, rows[i].z);
        mem.write_f32(matrix + i * 16u + 12u, i == 3u ? 1.0f : 0.0f);
    }
    // Same parameter block the guest fills at 0x08A0F040..0x08A0F0E0.
    mem.zero(params, 0x80u);
    mem.write32(params + 4u, matrix);
    mem.write32(params + 16u, 0xFFFFFFFFu);
    mem.write_f32(params + 20u, dist + 10.0f);
    mem.write32(params + 24u, call_guest(ctx, mem, kFnRayWeaponArg, {player}, 0x600u));
    mem.write_f32(params + 36u, 1.0e6f);
    mem.write_f32(params + 44u, 1.5f);
    mem.write8(params + 48u, 1u);
    mem.write8(params + 49u, 1u);
    mem.write32(params + 80u, 0xFFFFFFFEu);
    call_guest(ctx, mem, kFnRaycast, {player, params, 0x18u, 0u, 1u, 0u, 0u}, 0x600u);
    return mem.read32(params + 76u) == target;
}

struct Pull {
    float    yaw    = 0.0f; ///< radians to add this frame
    float    pitch  = 0.0f;
    uint32_t target = 0u;
    float    err_yaw   = 0.0f;
    float    err_pitch = 0.0f;
};

struct AssistState {
    uint32_t target       = 0u;
    bool     visible      = false;
    uint32_t los_cooldown = 0u;
    float    since_input  = 10.0f; ///< seconds since the player last moved the view
    bool     pad_steered  = false; ///< the last movement came from the right stick
    float    closeness    = 0.0f;  ///< 0 = nothing in reach, 1 = reticle on the target
};
AssistState g_assist;

/// Locks and switches of the loaded level. The world list holds about 400 objects, so it is only walked twice a second.
struct ShootableCache {
    std::array<uint32_t, 32> obj{};
    size_t                   count    = 0u;
    uint32_t                 world    = 0u;
    uint32_t                 cooldown = 0u;
};
ShootableCache g_shootables;

bool is_shootable(GuestMemory& mem, uint32_t obj) {
    if (!in_ram(obj) || mem.read32(obj + 4u) != kObjMagic) return false;
    const uint32_t vt = mem.read32(obj + kObjVtable);
    if (vt != kVtInteract && vt != kVtGameObject && vt != kVtNiEvent) return false;
    const float hp = mem.read_f32(obj + kHumanHealth);
    if (!(hp > 0.0f && hp < 100.0f) || !in_ram(mem.read32(obj + kObjNode))) return false;
    if (vt != kVtNiEvent) return true;
    char name[33]{};
    for (uint32_t i = 0; i < 32u; ++i) name[i] = static_cast<char>(mem.read8(obj + kNiName + i));
    return std::strstr(name, "Switch") || std::strstr(name, "Latch") || std::strstr(name, "Lock") ||
           std::strstr(name, "lock");
}

void refresh_shootables(GuestMemory& mem, uint32_t player_container) {
    const uint32_t world = in_ram(player_container) ? mem.read32(player_container) : 0u;
    if (world == g_shootables.world && g_shootables.cooldown > 0u) {
        --g_shootables.cooldown;
        return;
    }
    g_shootables       = {};
    g_shootables.world = world;
    g_shootables.cooldown = 30u;
    const uint32_t list = in_ram(world) ? mem.read32(world + 4u) : 0u;
    if (!in_ram(list)) return;
    const uint32_t count = std::min<uint32_t>(mem.read16(world + 10u), 4096u);
    for (uint32_t i = 0; i < count && g_shootables.count < g_shootables.obj.size(); ++i) {
        const uint32_t obj = mem.read32(list + i * 4u);
        if (is_shootable(mem, obj)) g_shootables.obj[g_shootables.count++] = obj;
    }
}

std::string g_debug_candidates;

/// Eases the reticle onto the nearest visible enemy while the player is steering towards it.
Pull compute_pull(const CpuContext& ctx, GuestMemory& mem, uint32_t ctl, float mouse_yaw, float mouse_pitch,
                  bool aim_held, bool gamepad, float dt) {
    Pull out{};
    g_assist.closeness = 0.0f;
    const float mouse_len = std::hypot(mouse_yaw, mouse_pitch);
    g_assist.since_input  = (mouse_len > 0.0f) ? 0.0f : g_assist.since_input + dt;

    const uint32_t mgr    = mem.read32(ctl + kCtlCamMgr);
    const uint32_t player = in_ram(mgr) ? mem.read32(mgr + kMgrPlayer) : 0u;
    const uint32_t cam    = in_ram(mgr) ? mem.read32(mgr + kMgrCamera) : 0u;
    if (!in_ram(player) || !in_ram(cam) || mem.read32(player + 4u) != kObjMagic ||
        !(mem.read_f32(player + kHumanHealth) > 0.0f)) {
        g_assist.target = 0u;
        return out;
    }
    // Without fresh input the view must stay still: no automatic tracking.
    if (g_assist.since_input > 0.5f && !aim_held) {
        g_assist.target = 0u;
        return out;
    }

    const Vec3  ray_dir = read_vec3(mem, ctl + kCtlRayDir);
    const Vec3  ray_pos = read_vec3(mem, ctl + kCtlRayPos);
    const Vec3  eye     = read_vec3(mem, cam + kCamMatrix + 48u);
    const float fov_tan = std::tan(std::clamp(mem.read_f32(cam + kCamHalfFov), 0.02f, 1.2f));
    if (!finite(ray_dir) || !finite(ray_pos) || !finite(eye) || length(ray_dir) < 0.5f) return out;
    const float cur_yaw   = yaw_of(ray_dir);
    const float cur_pitch = pitch_of(ray_dir);

    // Capture radius in screen terms, so scopes do not grab from across the view.
    // A stick is coarser than a mouse and gets a wider one.
    const float radius = (aim_held ? 0.120f : 0.085f) * (gamepad ? 1.35f : 1.0f) * std::min(1.0f, fov_tan / kBaseHalfFovTan);

    const uint32_t container = mem.read32(player + kObjContainer);
    const uint32_t list      = in_ram(container) ? mem.read32(container + 4u) : 0u;
    const uint32_t count     = in_ram(list) ? std::min<uint32_t>(mem.read16(container + 10u), 64u) : 0u;

    struct Candidate {
        uint32_t obj;
        float    score, yaw, pitch, half;
        Vec3     point;
        bool     human;
    };
    std::array<Candidate, 8> found{};
    size_t                   found_count = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t obj = mem.read32(list + i * 4u);
        if (obj == player || !in_ram(obj) || mem.read32(obj + 4u) != kObjMagic) continue;
        const float hp = mem.read_f32(obj + kHumanHealth);
        if (!(hp >= 1.0f && hp < 1.0e5f)) continue;
        const Vec3 hip  = read_vec3(mem, obj + kHumanHip);
        const Vec3 feet = read_vec3(mem, obj + kHumanFeet);
        if (!finite(hip) || !finite(feet)) continue;
        const Vec3  to   = hip - eye;
        const float dist = length(to);
        if (dist < 12.0f || dist > 600.0f) continue;

        // Body line from hip to head; the closest height wins, so headshots are never dragged down.
        const Vec3  low  = hip;
        const Vec3  high = lerp(feet, hip, 1.75f);
        const float p0 = pitch_of(low - eye), p1 = pitch_of(high - eye);
        const float pitch_goal = std::clamp(cur_pitch, std::min(p0, p1), std::max(p0, p1));
        const float t = std::abs(p1 - p0) > 1e-5f ? std::clamp((pitch_goal - p0) / (p1 - p0), 0.0f, 1.0f) : 0.5f;
        const Vec3  point = lerp(low, high, t);
        const float ey = wrap_pi(yaw_of(point - eye) - cur_yaw);
        const float ep = pitch_goal - cur_pitch;
        const float half = 1.6f / dist; // half shoulder width
        float score = std::max(0.0f, std::hypot(ey * std::cos(cur_pitch), ep) - half) / radius;
        if (!debug_dir().empty()) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " {%08X d=%.0f e=%.3f,%.3f s=%.2f h=%d}", obj, dist, ey, ep, score,
                          is_hostile(ctx, mem, player, obj) ? 1 : 0);
            g_debug_candidates += buf;
        }
        if (obj == g_assist.target) score *= 0.7f; // keep the current target unless another is clearly closer
        if (score < 1.0f && found_count < found.size() && is_hostile(ctx, mem, player, obj)) {
            found[found_count++] = {obj, score, ey, ep, half, point, true};
        }
    }

    // Locks and switches. Without the aim button the reach is smaller, so walking past one does not tug at the view.
    refresh_shootables(mem, container);
    for (size_t i = 0; i < g_shootables.count; ++i) {
        const uint32_t obj = g_shootables.obj[i];
        if (!is_shootable(mem, obj)) continue;
        const Vec3 point = read_vec3(mem, mem.read32(obj + kObjNode) + 0x40u);
        if (!finite(point)) continue;
        const Vec3  to   = point - eye;
        const float dist = length(to);
        if (dist < 6.0f || dist > 400.0f) continue;
        const float ey   = wrap_pi(yaw_of(to) - cur_yaw);
        const float ep   = pitch_of(to) - cur_pitch;
        const float half = 0.4f / dist;
        float score = std::max(0.0f, std::hypot(ey * std::cos(cur_pitch), ep) - half) / (radius * (aim_held ? 1.0f : 0.6f));
        if (!debug_dir().empty()) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " {%08X d=%.0f e=%.3f,%.3f s=%.2f h=2}", obj, dist, ey, ep, score);
            g_debug_candidates += buf;
        }
        if (obj == g_assist.target) score *= 0.7f;
        if (score < 1.0f && found_count < found.size()) found[found_count++] = {obj, score, ey, ep, half, point, false};
    }
    std::sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(found_count),
              [](const Candidate& a, const Candidate& b) {
                  return a.human != b.human ? a.human : a.score < b.score; // enemies come first
              });

    // Closest candidate that is actually visible; walls are resolved by the guest's collision data.
    const Candidate* pick = nullptr;
    if (g_assist.los_cooldown > 0u) {
        --g_assist.los_cooldown;
        for (size_t i = 0; i < found_count && g_assist.target != 0u; ++i) {
            if (found[i].obj == g_assist.target) pick = &found[i];
        }
    } else {
        for (size_t i = 0; i < std::min<size_t>(found_count, 3u) && pick == nullptr; ++i) {
            if (has_line_of_sight(ctx, mem, player, found[i].obj, ray_pos, found[i].point)) pick = &found[i];
        }
        g_assist.los_cooldown = 3u;
    }
    g_assist.visible = pick != nullptr;
    g_assist.target  = pick ? pick->obj : 0u;
    if (!pick) return out;
    const float best_score = pick->score, best_yaw = pick->yaw, best_pitch = pick->pitch, best_half = pick->half;
    out.target    = pick->obj;
    out.err_yaw   = best_yaw;
    out.err_pitch = best_pitch;

    g_assist.closeness = 1.0f - best_score * best_score;

    // Never wrestle the player: steering away from the target switches the pull off.
    const float err_len = std::hypot(best_yaw, best_pitch);
    if (mouse_len > kRadPerCount * 1.5f && err_len > best_half &&
        (mouse_yaw * best_yaw + mouse_pitch * best_pitch) < -0.25f * mouse_len * err_len) {
        return out;
    }
    const float falloff   = 1.0f - best_score * best_score;
    const float tau       = aim_held ? 0.06f : 0.10f;
    const float max_step  = (aim_held ? 1.6f : 1.0f) * dt; // rad/s cap keeps the motion readable
    // A released stick must not see the view swing back to an enemy it has just passed.
    if (mouse_len > 0.0f) g_assist.pad_steered = gamepad;
    const float fresh     = (g_assist.pad_steered && !aim_held) ? std::max(0.0f, 1.0f - g_assist.since_input / 0.10f) : 1.0f;
    const float gain      = falloff * fresh * (1.0f - std::exp(-dt / tau));
    const auto  soften    = [&](float err, float dead) {
        const float excess = std::max(0.0f, std::abs(err) - dead);
        return std::copysign(std::min(excess * gain, max_step), err);
    };
    out.yaw   = soften(best_yaw, best_half * 0.25f);
    out.pitch = soften(best_pitch, 0.0f);
    return out;
}

void log_probe(GuestMemory& mem, size_t slot, uint32_t self, float dt, const psp_gfx::GfxBackend::LookInput& in,
               const Pull& pull) {
    static std::FILE* f = std::fopen((debug_dir() + "/probe.log").c_str(), "w");
    if (!f) return;
    const uint32_t ctl = mem.read32(self + kListenerCtl);
    const uint32_t cam = mem.read32(mem.read32(ctl + kCtlCamMgr) + kMgrCamera);
    const Vec3     fw  = read_vec3(mem, cam + kCamMatrix + 16u);
    const Vec3     rd  = read_vec3(mem, ctl + kCtlRayDir);
    std::fprintf(f, "%08X mode=%u dt=%.5f in=%.1f,%.1f%s%s vel=%.4f,%.4f yaw=%.5f pitch=%.5f ryaw=%.5f rpitch=%.5f "
                    "hfov=%.4f lock=%08X tgt=%08X vis=%d err=%.4f,%.4f pull=%.5f,%.5f inv=%u t=%.3f%s\n",
                 kListenerUpdates[slot], mem.read32(self + 160u), dt, in.dx, in.dy, in.active ? " A" : " -",
                 in.aim_held ? "R" : "", mem.read_f32(self + kListenerVel), mem.read_f32(self + kListenerVel + 8u),
                 yaw_of(fw), pitch_of(fw), yaw_of(rd), pitch_of(rd), mem.read_f32(cam + kCamHalfFov),
                 mem.read32(ctl + 436u), pull.target, g_assist.visible ? 1 : 0, pull.err_yaw, pull.err_pitch,
                 pull.yaw, pull.pitch, mem.read8(ctl + 238u) & 1u,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                 g_debug_candidates.c_str());
    g_debug_candidates.clear();
    std::fflush(f);
}

/// Right stick after smoothing. A raw stick jumps between speeds from one frame to the next (push, release, sensor
/// noise, assist slowdown switching on); each value settles within a few frames instead. Top speeds are unchanged.
struct StickSmooth {
    float x = 0.0f, y = 0.0f;
    float scale = 1.0f;                     // aim button and assist slowdown
    float pull_yaw = 0.0f, pull_pitch = 0.0f;
} g_stick;

float ease(float dt, float tau) { return 1.0f - std::exp(-dt / tau); }

void smooth_stick(float x, float y, float scale, float dt) {
    const bool  slower = std::hypot(x, y) < std::hypot(g_stick.x, g_stick.y);
    const float k      = ease(dt, slower ? 0.028f : 0.045f); // stop quicker than start, so the reticle does not drift
    g_stick.x += (x - g_stick.x) * k;
    g_stick.y += (y - g_stick.y) * k;
    if (x == 0.0f && y == 0.0f && std::hypot(g_stick.x, g_stick.y) < 0.004f) g_stick.x = g_stick.y = 0.0f;
    g_stick.scale += (scale - g_stick.scale) * ease(dt, 0.08f);
}

template <size_t Slot>
void listener_update(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t self = ctx.gpr[4];
    const float    dt   = ctx.fpr[12];
    g_original[Slot](ctx, mem);

    const auto     in  = psp_gfx::get_gfx_backend().consume_look_input();
    const uint32_t ctl = mem.read32(self + kListenerCtl);
    Pull           pull{};
    if (in.active && in_ram(ctl) && dt > 1.0e-4f && dt < 0.5f) {
        const uint32_t cam   = mem.read32(mem.read32(ctl + kCtlCamMgr) + kMgrCamera);
        const float    hfov  = in_ram(cam) ? mem.read_f32(cam + kCamHalfFov) : 0.0f;
        const float    zoom  = (hfov > 0.02f && hfov < 1.2f) ? std::min(1.0f, std::tan(hfov) / kBaseHalfFovTan) : 1.0f;
        // The stick slows down over a visible enemy, so it can be tracked without overshooting.
        const float    slow  = (Slot != 0u && aim_assist_enabled()) ? 1.0f - 0.5f * g_assist.closeness : 1.0f;
        smooth_stick(in.stick_x, in.stick_y, (in.aim_held ? kStickAimScale : 1.0f) * slow, dt);
        const float    stick = g_stick.scale * dt;
        const float    yaw   = -(in.dx * kRadPerCount + g_stick.x * kStickYawRate * stick) * zoom;
        const float    pitch = -(in.dy * kRadPerCount + g_stick.y * kStickPitchRate * stick) * zoom *
                               ((mem.read8(ctl + 238u) & 1u) ? -1.0f : 1.0f);
        // Slot 0 is the guest's own target lock, which already steers the camera.
        if (Slot != 0u && aim_assist_enabled()) pull = compute_pull(ctx, mem, ctl, yaw, pitch, in.aim_held, in.gamepad, dt);
        if (in.gamepad) {
            const float k = ease(dt, 0.05f);
            pull.yaw   = g_stick.pull_yaw += (pull.yaw - g_stick.pull_yaw) * k;
            pull.pitch = g_stick.pull_pitch += (pull.pitch - g_stick.pull_pitch) * k;
        } else {
            g_stick.pull_yaw = g_stick.pull_pitch = 0.0f;
        }
        const float to_velocity = 1.0f / (dt * kGuestGain);
        const uint32_t vel = self + kListenerVel;
        mem.write_f32(vel, mem.read_f32(vel) + (pitch + pull.pitch) * to_velocity);
        mem.write_f32(vel + 8u, mem.read_f32(vel + 8u) + (yaw + pull.yaw) * to_velocity);
    } else if (!in.active) {
        g_stick = {}; // menus, cutscenes: nothing may carry over
    }
    if (!debug_dir().empty()) log_probe(mem, Slot, self, dt, in, pull);
}

template <size_t... I>
void install(std::index_sequence<I...>) {
    ((g_original[I] = lookup_recomp_function(kListenerUpdates[I]),
      g_original[I] ? register_recomp_function(kListenerUpdates[I], &listener_update<I>) : void()), ...);
}

} // namespace

void install_aim_hooks() {
    install(std::make_index_sequence<kListenerUpdates.size()>{});
}

namespace {

/// One line of SF_DEBUG_SCRIPT: "<first read> <last read> <buttons hex> <lx> <ly> <mouse dx> <dy> <rmb>".
struct ScriptStep {
    uint32_t first = 0, last = 0;
    unsigned buttons = 0, lx = 128, ly = 128;
    float    dx = 0.0f, dy = 0.0f;
    unsigned rmb = 0;
};

/// Input keyed to the pad-read count instead of wall time, so two builds play exactly the same game.
const std::vector<ScriptStep>& debug_script() {
    static const std::vector<ScriptStep> steps = [] {
        std::vector<ScriptStep> out;
        const char* path = std::getenv("SF_DEBUG_SCRIPT");
        if (std::FILE* f = path ? std::fopen(path, "r") : nullptr) {
            ScriptStep s;
            while (std::fscanf(f, "%u %u %x %u %u %f %f %u", &s.first, &s.last, &s.buttons, &s.lx, &s.ly, &s.dx, &s.dy,
                               &s.rmb) == 8) {
                out.push_back(s);
            }
            std::fclose(f);
        }
        return out;
    }();
    return steps;
}

} // namespace

void debug_apply_pad(GuestMemory& mem, uint32_t& buttons, uint8_t& lx, uint8_t& ly) {
    if (debug_dir().empty()) return;
    if (!debug_script().empty()) {
        static uint32_t reads = 0;
        ++reads;
        buttons = 0u;
        lx = ly = 128u;
        for (const auto& s : debug_script()) {
            if (reads < s.first || reads > s.last) continue;
            buttons = s.buttons;
            lx      = static_cast<uint8_t>(s.lx);
            ly      = static_cast<uint8_t>(s.ly);
            if (s.rmb & 2u) {
                psp_gfx::get_gfx_backend().debug_inject_stick(s.dx, s.dy, (s.rmb & 1u) != 0u);
            } else if (s.dx != 0.0f || s.dy != 0.0f || s.rmb != 0u) {
                psp_gfx::get_gfx_backend().debug_inject_mouse(s.dx, s.dy, s.rmb != 0u);
            }
        }
    } else if (std::FILE* f = std::fopen((debug_dir() + "/input.txt").c_str(), "r")) {
        // "<buttons hex> <lx> <ly> [<mouse dx> <mouse dy> <rmb>]", applied on every pad read.
        // rmb + 2: dx, dy are the right stick in [-1, 1] instead.
        unsigned b = 0, x = 128, y = 128, rmb = 0;
        float    mx = 0.0f, my = 0.0f;
        const int n = std::fscanf(f, "%x %u %u %f %f %u", &b, &x, &y, &mx, &my, &rmb);
        if (n >= 1 && (b != 0u || x != 128u || y != 128u)) {
            buttons = b;
            lx = static_cast<uint8_t>(x);
            ly = static_cast<uint8_t>(y);
        }
        if (n >= 6 && (rmb & 2u)) {
            psp_gfx::get_gfx_backend().debug_inject_stick(mx, my, (rmb & 1u) != 0u);
        } else if (n >= 6) {
            psp_gfx::get_gfx_backend().debug_inject_mouse(mx, my, rmb != 0u);
        }
        std::fclose(f);
    }
    const std::string req = debug_dir() + "/dump.req";
    std::error_code ec;
    if (std::filesystem::exists(req, ec)) {
        std::filesystem::remove(req, ec);
        if (std::FILE* f = std::fopen((debug_dir() + "/ram.bin").c_str(), "wb")) {
            std::fwrite(mem.ptr(GuestMemory::RAM_BASE), 1, GuestMemory::RAM_SIZE, f);
            std::fclose(f);
        }
    }
}

} // namespace psp_hle
