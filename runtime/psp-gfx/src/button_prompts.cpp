#include "psp_gfx/button_prompts.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace psp_gfx {
namespace {

struct KnownIcon {
    uint64_t   hash;   // FNV-1a over the decoded RGBA words
    uint32_t   width, height;
    PromptIcon icon;
    float      cx, cy; // centre of the picture inside the texture, in texels
    float      stretch = 1.0f; // the HUD draws these textures this much wider than tall
};

// Decoded from the PSP_*_BUTTON, DPAD*, SELECT_* and START_* textures of the game's HOG archives.
constexpr KnownIcon kKnownIcons[] = {
    {0x408e7a218039ac1cull,  64, 64, PromptIcon::CIRCLE    ,  32.5f,  32.0f}, // CIRCLEBUTTON
    {0x5f49ffc1a71bd1e4ull,  64, 64, PromptIcon::DPAD      ,  32.5f,  31.5f}, // DPAD
    {0x56fdad9b02e01284ull,  64, 64, PromptIcon::DPAD      ,  32.5f,  31.5f}, // DPAD
    {0xdd4c4c571bb6ee32ull,  64, 64, PromptIcon::DPAD      ,  32.5f,  31.5f}, // DPAD_COMMANDCENTER
    {0x02bc56c20f663056ull,  64, 64, PromptIcon::DOWN      ,  32.0f,  31.5f, 1.3f}, // DPAD_DOWN
    {0x616f9c65129ea2e7ull,  64, 64, PromptIcon::LEFT      ,  32.0f,  31.5f, 1.3f}, // DPAD_LEFT
    {0xb50a6d4a451b0899ull,  64, 64, PromptIcon::LEFT_RIGHT,  32.0f,  31.5f, 1.3f}, // DPAD_LEFTRIGHT
    {0x4f6c0c4ece32fc54ull,  64, 64, PromptIcon::RIGHT     ,  32.0f,  31.5f, 1.3f}, // DPAD_RIGHT
    {0xc19eb9742556f0ebull,  64, 64, PromptIcon::UP        ,  32.0f,  31.5f, 1.3f}, // DPAD_UP
    {0xc03b9b75b7577218ull,  64, 64, PromptIcon::UP_DOWN   ,  32.5f,  31.5f}, // DPAD_UPDOWN
    {0x9bf987d7623ed3d9ull,  32, 32, PromptIcon::CIRCLE    ,  16.0f,  16.0f}, // PSP_CIRCLE_BUTTON
    {0x3b72ead4cfe3cfabull,  64, 64, PromptIcon::CIRCLE    ,  32.0f,  32.0f}, // PSP_CIRCLE_BUTTON
    {0x08b950f8262f0cf4ull,  64, 64, PromptIcon::DOWN      ,  32.0f,  31.0f}, // PSP_DPAD_DOWN
    {0x8c7da046d22b4ff4ull,  64, 64, PromptIcon::LEFT      ,  31.0f,  32.0f}, // PSP_DPAD_LEFT
    {0xd7c569d0b2b5a102ull,  64, 64, PromptIcon::RIGHT     ,  30.5f,  32.0f}, // PSP_DPAD_RIGHT
    {0x6a00047bc69ad348ull,  64, 64, PromptIcon::UP        ,  32.0f,  33.0f}, // PSP_DPAD_UP
    {0xee5e95895024092full, 128, 64, PromptIcon::LTRIGGER  ,  64.0f,  32.0f}, // PSP_LEFT_TRIGGER
    {0x2c99e378bdf86113ull,  32, 32, PromptIcon::LTRIGGER  ,  16.0f,  15.5f}, // PSP_LEFT_TRIGGER
    {0x078e5af0285a1948ull, 128, 64, PromptIcon::RTRIGGER  ,  64.0f,  32.0f}, // PSP_RIGHT_TRIGGER
    {0xccbffcf1bdf8c076ull,  32, 32, PromptIcon::RTRIGGER  ,  16.0f,  15.5f}, // PSP_RIGHT_TRIGGER
    {0xc6fbfda00aa5ba9full,  64, 64, PromptIcon::SQUARE    ,  32.0f,  32.0f}, // PSP_SQUARE_BUTTON
    {0x85134237906c1b34ull,  32, 32, PromptIcon::SQUARE    ,  16.0f,  16.0f}, // PSP_SQUARE_BUTTON
    {0x6c3b02ab2e5f4688ull,  64, 64, PromptIcon::TRIANGLE  ,  32.0f,  32.0f}, // PSP_TRIANGLE_BUTTON
    {0xf8cbfe23b81644b6ull,  32, 32, PromptIcon::TRIANGLE  ,  16.0f,  16.0f}, // PSP_TRIANGLE_BUTTON
    {0x0e94fad6aa2a0badull,  64, 64, PromptIcon::CROSS     ,  32.0f,  32.0f}, // PSP_X_BUTTON
    {0x931c5b48544334d2ull,  32, 32, PromptIcon::CROSS     ,  16.0f,  16.0f}, // PSP_X_BUTTON
    {0x3958576d03135c95ull,  32, 32, PromptIcon::SELECT    ,  16.0f,  15.0f}, // SELECT_OFF
    {0x1970d242acf0407full,  64, 32, PromptIcon::SELECT    ,  31.5f,  17.0f}, // SELECT_OFF
    {0x1a8ec61dc8f558b0ull,  64, 32, PromptIcon::SELECT    ,  32.0f,  17.0f, 1.3f}, // SELECT_ON
    {0x6bab840854c992e5ull,  64, 64, PromptIcon::SQUARE    ,  33.0f,  32.0f}, // SQUAREBUTTON
    {0xaab1284007607241ull,  32, 32, PromptIcon::START     ,  16.0f,  15.0f}, // START_OFF
    {0x43c20385af7f023full,  64, 32, PromptIcon::START     ,  32.0f,  16.0f, 1.3f}, // START_ON
    {0xb1c2e0f98bf247a5ull,  64, 64, PromptIcon::TRIANGLE  ,  32.0f,  32.5f}, // TRIANGLEBUTTON
    {0x8dab93e2d1fee837ull,  64, 64, PromptIcon::CROSS     ,  32.5f,  32.0f}, // XBUTTON
};

} // namespace

uint8_t identify_prompt_texture(const uint32_t* rgba, uint32_t width, uint32_t height) noexcept {
    const bool size_ok = (width == 32u && height == 32u) || (width == 64u && (height == 32u || height == 64u)) ||
                         (width == 128u && height == 64u);
    if (rgba == nullptr || !size_ok) return 0;
    uint64_t h = 0xCBF29CE484222325ull;
    const size_t count = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < count; ++i) h = (h ^ rgba[i]) * 0x100000001B3ull;
    for (size_t i = 0; i < std::size(kKnownIcons); ++i) {
        if (kKnownIcons[i].hash == h && kKnownIcons[i].width == width && kKnownIcons[i].height == height) {
            return static_cast<uint8_t>(i + 1u);
        }
    }
    return 0;
}

PromptIcon prompt_icon(uint8_t prompt) noexcept {
    return (prompt == 0u || prompt > std::size(kKnownIcons)) ? PromptIcon::NONE : kKnownIcons[prompt - 1u].icon;
}

const PromptPictures::Source& PromptPictures::source(const std::string& name) {
    const auto [it, fresh] = sources_.try_emplace(name);
    if (!fresh) return it->second;
    const char* base = SDL_GetBasePath();
    const std::string path = std::string(base ? base : "") + "prompts/" + name + ".png";
    SDL_Surface* png = SDL_LoadPNG(path.c_str());
    SDL_Surface* s   = png ? SDL_ConvertSurface(png, SDL_PIXELFORMAT_RGBA32) : nullptr;
    if (s != nullptr && s->w > 0 && s->h > 0 && s->w <= 1024 && s->h <= 1024) {
        it->second.width  = static_cast<uint32_t>(s->w);
        it->second.height = static_cast<uint32_t>(s->h);
        it->second.rgba.resize(static_cast<size_t>(s->w) * s->h);
        for (int y = 0; y < s->h; ++y) {
            SDL_memcpy(it->second.rgba.data() + static_cast<size_t>(y) * s->w,
                       static_cast<const uint8_t*>(s->pixels) + static_cast<size_t>(y) * s->pitch,
                       static_cast<size_t>(s->w) * 4u);
        }
    } else {
        std::printf("[psp_gfx] No button picture: %s\n", path.c_str()); // once per name
    }
    SDL_DestroySurface(s);
    SDL_DestroySurface(png);
    return it->second;
}

const PromptPictures::Picture& PromptPictures::get(uint8_t prompt, const std::string& name, uint32_t scale) {
    scale = std::clamp<uint32_t>(scale, 1u, 8u);
    const std::string key = name + '/' + std::to_string(prompt) + '/' + std::to_string(scale);
    const auto [it, fresh] = pictures_.try_emplace(key);
    Picture& out = it->second;
    if (!fresh || prompt_icon(prompt) == PromptIcon::NONE) return out;
    const Source& src = source(name);
    if (src.rgba.empty()) return out;

    const KnownIcon& icon = kKnownIcons[prompt - 1u];
    const float tw = static_cast<float>(icon.width), th = static_cast<float>(icon.height);
    // The 32-texel pictures are 18 texels tall with a wide empty border, the others nearly fill their texture.
    const float want_h = (icon.width == 32u) ? 18.0f : (icon.height == 32u) ? 25.0f : 54.0f;
    const float ratio  = static_cast<float>(src.width) / static_cast<float>(src.height) / icon.stretch;
    // The label starts right after the original picture: wide keys grow to the left only.
    const float right = (icon.icon == PromptIcon::SELECT || icon.icon == PromptIcon::START) ? tw - 0.5f
                      : (icon.width == 32u) ? 27.0f : (icon.icon == PromptIcon::DPAD) ? 58.5f : tw - 2.5f;
    const float fit    = std::min(1.0f, (right - 0.5f) / (want_h * ratio));
    const float gh = want_h * fit, gw = gh * ratio;
    const float x0 = std::clamp(icon.cx - gw * 0.5f, 0.5f, std::max(0.5f, right - gw));
    const float y0 = std::clamp(icon.cy - gh * 0.5f, 0.5f, th - 0.5f - gh);

    out.width  = icon.width * scale;
    out.height = icon.height * scale;
    out.rgba.assign(static_cast<size_t>(out.width) * out.height, src.rgba[0] & 0x00FFFFFFu);
    const float step = static_cast<float>(src.height) / (gh * static_cast<float>(scale)); // source texels per output texel
    const float step_x = step * icon.stretch;
    auto overlap = [](float a, float b, uint32_t i) {
        return std::max(0.0f, std::min(b, static_cast<float>(i + 1u)) - std::max(a, static_cast<float>(i)));
    };
    for (uint32_t y = 0; y < out.height; ++y) {
        const float sy0 = (static_cast<float>(y) - y0 * static_cast<float>(scale)) * step, sy1 = sy0 + step;
        if (sy1 <= 0.0f || sy0 >= static_cast<float>(src.height)) continue;
        for (uint32_t x = 0; x < out.width; ++x) {
            const float sx0 = (static_cast<float>(x) - x0 * static_cast<float>(scale)) * step_x, sx1 = sx0 + step_x;
            if (sx1 <= 0.0f || sx0 >= static_cast<float>(src.width)) continue;
            float sum[4]{};
            const uint32_t yb = std::min(src.height, static_cast<uint32_t>(std::ceil(sy1)));
            const uint32_t xb = std::min(src.width, static_cast<uint32_t>(std::ceil(sx1)));
            for (uint32_t v = static_cast<uint32_t>(std::max(0.0f, sy0)); v < yb; ++v) {
                for (uint32_t u = static_cast<uint32_t>(std::max(0.0f, sx0)); u < xb; ++u) {
                    const uint32_t p = src.rgba[static_cast<size_t>(v) * src.width + u];
                    const float    a = overlap(sy0, sy1, v) * overlap(sx0, sx1, u) * static_cast<float>(p >> 24);
                    for (int c = 0; c < 3; ++c) sum[c] += a * static_cast<float>((p >> (8 * c)) & 0xFFu);
                    sum[3] += a;
                }
            }
            if (sum[3] <= 0.0f) continue;
            uint32_t p = static_cast<uint32_t>(std::min(255.0f, sum[3] / (step * step_x) + 0.5f)) << 24;
            for (int c = 0; c < 3; ++c) p |= static_cast<uint32_t>(std::min(255.0f, sum[c] / sum[3] + 0.5f)) << (8 * c);
            out.rgba[static_cast<size_t>(y) * out.width + x] = p;
        }
    }
    out.hash = 0xCBF29CE484222325ull;
    for (const char c : key) out.hash = (out.hash ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
    return out;
}

} // namespace psp_gfx
