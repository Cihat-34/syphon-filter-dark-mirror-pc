#include "psp_gfx/texture_mods.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

namespace psp_gfx {
namespace {

struct ModTexture {
    uint32_t              width = 0, height = 0;
    uint64_t              hash  = 0;
    std::filesystem::path path;
};

std::vector<ModTexture> scan() {
    namespace fs = std::filesystem;
    std::vector<ModTexture> found;
    std::error_code         ec;
    for (fs::directory_iterator mod("mods", ec), end; !ec && mod != end; mod.increment(ec)) {
        std::error_code tex_ec;
        for (fs::directory_iterator it(mod->path() / "textures", tex_ec), tex_end; !tex_ec && it != tex_end;
             it.increment(tex_ec)) {
            ModTexture         t;
            unsigned long long hash = 0;
            const std::string  name = it->path().stem().string();
            if (it->path().extension() != ".png" ||
                std::sscanf(name.c_str(), "%ux%u_%16llx", &t.width, &t.height, &hash) != 3) {
                continue;
            }
            t.hash = hash;
            t.path = it->path();
            found.push_back(std::move(t));
        }
    }
    // Later mod names win, as for replaced files.
    std::sort(found.begin(), found.end(), [](const ModTexture& a, const ModTexture& b) { return a.path > b.path; });
    if (!found.empty()) std::printf("[mods] %zu replacement texture(s)\n", found.size());
    return found;
}

const std::vector<ModTexture>& textures() {
    static const std::vector<ModTexture> list = scan();
    return list;
}

} // namespace

uint16_t find_texture_mod(const uint32_t* rgba, uint32_t width, uint32_t height) {
    const auto& list = textures();
    const auto  size_matches = [&](const ModTexture& t) { return t.width == width && t.height == height; };
    if (rgba == nullptr || std::none_of(list.begin(), list.end(), size_matches)) return 0;
    uint64_t     h     = 0xCBF29CE484222325ull;
    const size_t count = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < count; ++i) h = (h ^ rgba[i]) * 0x100000001B3ull;
    for (size_t i = 0; i < list.size() && i < 0xFFFFu; ++i) {
        if (size_matches(list[i]) && list[i].hash == h) return static_cast<uint16_t>(i + 1u);
    }
    return 0;
}

const TextureMods::Picture& TextureMods::get(uint16_t index, uint32_t scale) {
    const auto [it, fresh] = pictures_.try_emplace((static_cast<uint32_t>(index) << 8) | std::min(scale, 255u));
    Picture& out = it->second;
    if (!fresh || index == 0u || index > textures().size()) return out;
    const ModTexture& mod = textures()[index - 1u];

    SDL_Surface* png = SDL_LoadPNG(mod.path.string().c_str());
    SDL_Surface* s   = png ? SDL_ConvertSurface(png, SDL_PIXELFORMAT_RGBA32) : nullptr;
    if (s != nullptr && s->w > 0 && s->h > 0 && s->w <= 4096 && s->h <= 4096) {
        const uint32_t sw = static_cast<uint32_t>(s->w), sh = static_cast<uint32_t>(s->h);
        out.width  = std::min(sw, mod.width * std::max(scale, 1u));
        out.height = std::min(sh, mod.height * std::max(scale, 1u));
        out.rgba.resize(static_cast<size_t>(out.width) * out.height);
        const float fx = static_cast<float>(sw) / static_cast<float>(out.width);
        const float fy = static_cast<float>(sh) / static_cast<float>(out.height);
        const auto  overlap = [](float a, float b, uint32_t i) {
            return std::max(0.0f, std::min(b, static_cast<float>(i + 1u)) - std::max(a, static_cast<float>(i)));
        };
        // Alpha weighted area average.
        for (uint32_t y = 0; y < out.height; ++y) {
            const float y0 = static_cast<float>(y) * fy, y1 = y0 + fy;
            for (uint32_t x = 0; x < out.width; ++x) {
                const float x0 = static_cast<float>(x) * fx, x1 = x0 + fx;
                float       sum[4]{};
                uint32_t    nearest = 0;
                for (uint32_t v = static_cast<uint32_t>(y0); v < sh && static_cast<float>(v) < y1; ++v) {
                    const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(s->pixels) +
                                                                        static_cast<size_t>(v) * s->pitch);
                    for (uint32_t u = static_cast<uint32_t>(x0); u < sw && static_cast<float>(u) < x1; ++u) {
                        const uint32_t p = nearest = row[u];
                        const float    a = overlap(y0, y1, v) * overlap(x0, x1, u) * static_cast<float>(p >> 24);
                        for (int c = 0; c < 3; ++c) sum[c] += a * static_cast<float>((p >> (8 * c)) & 0xFFu);
                        sum[3] += a;
                    }
                }
                uint32_t p = nearest & 0x00FFFFFFu; // transparent texels keep their colour for the texture filter
                if (sum[3] > 0.0f) {
                    p = static_cast<uint32_t>(std::min(255.0f, sum[3] / (fx * fy) + 0.5f)) << 24;
                    for (int c = 0; c < 3; ++c) {
                        p |= static_cast<uint32_t>(std::min(255.0f, sum[c] / sum[3] + 0.5f)) << (8 * c);
                    }
                }
                out.rgba[static_cast<size_t>(y) * out.width + x] = p;
            }
        }
        out.hash = (mod.hash ^ scale) * 0x100000001B3ull;
    } else {
        std::printf("[mods] Unreadable texture: %s\n", mod.path.string().c_str()); // once per file and scale
    }
    SDL_DestroySurface(s);
    SDL_DestroySurface(png);
    return out;
}

} // namespace psp_gfx
