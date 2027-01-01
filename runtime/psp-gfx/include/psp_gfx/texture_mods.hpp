#pragma once
/// High resolution stand-ins for guest textures: "mods/<mod>/textures/<W>x<H>_<hash>.png", where W x H is the size of
/// the guest texture and <hash> the FNV-1a hash of its decoded RGBA words (16 lower case hex digits). The quads keep
/// their texture coordinates, so a stand-in may have any resolution as long as its layout matches.

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace psp_gfx {

/// Index (1-based, 0 = none) of the stand-in for a decoded guest texture. Costs nothing without mods.
[[nodiscard]] uint16_t find_texture_mod(const uint32_t* rgba, uint32_t width, uint32_t height);

class TextureMods {
public:
    struct Picture {
        uint32_t              width = 0, height = 0;
        uint64_t              hash  = 0;
        std::vector<uint32_t> rgba; // empty: unreadable file, keep the game's own texture
    };
    /// `scale` = output texels per guest texel; the file is only ever scaled down, so that thin strokes stay smooth.
    const Picture& get(uint16_t index, uint32_t scale);

private:
    std::unordered_map<uint32_t, Picture> pictures_;
};

} // namespace psp_gfx
