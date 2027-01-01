#pragma once
/// Button prompts: the game draws each PSP button as a small texture of its own. Those textures are recognised by their
/// pixels, and the same quad is drawn with a keyboard, mouse or gamepad picture instead. Guest code and ISO stay untouched.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace psp_gfx {

enum class PromptIcon : uint8_t {
    NONE = 0, CROSS, CIRCLE, SQUARE, TRIANGLE, LTRIGGER, RTRIGGER, SELECT, START,
    DPAD, UP, DOWN, LEFT, RIGHT, LEFT_RIGHT, UP_DOWN,
};

/// Index (1-based, 0 = not a button) of a decoded guest texture in the table of known button pictures.
[[nodiscard]] uint8_t identify_prompt_texture(const uint32_t* rgba, uint32_t width, uint32_t height) noexcept;
[[nodiscard]] PromptIcon prompt_icon(uint8_t prompt) noexcept;

/// Loads "<exe folder>/prompts/<name>.png" on demand and fits it into the layout of the guest texture it replaces.
class PromptPictures {
public:
    struct Picture {
        uint32_t              width = 0, height = 0;
        uint64_t              hash  = 0;
        std::vector<uint32_t> rgba; // empty: no such file, keep the game's own picture
    };
    /// `scale` = output texels per guest texel.
    const Picture& get(uint8_t prompt, const std::string& name, uint32_t scale);

private:
    struct Source {
        uint32_t              width = 0, height = 0;
        std::vector<uint32_t> rgba;
    };
    const Source& source(const std::string& name);

    std::unordered_map<std::string, Source>  sources_;
    std::unordered_map<std::string, Picture> pictures_;
};

} // namespace psp_gfx
