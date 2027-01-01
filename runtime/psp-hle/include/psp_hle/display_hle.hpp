#pragma once

#include <cstdint>

namespace psp_hle {

void init_display_hle();
void register_display_hle();
[[nodiscard]] bool display_is_known_fbp(uint32_t normalized_fbp) noexcept;
[[nodiscard]] uint32_t display_pixel_format() noexcept;

} // namespace psp_hle
