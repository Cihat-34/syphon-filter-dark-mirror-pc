#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bend_common {

struct AddressRange {
    uint32_t start = 0;
    uint32_t end   = 0;
};

struct BendTargetConfig {
    std::string               disc_id;
    std::string               title;
    std::string               boot_path         = "PSP_GAME/SYSDIR/BOOT.BIN";
    uint32_t                  base_addr         = 0x08804000u;
    uint32_t                  cpu_mhz           = 266u;
    bool                      has_havok         = false;
    bool                      has_underwater    = false;
    std::vector<std::string>  external_prx;
    std::vector<AddressRange> exclude_code_ranges;

    [[nodiscard]] bool is_excluded_code(uint32_t offset_from_text) const noexcept {
        for (const auto& r : exclude_code_ranges) {
            if (offset_from_text >= r.start && offset_from_text < r.end) {
                return true;
            }
        }
        return false;
    }

    static BendTargetConfig dark_mirror_default();
    static BendTargetConfig logans_shadow_default();
    static bool load_from_toml(const std::string& path, BendTargetConfig& out, std::string* err_out = nullptr);
};

} // namespace bend_common
