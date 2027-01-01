#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace allegrex_recomp {

struct AddressRange {
    uint32_t start = 0; // Inclusive virtual address
    uint32_t end   = 0; // Exclusive virtual address

    [[nodiscard]] constexpr bool contains(uint32_t vaddr) const noexcept {
        return vaddr >= start && vaddr < end;
    }
};

struct TargetConfig {
    std::string               disc_id;
    uint32_t                  base_addr  = 0x08804000u;
    std::string               boot_path  = "PSP_GAME/SYSDIR/BOOT.BIN";
    uint32_t                  chunk_size = 250u;
    std::vector<AddressRange> raw_exclude_ranges;

    [[nodiscard]] std::vector<AddressRange> resolved_exclude_ranges() const;
};

bool load_target_config(const std::string& toml_path, TargetConfig& out, std::string* err_out = nullptr);

} // namespace allegrex_recomp
