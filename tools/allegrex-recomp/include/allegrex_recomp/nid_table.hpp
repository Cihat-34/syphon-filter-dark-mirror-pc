#pragma once

#include <cstdint>
#include <string_view>

namespace allegrex_recomp {

// Clean-room PSP SDK NID -> symbol name lookup.
// Returns nullptr if the NID is unknown.
[[nodiscard]] const char* lookup_psp_nid_name(uint32_t nid, std::string_view library = {}) noexcept;

} // namespace allegrex_recomp
