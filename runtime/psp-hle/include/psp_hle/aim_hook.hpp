#pragma once

#include "psp_hle/cpu_context.hpp"

#include <cstdint>

namespace psp_hle {

/// Wraps the guest camera-control listeners. Call after register_recomp_functions().
void install_aim_hooks();

/// Debug only (SF_DEBUG_DIR): scripted pad input and guest RAM dumps for unattended runs.
void debug_apply_pad(GuestMemory& mem, uint32_t& buttons, uint8_t& lx, uint8_t& ly);

} // namespace psp_hle
