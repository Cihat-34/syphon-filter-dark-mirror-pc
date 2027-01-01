#pragma once

#include <cstdint>

namespace psp_hle {

/// Initialize (or reset) PSP GE (Graphics Engine) HLE state.
void init_ge_hle();

/// Register all sceGe_user NID handlers in NidTable::global().
void register_ge_hle();

} // namespace psp_hle
