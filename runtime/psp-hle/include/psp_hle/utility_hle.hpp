#pragma once

#include "psp_hle/cpu_context.hpp"

namespace psp_hle {

void init_utility_hle();
void register_utility_hle();

void hle_sceUtilitySavedataInitStart(CpuContext& ctx, GuestMemory& mem);
void hle_sceUtilitySavedataGetStatus(CpuContext& ctx, GuestMemory& mem);
void hle_sceUtilitySavedataUpdate(CpuContext& ctx, GuestMemory& mem);
void hle_sceUtilitySavedataShutdownStart(CpuContext& ctx, GuestMemory& mem);

} // namespace psp_hle
