#pragma once

#include "psp_hle/cpu_context.hpp"

#include <cstdint>

namespace psp_hle {

/// Initialize (or reset) Kernel HLE state and the user-mode SysMem heap.
/// @param heap_start_vaddr First guest virtual address available for SysMem allocations
///                         (e.g. aligned end of loaded PRX, or 0 for default 0x09000000).
void init_kernel_hle(uint32_t heap_start_vaddr = 0x09000000u);

/// Register all Kernel HLE NID handlers (ThreadManForUser, SysMemUserForUser,
/// LoadExecForUser, UtilsForUser, sceRtc) in NidTable::global().
void register_kernel_hle();

/// Drive the cooperative fiber-based PSP thread scheduler until all threads exit,
/// execution halts (ctx.halted), no runnable/delayed threads remain, or max_yields > 0 is reached.
void kernel_run_scheduler(CpuContext& boot_ctx, GuestMemory& mem, uint64_t max_yields = 0);

/// Cooperative yield helper for other HLE subsystems (e.g. io_hle) if called from a fiber.
void kernel_yield();

/// Put the currently executing PSP thread into a timed WAIT_DELAY for delay_us microseconds.
void kernel_delay_thread(uint32_t delay_us);

/// Put the currently executing PSP thread into WAIT_DELAY until the next VBlank boundary.
void kernel_wait_vblank();

/// Advance virtual kernel time by delta_us microseconds (e.g. on VBlank).
void kernel_advance_time(uint64_t delta_us);

/// Called after every system call. Guest time stands still while a thread runs, so a thread that polls something in a
/// loop (instead of sleeping) would wait forever; after very many calls without any time passing it is made to sleep.
void kernel_note_call(uint32_t nid, const char* name);

/// Return true if virtual_time_us has reached next_vblank_us.
[[nodiscard]] bool kernel_vblank_pending();

/// Return the currently executing PSP thread UID (1 if outside scheduler).
[[nodiscard]] int32_t kernel_current_thread_id();

} // namespace psp_hle
