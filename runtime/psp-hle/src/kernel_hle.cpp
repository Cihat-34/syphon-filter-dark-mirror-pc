#include "psp_hle/kernel_hle.hpp"
#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/ge_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/recomp_abi.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace psp_hle {

void display_pace_vblank(uint64_t virtual_time_us);

namespace {

constexpr uint64_t kVblankPeriodUs = 16683ull; // 59.94 Hz (1,000,000 / 59.94005994)
// System calls a thread may make without any guest time passing before it counts as polling (kernel_note_call);
// the busiest moment of ordinary play stays below 3000
constexpr uint32_t kPollCallLimit = 10000u;

// -----------------------------------------------------------------------------
// PSP Kernel Constants & Error Codes
// -----------------------------------------------------------------------------
constexpr uint32_t SCE_KERNEL_ERROR_OK             = 0x00000000u;
constexpr uint32_t SCE_KERNEL_ERROR_ILLEGAL_ADDR   = 0x800200D3u;
constexpr uint32_t SCE_KERNEL_ERROR_ILLEGAL_SIZE   = 0x800200D6u;
constexpr uint32_t SCE_KERNEL_ERROR_NO_MEMORY      = 0x80020190u;
constexpr uint32_t SCE_KERNEL_ERROR_UNKNOWN_UID    = 0x80020197u;
constexpr uint32_t SCE_KERNEL_ERROR_UNKNOWN_THID   = 0x80020198u;
constexpr uint32_t SCE_KERNEL_ERROR_UNKNOWN_SEMID  = 0x8002019Cu;
constexpr uint32_t SCE_KERNEL_ERROR_UNKNOWN_EVFID  = 0x8002019Du;
constexpr uint32_t SCE_KERNEL_ERROR_UNKNOWN_CBID   = 0x800201A2u;
constexpr uint32_t SCE_KERNEL_ERROR_WAIT_TIMEOUT   = 0x800201A8u;
constexpr uint32_t SCE_KERNEL_ERROR_WAIT_CANCEL    = 0x800201A9u;
constexpr uint32_t SCE_KERNEL_ERROR_SEMA_ZERO      = 0x800201B8u;
constexpr uint32_t SCE_KERNEL_ERROR_EVF_COND       = 0x800201BDu;

constexpr uint32_t PSP_THREAD_RUNNING = 0x01u;
constexpr uint32_t PSP_THREAD_READY   = 0x02u;
constexpr uint32_t PSP_THREAD_WAIT    = 0x04u;
constexpr uint32_t PSP_THREAD_SUSPEND = 0x08u;
constexpr uint32_t PSP_THREAD_STOPPED = 0x10u; // DORMANT
constexpr uint32_t PSP_THREAD_KILLED  = 0x20u; // DEAD

constexpr uint32_t PSP_EVENT_WAITOR       = 0x01u;
constexpr uint32_t PSP_EVENT_WAITCLEARALL = 0x10u;
constexpr uint32_t PSP_EVENT_WAITCLEAR    = 0x20u;

constexpr uint32_t PSP_SMEM_High        = 1u;
constexpr uint32_t PSP_SMEM_Addr        = 2u;
constexpr uint32_t PSP_SMEM_LowAligned  = 3u;
constexpr uint32_t PSP_SMEM_HighAligned = 4u;

constexpr uint32_t RAM_END_VADDR     = GuestMemory::RAM_BASE + GuestMemory::RAM_SIZE; // 0x0A000000
constexpr uint32_t DEFAULT_HEAP_BASE = 0x09000000u;
constexpr uint32_t VOLATILE_MEM_BASE = 0x08400000u;
constexpr uint32_t VOLATILE_MEM_SIZE = 0x00400000u;
constexpr uint32_t SCE_POWER_ERROR_VOLATILE_MEM_IN_USE = 0x802B0200u;
constexpr uint32_t DEFAULT_STACK_SZ  = 64u * 1024u;
constexpr SIZE_T   HOST_FIBER_STACK  = 1024u * 1024u;

// -----------------------------------------------------------------------------
// Kernel Object Types
// -----------------------------------------------------------------------------
enum class ThreadState {
    DORMANT,
    READY,
    RUNNING,
    WAIT_DELAY,
    WAIT_SLEEP,
    WAIT_SEMA,
    WAIT_EVF,
    WAIT_THREAD_END,
    SUSPENDED,
    DEAD
};

struct PspThread {
    int32_t     uid               = 0;
    std::string name;
    uint32_t    entry_vaddr       = 0;
    int32_t     init_priority     = 32;
    int32_t     current_priority  = 32;
    uint32_t    attr              = 0;
    uint32_t    stack_vaddr       = 0;
    uint32_t    stack_size        = DEFAULT_STACK_SZ;
    int32_t     stack_block_uid   = 0;
    ThreadState state             = ThreadState::DORMANT;
    int32_t     wakeup_count      = 0;
    int32_t     exit_status       = 0;
    uint64_t    wait_deadline_us  = 0;
    bool        has_timeout       = false;
    uint32_t    wait_result       = SCE_KERNEL_ERROR_OK;
    int32_t     wait_obj_uid      = 0;
    int32_t     wait_sema_count   = 0;
    uint32_t    wait_evf_bits     = 0;
    uint32_t    wait_evf_mode     = 0;
    uint32_t    wait_evf_out_addr = 0;
    bool        delete_on_exit    = false;
    bool        suspended         = false;
    bool        in_cb_wait        = false;
    bool        cb_woken          = false;
    CpuContext  ctx{};
    LPVOID      fiber             = nullptr;
};

struct PspSema {
    int32_t             uid           = 0;
    std::string         name;
    uint32_t            attr          = 0;
    int32_t             init_count    = 0;
    int32_t             current_count = 0;
    int32_t             max_count     = 1;
    std::deque<int32_t> wait_queue;
};

struct PspEventFlag {
    int32_t              uid             = 0;
    std::string          name;
    uint32_t             attr            = 0;
    uint32_t             init_pattern    = 0;
    uint32_t             current_pattern = 0;
    std::vector<int32_t> wait_queue;
};

struct PspCallback {
    int32_t     uid          = 0;
    std::string name;
    int32_t     thread_uid   = 0;
    uint32_t    func_vaddr   = 0;
    uint32_t    common_arg   = 0;
    int32_t     notify_count = 0;
    int32_t     notify_arg   = 0;
};

struct MemBlock {
    int32_t     uid          = 0;
    std::string name;
    int32_t     partition_id = 2;
    uint32_t    vaddr        = 0;
    uint32_t    size         = 0;
    bool        free         = true;
};

// -----------------------------------------------------------------------------
// Global Kernel State
// -----------------------------------------------------------------------------
struct PspSubIntr {
    uint32_t handler_vaddr = 0;
    uint32_t arg           = 0;
    bool     enabled       = false;
};

struct KernelState {
    int32_t  next_uid            = 2; // 1 reserved for boot/fallback thread
    uint64_t virtual_time_us     = 1000000ull;
    uint32_t compiled_sdk_ver    = 0;
    uint32_t compiler_ver        = 0;
    int32_t  exit_callback_uid   = 0;
    bool     dispatch_suspended  = false;
    bool     volatile_mem_locked = false;
    uint32_t heap_start_vaddr    = DEFAULT_HEAP_BASE;
    uint32_t intr_stack_vaddr    = 0;

    std::unordered_map<int32_t, PspThread>    threads;
    std::vector<int32_t>                      thread_order;
    std::vector<PspThread*>                   thread_ptrs;
    uint64_t                                  earliest_timeout_us = UINT64_MAX;
    std::unordered_map<int32_t, PspSema>      semas;
    std::unordered_map<int32_t, PspEventFlag> event_flags;
    std::unordered_map<int32_t, PspCallback>  callbacks;
    std::unordered_map<uint64_t, PspSubIntr>  sub_intrs;
    std::vector<MemBlock>                     mem_blocks;
    std::array<int32_t, 16>                   power_cb_slots{};
    uint64_t                                  next_vblank_us = 1000000ull + kVblankPeriodUs;

    LPVOID       scheduler_fiber = nullptr;
    PspThread*   current_thread  = nullptr;
    GuestMemory* active_mem      = nullptr;
    CpuContext*  boot_ctx        = nullptr;
    size_t       rr_cursor       = 0;

    std::vector<int32_t>                         timed_out_semas_scratch;
    std::vector<int32_t>                         evf_remaining_scratch;
    std::vector<std::pair<uint32_t, PspSubIntr>> vblank_handlers_scratch;

    void reset(uint32_t heap_base) {
        for (auto& [id, th] : threads) {
            if (th.fiber) {
                DeleteFiber(th.fiber);
                th.fiber = nullptr;
            }
        }
        threads.clear();
        thread_order.clear();
        thread_ptrs.clear();
        earliest_timeout_us = UINT64_MAX;
        semas.clear();
        event_flags.clear();
        callbacks.clear();
        sub_intrs.clear();
        mem_blocks.clear();
        power_cb_slots.fill(-1);

        next_uid           = 2;
        virtual_time_us    = 1000000ull;
        next_vblank_us     = 1000000ull + kVblankPeriodUs;
        compiled_sdk_ver   = 0;
        compiler_ver       = 0;
        exit_callback_uid   = 0;
        dispatch_suspended  = false;
        volatile_mem_locked = false;
        intr_stack_vaddr    = 0;
        scheduler_fiber     = nullptr;
        current_thread     = nullptr;
        active_mem         = nullptr;
        boot_ctx           = nullptr;
        rr_cursor          = 0;

        uint32_t aligned_base = (heap_base == 0) ? DEFAULT_HEAP_BASE : ((heap_base + 255u) & ~255u);
        if (aligned_base < GuestMemory::RAM_BASE) {
            aligned_base = DEFAULT_HEAP_BASE;
        }
        if (aligned_base >= RAM_END_VADDR) {
            aligned_base = RAM_END_VADDR - 0x00100000u;
        }
        heap_start_vaddr = aligned_base;

        MemBlock initial{};
        initial.uid          = 0;
        initial.name         = "free";
        initial.partition_id = 2;
        initial.vaddr        = heap_start_vaddr;
        initial.size         = RAM_END_VADDR - heap_start_vaddr;
        initial.free         = true;
        mem_blocks.push_back(initial);
    }
};

KernelState& g_kernel() {
    static KernelState state;
    return state;
}

// -----------------------------------------------------------------------------
// SysMem Allocator Helpers
// -----------------------------------------------------------------------------
uint32_t align_up(uint32_t val, uint32_t align) {
    if (align <= 1u) return val;
    const uint32_t mask = align - 1u;
    return (val + mask) & ~mask;
}

void coalesce_free_blocks(std::vector<MemBlock>& blocks) {
    for (size_t i = 0; i + 1 < blocks.size();) {
        if (blocks[i].free && blocks[i + 1].free &&
            blocks[i].vaddr + blocks[i].size == blocks[i + 1].vaddr) {
            blocks[i].size += blocks[i + 1].size;
            blocks.erase(blocks.begin() + static_cast<ptrdiff_t>(i + 1));
        } else {
            ++i;
        }
    }
}

int32_t alloc_mem_block(int32_t partition_id, const char* name, uint32_t type, uint32_t size, uint32_t addr_or_align) {
    if (size == 0) {
        return static_cast<int32_t>(SCE_KERNEL_ERROR_ILLEGAL_SIZE);
    }
    auto& k = g_kernel();
    const uint32_t req_size = align_up(size, 16u);
    uint32_t align = 16u;
    if ((type == PSP_SMEM_LowAligned || type == PSP_SMEM_HighAligned) && addr_or_align >= 16u) {
        align = addr_or_align;
    }

    if (type == PSP_SMEM_Addr) {
        const uint32_t target = addr_or_align;
        for (size_t i = 0; i < k.mem_blocks.size(); ++i) {
            auto& b = k.mem_blocks[i];
            if (!b.free) continue;
            if (target >= b.vaddr && target + req_size <= b.vaddr + b.size) {
                const uint32_t prefix = target - b.vaddr;
                const uint32_t suffix = (b.vaddr + b.size) - (target + req_size);
                const int32_t uid = k.next_uid++;

                MemBlock alloc_blk{uid, name ? name : "mem", partition_id, target, req_size, false};
                std::vector<MemBlock> replacement;
                if (prefix > 0) {
                    replacement.push_back(MemBlock{0, "free", partition_id, b.vaddr, prefix, true});
                }
                replacement.push_back(alloc_blk);
                if (suffix > 0) {
                    replacement.push_back(MemBlock{0, "free", partition_id, target + req_size, suffix, true});
                }
                k.mem_blocks.erase(k.mem_blocks.begin() + static_cast<ptrdiff_t>(i));
                k.mem_blocks.insert(k.mem_blocks.begin() + static_cast<ptrdiff_t>(i),
                                    replacement.begin(), replacement.end());
                return uid;
            }
        }
        return static_cast<int32_t>(SCE_KERNEL_ERROR_ILLEGAL_ADDR);
    }

    const bool from_high = (type == PSP_SMEM_High || type == PSP_SMEM_HighAligned);
    if (!from_high) {
        for (size_t i = 0; i < k.mem_blocks.size(); ++i) {
            auto& b = k.mem_blocks[i];
            if (!b.free) continue;
            const uint32_t aligned_start = align_up(b.vaddr, align);
            if (aligned_start < b.vaddr || aligned_start + req_size > b.vaddr + b.size) continue;

            const uint32_t prefix = aligned_start - b.vaddr;
            const uint32_t suffix = (b.vaddr + b.size) - (aligned_start + req_size);
            const int32_t uid = k.next_uid++;

            std::vector<MemBlock> replacement;
            if (prefix > 0) {
                replacement.push_back(MemBlock{0, "free", partition_id, b.vaddr, prefix, true});
            }
            replacement.push_back(MemBlock{uid, name ? name : "mem", partition_id, aligned_start, req_size, false});
            if (suffix > 0) {
                replacement.push_back(MemBlock{0, "free", partition_id, aligned_start + req_size, suffix, true});
            }
            k.mem_blocks.erase(k.mem_blocks.begin() + static_cast<ptrdiff_t>(i));
            k.mem_blocks.insert(k.mem_blocks.begin() + static_cast<ptrdiff_t>(i),
                                replacement.begin(), replacement.end());
            return uid;
        }
    } else {
        for (size_t idx = k.mem_blocks.size(); idx-- > 0;) {
            auto& b = k.mem_blocks[idx];
            if (!b.free || b.size < req_size) continue;
            const uint32_t raw_start = (b.vaddr + b.size) - req_size;
            const uint32_t aligned_start = raw_start & ~(align - 1u);
            if (aligned_start < b.vaddr) continue;

            const uint32_t prefix = aligned_start - b.vaddr;
            const uint32_t suffix = (b.vaddr + b.size) - (aligned_start + req_size);
            const int32_t uid = k.next_uid++;

            std::vector<MemBlock> replacement;
            if (prefix > 0) {
                replacement.push_back(MemBlock{0, "free", partition_id, b.vaddr, prefix, true});
            }
            replacement.push_back(MemBlock{uid, name ? name : "mem", partition_id, aligned_start, req_size, false});
            if (suffix > 0) {
                replacement.push_back(MemBlock{0, "free", partition_id, aligned_start + req_size, suffix, true});
            }
            k.mem_blocks.erase(k.mem_blocks.begin() + static_cast<ptrdiff_t>(idx));
            k.mem_blocks.insert(k.mem_blocks.begin() + static_cast<ptrdiff_t>(idx),
                                replacement.begin(), replacement.end());
            return uid;
        }
    }

    return static_cast<int32_t>(SCE_KERNEL_ERROR_NO_MEMORY);
}

int32_t free_mem_block(int32_t block_uid) {
    auto& k = g_kernel();
    for (auto& b : k.mem_blocks) {
        if (!b.free && b.uid == block_uid) {
            b.free = true;
            b.uid  = 0;
            b.name = "free";
            coalesce_free_blocks(k.mem_blocks);
            return 0;
        }
    }
    return static_cast<int32_t>(SCE_KERNEL_ERROR_UNKNOWN_UID);
}

uint32_t get_block_head_addr(int32_t block_uid) {
    for (const auto& b : g_kernel().mem_blocks) {
        if (!b.free && b.uid == block_uid) {
            return b.vaddr;
        }
    }
    return 0u;
}

uint32_t max_free_mem_size() {
    uint32_t best = 0;
    for (const auto& b : g_kernel().mem_blocks) {
        if (b.free && b.size > best) {
            best = b.size;
        }
    }
    return best;
}

uint32_t total_free_mem_size() {
    uint32_t total = 0;
    for (const auto& b : g_kernel().mem_blocks) {
        if (b.free) {
            total += b.size;
        }
    }
    return total;
}

// -----------------------------------------------------------------------------
// Scheduler & Callback Helpers
// -----------------------------------------------------------------------------
void yield_to_scheduler() {
    auto& k = g_kernel();
    if (k.scheduler_fiber && k.current_thread) {
        SwitchToFiber(k.scheduler_fiber);
    }
}

void wake_thread(PspThread& th, uint32_t result) {
    th.state        = ThreadState::READY;
    th.wait_result  = result;
    th.has_timeout  = false;
    th.wait_obj_uid = 0;
    th.in_cb_wait   = false;
    th.cb_woken     = false;
}

void wake_wait_thread_end(int32_t exited_thid) {
    auto& k = g_kernel();
    for (auto& [uid, th] : k.threads) {
        if (th.state == ThreadState::WAIT_THREAD_END && th.wait_obj_uid == exited_thid) {
            wake_thread(th, SCE_KERNEL_ERROR_OK);
        }
    }
}

int32_t check_callbacks_for_thread(int32_t thid, CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    int32_t executed = 0;
    std::vector<int32_t> cb_ids;
    cb_ids.reserve(k.callbacks.size());
    for (const auto& [id, cb] : k.callbacks) {
        if (cb.thread_uid == thid && cb.notify_count > 0) {
            cb_ids.push_back(id);
        }
    }

    for (int32_t id : cb_ids) {
        auto it = k.callbacks.find(id);
        if (it == k.callbacks.end() || it->second.notify_count <= 0) continue;
        const uint32_t func_vaddr = it->second.func_vaddr;
        const int32_t  arg1       = it->second.notify_count;
        const int32_t  arg2       = it->second.notify_arg;
        const uint32_t common     = it->second.common_arg;
        it->second.notify_count   = 0;

        if (func_vaddr != 0) {
            CpuContext saved = ctx;
            ctx.gpr[29] = saved.gpr[29] - 32u;
            ctx.gpr[4]  = static_cast<uint32_t>(arg1);
            ctx.gpr[5]  = static_cast<uint32_t>(arg2);
            ctx.gpr[6]  = common;
            ctx.gpr[31] = 0;
            dispatch_indirect(func_vaddr, ctx, mem);
            const bool halted = ctx.halted;
            ctx = saved;
            ctx.halted = halted;
            executed = 1;
        }
    }
    return executed;
}

// Loading screens: the game's vblank handler wakes its VSyncThread and suspends the main thread, which the
// VSyncThread resumes after drawing. If the screen closes before the first vblank (nothing left to read, as in
// Career Rating), the thread exits on its first wake without resuming, and the main thread stays suspended forever.
constexpr uint32_t kVSyncThreadEntry  = 0x08C0EFE8u;
constexpr uint32_t kVSyncVblankHandler = 0x08C0F0D8u;
constexpr uint32_t kVSyncStatePtr     = 0x08E633B0u;  // -> { .., +8 VSyncThread uid, +0xC main thread uid }

/// Resumes the main thread once the VSyncThread that should have done it has ended.
void resume_main_after_vsync_thread(GuestMemory& mem) {
    auto& k = g_kernel();
    const uint32_t state = mem.read32(kVSyncStatePtr);
    if (state < 0x08800000u || state >= 0x0A000000u) return;
    const auto vsync = k.threads.find(static_cast<int32_t>(mem.read32(state + 8u)));
    if (vsync != k.threads.end() && vsync->second.state != ThreadState::DEAD) return;
    const auto main_th = k.threads.find(static_cast<int32_t>(mem.read32(state + 0xCu)));
    if (main_th == k.threads.end() || !main_th->second.suspended) return;
    main_th->second.suspended = false;
    if (main_th->second.state == ThreadState::SUSPENDED) {
        main_th->second.state = ThreadState::READY;
    }
}

void CALLBACK fiber_entry(LPVOID param) {
    auto* th = static_cast<PspThread*>(param);
    auto& k  = g_kernel();

    if (th && k.active_mem) {
        dispatch_indirect(th->entry_vaddr, th->ctx, *k.active_mem);
        th->exit_status = static_cast<int32_t>(th->ctx.gpr[2]);
        th->state       = ThreadState::DEAD;
        wake_wait_thread_end(th->uid);
        if (th->entry_vaddr == kVSyncThreadEntry) {
            resume_main_after_vsync_thread(*k.active_mem);
        }
    }

    SwitchToFiber(k.scheduler_fiber);
}

void wake_sema_waiters(PspSema& sema) {
    auto& k = g_kernel();
    while (!sema.wait_queue.empty() && sema.current_count > 0) {
        const int32_t waiter_uid = sema.wait_queue.front();
        auto th_it = k.threads.find(waiter_uid);
        if (th_it == k.threads.end() || th_it->second.state != ThreadState::WAIT_SEMA ||
            th_it->second.wait_obj_uid != sema.uid) {
            sema.wait_queue.pop_front();
            continue;
        }
        if (sema.current_count >= th_it->second.wait_sema_count) {
            sema.current_count -= th_it->second.wait_sema_count;
            sema.wait_queue.pop_front();
            wake_thread(th_it->second, SCE_KERNEL_ERROR_OK);
        } else {
            break;
        }
    }
}

bool match_evf_pattern(uint32_t pattern, uint32_t bits, uint32_t mode) {
    if ((mode & PSP_EVENT_WAITOR) != 0) {
        return (pattern & bits) != 0;
    }
    return (pattern & bits) == bits;
}

void wake_evf_waiters(PspEventFlag& evf, GuestMemory& mem) {
    auto& k = g_kernel();
    auto& remaining = k.evf_remaining_scratch;
    remaining.clear();
    remaining.reserve(evf.wait_queue.size());

    for (int32_t waiter_uid : evf.wait_queue) {
        auto th_it = k.threads.find(waiter_uid);
        if (th_it == k.threads.end() || th_it->second.state != ThreadState::WAIT_EVF ||
            th_it->second.wait_obj_uid != evf.uid) {
            continue;
        }
        auto& th = th_it->second;
        if (match_evf_pattern(evf.current_pattern, th.wait_evf_bits, th.wait_evf_mode)) {
            if (th.wait_evf_out_addr != 0) {
                mem.write32(th.wait_evf_out_addr, evf.current_pattern);
            }
            if ((th.wait_evf_mode & PSP_EVENT_WAITCLEAR) != 0) {
                evf.current_pattern &= ~th.wait_evf_bits;
            } else if ((th.wait_evf_mode & PSP_EVENT_WAITCLEARALL) != 0) {
                evf.current_pattern = 0;
            }
            wake_thread(th, SCE_KERNEL_ERROR_OK);
        } else {
            remaining.push_back(waiter_uid);
        }
    }
    evf.wait_queue.swap(remaining);
}

inline void note_timeout_deadline(KernelState& k, uint64_t deadline_us) noexcept {
    if (deadline_us < k.earliest_timeout_us) {
        k.earliest_timeout_us = deadline_us;
    }
}

void process_timeouts() {
    auto& k = g_kernel();
    if (k.virtual_time_us < k.earliest_timeout_us) {
        return;
    }
    k.timed_out_semas_scratch.clear();
    uint64_t next_earliest = UINT64_MAX;
    for (PspThread* th_ptr : k.thread_ptrs) {
        PspThread& th = *th_ptr;
        if (!th.has_timeout) continue;
        if (k.virtual_time_us < th.wait_deadline_us) {
            if (th.wait_deadline_us < next_earliest) {
                next_earliest = th.wait_deadline_us;
            }
            continue;
        }

        if (th.state == ThreadState::WAIT_DELAY) {
            wake_thread(th, SCE_KERNEL_ERROR_OK);
        } else if (th.state == ThreadState::WAIT_SEMA) {
            k.timed_out_semas_scratch.push_back(th.wait_obj_uid);
            wake_thread(th, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        } else if (th.state == ThreadState::WAIT_EVF ||
                   th.state == ThreadState::WAIT_THREAD_END) {
            wake_thread(th, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        }
    }
    k.earliest_timeout_us = next_earliest;
    for (int32_t semid : k.timed_out_semas_scratch) {
        auto sit = k.semas.find(semid);
        if (sit != k.semas.end()) {
            wake_sema_waiters(sit->second);
        }
    }
}

uint32_t psp_thread_status_code(ThreadState st) {
    switch (st) {
        case ThreadState::RUNNING:         return PSP_THREAD_RUNNING;
        case ThreadState::READY:           return PSP_THREAD_READY;
        case ThreadState::WAIT_DELAY:
        case ThreadState::WAIT_SLEEP:
        case ThreadState::WAIT_SEMA:
        case ThreadState::WAIT_EVF:
        case ThreadState::WAIT_THREAD_END: return PSP_THREAD_WAIT;
        case ThreadState::SUSPENDED:       return PSP_THREAD_SUSPEND;
        case ThreadState::DORMANT:         return PSP_THREAD_STOPPED;
        case ThreadState::DEAD:            return PSP_THREAD_KILLED;
    }
    return PSP_THREAD_STOPPED;
}

uint32_t psp_thread_wait_type(ThreadState st) {
    switch (st) {
        case ThreadState::WAIT_SLEEP:      return 1u;
        case ThreadState::WAIT_DELAY:      return 2u;
        case ThreadState::WAIT_SEMA:       return 3u;
        case ThreadState::WAIT_EVF:        return 4u;
        case ThreadState::WAIT_THREAD_END: return 9u;
        default:                           return 0u;
    }
}

void setup_timeout(PspThread& th, uint32_t timeout_ptr, const GuestMemory& mem) {
    if (timeout_ptr != 0 && mem.is_valid(timeout_ptr, 4)) {
        const uint32_t us = mem.read32(timeout_ptr);
        auto& k = g_kernel();
        th.has_timeout      = true;
        th.wait_deadline_us = k.virtual_time_us + us;
        note_timeout_deadline(k, th.wait_deadline_us);
    } else {
        th.has_timeout      = false;
        th.wait_deadline_us = 0;
    }
}

// -----------------------------------------------------------------------------
// ThreadManForUser NIDs
// -----------------------------------------------------------------------------
void hle_sceKernelCreateThread(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const uint32_t name_addr  = ctx.gpr[4];
    const uint32_t entry      = ctx.gpr[5];
    const int32_t  init_prio  = static_cast<int32_t>(ctx.gpr[6]);
    const uint32_t stack_size = ctx.gpr[7];
    const uint32_t attr       = ctx.gpr[8];

    PspThread th{};
    th.uid              = k.next_uid++;
    th.name             = name_addr ? mem.read_cstr(name_addr, 31) : "thread";
    th.entry_vaddr      = entry;
    th.init_priority    = (init_prio > 0) ? init_prio : 32;
    th.current_priority = th.init_priority;
    th.attr             = attr;
    th.stack_size       = (stack_size >= 512u) ? align_up(stack_size, 16u) : DEFAULT_STACK_SZ;
    th.state            = ThreadState::DORMANT;
    th.ctx.reset();
    th.ctx.gpr[28]      = ctx.gpr[28]; // inherit $gp

    const int32_t uid = th.uid;
    auto [emp_it, inserted] = k.threads.emplace(uid, std::move(th));
    (void)inserted;
    k.thread_order.push_back(uid);
    k.thread_ptrs.push_back(&emp_it->second);
    ctx.gpr[2] = static_cast<uint32_t>(uid);
}

void hle_sceKernelStartThread(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const int32_t  thid   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t arglen = ctx.gpr[5];
    const uint32_t argp   = ctx.gpr[6];

    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }

    auto& th = it->second;
    if (th.stack_block_uid == 0) {
        const int32_t blk = alloc_mem_block(2, "stack", PSP_SMEM_High, th.stack_size, 0);
        if (blk < 0) {
            ctx.gpr[2] = SCE_KERNEL_ERROR_NO_MEMORY;
            return;
        }
        th.stack_block_uid = blk;
        th.stack_vaddr     = get_block_head_addr(blk);
    }

    if (th.fiber) {
        DeleteFiber(th.fiber);
        th.fiber = nullptr;
    }
    th.wakeup_count   = 0;
    th.has_timeout    = false;
    th.wait_result    = SCE_KERNEL_ERROR_OK;
    th.wait_obj_uid   = 0;
    th.delete_on_exit = false;
    th.suspended      = false;
    th.in_cb_wait     = false;
    th.cb_woken       = false;

    th.ctx.reset();
    th.ctx.gpr[28] = ctx.gpr[28]; // inherit caller $gp
    th.ctx.pc      = th.entry_vaddr;

    uint32_t sp_top = th.stack_vaddr + th.stack_size;
    if (arglen > 0 && argp != 0 && mem.is_valid(argp, arglen)) {
        const uint32_t aligned_arglen = align_up(arglen, 16u);
        const uint32_t arg_dst = sp_top - aligned_arglen;
        std::vector<uint8_t> tmp(arglen);
        mem.read_bytes(argp, tmp.data(), arglen);
        mem.write_bytes(arg_dst, tmp.data(), arglen);
        th.ctx.gpr[4]  = arglen;
        th.ctx.gpr[5]  = arg_dst;
        th.ctx.gpr[29] = arg_dst - 16u;
    } else {
        th.ctx.gpr[4]  = 0;
        th.ctx.gpr[5]  = 0;
        th.ctx.gpr[29] = sp_top - 16u;
    }

    th.state = ThreadState::READY;
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void exit_current_thread(CpuContext& ctx, bool delete_after) {
    auto& k = g_kernel();
    const int32_t status = static_cast<int32_t>(ctx.gpr[4]);
    if (!k.current_thread) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    k.current_thread->exit_status    = status;
    k.current_thread->state          = ThreadState::DEAD;
    k.current_thread->delete_on_exit = delete_after;
    wake_wait_thread_end(k.current_thread->uid);
    yield_to_scheduler();
}

void hle_sceKernelExitThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    exit_current_thread(ctx, false);
}

void hle_sceKernelExitDeleteThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    exit_current_thread(ctx, true);
}

void hle_sceKernelDeleteThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    if (k.current_thread && k.current_thread->uid == thid) {
        exit_current_thread(ctx, true);
        return;
    }
    if (it->second.fiber) {
        DeleteFiber(it->second.fiber);
        it->second.fiber = nullptr;
    }
    if (it->second.stack_block_uid > 0) {
        free_mem_block(it->second.stack_block_uid);
    }
    wake_wait_thread_end(thid);
    PspThread* dead_ptr = &it->second;
    k.threads.erase(it);
    k.thread_order.erase(std::remove(k.thread_order.begin(), k.thread_order.end(), thid), k.thread_order.end());
    k.thread_ptrs.erase(std::remove(k.thread_ptrs.begin(), k.thread_ptrs.end(), dead_ptr), k.thread_ptrs.end());
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelTerminateThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    it->second.state = ThreadState::DEAD;
    wake_wait_thread_end(thid);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelTerminateDeleteThread(CpuContext& ctx, GuestMemory& mem) {
    hle_sceKernelTerminateThread(ctx, mem);
    if (ctx.gpr[2] == SCE_KERNEL_ERROR_OK) {
        hle_sceKernelDeleteThread(ctx, mem);
    }
}

void wait_thread_end_impl(CpuContext& ctx, GuestMemory& mem, bool check_cb) {
    auto& k = g_kernel();
    const int32_t  thid        = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t timeout_ptr = ctx.gpr[5];

    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    if (it->second.state == ThreadState::DEAD || it->second.state == ThreadState::DORMANT) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    if (!k.current_thread) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    if (check_cb) {
        check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
    }
    setup_timeout(*k.current_thread, timeout_ptr, mem);
    for (;;) {
        auto tit = k.threads.find(thid);
        if (tit == k.threads.end() || tit->second.state == ThreadState::DEAD || tit->second.state == ThreadState::DORMANT) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
            return;
        }
        if (k.current_thread->has_timeout && k.virtual_time_us >= k.current_thread->wait_deadline_us) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            return;
        }
        k.current_thread->state        = ThreadState::WAIT_THREAD_END;
        k.current_thread->wait_obj_uid = thid;
        k.current_thread->in_cb_wait   = check_cb;
        k.current_thread->cb_woken     = false;
        yield_to_scheduler();
        k.current_thread->in_cb_wait = false;
        if (check_cb) {
            check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
        }
        if (!k.current_thread->cb_woken) {
            break;
        }
        k.current_thread->cb_woken = false;
    }
    ctx.gpr[2] = k.current_thread->wait_result;
}

void hle_sceKernelWaitThreadEnd(CpuContext& ctx, GuestMemory& mem) {
    wait_thread_end_impl(ctx, mem, false);
}

void hle_sceKernelWaitThreadEndCB(CpuContext& ctx, GuestMemory& mem) {
    wait_thread_end_impl(ctx, mem, true);
}

void delay_thread_impl(CpuContext& ctx, GuestMemory& mem, bool check_cb) {
    auto& k = g_kernel();
    const uint32_t delay_us = ctx.gpr[4];
    if (!k.current_thread) {
        k.virtual_time_us += delay_us;
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    if (check_cb) {
        check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
    }
    k.current_thread->has_timeout      = true;
    k.current_thread->wait_deadline_us = k.virtual_time_us + delay_us;
    note_timeout_deadline(k, k.current_thread->wait_deadline_us);
    for (;;) {
        if (k.virtual_time_us >= k.current_thread->wait_deadline_us) {
            k.current_thread->has_timeout = false;
            break;
        }
        k.current_thread->state      = ThreadState::WAIT_DELAY;
        k.current_thread->in_cb_wait = check_cb;
        k.current_thread->cb_woken   = false;
        yield_to_scheduler();
        k.current_thread->in_cb_wait = false;
        if (check_cb) {
            check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
        }
        if (!k.current_thread->cb_woken) {
            break;
        }
        k.current_thread->cb_woken = false;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelDelayThread(CpuContext& ctx, GuestMemory& mem) {
    delay_thread_impl(ctx, mem, false);
}

void hle_sceKernelDelayThreadCB(CpuContext& ctx, GuestMemory& mem) {
    delay_thread_impl(ctx, mem, true);
}

void sleep_thread_impl(CpuContext& ctx, GuestMemory& mem, bool check_cb) {
    auto& k = g_kernel();
    if (!k.current_thread) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    if (check_cb) {
        check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
    }
    for (;;) {
        if (k.current_thread->wakeup_count > 0) {
            --k.current_thread->wakeup_count;
            ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
            return;
        }
        k.current_thread->state       = ThreadState::WAIT_SLEEP;
        k.current_thread->has_timeout = false;
        k.current_thread->in_cb_wait  = check_cb;
        k.current_thread->cb_woken    = false;
        yield_to_scheduler();
        k.current_thread->in_cb_wait = false;
        if (check_cb) {
            check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
        }
        if (!k.current_thread->cb_woken) {
            break;
        }
        k.current_thread->cb_woken = false;
    }
    ctx.gpr[2] = k.current_thread->wait_result;
}

void hle_sceKernelSleepThread(CpuContext& ctx, GuestMemory& mem) {
    sleep_thread_impl(ctx, mem, false);
}

void hle_sceKernelSleepThreadCB(CpuContext& ctx, GuestMemory& mem) {
    sleep_thread_impl(ctx, mem, true);
}

void hle_sceKernelWakeupThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    if (it->second.state == ThreadState::WAIT_SLEEP) {
        wake_thread(it->second, SCE_KERNEL_ERROR_OK);
    } else {
        ++it->second.wakeup_count;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelGetThreadId(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = static_cast<uint32_t>(kernel_current_thread_id());
}

void hle_sceKernelGetThreadCurrentPriority(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    ctx.gpr[2] = k.current_thread ? static_cast<uint32_t>(k.current_thread->current_priority) : 32u;
}

void hle_sceKernelChangeThreadPriority(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t prio = static_cast<int32_t>(ctx.gpr[5]);
    if (thid == 0 && k.current_thread) {
        thid = k.current_thread->uid;
    }
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    it->second.current_priority = prio;
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSuspendThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    if (thid == 0 && k.current_thread) {
        thid = k.current_thread->uid;
    }
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    if (it->second.state == ThreadState::DORMANT || it->second.state == ThreadState::DEAD) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
        return;
    }
    it->second.suspended = true;
    if (k.current_thread && k.current_thread->uid == thid) {
        it->second.state = ThreadState::SUSPENDED;
        yield_to_scheduler();
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelResumeThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    it->second.suspended = false;
    if (it->second.state == ThreadState::SUSPENDED) {
        it->second.state = ThreadState::READY;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelReferThreadStatus(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    int32_t thid = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t info_addr = ctx.gpr[5];
    if (thid == 0 && k.current_thread) {
        thid = k.current_thread->uid;
    }
    auto it = k.threads.find(thid);
    if (it == k.threads.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_THID;
        return;
    }
    if (info_addr == 0 || !mem.is_valid(info_addr, 4)) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_ILLEGAL_ADDR;
        return;
    }

    const uint32_t struct_size = std::min<uint32_t>(mem.read32(info_addr), 0x68u);
    if (struct_size > 4u && mem.is_valid(info_addr, struct_size)) {
        const auto& th = it->second;
        mem.zero(info_addr, struct_size);
        mem.write32(info_addr + 0x00u, struct_size);
        if (struct_size >= 0x24u) {
            const size_t copy_len = std::min<size_t>(th.name.size(), 31u);
            mem.write_bytes(info_addr + 0x04u, th.name.data(), copy_len);
        }
        if (struct_size >= 0x28u) mem.write32(info_addr + 0x24u, th.attr);
        const uint32_t st_code = th.suspended ? (psp_thread_status_code(th.state) | PSP_THREAD_SUSPEND) : psp_thread_status_code(th.state);
        if (struct_size >= 0x2Cu) mem.write32(info_addr + 0x28u, st_code);
        if (struct_size >= 0x30u) mem.write32(info_addr + 0x2Cu, th.entry_vaddr);
        if (struct_size >= 0x34u) mem.write32(info_addr + 0x30u, th.stack_vaddr);
        if (struct_size >= 0x38u) mem.write32(info_addr + 0x34u, th.stack_size);
        if (struct_size >= 0x3Cu) mem.write32(info_addr + 0x38u, th.ctx.gpr[28]);
        if (struct_size >= 0x40u) mem.write32(info_addr + 0x3Cu, static_cast<uint32_t>(th.init_priority));
        if (struct_size >= 0x44u) mem.write32(info_addr + 0x40u, static_cast<uint32_t>(th.current_priority));
        if (struct_size >= 0x48u) mem.write32(info_addr + 0x44u, psp_thread_wait_type(th.state));
        if (struct_size >= 0x4Cu) mem.write32(info_addr + 0x48u, static_cast<uint32_t>(th.wait_obj_uid));
        if (struct_size >= 0x50u) mem.write32(info_addr + 0x4Cu, static_cast<uint32_t>(th.wakeup_count));
        if (struct_size >= 0x54u) mem.write32(info_addr + 0x50u, static_cast<uint32_t>(th.exit_status));
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSuspendDispatchThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const uint32_t prev = k.dispatch_suspended ? 0u : 1u;
    k.dispatch_suspended = true;
    ctx.gpr[2] = prev;
}

void hle_sceKernelResumeDispatchThread(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_kernel().dispatch_suspended = (ctx.gpr[4] == 0);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelChangeCurrentThreadAttr(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    if (k.current_thread) {
        const uint32_t clear_attr = ctx.gpr[4];
        const uint32_t set_attr   = ctx.gpr[5];
        k.current_thread->attr = (k.current_thread->attr & ~clear_attr) | set_attr;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelGetThreadmanIdList(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t list_addr = ctx.gpr[5];
    const uint32_t max_count = ctx.gpr[6];
    const uint32_t count_ptr = ctx.gpr[7];
    uint32_t written = 0;
    const auto& order = g_kernel().thread_order;
    for (int32_t uid : order) {
        if (written >= max_count) break;
        if (list_addr != 0 && mem.is_valid(list_addr + written * 4u, 4)) {
            mem.write32(list_addr + written * 4u, static_cast<uint32_t>(uid));
        }
        ++written;
    }
    if (count_ptr != 0 && mem.is_valid(count_ptr, 4)) {
        mem.write32(count_ptr, static_cast<uint32_t>(order.size()));
    }
    ctx.gpr[2] = written;
}

// -----------------------------------------------------------------------------
// Semaphores
// -----------------------------------------------------------------------------
void hle_sceKernelCreateSema(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const uint32_t name_addr = ctx.gpr[4];
    const uint32_t attr      = ctx.gpr[5];
    const int32_t  init_val  = static_cast<int32_t>(ctx.gpr[6]);
    const int32_t  max_val   = static_cast<int32_t>(ctx.gpr[7]);

    PspSema s{};
    s.uid           = k.next_uid++;
    s.name          = name_addr ? mem.read_cstr(name_addr, 31) : "sema";
    s.attr          = attr;
    s.init_count    = init_val;
    s.current_count = init_val;
    s.max_count     = max_val;

    const int32_t uid = s.uid;
    k.semas.emplace(uid, std::move(s));
    ctx.gpr[2] = static_cast<uint32_t>(uid);
}

void hle_sceKernelDeleteSema(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t semid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.semas.find(semid);
    if (it == k.semas.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        return;
    }
    for (int32_t thid : it->second.wait_queue) {
        auto th_it = k.threads.find(thid);
        if (th_it != k.threads.end() && th_it->second.state == ThreadState::WAIT_SEMA) {
            wake_thread(th_it->second, SCE_KERNEL_ERROR_WAIT_CANCEL);
        }
    }
    k.semas.erase(it);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSignalSema(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t semid = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t count = static_cast<int32_t>(ctx.gpr[5]);
    auto it = k.semas.find(semid);
    if (it == k.semas.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        return;
    }
    it->second.current_count = std::min(it->second.max_count, it->second.current_count + count);
    wake_sema_waiters(it->second);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void wait_sema_impl(CpuContext& ctx, GuestMemory& mem, bool check_cb) {
    auto& k = g_kernel();
    const int32_t  semid       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t  count       = static_cast<int32_t>(ctx.gpr[5]);
    const uint32_t timeout_ptr = ctx.gpr[6];

    auto it = k.semas.find(semid);
    if (it == k.semas.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        return;
    }
    if (!k.current_thread) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
        return;
    }
    if (check_cb) {
        check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
    }
    setup_timeout(*k.current_thread, timeout_ptr, mem);
    for (;;) {
        auto sit = k.semas.find(semid);
        if (sit == k.semas.end()) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
            return;
        }
        if (sit->second.current_count >= count) {
            sit->second.current_count -= count;
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
            return;
        }
        if (!k.current_thread) {
            ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            return;
        }
        if (k.current_thread->has_timeout && k.virtual_time_us >= k.current_thread->wait_deadline_us) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            return;
        }
        k.current_thread->state           = ThreadState::WAIT_SEMA;
        k.current_thread->wait_obj_uid    = semid;
        k.current_thread->wait_sema_count = count;
        k.current_thread->in_cb_wait      = check_cb;
        k.current_thread->cb_woken        = false;
        auto& q = sit->second.wait_queue;
        if (std::find(q.begin(), q.end(), k.current_thread->uid) == q.end()) {
            q.push_back(k.current_thread->uid);
        }
        yield_to_scheduler();
        k.current_thread->in_cb_wait = false;
        if (check_cb) {
            check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
        }
        if (!k.current_thread->cb_woken) {
            break;
        }
        k.current_thread->cb_woken = false;
    }
    ctx.gpr[2] = k.current_thread->wait_result;
}

void hle_sceKernelWaitSema(CpuContext& ctx, GuestMemory& mem) {
    wait_sema_impl(ctx, mem, false);
}

void hle_sceKernelWaitSemaCB(CpuContext& ctx, GuestMemory& mem) {
    wait_sema_impl(ctx, mem, true);
}

void hle_sceKernelPollSema(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t semid = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t count = static_cast<int32_t>(ctx.gpr[5]);
    auto it = k.semas.find(semid);
    if (it == k.semas.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        return;
    }
    if (it->second.current_count >= count) {
        it->second.current_count -= count;
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
    } else {
        ctx.gpr[2] = SCE_KERNEL_ERROR_SEMA_ZERO;
    }
}

void hle_sceKernelReferSemaStatus(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const int32_t  semid     = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t info_addr = ctx.gpr[5];
    auto it = k.semas.find(semid);
    if (it == k.semas.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        return;
    }
    if (info_addr == 0 || !mem.is_valid(info_addr, 4)) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_ILLEGAL_ADDR;
        return;
    }
    const uint32_t struct_size = std::min<uint32_t>(mem.read32(info_addr), 0x38u);
    if (struct_size > 4u && mem.is_valid(info_addr, struct_size)) {
        const auto& s = it->second;
        mem.zero(info_addr, struct_size);
        mem.write32(info_addr + 0x00u, struct_size);
        if (struct_size >= 0x24u) {
            const size_t copy_len = std::min<size_t>(s.name.size(), 31u);
            mem.write_bytes(info_addr + 0x04u, s.name.data(), copy_len);
        }
        if (struct_size >= 0x28u) mem.write32(info_addr + 0x24u, s.attr);
        if (struct_size >= 0x2Cu) mem.write32(info_addr + 0x28u, static_cast<uint32_t>(s.init_count));
        if (struct_size >= 0x30u) mem.write32(info_addr + 0x2Cu, static_cast<uint32_t>(s.current_count));
        if (struct_size >= 0x34u) mem.write32(info_addr + 0x30u, static_cast<uint32_t>(s.max_count));
        if (struct_size >= 0x38u) mem.write32(info_addr + 0x34u, static_cast<uint32_t>(s.wait_queue.size()));
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

// -----------------------------------------------------------------------------
// Event Flags
// -----------------------------------------------------------------------------
void hle_sceKernelCreateEventFlag(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const uint32_t name_addr = ctx.gpr[4];
    const uint32_t attr      = ctx.gpr[5];
    const uint32_t bits      = ctx.gpr[6];

    PspEventFlag evf{};
    evf.uid             = k.next_uid++;
    evf.name            = name_addr ? mem.read_cstr(name_addr, 31) : "evf";
    evf.attr            = attr;
    evf.init_pattern    = bits;
    evf.current_pattern = bits;

    const int32_t uid = evf.uid;
    k.event_flags.emplace(uid, std::move(evf));
    ctx.gpr[2] = static_cast<uint32_t>(uid);
}

void hle_sceKernelDeleteEventFlag(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t evid = static_cast<int32_t>(ctx.gpr[4]);
    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    for (int32_t thid : it->second.wait_queue) {
        auto th_it = k.threads.find(thid);
        if (th_it != k.threads.end() && th_it->second.state == ThreadState::WAIT_EVF) {
            wake_thread(th_it->second, SCE_KERNEL_ERROR_WAIT_CANCEL);
        }
    }
    k.event_flags.erase(it);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSetEventFlag(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const int32_t  evid = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t bits = ctx.gpr[5];
    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    it->second.current_pattern |= bits;
    wake_evf_waiters(it->second, mem);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelClearEventFlag(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t  evid = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t bits = ctx.gpr[5];
    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    it->second.current_pattern &= bits;
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void wait_evf_impl(CpuContext& ctx, GuestMemory& mem, bool check_cb) {
    auto& k = g_kernel();
    const int32_t  evid        = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t bits        = ctx.gpr[5];
    const uint32_t mode        = ctx.gpr[6];
    const uint32_t out_addr    = ctx.gpr[7];
    const uint32_t timeout_ptr = ctx.gpr[8];

    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    if (!k.current_thread) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
        return;
    }
    if (check_cb) {
        check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
    }
    setup_timeout(*k.current_thread, timeout_ptr, mem);
    for (;;) {
        auto eit = k.event_flags.find(evid);
        if (eit == k.event_flags.end()) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
            return;
        }
        auto& evf = eit->second;
        if (match_evf_pattern(evf.current_pattern, bits, mode)) {
            if (out_addr != 0) {
                mem.write32(out_addr, evf.current_pattern);
            }
            if ((mode & PSP_EVENT_WAITCLEAR) != 0) {
                evf.current_pattern &= ~bits;
            } else if ((mode & PSP_EVENT_WAITCLEARALL) != 0) {
                evf.current_pattern = 0;
            }
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
            return;
        }
        if (!k.current_thread) {
            ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            return;
        }
        if (k.current_thread->has_timeout && k.virtual_time_us >= k.current_thread->wait_deadline_us) {
            k.current_thread->has_timeout = false;
            ctx.gpr[2] = SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            return;
        }
        k.current_thread->state             = ThreadState::WAIT_EVF;
        k.current_thread->wait_obj_uid      = evid;
        k.current_thread->wait_evf_bits     = bits;
        k.current_thread->wait_evf_mode     = mode;
        k.current_thread->wait_evf_out_addr = out_addr;
        k.current_thread->in_cb_wait        = check_cb;
        k.current_thread->cb_woken          = false;
        if (std::find(evf.wait_queue.begin(), evf.wait_queue.end(), k.current_thread->uid) == evf.wait_queue.end()) {
            evf.wait_queue.push_back(k.current_thread->uid);
        }
        yield_to_scheduler();
        k.current_thread->in_cb_wait = false;
        if (check_cb) {
            check_callbacks_for_thread(k.current_thread->uid, ctx, mem);
        }
        if (!k.current_thread->cb_woken) {
            break;
        }
        k.current_thread->cb_woken = false;
    }
    ctx.gpr[2] = k.current_thread->wait_result;
}

void hle_sceKernelWaitEventFlag(CpuContext& ctx, GuestMemory& mem) {
    wait_evf_impl(ctx, mem, false);
}

void hle_sceKernelWaitEventFlagCB(CpuContext& ctx, GuestMemory& mem) {
    wait_evf_impl(ctx, mem, true);
}

void hle_sceKernelPollEventFlag(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const int32_t  evid     = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t bits     = ctx.gpr[5];
    const uint32_t mode     = ctx.gpr[6];
    const uint32_t out_addr = ctx.gpr[7];

    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    auto& evf = it->second;
    if (out_addr != 0) {
        mem.write32(out_addr, evf.current_pattern);
    }
    if (match_evf_pattern(evf.current_pattern, bits, mode)) {
        if ((mode & PSP_EVENT_WAITCLEAR) != 0) {
            evf.current_pattern &= ~bits;
        } else if ((mode & PSP_EVENT_WAITCLEARALL) != 0) {
            evf.current_pattern = 0;
        }
        ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
    } else {
        ctx.gpr[2] = SCE_KERNEL_ERROR_EVF_COND;
    }
}

void hle_sceKernelReferEventFlagStatus(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const int32_t  evid      = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t info_addr = ctx.gpr[5];
    auto it = k.event_flags.find(evid);
    if (it == k.event_flags.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        return;
    }
    if (info_addr == 0 || !mem.is_valid(info_addr, 4)) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_ILLEGAL_ADDR;
        return;
    }
    const uint32_t struct_size = std::min<uint32_t>(mem.read32(info_addr), 0x34u);
    if (struct_size > 4u && mem.is_valid(info_addr, struct_size)) {
        const auto& evf = it->second;
        mem.zero(info_addr, struct_size);
        mem.write32(info_addr + 0x00u, struct_size);
        if (struct_size >= 0x24u) {
            const size_t copy_len = std::min<size_t>(evf.name.size(), 31u);
            mem.write_bytes(info_addr + 0x04u, evf.name.data(), copy_len);
        }
        if (struct_size >= 0x28u) mem.write32(info_addr + 0x24u, evf.attr);
        if (struct_size >= 0x2Cu) mem.write32(info_addr + 0x28u, evf.init_pattern);
        if (struct_size >= 0x30u) mem.write32(info_addr + 0x2Cu, evf.current_pattern);
        if (struct_size >= 0x34u) mem.write32(info_addr + 0x30u, static_cast<uint32_t>(evf.wait_queue.size()));
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

// -----------------------------------------------------------------------------
// Callbacks
// -----------------------------------------------------------------------------
void hle_sceKernelCreateCallback(CpuContext& ctx, GuestMemory& mem) {
    auto& k = g_kernel();
    const uint32_t name_addr = ctx.gpr[4];
    const uint32_t func      = ctx.gpr[5];
    const uint32_t arg       = ctx.gpr[6];

    PspCallback cb{};
    cb.uid        = k.next_uid++;
    cb.name       = name_addr ? mem.read_cstr(name_addr, 31) : "cb";
    cb.thread_uid = kernel_current_thread_id();
    cb.func_vaddr = func;
    cb.common_arg = arg;

    const int32_t uid = cb.uid;
    k.callbacks.emplace(uid, std::move(cb));
    ctx.gpr[2] = static_cast<uint32_t>(uid);
}

void hle_sceKernelDeleteCallback(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t cbid = static_cast<int32_t>(ctx.gpr[4]);
    ctx.gpr[2] = (k.callbacks.erase(cbid) > 0) ? SCE_KERNEL_ERROR_OK : SCE_KERNEL_ERROR_UNKNOWN_CBID;
}

void hle_sceKernelCheckCallback(CpuContext& ctx, GuestMemory& mem) {
    ctx.gpr[2] = static_cast<uint32_t>(check_callbacks_for_thread(kernel_current_thread_id(), ctx, mem));
}

void hle_sceKernelNotifyCallback(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k = g_kernel();
    const int32_t cbid = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t arg2 = static_cast<int32_t>(ctx.gpr[5]);
    auto it = k.callbacks.find(cbid);
    if (it == k.callbacks.end()) {
        ctx.gpr[2] = SCE_KERNEL_ERROR_UNKNOWN_CBID;
        return;
    }
    ++it->second.notify_count;
    it->second.notify_arg = arg2;
    auto th_it = k.threads.find(it->second.thread_uid);
    if (th_it != k.threads.end() && th_it->second.in_cb_wait &&
        (th_it->second.state == ThreadState::WAIT_SLEEP ||
         th_it->second.state == ThreadState::WAIT_DELAY ||
         th_it->second.state == ThreadState::WAIT_SEMA ||
         th_it->second.state == ThreadState::WAIT_EVF ||
         th_it->second.state == ThreadState::WAIT_THREAD_END)) {
        th_it->second.state    = ThreadState::READY;
        th_it->second.cb_woken = true;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelRegisterExitCallback(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_kernel().exit_callback_uid = static_cast<int32_t>(ctx.gpr[4]);
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

uint64_t make_sub_intr_key(uint32_t intno, uint32_t no) noexcept {
    return (static_cast<uint64_t>(intno) << 32) | static_cast<uint64_t>(no);
}

void hle_sceKernelRegisterSubIntrHandler(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t intno   = ctx.gpr[4];
    const uint32_t no      = ctx.gpr[5];
    const uint32_t handler = ctx.gpr[6];
    const uint32_t arg     = ctx.gpr[7];
    const uint64_t key     = make_sub_intr_key(intno, no);
    auto& sub_intrs        = g_kernel().sub_intrs;
    if (sub_intrs.find(key) != sub_intrs.end()) {
        ctx.gpr[2] = 0x80020066u; // SCE_KERNEL_ERROR_FOUND_HANDLER
        return;
    }
    auto& sub              = sub_intrs[key];
    sub.handler_vaddr      = handler;
    sub.arg                = arg;
    ctx.gpr[2]             = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelReleaseSubIntrHandler(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t intno = ctx.gpr[4];
    const uint32_t no    = ctx.gpr[5];
    const size_t erased  = g_kernel().sub_intrs.erase(make_sub_intr_key(intno, no));
    ctx.gpr[2] = (erased > 0) ? SCE_KERNEL_ERROR_OK : 0x80020067u; // SCE_KERNEL_ERROR_NOT_FOUND_HANDLER
}

void hle_sceKernelEnableSubIntr(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t intno = ctx.gpr[4];
    const uint32_t no    = ctx.gpr[5];
    auto it = g_kernel().sub_intrs.find(make_sub_intr_key(intno, no));
    if (it != g_kernel().sub_intrs.end()) {
        it->second.enabled = true;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelDisableSubIntr(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t intno = ctx.gpr[4];
    const uint32_t no    = ctx.gpr[5];
    auto it = g_kernel().sub_intrs.find(make_sub_intr_key(intno, no));
    if (it != g_kernel().sub_intrs.end()) {
        it->second.enabled = false;
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

// -----------------------------------------------------------------------------
// Time & Cache
// -----------------------------------------------------------------------------
void hle_sceKernelGetSystemTimeLow(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = static_cast<uint32_t>(g_kernel().virtual_time_us & 0xFFFFFFFFull);
}

void hle_sceKernelGetSystemTimeWide(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint64_t t = g_kernel().virtual_time_us;
    ctx.gpr[2] = static_cast<uint32_t>(t & 0xFFFFFFFFull);
    ctx.gpr[3] = static_cast<uint32_t>(t >> 32u);
}

void hle_sceKernelGetSystemTime(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t ptr = ctx.gpr[4];
    if (ptr != 0 && mem.is_valid(ptr, 8)) {
        mem.write64(ptr, g_kernel().virtual_time_us);
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSysClock2USec(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t clock_ptr = ctx.gpr[4];
    const uint32_t sec_ptr   = ctx.gpr[5];
    const uint32_t usec_ptr  = ctx.gpr[6];
    const uint64_t val = (clock_ptr != 0 && mem.is_valid(clock_ptr, 8)) ? mem.read64(clock_ptr) : 0ull;
    if (sec_ptr != 0 && mem.is_valid(sec_ptr, 4)) {
        mem.write32(sec_ptr, static_cast<uint32_t>(val / 1000000ull));
    }
    if (usec_ptr != 0 && mem.is_valid(usec_ptr, 4)) {
        const uint64_t rem = (sec_ptr != 0) ? (val % 1000000ull) : val;
        mem.write32(usec_ptr, static_cast<uint32_t>(rem & 0xFFFFFFFFull));
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceRtcGetCurrentClockLocalTime(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t dt_ptr = ctx.gpr[4];
    if (dt_ptr != 0 && mem.is_valid(dt_ptr, 16)) {
        const std::time_t now = std::time(nullptr);
        std::tm local_tm{};
        localtime_s(&local_tm, &now);
        mem.write16(dt_ptr + 0x00u, static_cast<uint16_t>(local_tm.tm_year + 1900));
        mem.write16(dt_ptr + 0x02u, static_cast<uint16_t>(local_tm.tm_mon + 1));
        mem.write16(dt_ptr + 0x04u, static_cast<uint16_t>(local_tm.tm_mday));
        mem.write16(dt_ptr + 0x06u, static_cast<uint16_t>(local_tm.tm_hour));
        mem.write16(dt_ptr + 0x08u, static_cast<uint16_t>(local_tm.tm_min));
        mem.write16(dt_ptr + 0x0Au, static_cast<uint16_t>(local_tm.tm_sec));
        mem.write32(dt_ptr + 0x0Cu, static_cast<uint32_t>(g_kernel().virtual_time_us % 1000000ull));
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceRtcGetCurrentTick(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t tick_ptr = ctx.gpr[4];
    if (tick_ptr != 0 && mem.is_valid(tick_ptr, 8)) {
        // PSP RTC epoch offset (~2000-01-01 in us) + virtual_time_us
        constexpr uint64_t kRtcBase = 63082281600000000ull;
        mem.write64(tick_ptr, kRtcBase + g_kernel().virtual_time_us);
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelLibcClock(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = static_cast<uint32_t>(g_kernel().virtual_time_us & 0xFFFFFFFFull);
}

void hle_sceKernelLibcTime(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t out_ptr = ctx.gpr[4];
    const uint32_t sec = static_cast<uint32_t>(std::time(nullptr));
    if (out_ptr != 0 && mem.is_valid(out_ptr, 4)) {
        mem.write32(out_ptr, sec);
    }
    ctx.gpr[2] = sec;
}

void hle_sceKernelLibcGettimeofday(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t tv_ptr = ctx.gpr[4];
    const uint32_t tz_ptr = ctx.gpr[5];
    const uint64_t t_us   = g_kernel().virtual_time_us;
    if (tv_ptr != 0 && mem.is_valid(tv_ptr, 8)) {
        mem.write32(tv_ptr + 0u, static_cast<uint32_t>(t_us / 1000000ull));
        mem.write32(tv_ptr + 4u, static_cast<uint32_t>(t_us % 1000000ull));
    }
    if (tz_ptr != 0 && mem.is_valid(tz_ptr, 8)) {
        mem.write32(tz_ptr + 0u, 0u);
        mem.write32(tz_ptr + 4u, 0u);
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_cache_noop(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

// -----------------------------------------------------------------------------
// SysMemUserForUser
// -----------------------------------------------------------------------------
void hle_sceKernelAllocPartitionMemory(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  part_id   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t name_addr = ctx.gpr[5];
    const uint32_t type      = ctx.gpr[6];
    const uint32_t size      = ctx.gpr[7];
    const uint32_t addr      = ctx.gpr[8];
    const std::string name   = name_addr ? mem.read_cstr(name_addr, 31) : "mem";

    ctx.gpr[2] = static_cast<uint32_t>(alloc_mem_block(part_id, name.c_str(), type, size, addr));
    static int logged = 0;
    if (logged++ < 20) {
        std::fprintf(stderr, "[psp-hle][sysmem] alloc \"%s\" type=%u size=%u -> 0x%08X (max free %u)\n", name.c_str(), type,
                     size, get_block_head_addr(static_cast<int32_t>(ctx.gpr[2])), max_free_mem_size());
    }
}

void hle_sceKernelFreePartitionMemory(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = static_cast<uint32_t>(free_mem_block(static_cast<int32_t>(ctx.gpr[4])));
}

void hle_sceKernelGetBlockHeadAddr(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = get_block_head_addr(static_cast<int32_t>(ctx.gpr[4]));
}

void hle_sceKernelMaxFreeMemSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = max_free_mem_size();
}

void hle_sceKernelTotalFreeMemSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = total_free_mem_size();
}

void hle_sceKernelSetCompiledSdkVersion(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_kernel().compiled_sdk_ver = ctx.gpr[4];
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSetCompilerVersion(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_kernel().compiler_ver = ctx.gpr[4];
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelGetCompiledSdkVersion(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_kernel().compiled_sdk_ver;
}

uint32_t read_vararg_u32(const CpuContext& ctx, GuestMemory& mem, size_t arg_index) {
    if (arg_index < 7u) {
        return ctx.gpr[5u + arg_index];
    }
    const uint32_t stack_addr = ctx.gpr[29] + static_cast<uint32_t>((arg_index - 7u) * 4u);
    if (mem.is_valid(stack_addr, 4u)) {
        return mem.read32(stack_addr);
    }
    return 0u;
}

void hle_sceKernelPrintf(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t fmt_addr = ctx.gpr[4];
    if (fmt_addr == 0u) {
        ctx.gpr[2] = 0u;
        return;
    }

    const std::string fmt = mem.read_cstr(fmt_addr, 511);
    std::string out;
    out.reserve(fmt.size() + 64u);
    size_t arg_idx = 0;

    for (size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%' || i + 1 >= fmt.size()) {
            out.push_back(fmt[i]);
            continue;
        }
        if (fmt[i + 1] == '%') {
            out.push_back('%');
            ++i;
            continue;
        }

        size_t j = i + 1;
        std::string spec = "%";
        while (j < fmt.size() && (fmt[j] == '-' || fmt[j] == '+' || fmt[j] == ' ' || fmt[j] == '#' || fmt[j] == '0')) {
            spec.push_back(fmt[j++]);
        }
        if (j < fmt.size() && fmt[j] == '*') {
            const int width = static_cast<int>(read_vararg_u32(ctx, mem, arg_idx++));
            spec += std::to_string(width);
            ++j;
        } else {
            while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') {
                spec.push_back(fmt[j++]);
            }
        }
        if (j < fmt.size() && fmt[j] == '.') {
            spec.push_back(fmt[j++]);
            if (j < fmt.size() && fmt[j] == '*') {
                const int prec = static_cast<int>(read_vararg_u32(ctx, mem, arg_idx++));
                spec += std::to_string(prec);
                ++j;
            } else {
                while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') {
                    spec.push_back(fmt[j++]);
                }
            }
        }
        while (j < fmt.size() && (fmt[j] == 'l' || fmt[j] == 'h' || fmt[j] == 'z')) {
            ++j;
        }
        if (j >= fmt.size()) {
            out.push_back(fmt[i]);
            break;
        }

        const char conv = fmt[j];
        spec.push_back(conv);
        const uint32_t val = read_vararg_u32(ctx, mem, arg_idx++);
        char buf[256]{};

        switch (conv) {
            case 's': {
                const std::string s = (val != 0u) ? mem.read_cstr(val, 255) : "(null)";
                out += s;
                break;
            }
            case 'd':
            case 'i':
                std::snprintf(buf, sizeof(buf), spec.c_str(), static_cast<int32_t>(val));
                out += buf;
                break;
            case 'u':
            case 'x':
            case 'X':
            case 'o':
                std::snprintf(buf, sizeof(buf), spec.c_str(), val);
                out += buf;
                break;
            case 'p':
                std::snprintf(buf, sizeof(buf), "0x%08X", val);
                out += buf;
                break;
            case 'c':
                out.push_back(static_cast<char>(val & 0xFFu));
                break;
            case 'f':
            case 'F':
            case 'e':
            case 'E':
            case 'g':
            case 'G':
                std::snprintf(buf, sizeof(buf), spec.c_str(), 0.0);
                out += buf;
                break;
            default:
                out.push_back('%');
                out.push_back(conv);
                break;
        }
        i = j;
    }

    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    std::fprintf(stderr, "[sceKernelPrintf] %s\n", out.c_str());
    ctx.gpr[2] = 0u;
}

// -----------------------------------------------------------------------------
// ModuleMgrForUser & scePower
// -----------------------------------------------------------------------------
void hle_sceKernelLoadModule(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t path_addr = ctx.gpr[4];
    const uint32_t flags     = ctx.gpr[5];
    const std::string path   = path_addr ? mem.read_cstr(path_addr, 255) : "<null>";
    const int32_t uid        = g_kernel().next_uid++;
    std::fprintf(stderr, "[psp-hle][module] sceKernelLoadModule(\"%s\", flags=0x%08X) -> uid=0x%X\n",
                 path.c_str(), flags, uid);
    ctx.gpr[2] = static_cast<uint32_t>(uid);
}

void hle_sceKernelStartModule(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  modid       = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t status_addr = ctx.gpr[7];
    if (status_addr != 0u && mem.is_valid(status_addr, 4u)) {
        mem.write32(status_addr, 0u);
    }
    ctx.gpr[2] = (modid > 0) ? static_cast<uint32_t>(modid) : 1u;
}

void hle_sceKernelStopModule(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t status_addr = ctx.gpr[7];
    if (status_addr != 0u && mem.is_valid(status_addr, 4u)) {
        mem.write32(status_addr, 0u);
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelUnloadModule(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelSelfStopUnloadModule(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelGetModuleIdByAddress(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1u;
}

void hle_scePowerRegisterCallback(CpuContext& ctx, GuestMemory& mem) {
    auto& k          = g_kernel();
    int32_t slot     = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t cb = static_cast<int32_t>(ctx.gpr[5]);
    if (slot == -1) {
        for (int32_t i = 0; i < static_cast<int32_t>(k.power_cb_slots.size()); ++i) {
            if (k.power_cb_slots[static_cast<size_t>(i)] < 0) {
                slot = i;
                break;
            }
        }
    }
    if (slot < 0 || slot >= static_cast<int32_t>(k.power_cb_slots.size())) {
        ctx.gpr[2] = 0x80000102u;
        return;
    }
    k.power_cb_slots[static_cast<size_t>(slot)] = cb;
    if (cb >= 0) {
        CpuContext cb_ctx = ctx;
        cb_ctx.gpr[4] = static_cast<uint32_t>(cb);
        cb_ctx.gpr[5] = 0x80000180u;
        hle_sceKernelNotifyCallback(cb_ctx, mem);
    }
    ctx.gpr[2] = static_cast<uint32_t>(slot);
}

void hle_scePowerUnregisterCallback(CpuContext& ctx, GuestMemory& /*mem*/) {
    auto& k      = g_kernel();
    const int32_t slot = static_cast<int32_t>(ctx.gpr[4]);
    if (slot < 0 || slot >= static_cast<int32_t>(k.power_cb_slots.size())) {
        ctx.gpr[2] = 0x80000102u;
        return;
    }
    k.power_cb_slots[static_cast<size_t>(slot)] = -1;
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void volatile_mem_lock_impl(CpuContext& ctx, GuestMemory& mem, bool try_only) {
    auto& k = g_kernel();
    const uint32_t ptr_addr  = ctx.gpr[5];
    const uint32_t size_addr = ctx.gpr[6];
    if (k.volatile_mem_locked) {
        if (try_only || !k.scheduler_fiber) {
            ctx.gpr[2] = SCE_POWER_ERROR_VOLATILE_MEM_IN_USE;
            return;
        }
        while (k.volatile_mem_locked) {
            kernel_yield();
        }
    }
    k.volatile_mem_locked = true;
    if (ptr_addr != 0u && mem.is_valid(ptr_addr, 4u)) {
        mem.write32(ptr_addr, VOLATILE_MEM_BASE);
    }
    if (size_addr != 0u && mem.is_valid(size_addr, 4u)) {
        mem.write32(size_addr, VOLATILE_MEM_SIZE);
    }
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

void hle_sceKernelVolatileMemLock(CpuContext& ctx, GuestMemory& mem) {
    volatile_mem_lock_impl(ctx, mem, false);
}

void hle_sceKernelVolatileMemTryLock(CpuContext& ctx, GuestMemory& mem) {
    volatile_mem_lock_impl(ctx, mem, true);
}

void hle_sceKernelVolatileMemUnlock(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_kernel().volatile_mem_locked = false;
    ctx.gpr[2] = SCE_KERNEL_ERROR_OK;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------
void init_kernel_hle(uint32_t heap_start_vaddr) {
    g_kernel().reset(heap_start_vaddr);
}

void register_kernel_hle() {
    auto& nt = NidTable::global();

    // ThreadManForUser
    nt.register_handler(0x446d8de6u, "ThreadManForUser", "sceKernelCreateThread", hle_sceKernelCreateThread);
    nt.register_handler(0xf475845du, "ThreadManForUser", "sceKernelStartThread", hle_sceKernelStartThread);
    nt.register_handler(0xaa73c935u, "ThreadManForUser", "sceKernelExitThread", hle_sceKernelExitThread);
    nt.register_handler(0x809ce29bu, "ThreadManForUser", "sceKernelExitDeleteThread", hle_sceKernelExitDeleteThread);
    nt.register_handler(0x9fa03cd3u, "ThreadManForUser", "sceKernelDeleteThread", hle_sceKernelDeleteThread);
    nt.register_handler(0x616403bau, "ThreadManForUser", "sceKernelTerminateThread", hle_sceKernelTerminateThread);
    nt.register_handler(0x383f7bccu, "ThreadManForUser", "sceKernelTerminateDeleteThread", hle_sceKernelTerminateDeleteThread);
    nt.register_handler(0x278c0df5u, "ThreadManForUser", "sceKernelWaitThreadEnd", hle_sceKernelWaitThreadEnd);
    nt.register_handler(0x840e8133u, "ThreadManForUser", "sceKernelWaitThreadEndCB", hle_sceKernelWaitThreadEndCB);
    nt.register_handler(0xceadeb47u, "ThreadManForUser", "sceKernelDelayThread", hle_sceKernelDelayThread);
    nt.register_handler(0x68da9e36u, "ThreadManForUser", "sceKernelDelayThreadCB", hle_sceKernelDelayThreadCB);
    nt.register_handler(0x9ace131eu, "ThreadManForUser", "sceKernelSleepThread", hle_sceKernelSleepThread);
    nt.register_handler(0x82826f70u, "ThreadManForUser", "sceKernelSleepThreadCB", hle_sceKernelSleepThreadCB);
    nt.register_handler(0xd59ead2fu, "ThreadManForUser", "sceKernelWakeupThread", hle_sceKernelWakeupThread);
    nt.register_handler(0x293b45b8u, "ThreadManForUser", "sceKernelGetThreadId", hle_sceKernelGetThreadId);
    nt.register_handler(0x94aa61eeu, "ThreadManForUser", "sceKernelGetThreadCurrentPriority", hle_sceKernelGetThreadCurrentPriority);
    nt.register_handler(0x71bc9871u, "ThreadManForUser", "sceKernelChangeThreadPriority", hle_sceKernelChangeThreadPriority);
    nt.register_handler(0x9944f31fu, "ThreadManForUser", "sceKernelSuspendThread", hle_sceKernelSuspendThread);
    nt.register_handler(0x75156e8fu, "ThreadManForUser", "sceKernelResumeThread", hle_sceKernelResumeThread);
    nt.register_handler(0x17c1684eu, "ThreadManForUser", "sceKernelReferThreadStatus", hle_sceKernelReferThreadStatus);
    nt.register_handler(0x3ad58b8cu, "ThreadManForUser", "sceKernelSuspendDispatchThread", hle_sceKernelSuspendDispatchThread);
    nt.register_handler(0x27e22ec2u, "ThreadManForUser", "sceKernelResumeDispatchThread", hle_sceKernelResumeDispatchThread);
    nt.register_handler(0xea748e31u, "ThreadManForUser", "sceKernelChangeCurrentThreadAttr", hle_sceKernelChangeCurrentThreadAttr);
    nt.register_handler(0x94416130u, "ThreadManForUser", "sceKernelGetThreadmanIdList", hle_sceKernelGetThreadmanIdList);

    // Sync: Semaphores
    nt.register_handler(0xd6da4ba1u, "ThreadManForUser", "sceKernelCreateSema", hle_sceKernelCreateSema);
    nt.register_handler(0x28b6489cu, "ThreadManForUser", "sceKernelDeleteSema", hle_sceKernelDeleteSema);
    nt.register_handler(0x3f53e640u, "ThreadManForUser", "sceKernelSignalSema", hle_sceKernelSignalSema);
    nt.register_handler(0x4e3a1105u, "ThreadManForUser", "sceKernelWaitSema", hle_sceKernelWaitSema);
    nt.register_handler(0x6d212bacu, "ThreadManForUser", "sceKernelWaitSemaCB", hle_sceKernelWaitSemaCB);
    nt.register_handler(0x58b1f937u, "ThreadManForUser", "sceKernelPollSema", hle_sceKernelPollSema);
    nt.register_handler(0xbc6febc5u, "ThreadManForUser", "sceKernelReferSemaStatus", hle_sceKernelReferSemaStatus);

    // Sync: Event Flags
    nt.register_handler(0x55c20a00u, "ThreadManForUser", "sceKernelCreateEventFlag", hle_sceKernelCreateEventFlag);
    nt.register_handler(0xef9e4c70u, "ThreadManForUser", "sceKernelDeleteEventFlag", hle_sceKernelDeleteEventFlag);
    nt.register_handler(0x1fb15a32u, "ThreadManForUser", "sceKernelSetEventFlag", hle_sceKernelSetEventFlag);
    nt.register_handler(0x812346e4u, "ThreadManForUser", "sceKernelClearEventFlag", hle_sceKernelClearEventFlag);
    nt.register_handler(0x402fcf22u, "ThreadManForUser", "sceKernelWaitEventFlag", hle_sceKernelWaitEventFlag);
    nt.register_handler(0x328c546au, "ThreadManForUser", "sceKernelWaitEventFlagCB", hle_sceKernelWaitEventFlagCB);
    nt.register_handler(0x30fd48f0u, "ThreadManForUser", "sceKernelPollEventFlag", hle_sceKernelPollEventFlag);
    nt.register_handler(0xa66b0120u, "ThreadManForUser", "sceKernelReferEventFlagStatus", hle_sceKernelReferEventFlagStatus);

    // Callbacks & Exit
    nt.register_handler(0xe81caf8fu, "ThreadManForUser", "sceKernelCreateCallback", hle_sceKernelCreateCallback);
    nt.register_handler(0xedba5844u, "ThreadManForUser", "sceKernelDeleteCallback", hle_sceKernelDeleteCallback);
    nt.register_handler(0x349d6d6cu, "ThreadManForUser", "sceKernelCheckCallback", hle_sceKernelCheckCallback);
    nt.register_handler(0xc11ba8c4u, "ThreadManForUser", "sceKernelNotifyCallback", hle_sceKernelNotifyCallback);
    nt.register_handler(0x4ac57943u, "LoadExecForUser", "sceKernelRegisterExitCallback", hle_sceKernelRegisterExitCallback);

    // InterruptManager (VBlank SubIntr 0x1E, etc.)
    nt.register_handler(0xca04a2b9u, "InterruptManager", "sceKernelRegisterSubIntrHandler", hle_sceKernelRegisterSubIntrHandler);
    nt.register_handler(0xd61e6961u, "InterruptManager", "sceKernelReleaseSubIntrHandler", hle_sceKernelReleaseSubIntrHandler);
    nt.register_handler(0xfb8e22ecu, "InterruptManager", "sceKernelEnableSubIntr", hle_sceKernelEnableSubIntr);
    nt.register_handler(0x8a389411u, "InterruptManager", "sceKernelDisableSubIntr", hle_sceKernelDisableSubIntr);

    // Time & Cache
    nt.register_handler(0x369ed59du, "ThreadManForUser", "sceKernelGetSystemTimeLow", hle_sceKernelGetSystemTimeLow);
    nt.register_handler(0x82bc5777u, "ThreadManForUser", "sceKernelGetSystemTimeWide", hle_sceKernelGetSystemTimeWide);
    nt.register_handler(0xdb738f35u, "ThreadManForUser", "sceKernelGetSystemTime", hle_sceKernelGetSystemTime);
    nt.register_handler(0xba6b92e2u, "ThreadManForUser", "sceKernelSysClock2USec", hle_sceKernelSysClock2USec);
    nt.register_handler(0x3f7ad767u, "sceRtc", "sceRtcGetCurrentTick", hle_sceRtcGetCurrentTick);
    nt.register_handler(0xe7c27d1bu, "sceRtc", "sceRtcGetCurrentClockLocalTime", hle_sceRtcGetCurrentClockLocalTime);
    nt.register_handler(0x91e4f6a7u, "UtilsForUser", "sceKernelLibcClock", hle_sceKernelLibcClock);
    nt.register_handler(0x27cc57f0u, "UtilsForUser", "sceKernelLibcTime", hle_sceKernelLibcTime);
    nt.register_handler(0x71ec4271u, "UtilsForUser", "sceKernelLibcGettimeofday", hle_sceKernelLibcGettimeofday);
    nt.register_handler(0x79d1c3fau, "UtilsForUser", "sceKernelDcacheWritebackAll", hle_cache_noop);
    nt.register_handler(0xb435dec5u, "UtilsForUser", "sceKernelDcacheWritebackInvalidateAll", hle_cache_noop);
    nt.register_handler(0x3ee30821u, "UtilsForUser", "sceKernelDcacheWritebackRange", hle_cache_noop);
    nt.register_handler(0x34b9fa9eu, "UtilsForUser", "sceKernelDcacheWritebackInvalidateRange", hle_cache_noop);
    nt.register_handler(0xbfa98062u, "UtilsForUser", "sceKernelDcacheInvalidateRange", hle_cache_noop);
    nt.register_handler(0x920f104au, "UtilsForUser", "sceKernelIcacheInvalidateAll", hle_cache_noop);

    // SysMemUserForUser
    nt.register_handler(0x237dbd4fu, "SysMemUserForUser", "sceKernelAllocPartitionMemory", hle_sceKernelAllocPartitionMemory);
    nt.register_handler(0xb6d61d02u, "SysMemUserForUser", "sceKernelFreePartitionMemory", hle_sceKernelFreePartitionMemory);
    nt.register_handler(0x9d9a5ba1u, "SysMemUserForUser", "sceKernelGetBlockHeadAddr", hle_sceKernelGetBlockHeadAddr);
    nt.register_handler(0xa291f107u, "SysMemUserForUser", "sceKernelMaxFreeMemSize", hle_sceKernelMaxFreeMemSize);
    nt.register_handler(0xf919f628u, "SysMemUserForUser", "sceKernelTotalFreeMemSize", hle_sceKernelTotalFreeMemSize);
    nt.register_handler(0x7591c7dbu, "SysMemUserForUser", "sceKernelSetCompiledSdkVersion", hle_sceKernelSetCompiledSdkVersion);
    nt.register_handler(0xf77d77cbu, "SysMemUserForUser", "sceKernelSetCompilerVersion", hle_sceKernelSetCompilerVersion);
    nt.register_handler(0xfc114573u, "SysMemUserForUser", "sceKernelGetCompiledSdkVersion", hle_sceKernelGetCompiledSdkVersion);
    nt.register_handler(0x13a5abefu, "SysMemUserForUser", "sceKernelPrintf", hle_sceKernelPrintf);

    // ModuleMgrForUser
    nt.register_handler(0x977de386u, "ModuleMgrForUser", "sceKernelLoadModule", hle_sceKernelLoadModule);
    nt.register_handler(0x50f0c1ecu, "ModuleMgrForUser", "sceKernelStartModule", hle_sceKernelStartModule);
    nt.register_handler(0xd1ff982au, "ModuleMgrForUser", "sceKernelStopModule", hle_sceKernelStopModule);
    nt.register_handler(0x2e0911aau, "ModuleMgrForUser", "sceKernelUnloadModule", hle_sceKernelUnloadModule);
    nt.register_handler(0xd675ebb8u, "ModuleMgrForUser", "sceKernelSelfStopUnloadModule", hle_sceKernelSelfStopUnloadModule);
    nt.register_handler(0xd8b73127u, "ModuleMgrForUser", "sceKernelGetModuleIdByAddress", hle_sceKernelGetModuleIdByAddress);

    // scePower
    nt.register_handler(0x04b7766eu, "scePower", "scePowerRegisterCallback", hle_scePowerRegisterCallback);
    nt.register_handler(0xdfa8baf8u, "scePower", "scePowerUnregisterCallback", hle_scePowerUnregisterCallback);

    // sceSuspendForUser
    nt.register_handler(0x3e0271d3u, "sceSuspendForUser", "sceKernelVolatileMemLock", hle_sceKernelVolatileMemLock);
    nt.register_handler(0xa14f40b2u, "sceSuspendForUser", "sceKernelVolatileMemTryLock", hle_sceKernelVolatileMemTryLock);
    nt.register_handler(0xa569e425u, "sceSuspendForUser", "sceKernelVolatileMemUnlock", hle_sceKernelVolatileMemUnlock);
}

void kernel_run_scheduler(CpuContext& boot_ctx, GuestMemory& mem, uint64_t max_yields) {
    auto& k = g_kernel();
    if (!IsThreadAFiber()) {
        ConvertThreadToFiber(nullptr);
    }
    k.scheduler_fiber = GetCurrentFiber();
    k.active_mem      = &mem;
    k.boot_ctx        = &boot_ctx;

    uint64_t yields = 0;
    uint32_t idle_vblanks = 0;
    auto last_poll_tp = std::chrono::steady_clock::now();
    auto pump_events = [&]() -> bool {
        auto& gfx = psp_gfx::get_gfx_backend();
        if (gfx.is_initialized() && (!gfx.poll_events() || gfx.should_quit())) {
            boot_ctx.halted = true;
            return false;
        }
        last_poll_tp = std::chrono::steady_clock::now();
        return true;
    };

    while (!boot_ctx.halted) {
        if (max_yields > 0 && yields >= max_yields) {
            break;
        }

        if (k.virtual_time_us >= k.next_vblank_us) {
            const uint64_t vbl_time_us = k.next_vblank_us;
            if ((k.virtual_time_us - k.next_vblank_us) > 6ull * kVblankPeriodUs) {
                k.next_vblank_us = k.virtual_time_us + kVblankPeriodUs;
                display_pace_vblank(k.virtual_time_us);
            } else {
                k.next_vblank_us += kVblankPeriodUs;
                display_pace_vblank(vbl_time_us);
            }
            if (!pump_events()) {
                break;
            }
            k.vblank_handlers_scratch.clear();
            for (const auto& [key, sub] : k.sub_intrs) {
                const uint32_t intno = static_cast<uint32_t>(key >> 32);
                const uint32_t no    = static_cast<uint32_t>(key & 0xFFFFFFFFu);
                if (intno == 0x1Eu && sub.enabled && sub.handler_vaddr != 0u) {
                    k.vblank_handlers_scratch.emplace_back(no, sub);
                }
            }
            if (k.intr_stack_vaddr == 0u) {
                const int32_t iblk = alloc_mem_block(2, "intr_stack", PSP_SMEM_High, 16384u, 0);
                k.intr_stack_vaddr = (iblk > 0) ? get_block_head_addr(iblk) : 0x09FFE000u;
            }
            for (const auto& [no, sub] : k.vblank_handlers_scratch) {
                CpuContext intr_ctx{};
                intr_ctx.gpr[28] = boot_ctx.gpr[28];
                intr_ctx.gpr[29] = k.intr_stack_vaddr + 16384u - 32u;
                intr_ctx.gpr[4]  = no;
                intr_ctx.gpr[5]  = sub.arg;
                intr_ctx.gpr[31] = 0u;
                intr_ctx.pc      = sub.handler_vaddr;
                dispatch_indirect(sub.handler_vaddr, intr_ctx, mem);
                if (sub.handler_vaddr == kVSyncVblankHandler) {
                    resume_main_after_vsync_thread(mem);
                }
                if (intr_ctx.halted) {
                    std::fprintf(stderr, "[HALT] reason=vblank_subintr_halted pc=0x%08X ra=0x%08X target=0x%08X\n",
                                 intr_ctx.pc, intr_ctx.gpr[31], sub.handler_vaddr);
                    boot_ctx.halted = true;
                }
            }
        }

        process_timeouts();

        // Find highest-priority READY thread (smallest priority number) with round-robin tie-breaking.
        PspThread* next_th = nullptr;
        size_t next_idx = 0;
        const size_t n = k.thread_ptrs.size();
        for (size_t offset = 0; offset < n; ++offset) {
            const size_t idx = (k.rr_cursor + offset) % n;
            PspThread& th = *k.thread_ptrs[idx];
            if (th.state != ThreadState::READY || th.suspended) continue;
            if (!next_th || th.current_priority < next_th->current_priority) {
                next_th  = &th;
                next_idx = idx;
            }
        }

        if (!next_th) {
            // Check if any thread is waiting on a timeout/delay; if so, advance virtual clock.
            bool has_timed_wait = false;
            uint64_t earliest   = UINT64_MAX;
            for (const PspThread* th_ptr : k.thread_ptrs) {
                const auto& th = *th_ptr;
                if (th.has_timeout && !th.suspended &&
                    (th.state == ThreadState::WAIT_DELAY ||
                     th.state == ThreadState::WAIT_SEMA ||
                     th.state == ThreadState::WAIT_EVF ||
                     th.state == ThreadState::WAIT_THREAD_END)) {
                    has_timed_wait = true;
                    if (th.wait_deadline_us < earliest) {
                        earliest = th.wait_deadline_us;
                    }
                }
            }
            if (!has_timed_wait) {
                bool has_vblank_intr = false;
                for (const auto& [key, sub] : k.sub_intrs) {
                    if (static_cast<uint32_t>(key >> 32) == 0x1Eu && sub.enabled && sub.handler_vaddr != 0u) {
                        has_vblank_intr = true;
                        break;
                    }
                }
                if (!has_vblank_intr || idle_vblanks >= 600u) {
                    break;
                }
                ++idle_vblanks;
                k.virtual_time_us = (k.next_vblank_us > k.virtual_time_us) ? k.next_vblank_us : (k.virtual_time_us + kVblankPeriodUs);
                continue;
            }
            idle_vblanks = 0;
            const uint64_t next_stop = std::min(earliest, k.next_vblank_us);
            if (next_stop > k.virtual_time_us) {
                k.virtual_time_us = next_stop;
            } else {
                k.virtual_time_us += 100ull;
            }
            if (std::chrono::steady_clock::now() - last_poll_tp >= std::chrono::milliseconds(16)) {
                if (!pump_events()) {
                    break;
                }
            }
            continue;
        }
        idle_vblanks = 0;

        if ((yields & 255u) == 0u &&
            std::chrono::steady_clock::now() - last_poll_tp >= std::chrono::milliseconds(16)) {
            if (!pump_events()) {
                break;
            }
        }

        k.rr_cursor = (next_idx + 1) % n;

        if (!next_th->fiber) {
            next_th->fiber = CreateFiber(HOST_FIBER_STACK, &fiber_entry, next_th);
            if (!next_th->fiber) {
                std::fprintf(stderr, "[HALT] reason=CreateFiber_failed pc=0x%08X ra=0x%08X target=0x%08X\n",
                             next_th->ctx.pc, next_th->ctx.gpr[31], next_th->entry_vaddr);
                boot_ctx.halted = true;
                break;
            }
        }

        k.current_thread = next_th;
        next_th->state   = ThreadState::RUNNING;

        SwitchToFiber(next_th->fiber);

        ++yields;
        k.virtual_time_us += 2ull;

        if (next_th->ctx.halted) {
            if (!psp_gfx::get_gfx_backend().should_quit()) {
                std::fprintf(stderr, "[HALT] reason=thread_halted pc=0x%08X ra=0x%08X target=0x%08X\n",
                             next_th->ctx.pc, next_th->ctx.gpr[31], static_cast<uint32_t>(next_th->uid));
            }
            boot_ctx.halted = true;
        }

        const int32_t finished_uid = next_th->uid;
        const bool dead            = (next_th->state == ThreadState::DEAD);
        const bool delete_on_exit  = next_th->delete_on_exit;
        k.current_thread           = nullptr;

        if (dead) {
            if (next_th->fiber) {
                DeleteFiber(next_th->fiber);
                next_th->fiber = nullptr;
            }
            if (delete_on_exit) {
                if (next_th->stack_block_uid > 0) {
                    free_mem_block(next_th->stack_block_uid);
                }
                k.threads.erase(finished_uid);
                k.thread_order.erase(
                    std::remove(k.thread_order.begin(), k.thread_order.end(), finished_uid),
                    k.thread_order.end());
                k.thread_ptrs.erase(
                    std::remove(k.thread_ptrs.begin(), k.thread_ptrs.end(), next_th),
                    k.thread_ptrs.end());
            }
        }
    }

    k.scheduler_fiber = nullptr;
    k.active_mem      = nullptr;
    k.boot_ctx        = nullptr;
}

void kernel_yield() {
    auto& k = g_kernel();
    if (k.current_thread && k.scheduler_fiber) {
        k.current_thread->state = ThreadState::READY;
        SwitchToFiber(k.scheduler_fiber);
    }
}

void kernel_delay_thread(uint32_t delay_us) {
    auto& k = g_kernel();
    if (!k.current_thread || !k.scheduler_fiber) {
        return;
    }
    if (delay_us == 0u) {
        delay_us = 1u;
    }
    k.current_thread->state            = ThreadState::WAIT_DELAY;
    k.current_thread->has_timeout      = true;
    k.current_thread->wait_deadline_us = k.virtual_time_us + delay_us;
    note_timeout_deadline(k, k.current_thread->wait_deadline_us);
    yield_to_scheduler();
}

void kernel_wait_vblank() {
    auto& k = g_kernel();
    if (!k.current_thread || !k.scheduler_fiber) {
        k.virtual_time_us += kVblankPeriodUs;
        display_pace_vblank(k.virtual_time_us);
        return;
    }
    k.current_thread->state            = ThreadState::WAIT_DELAY;
    k.current_thread->has_timeout      = true;
    k.current_thread->wait_deadline_us = (k.next_vblank_us > k.virtual_time_us) ? k.next_vblank_us : (k.virtual_time_us + kVblankPeriodUs);
    note_timeout_deadline(k, k.current_thread->wait_deadline_us);
    yield_to_scheduler();
}

void kernel_note_call(uint32_t nid, const char* name) {
    static uint64_t still_time  = 0;
    static uint32_t still_calls = 0;
    auto& k = g_kernel();
    if (k.virtual_time_us != still_time) {
        still_time  = k.virtual_time_us;
        still_calls = 0;
    }
    if (++still_calls < kPollCallLimit) return;
    still_calls = 0;
    if (!k.current_thread || k.current_thread->fiber != GetCurrentFiber() || k.dispatch_suspended) return;
    static int logged = 0;
    if (logged < 5) {
        ++logged;
        std::fprintf(stderr, "[psp-hle][poll] thread \"%s\" polls %s (0x%08X), put to sleep\n",
                     k.current_thread->name.c_str(), name ? name : "?", nid);
    }
    kernel_delay_thread(500u);
}

void kernel_advance_time(uint64_t delta_us) {
    g_kernel().virtual_time_us += delta_us;
}

bool kernel_vblank_pending() {
    const auto& k = g_kernel();
    return k.virtual_time_us >= k.next_vblank_us;
}

int32_t kernel_current_thread_id() {
    auto& k = g_kernel();
    return k.current_thread ? k.current_thread->uid : 1;
}

} // namespace psp_hle
