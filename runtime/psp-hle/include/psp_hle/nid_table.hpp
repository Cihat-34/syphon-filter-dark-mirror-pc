#pragma once

#include "psp_hle/cpu_context.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace psp_hle {

struct NidEntry {
    uint32_t    nid;
    const char* library;
    const char* name;
};

using NidHandler = void (*)(CpuContext&, GuestMemory&);

class NidTable {
public:
    NidTable();

    static NidTable& global();
    static const std::vector<NidEntry>& known_entries();

    [[nodiscard]] const NidEntry* find_known(uint32_t nid) const noexcept;

    void register_default_handlers();
    void register_handler(uint32_t nid, const char* lib_name, const char* func_name, NidHandler fn);
    void dispatch(uint32_t nid, const char* lib_name, const char* func_name, CpuContext& ctx, GuestMemory& mem) const;

    void set_strict_logging(bool enabled) noexcept { strict_logging_ = enabled; }
    [[nodiscard]] bool strict_logging() const noexcept { return strict_logging_; }
    [[nodiscard]] size_t registered_count() const noexcept { return handlers_.size(); }

private:
    struct RegisteredNid {
        const char* lib_name  = nullptr;
        const char* func_name = nullptr;
        NidHandler  handler   = nullptr;
    };

    std::unordered_map<uint32_t, RegisteredNid> handlers_;
    mutable std::unordered_set<uint32_t>        logged_nids_;
    bool strict_logging_ = true;
};

} // namespace psp_hle
