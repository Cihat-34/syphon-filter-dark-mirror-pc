#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace psp_hle {

enum VfpuCtrl : uint32_t {
    VFPU_CTRL_SPREFIX = 0,
    VFPU_CTRL_TPREFIX = 1,
    VFPU_CTRL_DPREFIX = 2,
    VFPU_CTRL_CC      = 3,
    VFPU_CTRL_INF4    = 4,
    VFPU_CTRL_RSV5    = 5,
    VFPU_CTRL_RSV6    = 6,
    VFPU_CTRL_REV     = 7,
    VFPU_CTRL_RCX0    = 8,
    VFPU_CTRL_RCX1    = 9,
    VFPU_CTRL_RCX2    = 10,
    VFPU_CTRL_RCX3    = 11,
    VFPU_CTRL_RCX4    = 12,
    VFPU_CTRL_RCX5    = 13,
    VFPU_CTRL_RCX6    = 14,
    VFPU_CTRL_RCX7    = 15,
};

inline constexpr uint32_t VFPU_PFX_IDENTITY = 0x000000E4u;

struct CpuContext {
    uint32_t gpr[32]{};
    uint32_t hi = 0;
    uint32_t lo = 0;

    union {
        float    fpr[32];
        uint32_t fpr_u32[32]{};
    };
    uint32_t fcr31 = 0;

    float    vfpu[128]{};
    uint32_t vfpu_ctrl[16]{};

    uint32_t pc     = 0;
    bool     halted = false;

    CpuContext() noexcept { reset(); }

    void reset() noexcept {
        std::memset(gpr, 0, sizeof(gpr));
        hi = 0;
        lo = 0;
        std::memset(fpr_u32, 0, sizeof(fpr_u32));
        fcr31 = 0;
        std::memset(vfpu, 0, sizeof(vfpu));
        std::memset(vfpu_ctrl, 0, sizeof(vfpu_ctrl));
        vfpu_ctrl[VFPU_CTRL_SPREFIX] = VFPU_PFX_IDENTITY;
        vfpu_ctrl[VFPU_CTRL_TPREFIX] = VFPU_PFX_IDENTITY;
        vfpu_ctrl[VFPU_CTRL_DPREFIX] = 0;
        vfpu_ctrl[VFPU_CTRL_RCX0]    = 0x3F800001u;
        vfpu_ctrl[VFPU_CTRL_RCX1]    = 0x3F800002u;
        vfpu_ctrl[VFPU_CTRL_RCX2]    = 0x3F800004u;
        vfpu_ctrl[VFPU_CTRL_RCX3]    = 0x3F800008u;
        vfpu_ctrl[VFPU_CTRL_RCX4]    = 0x3F800010u;
        vfpu_ctrl[VFPU_CTRL_RCX5]    = 0x3F800020u;
        vfpu_ctrl[VFPU_CTRL_RCX6]    = 0x3F800040u;
        vfpu_ctrl[VFPU_CTRL_RCX7]    = 0x3F800080u;
        pc     = 0;
        halted = false;
    }

    [[nodiscard]] bool fpu_cond() const noexcept {
        return (fcr31 & (1u << 23)) != 0;
    }

    void set_fpu_cond(bool cond) noexcept {
        if (cond) {
            fcr31 |= (1u << 23);
        } else {
            fcr31 &= ~(1u << 23);
        }
    }

    [[nodiscard]] bool vfpu_cc(uint32_t bit) const noexcept {
        return (vfpu_ctrl[VFPU_CTRL_CC] & (1u << (bit & 7u))) != 0;
    }
};

class GuestMemory {
public:
    static constexpr uint32_t SCRATCHPAD_BASE = 0x00010000u;
    static constexpr uint32_t SCRATCHPAD_SIZE = 16u * 1024u;
    static constexpr uint32_t EDRAM_BASE      = 0x04000000u;
    static constexpr uint32_t EDRAM_SIZE      = 2u * 1024u * 1024u;
    static constexpr uint32_t RAM_BASE        = 0x08000000u;
    static constexpr uint32_t RAM_SIZE        = 32u * 1024u * 1024u;

    GuestMemory()
        : ram_(RAM_SIZE, 0),
          edram_(EDRAM_SIZE, 0),
          scratchpad_(SCRATCHPAD_SIZE, 0),
          ram_data_(ram_.data()) {}

    GuestMemory(const GuestMemory&)            = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    void clear() noexcept {
        std::memset(ram_.data(), 0, ram_.size());
        std::memset(edram_.data(), 0, edram_.size());
        std::memset(scratchpad_.data(), 0, scratchpad_.size());
    }

    /// Main RAM in a single compare; nullptr for every other region (callers fall back to ptr()).
    /// Nearly every guest load/store lands here, so this is the hottest check in the port.
    template <uint32_t Size>
    [[nodiscard]] uint8_t* ram_ptr(uint32_t vaddr) const noexcept {
        const uint32_t off = mask_vaddr(vaddr) - RAM_BASE;
        if (off <= RAM_SIZE - Size) [[likely]] {
            return ram_data_ + off;
        }
        return nullptr;
    }

    [[nodiscard]] static constexpr uint32_t mask_vaddr(uint32_t vaddr) noexcept {
        return vaddr & 0x1FFFFFFFu;
    }

    [[nodiscard]] uint8_t* ptr(uint32_t vaddr) noexcept {
        const uint32_t p = mask_vaddr(vaddr);
        if (p >= RAM_BASE && p < RAM_BASE + RAM_SIZE) {
            return ram_.data() + (p - RAM_BASE);
        }
        if (p >= EDRAM_BASE && p < EDRAM_BASE + EDRAM_SIZE) {
            return edram_.data() + (p - EDRAM_BASE);
        }
        if (p >= SCRATCHPAD_BASE && p < SCRATCHPAD_BASE + SCRATCHPAD_SIZE) {
            return scratchpad_.data() + (p - SCRATCHPAD_BASE);
        }
        return nullptr;
    }

    [[nodiscard]] const uint8_t* ptr(uint32_t vaddr) const noexcept {
        const uint32_t p = mask_vaddr(vaddr);
        if (p >= RAM_BASE && p < RAM_BASE + RAM_SIZE) {
            return ram_.data() + (p - RAM_BASE);
        }
        if (p >= EDRAM_BASE && p < EDRAM_BASE + EDRAM_SIZE) {
            return edram_.data() + (p - EDRAM_BASE);
        }
        if (p >= SCRATCHPAD_BASE && p < SCRATCHPAD_BASE + SCRATCHPAD_SIZE) {
            return scratchpad_.data() + (p - SCRATCHPAD_BASE);
        }
        return nullptr;
    }

    [[nodiscard]] bool is_valid(uint32_t vaddr, size_t size = 1) const noexcept {
        if (size == 0) {
            return ptr(vaddr) != nullptr;
        }
        const uint32_t p = mask_vaddr(vaddr);
        if (p >= RAM_BASE && p <= RAM_BASE + RAM_SIZE && size <= (RAM_BASE + RAM_SIZE - p)) {
            return true;
        }
        if (p >= EDRAM_BASE && p <= EDRAM_BASE + EDRAM_SIZE && size <= (EDRAM_BASE + EDRAM_SIZE - p)) {
            return true;
        }
        if (p >= SCRATCHPAD_BASE && p <= SCRATCHPAD_BASE + SCRATCHPAD_SIZE &&
            size <= (SCRATCHPAD_BASE + SCRATCHPAD_SIZE - p)) {
            return true;
        }
        return false;
    }

    [[nodiscard]] uint8_t read8(uint32_t vaddr) const noexcept {
        if (const uint8_t* r = ram_ptr<1>(vaddr)) [[likely]] return *r;
        const uint8_t* p = ptr(vaddr);
        return p ? *p : 0;
    }

    [[nodiscard]] uint16_t read16(uint32_t vaddr) const noexcept {
        const uint8_t* p = ram_ptr<2>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 2) ? ptr(vaddr) : nullptr;
        if (!p) return 0;
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    [[nodiscard]] uint32_t read32(uint32_t vaddr) const noexcept {
        const uint8_t* p = ram_ptr<4>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 4) ? ptr(vaddr) : nullptr;
        if (!p) return 0;
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    [[nodiscard]] uint64_t read64(uint32_t vaddr) const noexcept {
        const uint8_t* p = ram_ptr<8>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 8) ? ptr(vaddr) : nullptr;
        if (!p) return 0;
        uint64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    [[nodiscard]] float read_f32(uint32_t vaddr) const noexcept {
        const uint32_t bits = read32(vaddr);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    void write8(uint32_t vaddr, uint8_t val) noexcept {
        uint8_t* p = ram_ptr<1>(vaddr);
        if (!p) [[unlikely]] p = ptr(vaddr);
        if (p) *p = val;
    }

    void write16(uint32_t vaddr, uint16_t val) noexcept {
        uint8_t* p = ram_ptr<2>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 2) ? ptr(vaddr) : nullptr;
        if (p) std::memcpy(p, &val, sizeof(val));
    }

    void write32(uint32_t vaddr, uint32_t val) noexcept {
        uint8_t* p = ram_ptr<4>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 4) ? ptr(vaddr) : nullptr;
        if (p) std::memcpy(p, &val, sizeof(val));
    }

    void write64(uint32_t vaddr, uint64_t val) noexcept {
        uint8_t* p = ram_ptr<8>(vaddr);
        if (!p) [[unlikely]] p = is_valid(vaddr, 8) ? ptr(vaddr) : nullptr;
        if (p) std::memcpy(p, &val, sizeof(val));
    }

    void write_f32(uint32_t vaddr, float val) noexcept {
        uint32_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        write32(vaddr, bits);
    }

    bool write_bytes(uint32_t vaddr, const void* src, size_t len) noexcept {
        if (!is_valid(vaddr, len)) return false;
        if (len > 0) std::memcpy(ptr(vaddr), src, len);
        return true;
    }

    bool read_bytes(uint32_t vaddr, void* dst, size_t len) const noexcept {
        if (!is_valid(vaddr, len)) return false;
        if (len > 0) std::memcpy(dst, ptr(vaddr), len);
        return true;
    }

    void zero(uint32_t vaddr, size_t len) noexcept {
        if (!is_valid(vaddr, len) || len == 0) return;
        std::memset(ptr(vaddr), 0, len);
    }

    [[nodiscard]] std::string read_cstr(uint32_t vaddr, size_t max_len = 4096) const {
        std::string out;
        for (size_t i = 0; i < max_len; ++i) {
            if (!is_valid(vaddr + static_cast<uint32_t>(i), 1)) break;
            const char c = static_cast<char>(read8(vaddr + static_cast<uint32_t>(i)));
            if (c == '\0') break;
            out.push_back(c);
        }
        return out;
    }

    [[nodiscard]] uint8_t* ram_data() noexcept { return ram_.data(); }
    [[nodiscard]] const uint8_t* ram_data() const noexcept { return ram_.data(); }

private:
    std::vector<uint8_t> ram_;
    std::vector<uint8_t> edram_;
    std::vector<uint8_t> scratchpad_;
    uint8_t*             ram_data_ = nullptr;
};

} // namespace psp_hle
