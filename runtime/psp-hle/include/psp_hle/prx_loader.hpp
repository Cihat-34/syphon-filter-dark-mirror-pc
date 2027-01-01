#pragma once

#include "psp_hle/cpu_context.hpp"
#include "psp_hle/iso_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace psp_hle {

inline constexpr uint16_t ET_PSP_PRX   = 0xFFA0u;
inline constexpr uint32_t SHT_PRXRELOC = 0x700000A0u;

inline constexpr uint8_t R_MIPS_NONE  = 0u;
inline constexpr uint8_t R_MIPS_16    = 1u;
inline constexpr uint8_t R_MIPS_32    = 2u;
inline constexpr uint8_t R_MIPS_REL32 = 3u;
inline constexpr uint8_t R_MIPS_26    = 4u;
inline constexpr uint8_t R_MIPS_HI16  = 5u;
inline constexpr uint8_t R_MIPS_LO16  = 6u;

struct ElfSection {
    std::string name;
    uint32_t    type      = 0;
    uint32_t    flags     = 0;
    uint32_t    addr      = 0;
    uint32_t    offset    = 0;
    uint32_t    size      = 0;
    uint32_t    link      = 0;
    uint32_t    info      = 0;
    uint32_t    addralign = 0;
    uint32_t    entsize   = 0;
};

struct ElfSegment {
    uint32_t type   = 0;
    uint32_t offset = 0;
    uint32_t vaddr  = 0;
    uint32_t paddr  = 0;
    uint32_t filesz = 0;
    uint32_t memsz  = 0;
    uint32_t flags  = 0;
    uint32_t align  = 0;
};

struct PrxExport {
    std::string library;
    uint32_t    nid    = 0;
    uint32_t    vaddr  = 0;
    bool        is_var = false;
};

struct PrxImport {
    std::string library;
    uint32_t    version    = 0;
    uint16_t    attribute  = 0;
    uint32_t    nid        = 0;
    uint32_t    stub_vaddr = 0;
};

struct PrxRelocRecord {
    uint32_t    target_vaddr    = 0;
    uint32_t    relocated_value = 0;
    uint8_t     type            = 0;
    std::string section_name;
};

struct LoadedPrx {
    uint32_t                    base_addr           = 0;
    uint32_t                    entry_vaddr         = 0;
    uint32_t                    gp_vaddr            = 0;
    uint32_t                    modinfo_vaddr       = 0;
    std::string                 modname;
    uint32_t                    image_size          = 0;
    uint32_t                    text_vaddr          = 0;
    uint32_t                    text_size           = 0;
    uint32_t                    relocations_applied = 0;
    std::vector<ElfSection>     sections;
    std::vector<ElfSegment>     segments;
    std::vector<PrxExport>      exports;
    std::vector<PrxImport>      imports;
    std::vector<PrxRelocRecord> reloc_records;
};

bool load_prx_from_bytes(
    const uint8_t* elf_data,
    size_t         elf_size,
    uint32_t       base_addr,
    GuestMemory&   mem,
    LoadedPrx&     out,
    std::string*   err_out = nullptr);

bool load_prx_from_iso(
    const IsoReader& iso,
    std::string_view iso_path,
    uint32_t         base_addr,
    GuestMemory&     mem,
    LoadedPrx&       out,
    std::string*     err_out = nullptr);

} // namespace psp_hle
