#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace psp_hle {

struct IsoFileEntry {
    std::string path;
    uint32_t    lba    = 0;
    uint32_t    size   = 0;
    bool        is_dir = false;
};

struct ParamSfoInfo {
    std::string                        disc_id;
    std::string                        disc_version;
    std::string                        psp_system_ver;
    std::string                        title;
    std::string                        category;
    uint32_t                           bootable = 0;
    uint32_t                           region   = 0;
    std::map<std::string, std::string> strings;
    std::map<std::string, uint32_t>    ints;
};

// Strictly read-only ("rb") ISO9660 + PARAM.SFO reader for BYOG workflows.
class IsoReader {
public:
    static constexpr uint32_t SECTOR_SIZE = 2048u;

    IsoReader() = default;
    ~IsoReader();

    IsoReader(const IsoReader&) = delete;
    IsoReader& operator=(const IsoReader&) = delete;
    IsoReader(IsoReader&& other) noexcept;
    IsoReader& operator=(IsoReader&& other) noexcept;

    bool open(const std::string& iso_path, std::string* err_out = nullptr);
    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept { return fp_ != nullptr; }
    [[nodiscard]] const std::string& iso_path() const noexcept { return iso_path_; }
    [[nodiscard]] const std::string& volume_id() const noexcept { return volume_id_; }
    [[nodiscard]] uint32_t volume_sectors() const noexcept { return volume_sectors_; }
    [[nodiscard]] const std::vector<IsoFileEntry>& entries() const noexcept { return entries_; }

    [[nodiscard]] std::optional<IsoFileEntry> find(std::string_view path) const;
    bool read_sectors(uint32_t lba, uint32_t count, void* dst) const;
    bool read_file(std::string_view path, std::vector<uint8_t>& out, std::string* err_out = nullptr) const;
    bool read_param_sfo(ParamSfoInfo& out, std::string* err_out = nullptr) const;

    static bool parse_param_sfo(const uint8_t* data, size_t size, ParamSfoInfo& out, std::string* err_out = nullptr);

private:
    bool parse_directory_recursive(uint32_t lba, uint32_t size, const std::string& prefix, std::string* err_out);

    std::FILE*                fp_             = nullptr;
    std::string               iso_path_;
    std::string               volume_id_;
    uint32_t                  volume_sectors_ = 0;
    std::vector<IsoFileEntry> entries_;
};

} // namespace psp_hle
