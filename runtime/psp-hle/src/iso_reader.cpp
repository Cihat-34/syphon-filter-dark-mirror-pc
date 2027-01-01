#include "psp_hle/iso_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <exception>
#include <filesystem>

namespace psp_hle {

namespace {

// UTF-8 path; the plain fopen() is for callers that still pass one in the system code page.
std::FILE* open_read_only(const std::string& path) {
#ifdef _WIN32
    try {
        const std::filesystem::path wide(std::u8string(path.begin(), path.end()));
        if (std::FILE* f = _wfopen(wide.c_str(), L"rb")) return f;
    } catch (const std::exception&) { // not valid UTF-8
    }
#endif
    return std::fopen(path.c_str(), "rb");
}

uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

std::string normalize_iso_path(std::string_view p) {
    std::string out;
    out.reserve(p.size());
    for (char c : p) {
        if (c == '\\') c = '/';
        if (out.empty() && c == '/') continue;
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    const size_t semi = out.rfind(';');
    if (semi != std::string::npos) {
        out.resize(semi);
    }
    return out;
}

std::string trim_right_spaces(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\0')) {
        s.pop_back();
    }
    return s;
}

} // namespace

IsoReader::~IsoReader() {
    close();
}

IsoReader::IsoReader(IsoReader&& other) noexcept
    : fp_(other.fp_),
      iso_path_(std::move(other.iso_path_)),
      volume_id_(std::move(other.volume_id_)),
      volume_sectors_(other.volume_sectors_),
      entries_(std::move(other.entries_)) {
    other.fp_ = nullptr;
    other.volume_sectors_ = 0;
}

IsoReader& IsoReader::operator=(IsoReader&& other) noexcept {
    if (this != &other) {
        close();
        fp_ = other.fp_;
        iso_path_ = std::move(other.iso_path_);
        volume_id_ = std::move(other.volume_id_);
        volume_sectors_ = other.volume_sectors_;
        entries_ = std::move(other.entries_);
        other.fp_ = nullptr;
        other.volume_sectors_ = 0;
    }
    return *this;
}

void IsoReader::close() noexcept {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    iso_path_.clear();
    volume_id_.clear();
    volume_sectors_ = 0;
    entries_.clear();
}

bool IsoReader::read_sectors(uint32_t lba, uint32_t count, void* dst) const {
    if (!fp_ || !dst) return false;
    if (count == 0) return true;
    const uint64_t offset = static_cast<uint64_t>(lba) * SECTOR_SIZE;
#ifdef _WIN32
    if (_fseeki64(fp_, static_cast<long long>(offset), SEEK_SET) != 0) return false;
#else
    if (fseeko(fp_, static_cast<off_t>(offset), SEEK_SET) != 0) return false;
#endif
    const size_t total = static_cast<size_t>(count) * SECTOR_SIZE;
    return std::fread(dst, 1, total, fp_) == total;
}

bool IsoReader::open(const std::string& iso_path, std::string* err_out) {
    close();
    fp_ = open_read_only(iso_path);
    if (!fp_) {
        if (err_out) *err_out = "Failed to open ISO read-only: " + iso_path;
        return false;
    }
    iso_path_ = iso_path;

    uint8_t pvd[SECTOR_SIZE]{};
    bool found_pvd = false;
    for (uint32_t sec = 16; sec < 32; ++sec) {
        if (!read_sectors(sec, 1, pvd)) {
            if (err_out) *err_out = "Failed reading PVD sector from ISO";
            close();
            return false;
        }
        if (std::memcmp(pvd + 1, "CD001", 5) != 0) {
            break;
        }
        if (pvd[0] == 1) {
            found_pvd = true;
            break;
        }
        if (pvd[0] == 255) {
            break;
        }
    }

    if (!found_pvd) {
        if (err_out) *err_out = "ISO9660 Primary Volume Descriptor not found";
        close();
        return false;
    }

    volume_id_      = trim_right_spaces(std::string(reinterpret_cast<const char*>(pvd + 40), 32));
    volume_sectors_ = read_le32(pvd + 80);

    const uint32_t root_lba  = read_le32(pvd + 156 + 2);
    const uint32_t root_size = read_le32(pvd + 156 + 10);
    if (!parse_directory_recursive(root_lba, root_size, "", err_out)) {
        close();
        return false;
    }
    return true;
}

bool IsoReader::parse_directory_recursive(
    uint32_t lba, uint32_t size, const std::string& prefix, std::string* err_out) {
    if (size == 0) return true;
    const uint32_t num_sectors = (size + SECTOR_SIZE - 1u) / SECTOR_SIZE;
    std::vector<uint8_t> buf(static_cast<size_t>(num_sectors) * SECTOR_SIZE);
    if (!read_sectors(lba, num_sectors, buf.data())) {
        if (err_out) *err_out = "Failed reading ISO directory sector";
        return false;
    }

    std::vector<IsoFileEntry> subdirs;
    uint32_t pos = 0;
    while (pos < size) {
        const uint8_t rec_len = buf[pos];
        if (rec_len == 0) {
            // Advance to next 2048-byte sector boundary
            const uint32_t next_sec = ((pos / SECTOR_SIZE) + 1u) * SECTOR_SIZE;
            pos = next_sec;
            continue;
        }
        if (pos + rec_len > buf.size() || rec_len < 33) {
            break;
        }

        const uint32_t ext_lba  = read_le32(buf.data() + pos + 2);
        const uint32_t data_len = read_le32(buf.data() + pos + 10);
        const uint8_t  flags    = buf[pos + 25];
        const uint8_t  id_len   = buf[pos + 32];
        const bool     is_dir   = (flags & 0x02u) != 0;

        if (pos + 33u + id_len <= pos + rec_len && id_len > 0) {
            const uint8_t* id_ptr = buf.data() + pos + 33;
            const bool is_dot    = (id_len == 1 && (id_ptr[0] == 0x00 || id_ptr[0] == 0x01));
            if (!is_dot) {
                std::string name(reinterpret_cast<const char*>(id_ptr), id_len);
                const size_t semi = name.rfind(';');
                if (semi != std::string::npos) {
                    name.resize(semi);
                }
                const std::string full_path = prefix.empty() ? name : (prefix + "/" + name);
                IsoFileEntry entry{full_path, ext_lba, data_len, is_dir};
                entries_.push_back(entry);
                if (is_dir) {
                    subdirs.push_back(entry);
                }
            }
        }
        pos += rec_len;
    }

    for (const auto& dir : subdirs) {
        if (!parse_directory_recursive(dir.lba, dir.size, dir.path, err_out)) {
            return false;
        }
    }
    return true;
}

std::optional<IsoFileEntry> IsoReader::find(std::string_view path) const {
    const std::string target = normalize_iso_path(path);
    for (const auto& e : entries_) {
        if (normalize_iso_path(e.path) == target) {
            return e;
        }
    }
    return std::nullopt;
}

bool IsoReader::read_file(std::string_view path, std::vector<uint8_t>& out, std::string* err_out) const {
    if (!fp_) {
        if (err_out) *err_out = "ISO is not open";
        return false;
    }
    const auto entry = find(path);
    if (!entry.has_value() || entry->is_dir) {
        if (err_out) *err_out = "File not found in ISO: " + std::string(path);
        return false;
    }
    const uint32_t sectors = (entry->size + SECTOR_SIZE - 1u) / SECTOR_SIZE;
    std::vector<uint8_t> tmp(static_cast<size_t>(sectors) * SECTOR_SIZE);
    if (!read_sectors(entry->lba, sectors, tmp.data())) {
        if (err_out) *err_out = "Failed reading file sectors: " + std::string(path);
        return false;
    }
    tmp.resize(entry->size);
    out = std::move(tmp);
    return true;
}

bool IsoReader::parse_param_sfo(const uint8_t* data, size_t size, ParamSfoInfo& out, std::string* err_out) {
    out = ParamSfoInfo{};
    if (!data || size < 20) {
        if (err_out) *err_out = "PARAM.SFO buffer too small";
        return false;
    }
    if (data[0] != 0x00 || data[1] != 'P' || data[2] != 'S' || data[3] != 'F') {
        if (err_out) *err_out = "Invalid PARAM.SFO magic";
        return false;
    }
    const uint32_t key_table_off  = read_le32(data + 8);
    const uint32_t data_table_off = read_le32(data + 12);
    const uint32_t entry_count    = read_le32(data + 16);

    if (20u + static_cast<size_t>(entry_count) * 16u > size) {
        if (err_out) *err_out = "PARAM.SFO entry table out of bounds";
        return false;
    }

    for (uint32_t i = 0; i < entry_count; ++i) {
        const uint8_t* ent        = data + 20 + i * 16;
        const uint16_t key_off    = read_le16(ent + 0);
        const uint16_t fmt        = read_le16(ent + 2);
        const uint32_t data_len   = read_le32(ent + 4);
        const uint32_t val_off    = read_le32(ent + 12);

        const size_t kpos = static_cast<size_t>(key_table_off) + key_off;
        if (kpos >= size) continue;
        size_t kend = kpos;
        while (kend < size && data[kend] != 0) ++kend;
        const std::string key(reinterpret_cast<const char*>(data + kpos), kend - kpos);

        const size_t vpos = static_cast<size_t>(data_table_off) + val_off;
        if (vpos + data_len > size) continue;

        if (fmt == 0x0204u) { // UTF-8 string
            std::string val(reinterpret_cast<const char*>(data + vpos), data_len);
            while (!val.empty() && val.back() == '\0') val.pop_back();
            out.strings[key] = val;
            if (key == "DISC_ID") out.disc_id = val;
            else if (key == "DISC_VERSION") out.disc_version = val;
            else if (key == "PSP_SYSTEM_VER") out.psp_system_ver = val;
            else if (key == "TITLE") out.title = val;
            else if (key == "CATEGORY") out.category = val;
        } else if (fmt == 0x0404u && data_len >= 4) { // uint32
            const uint32_t val = read_le32(data + vpos);
            out.ints[key] = val;
            if (key == "BOOTABLE") out.bootable = val;
            else if (key == "REGION") out.region = val;
        }
    }
    return true;
}

bool IsoReader::read_param_sfo(ParamSfoInfo& out, std::string* err_out) const {
    std::vector<uint8_t> sfo;
    if (!read_file("PSP_GAME/PARAM.SFO", sfo, err_out)) {
        return false;
    }
    return parse_param_sfo(sfo.data(), sfo.size(), out, err_out);
}

} // namespace psp_hle
