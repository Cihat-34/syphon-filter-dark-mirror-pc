#include "psp_hle/io_hle.hpp"

#include "psp_hle/cpu_context.hpp"
#include "psp_hle/iso_reader.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace psp_hle {

namespace {

constexpr uint32_t SCE_ERROR_FILE_NOT_FOUND   = 0x80010002u;
constexpr uint32_t SCE_ERROR_BAD_FD           = 0x80010009u;
constexpr uint32_t SCE_ERROR_NO_MEMORY        = 0x8001000Cu;
constexpr uint32_t SCE_ERROR_ACCESS_DENIED    = 0x8001000Du;
constexpr uint32_t SCE_ERROR_FILE_EXISTS      = 0x80010011u;
constexpr uint32_t SCE_ERROR_INVALID_ARGUMENT = 0x80010016u;
constexpr uint32_t SCE_ERROR_TOO_MANY_FILES   = 0x80010018u;

constexpr int32_t PSP_O_RDONLY = 0x0001;
constexpr int32_t PSP_O_WRONLY = 0x0002;
constexpr int32_t PSP_O_RDWR   = 0x0003;
constexpr int32_t PSP_O_APPEND = 0x0100;
constexpr int32_t PSP_O_CREAT  = 0x0200;
constexpr int32_t PSP_O_TRUNC  = 0x0400;
constexpr int32_t PSP_O_EXCL   = 0x0800;

constexpr int PSP_SEEK_SET = 0;
constexpr int PSP_SEEK_CUR = 1;
constexpr int PSP_SEEK_END = 2;

constexpr uint32_t PSP_UMD_PRESENT  = 0x02u;
constexpr uint32_t PSP_UMD_READY    = 0x10u;
constexpr uint32_t PSP_UMD_READABLE = 0x20u;

constexpr int MAX_FDS = 256;

struct IoFdEntry {
    bool                      in_use        = false;
    bool                      is_dir        = false;
    bool                      is_ms0        = false;
    bool                      can_read      = false;
    bool                      can_write     = false;
    bool                      pending_close = false;
    bool                      has_async_res = false;
    uint32_t                  lba           = 0;
    uint64_t                  size          = 0;
    uint64_t                  pos           = 0;
    int64_t                   async_res     = 0;
    std::FILE*                host_file     = nullptr;
    std::string               path;
    std::vector<IsoFileEntry> dir_entries;
    size_t                    dir_index     = 0;
};

IsoReader*                     g_iso = nullptr;
std::filesystem::path          g_ms0_root;
std::array<IoFdEntry, MAX_FDS> g_fds{};

std::function<void(std::string_view)> g_disc_open_listener;

// Files under mods/<mod name>/ replace the disc file with the same path (disc
// path in upper case -> host path). The disc image itself is only ever read.
std::unordered_map<std::string, std::filesystem::path> g_mod_files;

std::string mod_key(std::string_view disc_path) {
    std::string key;
    for (char c : disc_path) {
        if (c == '\\') c = '/';
        if (c == '/' && key.empty()) continue;
        key.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    return key;
}

bool scan_mods() {
    namespace fs = std::filesystem;
    std::error_code       ec;
    std::vector<fs::path> mods;
    for (fs::directory_iterator it("mods", ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code dir_ec;
        if (it->is_directory(dir_ec)) mods.push_back(it->path());
    }
    // Later names win, so the result does not depend on directory order.
    std::sort(mods.begin(), mods.end());
    for (const auto& mod : mods) {
        for (fs::recursive_directory_iterator it(mod, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code file_ec;
            if (!it->is_regular_file(file_ec)) continue;
            const auto rel = it->path().lexically_relative(mod).generic_u8string();
            g_mod_files[mod_key(std::string(rel.begin(), rel.end()))] = it->path();
        }
    }
    if (!g_mod_files.empty()) {
        std::printf("[mods] %zu mod(s), %zu replacement file(s)\n", mods.size(), g_mod_files.size());
    }
    return true;
}

IsoFileEntry with_mod_size(IsoFileEntry entry) {
    if (entry.is_dir) return entry;
    if (const auto* mod = find_mod_file(entry.path)) {
        std::error_code ec;
        const auto      size = std::filesystem::file_size(*mod, ec);
        if (!ec) entry.size = static_cast<uint32_t>(size);
    }
    return entry;
}

void ensure_ms0_dirs(const std::filesystem::path& root) {
    std::error_code ec;
    std::filesystem::create_directories(root / "PSP" / "SAVEDATA", ec);
}

void close_fd_entry(IoFdEntry& f) noexcept {
    if (f.host_file) {
        std::fclose(f.host_file);
        f.host_file = nullptr;
    }
    f = IoFdEntry{};
}

void set_ret64(CpuContext& ctx, int64_t val) noexcept {
    const uint64_t u = static_cast<uint64_t>(val);
    ctx.gpr[2] = static_cast<uint32_t>(u & 0xFFFFFFFFu);
    ctx.gpr[3] = static_cast<uint32_t>((u >> 32) & 0xFFFFFFFFu);
}

int64_t get_s64_a2_a3(const CpuContext& ctx) noexcept {
    const uint64_t lo = static_cast<uint64_t>(ctx.gpr[6]);
    const uint64_t hi = static_cast<uint64_t>(ctx.gpr[7]);
    return static_cast<int64_t>(lo | (hi << 32));
}

bool starts_with_icase(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool is_ms0_path(std::string_view raw, std::filesystem::path& out_host_path) {
    static constexpr std::string_view kMsPrefixes[] = {
        "ms0:/", "ms0:\\", "ms0:",
        "fatms0:/", "fatms0:\\", "fatms0:",
        "fatms:/", "fatms:\\", "fatms:",
    };
    bool matched = false;
    for (const auto prefix : kMsPrefixes) {
        if (starts_with_icase(raw, prefix)) {
            raw.remove_prefix(prefix.size());
            matched = true;
            break;
        }
    }
    if (!matched) return false;

    std::filesystem::path rel;
    size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() && (raw[i] == '/' || raw[i] == '\\')) ++i;
        if (i >= raw.size()) break;
        size_t j = i;
        while (j < raw.size() && raw[j] != '/' && raw[j] != '\\') ++j;
        const std::string_view seg = raw.substr(i, j - i);
        if (seg != "." && seg != "..") {
            rel /= seg;
        }
        i = j;
    }

    const auto& root = get_ms0_root();
    out_host_path    = rel.empty() ? root : (root / rel);
    return true;
}

std::string normalize_psp_path(std::string_view raw) {
    // Strip known PSP disc/UMD device prefixes.
    static constexpr std::string_view kPrefixes[] = {
        "disc0:/", "disc0:\\", "disc0:",
        "umd0:/",  "umd0:\\",  "umd0:",
        "host0:/", "host0:\\", "host0:",
    };
    for (const auto prefix : kPrefixes) {
        if (starts_with_icase(raw, prefix)) {
            raw.remove_prefix(prefix.size());
            break;
        }
    }

    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c == '\\') c = '/';
        if (c == '/' && (out.empty() || out.back() == '/')) continue;
        out.push_back(c);
    }
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    return out;
}

int alloc_fd() noexcept {
    for (int fd = 3; fd < MAX_FDS; ++fd) {
        if (!g_fds[fd].in_use) {
            g_fds[fd] = IoFdEntry{};
            g_fds[fd].in_use = true;
            return fd;
        }
    }
    return -1;
}

IoFdEntry* get_fd(int32_t fd) noexcept {
    if (fd < 3 || fd >= MAX_FDS) return nullptr;
    if (!g_fds[fd].in_use || g_fds[fd].pending_close) return nullptr;
    return &g_fds[fd];
}

void write_sce_io_stat_raw(GuestMemory& mem, uint32_t stat_vaddr, bool is_dir, uint64_t size, uint32_t lba) noexcept {
    constexpr uint32_t kStatSize = 0x58u;
    if (!mem.is_valid(stat_vaddr, kStatSize)) return;
    mem.zero(stat_vaddr, kStatSize);

    const uint32_t st_mode = is_dir ? 0x11FFu : 0x21FFu;
    const uint32_t st_attr = is_dir ? 0x10u : 0x20u;
    mem.write32(stat_vaddr + 0x00u, st_mode);
    mem.write32(stat_vaddr + 0x04u, st_attr);
    mem.write64(stat_vaddr + 0x08u, size);
    mem.write32(stat_vaddr + 0x40u, lba);
}

void write_sce_io_stat(GuestMemory& mem, uint32_t stat_vaddr, const IsoFileEntry& entry) noexcept {
    write_sce_io_stat_raw(mem, stat_vaddr, entry.is_dir, static_cast<uint64_t>(entry.size), entry.lba);
}

int32_t do_open_ms0_file(const std::filesystem::path& host_path, int32_t flags) {
    std::error_code ec;
    const bool exists = std::filesystem::exists(host_path, ec);
    if (exists && std::filesystem::is_directory(host_path, ec)) {
        return static_cast<int32_t>(SCE_ERROR_ACCESS_DENIED);
    }
    if ((flags & PSP_O_CREAT) && (flags & PSP_O_EXCL) && exists) {
        return static_cast<int32_t>(SCE_ERROR_FILE_EXISTS);
    }

    const int32_t acc      = flags & 0x0003;
    const bool    want_w   = (acc == PSP_O_WRONLY || acc == PSP_O_RDWR) ||
                             (flags & (PSP_O_CREAT | PSP_O_TRUNC | PSP_O_APPEND)) != 0;
    const bool    want_r   = (acc == PSP_O_RDONLY || acc == PSP_O_RDWR || acc == 0);
    const char*   mode_str = "rb";

    if (!want_w) {
        if (!exists) return static_cast<int32_t>(SCE_ERROR_FILE_NOT_FOUND);
        mode_str = "rb";
    } else if ((flags & PSP_O_TRUNC) || ((flags & PSP_O_CREAT) && !exists)) {
        mode_str = want_r ? "w+b" : "wb";
    } else if (flags & PSP_O_APPEND) {
        mode_str = want_r ? "a+b" : "ab";
    } else {
        if (!exists) return static_cast<int32_t>(SCE_ERROR_FILE_NOT_FOUND);
        mode_str = "r+b";
    }

    const std::string path_str = host_path.string();
    std::FILE* fp              = std::fopen(path_str.c_str(), mode_str);
    if (!fp) {
        return static_cast<int32_t>(SCE_ERROR_FILE_NOT_FOUND);
    }

    const int fd = alloc_fd();
    if (fd < 0) {
        std::fclose(fp);
        return static_cast<int32_t>(SCE_ERROR_TOO_MANY_FILES);
    }

    const uint64_t fsize = std::filesystem::exists(host_path, ec)
                               ? std::filesystem::file_size(host_path, ec)
                               : 0u;
    g_fds[fd].is_dir    = false;
    g_fds[fd].is_ms0    = true;
    g_fds[fd].can_read  = want_r;
    g_fds[fd].can_write = want_w;
    g_fds[fd].host_file = fp;
    g_fds[fd].size      = fsize;
    g_fds[fd].pos       = (flags & PSP_O_APPEND) ? fsize : 0u;
    g_fds[fd].path      = path_str;
    return fd;
}

/// The game keeps every text in one 120 KB pool without a bounds check: the shared texts first, then the
/// level's. A translation overflows it into the heap behind it. While no level text is loaded (write
/// pointer == end of the shared texts), move the write position to RAM the PSP reserves for its kernel,
/// which nothing uses here; the texts are only ever reached through pointers.
void widen_text_pool(GuestMemory& mem) {
    constexpr uint32_t kNext = 0x08E174FCu, kSharedEnd = 0x08E17500u, kPool = 0x08100000u, kPoolEnd = 0x08300000u;
    const uint32_t next = mem.read32(kNext);
    if (next != mem.read32(kSharedEnd) || next < 0x08800000u || next >= 0x0A000000u) return;
    mem.write32(kNext, kPool);
    mem.write32(kSharedEnd, kPool);
    static int logged = 0;
    if (logged++ < 5) std::printf("[psp-hle][io] text pool moved from 0x%08X to 0x%08X..0x%08X\n", next, kPool, kPoolEnd);
}

int32_t do_open_file(std::string_view raw, int32_t flags) {
    std::filesystem::path host_path;
    if (is_ms0_path(raw, host_path)) {
        return do_open_ms0_file(host_path, flags);
    }

    if (!g_iso || !g_iso->is_open()) {
        return static_cast<int32_t>(SCE_ERROR_FILE_NOT_FOUND);
    }
    const std::string norm  = normalize_psp_path(raw);
    const auto        entry = g_iso->find(norm);
    if (!entry.has_value() || entry->is_dir) {
        return static_cast<int32_t>(SCE_ERROR_FILE_NOT_FOUND);
    }
    if (g_disc_open_listener) g_disc_open_listener(mod_key(entry->path));
    if (const auto* mod = find_mod_file(entry->path)) {
        const int32_t mod_fd = do_open_ms0_file(*mod, PSP_O_RDONLY);
        static int logged = 0;
        if (logged++ < 40) std::printf("[mods] %s\n", entry->path.c_str());
        if (mod_fd >= 0) return mod_fd;
    }
    const int fd = alloc_fd();
    if (fd < 0) {
        return static_cast<int32_t>(SCE_ERROR_TOO_MANY_FILES);
    }
    g_fds[fd].is_dir   = false;
    g_fds[fd].is_ms0   = false;
    g_fds[fd].can_read = true;
    g_fds[fd].lba      = entry->lba;
    g_fds[fd].size     = entry->size;
    g_fds[fd].pos      = 0;
    g_fds[fd].path     = entry->path;
    return fd;
}

int32_t do_read_file(IoFdEntry& f, GuestMemory& mem, uint32_t buf_vaddr, uint32_t req_size) {
    if (f.is_dir) return static_cast<int32_t>(SCE_ERROR_BAD_FD);
    if (req_size == 0) return 0;

    if (f.is_ms0) {
        if (!f.host_file || !f.can_read) return static_cast<int32_t>(SCE_ERROR_BAD_FD);
        if (!mem.is_valid(buf_vaddr, req_size)) {
            return static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT);
        }
        const size_t nread = std::fread(mem.ptr(buf_vaddr), 1, req_size, f.host_file);
        f.pos += nread;
        return static_cast<int32_t>(nread);
    }

    if (!g_iso || !g_iso->is_open()) return static_cast<int32_t>(SCE_ERROR_BAD_FD);
    if (f.pos >= f.size) return 0;

    const uint64_t avail   = static_cast<uint64_t>(f.size) - f.pos;
    const uint32_t to_read = static_cast<uint32_t>(std::min<uint64_t>(req_size, avail));
    if (!mem.is_valid(buf_vaddr, to_read)) {
        return static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT);
    }

    constexpr uint32_t kChunkSectors = 512u; // 1 MiB per chunk
    static thread_local std::vector<uint8_t> sector_buf;
    if (sector_buf.size() < static_cast<size_t>(kChunkSectors) * IsoReader::SECTOR_SIZE) {
        sector_buf.resize(static_cast<size_t>(kChunkSectors) * IsoReader::SECTOR_SIZE);
    }

    uint32_t remaining = to_read;
    uint32_t dst_vaddr = buf_vaddr;
    uint64_t cur_pos   = f.pos;

    while (remaining > 0) {
        const uint32_t sec_idx = f.lba + static_cast<uint32_t>(cur_pos / IsoReader::SECTOR_SIZE);
        const uint32_t sec_off = static_cast<uint32_t>(cur_pos % IsoReader::SECTOR_SIZE);
        const uint32_t need_sectors = std::min<uint32_t>(
            kChunkSectors,
            (sec_off + remaining + IsoReader::SECTOR_SIZE - 1u) / IsoReader::SECTOR_SIZE);

        if (!g_iso->read_sectors(sec_idx, need_sectors, sector_buf.data())) {
            return static_cast<int32_t>(SCE_ERROR_BAD_FD);
        }

        const uint32_t avail_in_chunk = need_sectors * IsoReader::SECTOR_SIZE - sec_off;
        const uint32_t copy_bytes     = std::min(remaining, avail_in_chunk);
        if (!mem.write_bytes(dst_vaddr, sector_buf.data() + sec_off, copy_bytes)) {
            return static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT);
        }

        remaining -= copy_bytes;
        dst_vaddr += copy_bytes;
        cur_pos   += copy_bytes;
    }

    f.pos = cur_pos;
    return static_cast<int32_t>(to_read);
}

int32_t do_write_fd(int32_t fd, GuestMemory& mem, uint32_t data_vaddr, uint32_t size) {
    if (fd == 1 || fd == 2) {
        if (size == 0) return 0;
        if (!mem.is_valid(data_vaddr, size)) {
            return static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT);
        }
        std::FILE* out = (fd == 1) ? stdout : stderr;
        std::fwrite(mem.ptr(data_vaddr), 1, size, out);
        return static_cast<int32_t>(size);
    }
    IoFdEntry* f = get_fd(fd);
    if (!f) {
        return static_cast<int32_t>(SCE_ERROR_BAD_FD);
    }
    if (f->is_ms0 && !f->is_dir && f->host_file && f->can_write) {
        if (size == 0) return 0;
        if (!mem.is_valid(data_vaddr, size)) {
            return static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT);
        }
        std::fseek(f->host_file, 0, SEEK_CUR);
        const size_t nwritten = std::fwrite(mem.ptr(data_vaddr), 1, size, f->host_file);
        std::fflush(f->host_file);
        f->pos += nwritten;
        if (f->pos > f->size) {
            f->size = f->pos;
        }
        return static_cast<int32_t>(nwritten);
    }
    return static_cast<int32_t>(SCE_ERROR_ACCESS_DENIED);
}

int64_t do_lseek(IoFdEntry& f, int64_t offset, int whence) noexcept {
    if (f.is_ms0 && f.host_file) {
        int origin = SEEK_SET;
        if (whence == PSP_SEEK_CUR) origin = SEEK_CUR;
        else if (whence == PSP_SEEK_END) origin = SEEK_END;
        else if (whence != PSP_SEEK_SET) {
            return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
        }
#if defined(_WIN32)
        if (_fseeki64(f.host_file, offset, origin) != 0) {
            return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
        }
        const int64_t new_pos = _ftelli64(f.host_file);
#else
        if (std::fseek(f.host_file, static_cast<long>(offset), origin) != 0) {
            return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
        }
        const int64_t new_pos = static_cast<int64_t>(std::ftell(f.host_file));
#endif
        if (new_pos < 0) {
            return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
        }
        f.pos = static_cast<uint64_t>(new_pos);
        return new_pos;
    }

    int64_t new_pos = 0;
    switch (whence) {
        case PSP_SEEK_SET: new_pos = offset; break;
        case PSP_SEEK_CUR: new_pos = static_cast<int64_t>(f.pos) + offset; break;
        case PSP_SEEK_END: new_pos = static_cast<int64_t>(f.size) + offset; break;
        default: return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
    }
    if (new_pos < 0) {
        return static_cast<int64_t>(static_cast<int32_t>(SCE_ERROR_INVALID_ARGUMENT));
    }
    f.pos = static_cast<uint64_t>(new_pos);
    return new_pos;
}

// --- IoFileMgrForUser handlers ---

void hle_sceIoOpen(CpuContext& ctx, GuestMemory& mem) {
    const std::string raw   = mem.read_cstr(ctx.gpr[4]);
    const int32_t     flags = static_cast<int32_t>(ctx.gpr[5]);
    widen_text_pool(mem);
    const int32_t     res   = do_open_file(raw, flags);
    ctx.gpr[2] = static_cast<uint32_t>(res);
}

void hle_sceIoClose(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry* f     = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    close_fd_entry(*f);
    ctx.gpr[2] = 0u;
}

void hle_sceIoRead(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  fd   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t buf  = ctx.gpr[5];
    const uint32_t size = ctx.gpr[6];
    IoFdEntry* f        = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    const bool    from_disc = !f->is_ms0;
    const int32_t res       = do_read_file(*f, mem, buf, size);
    ctx.gpr[2] = static_cast<uint32_t>(res);
    // A disc read takes guest time and lets other threads run. With free reads a whole loading screen could open and
    // close between two vblanks, and its VSyncThread then exits without resuming the main thread. 32 MB/s is still
    // more than ten times faster than a UMD.
    constexpr uint32_t kDiscBytesPerUs = 32u;
    if (from_disc && res > 0) {
        kernel_delay_thread(static_cast<uint32_t>(res) / kDiscBytesPerUs);
    }
}

void hle_sceIoWrite(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  fd   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t buf  = ctx.gpr[5];
    const uint32_t size = ctx.gpr[6];
    ctx.gpr[2] = static_cast<uint32_t>(do_write_fd(fd, mem, buf, size));
}

void hle_sceIoLseek(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry* f     = get_fd(fd);
    if (!f) {
        set_ret64(ctx, static_cast<int32_t>(SCE_ERROR_BAD_FD));
        return;
    }
    const int64_t offset = get_s64_a2_a3(ctx);
    const int     whence = static_cast<int>(ctx.gpr[8]);
    set_ret64(ctx, do_lseek(*f, offset, whence));
}

void hle_sceIoLseek32(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry* f     = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    const int32_t offset = static_cast<int32_t>(ctx.gpr[5]);
    const int     whence = static_cast<int>(ctx.gpr[6]);
    const int64_t res    = do_lseek(*f, static_cast<int64_t>(offset), whence);
    ctx.gpr[2] = static_cast<uint32_t>(static_cast<int32_t>(res));
}

void hle_sceIoGetstat(CpuContext& ctx, GuestMemory& mem) {
    const std::string raw  = mem.read_cstr(ctx.gpr[4]);
    const uint32_t    stat = ctx.gpr[5];

    std::filesystem::path host_path;
    if (is_ms0_path(raw, host_path)) {
        std::error_code ec;
        const auto      st = std::filesystem::status(host_path, ec);
        if (ec || !std::filesystem::exists(st)) {
            ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
            return;
        }
        const bool     is_dir = std::filesystem::is_directory(st);
        const uint64_t fsize  = is_dir ? 0u : std::filesystem::file_size(host_path, ec);
        write_sce_io_stat_raw(mem, stat, is_dir, fsize, 0u);
        ctx.gpr[2] = 0u;
        return;
    }

    if (!g_iso || !g_iso->is_open()) {
        ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
        return;
    }
    const std::string norm  = normalize_psp_path(raw);
    const auto        entry = g_iso->find(norm);
    if (!entry.has_value()) {
        ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
        return;
    }
    write_sce_io_stat(mem, stat, with_mod_size(*entry));
    ctx.gpr[2] = 0u;
}

void hle_sceIoDevctl(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t cmd       = ctx.gpr[5];
    const uint32_t in_vaddr  = ctx.gpr[6];
    const uint32_t in_len    = ctx.gpr[7];
    const uint32_t out_vaddr = ctx.gpr[8];
    const uint32_t out_len   = ctx.gpr[9];

    auto write_ms_free_info = [&](uint32_t dst) {
        if (dst != 0u && mem.is_valid(dst, 20u)) {
            mem.write32(dst + 0x00u, 32768u); // maxClusters
            mem.write32(dst + 0x04u, 16384u); // freeClusters
            mem.write32(dst + 0x08u, 16384u); // maxSectors / freeSectors
            mem.write32(dst + 0x0Cu, 512u);   // sectorSize
            mem.write32(dst + 0x10u, 64u);    // sectorCount (32KB clusters)
        }
    };

    if (cmd == 0x02415821u) {
        // MScmRegisterMSInsertEjectCallback: in_vaddr points to int32_t cbid.
        if (in_vaddr != 0u && in_len >= 4u && mem.is_valid(in_vaddr, 4u)) {
            const uint32_t cbid = mem.read32(in_vaddr);
            CpuContext cb_ctx = ctx;
            cb_ctx.gpr[4] = cbid;
            cb_ctx.gpr[5] = 1u; // 1 = Memory Stick inserted
            NidTable::global().dispatch(0xc11ba8c4u, "ThreadManForUser", "sceKernelNotifyCallback", cb_ctx, mem);
        }
        ctx.gpr[2] = 0u;
        return;
    }

    if (cmd == 0x02415822u) {
        // MScmUnregisterMSInsertEjectCallback
        ctx.gpr[2] = 0u;
        return;
    }

    if (cmd == 0x02425818u) {
        if (in_vaddr != 0u && in_len >= 4u && mem.is_valid(in_vaddr, 4u)) {
            write_ms_free_info(mem.read32(in_vaddr));
        }
        if (out_vaddr != 0u && out_len >= 20u) {
            write_ms_free_info(out_vaddr);
        }
        ctx.gpr[2] = 0u;
        return;
    }

    if (out_vaddr != 0u && out_len >= 4u && mem.is_valid(out_vaddr, 4u)) {
        if (cmd == 0x01F20001u) {
            mem.write32(out_vaddr, 0x10u); // PSP UMD game disc
        } else if (cmd == 0x01F20002u && g_iso) {
            mem.write32(out_vaddr, g_iso->volume_sectors());
        } else if (cmd == 0x02425823u || cmd == 0x02025806u) {
            mem.write32(out_vaddr, 1u); // Memory Stick inserted
        } else if (cmd == 0x02025801u) {
            mem.write32(out_vaddr, 4u); // Memory Stick ready
        } else if (out_len <= 4096u && mem.is_valid(out_vaddr, out_len)) {
            mem.zero(out_vaddr, out_len);
        }
    }
    ctx.gpr[2] = 0u;
}

void hle_sceIoDopen(CpuContext& ctx, GuestMemory& mem) {
    const std::string raw = mem.read_cstr(ctx.gpr[4]);

    std::filesystem::path host_path;
    if (is_ms0_path(raw, host_path)) {
        std::error_code ec;
        if (!std::filesystem::is_directory(host_path, ec)) {
            ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
            return;
        }
        const int fd = alloc_fd();
        if (fd < 0) {
            ctx.gpr[2] = SCE_ERROR_TOO_MANY_FILES;
            return;
        }
        IoFdEntry& d = g_fds[fd];
        d.is_dir     = true;
        d.is_ms0     = true;
        d.path       = host_path.string();
        d.dir_index  = 0;

        for (const auto& entry : std::filesystem::directory_iterator(host_path, ec)) {
            IsoFileEntry fe;
            fe.path   = entry.path().filename().string();
            fe.is_dir = entry.is_directory(ec);
            fe.size   = fe.is_dir ? 0u : static_cast<uint32_t>(entry.file_size(ec));
            d.dir_entries.push_back(std::move(fe));
        }
        ctx.gpr[2] = static_cast<uint32_t>(fd);
        return;
    }

    if (!g_iso || !g_iso->is_open()) {
        ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
        return;
    }
    const std::string norm = normalize_psp_path(raw);
    std::string prefix;
    if (!norm.empty()) {
        const auto dir_entry = g_iso->find(norm);
        if (!dir_entry.has_value() || !dir_entry->is_dir) {
            ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
            return;
        }
        prefix = dir_entry->path;
    }

    const int fd = alloc_fd();
    if (fd < 0) {
        ctx.gpr[2] = SCE_ERROR_TOO_MANY_FILES;
        return;
    }

    IoFdEntry& d = g_fds[fd];
    d.is_dir    = true;
    d.path      = prefix;
    d.dir_index = 0;

    for (const auto& e : g_iso->entries()) {
        if (prefix.empty()) {
            if (e.path.find('/') == std::string::npos) {
                d.dir_entries.push_back(e);
            }
        } else {
            if (e.path.size() > prefix.size() + 1 &&
                e.path.compare(0, prefix.size(), prefix) == 0 &&
                e.path[prefix.size()] == '/') {
                const std::string_view rest(e.path.data() + prefix.size() + 1,
                                            e.path.size() - prefix.size() - 1);
                if (rest.find('/') == std::string_view::npos) {
                    d.dir_entries.push_back(e);
                }
            }
        }
    }
    ctx.gpr[2] = static_cast<uint32_t>(fd);
}

void hle_sceIoDread(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  fd        = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t dir_vaddr = ctx.gpr[5];
    IoFdEntry*     d         = get_fd(fd);
    if (!d || !d->is_dir) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    if (d->dir_index >= d->dir_entries.size()) {
        ctx.gpr[2] = 0u;
        return;
    }

    constexpr uint32_t kDirentSize = 0x160u;
    if (!mem.is_valid(dir_vaddr, kDirentSize)) {
        ctx.gpr[2] = SCE_ERROR_INVALID_ARGUMENT;
        return;
    }
    mem.zero(dir_vaddr, kDirentSize);

    const IsoFileEntry& ent = d->dir_entries[d->dir_index++];
    write_sce_io_stat(mem, dir_vaddr, with_mod_size(ent));

    const size_t slash = ent.path.rfind('/');
    const std::string_view base =
        (slash == std::string::npos)
            ? std::string_view(ent.path)
            : std::string_view(ent.path.data() + slash + 1, ent.path.size() - slash - 1);
    const size_t copy_len = std::min<size_t>(base.size(), 255);
    mem.write_bytes(dir_vaddr + 0x58u, base.data(), copy_len);
    mem.write8(dir_vaddr + 0x58u + static_cast<uint32_t>(copy_len), 0);

    ctx.gpr[2] = 1u;
}

void hle_sceIoDclose(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry*     d = get_fd(fd);
    if (!d || !d->is_dir) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    *d = IoFdEntry{};
    ctx.gpr[2] = 0u;
}

void hle_sceIoMkdir(CpuContext& ctx, GuestMemory& mem) {
    const std::string     raw = mem.read_cstr(ctx.gpr[4]);
    std::filesystem::path host_path;
    if (!is_ms0_path(raw, host_path)) {
        ctx.gpr[2] = SCE_ERROR_ACCESS_DENIED;
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(host_path, ec);
    ctx.gpr[2] = ec ? SCE_ERROR_ACCESS_DENIED : 0u;
}

void hle_sceIoRmdir(CpuContext& ctx, GuestMemory& mem) {
    const std::string     raw = mem.read_cstr(ctx.gpr[4]);
    std::filesystem::path host_path;
    if (!is_ms0_path(raw, host_path)) {
        ctx.gpr[2] = SCE_ERROR_ACCESS_DENIED;
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(host_path, ec)) {
        ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
        return;
    }
    std::filesystem::remove(host_path, ec);
    ctx.gpr[2] = ec ? SCE_ERROR_ACCESS_DENIED : 0u;
}

void hle_sceIoRemove(CpuContext& ctx, GuestMemory& mem) {
    const std::string     raw = mem.read_cstr(ctx.gpr[4]);
    std::filesystem::path host_path;
    if (!is_ms0_path(raw, host_path)) {
        ctx.gpr[2] = SCE_ERROR_ACCESS_DENIED;
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(host_path, ec)) {
        ctx.gpr[2] = SCE_ERROR_FILE_NOT_FOUND;
        return;
    }
    std::filesystem::remove(host_path, ec);
    ctx.gpr[2] = ec ? SCE_ERROR_ACCESS_DENIED : 0u;
}

void hle_sceIoRename(CpuContext& ctx, GuestMemory& mem) {
    const std::string     old_raw = mem.read_cstr(ctx.gpr[4]);
    const std::string     new_raw = mem.read_cstr(ctx.gpr[5]);
    std::filesystem::path old_host;
    std::filesystem::path new_host;
    if (!is_ms0_path(old_raw, old_host) || !is_ms0_path(new_raw, new_host)) {
        ctx.gpr[2] = SCE_ERROR_ACCESS_DENIED;
        return;
    }
    std::error_code ec;
    std::filesystem::rename(old_host, new_host, ec);
    ctx.gpr[2] = ec ? SCE_ERROR_FILE_NOT_FOUND : 0u;
}

void hle_sceIoChstat(CpuContext& ctx, GuestMemory& mem) {
    const std::string     raw = mem.read_cstr(ctx.gpr[4]);
    std::filesystem::path host_path;
    if (!is_ms0_path(raw, host_path)) {
        ctx.gpr[2] = SCE_ERROR_ACCESS_DENIED;
        return;
    }
    std::error_code ec;
    ctx.gpr[2] = std::filesystem::exists(host_path, ec) ? 0u : SCE_ERROR_FILE_NOT_FOUND;
}

// --- Async I/O handlers ---

void hle_sceIoOpenAsync(CpuContext& ctx, GuestMemory& mem) {
    const std::string raw   = mem.read_cstr(ctx.gpr[4]);
    const int32_t     flags = static_cast<int32_t>(ctx.gpr[5]);
    widen_text_pool(mem);
    const int32_t     res   = do_open_file(raw, flags);
    if (res >= 3) {
        g_fds[res].async_res     = res;
        g_fds[res].has_async_res = true;
    }
    ctx.gpr[2] = static_cast<uint32_t>(res);
}

void hle_sceIoCloseAsync(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry*     f = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    f->async_res     = 0;
    f->has_async_res = true;
    f->pending_close = true;
    ctx.gpr[2]       = 0u;
}

void hle_sceIoReadAsync(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  fd   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t buf  = ctx.gpr[5];
    const uint32_t size = ctx.gpr[6];
    IoFdEntry*     f    = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    f->async_res     = do_read_file(*f, mem, buf, size);
    f->has_async_res = true;
    ctx.gpr[2]       = 0u;
}

void hle_sceIoWriteAsync(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  fd   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t buf  = ctx.gpr[5];
    const uint32_t size = ctx.gpr[6];
    const int32_t  res  = do_write_fd(fd, mem, buf, size);
    if (fd >= 3 && fd < MAX_FDS && g_fds[fd].in_use) {
        g_fds[fd].async_res     = res;
        g_fds[fd].has_async_res = true;
    }
    ctx.gpr[2] = (res < 0 && (fd < 0 || fd >= 3)) ? static_cast<uint32_t>(res) : 0u;
}

void hle_sceIoLseekAsync(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t fd = static_cast<int32_t>(ctx.gpr[4]);
    IoFdEntry*     f = get_fd(fd);
    if (!f) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    const int64_t offset = get_s64_a2_a3(ctx);
    const int     whence = static_cast<int>(ctx.gpr[8]);
    f->async_res         = do_lseek(*f, offset, whence);
    f->has_async_res     = true;
    ctx.gpr[2]           = 0u;
}

void finish_async_query(CpuContext& ctx, GuestMemory& mem, int32_t fd, uint32_t res_vaddr) {
    if (fd < 3 || fd >= MAX_FDS || !g_fds[fd].in_use) {
        ctx.gpr[2] = SCE_ERROR_BAD_FD;
        return;
    }
    IoFdEntry& f = g_fds[fd];
    if (res_vaddr != 0 && mem.is_valid(res_vaddr, 8)) {
        mem.write64(res_vaddr, static_cast<uint64_t>(f.async_res));
    }
    f.has_async_res = false;
    if (f.pending_close) {
        close_fd_entry(f);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceIoWaitAsync(CpuContext& ctx, GuestMemory& mem) {
    finish_async_query(ctx, mem, static_cast<int32_t>(ctx.gpr[4]), ctx.gpr[5]);
    if (ctx.gpr[2] == 0u) {
        kernel_advance_time(250ull);
        if (kernel_vblank_pending()) {
            kernel_yield();
        }
    }
}

void hle_sceIoWaitAsyncCB(CpuContext& ctx, GuestMemory& mem) {
    {
        CpuContext cb_ctx = ctx;
        NidTable::global().dispatch(0x349d6d6cu, "ThreadManForUser", "sceKernelCheckCallback", cb_ctx, mem);
        if (cb_ctx.halted) ctx.halted = true;
    }
    finish_async_query(ctx, mem, static_cast<int32_t>(ctx.gpr[4]), ctx.gpr[5]);
    if (ctx.gpr[2] == 0u) {
        kernel_advance_time(250ull);
        if (kernel_vblank_pending()) {
            kernel_yield();
        }
    }
}

void hle_sceIoPollAsync(CpuContext& ctx, GuestMemory& mem) {
    finish_async_query(ctx, mem, static_cast<int32_t>(ctx.gpr[4]), ctx.gpr[5]);
}

void hle_sceIoGetAsyncStat(CpuContext& ctx, GuestMemory& mem) {
    // a0=fd, a1=poll, a2=res_vaddr
    finish_async_query(ctx, mem, static_cast<int32_t>(ctx.gpr[4]), ctx.gpr[6]);
}

void hle_sceIoChangeAsyncPriority(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

// --- StdioForUser handlers ---

void hle_sceKernelStdin(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

void hle_sceKernelStdout(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1u;
}

void hle_sceKernelStderr(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 2u;
}

// --- sceUmdUser handlers ---

void hle_sceUmdCheckMedium(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1u;
}

int32_t g_umd_cbid      = -1;
bool    g_umd_activated = false;

void notify_umd_callback(CpuContext& ctx, GuestMemory& mem) {
    if (g_umd_cbid < 0) return;
    CpuContext cb_ctx = ctx;
    cb_ctx.gpr[4] = static_cast<uint32_t>(g_umd_cbid);
    cb_ctx.gpr[5] = PSP_UMD_PRESENT | PSP_UMD_READY | PSP_UMD_READABLE;
    NidTable::global().dispatch(0xc11ba8c4u, "ThreadManForUser", "sceKernelNotifyCallback", cb_ctx, mem);
}

void hle_sceUmdActivate(CpuContext& ctx, GuestMemory& mem) {
    g_umd_activated = true;
    notify_umd_callback(ctx, mem);
    ctx.gpr[2] = 0u;
}

void hle_sceUmdDeactivate(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_umd_activated = false;
    ctx.gpr[2] = 0u;
}

void hle_sceUmdWaitDriveStatCB(CpuContext& ctx, GuestMemory& mem) {
    CpuContext cb_ctx = ctx;
    NidTable::global().dispatch(0x349d6d6cu, "ThreadManForUser", "sceKernelCheckCallback", cb_ctx, mem);
    if (cb_ctx.halted) ctx.halted = true;
    ctx.gpr[2] = 0u;
}

void hle_sceUmdRegisterUMDCallBack(CpuContext& ctx, GuestMemory& mem) {
    g_umd_cbid = static_cast<int32_t>(ctx.gpr[4]);
    if (g_umd_activated) {
        notify_umd_callback(ctx, mem);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceUmdUnRegisterUMDCallBack(CpuContext& ctx, GuestMemory& /*mem*/) {
    if (static_cast<int32_t>(ctx.gpr[4]) == g_umd_cbid) {
        g_umd_cbid = -1;
    }
    ctx.gpr[2] = 0u;
}

void hle_sceUmdGetDriveStat(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = PSP_UMD_PRESENT | PSP_UMD_READY | PSP_UMD_READABLE; // 0x32
}

void hle_return_zero(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

} // namespace

const std::filesystem::path* find_mod_file(std::string_view disc_path) {
    [[maybe_unused]] static const bool s_scanned = scan_mods();
    if (g_mod_files.empty()) return nullptr;
    const auto it = g_mod_files.find(mod_key(disc_path));
    return it == g_mod_files.end() ? nullptr : &it->second;
}

void set_ms0_root(const std::filesystem::path& root) {
    g_ms0_root = root;
    ensure_ms0_dirs(g_ms0_root);
}

const std::filesystem::path& get_ms0_root() {
    if (g_ms0_root.empty()) {
        std::error_code ec;
        g_ms0_root = std::filesystem::current_path(ec) / "ms0";
    }
    ensure_ms0_dirs(g_ms0_root);
    return g_ms0_root;
}

void set_disc_open_listener(std::function<void(std::string_view)> listener) {
    g_disc_open_listener = std::move(listener);
}

void init_io_hle(IsoReader* iso) {
    g_iso = iso;
    for (auto& entry : g_fds) {
        close_fd_entry(entry);
    }
    // Reserve fd 0/1/2 for stdin/stdout/stderr.
    g_fds[0].in_use = true;
    g_fds[1].in_use = true;
    g_fds[2].in_use = true;
    (void)get_ms0_root();
}

void register_io_hle() {
    auto& tbl = NidTable::global();

    // IoFileMgrForUser
    tbl.register_handler(0x109f50bcu, "IoFileMgrForUser", "sceIoOpen", hle_sceIoOpen);
    tbl.register_handler(0x810c4bc3u, "IoFileMgrForUser", "sceIoClose", hle_sceIoClose);
    tbl.register_handler(0x6a638d83u, "IoFileMgrForUser", "sceIoRead", hle_sceIoRead);
    tbl.register_handler(0x42ec03acu, "IoFileMgrForUser", "sceIoWrite", hle_sceIoWrite);
    tbl.register_handler(0x27eb27b8u, "IoFileMgrForUser", "sceIoLseek", hle_sceIoLseek);
    tbl.register_handler(0x68963324u, "IoFileMgrForUser", "sceIoLseek32", hle_sceIoLseek32);
    tbl.register_handler(0xace946e8u, "IoFileMgrForUser", "sceIoGetstat", hle_sceIoGetstat);
    tbl.register_handler(0x54f5fb11u, "IoFileMgrForUser", "sceIoDevctl", hle_sceIoDevctl);
    tbl.register_handler(0xb29ddf9cu, "IoFileMgrForUser", "sceIoDopen", hle_sceIoDopen);
    tbl.register_handler(0xe3eb004cu, "IoFileMgrForUser", "sceIoDread", hle_sceIoDread);
    tbl.register_handler(0xeb092469u, "IoFileMgrForUser", "sceIoDclose", hle_sceIoDclose);
    tbl.register_handler(0x06a70004u, "IoFileMgrForUser", "sceIoMkdir", hle_sceIoMkdir);
    tbl.register_handler(0x1117c65fu, "IoFileMgrForUser", "sceIoRmdir", hle_sceIoRmdir);
    tbl.register_handler(0xf27a9c51u, "IoFileMgrForUser", "sceIoRemove", hle_sceIoRemove);
    tbl.register_handler(0x779103a0u, "IoFileMgrForUser", "sceIoRename", hle_sceIoRename);
    tbl.register_handler(0xb8a740f4u, "IoFileMgrForUser", "sceIoChstat", hle_sceIoChstat);

    // IoFileMgrForUser (Async)
    tbl.register_handler(0x89aa9906u, "IoFileMgrForUser", "sceIoOpenAsync", hle_sceIoOpenAsync);
    tbl.register_handler(0xff5940b6u, "IoFileMgrForUser", "sceIoCloseAsync", hle_sceIoCloseAsync);
    tbl.register_handler(0xa0b5a7c2u, "IoFileMgrForUser", "sceIoReadAsync", hle_sceIoReadAsync);
    tbl.register_handler(0x0facab19u, "IoFileMgrForUser", "sceIoWriteAsync", hle_sceIoWriteAsync);
    tbl.register_handler(0x71b19e77u, "IoFileMgrForUser", "sceIoLseekAsync", hle_sceIoLseekAsync);
    tbl.register_handler(0xe23eec33u, "IoFileMgrForUser", "sceIoWaitAsync", hle_sceIoWaitAsync);
    tbl.register_handler(0x35dbd746u, "IoFileMgrForUser", "sceIoWaitAsyncCB", hle_sceIoWaitAsyncCB);
    tbl.register_handler(0x3251ea56u, "IoFileMgrForUser", "sceIoPollAsync", hle_sceIoPollAsync);
    tbl.register_handler(0x08bd7374u, "IoFileMgrForUser", "sceIoGetAsyncStat", hle_sceIoGetAsyncStat);
    tbl.register_handler(0xb293727fu, "IoFileMgrForUser", "sceIoChangeAsyncPriority", hle_sceIoChangeAsyncPriority);

    // StdioForUser
    tbl.register_handler(0x172d316eu, "StdioForUser", "sceKernelStdin", hle_sceKernelStdin);
    tbl.register_handler(0xa6bab2e9u, "StdioForUser", "sceKernelStdout", hle_sceKernelStdout);
    tbl.register_handler(0xf78ba90au, "StdioForUser", "sceKernelStderr", hle_sceKernelStderr);

    // sceUmdUser
    tbl.register_handler(0x46ebb729u, "sceUmdUser", "sceUmdCheckMedium", hle_sceUmdCheckMedium);
    tbl.register_handler(0xc6183d47u, "sceUmdUser", "sceUmdActivate", hle_sceUmdActivate);
    tbl.register_handler(0xe83742bau, "sceUmdUser", "sceUmdDeactivate", hle_sceUmdDeactivate);
    tbl.register_handler(0x8ef08fceu, "sceUmdUser", "sceUmdWaitDriveStat", hle_return_zero);
    tbl.register_handler(0x56202973u, "sceUmdUser", "sceUmdWaitDriveStatWithTimer", hle_return_zero);
    tbl.register_handler(0x4a9e5e29u, "sceUmdUser", "sceUmdWaitDriveStatCB", hle_sceUmdWaitDriveStatCB);
    tbl.register_handler(0x6b4a146cu, "sceUmdUser", "sceUmdGetDriveStat", hle_sceUmdGetDriveStat);
    tbl.register_handler(0xaee7404du, "sceUmdUser", "sceUmdRegisterUMDCallBack", hle_sceUmdRegisterUMDCallBack);
    tbl.register_handler(0xbd2bde07u, "sceUmdUser", "sceUmdUnRegisterUMDCallBack", hle_sceUmdUnRegisterUMDCallBack);
}

} // namespace psp_hle
