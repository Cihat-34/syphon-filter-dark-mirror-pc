#include "mpeg_hle.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <vector>

#include "avc_decoder.hpp"
#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/recomp_abi.hpp"

namespace psp_hle {
namespace {

constexpr uint32_t kErrorNoData    = 0x80618001u;
constexpr uint32_t kPacketSize     = 2048u;
constexpr uint32_t kAtracEsSize    = 2112u;
constexpr uint32_t kAtracOutSize   = 8192u;  // 2048 stereo samples
constexpr uint64_t kAudioFrameTicks = 4180u; // 2048 samples at 44100 Hz in 90 kHz ticks
constexpr uint64_t kVideoFrameTicks = 3003u; // 29.97 Hz

/// One elementary stream, cut out of the packets the game has read so far.
struct Stream {
    struct Mark {
        uint64_t offset;  // stream position of the first byte that came from this packet
        uint64_t packet;
        uint64_t pts;     // 0 = none
    };
    std::vector<uint8_t> data;       // unread bytes start at `head`
    size_t               head = 0;
    uint64_t             base = 0;   // stream position of data[0]
    std::deque<Mark>     marks;
    uint64_t             next_pts = 0;
    bool                 registered = false;
    std::vector<uint8_t> unit;       // unit handed out by GetAu, waiting for its decode call

    [[nodiscard]] uint64_t position() const { return base + head; }
    [[nodiscard]] size_t   size() const { return data.size() - head; }
    [[nodiscard]] const uint8_t* bytes() const { return data.data() + head; }

    void append(const uint8_t* src, size_t n, uint64_t packet, uint64_t pts) {
        marks.push_back({base + data.size(), packet, pts});
        data.insert(data.end(), src, src + n);
    }

    /// Moves the next `n` bytes to `unit` and returns their time stamp.
    uint64_t take(size_t n, uint64_t ticks) {
        uint64_t       pts = next_pts;
        const uint64_t end = position() + n;
        // The first unit that starts in a packet with a time stamp gets it.
        for (Mark& m : marks) {
            if (m.offset > position()) break;
            if (m.pts != 0u) {
                pts   = m.pts;
                m.pts = 0u;
            }
        }
        unit.assign(bytes(), bytes() + n);
        head += n;
        while (marks.size() > 1 && marks[1].offset <= end) marks.pop_front();
        if (head > 1u << 20) {
            data.erase(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(head));
            base += head;
            head = 0;
        }
        next_pts = pts + ticks;
        return pts;
    }

    void clear() {
        const bool keep = registered;
        *this           = Stream{};
        registered      = keep;
    }
};

struct Movie {
    // Ring buffer of the game
    int32_t  total_packets = 0;
    uint32_t data_addr = 0, cb_addr = 0, cb_arg = 0;
    // Demultiplexer
    uint64_t stream_packets = 0;  // length of the movie, 0 = unknown
    uint64_t fed_packets    = 0;
    Stream   video, audio;
    size_t   video_scan = 0;      // bytes after video.head already searched for the next unit
    avc::Decoder                       decoder;
    std::unique_ptr<MovieAudioDecoder> audio_decoder;
    int                                audio_frame_bytes = 0;
    // Where the game had the last pictures written
    std::array<uint32_t, 8> pictures{};
    size_t                  next_picture   = 0;
    uint32_t                picture_stride = 0;

    [[nodiscard]] bool ended() const { return stream_packets != 0u && fed_packets >= stream_packets; }

    /// Packets that still hold data one of the streams needs.
    [[nodiscard]] int32_t used_packets() const {
        uint64_t oldest = fed_packets;
        for (const Stream* s : {&video, &audio}) {
            if (s->registered && s->size() != 0u && !s->marks.empty()) oldest = std::min(oldest, s->marks.front().packet);
        }
        return static_cast<int32_t>(std::min<uint64_t>(fed_packets - oldest, static_cast<uint64_t>(total_packets)));
    }

    void feed(const uint8_t* p) {
        const uint64_t packet = fed_packets++;
        size_t         o = 0;
        while (o + 6u <= kPacketSize) {
            if (p[o] != 0u || p[o + 1] != 0u || p[o + 2] != 1u) return;
            const uint8_t id = p[o + 3];
            if (id == 0xB9u) return;
            if (id == 0xBAu) {
                if (o + 14u > kPacketSize) return;
                o += 14u + (p[o + 13] & 7u);
                continue;
            }
            const size_t end = o + 6u + ((static_cast<size_t>(p[o + 4]) << 8) | p[o + 5]);
            if (end > kPacketSize) return;
            if (id == 0xE0u || id == 0xBDu) {
                size_t   body = o + 9u + p[o + 8];
                uint64_t pts  = 0;
                if ((p[o + 7] & 0x80u) != 0u) {
                    const uint8_t* t = p + o + 9;
                    pts = (static_cast<uint64_t>((t[0] >> 1) & 7u) << 30) | (static_cast<uint64_t>(t[1]) << 22) |
                          (static_cast<uint64_t>(t[2] >> 1) << 15) | (static_cast<uint64_t>(t[3]) << 7) | (t[4] >> 1);
                }
                if (id == 0xBDu) body += 4u;  // sub-stream number and pointer to the first frame
                if (body < end) (id == 0xE0u ? video : audio).append(p + body, end - body, packet, pts);
            }
            o = end;
        }
    }

    /// Next picture: everything up to the following access unit delimiter.
    bool next_video(uint64_t& pts) {
        const uint8_t* d = video.bytes();
        const size_t   n = video.size();
        for (size_t i = std::max<size_t>(video_scan, 4u); i + 3u < n; ++i) {
            if (d[i] == 0u && d[i + 1] == 0u && d[i + 2] == 1u && (d[i + 3] & 31u) == 9u) {
                video_scan = 0;
                pts        = video.take(d[i - 1] == 0u ? i - 1u : i, kVideoFrameTicks);
                return true;
            }
        }
        if (ended() && n > 4u) {
            video_scan = 0;
            pts        = video.take(n, kVideoFrameTicks);
            return true;
        }
        video_scan = n > 3u ? n - 3u : 0u;
        return false;
    }

    /// Next sound frame: 8 bytes header (0F D0, format, size) and the Atrac3+ data.
    bool next_audio(uint64_t& pts) {
        while (audio.size() >= 8u) {
            const uint8_t* d = audio.bytes();
            if (d[0] == 0x0Fu && d[1] == 0xD0u) {
                const size_t frame = ((static_cast<size_t>(d[2] & 3u) << 8) | d[3]) * 8u + 16u;
                if (audio.size() < frame) break;
                pts = audio.take(frame, kAudioFrameTicks);
                return true;
            }
            size_t skip = 1;
            while (skip + 1u < audio.size() && !(d[skip] == 0x0Fu && d[skip + 1] == 0xD0u)) ++skip;
            (void)audio.take(skip, 0u);
        }
        if (ended()) (void)audio.take(audio.size(), 0u);  // padding behind the last frame
        return false;
    }

    void flush() {
        video.clear();
        audio.clear();
        video_scan = 0;
    }
};

std::unique_ptr<Movie> g_movie;

Movie& movie() {
    if (!g_movie) g_movie = std::make_unique<Movie>();
    return *g_movie;
}

void notify_active(bool active) {
    if (auto& gfx = psp_gfx::get_gfx_backend(); gfx.is_initialized()) gfx.notify_mpeg_video_active(active);
}

void remove(CpuContext& ctx, GuestMemory& /*mem*/) {
    movie().pictures.fill(0u);
    notify_active(false);
    ctx.gpr[2] = 0u;
}

void ok(CpuContext& ctx, GuestMemory& /*mem*/) { ctx.gpr[2] = 0u; }

void query_mem_size(CpuContext& ctx, GuestMemory& /*mem*/) { ctx.gpr[2] = 0x10000u; }

void ringbuffer_query_mem_size(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t packets = static_cast<int32_t>(ctx.gpr[4]);
    ctx.gpr[2] = packets > 0 ? static_cast<uint32_t>(packets) * (kPacketSize + 104u) : 0u;
}

void ringbuffer_construct(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t packets = static_cast<int32_t>(ctx.gpr[5]);
    g_movie = std::make_unique<Movie>();
    g_movie->total_packets = packets > 0 ? packets : 64;
    g_movie->data_addr     = ctx.gpr[6];
    g_movie->cb_addr       = ctx.gpr[8];
    g_movie->cb_arg        = ctx.gpr[9];
    ctx.gpr[2] = 0u;
}

void ringbuffer_destruct(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_movie.reset();
    notify_active(false);
    ctx.gpr[2] = 0u;
}

void ringbuffer_available_size(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t available = movie().total_packets - movie().used_packets();
    ctx.gpr[2] = static_cast<uint32_t>(available);
    // The player spins on this call until the next vblank while the buffer is full. Guest time only passes in
    // calls that take time, so let some pass here; it also keeps the host CPU idle meanwhile.
    if (available <= 0) kernel_delay_thread(500u);
}

void ringbuffer_put(CpuContext& ctx, GuestMemory& mem) {
    int32_t put = std::min({static_cast<int32_t>(ctx.gpr[5]), static_cast<int32_t>(ctx.gpr[6]),
                            movie().total_packets - movie().used_packets()});
    if (put <= 0 || movie().cb_addr == 0u) {
        ctx.gpr[2] = 0u;
        return;
    }
    // The callback reads the file and may let other threads run. The packets are copied out right after it, so it
    // can always write to the start of the buffer.
    const CpuContext saved = ctx;
    const uint32_t   data  = movie().data_addr;
    ctx.gpr[29] = saved.gpr[29] - 32u;
    ctx.gpr[4]  = data;
    ctx.gpr[5]  = static_cast<uint32_t>(put);
    ctx.gpr[6]  = movie().cb_arg;
    ctx.gpr[31] = 0u;
    dispatch_indirect(movie().cb_addr, ctx, mem);
    const int32_t got    = static_cast<int32_t>(ctx.gpr[2]);
    const bool    halted = ctx.halted;
    ctx        = saved;
    ctx.halted = halted;
    if (got > 0 && g_movie) {
        const int32_t n = std::min(put, got);
        if (mem.is_valid(data, static_cast<uint32_t>(n) * kPacketSize)) {
            for (int32_t i = 0; i < n; ++i) g_movie->feed(mem.ptr(data + static_cast<uint32_t>(i) * kPacketSize));
        }
    }
    ctx.gpr[2] = static_cast<uint32_t>(got > 0 ? std::min(put, got) : got);
}

void write_au_time(GuestMemory& mem, uint32_t au, uint64_t pts, size_t size) {
    if (au == 0u || !mem.is_valid(au, 24u)) return;
    mem.write32(au + 0x00u, static_cast<uint32_t>(pts >> 32));
    mem.write32(au + 0x04u, static_cast<uint32_t>(pts));
    mem.write32(au + 0x08u, static_cast<uint32_t>(pts >> 32));
    mem.write32(au + 0x0Cu, static_cast<uint32_t>(pts));
    mem.write32(au + 0x14u, static_cast<uint32_t>(size));
}

void get_avc_au(CpuContext& ctx, GuestMemory& mem) {
    uint64_t pts = 0;
    notify_active(true);
    if (!movie().next_video(pts)) {
        ctx.gpr[2] = kErrorNoData;
        return;
    }
    write_au_time(mem, ctx.gpr[6], pts, movie().video.unit.size());
    ctx.gpr[2] = 0u;
}

void get_atrac_au(CpuContext& ctx, GuestMemory& mem) {
    uint64_t pts = 0;
    if (!movie().next_audio(pts)) {
        ctx.gpr[2] = kErrorNoData;
        return;
    }
    write_au_time(mem, ctx.gpr[6], pts, movie().audio.unit.size());
    ctx.gpr[2] = 0u;
}

void avc_decode(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t stride = ctx.gpr[6], buffer_ptr = ctx.gpr[7], pictures_ptr = ctx.gpr[8];
    Movie&         m = movie();
    notify_active(true);
    if (!m.video.unit.empty()) {
        (void)m.decoder.decode(m.video.unit.data(), m.video.unit.size());
        m.video.unit.clear();
    }
    // A damaged picture repeats the one before it, so that the player's queue stays in step.
    const uint32_t buffer = (buffer_ptr != 0u && mem.is_valid(buffer_ptr, 4u)) ? mem.read32(buffer_ptr) : 0u;
    const uint32_t height = static_cast<uint32_t>(std::min(m.decoder.height(), 272));
    if (buffer != 0u && height != 0u && stride != 0u && stride <= 1024u && mem.is_valid(buffer, stride * height * 4u)) {
        m.decoder.write_rgba(mem.ptr(buffer), static_cast<int>(stride), static_cast<int>(height));
        m.picture_stride = stride;
        if (std::find(m.pictures.begin(), m.pictures.end(), buffer) == m.pictures.end()) {
            m.pictures[m.next_picture++ % m.pictures.size()] = buffer;
        }
    }
    if (pictures_ptr != 0u && mem.is_valid(pictures_ptr, 4u)) mem.write32(pictures_ptr, 1u);
    ctx.gpr[2] = 0u;
}

void avc_decode_stop(CpuContext& ctx, GuestMemory& mem) {
    // No picture is held back, so there is nothing left to hand out.
    if (const uint32_t p = ctx.gpr[7]; p != 0u && mem.is_valid(p, 4u)) mem.write32(p, 0u);
    ctx.gpr[2] = 0u;
}

void atrac_decode(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t buffer = ctx.gpr[6];
    Movie&         m = movie();
    ctx.gpr[2] = 0u;
    if (buffer == 0u || !mem.is_valid(buffer, kAtracOutSize)) return;
    auto* out = mem.ptr(buffer);
    std::memset(out, 0, kAtracOutSize);
    const std::vector<uint8_t>& unit = m.audio.unit;
    if (unit.size() <= 8u) return;
    const int bytes = static_cast<int>(unit.size()) - 8;
    if (!m.audio_decoder || m.audio_frame_bytes != bytes) {
        m.audio_decoder     = make_movie_audio_decoder((unit[2] >> 2) & 7, bytes);
        m.audio_frame_bytes = bytes;
    }
    if (m.audio_decoder) {
        int16_t pcm[4096] = {};
        if (m.audio_decoder->decode(unit.data() + 8, bytes, pcm)) std::memcpy(out, pcm, sizeof(pcm));
    }
    m.audio.unit.clear();
}

void create(CpuContext& ctx, GuestMemory& mem) {
    if (const uint32_t handle = ctx.gpr[4]; handle != 0u && mem.is_valid(handle, 4u)) {
        mem.write32(handle, ctx.gpr[5] != 0u ? ctx.gpr[5] : 0x08000001u);
    }
    ctx.gpr[2] = 0u;
}

uint32_t read_psmf_word(const GuestMemory& mem, uint32_t header, uint32_t offset) {
    if (header == 0u || !mem.is_valid(header, 16u) || mem.read32(header) != 0x464D5350u) return 0u;  // "PSMF"
    const uint32_t a = header + offset;
    return (static_cast<uint32_t>(mem.read8(a)) << 24) | (static_cast<uint32_t>(mem.read8(a + 1u)) << 16) |
           (static_cast<uint32_t>(mem.read8(a + 2u)) << 8) | mem.read8(a + 3u);
}

void query_stream_offset(CpuContext& ctx, GuestMemory& mem) {
    if (const uint32_t out = ctx.gpr[6]; out != 0u && mem.is_valid(out, 4u)) mem.write32(out, read_psmf_word(mem, ctx.gpr[5], 8u));
    ctx.gpr[2] = 0u;
}

void query_stream_size(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t size = read_psmf_word(mem, ctx.gpr[4], 12u);
    movie().stream_packets = size / kPacketSize;
    if (const uint32_t out = ctx.gpr[5]; out != 0u && mem.is_valid(out, 4u)) mem.write32(out, size);
    ctx.gpr[2] = 0u;
}

void regist_stream(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t type = ctx.gpr[5];
    if (type == 0u) movie().video.registered = true;
    if (type == 1u) movie().audio.registered = true;
    ctx.gpr[2] = 0x08000010u + (type & 0xFFu) * 4u;
}

void malloc_avc_es_buf(CpuContext& ctx, GuestMemory& /*mem*/) { ctx.gpr[2] = 0x08000100u; }

void query_atrac_es_size(CpuContext& ctx, GuestMemory& mem) {
    if (const uint32_t p = ctx.gpr[5]; p != 0u && mem.is_valid(p, 4u)) mem.write32(p, kAtracEsSize);
    if (const uint32_t p = ctx.gpr[6]; p != 0u && mem.is_valid(p, 4u)) mem.write32(p, kAtracOutSize);
    ctx.gpr[2] = 0u;
}

void init_au(CpuContext& ctx, GuestMemory& mem) {
    if (const uint32_t au = ctx.gpr[6]; au != 0u && mem.is_valid(au, 24u)) {
        write_au_time(mem, au, 0u, 0u);
        mem.write32(au + 0x10u, ctx.gpr[5]);
    }
    ctx.gpr[2] = 0u;
}

void flush_all_stream(CpuContext& ctx, GuestMemory& /*mem*/) {
    movie().flush();
    ctx.gpr[2] = 0u;
}

}  // namespace

void mpeg_reset() { g_movie.reset(); }

void mpeg_notice_copy(GuestMemory& mem, uint32_t dst, uint32_t src, uint32_t size) {
    if (!g_movie || (dst & 0x1F800000u) != 0x04000000u) return;
    const Movie& m = *g_movie;
    if (m.decoder.width() != 480 || m.decoder.height() != 272 || size < m.picture_stride * 272u * 4u) return;
    if (std::find(m.pictures.begin(), m.pictures.end(), src) == m.pictures.end()) return;
    if (auto& gfx = psp_gfx::get_gfx_backend(); gfx.is_initialized()) {
        gfx.ge_draw_picture(reinterpret_cast<const uint32_t*>(mem.ptr(src)), m.picture_stride);
    }
}

void mpeg_register(NidTable& nids) {
    nids.register_handler(0x682a619bu, "sceMpeg", "sceMpegInit", ok);
    nids.register_handler(0x874624d6u, "sceMpeg", "sceMpegFinish", ok);
    nids.register_handler(0xd8c5f121u, "sceMpeg", "sceMpegCreate", create);
    nids.register_handler(0x606a4649u, "sceMpeg", "sceMpegDelete", remove);
    nids.register_handler(0xc132e22fu, "sceMpeg", "sceMpegQueryMemSize", query_mem_size);
    nids.register_handler(0x21ff80e4u, "sceMpeg", "sceMpegQueryStreamOffset", query_stream_offset);
    nids.register_handler(0x611e9e11u, "sceMpeg", "sceMpegQueryStreamSize", query_stream_size);
    nids.register_handler(0x42560f23u, "sceMpeg", "sceMpegRegistStream", regist_stream);
    nids.register_handler(0x591a4aa2u, "sceMpeg", "sceMpegUnRegistStream", ok);
    nids.register_handler(0xa780cf7eu, "sceMpeg", "sceMpegMallocAvcEsBuf", malloc_avc_es_buf);
    nids.register_handler(0xceb870b1u, "sceMpeg", "sceMpegFreeAvcEsBuf", ok);
    nids.register_handler(0xf8dcb679u, "sceMpeg", "sceMpegQueryAtracEsSize", query_atrac_es_size);
    nids.register_handler(0x167afd9eu, "sceMpeg", "sceMpegInitAu", init_au);
    nids.register_handler(0x707b7629u, "sceMpeg", "sceMpegFlushAllStream", flush_all_stream);
    nids.register_handler(0xd7a29f46u, "sceMpeg", "sceMpegRingbufferQueryMemSize", ringbuffer_query_mem_size);
    nids.register_handler(0x37295ed8u, "sceMpeg", "sceMpegRingbufferConstruct", ringbuffer_construct);
    nids.register_handler(0x13407f13u, "sceMpeg", "sceMpegRingbufferDestruct", ringbuffer_destruct);
    nids.register_handler(0xb5f6dc87u, "sceMpeg", "sceMpegRingbufferAvailableSize", ringbuffer_available_size);
    nids.register_handler(0xb240a59eu, "sceMpeg", "sceMpegRingbufferPut", ringbuffer_put);
    nids.register_handler(0xfe246728u, "sceMpeg", "sceMpegGetAvcAu", get_avc_au);
    nids.register_handler(0xe1ce83a7u, "sceMpeg", "sceMpegGetAtracAu", get_atrac_au);
    nids.register_handler(0x0e3c2e9du, "sceMpeg", "sceMpegAvcDecode", avc_decode);
    nids.register_handler(0x740fccd1u, "sceMpeg", "sceMpegAvcDecodeStop", avc_decode_stop);
    nids.register_handler(0x800c44dfu, "sceMpeg", "sceMpegAtracDecode", atrac_decode);
}

}  // namespace psp_hle
