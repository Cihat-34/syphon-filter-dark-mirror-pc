#include "psp_hle/audio_hle.hpp"

#include "mpeg_hle.hpp"

#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/recomp_abi.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace psp_hle {

namespace {

constexpr int32_t  MAX_AUDIO_CHANNELS             = 8;
constexpr int32_t  SRC_CHANNEL_IDX                = MAX_AUDIO_CHANNELS;
constexpr int32_t  TOTAL_MIX_CHANNELS             = MAX_AUDIO_CHANNELS + 1;
constexpr int32_t  MAX_ATRAC_IDS                  = 6;
constexpr uint32_t MAX_SAS_VOICES                 = 32u;
constexpr uint32_t SAMPLE_RATE_HZ                 = 44100u;
constexpr int32_t  AUDIO_FORMAT_STEREO            = 0;
constexpr int32_t  AUDIO_FORMAT_MONO              = 0x10;
constexpr uint32_t CHANNEL_FIFO_FRAMES            = 16384u; // ~371 ms per channel at 44.1 kHz
constexpr uint32_t CHANNEL_FIFO_MASK              = CHANNEL_FIFO_FRAMES - 1u;
constexpr uint32_t PREBUFFER_FRAMES               = 1536u;  // ~34.8 ms initial SDL cushion
constexpr uint32_t UNDERRUN_FADE_FRAMES           = 128u;   // ~2.9 ms smooth fade-out
constexpr uint32_t RESUME_BLEND_FRAMES            = 64u;    // ~1.45 ms resume cross-blend after underrun
constexpr uint32_t MIX_CHUNK_FRAMES               = 1024u;

constexpr uint32_t SCE_AUDIO_ERROR_OUTPUT_BUSY    = 0x80260002u;
constexpr uint32_t SCE_AUDIO_ERROR_INVALID_CH     = 0x80260003u;
constexpr uint32_t SCE_AUDIO_ERROR_NOT_RESERVED   = 0x80260004u;
constexpr uint32_t SCE_AUDIO_ERROR_NO_AVAIL_CH    = 0x80260005u;
constexpr uint32_t SCE_AUDIO_ERROR_INVALID_SIZE   = 0x80260006u;
constexpr uint32_t SCE_AUDIO_ERROR_INVALID_FORMAT = 0x80260009u;

constexpr uint32_t SCE_ATRAC_ERROR_NO_ATRACID             = 0x80630001u;
constexpr uint32_t SCE_ATRAC_ERROR_BAD_ATRACID            = 0x80630003u;
constexpr uint32_t SCE_ATRAC_ERROR_SECOND_BUFFER_NOT_NEEDED = 0x80630022u;
constexpr uint32_t SCE_ATRAC_ERROR_BUFFER_EMPTY           = 0x80630023u;
constexpr uint32_t SCE_ATRAC_ERROR_ALL_DECODED            = 0x80630024u;


struct AudioChannel {
    bool     reserved          = false;
    int32_t  sample_count      = 0;
    int32_t  format            = AUDIO_FORMAT_STEREO;
    int32_t  vol_left          = 0x8000;
    int32_t  vol_right         = 0x8000;
    uint32_t sample_rate       = SAMPLE_RATE_HZ;
    uint32_t read_idx          = 0;
    uint32_t write_idx         = 0;
    uint32_t queued_frames     = 0;
    int32_t  last_l            = 0;
    int32_t  last_r            = 0;
    int32_t  fade_start_l      = 0;
    int32_t  fade_start_r      = 0;
    uint32_t fade_rem          = 0;
    bool     was_active        = false;
    bool     ran_dry           = false;
    uint64_t dry_timestamp_us  = 0;
    uint64_t resample_phase_fp = (1ULL << 32u);
    int32_t  resamp_prev_l     = 0;
    int32_t  resamp_prev_r     = 0;
    bool     has_resamp_prev   = false;
    std::array<int32_t, CHANNEL_FIFO_FRAMES * 2u> fifo{};
};

struct AtracContext {
    bool     in_use                = false;
    uint32_t buf_addr              = 0;
    uint32_t buf_size              = 0;
    uint32_t second_buf_addr       = 0;
    uint32_t second_buf_size       = 0;
    int32_t  loop_num              = 0;
    uint16_t format_tag            = 0;
    uint16_t channels              = 2;
    uint32_t sample_rate           = SAMPLE_RATE_HZ;
    uint16_t block_align           = 744;
    uint16_t at3_coding_mode       = 1;
    uint32_t samples_per_frame     = 2048;
    uint32_t data_offset           = 0;
    uint32_t data_size             = 0;
    uint32_t total_file_size       = 0;
    uint32_t end_sample            = 0;
    uint32_t enc_delay             = 0;
    uint32_t loop_start_sample     = 0xFFFFFFFFu;
    uint32_t loop_end_sample       = 0xFFFFFFFFu;
    uint32_t current_sample        = 0;
    uint32_t stream_bytes_fed      = 0;
    uint32_t stream_bytes_consumed = 0;
    bool     is_streaming          = false;
    bool     ended                 = false;
    uint32_t last_error            = 0;
};

struct SasVoice {
    uint32_t vag_addr        = 0;
    uint32_t vag_size        = 0;
    int32_t  loop_mode       = 0;
    int32_t  vol_left        = 0x1000;
    int32_t  vol_right       = 0x1000;
    int32_t  vol_wet_left    = 0;
    int32_t  vol_wet_right   = 0;
    uint32_t pitch           = 0x1000;
    bool     noise           = false;
    uint32_t noise_freq      = 0;
    bool     playing         = false;
    bool     key_off         = false;
    int32_t  env_height      = 0;
    int32_t  sustain_level   = 0x40000000;
    uint32_t attack_rate     = 0x7FFFFFFFu;
    uint32_t decay_rate      = 0;
    uint32_t sustain_rate    = 0;
    uint32_t release_rate    = 0x08000000u;
    uint8_t  attack_mode     = 0;
    uint8_t  decay_mode      = 0;
    uint8_t  sustain_mode    = 0;
    uint8_t  release_mode    = 0;
    uint8_t  env_phase       = 0; // 0=attack, 1=decay, 2=sustain, 3=release
    uint32_t cur_block_byte  = 0;
    uint32_t loop_block_byte = 0;
    uint32_t sample_pos_fp   = 0;
    int32_t  s1              = 0;
    int32_t  s2              = 0;
    int16_t  prev_last       = 0;
    bool     block_loaded    = false;
    bool     hit_end_block   = false;
    uint32_t noise_lfsr      = 0x13572468u;
    std::array<int16_t, 28> block_samples{};
};

std::mutex                                   g_audio_mutex;
std::atomic<bool>                            g_audio_shutting_down{false};
std::array<AudioChannel, TOTAL_MIX_CHANNELS> g_channels{};
std::array<AtracContext, MAX_ATRAC_IDS>      g_atracs{};
std::array<SasVoice, MAX_SAS_VOICES>         g_sas_voices{};
uint32_t                                     g_sas_grain_samples = 256u;
uint32_t                                     g_sas_end_flag      = 0xFFFFFFFFu;
uint32_t                                     g_sas_pause_flag    = 0u;

SDL_AudioStream*                             g_audio_stream         = nullptr;
bool                                         g_audio_init_attempted = false;
bool                                         g_sdl_audio_by_us      = false;
std::atomic<uint64_t>                        g_stats_callback_pulls{0};
std::atomic<uint64_t>                        g_stats_frames_pulled{0};
std::atomic<uint64_t>                        g_stats_nonzero_frames{0};
std::atomic<uint64_t>                        g_stats_underrun_fades{0};
std::atomic<uint64_t>                        g_stats_true_underruns{0};
std::atomic<uint64_t>                        g_stats_overrun_drops{0};
std::once_flag                               g_atexit_once;

struct AudioShutdownGuard {
    ~AudioShutdownGuard() { shutdown_audio_hle(); }
};
AudioShutdownGuard g_audio_shutdown_guard;

[[nodiscard]] uint64_t monotonic_now_us() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

[[nodiscard]] bool is_headless_no_audio() noexcept {
    const char* force_audio = std::getenv("SF_HEADLESS_AUDIO");
    if (force_audio != nullptr && force_audio[0] == '1') {
        return false;
    }
    return psp_gfx::get_gfx_backend().is_initialized() && (SDL_WasInit(SDL_INIT_VIDEO) == 0);
}

void reset_channel(AudioChannel& ch) noexcept {
    ch.reserved          = false;
    ch.sample_count      = 0;
    ch.format            = AUDIO_FORMAT_STEREO;
    ch.vol_left          = 0x8000;
    ch.vol_right         = 0x8000;
    ch.sample_rate       = SAMPLE_RATE_HZ;
    ch.read_idx          = 0;
    ch.write_idx         = 0;
    ch.queued_frames     = 0;
    ch.last_l            = 0;
    ch.last_r            = 0;
    ch.fade_start_l      = 0;
    ch.fade_start_r      = 0;
    ch.fade_rem          = 0;
    ch.was_active        = false;
    ch.ran_dry           = false;
    ch.dry_timestamp_us  = 0;
    ch.resample_phase_fp = (1ULL << 32u);
    ch.resamp_prev_l     = 0;
    ch.resamp_prev_r     = 0;
    ch.has_resamp_prev   = false;
}

void push_initial_silence(SDL_AudioStream* stream, uint32_t frames) {
    if (!stream || frames == 0u) {
        return;
    }
    std::array<int16_t, 512u * 2u> zeros{};
    uint32_t remaining = frames;
    while (remaining > 0u) {
        const uint32_t chunk = std::min<uint32_t>(remaining, 512u);
        SDL_PutAudioStreamData(stream, zeros.data(), static_cast<int>(chunk * 2u * sizeof(int16_t)));
        remaining -= chunk;
    }
}

void mix_from_fifos_locked(
    int16_t* out_stereo, uint32_t frames, uint64_t now_us, uint64_t& nonzero_out, uint64_t& fades_out) noexcept {
    std::array<size_t, TOTAL_MIX_CHANNELS> active_indices{};
    size_t active_count = 0;
    for (size_t i = 0; i < static_cast<size_t>(TOTAL_MIX_CHANNELS); ++i) {
        const auto& ch = g_channels[i];
        if (ch.reserved && (ch.queued_frames > 0u || ch.was_active)) {
            active_indices[active_count++] = i;
        }
    }

    if (active_count == 0u) {
        std::memset(out_stereo, 0, static_cast<size_t>(frames) * 2u * sizeof(int16_t));
        return;
    }

    for (uint32_t f = 0; f < frames; ++f) {
        int32_t sum_l = 0;
        int32_t sum_r = 0;

        for (size_t ai = 0; ai < active_count; ++ai) {
            auto& ch = g_channels[active_indices[ai]];
            if (ch.queued_frames > 0u) {
                const size_t  slot = static_cast<size_t>(ch.read_idx & CHANNEL_FIFO_MASK) * 2u;
                const int32_t l    = ch.fifo[slot + 0u];
                const int32_t r    = ch.fifo[slot + 1u];
                ch.read_idx        = (ch.read_idx + 1u) & CHANNEL_FIFO_MASK;
                --ch.queued_frames;
                ch.last_l       = l;
                ch.last_r       = r;
                ch.fade_start_l = l;
                ch.fade_start_r = r;
                ch.fade_rem     = UNDERRUN_FADE_FRAMES;
                ch.ran_dry      = false;
                sum_l += l;
                sum_r += r;
            } else if (ch.was_active) {
                if (!ch.ran_dry) {
                    ch.ran_dry          = true;
                    ch.dry_timestamp_us = now_us;
                    if (ch.fade_start_l != 0 || ch.fade_start_r != 0) {
                        ++fades_out;
                    }
                }
                if (ch.fade_rem > 0u && (ch.fade_start_l != 0 || ch.fade_start_r != 0)) {
                    --ch.fade_rem;
                    const int32_t fl = static_cast<int32_t>(
                        (static_cast<int64_t>(ch.fade_start_l) * ch.fade_rem) / UNDERRUN_FADE_FRAMES);
                    const int32_t fr = static_cast<int32_t>(
                        (static_cast<int64_t>(ch.fade_start_r) * ch.fade_rem) / UNDERRUN_FADE_FRAMES);
                    ch.last_l = fl;
                    ch.last_r = fr;
                    sum_l += fl;
                    sum_r += fr;
                } else {
                    ch.last_l     = 0;
                    ch.last_r     = 0;
                    ch.was_active = false;
                }
            }
        }

        if (sum_l != 0 || sum_r != 0) {
            ++nonzero_out;
        }
        out_stereo[f * 2u + 0u] = static_cast<int16_t>(std::clamp<int32_t>(sum_l, -32768, 32767));
        out_stereo[f * 2u + 1u] = static_cast<int16_t>(std::clamp<int32_t>(sum_r, -32768, 32767));
    }
}

void SDLCALL audio_stream_get_callback(
    void* /*userdata*/, SDL_AudioStream* stream, int additional_amount, int /*total_amount*/) {
    if (stream == nullptr || additional_amount <= 0) {
        return;
    }

    const uint32_t bytes_needed     = static_cast<uint32_t>(additional_amount);
    uint32_t       frames_remaining = (bytes_needed + 3u) / 4u;
    if (frames_remaining == 0u) {
        return;
    }

    g_stats_callback_pulls.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t now_us = monotonic_now_us();

    std::array<int16_t, MIX_CHUNK_FRAMES * 2u> out_chunk{};
    uint64_t pulled_batch  = 0;
    uint64_t nonzero_batch = 0;
    uint64_t fades_batch   = 0;

    while (frames_remaining > 0u) {
        const uint32_t chunk = std::min<uint32_t>(frames_remaining, MIX_CHUNK_FRAMES);
        {
            std::lock_guard<std::mutex> lock(g_audio_mutex);
            if (g_audio_shutting_down.load(std::memory_order_acquire)) {
                std::memset(out_chunk.data(), 0, static_cast<size_t>(chunk) * 2u * sizeof(int16_t));
            } else {
                mix_from_fifos_locked(out_chunk.data(), chunk, now_us, nonzero_batch, fades_batch);
            }
        }
        SDL_PutAudioStreamData(stream, out_chunk.data(), static_cast<int>(chunk * 2u * sizeof(int16_t)));
        pulled_batch += chunk;
        frames_remaining -= chunk;
    }

    g_stats_frames_pulled.fetch_add(pulled_batch, std::memory_order_relaxed);
    if (nonzero_batch > 0u) {
        g_stats_nonzero_frames.fetch_add(nonzero_batch, std::memory_order_relaxed);
    }
    if (fades_batch > 0u) {
        g_stats_underrun_fades.fetch_add(fades_batch, std::memory_order_relaxed);
    }
}

bool ensure_audio_stream() {
    if (g_audio_stream != nullptr) {
        return true;
    }
    if (g_audio_init_attempted || g_audio_shutting_down.load(std::memory_order_acquire)) {
        return false;
    }
    g_audio_init_attempted = true;

    if (is_headless_no_audio()) {
        return false;
    }

    if ((SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO) == 0) {
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            static int logged = 0;
            if (logged++ < 4) {
                std::fprintf(stderr, "[audio_hle] SDL_InitSubSystem(SDL_INIT_AUDIO) failed: %s\n", SDL_GetError());
            }
            return false;
        }
        g_sdl_audio_by_us = true;
    }

    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, "512");
    const SDL_AudioSpec spec{SDL_AUDIO_S16, 2, static_cast<int>(SAMPLE_RATE_HZ)};
    g_audio_stream = SDL_OpenAudioDeviceStream(
        SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, audio_stream_get_callback, nullptr);
    if (!g_audio_stream) {
        static int logged = 0;
        if (logged++ < 4) {
            std::fprintf(stderr, "[audio_hle] SDL_OpenAudioDeviceStream failed: %s\n", SDL_GetError());
        }
        if (g_sdl_audio_by_us && (SDL_WasInit(SDL_INIT_AUDIO) != 0)) {
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            g_sdl_audio_by_us = false;
        }
        return false;
    }

    push_initial_silence(g_audio_stream, PREBUFFER_FRAMES);
    if (!SDL_ResumeAudioStreamDevice(g_audio_stream)) {
        static int logged = 0;
        if (logged++ < 4) {
            std::fprintf(stderr, "[audio_hle] SDL_ResumeAudioStreamDevice failed: %s\n", SDL_GetError());
        }
    }
    return true;
}

uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

int16_t read_s16_le(const uint8_t* p) noexcept {
    return static_cast<int16_t>(read_le16(p));
}

// ============================================================================
// sceSasCore: VAG ADPCM decoder + 32-voice software synthesizer
// ============================================================================

void decode_vag_block(SasVoice& v, const GuestMemory& mem) {
    v.prev_last    = v.block_loaded ? v.block_samples[27] : 0;
    v.block_loaded = false;
    v.block_samples.fill(0);

    if (v.vag_addr == 0u || v.cur_block_byte + 16u > v.vag_size) {
        v.hit_end_block = true;
        return;
    }

    const uint32_t addr = v.vag_addr + v.cur_block_byte;
    if (!mem.is_valid(addr, 16u)) {
        v.hit_end_block = true;
        return;
    }

    const uint8_t* blk = mem.ptr(addr);
    const uint8_t  param   = blk[0];
    const uint8_t  flags   = blk[1];
    uint32_t       predict = (param >> 4u) & 0x0Fu;
    uint32_t       shift   = param & 0x0Fu;
    if (predict > 4u) {
        predict = 0u;
    }
    if (shift > 12u) {
        shift = 9u;
    }

    static constexpr std::array<int32_t, 5> kVagF0{0, 60, 115, 98, 122};
    static constexpr std::array<int32_t, 5> kVagF1{0, 0, -52, -55, -60};
    const int32_t f0 = kVagF0[predict];
    const int32_t f1 = kVagF1[predict];

    if (flags == 0x07u) {
        v.hit_end_block = true;
        return;
    }

    for (uint32_t i = 0; i < 14u; ++i) {
        const uint8_t byte = blk[2u + i];
        for (uint32_t nib = 0; nib < 2u; ++nib) {
            const uint32_t raw4 = (nib == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            int32_t s = static_cast<int16_t>(raw4 << 12u);
            s >>= shift;
            const int32_t out = s + ((v.s1 * f0 + v.s2 * f1) >> 6);
            const int32_t clamped = std::clamp<int32_t>(out, -32768, 32767);
            v.s2 = v.s1;
            v.s1 = clamped;
            v.block_samples[i * 2u + nib] = static_cast<int16_t>(clamped);
        }
    }

    v.block_loaded = true;

    if ((flags & 0x04u) != 0u) {
        v.loop_block_byte = v.cur_block_byte;
    }

    if (flags == 0x03u || (v.loop_mode != 0 && (flags & 0x01u) != 0u)) {
        v.cur_block_byte = v.loop_block_byte;
    } else if ((flags & 0x01u) != 0u) {
        v.hit_end_block = true;
    } else {
        v.cur_block_byte += 16u;
        if (v.cur_block_byte + 16u > v.vag_size) {
            if (v.loop_mode != 0) {
                v.cur_block_byte = v.loop_block_byte;
            } else {
                v.hit_end_block = true;
            }
        }
    }
}

void step_sas_envelope(SasVoice& v) noexcept {
    if (v.key_off) {
        const int32_t step = (v.release_rate > 0u) ? static_cast<int32_t>(std::min<uint32_t>(v.release_rate, 0x40000000u)) : 0x08000000;
        v.env_height = std::max<int32_t>(0, v.env_height - step);
        if (v.env_height == 0) {
            v.playing = false;
        }
        return;
    }
    if (v.env_phase == 0u) {
        const uint32_t rate = (v.attack_rate > 0u) ? v.attack_rate : 0x40000000u;
        const int64_t next = static_cast<int64_t>(v.env_height) + static_cast<int64_t>(rate);
        if (next >= 0x40000000LL) {
            v.env_height = 0x40000000;
            v.env_phase  = 1u;
        } else {
            v.env_height = static_cast<int32_t>(next);
        }
    } else if (v.env_phase == 1u) {
        if (v.decay_rate == 0u || v.env_height <= v.sustain_level) {
            v.env_phase = 2u;
        } else {
            const int64_t next = static_cast<int64_t>(v.env_height) - static_cast<int64_t>(v.decay_rate);
            if (next <= v.sustain_level) {
                v.env_height = std::max<int32_t>(0, v.sustain_level);
                v.env_phase  = 2u;
            } else {
                v.env_height = static_cast<int32_t>(next);
            }
        }
    } else if (v.env_phase == 2u && v.sustain_rate > 0u) {
        if ((v.sustain_mode & 0x02u) != 0u) {
            v.env_height = std::max<int32_t>(0, v.env_height - static_cast<int32_t>(std::min<uint32_t>(v.sustain_rate, 0x40000000u)));
        }
    }
}

void hle_sceSasInit(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t grain = ctx.gpr[5];
    g_sas_grain_samples  = (grain > 0u && grain <= 2048u) ? grain : 256u;
    g_sas_end_flag       = 0xFFFFFFFFu;
    g_sas_pause_flag     = 0u;
    g_sas_voices.fill(SasVoice{});
    ctx.gpr[2]           = 0u;
}

void mix_sas_core(CpuContext& ctx, GuestMemory& mem, bool with_mix) {
    const uint32_t out_addr  = ctx.gpr[5];
    const int32_t  mix_vol_l = with_mix ? static_cast<int32_t>(ctx.gpr[6]) : 0;
    const int32_t  mix_vol_r = with_mix ? static_cast<int32_t>(ctx.gpr[7]) : 0;
    const uint32_t grain     = (g_sas_grain_samples > 0u && g_sas_grain_samples <= 2048u) ? g_sas_grain_samples : 256u;
    const uint32_t bytes     = grain * 2u * sizeof(int16_t);

    if (out_addr == 0u || !mem.is_valid(out_addr, bytes)) {
        ctx.gpr[2] = 0u;
        return;
    }

    std::array<int32_t, 2048u * 2u> accum{};
    uint8_t* out_ptr = mem.ptr(out_addr);
    if (with_mix) {
        for (uint32_t i = 0; i < grain; ++i) {
            const int32_t in_l = read_s16_le(out_ptr + (i * 2u + 0u) * sizeof(int16_t));
            const int32_t in_r = read_s16_le(out_ptr + (i * 2u + 1u) * sizeof(int16_t));
            accum[i * 2u + 0u] = static_cast<int32_t>((static_cast<int64_t>(in_l) * mix_vol_l) >> 12);
            accum[i * 2u + 1u] = static_cast<int32_t>((static_cast<int64_t>(in_r) * mix_vol_r) >> 12);
        }
    }

    for (uint32_t vi = 0; vi < MAX_SAS_VOICES; ++vi) {
        SasVoice& v = g_sas_voices[vi];
        if (!v.playing || ((g_sas_pause_flag & (1u << vi)) != 0u)) {
            continue;
        }

        if (!v.noise && !v.block_loaded && !v.hit_end_block) {
            decode_vag_block(v, mem);
        }

        const uint32_t pitch_step = std::clamp<uint32_t>(v.pitch, 1u, 0x10000u);
        for (uint32_t s = 0; s < grain; ++s) {
            if (!v.playing) {
                break;
            }
            step_sas_envelope(v);
            if (!v.playing) {
                break;
            }

            int32_t sample = 0;
            if (v.noise) {
                v.noise_lfsr ^= (v.noise_lfsr << 13u);
                v.noise_lfsr ^= (v.noise_lfsr >> 17u);
                v.noise_lfsr ^= (v.noise_lfsr << 5u);
                sample = static_cast<int16_t>(v.noise_lfsr & 0xFFFFu);
            } else {
                while ((v.sample_pos_fp >> 12u) >= 28u) {
                    v.sample_pos_fp -= (28u << 12u);
                    if (v.hit_end_block) {
                        v.playing = false;
                        break;
                    }
                    decode_vag_block(v, mem);
                    if (!v.block_loaded) {
                        v.playing = false;
                        break;
                    }
                }
                if (!v.playing) {
                    break;
                }
                const uint32_t idx  = v.sample_pos_fp >> 12u;
                const uint32_t frac = v.sample_pos_fp & 0xFFFu;
                const int32_t  s0   = (idx == 0u) ? v.prev_last : v.block_samples[idx - 1u];
                const int32_t  s1   = v.block_samples[idx];
                sample = s0 + (((s1 - s0) * static_cast<int32_t>(frac)) >> 12);
                v.sample_pos_fp += pitch_step;
            }

            const int32_t env_q15 = v.env_height >> 15; // 0..32768
            const int32_t env_s   = (sample * env_q15) >> 15;
            accum[s * 2u + 0u] += (env_s * v.vol_left) >> 12;
            accum[s * 2u + 1u] += (env_s * v.vol_right) >> 12;
        }

        if (!v.playing) {
            g_sas_end_flag |= (1u << vi);
        }
    }

    for (uint32_t i = 0; i < grain; ++i) {
        const int16_t out_l = static_cast<int16_t>(std::clamp<int32_t>(accum[i * 2u + 0u], -32768, 32767));
        const int16_t out_r = static_cast<int16_t>(std::clamp<int32_t>(accum[i * 2u + 1u], -32768, 32767));
        std::memcpy(out_ptr + (i * 2u + 0u) * sizeof(int16_t), &out_l, sizeof(int16_t));
        std::memcpy(out_ptr + (i * 2u + 1u) * sizeof(int16_t), &out_r, sizeof(int16_t));
    }

    ctx.gpr[2] = 0u;
}

void hle_sceSasCore(CpuContext& ctx, GuestMemory& mem) {
    mix_sas_core(ctx, mem, false);
}

void hle_sceSasCoreWithMix(CpuContext& ctx, GuestMemory& mem) {
    mix_sas_core(ctx, mem, true);
}

void hle_sceSasGetEndFlag(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_sas_end_flag;
}

void hle_sceSasGetPauseFlag(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_sas_pause_flag;
}

void hle_sceSasSetPause(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice_bits = ctx.gpr[5];
    const int32_t  pause      = static_cast<int32_t>(ctx.gpr[6]);
    if (pause != 0) {
        g_sas_pause_flag |= voice_bits;
    } else {
        g_sas_pause_flag &= ~voice_bits;
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetVoice(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t voice     = ctx.gpr[5];
    const uint32_t vag_addr  = ctx.gpr[6];
    const uint32_t size      = ctx.gpr[7];
    const int32_t  loop_mode = static_cast<int32_t>(ctx.gpr[8]);
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        uint32_t actual_addr = vag_addr;
        uint32_t actual_size = size;
        if (actual_addr != 0u && actual_size > 48u && mem.is_valid(actual_addr, 48u)) {
            const uint8_t* hdr = mem.ptr(actual_addr);
            if (hdr[0] == 'V' && hdr[1] == 'A' && hdr[2] == 'G' && hdr[3] == 'p') {
                actual_addr += 48u;
                actual_size -= 48u;
            }
        }
        v.vag_addr        = actual_addr;
        v.vag_size        = actual_size;
        v.loop_mode       = loop_mode;
        v.noise           = false;
        v.cur_block_byte  = 0u;
        v.loop_block_byte = 0u;
        v.sample_pos_fp   = 0u;
        v.s1              = 0;
        v.s2              = 0;
        v.prev_last       = 0;
        v.block_loaded    = false;
        v.hit_end_block   = false;
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetNoise(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    const uint32_t freq  = ctx.gpr[6];
    if (voice < MAX_SAS_VOICES) {
        g_sas_voices[voice].noise      = true;
        g_sas_voices[voice].noise_freq = freq;
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetVolume(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v     = g_sas_voices[voice];
        v.vol_left      = static_cast<int32_t>(ctx.gpr[6]);
        v.vol_right     = static_cast<int32_t>(ctx.gpr[7]);
        v.vol_wet_left  = static_cast<int32_t>(ctx.gpr[8]);
        v.vol_wet_right = static_cast<int32_t>(ctx.gpr[9]);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetPitch(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    const uint32_t pitch = ctx.gpr[6];
    if (voice < MAX_SAS_VOICES) {
        g_sas_voices[voice].pitch = (pitch > 0u) ? pitch : 0x1000u;
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetADSR(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    const uint32_t flag  = ctx.gpr[6];
    const uint32_t a     = ctx.gpr[7];
    const uint32_t d     = ctx.gpr[8];
    const uint32_t s     = ctx.gpr[9];
    const uint32_t r     = ctx.gpr[10];
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        if ((flag & 0x1u) != 0u) { v.attack_rate  = (a > 0u) ? a : 0x7FFFFFFFu; }
        if ((flag & 0x2u) != 0u) { v.decay_rate   = d; }
        if ((flag & 0x4u) != 0u) { v.sustain_rate = s; }
        if ((flag & 0x8u) != 0u) { v.release_rate = (r > 0u) ? r : 0x08000000u; }
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetADSRmode(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    const uint32_t flag  = ctx.gpr[6];
    const uint32_t a     = ctx.gpr[7];
    const uint32_t d     = ctx.gpr[8];
    const uint32_t s     = ctx.gpr[9];
    const uint32_t r     = ctx.gpr[10];
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        if ((flag & 0x1u) != 0u) { v.attack_mode  = static_cast<uint8_t>(a & 0xFFu); }
        if ((flag & 0x2u) != 0u) { v.decay_mode   = static_cast<uint8_t>(d & 0xFFu); }
        if ((flag & 0x4u) != 0u) { v.sustain_mode = static_cast<uint8_t>(s & 0xFFu); }
        if ((flag & 0x8u) != 0u) { v.release_mode = static_cast<uint8_t>(r & 0xFFu); }
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetSimpleADSR(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    const uint32_t adsr1 = ctx.gpr[6] & 0xFFFFu;
    const uint32_t adsr2 = ctx.gpr[7] & 0xFFFFu;
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        const uint32_t sl = (adsr1 & 0x0Fu);
        const uint32_t dr = (adsr1 >> 4u) & 0x0Fu;
        const uint32_t ar = (adsr1 >> 8u) & 0x7Fu;
        const uint32_t am = (adsr1 >> 15u) & 0x01u;
        const uint32_t rr = (adsr2 & 0x1Fu);
        const uint32_t rm = (adsr2 >> 5u) & 0x01u;
        const uint32_t sr = (adsr2 >> 6u) & 0x7Fu;
        const uint32_t sm = (adsr2 >> 13u) & 0x07u;

        auto spu_rate_to_step = [](uint32_t rate, bool is_ar) -> uint32_t {
            const uint32_t max_r = is_ar ? 127u : (is_ar ? 127u : 127u);
            (void)max_r;
            if (rate == 0u) return 0x40000000u;
            if (rate >= 127u) return 0u;
            const uint32_t shift = rate >> 2u;
            const uint32_t step = (7u - (rate & 3u));
            if (shift >= 30u) return 1u;
            return std::max<uint32_t>(1u, (step << (29u - shift)));
        };
        v.sustain_level = static_cast<int32_t>((sl + 1u) << 26u);
        v.attack_rate   = spu_rate_to_step(ar, true);
        v.decay_rate    = (dr >= 15u) ? 0u : spu_rate_to_step(dr * 4u, false);
        v.sustain_rate  = (sr >= 127u) ? 0u : spu_rate_to_step(sr, false);
        v.release_rate  = (rr >= 31u) ? 0u : std::max<uint32_t>(1u, spu_rate_to_step(rr * 4u, false));
        v.attack_mode   = static_cast<uint8_t>(am);
        v.decay_mode    = 1u;
        v.sustain_mode  = static_cast<uint8_t>(sm);
        v.release_mode  = static_cast<uint8_t>(rm);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetSL(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    if (voice < MAX_SAS_VOICES) {
        g_sas_voices[voice].sustain_level = static_cast<int32_t>(ctx.gpr[6]);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasGetEnvelopeHeight(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    if (voice < MAX_SAS_VOICES && g_sas_voices[voice].playing) {
        ctx.gpr[2] = static_cast<uint32_t>(g_sas_voices[voice].env_height);
    } else {
        ctx.gpr[2] = 0u;
    }
}

void hle_sceSasSetKeyOn(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        if (v.noise || (v.vag_addr != 0u && v.vag_size >= 16u)) {
            v.playing         = true;
            v.key_off         = false;
            v.env_phase       = (v.attack_rate >= 0x40000000u) ? 1u : 0u;
            v.env_height      = (v.attack_rate >= 0x40000000u) ? 0x40000000 : 0;
            v.cur_block_byte  = 0u;
            v.loop_block_byte = 0u;
            v.sample_pos_fp   = 0u;
            v.s1              = 0;
            v.s2              = 0;
            v.prev_last       = 0;
            v.block_loaded    = false;
            v.hit_end_block   = false;
            g_sas_end_flag &= ~(1u << voice);
        } else {
            g_sas_end_flag |= (1u << voice);
        }
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasSetKeyOff(CpuContext& ctx, GuestMemory& /*mem*/) {
    const uint32_t voice = ctx.gpr[5];
    if (voice < MAX_SAS_VOICES) {
        SasVoice& v = g_sas_voices[voice];
        v.key_off = true;
        if (!v.playing) {
            g_sas_end_flag |= (1u << voice);
        }
    }
    ctx.gpr[2] = 0u;
}

void hle_sceSasNoopZero(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

// ============================================================================
// sceAudio: Multi-channel software mixer + SDL3 AudioStream
// ============================================================================

inline void read_guest_scaled_sample(
    const uint8_t* raw, uint32_t idx, bool is_mono, int32_t vol_l, int32_t vol_r,
    int32_t& out_l, int32_t& out_r) noexcept {
    int16_t in_l = 0;
    int16_t in_r = 0;
    if (is_mono) {
        std::memcpy(&in_l, raw + idx * sizeof(int16_t), sizeof(int16_t));
        in_r = in_l;
    } else {
        std::memcpy(&in_l, raw + (idx * 2u + 0u) * sizeof(int16_t), sizeof(int16_t));
        std::memcpy(&in_r, raw + (idx * 2u + 1u) * sizeof(int16_t), sizeof(int16_t));
    }
    out_l = static_cast<int32_t>((static_cast<int64_t>(in_l) * vol_l) >> 15);
    out_r = static_cast<int32_t>((static_cast<int64_t>(in_r) * vol_r) >> 15);
}

inline void push_fifo_frame_locked(
    AudioChannel& ch, int32_t sl, int32_t sr, bool apply_resume_blend, uint32_t& blend_pos) noexcept {
    if (apply_resume_blend && blend_pos < RESUME_BLEND_FRAMES) {
        ++blend_pos;
        sl = ch.last_l + static_cast<int32_t>((static_cast<int64_t>(sl - ch.last_l) * blend_pos) / RESUME_BLEND_FRAMES);
        sr = ch.last_r + static_cast<int32_t>((static_cast<int64_t>(sr - ch.last_r) * blend_pos) / RESUME_BLEND_FRAMES);
    }
    if (ch.queued_frames >= CHANNEL_FIFO_FRAMES) {
        ch.read_idx = (ch.read_idx + 1u) & CHANNEL_FIFO_MASK;
        --ch.queued_frames;
        g_stats_overrun_drops.fetch_add(1u, std::memory_order_relaxed);
    }
    const size_t slot    = static_cast<size_t>(ch.write_idx & CHANNEL_FIFO_MASK) * 2u;
    ch.fifo[slot + 0u]   = sl;
    ch.fifo[slot + 1u]   = sr;
    ch.write_idx         = (ch.write_idx + 1u) & CHANNEL_FIFO_MASK;
    ++ch.queued_frames;
}

void push_channel_samples_locked(
    AudioChannel& ch, const uint8_t* raw, uint32_t samples, bool apply_resume_blend) noexcept {
    if (samples == 0u) {
        return;
    }
    const bool is_mono   = (ch.format == AUDIO_FORMAT_MONO);
    uint32_t   blend_pos = 0u;

    if (ch.sample_rate == SAMPLE_RATE_HZ || ch.sample_rate == 0u) {
        for (uint32_t i = 0; i < samples; ++i) {
            int32_t sl = 0;
            int32_t sr = 0;
            read_guest_scaled_sample(raw, i, is_mono, ch.vol_left, ch.vol_right, sl, sr);
            push_fifo_frame_locked(ch, sl, sr, apply_resume_blend, blend_pos);
        }
        return;
    }

    const uint64_t step_fp = (static_cast<uint64_t>(ch.sample_rate) << 32u) / SAMPLE_RATE_HZ;
    if (!ch.has_resamp_prev) {
        ch.resample_phase_fp = (1ULL << 32u);
    }

    int32_t first_l = 0;
    int32_t first_r = 0;
    read_guest_scaled_sample(raw, 0u, is_mono, ch.vol_left, ch.vol_right, first_l, first_r);

    while ((ch.resample_phase_fp >> 32u) == 0u) {
        const int32_t frac = static_cast<int32_t>((ch.resample_phase_fp >> 16u) & 0xFFFFu);
        const int32_t sl   = ch.resamp_prev_l + static_cast<int32_t>((static_cast<int64_t>(first_l - ch.resamp_prev_l) * frac) >> 16);
        const int32_t sr   = ch.resamp_prev_r + static_cast<int32_t>((static_cast<int64_t>(first_r - ch.resamp_prev_r) * frac) >> 16);
        push_fifo_frame_locked(ch, sl, sr, apply_resume_blend, blend_pos);
        ch.resample_phase_fp += step_fp;
    }

    while (true) {
        const uint64_t idx_plus_1 = ch.resample_phase_fp >> 32u;
        if (idx_plus_1 == 0u) {
            break;
        }
        const uint32_t j = static_cast<uint32_t>(idx_plus_1 - 1u);
        if (j + 1u >= samples) {
            break;
        }
        int32_t s0_l = 0, s0_r = 0;
        int32_t s1_l = 0, s1_r = 0;
        read_guest_scaled_sample(raw, j, is_mono, ch.vol_left, ch.vol_right, s0_l, s0_r);
        read_guest_scaled_sample(raw, j + 1u, is_mono, ch.vol_left, ch.vol_right, s1_l, s1_r);
        const int32_t frac = static_cast<int32_t>((ch.resample_phase_fp >> 16u) & 0xFFFFu);
        const int32_t sl   = s0_l + static_cast<int32_t>((static_cast<int64_t>(s1_l - s0_l) * frac) >> 16);
        const int32_t sr   = s0_r + static_cast<int32_t>((static_cast<int64_t>(s1_r - s0_r) * frac) >> 16);
        push_fifo_frame_locked(ch, sl, sr, apply_resume_blend, blend_pos);
        ch.resample_phase_fp += step_fp;
    }

    read_guest_scaled_sample(raw, samples - 1u, is_mono, ch.vol_left, ch.vol_right, ch.resamp_prev_l, ch.resamp_prev_r);
    ch.has_resamp_prev    = true;
    ch.resample_phase_fp -= (static_cast<uint64_t>(samples) << 32u);
}

void hle_sceAudioChReserve(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t req_ch       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t sample_count = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t format       = static_cast<int32_t>(ctx.gpr[6]);

    if (sample_count <= 0) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_SIZE;
        return;
    }
    if (format != AUDIO_FORMAT_STEREO && format != AUDIO_FORMAT_MONO) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_FORMAT;
        return;
    }

    std::lock_guard<std::mutex> lock(g_audio_mutex);
    int32_t chosen = -1;
    if (req_ch < 0) {
        for (int32_t i = 0; i < MAX_AUDIO_CHANNELS; ++i) {
            if (!g_channels[static_cast<size_t>(i)].reserved) {
                chosen = i;
                break;
            }
        }
    } else if (req_ch < MAX_AUDIO_CHANNELS) {
        if (!g_channels[static_cast<size_t>(req_ch)].reserved) {
            chosen = req_ch;
        }
    } else {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }

    if (chosen < 0) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NO_AVAIL_CH;
        return;
    }

    auto& ch = g_channels[static_cast<size_t>(chosen)];
    reset_channel(ch);
    ch.reserved     = true;
    ch.sample_count = sample_count;
    ch.format       = format;
    ctx.gpr[2]      = static_cast<uint32_t>(chosen);
}

void hle_sceAudioChRelease(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t ch = static_cast<int32_t>(ctx.gpr[4]);
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& c = g_channels[static_cast<size_t>(ch)];
    if (!c.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    reset_channel(c);
    ctx.gpr[2] = 0u;
}

uint32_t submit_channel_audio(
    int32_t ch_idx, int32_t vol_l, int32_t vol_r, uint32_t buf_addr, GuestMemory& mem, bool blocking) {
    if (ch_idx < 0 || ch_idx >= TOTAL_MIX_CHANNELS) {
        return SCE_AUDIO_ERROR_INVALID_CH;
    }

    uint32_t samples      = 0u;
    uint32_t sample_rate  = SAMPLE_RATE_HZ;
    uint32_t rest_before  = 0u;
    bool     is_mono      = false;
    {
        std::lock_guard<std::mutex> lock(g_audio_mutex);
        auto& ch = g_channels[static_cast<size_t>(ch_idx)];
        if (!ch.reserved) {
            return SCE_AUDIO_ERROR_NOT_RESERVED;
        }
        if (vol_l >= 0) {
            ch.vol_left = std::min<int32_t>(vol_l, 0xFFFF);
        }
        if (vol_r >= 0) {
            ch.vol_right = std::min<int32_t>(vol_r, 0xFFFF);
        }
        samples     = static_cast<uint32_t>(std::max<int32_t>(0, ch.sample_count));
        sample_rate = (ch.sample_rate > 0u) ? ch.sample_rate : SAMPLE_RATE_HZ;
        rest_before = ch.queued_frames;
        is_mono     = (ch.format == AUDIO_FORMAT_MONO);
    }

    if (buf_addr == 0u) {
        if (blocking && rest_before > 0u) {
            const uint32_t delay_us = static_cast<uint32_t>(
                (static_cast<uint64_t>(rest_before) * 1000000ULL) / SAMPLE_RATE_HZ);
            kernel_delay_thread(delay_us > 0u ? delay_us : 1000u);
        }
        return 0u;
    }

    const uint32_t out_equiv = static_cast<uint32_t>(
        (static_cast<uint64_t>(samples) * SAMPLE_RATE_HZ) / std::max<uint32_t>(sample_rate, 1u));
    const uint32_t busy_limit = std::max<uint32_t>(out_equiv * 2u, 1536u);
    if (!blocking && rest_before > busy_limit) {
        return SCE_AUDIO_ERROR_OUTPUT_BUSY;
    }

    const bool has_stream = ensure_audio_stream();

    uint32_t queued_after = samples;
    const uint32_t src_bytes = samples * (is_mono ? 1u : 2u) * static_cast<uint32_t>(sizeof(int16_t));
    const bool valid_buf = (samples > 0u) && mem.is_valid(buf_addr, src_bytes);
    const uint64_t now_us = monotonic_now_us();

    {
        std::lock_guard<std::mutex> lock(g_audio_mutex);
        auto& ch = g_channels[static_cast<size_t>(ch_idx)];
        if (!ch.reserved) {
            return SCE_AUDIO_ERROR_NOT_RESERVED;
        }

        const bool recent_dry = ch.ran_dry && ((now_us - ch.dry_timestamp_us) < 150000ull);
        if (recent_dry) {
            g_stats_true_underruns.fetch_add(1u, std::memory_order_relaxed);
        }
        ch.ran_dry = false;

        if (has_stream) {
            if (valid_buf) {
                push_channel_samples_locked(ch, mem.ptr(buf_addr), samples, recent_dry);
            } else if (samples > 0u) {
                for (uint32_t i = 0; i < out_equiv; ++i) {
                    uint32_t dummy = 0u;
                    push_fifo_frame_locked(ch, 0, 0, false, dummy);
                }
            }
            ch.was_active = true;
            ch.fade_rem   = UNDERRUN_FADE_FRAMES;
            queued_after  = ch.queued_frames;
        } else {
            ch.queued_frames = 0u;
            queued_after     = out_equiv;
        }
    }

    if (blocking) {
        if (!has_stream) {
            const uint32_t delay_us = static_cast<uint32_t>(
                (static_cast<uint64_t>(samples) * 1000000ULL) / std::max<uint32_t>(sample_rate, 1u));
            kernel_delay_thread(delay_us > 0u ? delay_us : 1000u);
        } else {
            const uint32_t target_cushion = std::clamp<uint32_t>(out_equiv + 1024u, 1536u, 4096u);
            if (queued_after > target_cushion) {
                const uint32_t excess = queued_after - target_cushion;
                const uint32_t delay_us = static_cast<uint32_t>(
                    (static_cast<uint64_t>(excess) * 1000000ULL) / SAMPLE_RATE_HZ);
                kernel_delay_thread(std::max<uint32_t>(delay_us, 500u));
            }
        }
    }

    return samples;
}

void hle_sceAudioOutput(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  ch       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t  vol      = static_cast<int32_t>(ctx.gpr[5]);
    const uint32_t buf_addr = ctx.gpr[6];
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    ctx.gpr[2] = submit_channel_audio(ch, vol, vol, buf_addr, mem, false);
}

void hle_sceAudioOutputBlocking(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  ch       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t  vol      = static_cast<int32_t>(ctx.gpr[5]);
    const uint32_t buf_addr = ctx.gpr[6];
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    ctx.gpr[2] = submit_channel_audio(ch, vol, vol, buf_addr, mem, true);
}

void hle_sceAudioOutputPanned(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  ch       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t  vol_l    = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t  vol_r    = static_cast<int32_t>(ctx.gpr[6]);
    const uint32_t buf_addr = ctx.gpr[7];
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    ctx.gpr[2] = submit_channel_audio(ch, vol_l, vol_r, buf_addr, mem, false);
}

void hle_sceAudioOutputPannedBlocking(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  ch       = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t  vol_l    = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t  vol_r    = static_cast<int32_t>(ctx.gpr[6]);
    const uint32_t buf_addr = ctx.gpr[7];
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    ctx.gpr[2] = submit_channel_audio(ch, vol_l, vol_r, buf_addr, mem, true);
}

void hle_sceAudioSRCChReserve(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t sample_count = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t freq         = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t channels     = static_cast<int32_t>(ctx.gpr[6]);
    if (sample_count <= 0) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_SIZE;
        return;
    }
    if (channels != 1 && channels != 2 && channels != 4) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_FORMAT;
        return;
    }

    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& ch = g_channels[static_cast<size_t>(SRC_CHANNEL_IDX)];
    if (ch.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NO_AVAIL_CH;
        return;
    }
    reset_channel(ch);
    ch.reserved     = true;
    ch.sample_count = sample_count;
    ch.format       = (channels == 1) ? AUDIO_FORMAT_MONO : AUDIO_FORMAT_STEREO;
    ch.sample_rate  = (freq > 0) ? static_cast<uint32_t>(freq) : SAMPLE_RATE_HZ;
    ctx.gpr[2]      = 0u;
}

void hle_sceAudioSRCChRelease(CpuContext& ctx, GuestMemory& /*mem*/) {
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& ch = g_channels[static_cast<size_t>(SRC_CHANNEL_IDX)];
    if (!ch.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    reset_channel(ch);
    ctx.gpr[2] = 0u;
}

void hle_sceAudioSRCOutputBlocking(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  vol      = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t buf_addr = ctx.gpr[5];
    const uint32_t ret      = submit_channel_audio(SRC_CHANNEL_IDX, vol, vol, buf_addr, mem, true);
    ctx.gpr[2] = (ret >= 0x80000000u) ? ret : 0u;
}

void hle_sceAudioChangeChannelConfig(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t ch     = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t format = static_cast<int32_t>(ctx.gpr[5]);
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    if (format != AUDIO_FORMAT_STEREO && format != AUDIO_FORMAT_MONO) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_FORMAT;
        return;
    }
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& c = g_channels[static_cast<size_t>(ch)];
    if (!c.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    c.format   = format;
    ctx.gpr[2] = 0u;
}

void hle_sceAudioChangeChannelVolume(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t ch = static_cast<int32_t>(ctx.gpr[4]);
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& c = g_channels[static_cast<size_t>(ch)];
    if (!c.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    const int32_t lvol = static_cast<int32_t>(ctx.gpr[5]);
    const int32_t rvol = static_cast<int32_t>(ctx.gpr[6]);
    if (lvol >= 0) {
        c.vol_left = std::min<int32_t>(lvol, 0xFFFF);
    }
    if (rvol >= 0) {
        c.vol_right = std::min<int32_t>(rvol, 0xFFFF);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAudioSetChannelDataLen(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t ch  = static_cast<int32_t>(ctx.gpr[4]);
    const int32_t len = static_cast<int32_t>(ctx.gpr[5]);
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    if (len <= 0) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_SIZE;
        return;
    }
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    auto& c = g_channels[static_cast<size_t>(ch)];
    if (!c.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    c.sample_count = len;
    ctx.gpr[2]     = 0u;
}

void hle_sceAudioGetChannelRestLength(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t ch = static_cast<int32_t>(ctx.gpr[4]);
    if (ch < 0 || ch >= MAX_AUDIO_CHANNELS) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_INVALID_CH;
        return;
    }
    std::lock_guard<std::mutex> lock(g_audio_mutex);
    const auto& c = g_channels[static_cast<size_t>(ch)];
    if (!c.reserved) {
        ctx.gpr[2] = SCE_AUDIO_ERROR_NOT_RESERVED;
        return;
    }
    ctx.gpr[2] = c.queued_frames;
}

void hle_sceAudioInputStub(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

// ============================================================================
// Standalone ATRAC3 (0x0270) & ATRAC3+ (0xFFFE) Decoder
// ============================================================================
namespace atrac_codec {

constexpr int ATRAC3P_SUBBANDS        = 16;
constexpr int ATRAC3P_SUBBAND_SAMPLES = 128;
constexpr int ATRAC3P_FRAME_SAMPLES   = ATRAC3P_SUBBAND_SAMPLES * ATRAC3P_SUBBANDS;
constexpr int ATRAC3P_PQF_FIR_LEN     = 12;
constexpr int ATRAC3P_POWER_COMP_OFF  = 15;
constexpr double kPi                  = 3.14159265358979323846;

enum Atrac3pChannelUnitTypes {
    CH_UNIT_MONO       = 0,
    CH_UNIT_STEREO     = 1,
    CH_UNIT_EXTENSION  = 2,
    CH_UNIT_TERMINATOR = 3
};

// Verbatim ATRAC3 / ATRAC3+ constant tables (LGPL-2.1+ reference)

/** VLC tables for wordlen */
static const uint8_t atrac3p_wl_cbs[][12] = {
    {  1,  2,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  4,  0,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  2,  3,  2,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  2,  3,  2,  0,  0,  0,  0,  0,  0,  0 },
};

/** VLC tables for code table indexes */
static const uint8_t atrac3p_ct_cbs[][12] = {
    {  1,  1,  2,  0,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  5,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  5,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  1,  6,  0,  0,  0,  0,  0,  0,  0,  0 },
};
/* Symbols for wordlen interleaved with symbols for code table */
static const uint8_t atrac3p_wl_ct_xlats[] = {
    /* wordlen table 1 - 3 entries */
    0,  1,  7,
    /* code table 1    - 4 entries */
    0,  1,  2,  3,
    /* wordlen table 2 - 5 entries */
    0,  1,  2,  6,  7,
    /* code table 2    - 8 entries */
    0,  1,  2,  3,  4,  5,  6,  7,
    /* wordlen table 3 - 8 entries */
    0,  1,  7,  2,  5,  6,  3,  4,
    /* code table 3    - 8 entries */
    0,  1,  2,  3,  6,  7,  4,  5,
    /* wordlen table 4 - 8 entries */
    0,  1,  7,  2,  3,  6,  4,  5,
    /* code table 4    - 8 entries */
    0,  1,  2,  3,  4,  5,  6,  7,
};

/** VLC tables for scale factor indexes */
static const uint8_t atrac3p_sf_cbs[][12] = {
    {  0,  1,  4,  2,  0,  0,  0,  7, 50,  0,  0,  0 },
    {  0,  1,  4,  2,  0,  0,  0,  7, 50,  0,  0,  0 },
    {  1,  0,  2,  0,  4,  0,  2,  1, 54,  0,  0,  0 },
    {  0,  1,  4,  0,  4,  0,  3,  0, 52,  0,  0,  0 },
    {  0,  1,  4,  2,  0,  8,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  4,  2,  0,  8,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  2,  2,  2,  0,  8,  0,  0,  0,  0,  0 },
    {  0,  1,  4,  2,  2,  2,  4,  0,  0,  0,  0,  0 },
};

static const uint8_t atrac3p_sf_xlats[] = {
    /* Scale factor index 1 - 64 entries */
     0,  1, 61, 62, 63,  2, 60,  3,  4,  5,  6, 57, 58, 59,  7,  8,
     9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
    /* Scale factor index 2 - 64 entries */
     0,  1,  2, 62, 63,  3, 61,  4,  5,  6, 57, 58, 59, 60,  7,  8,
     9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
    /* Scale factor index 3 - 64 entries */
     0,  1, 63,  2,  3, 61, 62,  4, 60, 59,  5,  6,  7,  8,  9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    /* Scale factor index 4 - 64 entries */
     0,  1,  2, 62, 63,  3,  4, 60, 61,  5, 58, 59,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
    42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    /* Scale factor index 5 - 15 entries */
     0,  1, 13, 14, 15,  2, 12,  3,  4,  5,  6,  7,  9, 10, 11,
    /* Scale factor index 6 - 15 entries */
     0,  1,  2, 14, 15,  3, 13,  4,  5,  6,  7,  9, 10, 11, 12,
    /* Scale factor index 7 - 15 entries */
     0,  1, 15,  2, 14,  3, 13,  4,  5,  6,  7,  9, 10, 11, 12,
    /* Scale factor index 8 - 15 entries */
     0,  1,  2, 14, 15,  3, 13,  4, 12,  5, 11,  6,  7,  9, 10,
};

/* weights for quantized word lengths */
static const int8_t atrac3p_wl_weights[6][32] = {
    { 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0 },
    { 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 6, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 2, 2, 1, 1,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }
};

/* weights for quantized scale factors
 * sf_weights[i] = i / (tab_idx + 1)
 * where tab_idx = [1,2] */
static const int8_t atrac3p_sf_weights[2][32] = {
    { 0, 0, 1, 1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,
      8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15 },
    { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4,  4,  5,
      5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10 }
};

/** Ungroup table for word length segments.
 *  Numbers in this table tell which coeff belongs to which segment. */
static const uint8_t atrac3p_qu_num_to_seg[32] = {
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,
    5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9, 9
};

/** Map quant unit number to subband number */
static const uint8_t atrac3p_qu_to_subband[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1,  1,  1,  2,  2,  2, 2,
    3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};

/** Map subband number to number of power compensation groups */
static const int atrac3p_subband_to_num_powgrps[16] = {
    1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5
};

/** 3D base shape tables. The values are grouped together as follows:
 *  [num_start_values = 8][num_shape_tables = 16][num_seg_coeffs = 9]
 *  For each of the 8 start values there are 16 different shapes each
 *  9 coefficients long. */
static const int8_t atrac3p_wl_shapes[8][16][9] = {
    { {  0,  0,  0,  0,  0,  0,  0, -2, -1 },
      {  0,  0,  0,  0,  0,  0,  0, -5, -1 },
      {  0,  0,  0, -7,  0,  0,  0,  0,  0 },
      {  0,  0,  0,  0,  0, -7,  0,  0,  0 },
      {  0,  0,  0,  0,  0,  0, -5,  0,  0 },
      {  0,  0,  0,  0, -5,  0,  0,  0,  0 },
      { -7, -7,  0,  0,  0,  0,  0,  0,  0 },
      {  0, -7,  0,  0,  0,  0,  0,  0,  0 },
      { -2, -2, -5,  0,  0,  0,  0,  0,  0 },
      {  0,  0,  0, -2, -5,  0,  0,  0,  0 },
      {  0,  0,  0,  0,  0, -2, -5,  0,  0 },
      {  0,  0,  0, -5,  0,  0,  0,  0,  0 },
      {  0, -2, -7, -2,  0,  0,  0,  0,  0 },
      {  0,  0,  0,  0, -2, -5,  0,  0,  0 },
      {  0,  0,  0, -5, -5,  0,  0,  0,  0 },
      {  0,  0,  0, -5, -2,  0,  0,  0,  0 } },
    { { -1, -5, -3, -2, -1, -1,  0,  0,  0 },
      { -2, -5, -3, -3, -2, -1, -1,  0,  0 },
      {  0, -1, -1, -1,  0,  0,  0,  0,  0 },
      { -1, -3,  0,  0,  0,  0,  0,  0,  0 },
      { -1, -2,  0,  0,  0,  0,  0,  0,  0 },
      { -1, -3, -1,  0,  0,  0,  0,  1,  1 },
      { -1, -5, -3, -3, -2, -1,  0,  0,  0 },
      { -1, -1, -4, -2, -2, -1, -1,  0,  0 },
      { -1, -1, -3, -2, -3, -1, -1, -1,  0 },
      { -1, -4, -2, -3, -1,  0,  0,  0,  0 },
      {  0, -1, -2, -2, -1, -1,  0,  0,  0 },
      {  0, -2, -1,  0,  0,  0,  0,  0,  0 },
      { -1, -1,  0,  0,  0,  0,  0,  0,  0 },
      { -1, -1, -3, -2, -2, -1, -1, -1,  0 },
      {  0,  0,  0,  0,  0,  0,  0,  0,  0 },
      {  0, -1, -3, -2, -2, -1, -1, -1,  0 }, },
    { { -1, -2,  0,  1,  1,  1,  1,  1,  1 },
      {  0, -1,  1,  1,  1,  1,  1,  1,  1 },
      {  0, -2,  1,  1,  1,  1,  1,  1,  1 },
      {  0, -2,  0,  1,  1,  1,  1,  1,  1 },
      { -1, -1,  0,  1,  1,  1,  1,  1,  1 },
      {  0,  0, -1,  0,  1,  1,  1,  1,  1 },
      { -1, -1,  1,  1,  1,  1,  1,  1,  1 },
      {  0,  0, -1,  1,  1,  1,  1,  1,  1 },
      {  0, -1,  0,  1,  1,  1,  1,  1,  1 },
      { -1, -1, -1,  1,  1,  1,  1,  1,  1 },
      {  0,  0,  0,  0,  1,  1,  1,  1,  1 },
      {  0,  0,  0,  1,  1,  1,  1,  1,  1 },
      {  0, -1, -1,  1,  1,  1,  1,  1,  1 },
      {  0,  1,  0,  1,  1,  1,  1,  1,  1 },
      {  0, -3, -2,  1,  1,  1,  1,  2,  2 },
      { -3, -5, -3,  2,  2,  2,  2,  2,  2 }, },
    { { -1, -2,  0,  2,  2,  2,  2,  2,  2 },
      { -1, -2,  0,  1,  2,  2,  2,  2,  2 },
      {  0, -2,  0,  2,  2,  2,  2,  2,  2 },
      { -1,  0,  1,  2,  2,  2,  2,  2,  2 },
      {  0,  0,  1,  2,  2,  2,  2,  2,  2 },
      {  0, -2,  0,  1,  2,  2,  2,  2,  2 },
      {  0, -1,  1,  2,  2,  2,  2,  2,  2 },
      { -1, -1,  0,  2,  2,  2,  2,  2,  2 },
      { -1, -1,  0,  1,  2,  2,  2,  2,  2 },
      { -1, -2, -1,  2,  2,  2,  2,  2,  2 },
      {  0, -1,  0,  2,  2,  2,  2,  2,  2 },
      {  1,  1,  0,  1,  2,  2,  2,  2,  2 },
      {  0,  1,  2,  2,  2,  2,  2,  2,  2 },
      {  1,  0,  0,  1,  2,  2,  2,  2,  2 },
      {  0,  0,  0,  1,  2,  2,  2,  2,  2 },
      { -1, -1, -1,  1,  2,  2,  2,  2,  2 }, },
    { {  0,  1,  2,  3,  3,  3,  3,  3,  3 },
      {  1,  1,  2,  3,  3,  3,  3,  3,  3 },
      { -1,  0,  1,  2,  3,  3,  3,  3,  3 },
      {  0,  0,  2,  3,  3,  3,  3,  3,  3 },
      { -1,  0,  1,  3,  3,  3,  3,  3,  3 },
      {  0,  0,  1,  3,  3,  3,  3,  3,  3 },
      {  1,  2,  3,  3,  3,  3,  3,  3,  3 },
      {  1,  2,  2,  3,  3,  3,  3,  3,  3 },
      {  0,  1,  1,  3,  3,  3,  3,  3,  3 },
      {  0,  0,  1,  2,  3,  3,  3,  3,  3 },
      { -1,  1,  2,  3,  3,  3,  3,  3,  3 },
      { -1,  0,  2,  3,  3,  3,  3,  3,  3 },
      {  2,  2,  3,  3,  3,  3,  3,  3,  3 },
      {  1,  1,  3,  3,  3,  3,  3,  3,  3 },
      {  0,  2,  3,  3,  3,  3,  3,  3,  3 },
      {  0,  1,  1,  2,  3,  3,  3,  3,  3 }, },
    { {  0,  1,  2,  3,  4,  4,  4,  4,  4 },
      {  1,  2,  3,  4,  4,  4,  4,  4,  4 },
      {  0,  0,  2,  3,  4,  4,  4,  4,  4 },
      {  1,  1,  2,  4,  4,  4,  4,  4,  4 },
      {  0,  1,  2,  4,  4,  4,  4,  4,  4 },
      { -1,  0,  1,  3,  4,  4,  4,  4,  4 },
      {  0,  0,  1,  3,  4,  4,  4,  4,  4 },
      {  1,  1,  2,  3,  4,  4,  4,  4,  4 },
      {  0,  1,  1,  3,  4,  4,  4,  4,  4 },
      {  2,  2,  3,  4,  4,  4,  4,  4,  4 },
      {  1,  1,  3,  4,  4,  4,  4,  4,  4 },
      {  1,  2,  2,  4,  4,  4,  4,  4,  4 },
      { -1,  0,  2,  3,  4,  4,  4,  4,  4 },
      {  0,  1,  3,  4,  4,  4,  4,  4,  4 },
      {  1,  2,  2,  3,  4,  4,  4,  4,  4 },
      {  0,  2,  3,  4,  4,  4,  4,  4,  4 }, },
    { {  1,  2,  3,  4,  5,  5,  5,  5,  5 },
      {  0,  1,  2,  3,  4,  5,  5,  5,  5 },
      {  0,  1,  2,  3,  5,  5,  5,  5,  5 },
      {  1,  1,  3,  4,  5,  5,  5,  5,  5 },
      {  1,  1,  2,  4,  5,  5,  5,  5,  5 },
      {  1,  2,  2,  4,  5,  5,  5,  5,  5 },
      {  1,  1,  2,  3,  5,  5,  5,  5,  5 },
      {  2,  2,  3,  4,  5,  5,  5,  5,  5 },
      {  0,  1,  2,  4,  5,  5,  5,  5,  5 },
      {  2,  2,  3,  5,  5,  5,  5,  5,  5 },
      {  1,  2,  3,  5,  5,  5,  5,  5,  5 },
      {  0,  1,  3,  4,  5,  5,  5,  5,  5 },
      {  1,  2,  2,  3,  5,  5,  5,  5,  5 },
      {  2,  3,  4,  5,  5,  5,  5,  5,  5 },
      {  0,  2,  3,  4,  5,  5,  5,  5,  5 },
      {  1,  1,  1,  3,  4,  5,  5,  5,  5 }, },
    { {  1,  2,  3,  4,  5,  5,  5,  6,  6 },
      {  1,  2,  3,  4,  5,  6,  6,  6,  6 },
      {  2,  3,  4,  5,  6,  6,  6,  6,  6 },
      {  1,  2,  3,  4,  6,  6,  6,  6,  6 },
      {  2,  2,  3,  4,  5,  5,  5,  6,  6 },
      {  1,  2,  3,  4,  5,  5,  6,  6,  6 },
      {  2,  2,  3,  4,  6,  6,  6,  6,  6 },
      {  2,  2,  3,  4,  5,  6,  6,  6,  6 },
      {  2,  2,  4,  5,  6,  6,  6,  6,  6 },
      {  2,  2,  3,  5,  6,  6,  6,  6,  6 },
      {  1,  2,  3,  5,  6,  6,  6,  6,  6 },
      {  2,  3,  3,  5,  6,  6,  6,  6,  6 },
      {  1,  2,  4,  5,  6,  6,  6,  6,  6 },
      {  2,  2,  3,  4,  5,  5,  6,  6,  6 },
      {  2,  3,  3,  4,  6,  6,  6,  6,  6 },
      {  1,  3,  4,  5,  6,  6,  6,  6,  6 } }
};

/** 2D base shape tables for scale factor coding.
 *  The values are grouped together as follows:
 *  [num_shape_tables = 64][num_seg_coeffs = 9] */
static const int8_t atrac3p_sf_shapes[64][9] = {
    { -3, -2, -1,  0,  3,  5,  6,  8, 40 },
    { -3, -2,  0,  1,  7,  9, 11, 13, 20 },
    { -1,  0,  0,  1,  6,  8, 10, 13, 41 },
    {  0,  0,  0,  2,  5,  5,  6,  8, 14 },
    {  0,  0,  0,  2,  6,  7,  8, 11, 47 },
    {  0,  0,  1,  2,  5,  7,  8, 10, 32 },
    {  0,  0,  1,  3,  8, 10, 12, 14, 47 },
    {  0,  0,  2,  4,  9, 10, 12, 14, 40 },
    {  0,  0,  3,  5,  9, 10, 12, 14, 22 },
    {  0,  1,  3,  5, 10, 14, 18, 22, 31 },
    {  0,  2,  5,  6, 10, 10, 10, 12, 46 },
    {  0,  2,  5,  7, 12, 14, 15, 18, 44 },
    {  1,  1,  4,  5,  7,  7,  8,  9, 15 },
    {  1,  2,  2,  2,  4,  5,  7,  9, 26 },
    {  1,  2,  2,  3,  6,  7,  7,  8, 47 },
    {  1,  2,  2,  3,  6,  8, 10, 13, 22 },
    {  1,  3,  4,  7, 13, 17, 21, 24, 41 },
    {  1,  4,  0,  4, 10, 12, 13, 14, 17 },
    {  2,  3,  3,  3,  6,  8, 10, 13, 48 },
    {  2,  3,  3,  4,  9, 12, 14, 17, 47 },
    {  2,  3,  3,  5, 10, 12, 14, 17, 25 },
    {  2,  3,  5,  7,  8,  9,  9,  9, 13 },
    {  2,  3,  5,  9, 16, 21, 25, 28, 33 },
    {  2,  4,  5,  8, 12, 14, 17, 19, 26 },
    {  2,  4,  6,  8, 12, 13, 13, 15, 20 },
    {  2,  4,  7, 12, 20, 26, 30, 32, 35 },
    {  3,  3,  5,  6, 12, 14, 16, 19, 34 },
    {  3,  4,  4,  5,  7,  9, 10, 11, 48 },
    {  3,  4,  5,  6,  8,  9, 10, 11, 16 },
    {  3,  5,  5,  5,  7,  9, 10, 13, 35 },
    {  3,  5,  5,  7, 10, 12, 13, 15, 49 },
    {  3,  5,  7,  7,  8,  7,  9, 12, 21 },
    {  3,  5,  7,  8, 12, 14, 15, 15, 24 },
    {  3,  5,  7, 10, 16, 21, 24, 27, 44 },
    {  3,  5,  8, 14, 21, 26, 28, 29, 42 },
    {  3,  6, 10, 13, 18, 19, 20, 22, 27 },
    {  3,  6, 11, 16, 24, 27, 28, 29, 31 },
    {  4,  5,  4,  3,  4,  6,  8, 11, 18 },
    {  4,  6,  5,  6,  9, 10, 12, 14, 20 },
    {  4,  6,  7,  6,  6,  6,  7,  8, 46 },
    {  4,  6,  7,  9, 13, 16, 18, 20, 48 },
    {  4,  6,  7,  9, 14, 17, 20, 23, 31 },
    {  4,  6,  9, 11, 14, 15, 15, 17, 21 },
    {  4,  8, 13, 20, 27, 32, 35, 36, 38 },
    {  5,  6,  6,  4,  5,  6,  7,  6,  6 },
    {  5,  7,  7,  8,  9,  9, 10, 12, 49 },
    {  5,  8,  9,  9, 10, 11, 12, 13, 42 },
    {  5,  8, 10, 12, 15, 16, 17, 19, 42 },
    {  5,  8, 12, 17, 26, 31, 32, 33, 44 },
    {  5,  9, 13, 16, 20, 22, 23, 23, 35 },
    {  6,  8,  8,  7,  6,  5,  6,  8, 15 },
    {  6,  8,  8,  8,  9, 10, 12, 16, 24 },
    {  6,  8,  8,  9, 10, 10, 11, 11, 13 },
    {  6,  8, 10, 13, 19, 21, 24, 26, 32 },
    {  6,  9, 10, 11, 13, 13, 14, 16, 49 },
    {  7,  9,  9, 10, 13, 14, 16, 19, 27 },
    {  7, 10, 12, 13, 16, 16, 17, 17, 27 },
    {  7, 10, 12, 14, 17, 19, 20, 22, 48 },
    {  8,  9, 10,  9, 10, 11, 11, 11, 19 },
    {  8, 11, 12, 12, 13, 13, 13, 13, 17 },
    {  8, 11, 13, 14, 16, 17, 19, 20, 27 },
    {  8, 12, 17, 22, 26, 28, 29, 30, 33 },
    { 10, 14, 16, 19, 21, 22, 22, 24, 28 },
    { 10, 15, 17, 18, 21, 22, 23, 25, 43 }
};

static const uint8_t atrac3p_ct_restricted_to_full[2][7][4] = {
    { { 0, 5, 4, 1 },
      { 0, 1, 2, 3 },
      { 3, 0, 4, 2 },
      { 4, 0, 1, 2 },
      { 1, 0, 4, 3 },
      { 3, 0, 2, 1 },
      { 0, 3, 1, 2 } },
    { { 4, 0, 1, 2 },
      { 0, 3, 2, 1 },
      { 0, 1, 2, 3 },
      { 0, 1, 2, 4 },
      { 0, 1, 2, 3 },
      { 1, 4, 2, 0 },
      { 0, 1, 2, 3 } }
};

/** Tables for spectrum coding */

/* If the first entry of a subtable is negative, it means
 * that another VLC is to be reused. */
static const int16_t atrac3p_spectra_cbs[][12] = {
    {  1,  0,  0,  1,  7,  0, 19,  5, 13, 21,  6,  8 },
    {  0,  1,  0,  4, 11,  0,  1, 29,  6, 20,  7,  2 },
    {  0,  0,  1,  8,  0, 13, 18,  7,  2,  0,  0,  0 },
    {  0,  2,  4,  0,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  1,  3,  5,  8, 12, 23, 72, 68, 31,  2 },
    {  0,  1,  3,  2,  6,  4,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  2,  2,  2,  6, 14, 21, 13,  2,  0,  0 },
    {  1,  0,  0,  0,  8,  1, 18,  9, 22, 10, 12,  0 },
    {  0,  0,  0,  0, 16, 11, 32, 19,  1,  2,  0,  0 },
    {  1,  0,  0,  4,  2,  2,  9, 15, 12,  4,  0,  0 },
    {  0,  1,  0,  4,  3,  5, 16, 28, 34, 26,  4,  0 },
    {  0,  0,  0,  0,  9, 12, 16, 44, 98, 42,  4,  0 },
    {  0,  1,  1,  2,  2,  5,  7, 21, 54, 85, 62, 16 },
    {  0,  0,  3,  2,  5,  7, 17, 23,  6,  0,  0,  0 },
    {  1,  0,  0,  2,  6,  0,  7, 21, 15, 17,  8,  4 },
    {  0,  1,  4,  0,  4,  3,  8,  3,  2,  0,  0,  0 },
    {  0,  0,  5,  0,  4,  6, 10, 16,  8,  0,  0,  0 },
    {  0,  3,  1,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  5,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0,  3,  4, 12, 15, 34, 83, 75, 30,  0 },
    {  0,  0,  0,  3, 14, 10, 20, 16,  0,  0,  0,  0 },
    {  1,  0,  3,  1,  0,  4,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  0,  2,  2,  6, 12, 18, 19, 15,  6,  0 },
    {  0,  0,  1,  1, 13,  1, 14, 28, 33, 81, 32, 52 },
    {  1,  1,  1,  1,  2,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  0,  2,  3,  6, 19,  9, 75, 110, 0,  0 },
    {  0,  0,  1,  3,  5,  5, 13, 27, 69, 96, 35,  2 },
    {  0,  0,  0,  7,  6,  8, 22, 20,  0,  0,  0,  0 },
    {  1,  0,  0,  6,  2,  0,  0,  0, 19,  9, 24, 20 },
    {  0,  0,  1,  2, 13,  1, 31, 13, 16,  4,  0,  0 },
    {  0,  2,  3,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0,  5,  4, 12, 17, 47, 24, 12,  0,  0 },
    {  0,  2,  2,  4,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0,  0,  1, 16, 31, 36, 172, 0,  0,  0 },
    {  0,  0,  0,  5, 12,  9, 12, 15, 10,  0,  0,  0 },
    {  0,  1,  0,  6,  2,  6, 18,  4, 26,  6, 12,  0 },
    {  1,  0,  2,  2,  0,  4,  3,  8,  3,  2,  0,  0 },
    {  0,  2,  3,  2,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0,  4,  7, 12, 19, 21, 58,  0,  0,  0 },
    {  1,  1,  1,  0,  3,  2,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  1,  8,  6,  8,  8,  0,  0,  0,  0,  0 },
    {  0,  0,  1,  5,  7,  8, 16, 22,  4,  0,  0,  0 },
    {  0,  1,  0,  8,  0,  1, 16, 10, 29, 12,  4,  0 },
    {  0,  0,  5,  2,  2,  9,  5,  2,  0,  0,  0,  0 },
    {  0,  0,  1,  1, 10,  4, 16, 29, 46, 75, 74,  0 },
    {  0,  0,  0,  1,  7, 12, 36, 63,  2,  0,  0,  0 },
    {  0,  3,  0,  1,  3,  4,  4,  0,  0,  0,  0,  0 },
    {  0,  1,  2,  2,  6,  8,  6,  3,  1,  2,  0,  0 },
    {  0,  1,  1,  3,  4,  6, 13, 25, 10,  0,  0,  0 },
    {  1,  1,  2,  0,  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  0,  4,  8,  3,  8, 24, 17, 12,  4,  0 },
    {  0,  1,  1,  5,  2,  8,  7, 13,  8,  4,  0,  0 },
    {  1,  0,  0,  4,  0,  4,  5,  9, 30, 45, 21,  2 },
    {  0,  1,  3,  3,  4,  4,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  1,  3,  4,  8, 10, 36, 60, 78, 48,  8 },
    { -6 },
    {  1,  0,  0,  2,  6,  0, 11, 13, 12, 24,  4,  8 },
    {  1,  0,  0,  4,  0,  8,  4,  9, 19, 13, 13, 10 },
    {  1,  0,  0,  4,  0,  5, 12, 13, 14,  0,  0,  0 },
    {  0,  1,  0,  4,  4,  5,  9, 30, 45, 21,  2,  0 },
    {  0,  0,  1,  4,  4,  4, 12, 30, 73, 75, 22,  0 },
    { -5 },
    {  0,  0,  3,  2,  4,  8, 23, 13, 10,  0,  0,  0 },
    { -14 },
    {  0,  0,  1,  3, 12,  0, 30,  9, 18,  8,  0,  0 },
    { -9 },
    {  1,  0,  0,  4,  0,  3,  5, 16, 28, 34, 26,  4 },
    { -11 },
    {  0,  0,  0,  4,  4,  9, 13, 37, 76, 72, 39,  2 },
    { -6 },
    { -28 },
    { -22 },
    { -2 },
    { -31 },
    { -60 },
    {  0,  0,  2,  2,  4,  5, 11, 26, 67, 78, 51, 10 },
    { -6 },
    { -35 },
    {  0,  1,  0,  4,  6,  7, 10, 22, 11, 16,  4,  0 },
    {  0,  1,  0,  0,  4, 11,  8, 28, 92, 97, 13,  2 },
    { -59 },
    {  1,  0,  0,  0,  4,  6,  6, 14, 42, 63, 59, 30 },
    { -75 },
    {  1,  0,  2,  0,  2,  2,  6, 17, 14, 13,  6,  0 },
    {  1,  0,  0,  1,  7,  0, 20,  4, 10, 24,  2, 12 },
    {  1,  0,  1,  3,  2,  3,  7,  4,  4,  0,  0,  0 },
    {  0,  1,  1,  3,  4,  9, 15, 12,  4,  0,  0,  0 },
    { -66 },
    { -32 },
    { -12 },
    {  0,  1,  1,  3,  4,  6, 14, 22, 12,  0,  0,  0 },
    { -42 },
    {  1,  0,  1,  3,  2,  3,  7,  4,  4,  0,  0,  0 },
    {  1,  1,  1,  0,  4,  0,  0,  0,  0,  0,  0,  0 },
    { -17 },
    { -39 },
    {  1,  0,  2,  0,  2,  4, 11,  9,  2,  0,  0,  0 },
    { -62 },
    { -28 },
    {  1,  0,  0,  2,  3,  5, 12, 14, 18, 15,  9,  2 },
    {  1,  1,  1,  0,  4,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  1,  1,  1,  2,  0,  0,  0,  0,  0,  0,  0 },
    {  1,  0,  0,  2,  2,  2,  6, 12, 34, 92, 54, 20 },
    {  1,  0,  0,  3,  0,  3,  3, 10, 40, 85, 61, 50 },
    {  0,  1,  2,  1,  4,  7, 10, 26, 12,  0,  0,  0 },
    {  1,  0,  0,  1,  7,  0, 19,  5, 13, 23,  0, 12 },
    { -78 },
    {  1,  0,  0,  0,  1,  4,  9, 4, 103, 110, 24, 0 },
    {  1,  0,  2,  2,  2,  4,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  4,  0,  0,  0,  8, 11, 24, 53, 64, 60 },
    { -47 },
    {  0,  1,  0,  4,  6, 10, 12,  7, 15,  4,  4,  0 },
};

static const uint8_t atrac3p_spectra_xlats[] = {
    /* Table set A, code table 0, wordlen 1 - 81 entries */
    0x00, 0x03, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x50, 0xD0, 0x70,
    0xF0, 0xC4, 0x14, 0x34, 0x4C, 0x1C, 0x3C, 0x41, 0xC1, 0x31, 0x05, 0x0D,
    0xC3, 0x13, 0x07, 0x0F, 0x44, 0xCC, 0x11, 0x43, 0x33, 0x54, 0x74, 0xDC,
    0xFC, 0x71, 0x15, 0x4D, 0xCD, 0x1D, 0xD3, 0xC7, 0x37, 0x3F, 0xD4, 0xF4,
    0x5C, 0x7C, 0x51, 0xD1, 0xF1, 0x45, 0xC5, 0x35, 0xDD, 0x3D, 0x53, 0x73,
    0xF3, 0x47, 0x17, 0x77, 0x4F, 0xCF, 0x1F, 0x55, 0xF5, 0x7D, 0xD7, 0x5F,
    0xFF, 0xD5, 0x75, 0x5D, 0xFD, 0x57, 0xF7, 0xDF, 0x7F,
    /* Table set A, code table 0, wordlen 2 - 81 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x50, 0x44, 0x14, 0x54, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x90, 0x80, 0x20, 0x60, 0x84, 0x94, 0x24, 0x64,
    0x08, 0x48, 0x18, 0x58, 0x81, 0x91, 0x21, 0x85, 0x95, 0x65, 0x09, 0x49,
    0x19, 0x59, 0x02, 0x42, 0x12, 0x52, 0x06, 0x46, 0x16, 0x56, 0x88, 0x61,
    0x25, 0x29, 0x69, 0x5A, 0xA0, 0xA4, 0x98, 0x28, 0x68, 0xA1, 0xA5, 0x89,
    0x99, 0xA9, 0x82, 0x92, 0x22, 0x62, 0x96, 0x26, 0x66, 0x0A, 0x4A, 0x1A,
    0xA8, 0x86, 0xA6, 0x8A, 0x9A, 0x2A, 0x6A, 0xA2, 0xAA,
    /* Table set A, code table 0, wordlen 3 - 49 entries */
    0x00, 0x08, 0x38, 0x01, 0x09, 0x39, 0x07, 0x0F, 0x3F, 0x10, 0x30, 0x11,
    0x31, 0x02, 0x0A, 0x3A, 0x05, 0x06, 0x0E, 0x3E, 0x17, 0x37, 0x18, 0x28,
    0x19, 0x29, 0x2A, 0x32, 0x03, 0x0B, 0x33, 0x3B, 0x0D, 0x15, 0x3D, 0x16,
    0x1E, 0x36, 0x1F, 0x2F, 0x12, 0x1A, 0x13, 0x2B, 0x1D, 0x35, 0x2E, 0x1B,
    0x2D,
    /* Table set A, code table 0, wordlen 4 - 6 entries */
    0x01, 0x02, 0x00, 0x03, 0x04, 0x05,
    /* Table set A, code table 0, wordlen 5 - 225 entries */
    0x00, 0x10, 0xF0, 0x01, 0x11, 0xF1, 0x0F, 0x1F, 0xFF, 0x20, 0xE0, 0xE1,
    0x02, 0xF2, 0x0E, 0x1E, 0x2F, 0x30, 0xD0, 0x21, 0x12, 0x22, 0xE2, 0x03,
    0x0D, 0x2E, 0xEE, 0xFE, 0xEF, 0x40, 0xC0, 0x31, 0xC1, 0xD1, 0x32, 0xD2,
    0x13, 0x23, 0xE3, 0xF3, 0x04, 0xF4, 0x0C, 0x1C, 0x1D, 0x2D, 0xED, 0xFD,
    0x3E, 0xDE, 0x3F, 0xDF, 0x50, 0x60, 0x70, 0x90, 0xA0, 0xB0, 0x41, 0x51,
    0x61, 0x71, 0x91, 0xA1, 0xB1, 0x42, 0x62, 0x92, 0xA2, 0xC2, 0x33, 0xC3,
    0xD3, 0x14, 0x24, 0x34, 0xD4, 0xE4, 0x05, 0x15, 0xF5, 0x06, 0x16, 0x26,
    0xE6, 0xF6, 0x07, 0x17, 0xE7, 0xF7, 0x09, 0x19, 0x29, 0xF9, 0x0A, 0x1A,
    0x2A, 0xEA, 0xFA, 0x0B, 0x1B, 0xFB, 0x2C, 0x3C, 0xDC, 0xEC, 0xFC, 0x3D,
    0x4D, 0xCD, 0xDD, 0x4E, 0x6E, 0x7E, 0xAE, 0xCE, 0x4F, 0x5F, 0x6F, 0x7F,
    0x9F, 0xAF, 0xBF, 0xCF, 0x52, 0x72, 0xB2, 0x43, 0x53, 0x63, 0x73, 0x93,
    0xA3, 0xB3, 0x44, 0x64, 0x74, 0x94, 0xA4, 0xB4, 0xC4, 0x25, 0x35, 0xA5,
    0xC5, 0xD5, 0xE5, 0x36, 0x46, 0xB6, 0xC6, 0xD6, 0x27, 0x37, 0x47, 0xB7,
    0xC7, 0xD7, 0x39, 0x49, 0x59, 0xC9, 0xD9, 0xE9, 0x3A, 0x4A, 0x5A, 0xCA,
    0xDA, 0x2B, 0x3B, 0x4B, 0x6B, 0x7B, 0xDB, 0xEB, 0x4C, 0x5C, 0x6C, 0x7C,
    0x9C, 0xAC, 0xCC, 0x5D, 0x6D, 0x7D, 0x9D, 0xAD, 0xBD, 0x5E, 0x9E, 0xBE,
    0x54, 0x45, 0x55, 0x65, 0x75, 0x95, 0xB5, 0x56, 0x66, 0x76, 0x96, 0xA6,
    0x57, 0x67, 0x97, 0xA7, 0x69, 0x79, 0xA9, 0xB9, 0x6A, 0x7A, 0x9A, 0xAA,
    0xBA, 0x5B, 0x9B, 0xAB, 0xBB, 0xCB, 0xBC, 0x77, 0x99,
    /* Table set A, code table 0, wordlen 6 - 16 entries */
    0x01, 0x00, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0D, 0x0E,
    0x0A, 0x0B, 0x0C, 0x0F,
    /* Table set A, code table 0, wordlen 7 - 63 entries */
    0x00, 0x01, 0x3F, 0x02, 0x3E, 0x03, 0x3D, 0x04, 0x05, 0x06, 0x3A, 0x3B,
    0x3C, 0x07, 0x08, 0x09, 0x0A, 0x1A, 0x1B, 0x1C, 0x24, 0x25, 0x26, 0x36,
    0x37, 0x38, 0x39, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x19, 0x1D, 0x1E,
    0x1F, 0x21, 0x22, 0x23, 0x27, 0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35,
    0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x29, 0x2A, 0x2B, 0x2C, 0x2D,
    0x2E, 0x18, 0x28,
    /* Table set A, code table 1, wordlen 1 - 81 entries */
    0x00, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x03, 0xD0, 0x50, 0x70,
    0xF0, 0xC4, 0x34, 0x4C, 0xCC, 0x1C, 0x41, 0xC1, 0x31, 0x05, 0x0D, 0x43,
    0xC3, 0x13, 0x07, 0x0F, 0x44, 0x14, 0x74, 0xDC, 0x3C, 0x11, 0x1D, 0x33,
    0x37, 0x54, 0xD4, 0xF4, 0x5C, 0x7C, 0xFC, 0xD1, 0x71, 0xF1, 0x15, 0x35,
    0x4D, 0xCD, 0xDD, 0x3D, 0xD3, 0x73, 0x47, 0xC7, 0x17, 0x77, 0x3F, 0x51,
    0x45, 0xC5, 0x55, 0x53, 0xF3, 0x4F, 0xCF, 0x1F, 0xFF, 0xD5, 0x75, 0xF5,
    0x5D, 0x7D, 0xFD, 0x57, 0xD7, 0xF7, 0x5F, 0xDF, 0x7F,
    /* Table set A, code table 1, wordlen 2 - 81 entries */
    0x00, 0x40, 0x10, 0x50, 0x04, 0x44, 0x14, 0x54, 0x01, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x90, 0x94, 0x58, 0x91, 0x95, 0x19, 0x59, 0x06,
    0x46, 0x16, 0x56, 0x80, 0x60, 0x84, 0x24, 0x64, 0xA4, 0x08, 0x48, 0x18,
    0x68, 0x81, 0x21, 0x61, 0xA1, 0x85, 0x25, 0x65, 0xA5, 0x09, 0x49, 0x99,
    0x69, 0xA9, 0x02, 0x42, 0x12, 0x52, 0x96, 0x26, 0x66, 0x1A, 0x5A, 0x20,
    0xA0, 0x88, 0x98, 0x28, 0xA8, 0x89, 0x29, 0x82, 0x92, 0x22, 0x62, 0x86,
    0xA6, 0x0A, 0x4A, 0x9A, 0x6A, 0xAA, 0xA2, 0x8A, 0x2A,
    /* Table set A, code table 1, wordlen 3 - 49 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x39, 0x0F, 0x09, 0x3F, 0x10, 0x30, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x3E, 0x17, 0x18, 0x28, 0x11, 0x29, 0x0A, 0x32,
    0x03, 0x0B, 0x3B, 0x05, 0x0D, 0x3D, 0x16, 0x1F, 0x37, 0x19, 0x12, 0x1A,
    0x2A, 0x13, 0x33, 0x15, 0x35, 0x1E, 0x2E, 0x36, 0x2F, 0x1B, 0x2B, 0x1D,
    0x2D,
    /* Table set A, code table 1, wordlen 4 - 121 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x11, 0x02,
    0x0E, 0x30, 0x50, 0xB0, 0xD0, 0x21, 0xE1, 0x12, 0xF2, 0x03, 0x05, 0x0B,
    0x0D, 0x1E, 0xFE, 0x2F, 0xEF, 0x40, 0xC0, 0x31, 0x51, 0xB1, 0xC1, 0xD1,
    0x22, 0x52, 0xE2, 0x13, 0xF3, 0x04, 0x15, 0xF5, 0x1B, 0xEB, 0xFB, 0x0C,
    0x1D, 0xFD, 0x2E, 0x5E, 0xEE, 0x3F, 0x5F, 0xBF, 0xDF, 0x41, 0x32, 0x42,
    0xB2, 0xD2, 0x23, 0x53, 0xB3, 0xE3, 0x14, 0x24, 0xE4, 0xF4, 0x25, 0x35,
    0xD5, 0xE5, 0x2B, 0x3B, 0xDB, 0x1C, 0x2C, 0xBC, 0xEC, 0xFC, 0x2D, 0xBD,
    0xED, 0x3E, 0x4E, 0xBE, 0xDE, 0x4F, 0xCF, 0xC2, 0x33, 0x43, 0xC3, 0xD3,
    0x34, 0x44, 0x54, 0xB4, 0xD4, 0x45, 0x55, 0xC5, 0x4B, 0xCB, 0x3C, 0x4C,
    0x5C, 0xCC, 0xDC, 0x3D, 0x4D, 0x5D, 0xCD, 0xDD, 0xCE, 0xC4, 0xB5, 0x5B,
    0xBB,
    /* Table set A, code table 1, wordlen 5 - 225 entries */
    0x00, 0x10, 0xF0, 0x01, 0x11, 0xF1, 0x0F, 0x1F, 0xFF, 0x20, 0xE0, 0x21,
    0xE1, 0x02, 0x12, 0xF2, 0x0E, 0x1E, 0xFE, 0x2F, 0xEF, 0x30, 0xD0, 0x31,
    0xD1, 0x22, 0xE2, 0x03, 0x13, 0xF3, 0x0D, 0x1D, 0xFD, 0x2E, 0xEE, 0x3F,
    0xDF, 0x40, 0x60, 0x70, 0x90, 0xA0, 0xC0, 0x41, 0xC1, 0x32, 0x42, 0xC2,
    0xD2, 0x23, 0x33, 0xD3, 0xE3, 0x04, 0x14, 0x24, 0xE4, 0xF4, 0x06, 0x16,
    0xF6, 0x07, 0x09, 0x0A, 0x1A, 0xFA, 0x0C, 0x1C, 0x2C, 0xEC, 0xFC, 0x2D,
    0x3D, 0xDD, 0xED, 0x3E, 0x4E, 0xCE, 0xDE, 0x4F, 0xCF, 0x50, 0xB0, 0x51,
    0x61, 0x71, 0x91, 0xA1, 0xB1, 0x52, 0x62, 0x72, 0x92, 0xA2, 0xB2, 0x43,
    0x53, 0x63, 0x73, 0x93, 0xA3, 0xC3, 0x34, 0x44, 0x64, 0xA4, 0xC4, 0xD4,
    0x05, 0x15, 0x25, 0x35, 0xD5, 0xE5, 0xF5, 0x26, 0x36, 0x46, 0xC6, 0xD6,
    0xE6, 0x17, 0x27, 0x37, 0xC7, 0xD7, 0xE7, 0xF7, 0x19, 0x29, 0x39, 0xC9,
    0xD9, 0xE9, 0xF9, 0x2A, 0x3A, 0x4A, 0x5A, 0xCA, 0xDA, 0xEA, 0x0B, 0x1B,
    0x2B, 0x3B, 0xCB, 0xDB, 0xEB, 0xFB, 0x3C, 0x4C, 0x6C, 0x7C, 0x9C, 0xAC,
    0xBC, 0xCC, 0xDC, 0x4D, 0x5D, 0x6D, 0x7D, 0x9D, 0xAD, 0xBD, 0xCD, 0x5E,
    0x6E, 0x7E, 0x9E, 0xAE, 0xBE, 0x5F, 0x6F, 0x7F, 0x9F, 0xAF, 0xBF, 0xB3,
    0x54, 0x74, 0x94, 0xB4, 0x45, 0x55, 0x65, 0x75, 0x95, 0xA5, 0xB5, 0xC5,
    0x56, 0x66, 0x76, 0x96, 0xA6, 0xB6, 0x47, 0x57, 0x67, 0xA7, 0xB7, 0x49,
    0x59, 0x69, 0xA9, 0xB9, 0x6A, 0x7A, 0x9A, 0xAA, 0xBA, 0x4B, 0x5B, 0x6B,
    0x7B, 0x9B, 0xAB, 0xBB, 0x5C, 0x77, 0x97, 0x79, 0x99,
    /* Table set A, code table 1, wordlen 6 - 256 entries */
    0x00, 0x01, 0x10, 0x11, 0x21, 0x12, 0x20, 0x31, 0x02, 0x22, 0x13, 0x30,
    0x41, 0x32, 0x03, 0x23, 0x14, 0x24, 0x40, 0x51, 0x61, 0xD1, 0xE1, 0x42,
    0x52, 0xD2, 0x33, 0x43, 0xD3, 0x04, 0x34, 0x05, 0x15, 0x25, 0x16, 0x1D,
    0x2D, 0x1E, 0x2E, 0x50, 0x60, 0xD0, 0xE0, 0xF0, 0x71, 0x81, 0xF1, 0x62,
    0x72, 0xE2, 0xF2, 0x53, 0x63, 0xE3, 0xF3, 0x44, 0x54, 0xD4, 0xE4, 0xF4,
    0x35, 0x45, 0x55, 0xD5, 0xE5, 0xF5, 0x06, 0x26, 0x36, 0xD6, 0x07, 0x17,
    0x27, 0x37, 0xD7, 0x18, 0x28, 0x1C, 0x0D, 0x3D, 0x4D, 0x5D, 0x6D, 0x8D,
    0x0E, 0x3E, 0x4E, 0x5E, 0x0F, 0x1F, 0x2F, 0x3F, 0x5F, 0x70, 0x80, 0x90,
    0xC0, 0x91, 0xA1, 0xB1, 0xC1, 0x82, 0x92, 0xA2, 0xC2, 0x73, 0x83, 0x93,
    0xA3, 0xC3, 0x64, 0x74, 0x84, 0x94, 0xA4, 0xC4, 0x65, 0x75, 0x85, 0x46,
    0x56, 0x66, 0xC6, 0xE6, 0xF6, 0x47, 0x57, 0xE7, 0xF7, 0x08, 0x38, 0x48,
    0x58, 0x68, 0xD8, 0xE8, 0xF8, 0x09, 0x19, 0x29, 0x39, 0x59, 0xD9, 0xE9,
    0xF9, 0x1A, 0x2A, 0x3A, 0xDA, 0xEA, 0xFA, 0x1B, 0x2B, 0xDB, 0xEB, 0xFB,
    0x0C, 0x2C, 0x3C, 0xDC, 0xEC, 0x7D, 0x9D, 0xAD, 0xBD, 0xCD, 0x6E, 0x7E,
    0x8E, 0x9E, 0xAE, 0xBE, 0xCE, 0x4F, 0x6F, 0x7F, 0x8F, 0xAF, 0xA0, 0xB2,
    0xB3, 0xB4, 0x95, 0xA5, 0xB5, 0xC5, 0x76, 0x86, 0x96, 0xA6, 0xB6, 0x67,
    0x77, 0x87, 0x97, 0xC7, 0x78, 0x88, 0x98, 0xC8, 0x49, 0x69, 0x79, 0x89,
    0x99, 0xC9, 0x0A, 0x4A, 0x5A, 0x6A, 0x7A, 0xCA, 0x0B, 0x3B, 0x4B, 0x5B,
    0x6B, 0xCB, 0x4C, 0x5C, 0x6C, 0x7C, 0x8C, 0x9C, 0xAC, 0xBC, 0xCC, 0xFC,
    0xDD, 0xED, 0xFD, 0xDE, 0xEE, 0xFE, 0x9F, 0xBF, 0xCF, 0xDF, 0xEF, 0xFF,
    0xB0, 0xA7, 0xB7, 0xA8, 0xB8, 0xA9, 0xB9, 0x8A, 0x9A, 0xAA, 0xBA, 0x7B,
    0x8B, 0x9B, 0xAB, 0xBB,
    /* Table set A, code table 1, wordlen 7 - 63 entries */
    0x00, 0x01, 0x3F, 0x02, 0x3E, 0x03, 0x04, 0x3B, 0x3C, 0x3D, 0x05, 0x06,
    0x07, 0x08, 0x38, 0x39, 0x3A, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x1A,
    0x1B, 0x24, 0x25, 0x26, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x0F, 0x10,
    0x11, 0x12, 0x13, 0x14, 0x15, 0x19, 0x1C, 0x1D, 0x1E, 0x1F, 0x21, 0x22,
    0x23, 0x27, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x16, 0x17, 0x18,
    0x28, 0x29, 0x2A,
    /* Table set A, code table 2, wordlen 1 - 81 entries */
    0x00, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x03, 0xD0, 0x70, 0x34,
    0x1C, 0x0D, 0x13, 0x07, 0x50, 0xF0, 0x44, 0xC4, 0x14, 0x74, 0x4C, 0xCC,
    0xDC, 0x3C, 0x41, 0xC1, 0x11, 0x31, 0x05, 0x1D, 0x43, 0xC3, 0x33, 0x37,
    0x0F, 0x54, 0xF4, 0xFC, 0xD1, 0x71, 0x15, 0x4D, 0xCD, 0xDD, 0xD3, 0x73,
    0x47, 0xC7, 0x77, 0x3F, 0xD4, 0x5C, 0x7C, 0x51, 0xF1, 0x45, 0xC5, 0x55,
    0x35, 0x3D, 0x53, 0xF3, 0x17, 0x4F, 0xCF, 0x1F, 0xFF, 0x75, 0xF5, 0x5D,
    0x7D, 0xD7, 0xF7, 0x5F, 0xDF, 0xD5, 0xFD, 0x57, 0x7F,
    /* Table set A, code table 2, wordlen 2 - 25 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x09, 0x39, 0x0F, 0x3F, 0x10, 0x02, 0x06,
    0x30, 0x11, 0x31, 0x0A, 0x3A, 0x0E, 0x17, 0x37, 0x32, 0x16, 0x3E, 0x12,
    0x36,
    /* Table set A, code table 2, wordlen 3 - 49 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x09, 0x39, 0x0F, 0x3F, 0x10, 0x30, 0x02,
    0x3A, 0x06, 0x0E, 0x18, 0x28, 0x11, 0x31, 0x0A, 0x03, 0x05, 0x3E, 0x17,
    0x37, 0x19, 0x29, 0x12, 0x2A, 0x32, 0x0B, 0x33, 0x3B, 0x0D, 0x15, 0x3D,
    0x16, 0x1E, 0x36, 0x1F, 0x2F, 0x1A, 0x13, 0x1B, 0x2B, 0x1D, 0x2D, 0x35,
    0x2E,
    /* Table set A, code table 2, wordlen 4 - 6 entries */
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    /* Table set A, code table 2, wordlen 5 - 8 entries */
    0x01, 0x00, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    /* Table set A, code table 2, wordlen 6 - 256 entries */
    0x00, 0x01, 0x11, 0x10, 0x21, 0x12, 0x22, 0x20, 0x30, 0x31, 0x41, 0x02,
    0x32, 0x03, 0x13, 0x23, 0x33, 0x14, 0x24, 0x40, 0x51, 0x61, 0x42, 0x52,
    0x43, 0x53, 0x04, 0x34, 0x44, 0x15, 0x25, 0x35, 0x16, 0x26, 0x50, 0x60,
    0x71, 0x81, 0xD1, 0x62, 0x72, 0x82, 0xD2, 0x63, 0x73, 0xD3, 0x54, 0x64,
    0x05, 0x45, 0x55, 0x65, 0x06, 0x36, 0x46, 0x56, 0x17, 0x27, 0x37, 0x47,
    0x18, 0x28, 0x38, 0x19, 0x1D, 0x2D, 0x3D, 0x1E, 0x70, 0x80, 0x90, 0xD0,
    0xE0, 0x91, 0xA1, 0xB1, 0xC1, 0xE1, 0xF1, 0x92, 0xA2, 0xC2, 0xE2, 0xF2,
    0x83, 0x93, 0xA3, 0xC3, 0xE3, 0xF3, 0x74, 0x84, 0x94, 0xA4, 0xC4, 0xD4,
    0xE4, 0xF4, 0x75, 0x85, 0x95, 0xD5, 0xE5, 0x66, 0x76, 0x86, 0xD6, 0xE6,
    0x07, 0x57, 0x67, 0x77, 0xD7, 0x08, 0x48, 0x58, 0x68, 0xD8, 0x09, 0x29,
    0x39, 0x49, 0x59, 0x69, 0x1A, 0x2A, 0x3A, 0x4A, 0x1B, 0x2B, 0x1C, 0x2C,
    0x3C, 0x4C, 0x0D, 0x4D, 0x5D, 0x6D, 0x7D, 0x8D, 0x0E, 0x2E, 0x3E, 0x4E,
    0x5E, 0x6E, 0x1F, 0x2F, 0x3F, 0x4F, 0x5F, 0xA0, 0xB0, 0xC0, 0xF0, 0xB2,
    0xB3, 0xB4, 0xA5, 0xB5, 0xC5, 0xF5, 0x96, 0xA6, 0xB6, 0xC6, 0xF6, 0x87,
    0x97, 0xA7, 0xB7, 0xC7, 0xE7, 0xF7, 0x78, 0x88, 0x98, 0xA8, 0xC8, 0xE8,
    0xF8, 0x79, 0x89, 0x99, 0xC9, 0xD9, 0xE9, 0xF9, 0x0A, 0x5A, 0x6A, 0x7A,
    0x8A, 0xDA, 0xEA, 0xFA, 0x0B, 0x3B, 0x4B, 0x5B, 0x6B, 0x7B, 0x8B, 0xDB,
    0x0C, 0x5C, 0x6C, 0x7C, 0x8C, 0x9C, 0xDC, 0x9D, 0xAD, 0xBD, 0xCD, 0x7E,
    0x8E, 0x9E, 0xAE, 0xBE, 0x0F, 0x6F, 0x7F, 0x8F, 0x9F, 0xAF, 0xB8, 0xA9,
    0xB9, 0x9A, 0xAA, 0xBA, 0xCA, 0x9B, 0xAB, 0xBB, 0xCB, 0xEB, 0xFB, 0xAC,
    0xBC, 0xCC, 0xEC, 0xFC, 0xDD, 0xED, 0xFD, 0xCE, 0xDE, 0xEE, 0xFE, 0xBF,
    0xCF, 0xDF, 0xEF, 0xFF,
    /* Table set A, code table 2, wordlen 7 - 63 entries */
    0x00, 0x02, 0x03, 0x01, 0x05, 0x06, 0x07, 0x09, 0x36, 0x37, 0x38, 0x3A,
    0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x04, 0x08, 0x0A, 0x0B, 0x0C, 0x0E, 0x31,
    0x34, 0x35, 0x39, 0x0D, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x16, 0x17, 0x19,
    0x1A, 0x1E, 0x27, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x32, 0x33, 0x14,
    0x15, 0x18, 0x1B, 0x1C, 0x1D, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26,
    0x28, 0x29, 0x2A,
    /* Table set A, code table 3, wordlen 1 - 9 entries */
    0x00, 0x04, 0x0C, 0x01, 0x03, 0x05, 0x0D, 0x07, 0x0F,
    /* Table set A, code table 3, wordlen 2 - 81 entries */
    0x00, 0x40, 0x01, 0x10, 0x04, 0x80, 0x50, 0x20, 0x14, 0x05, 0x02, 0x90,
    0x60, 0x44, 0x54, 0x24, 0x08, 0x18, 0x41, 0x11, 0x15, 0x09, 0x06, 0xA0,
    0x84, 0x94, 0x64, 0xA4, 0x48, 0x58, 0x28, 0x51, 0x21, 0x45, 0x55, 0x25,
    0x19, 0x12, 0x16, 0x0A, 0x1A, 0x68, 0xA8, 0x81, 0x91, 0x61, 0xA1, 0x85,
    0x95, 0x65, 0xA5, 0x49, 0x59, 0x29, 0x69, 0x42, 0x52, 0x46, 0x56, 0x2A,
    0x88, 0x98, 0x89, 0x99, 0xA9, 0x82, 0x92, 0x22, 0x62, 0x86, 0x26, 0x66,
    0x4A, 0x5A, 0x6A, 0xA2, 0x96, 0xA6, 0x8A, 0x9A, 0xAA,
    /* Table set A, code table 3, wordlen 3 - 256 entries */
    0x00, 0x10, 0x40, 0x50, 0x04, 0x44, 0x14, 0x54, 0x01, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x90, 0x20, 0x94, 0x64, 0x18, 0x21, 0x95, 0x19,
    0x69, 0x02, 0x52, 0x06, 0x46, 0x16, 0x80, 0x60, 0x84, 0xD4, 0x24, 0x08,
    0x48, 0x58, 0x68, 0x81, 0x91, 0x61, 0x85, 0x25, 0x65, 0xA5, 0x09, 0x49,
    0x59, 0x29, 0x42, 0x12, 0x56, 0x96, 0xA6, 0x0A, 0x17, 0x1B, 0xD0, 0xC4,
    0x74, 0xF4, 0x88, 0xC8, 0x28, 0xA1, 0x71, 0xC5, 0xD5, 0x75, 0x99, 0xB9,
    0x4D, 0x1D, 0x2D, 0x6D, 0x22, 0x62, 0x66, 0x4A, 0x1A, 0x9A, 0x6A, 0x8E,
    0x5E, 0x43, 0x23, 0x07, 0x47, 0x57, 0x6B, 0xC0, 0xA0, 0xE0, 0x70, 0xB0,
    0xA4, 0xE4, 0x34, 0xB4, 0x98, 0xD8, 0xA8, 0x38, 0x78, 0x0C, 0x4C, 0x1C,
    0x5C, 0x9C, 0x6C, 0x7C, 0xC1, 0xD1, 0xE1, 0x31, 0xE5, 0x35, 0xB5, 0xF5,
    0x89, 0xA9, 0x79, 0xF9, 0x0D, 0xCD, 0x9D, 0xDD, 0xAD, 0x3D, 0x7D, 0x82,
    0xC2, 0x92, 0xD2, 0xE2, 0x72, 0xF2, 0x86, 0xD6, 0xE6, 0x76, 0xB6, 0x8A,
    0x5A, 0xDA, 0xEA, 0xFA, 0x4E, 0x1E, 0x9E, 0xEE, 0x03, 0x13, 0x53, 0x97,
    0xB7, 0x0B, 0x4B, 0x8B, 0x5B, 0x9B, 0xEB, 0x7B, 0x0F, 0x4F, 0x1F, 0x5F,
    0x9F, 0x2F, 0x3F, 0xBF, 0xE8, 0xB8, 0xF8, 0x8C, 0x2C, 0x3C, 0xFC, 0xB1,
    0xC9, 0xD9, 0xE9, 0x39, 0x5D, 0xED, 0xBD, 0xA2, 0x32, 0x26, 0x36, 0x2A,
    0xAA, 0xBA, 0x0E, 0x2E, 0x6E, 0x83, 0xC3, 0x93, 0x63, 0xB3, 0xA7, 0x37,
    0x30, 0xF0, 0xCC, 0xDC, 0xAC, 0xEC, 0xBC, 0xF1, 0x8D, 0xFD, 0xB2, 0xC6,
    0xF6, 0xCA, 0x3A, 0x7A, 0xCE, 0xDE, 0xAE, 0x3E, 0x7E, 0xBE, 0xFE, 0xD3,
    0xA3, 0xE3, 0x33, 0x73, 0xF3, 0x87, 0xC7, 0xD7, 0x27, 0x67, 0xE7, 0x77,
    0xF7, 0xCB, 0xDB, 0x2B, 0xAB, 0x3B, 0xBB, 0xFB, 0x8F, 0xCF, 0xDF, 0x6F,
    0xAF, 0xEF, 0x7F, 0xFF,
    /* Table set A, code table 3, wordlen 4 - 6 entries */
    0x01, 0x00, 0x02, 0x03, 0x04, 0x05,
    /* Table set A, code table 3, wordlen 5 - 225 entries */
    0x00, 0xF0, 0x0F, 0x10, 0x01, 0xFF, 0x20, 0xE0, 0x11, 0xF1, 0x0E, 0x1F,
    0x30, 0x40, 0xD0, 0x21, 0xE1, 0x02, 0x12, 0x22, 0xE2, 0xF2, 0x03, 0x13,
    0x1E, 0x2E, 0x3E, 0xEE, 0xFE, 0x2F, 0xEF, 0xD2, 0x43, 0xF3, 0x04, 0x0D,
    0x2D, 0x3D, 0x3F, 0xDF, 0x50, 0x60, 0x70, 0x90, 0xB0, 0x31, 0x41, 0x91,
    0xA1, 0xC1, 0xD1, 0x42, 0xA2, 0xC2, 0x23, 0x33, 0xE3, 0x24, 0x34, 0xB4,
    0xD4, 0xF4, 0x05, 0x15, 0x45, 0xE5, 0x16, 0x36, 0x56, 0xA6, 0xC6, 0xD6,
    0xF6, 0x57, 0xC7, 0xF7, 0x09, 0x29, 0x49, 0x59, 0x69, 0xF9, 0x0A, 0x2A,
    0x3A, 0x4A, 0xDA, 0xEA, 0xFA, 0x0B, 0x2B, 0xAB, 0xEB, 0xFB, 0x0C, 0x1C,
    0x2C, 0x3C, 0x4C, 0x5C, 0xCC, 0xDC, 0xFC, 0x1D, 0x4D, 0x6D, 0xBD, 0xCD,
    0xED, 0xFD, 0x4E, 0x6E, 0xCE, 0xDE, 0x7F, 0xA0, 0xC0, 0x51, 0x61, 0x71,
    0xB1, 0x32, 0x52, 0x62, 0x72, 0x92, 0xB2, 0x53, 0x63, 0x73, 0x93, 0xA3,
    0xB3, 0xC3, 0xD3, 0x14, 0x44, 0x54, 0x64, 0x74, 0x94, 0xA4, 0xC4, 0xE4,
    0x25, 0x35, 0x55, 0x65, 0x75, 0x95, 0xA5, 0xB5, 0xC5, 0xD5, 0xF5, 0x06,
    0x26, 0x46, 0x66, 0x76, 0x96, 0xB6, 0xE6, 0x07, 0x17, 0x27, 0x37, 0x47,
    0x67, 0x77, 0x97, 0xA7, 0xB7, 0xD7, 0xE7, 0x19, 0x39, 0x79, 0x99, 0xA9,
    0xB9, 0xC9, 0xD9, 0xE9, 0x1A, 0x5A, 0x6A, 0x7A, 0x9A, 0xAA, 0xBA, 0xCA,
    0x1B, 0x3B, 0x4B, 0x5B, 0x6B, 0x7B, 0x9B, 0xBB, 0xCB, 0xDB, 0x6C, 0x7C,
    0x9C, 0xAC, 0xBC, 0xEC, 0x5D, 0x7D, 0x9D, 0xAD, 0xDD, 0x5E, 0x7E, 0x9E,
    0xAE, 0xBE, 0x4F, 0x5F, 0x6F, 0x9F, 0xAF, 0xBF, 0xCF,
    /* Table set A, code table 3, wordlen 6 - 256 entries */
    0x00, 0x10, 0x01, 0x11, 0x20, 0x21, 0x02, 0x12, 0x22, 0x31, 0x41, 0x32,
    0x13, 0x23, 0x30, 0x40, 0x51, 0x42, 0x03, 0x33, 0x43, 0x04, 0x14, 0x24,
    0x34, 0x15, 0x25, 0x50, 0x61, 0x71, 0xD1, 0x52, 0x62, 0x72, 0xD2, 0x53,
    0x63, 0xD3, 0x44, 0x54, 0x64, 0x05, 0x35, 0x45, 0x55, 0x16, 0x26, 0x36,
    0x46, 0x17, 0x27, 0x1D, 0x2D, 0x3D, 0x60, 0x70, 0xD0, 0x81, 0x91, 0xA1,
    0xC1, 0xE1, 0xF1, 0x82, 0x92, 0xC2, 0xE2, 0xF2, 0x73, 0x83, 0xE3, 0xF3,
    0x74, 0x84, 0xC4, 0xD4, 0xE4, 0xF4, 0x65, 0x75, 0x85, 0xD5, 0xE5, 0x06,
    0x56, 0x66, 0xD6, 0xE6, 0x07, 0x37, 0x47, 0x57, 0x67, 0xD7, 0xE7, 0x18,
    0x28, 0x38, 0x48, 0x58, 0xD8, 0x19, 0x29, 0x2A, 0x1C, 0x2C, 0x0D, 0x4D,
    0x5D, 0x6D, 0x7D, 0x8D, 0x9D, 0x1E, 0x2E, 0x3E, 0x4E, 0x5E, 0x6E, 0x7E,
    0x1F, 0x2F, 0x3F, 0x80, 0x90, 0xA0, 0xC0, 0xE0, 0xF0, 0xB1, 0xA2, 0xB2,
    0x93, 0xA3, 0xB3, 0xC3, 0x94, 0xA4, 0xB4, 0x95, 0xA5, 0xB5, 0xC5, 0xF5,
    0x76, 0x86, 0x96, 0xA6, 0xC6, 0xF6, 0x77, 0x87, 0x97, 0xA7, 0xC7, 0xF7,
    0x08, 0x68, 0x78, 0x88, 0x98, 0xC8, 0xE8, 0xF8, 0x09, 0x39, 0x49, 0x59,
    0x69, 0x79, 0x89, 0xD9, 0xE9, 0xF9, 0x0A, 0x1A, 0x3A, 0x4A, 0x5A, 0x6A,
    0xDA, 0xEA, 0xFA, 0x1B, 0x2B, 0x3B, 0x4B, 0x5B, 0xDB, 0xEB, 0xFB, 0x0C,
    0x3C, 0x4C, 0x5C, 0x6C, 0x7C, 0x8C, 0x9C, 0xDC, 0xEC, 0xAD, 0xBD, 0xCD,
    0xDD, 0xED, 0x0E, 0x8E, 0x9E, 0xAE, 0xBE, 0x0F, 0x4F, 0x5F, 0x6F, 0x7F,
    0x8F, 0x9F, 0xAF, 0xB0, 0xB6, 0xB7, 0xA8, 0xB8, 0x99, 0xA9, 0xB9, 0xC9,
    0x7A, 0x8A, 0x9A, 0xAA, 0xBA, 0xCA, 0x0B, 0x6B, 0x7B, 0x8B, 0x9B, 0xCB,
    0xAC, 0xBC, 0xCC, 0xFC, 0xFD, 0xCE, 0xDE, 0xEE, 0xFE, 0xBF, 0xCF, 0xDF,
    0xEF, 0xFF, 0xAB, 0xBB,
    /* Table set A, code table 3, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x03, 0x3D, 0x3E, 0x3F, 0x04, 0x05, 0x06, 0x3A, 0x3B,
    0x3C, 0x07, 0x08, 0x09, 0x0A, 0x36, 0x37, 0x38, 0x39, 0x0B, 0x0C, 0x0D,
    0x0E, 0x0F, 0x10, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x23, 0x24, 0x25,
    0x26, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x16, 0x17, 0x18, 0x1F, 0x21, 0x22, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C,
    0x2D, 0x2E, 0x2F,
    /* Table set A, code table 4, wordlen 1 - 81 entries */
    0x00, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x03, 0x50, 0xD0, 0x70,
    0xF0, 0xC4, 0x34, 0x4C, 0xCC, 0x1C, 0x41, 0xC1, 0x31, 0x05, 0x0D, 0x43,
    0xC3, 0x13, 0x07, 0x0F, 0x44, 0x14, 0x74, 0xDC, 0x3C, 0x11, 0x1D, 0x33,
    0x37, 0x54, 0xD4, 0xF4, 0x5C, 0x7C, 0xFC, 0xD1, 0x71, 0xF1, 0xC5, 0x15,
    0x35, 0x4D, 0xCD, 0xDD, 0x3D, 0xD3, 0x73, 0x47, 0xC7, 0x17, 0x77, 0x1F,
    0x3F, 0x51, 0x45, 0x55, 0xD5, 0x75, 0xF5, 0x5D, 0x7D, 0xFD, 0x53, 0xF3,
    0x57, 0xD7, 0xF7, 0x4F, 0xCF, 0x5F, 0xDF, 0x7F, 0xFF,
    /* Table set A, code table 4, wordlen 2 - 81 entries */
    0x00, 0x40, 0x01, 0x10, 0x50, 0x04, 0x44, 0x14, 0x54, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x59, 0x80, 0x90, 0x20, 0x60, 0x84, 0x94, 0x24,
    0x64, 0x08, 0x48, 0x18, 0x58, 0x81, 0x91, 0x21, 0x61, 0x85, 0x95, 0x25,
    0x65, 0x09, 0x49, 0x19, 0x02, 0x42, 0x12, 0x52, 0x06, 0x46, 0x16, 0x56,
    0xA0, 0xA4, 0x68, 0xA1, 0xA5, 0x99, 0x29, 0x69, 0x96, 0x66, 0x4A, 0x1A,
    0x5A, 0x88, 0x98, 0x28, 0x89, 0xA9, 0x82, 0x92, 0x22, 0x62, 0x86, 0x26,
    0xA6, 0x0A, 0x9A, 0x2A, 0x6A, 0xA8, 0xA2, 0x8A, 0xAA,
    /* Table set A, code table 4, wordlen 3 - 7 entries */
    0x00, 0x07, 0x01, 0x02, 0x06, 0x03, 0x05,
    /* Table set A, code table 4, wordlen 4 - 121 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x11, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x21,
    0xE1, 0x02, 0x12, 0xF2, 0x0E, 0x1E, 0xFE, 0x2F, 0xEF, 0x30, 0x50, 0xD0,
    0xD1, 0x22, 0xE2, 0x03, 0x13, 0xF3, 0x0D, 0x1D, 0x2D, 0xFD, 0x2E, 0xEE,
    0x3F, 0xDF, 0x40, 0xB0, 0xC0, 0x31, 0x41, 0x51, 0xB1, 0xC1, 0x32, 0xB2,
    0xC2, 0xD2, 0x23, 0xB3, 0xD3, 0xE3, 0x04, 0x14, 0xE4, 0xF4, 0x05, 0x15,
    0xD5, 0xE5, 0xF5, 0x0B, 0x1B, 0x2B, 0x3B, 0xEB, 0xFB, 0x0C, 0x1C, 0x2C,
    0xFC, 0x3D, 0x5D, 0xED, 0x3E, 0x4E, 0x5E, 0xBE, 0xDE, 0x4F, 0x5F, 0xBF,
    0xCF, 0x42, 0x52, 0x33, 0x53, 0xC3, 0x24, 0xB4, 0xD4, 0x25, 0x35, 0xC5,
    0x4B, 0xCB, 0xDB, 0x3C, 0x4C, 0x5C, 0xDC, 0xEC, 0x4D, 0xBD, 0xCD, 0xDD,
    0xCE, 0x43, 0x34, 0x44, 0x54, 0xC4, 0x45, 0x55, 0xB5, 0x5B, 0xBB, 0xBC,
    0xCC,
    /* Table set A, code table 4, wordlen 5 - 8 entries */
    0x01, 0x02, 0x00, 0x03, 0x04, 0x05, 0x06, 0x07,
    /* Table set A, code table 4, wordlen 6 - 256 entries */
    0x02, 0x00, 0x30, 0x21, 0x31, 0x41, 0x61, 0x12, 0x22, 0x42, 0x62, 0x43,
    0x53, 0x24, 0x45, 0x26, 0x27, 0x10, 0x40, 0xB0, 0x01, 0x11, 0x81, 0x32,
    0x52, 0x72, 0x92, 0x03, 0x13, 0x33, 0x63, 0x14, 0x34, 0x54, 0x64, 0x74,
    0x05, 0x15, 0x25, 0x35, 0x55, 0x65, 0x06, 0x46, 0x56, 0x57, 0x67, 0x88,
    0x20, 0x51, 0x91, 0xD1, 0xF2, 0x23, 0x83, 0x93, 0x04, 0x44, 0x84, 0x94,
    0x75, 0x85, 0xC5, 0x36, 0x66, 0x96, 0xB6, 0x07, 0x37, 0x97, 0x08, 0x28,
    0x38, 0x48, 0x68, 0x09, 0x69, 0x79, 0x0A, 0x2A, 0x1B, 0x9B, 0x2C, 0x4D,
    0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xC0, 0xD0, 0xE0, 0xF0, 0x71, 0xA1,
    0xB1, 0xC1, 0xE1, 0xF1, 0x82, 0xA2, 0xB2, 0xC2, 0xD2, 0xE2, 0x73, 0xA3,
    0xB3, 0xC3, 0xD3, 0xE3, 0xF3, 0xA4, 0xB4, 0xC4, 0xD4, 0xE4, 0xF4, 0x95,
    0xA5, 0xB5, 0xD5, 0xE5, 0xF5, 0x16, 0x76, 0x86, 0xA6, 0xC6, 0xD6, 0xE6,
    0xF6, 0x17, 0x47, 0x77, 0x87, 0xA7, 0xB7, 0xC7, 0xD7, 0xE7, 0xF7, 0x18,
    0x58, 0x78, 0x98, 0xA8, 0xB8, 0xC8, 0xD8, 0xE8, 0xF8, 0x19, 0x29, 0x39,
    0x49, 0x59, 0x89, 0x99, 0xA9, 0xB9, 0xC9, 0xD9, 0xE9, 0xF9, 0x1A, 0x3A,
    0x4A, 0x5A, 0x6A, 0x7A, 0x8A, 0x9A, 0xAA, 0xBA, 0xCA, 0xDA, 0xEA, 0xFA,
    0x0B, 0x2B, 0x3B, 0x4B, 0x5B, 0x6B, 0x7B, 0x8B, 0xAB, 0xBB, 0xCB, 0xDB,
    0xEB, 0xFB, 0x0C, 0x1C, 0x3C, 0x4C, 0x5C, 0x6C, 0x7C, 0x8C, 0x9C, 0xAC,
    0xBC, 0xCC, 0xDC, 0xEC, 0xFC, 0x0D, 0x1D, 0x2D, 0x3D, 0x5D, 0x6D, 0x7D,
    0x8D, 0x9D, 0xAD, 0xBD, 0xCD, 0xDD, 0xED, 0xFD, 0x0E, 0x1E, 0x2E, 0x3E,
    0x4E, 0x5E, 0x6E, 0x7E, 0x8E, 0x9E, 0xAE, 0xBE, 0xCE, 0xDE, 0xEE, 0xFE,
    0x0F, 0x1F, 0x2F, 0x3F, 0x4F, 0x5F, 0x6F, 0x7F, 0x8F, 0x9F, 0xAF, 0xBF,
    0xCF, 0xDF, 0xEF, 0xFF,
    /* Table set A, code table 4, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x3E, 0x3F, 0x03, 0x04, 0x05, 0x06, 0x08, 0x36, 0x38,
    0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x07, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E,
    0x35, 0x37, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x24, 0x25, 0x27,
    0x2A, 0x34, 0x16, 0x19, 0x1C, 0x23, 0x26, 0x28, 0x29, 0x2B, 0x2D, 0x2E,
    0x2F, 0x30, 0x31, 0x32, 0x33, 0x17, 0x18, 0x1A, 0x1B, 0x1D, 0x1E, 0x1F,
    0x21, 0x22, 0x2C,
    /* Table set A, code table 5, wordlen 1 - 81 entries */
    0x00, 0x40, 0xC0, 0x30, 0x04, 0x01, 0x03, 0x10, 0x0C, 0xD0, 0x70, 0x34,
    0x1C, 0x0D, 0x07, 0x50, 0xF0, 0x44, 0xC4, 0x14, 0x4C, 0xCC, 0x3C, 0x41,
    0xC1, 0x11, 0x31, 0x05, 0x43, 0xC3, 0x13, 0x33, 0x0F, 0x74, 0xDC, 0x1D,
    0x37, 0x54, 0xD4, 0xF4, 0x5C, 0x7C, 0xFC, 0xD1, 0x71, 0xF1, 0xC5, 0x15,
    0x35, 0x4D, 0xCD, 0xDD, 0x3D, 0x53, 0xD3, 0x73, 0x47, 0xC7, 0x17, 0x77,
    0x4F, 0x1F, 0x3F, 0x51, 0x45, 0x55, 0xF3, 0xCF, 0xFF, 0xD5, 0x75, 0xF5,
    0x5D, 0x7D, 0xFD, 0x57, 0xD7, 0xF7, 0x5F, 0xDF, 0x7F,
    /* Table set A, code table 5, wordlen 2 - 25 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x09, 0x39, 0x0F, 0x3F, 0x10, 0x02, 0x06,
    0x30, 0x11, 0x31, 0x0A, 0x3A, 0x0E, 0x17, 0x37, 0x32, 0x16, 0x3E, 0x12,
    0x36,
    /* Table set A, code table 5, wordlen 3 - 7 entries */
    0x00, 0x01, 0x02, 0x06, 0x07, 0x03, 0x05,
    /* Table set A, code table 5, wordlen 4 - 121 entries */
    0x00, 0x01, 0x0F, 0x1F, 0x10, 0xE0, 0xF0, 0x11, 0xF1, 0x2F, 0xFF, 0x20,
    0x21, 0xE1, 0x02, 0x12, 0xF2, 0x03, 0xF3, 0x0E, 0x2E, 0xFE, 0x3F, 0x30,
    0x40, 0xD0, 0xC1, 0xD1, 0x22, 0xC2, 0x33, 0xE3, 0x0C, 0xCC, 0x0D, 0x1D,
    0x2D, 0xFD, 0x1E, 0x3E, 0x5E, 0xEF, 0xC0, 0x52, 0xB2, 0xD2, 0x43, 0xC3,
    0xD3, 0x24, 0x45, 0xF5, 0x4B, 0x5B, 0xFB, 0x1C, 0x3D, 0xBD, 0xDD, 0xEE,
    0xBF, 0xCF, 0xDF, 0x50, 0xB0, 0x31, 0x41, 0x51, 0xB1, 0x32, 0x42, 0xE2,
    0x13, 0x23, 0x53, 0xB3, 0x04, 0x14, 0x34, 0x44, 0x54, 0xB4, 0xC4, 0xD4,
    0xE4, 0xF4, 0x05, 0x15, 0x25, 0x35, 0x55, 0xB5, 0xC5, 0xD5, 0xE5, 0x0B,
    0x1B, 0x2B, 0x3B, 0xBB, 0xCB, 0xDB, 0xEB, 0x2C, 0x3C, 0x4C, 0x5C, 0xBC,
    0xDC, 0xEC, 0xFC, 0x4D, 0x5D, 0xCD, 0xED, 0x4E, 0xBE, 0xCE, 0xDE, 0x4F,
    0x5F,
    /* Table set A, code table 5, wordlen 5 - 8 entries */
    0x00, 0x01, 0x02, 0x03, 0x06, 0x07, 0x04, 0x05,
    /* Table set A, code table 5, wordlen 6 - 31 entries */
    0x04, 0x00, 0x01, 0x02, 0x03, 0x1C, 0x1D, 0x1E, 0x1F, 0x05, 0x06, 0x07,
    0x18, 0x19, 0x1B, 0x08, 0x09, 0x0E, 0x13, 0x15, 0x16, 0x17, 0x1A, 0x0A,
    0x0B, 0x0C, 0x0D, 0x0F, 0x11, 0x12, 0x14,
    /* Table set A, code table 5, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x3D, 0x3E, 0x3F, 0x03, 0x04, 0x05, 0x06, 0x3A, 0x3B,
    0x3C, 0x07, 0x08, 0x09, 0x0A, 0x36, 0x37, 0x38, 0x39, 0x0B, 0x0C, 0x0D,
    0x0E, 0x0F, 0x1A, 0x1B, 0x1C, 0x24, 0x25, 0x26, 0x31, 0x32, 0x33, 0x34,
    0x35, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x17, 0x18, 0x19, 0x1D, 0x1E,
    0x1F, 0x21, 0x22, 0x23, 0x27, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x16,
    0x28, 0x29, 0x2A,
    /* Table set A, code table 6, wordlen 1 - 81 entries */
    0x00, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x03, 0x70, 0x50, 0xD0,
    0xF0, 0x44, 0xC4, 0x14, 0x34, 0x4C, 0x1C, 0x3C, 0x31, 0x05, 0x0D, 0x13,
    0x07, 0x0F, 0x74, 0xCC, 0xDC, 0xFC, 0x41, 0xC1, 0x11, 0x43, 0xC3, 0x33,
    0x54, 0xD4, 0xF4, 0x5C, 0x7C, 0x51, 0xD1, 0x71, 0xF1, 0x45, 0xC5, 0x15,
    0x35, 0x4D, 0xCD, 0x1D, 0x3D, 0x53, 0xD3, 0x73, 0xF3, 0x47, 0xC7, 0x17,
    0x37, 0x4F, 0xCF, 0x1F, 0x3F, 0x55, 0xD5, 0x75, 0xF5, 0x5D, 0xDD, 0xFD,
    0x57, 0xD7, 0x77, 0xF7, 0xFF, 0x7D, 0x5F, 0xDF, 0x7F,
    /* Table set A, code table 6, wordlen 2 - 25 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x39, 0x0F, 0x09, 0x3F, 0x10, 0x30, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x17, 0x37, 0x11, 0x0A, 0x32, 0x16, 0x3E, 0x12,
    0x36,
    /* Table set A, code table 6, wordlen 3 - 256 entries */
    0x00, 0x40, 0x10, 0x50, 0x04, 0x44, 0x14, 0x01, 0x41, 0x05, 0x45, 0x55,
    0x54, 0x11, 0x51, 0x15, 0x80, 0x90, 0x60, 0x24, 0x64, 0xA4, 0x48, 0x61,
    0x95, 0x25, 0xA5, 0x02, 0x42, 0x52, 0x16, 0x56, 0x20, 0x84, 0x94, 0x18,
    0x58, 0x81, 0x91, 0x85, 0x65, 0x09, 0x49, 0x19, 0x59, 0x99, 0x29, 0x69,
    0x79, 0x5D, 0x12, 0x62, 0x06, 0x46, 0x86, 0x66, 0x1A, 0x5A, 0x6A, 0x47,
    0x17, 0xC0, 0xA0, 0xE0, 0xC4, 0xD4, 0x74, 0x08, 0x78, 0x0C, 0x4C, 0x1C,
    0x5C, 0xD1, 0x21, 0xE1, 0x71, 0xC5, 0xE5, 0x75, 0xB5, 0x89, 0xBD, 0x92,
    0x22, 0x96, 0xA6, 0x36, 0x0A, 0x4A, 0x8A, 0x9A, 0x2A, 0x7A, 0xDE, 0x6E,
    0x43, 0x13, 0x53, 0x23, 0x07, 0x77, 0x4B, 0x1B, 0x9B, 0x6B, 0x2F, 0xD0,
    0x30, 0x70, 0xE4, 0x34, 0xF4, 0xC8, 0x98, 0x28, 0x68, 0xA8, 0xE8, 0x38,
    0xB8, 0xF8, 0x9C, 0x2C, 0x6C, 0x7C, 0xA1, 0xB1, 0xD5, 0x35, 0xC9, 0xD9,
    0xA9, 0xE9, 0x39, 0xB9, 0xF9, 0xCD, 0x1D, 0x2D, 0xAD, 0x7D, 0xC2, 0xD2,
    0xA2, 0xB2, 0xF2, 0xC6, 0x26, 0x76, 0xB6, 0xDA, 0xAA, 0xEA, 0x3A, 0xFA,
    0x0E, 0x4E, 0x2E, 0x7E, 0xBE, 0xFE, 0x03, 0x83, 0x63, 0xA3, 0xB3, 0x87,
    0x57, 0x97, 0xD7, 0x27, 0x0B, 0x8B, 0x5B, 0x2B, 0xAB, 0xCF, 0x1F, 0x9F,
    0x7F, 0xBF, 0xB0, 0xF0, 0xB4, 0x88, 0xD8, 0x8C, 0xCC, 0xDC, 0xAC, 0xEC,
    0x3C, 0xBC, 0xFC, 0xC1, 0x31, 0xF1, 0xF5, 0x0D, 0x4D, 0x8D, 0x9D, 0xDD,
    0x6D, 0xED, 0x3D, 0xFD, 0x82, 0xE2, 0x32, 0x72, 0xD6, 0xE6, 0xF6, 0xCA,
    0xBA, 0x8E, 0xCE, 0x1E, 0x5E, 0x9E, 0xAE, 0xEE, 0x3E, 0xC3, 0x93, 0xD3,
    0xE3, 0x33, 0x73, 0xF3, 0xC7, 0x67, 0xA7, 0xE7, 0x37, 0xB7, 0xF7, 0xCB,
    0xDB, 0xEB, 0x3B, 0x7B, 0xBB, 0xFB, 0x0F, 0x4F, 0x8F, 0x5F, 0xDF, 0x6F,
    0xAF, 0xEF, 0x3F, 0xFF,
    /* Table set A, code table 6, wordlen 4 - 121 entries */
    0x00, 0x10, 0x20, 0xE0, 0xF0, 0x02, 0x0E, 0xEF, 0x30, 0x01, 0x11, 0x21,
    0x31, 0xF1, 0x12, 0xF2, 0x1E, 0xEE, 0xDF, 0xFF, 0x40, 0xC0, 0xD0, 0xD1,
    0xE1, 0x22, 0x32, 0x42, 0xD2, 0xE2, 0x03, 0x13, 0x23, 0xB3, 0xC3, 0xE3,
    0xF3, 0xE4, 0x05, 0xF5, 0x2B, 0x0C, 0xFC, 0x1D, 0x2D, 0xBD, 0xDD, 0xFD,
    0x2E, 0x4E, 0xDE, 0xFE, 0x0F, 0x1F, 0x2F, 0x3F, 0x50, 0xB0, 0x41, 0x51,
    0xB1, 0xC1, 0x52, 0xB2, 0xC2, 0x33, 0x43, 0x53, 0xD3, 0x04, 0x14, 0x24,
    0x34, 0x44, 0x54, 0xB4, 0xC4, 0xD4, 0xF4, 0x15, 0x25, 0x35, 0x45, 0x55,
    0xB5, 0xC5, 0xD5, 0xE5, 0x0B, 0x1B, 0x3B, 0x4B, 0x5B, 0xBB, 0xCB, 0xDB,
    0xEB, 0xFB, 0x1C, 0x2C, 0x3C, 0x4C, 0x5C, 0xBC, 0xCC, 0xDC, 0xEC, 0x0D,
    0x3D, 0x4D, 0x5D, 0xCD, 0xED, 0x3E, 0x5E, 0xBE, 0xCE, 0x4F, 0xCF, 0x5F,
    0xBF,
    /* Table set A, code table 6, wordlen 5 - 15 entries */
    0x00, 0x01, 0x0F, 0x0E, 0x02, 0x03, 0x0D, 0x04, 0x06, 0x0A, 0x0C, 0x05,
    0x07, 0x09, 0x0B,
    /* Table set A, code table 6, wordlen 6 - 31 entries */
    0x00, 0x01, 0x1F, 0x02, 0x1E, 0x03, 0x04, 0x0F, 0x11, 0x1C, 0x1D, 0x05,
    0x06, 0x07, 0x08, 0x18, 0x19, 0x1A, 0x1B, 0x09, 0x0A, 0x0B, 0x15, 0x16,
    0x17, 0x0C, 0x13, 0x14, 0x0D, 0x0E, 0x12,
    /* Table set A, code table 6, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x3E, 0x3F, 0x03, 0x04, 0x3C, 0x3D, 0x05, 0x06, 0x07,
    0x39, 0x3A, 0x3B, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1A, 0x26, 0x34,
    0x35, 0x36, 0x37, 0x38, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x19, 0x1B,
    0x1C, 0x1D, 0x1E, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x25, 0x27, 0x2D, 0x2E,
    0x2F, 0x30, 0x31, 0x32, 0x33, 0x14, 0x15, 0x16, 0x17, 0x18, 0x28, 0x29,
    0x2A, 0x2B, 0x2C,
    /* Table set A, code table 7, wordlen 1 - 4 entries */
    0x00, 0x01, 0x02, 0x03,
    /* Table set A, code table 7, wordlen 2 - 81 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x50, 0x44, 0x14, 0x54, 0x41, 0x11, 0x05,
    0x15, 0x51, 0x45, 0x55, 0x80, 0x90, 0x20, 0x64, 0x08, 0x19, 0x02, 0x06,
    0x60, 0x84, 0x94, 0x24, 0x48, 0x18, 0x58, 0x81, 0x91, 0x21, 0x61, 0x85,
    0x95, 0x25, 0x65, 0x09, 0x49, 0x59, 0x42, 0x12, 0x52, 0x46, 0x16, 0x56,
    0xA0, 0xA4, 0x98, 0x28, 0x68, 0xA1, 0xA5, 0x99, 0x29, 0x69, 0x96, 0x26,
    0x66, 0x0A, 0x4A, 0x1A, 0x5A, 0x88, 0xA8, 0x89, 0xA9, 0x82, 0x92, 0x22,
    0x62, 0x86, 0xA6, 0x2A, 0x6A, 0xA2, 0x8A, 0x9A, 0xAA,
    /* Table set A, code table 7, wordlen 3 - 49 entries */
    0x00, 0x08, 0x38, 0x01, 0x39, 0x07, 0x0F, 0x09, 0x3F, 0x10, 0x30, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x17, 0x11, 0x0A, 0x32, 0x0D, 0x16, 0x3E, 0x37,
    0x18, 0x28, 0x19, 0x29, 0x12, 0x2A, 0x03, 0x3B, 0x05, 0x15, 0x1E, 0x1F,
    0x2F, 0x1A, 0x0B, 0x2B, 0x33, 0x35, 0x3D, 0x2E, 0x36, 0x13, 0x1B, 0x1D,
    0x2D,
    /* Table set A, code table 7, wordlen 4 - 121 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x11, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x02,
    0xF2, 0x0E, 0x21, 0xE1, 0x12, 0xE2, 0x1E, 0x2E, 0xFE, 0x2F, 0xEF, 0x30,
    0x50, 0xB0, 0xC0, 0xD0, 0x31, 0xB1, 0xD1, 0x22, 0xD2, 0x03, 0x13, 0xE3,
    0xF3, 0xF4, 0x05, 0xE5, 0xF5, 0x0B, 0x1B, 0x0C, 0x0D, 0x1D, 0x2D, 0xFD,
    0x3E, 0xEE, 0x3F, 0x5F, 0xDF, 0x40, 0x41, 0x51, 0xC1, 0x32, 0x42, 0x52,
    0xB2, 0xC2, 0x23, 0x33, 0xB3, 0xC3, 0xD3, 0x04, 0x14, 0x24, 0xD4, 0xE4,
    0x15, 0x25, 0xC5, 0xD5, 0x2B, 0x3B, 0xEB, 0xFB, 0x1C, 0x2C, 0x3C, 0x5C,
    0xEC, 0xFC, 0x3D, 0x5D, 0xDD, 0xED, 0x4E, 0x5E, 0xBE, 0xCE, 0xDE, 0x4F,
    0xBF, 0xCF, 0x43, 0x53, 0x34, 0x54, 0xB4, 0xC4, 0x35, 0x45, 0x55, 0xB5,
    0x4B, 0x5B, 0xCB, 0xDB, 0x4C, 0xBC, 0xCC, 0xDC, 0x4D, 0xBD, 0xCD, 0x44,
    0xBB,
    /* Table set A, code table 7, wordlen 5 - 15 entries */
    0x00, 0x01, 0x0E, 0x0F, 0x02, 0x03, 0x0D, 0x04, 0x06, 0x0A, 0x0C, 0x05,
    0x07, 0x09, 0x0B,
    /* Table set A, code table 7, wordlen 6 - 256 entries */
    0x00, 0x10, 0x01, 0x11, 0x20, 0x21, 0x02, 0x12, 0x30, 0x31, 0x41, 0x22,
    0x03, 0x13, 0x23, 0x14, 0x40, 0x51, 0x61, 0x32, 0x42, 0x33, 0x04, 0x24,
    0x15, 0x16, 0x50, 0x60, 0xD0, 0x71, 0x81, 0xD1, 0xE1, 0xF1, 0x52, 0x62,
    0x72, 0xD2, 0x43, 0x53, 0x63, 0xD3, 0x34, 0x44, 0x54, 0x05, 0x25, 0x35,
    0x45, 0x06, 0x26, 0x36, 0x17, 0x27, 0x18, 0x0D, 0x1D, 0x2D, 0x3D, 0x1E,
    0x2E, 0x1F, 0x70, 0x80, 0xE0, 0xF0, 0x91, 0xA1, 0xC1, 0x82, 0x92, 0xC2,
    0xE2, 0xF2, 0x73, 0x83, 0x93, 0xE3, 0xF3, 0x64, 0x74, 0x84, 0xD4, 0xE4,
    0xF4, 0x55, 0x65, 0xD5, 0xE5, 0xF5, 0x46, 0x56, 0x66, 0xD6, 0x07, 0x37,
    0x47, 0x57, 0x08, 0x28, 0x38, 0x48, 0x19, 0x29, 0x39, 0x1A, 0x2A, 0x1B,
    0x1C, 0x2C, 0x3C, 0x4D, 0x5D, 0x6D, 0x0E, 0x3E, 0x4E, 0x5E, 0x0F, 0x2F,
    0x3F, 0x4F, 0x90, 0xA0, 0xB0, 0xC0, 0xB1, 0xA2, 0xB2, 0xA3, 0xB3, 0xC3,
    0x94, 0xA4, 0xB4, 0xC4, 0x75, 0x85, 0x95, 0xA5, 0xC5, 0x76, 0x86, 0x96,
    0xE6, 0xF6, 0x67, 0x77, 0x87, 0xD7, 0xE7, 0xF7, 0x58, 0x68, 0x78, 0x88,
    0xD8, 0xE8, 0xF8, 0x09, 0x49, 0x59, 0x69, 0xD9, 0xE9, 0xF9, 0x0A, 0x3A,
    0x4A, 0x5A, 0xDA, 0xEA, 0x0B, 0x2B, 0x3B, 0x4B, 0xDB, 0x0C, 0x4C, 0x5C,
    0x6C, 0xDC, 0x7D, 0x8D, 0x9D, 0xAD, 0xBD, 0xCD, 0x6E, 0x7E, 0x8E, 0x9E,
    0xAE, 0xBE, 0x5F, 0x6F, 0x7F, 0x8F, 0x9F, 0xAF, 0xB5, 0xA6, 0xB6, 0xC6,
    0x97, 0xA7, 0xC7, 0x98, 0xA8, 0xB8, 0xC8, 0x79, 0x89, 0x99, 0xA9, 0xB9,
    0xC9, 0x6A, 0x7A, 0x8A, 0x9A, 0xAA, 0xCA, 0xFA, 0x5B, 0x6B, 0x7B, 0x8B,
    0xCB, 0xEB, 0xFB, 0x7C, 0x8C, 0x9C, 0xAC, 0xBC, 0xEC, 0xFC, 0xDD, 0xED,
    0xFD, 0xCE, 0xDE, 0xEE, 0xFE, 0xBF, 0xCF, 0xDF, 0xB7, 0xBA, 0x9B, 0xAB,
    0xBB, 0xCC, 0xEF, 0xFF,
    /* Table set B, code table 0, wordlen 1 - 81 entries */
    0x00, 0x01, 0x03, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x50, 0xD0, 0x70,
    0xF0, 0x34, 0x1C, 0x05, 0x0D, 0x13, 0x07, 0x0F, 0x44, 0xC4, 0x14, 0x4C,
    0xCC, 0x3C, 0x41, 0xC1, 0x11, 0x31, 0x43, 0xC3, 0x33, 0x54, 0x74, 0xDC,
    0xFC, 0x71, 0x15, 0x4D, 0x1D, 0xD3, 0xC7, 0x37, 0x3F, 0xD4, 0xF4, 0x5C,
    0x7C, 0x51, 0xD1, 0xF1, 0x45, 0xC5, 0x55, 0x35, 0xCD, 0xDD, 0x3D, 0x53,
    0x73, 0xF3, 0x47, 0x17, 0x77, 0x4F, 0xCF, 0x1F, 0xFF, 0xF5, 0x7D, 0xD7,
    0x5F, 0xD5, 0x75, 0x5D, 0xFD, 0x57, 0xF7, 0xDF, 0x7F,
    /* Table set B, code table 0, wordlen 2 - 81 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x50, 0x44, 0x14, 0x54, 0x41, 0x11, 0x05,
    0x15, 0x80, 0x51, 0x45, 0x55, 0x90, 0x20, 0x60, 0x24, 0x08, 0x18, 0x09,
    0x02, 0x06, 0x84, 0x94, 0x64, 0x48, 0x58, 0x81, 0x91, 0x21, 0x61, 0x95,
    0x25, 0x65, 0x19, 0x59, 0x42, 0x12, 0x46, 0x16, 0x56, 0xA0, 0xA4, 0x28,
    0x68, 0x85, 0xA5, 0x49, 0x29, 0x69, 0x52, 0x0A, 0x1A, 0x5A, 0x88, 0x98,
    0xA1, 0x89, 0x99, 0xA9, 0x22, 0x62, 0x96, 0x26, 0x66, 0x4A, 0x6A, 0xA8,
    0x82, 0x92, 0xA2, 0x86, 0xA6, 0x8A, 0x9A, 0x2A, 0xAA,
    /* Table set B, code table 0, wordlen 3 - 49 entries */
    0x00, 0x08, 0x38, 0x01, 0x07, 0x30, 0x09, 0x39, 0x0F, 0x3F, 0x10, 0x18,
    0x28, 0x31, 0x02, 0x3A, 0x03, 0x05, 0x06, 0x0E, 0x17, 0x37, 0x11, 0x19,
    0x29, 0x0A, 0x32, 0x0B, 0x3B, 0x0D, 0x15, 0x3D, 0x3E, 0x1F, 0x2F, 0x12,
    0x1A, 0x2A, 0x13, 0x1B, 0x2B, 0x33, 0x1D, 0x2D, 0x35, 0x16, 0x1E, 0x2E,
    0x36,
    /* Table set B, code table 0, wordlen 4 - 121 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x11, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x02,
    0xF2, 0x0E, 0x21, 0xE1, 0x12, 0xE2, 0x1E, 0x2E, 0xFE, 0x2F, 0xEF, 0x30,
    0x50, 0xB0, 0xC0, 0xD0, 0x31, 0xB1, 0xD1, 0x22, 0xD2, 0x03, 0x13, 0xE3,
    0xF3, 0xF4, 0x05, 0xE5, 0xF5, 0x0B, 0x1B, 0x0C, 0x0D, 0x1D, 0x2D, 0xFD,
    0x3E, 0xEE, 0x3F, 0x5F, 0xDF, 0x40, 0x41, 0x51, 0xC1, 0x32, 0x42, 0x52,
    0xB2, 0xC2, 0x23, 0x33, 0xB3, 0xC3, 0xD3, 0x04, 0x14, 0x24, 0xD4, 0xE4,
    0x15, 0x25, 0xC5, 0xD5, 0x2B, 0x3B, 0xEB, 0xFB, 0x1C, 0x2C, 0x3C, 0x5C,
    0xEC, 0xFC, 0x3D, 0x5D, 0xDD, 0xED, 0x4E, 0x5E, 0xBE, 0xCE, 0xDE, 0x4F,
    0xBF, 0xCF, 0x43, 0x53, 0x34, 0x54, 0xB4, 0xC4, 0x35, 0x45, 0x55, 0xB5,
    0x4B, 0x5B, 0xCB, 0xDB, 0x4C, 0xBC, 0xCC, 0xDC, 0x4D, 0xBD, 0xCD, 0x44,
    0xBB,
    /* Table set B, code table 0, wordlen 5 - 225 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x11, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x02,
    0x0E, 0x30, 0xD0, 0x21, 0xE1, 0x12, 0xF2, 0x03, 0x0D, 0x1E, 0xFE, 0x2F,
    0xEF, 0x40, 0x60, 0x70, 0x90, 0xA0, 0xC0, 0x31, 0xD1, 0x22, 0x32, 0xD2,
    0xE2, 0x13, 0x23, 0xE3, 0xF3, 0x04, 0x06, 0x07, 0x09, 0x0A, 0x0C, 0x1D,
    0x2D, 0xFD, 0x2E, 0x3E, 0xEE, 0x3F, 0xDF, 0x50, 0xB0, 0x41, 0x51, 0x61,
    0x71, 0x91, 0xA1, 0xB1, 0xC1, 0x42, 0x62, 0x72, 0x92, 0xA2, 0xC2, 0x33,
    0x93, 0xA3, 0xD3, 0x14, 0x24, 0xE4, 0xF4, 0x05, 0x15, 0xF5, 0x16, 0x26,
    0xD6, 0xE6, 0xF6, 0x17, 0x27, 0xD7, 0xE7, 0xF7, 0x19, 0x29, 0x39, 0xE9,
    0xF9, 0x1A, 0x2A, 0xEA, 0xFA, 0x0B, 0x1B, 0xFB, 0x1C, 0x2C, 0xEC, 0xFC,
    0x3D, 0x7D, 0x9D, 0xDD, 0xED, 0x4E, 0x6E, 0x7E, 0x9E, 0xAE, 0xCE, 0xDE,
    0x4F, 0x5F, 0x6F, 0x7F, 0x9F, 0xAF, 0xBF, 0xCF, 0x52, 0xB2, 0x43, 0x53,
    0x63, 0x73, 0xB3, 0xC3, 0x34, 0x44, 0x64, 0x74, 0x94, 0xA4, 0xB4, 0xC4,
    0xD4, 0x25, 0x35, 0x65, 0x75, 0x95, 0xA5, 0xD5, 0xE5, 0x36, 0x46, 0x56,
    0x66, 0xA6, 0xB6, 0xC6, 0x37, 0x47, 0x57, 0xB7, 0xC7, 0x49, 0x59, 0x69,
    0xB9, 0xC9, 0xD9, 0x3A, 0x4A, 0x5A, 0x6A, 0xAA, 0xBA, 0xCA, 0xDA, 0x2B,
    0x3B, 0x6B, 0x7B, 0x9B, 0xAB, 0xDB, 0xEB, 0x3C, 0x4C, 0x6C, 0x7C, 0x9C,
    0xAC, 0xCC, 0xDC, 0x4D, 0x5D, 0x6D, 0xAD, 0xBD, 0xCD, 0x5E, 0xBE, 0x54,
    0x45, 0x55, 0xB5, 0xC5, 0x76, 0x96, 0x67, 0x77, 0x97, 0xA7, 0x79, 0x99,
    0xA9, 0x7A, 0x9A, 0x4B, 0x5B, 0xBB, 0xCB, 0x5C, 0xBC,
    /* Table set B, code table 0, wordlen 7 - 63 entries */
    0x00, 0x01, 0x3F, 0x02, 0x3E, 0x03, 0x04, 0x3C, 0x3D, 0x05, 0x06, 0x07,
    0x08, 0x38, 0x39, 0x3A, 0x3B, 0x09, 0x0A, 0x0B, 0x0C, 0x19, 0x1A, 0x1B,
    0x1C, 0x1D, 0x1E, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x33,
    0x34, 0x35, 0x36, 0x37, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x2D,
    0x2E, 0x2F, 0x30, 0x31, 0x32, 0x14, 0x15, 0x16, 0x17, 0x18, 0x28, 0x29,
    0x2A, 0x2B, 0x2C,
    /* Table set B, code table 1, wordlen 2 - 81 entries */
    0x00, 0x40, 0x04, 0x01, 0x10, 0x50, 0x44, 0x14, 0x54, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x80, 0x90, 0x20, 0x60, 0x84, 0x94, 0x24, 0x64,
    0x08, 0x48, 0x18, 0x81, 0x91, 0x61, 0x85, 0x95, 0x25, 0x65, 0x09, 0x49,
    0x19, 0x59, 0x02, 0x42, 0x12, 0x52, 0x06, 0x46, 0x16, 0x56, 0xA4, 0x58,
    0x68, 0x21, 0xA5, 0x29, 0x69, 0x1A, 0x5A, 0xA0, 0x88, 0x98, 0x28, 0xA1,
    0x89, 0x99, 0xA9, 0x92, 0x22, 0x62, 0x86, 0x96, 0x26, 0x66, 0x0A, 0x4A,
    0x6A, 0xA8, 0x82, 0xA2, 0xA6, 0x8A, 0x9A, 0x2A, 0xAA,
    /* Table set B, code table 1, wordlen 4 - 121 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0xF1, 0x1F, 0xFF, 0x20, 0xE0, 0x11, 0x02,
    0x0E, 0x30, 0x50, 0xB0, 0xD0, 0x21, 0xE1, 0x12, 0xF2, 0x03, 0x05, 0x0B,
    0x0D, 0x1E, 0xFE, 0x2F, 0xEF, 0x40, 0xC0, 0x31, 0x51, 0xB1, 0xC1, 0xD1,
    0x22, 0x52, 0xE2, 0x13, 0xF3, 0x04, 0x15, 0xF5, 0x1B, 0xEB, 0xFB, 0x0C,
    0x1D, 0xFD, 0x2E, 0x5E, 0xEE, 0x3F, 0x5F, 0xBF, 0xDF, 0x41, 0x32, 0x42,
    0xB2, 0xD2, 0x23, 0x53, 0xB3, 0xE3, 0x14, 0x24, 0xE4, 0xF4, 0x25, 0x35,
    0xD5, 0xE5, 0x2B, 0x3B, 0xDB, 0x1C, 0x2C, 0xBC, 0xEC, 0xFC, 0x2D, 0xBD,
    0xED, 0x3E, 0x4E, 0xBE, 0xDE, 0x4F, 0xCF, 0xC2, 0x33, 0x43, 0xC3, 0xD3,
    0x34, 0x44, 0x54, 0xB4, 0xD4, 0x45, 0x55, 0xC5, 0x4B, 0xCB, 0x3C, 0x4C,
    0x5C, 0xCC, 0xDC, 0x3D, 0x4D, 0x5D, 0xCD, 0xDD, 0xCE, 0xC4, 0xB5, 0x5B,
    0xBB,
    /* Table set B, code table 1, wordlen 6 - 256 entries */
    0x00, 0x10, 0x01, 0x11, 0x20, 0x21, 0x02, 0x12, 0x30, 0x31, 0x41, 0x22,
    0x32, 0x03, 0x13, 0x23, 0x14, 0x40, 0x51, 0x61, 0x42, 0x52, 0x33, 0x43,
    0x04, 0x24, 0x34, 0x15, 0x25, 0x16, 0x50, 0x60, 0x70, 0x71, 0x81, 0xD1,
    0xE1, 0x62, 0x72, 0x82, 0xD2, 0x53, 0x63, 0x73, 0xD3, 0x44, 0x54, 0x05,
    0x35, 0x45, 0x55, 0x06, 0x26, 0x36, 0x07, 0x17, 0x27, 0x37, 0x18, 0x28,
    0x19, 0x1D, 0x2D, 0x3D, 0x1E, 0x2E, 0x1F, 0x80, 0x90, 0xD0, 0xE0, 0xF0,
    0x91, 0xA1, 0xB1, 0xC1, 0xF1, 0x92, 0xA2, 0xB2, 0xC2, 0xE2, 0xF2, 0x83,
    0x93, 0xA3, 0xC3, 0xE3, 0xF3, 0x64, 0x74, 0x84, 0x94, 0xD4, 0xE4, 0xF4,
    0x65, 0x75, 0x85, 0xD5, 0xE5, 0x46, 0x56, 0x66, 0x76, 0xD6, 0xE6, 0x47,
    0x57, 0x67, 0xD7, 0x08, 0x38, 0x48, 0x58, 0x09, 0x29, 0x39, 0x49, 0x0A,
    0x1A, 0x2A, 0x3A, 0x1B, 0x2B, 0x0C, 0x1C, 0x2C, 0x3C, 0x0D, 0x4D, 0x5D,
    0x6D, 0x7D, 0x0E, 0x3E, 0x4E, 0x5E, 0x6E, 0x0F, 0x2F, 0x3F, 0x4F, 0xA0,
    0xB0, 0xC0, 0xB3, 0xA4, 0xB4, 0xC4, 0x95, 0xA5, 0xB5, 0xC5, 0xF5, 0x86,
    0x96, 0xA6, 0xB6, 0xC6, 0xF6, 0x77, 0x87, 0x97, 0xA7, 0xC7, 0xE7, 0xF7,
    0x68, 0x78, 0x88, 0x98, 0xD8, 0xE8, 0xF8, 0x59, 0x69, 0x79, 0x89, 0xD9,
    0xE9, 0xF9, 0x4A, 0x5A, 0x6A, 0x7A, 0xDA, 0xEA, 0x0B, 0x3B, 0x4B, 0x5B,
    0xDB, 0xEB, 0x4C, 0x5C, 0x6C, 0x7C, 0x8C, 0xDC, 0x8D, 0x9D, 0xAD, 0xBD,
    0xCD, 0x7E, 0x8E, 0x9E, 0xAE, 0xBE, 0x5F, 0x6F, 0x7F, 0x8F, 0x9F, 0xB7,
    0xA8, 0xB8, 0xC8, 0x99, 0xA9, 0xB9, 0xC9, 0x8A, 0x9A, 0xAA, 0xBA, 0xCA,
    0xFA, 0x6B, 0x7B, 0x8B, 0x9B, 0xAB, 0xBB, 0xCB, 0xFB, 0x9C, 0xAC, 0xBC,
    0xCC, 0xEC, 0xFC, 0xDD, 0xED, 0xFD, 0xCE, 0xDE, 0xEE, 0xFE, 0xAF, 0xBF,
    0xCF, 0xDF, 0xEF, 0xFF,
    /* Table set B, code table 2, wordlen 6 - 256 entries */
    0x00, 0x01, 0x10, 0x11, 0x20, 0x21, 0x02, 0x12, 0x30, 0x31, 0x22, 0x03,
    0x13, 0x40, 0x41, 0x51, 0x32, 0x42, 0x23, 0x33, 0x04, 0x14, 0x24, 0x15,
    0x50, 0x61, 0x71, 0xD1, 0xE1, 0x52, 0x62, 0xD2, 0x43, 0x53, 0xD3, 0x34,
    0x44, 0x05, 0x25, 0x35, 0x06, 0x16, 0x26, 0x17, 0x18, 0x1D, 0x2D, 0x3D,
    0x1E, 0x2E, 0x60, 0x70, 0x80, 0xD0, 0xE0, 0xF0, 0x81, 0x91, 0xA1, 0xC1,
    0xF1, 0x72, 0x82, 0x92, 0xC2, 0xE2, 0xF2, 0x63, 0x73, 0xE3, 0xF3, 0x54,
    0x64, 0x74, 0xD4, 0xE4, 0xF4, 0x45, 0x55, 0x65, 0xD5, 0xE5, 0xF5, 0x36,
    0x46, 0x56, 0xD6, 0xE6, 0x07, 0x27, 0x37, 0x47, 0xD7, 0x08, 0x28, 0x38,
    0x19, 0x29, 0x1A, 0x1B, 0x1C, 0x2C, 0x0D, 0x4D, 0x5D, 0x6D, 0x7D, 0x0E,
    0x3E, 0x4E, 0x5E, 0x6E, 0x0F, 0x1F, 0x2F, 0x3F, 0x4F, 0x90, 0xA0, 0xC0,
    0xB1, 0xA2, 0xB2, 0x83, 0x93, 0xA3, 0xB3, 0xC3, 0x84, 0x94, 0xA4, 0xC4,
    0x75, 0x85, 0x95, 0xC5, 0x66, 0x76, 0x86, 0x96, 0xC6, 0xF6, 0x57, 0x67,
    0x77, 0xE7, 0xF7, 0x48, 0x58, 0x68, 0x78, 0xD8, 0xE8, 0xF8, 0x09, 0x39,
    0x49, 0x59, 0xD9, 0xE9, 0xF9, 0x0A, 0x2A, 0x3A, 0x4A, 0xDA, 0xEA, 0x0B,
    0x2B, 0x3B, 0xDB, 0xEB, 0x0C, 0x3C, 0x4C, 0x5C, 0x6C, 0xDC, 0x8D, 0x9D,
    0xAD, 0xBD, 0xCD, 0x7E, 0x8E, 0x9E, 0xAE, 0xBE, 0xCE, 0x5F, 0x6F, 0x7F,
    0x8F, 0x9F, 0xAF, 0xB0, 0xB4, 0xA5, 0xB5, 0xA6, 0xB6, 0x87, 0x97, 0xA7,
    0xB7, 0xC7, 0x88, 0x98, 0xA8, 0xC8, 0x69, 0x79, 0x89, 0x99, 0xA9, 0xC9,
    0x5A, 0x6A, 0x7A, 0x9A, 0xCA, 0xFA, 0x4B, 0x5B, 0x6B, 0x7B, 0xCB, 0xFB,
    0x7C, 0x8C, 0x9C, 0xAC, 0xBC, 0xCC, 0xEC, 0xFC, 0xDD, 0xED, 0xFD, 0xDE,
    0xEE, 0xFE, 0xBF, 0xCF, 0xDF, 0xEF, 0xB8, 0xB9, 0x8A, 0xAA, 0xBA, 0x8B,
    0x9B, 0xAB, 0xBB, 0xFF,
    /* Table set B, code table 3, wordlen 2 - 81 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x50, 0x44, 0x14, 0x41, 0x11, 0x05, 0x80,
    0x54, 0x51, 0x45, 0x15, 0x55, 0x02, 0x90, 0x20, 0x60, 0x84, 0x24, 0x08,
    0x18, 0x09, 0x12, 0x06, 0xA0, 0x94, 0x64, 0x48, 0x58, 0x81, 0x91, 0x21,
    0x61, 0x85, 0x95, 0x25, 0x65, 0x49, 0x19, 0x59, 0x42, 0x52, 0x46, 0x16,
    0x56, 0x0A, 0xA4, 0x28, 0x68, 0xA1, 0xA5, 0x29, 0x69, 0x26, 0x4A, 0x1A,
    0x5A, 0x88, 0x98, 0xA8, 0x89, 0x99, 0xA9, 0x82, 0x92, 0x22, 0x62, 0x86,
    0x96, 0x66, 0x9A, 0x2A, 0x6A, 0xA2, 0xA6, 0x8A, 0xAA,
    /* Table set B, code table 3, wordlen 3 - 256 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x50, 0x44, 0x14, 0x54, 0x41, 0x11, 0x51,
    0x05, 0x45, 0x15, 0x55, 0x20, 0x95, 0x65, 0x49, 0x59, 0x52, 0x46, 0x16,
    0x80, 0x90, 0x60, 0x84, 0x94, 0x24, 0x64, 0xA4, 0x08, 0x48, 0x18, 0x58,
    0x81, 0x91, 0x21, 0x61, 0x85, 0x25, 0x09, 0x19, 0x69, 0x02, 0x42, 0x12,
    0x06, 0x56, 0x5A, 0x57, 0xD0, 0x74, 0x68, 0x5C, 0xC1, 0xD5, 0xA5, 0xE5,
    0x75, 0xB5, 0xF5, 0x99, 0xD9, 0xA9, 0xE9, 0x79, 0xB9, 0xF9, 0x1D, 0x5D,
    0x9D, 0xDD, 0x6D, 0xAD, 0xED, 0x7D, 0xBD, 0xFD, 0x82, 0x92, 0xD2, 0x62,
    0x96, 0xD6, 0x26, 0x66, 0xA6, 0xE6, 0x76, 0xB6, 0xF6, 0x0A, 0x4A, 0x1A,
    0x9A, 0xDA, 0x2A, 0x6A, 0xAA, 0xEA, 0x7A, 0xBA, 0xFA, 0x5E, 0x9E, 0xDE,
    0x6E, 0xAE, 0xEE, 0x7E, 0xBE, 0xFE, 0x03, 0x13, 0x53, 0x17, 0x97, 0xD7,
    0x67, 0xA7, 0xE7, 0x77, 0xB7, 0xF7, 0x5B, 0x9B, 0xDB, 0x6B, 0xAB, 0xEB,
    0x7B, 0xBB, 0xFB, 0x5F, 0x9F, 0xDF, 0x6F, 0xAF, 0xEF, 0x7F, 0xBF, 0xFF,
    0xC0, 0xA0, 0xE0, 0x30, 0xC4, 0xD4, 0xE4, 0x34, 0xB4, 0xF4, 0x88, 0xC8,
    0x98, 0xD8, 0x28, 0xA8, 0xE8, 0x38, 0x78, 0xB8, 0xF8, 0x0C, 0x4C, 0x1C,
    0x9C, 0xDC, 0x6C, 0xAC, 0xEC, 0x7C, 0xBC, 0xFC, 0xD1, 0xA1, 0xE1, 0x31,
    0x71, 0xB1, 0xF1, 0xC5, 0x35, 0x89, 0xC9, 0x29, 0x39, 0x0D, 0x4D, 0x8D,
    0xCD, 0x2D, 0x3D, 0x22, 0xA2, 0xE2, 0x72, 0xB2, 0xF2, 0x86, 0xC6, 0x36,
    0x8A, 0xCA, 0x3A, 0x0E, 0x4E, 0x8E, 0xCE, 0x1E, 0x2E, 0x3E, 0x43, 0x83,
    0x93, 0xD3, 0x23, 0x63, 0xA3, 0xE3, 0x73, 0xB3, 0xF3, 0x07, 0x47, 0x87,
    0xC7, 0x27, 0x37, 0x4B, 0x8B, 0xCB, 0x1B, 0x2B, 0x3B, 0x4F, 0x8F, 0xCF,
    0x1F, 0x70, 0xB0, 0xF0, 0x8C, 0xCC, 0x2C, 0x3C, 0xC2, 0x32, 0xC3, 0x0F,
    0x2F, 0x3F, 0x33, 0x0B,
    /* Table set B, code table 3, wordlen 5 - 225 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x11, 0xF1, 0x02, 0x0E, 0x1F, 0xFF, 0x20,
    0xE0, 0x21, 0xF2, 0xFE, 0xEF, 0x30, 0xD0, 0xE1, 0x12, 0x22, 0xE2, 0x03,
    0x0D, 0x1D, 0x1E, 0x2E, 0xEE, 0x2F, 0xDF, 0x40, 0x60, 0x70, 0x90, 0xA0,
    0xB0, 0xC0, 0x31, 0x71, 0x91, 0xC1, 0xD1, 0x32, 0xD2, 0x13, 0xE3, 0xF3,
    0x04, 0x05, 0x06, 0x07, 0x17, 0xF7, 0x09, 0x19, 0x0A, 0x1A, 0xFA, 0x0C,
    0x1C, 0x2D, 0xED, 0xFD, 0x3E, 0x7E, 0xDE, 0x3F, 0x6F, 0x7F, 0x9F, 0xAF,
    0xCF, 0x50, 0x41, 0x51, 0x61, 0xA1, 0xB1, 0x62, 0x72, 0x92, 0xA2, 0xC2,
    0x23, 0x33, 0x63, 0x73, 0x93, 0xA3, 0xD3, 0x14, 0x24, 0x34, 0xD4, 0xE4,
    0xF4, 0x15, 0xF5, 0x16, 0x26, 0xD6, 0xE6, 0xF6, 0x27, 0x37, 0x47, 0xE7,
    0x29, 0x39, 0xC9, 0xD9, 0xE9, 0xF9, 0x2A, 0xEA, 0x0B, 0x1B, 0xFB, 0x2C,
    0x7C, 0xEC, 0xFC, 0x3D, 0x4D, 0x6D, 0x7D, 0xDD, 0x4E, 0x5E, 0x6E, 0x9E,
    0xAE, 0xCE, 0x4F, 0x5F, 0x42, 0x52, 0xB2, 0x43, 0xB3, 0xC3, 0x44, 0x64,
    0x74, 0x94, 0xA4, 0x25, 0x35, 0x65, 0x75, 0x95, 0xA5, 0xE5, 0x36, 0x46,
    0x66, 0x76, 0x96, 0xA6, 0xB6, 0xC6, 0x57, 0xA7, 0xB7, 0xC7, 0xD7, 0x59,
    0xA9, 0xB9, 0x3A, 0x4A, 0x6A, 0xCA, 0xDA, 0x2B, 0x3B, 0x6B, 0x9B, 0xAB,
    0xDB, 0xEB, 0x3C, 0x6C, 0x9C, 0xAC, 0xCC, 0xDC, 0x5D, 0x9D, 0xAD, 0xBD,
    0xCD, 0xBE, 0xBF, 0x53, 0x54, 0xB4, 0xC4, 0x45, 0x55, 0xB5, 0xC5, 0xD5,
    0x56, 0x67, 0x77, 0x97, 0x49, 0x69, 0x79, 0x99, 0x5A, 0x7A, 0x9A, 0xAA,
    0xBA, 0x4B, 0x5B, 0x7B, 0xBB, 0xCB, 0x4C, 0x5C, 0xBC,
    /* Table set B, code table 3, wordlen 7 - 63 entries */
    0x00, 0x01, 0x3F, 0x02, 0x3E, 0x03, 0x3D, 0x04, 0x05, 0x06, 0x3A, 0x3B,
    0x3C, 0x07, 0x08, 0x09, 0x0A, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x22, 0x23,
    0x25, 0x26, 0x27, 0x37, 0x38, 0x39, 0x0B, 0x0D, 0x0E, 0x0F, 0x1E, 0x1F,
    0x21, 0x24, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x0C, 0x10, 0x11, 0x12,
    0x13, 0x15, 0x29, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x14, 0x16, 0x17,
    0x18, 0x28, 0x2A,
    /* Table set B, code table 4, wordlen 1 - 81 entries */
    0x00, 0x01, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x03, 0x50, 0xD0, 0x70,
    0xF0, 0xC4, 0x14, 0x34, 0x4C, 0x1C, 0x3C, 0xC1, 0x11, 0x31, 0x05, 0x0D,
    0xC3, 0x13, 0x33, 0x07, 0x0F, 0x44, 0xCC, 0x41, 0x43, 0x54, 0x74, 0xDC,
    0xFC, 0x71, 0x15, 0x4D, 0x1D, 0x37, 0x3F, 0xD4, 0xF4, 0x5C, 0x7C, 0x51,
    0xD1, 0xF1, 0x45, 0xC5, 0x35, 0xCD, 0xDD, 0x3D, 0x53, 0xD3, 0x73, 0xF3,
    0x47, 0xC7, 0x17, 0x77, 0x4F, 0xCF, 0x1F, 0x55, 0xFF, 0xD5, 0x75, 0xF5,
    0x5D, 0x7D, 0xFD, 0x57, 0xD7, 0xF7, 0x5F, 0xDF, 0x7F,
    /* Table set B, code table 4, wordlen 2 - 25 entries */
    0x00, 0x07, 0x08, 0x38, 0x01, 0x39, 0x0F, 0x10, 0x09, 0x3F, 0x30, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x17, 0x11, 0x0A, 0x3E, 0x37, 0x12, 0x32, 0x16,
    0x36,
    /* Table set B, code table 4, wordlen 3 - 49 entries */
    0x00, 0x07, 0x08, 0x38, 0x01, 0x09, 0x39, 0x0F, 0x3F, 0x10, 0x30, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x17, 0x37, 0x18, 0x28, 0x11, 0x19, 0x29, 0x0A,
    0x03, 0x0B, 0x3B, 0x05, 0x0D, 0x3D, 0x3E, 0x1F, 0x2F, 0x12, 0x1A, 0x2A,
    0x32, 0x13, 0x33, 0x15, 0x35, 0x16, 0x1E, 0x2E, 0x36, 0x1B, 0x2B, 0x1D,
    0x2D,
    /* Table set B, code table 4, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x3E, 0x3F, 0x03, 0x04, 0x3C, 0x3D, 0x05, 0x06, 0x07,
    0x39, 0x3A, 0x3B, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x1A, 0x1B, 0x25, 0x26,
    0x34, 0x35, 0x36, 0x37, 0x38, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x19,
    0x1C, 0x1D, 0x1E, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x27, 0x2E, 0x2F, 0x30,
    0x31, 0x32, 0x33, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x28, 0x29, 0x2A,
    0x2B, 0x2C, 0x2D,
    /* Table set B, code table 5, wordlen 2 - 25 entries */
    0x00, 0x01, 0x08, 0x38, 0x07, 0x39, 0x0F, 0x30, 0x09, 0x3F, 0x10, 0x31,
    0x02, 0x3A, 0x06, 0x0E, 0x17, 0x11, 0x0A, 0x3E, 0x37, 0x12, 0x32, 0x16,
    0x36,
    /* Table set B, code table 5, wordlen 3 - 7 entries */
    0x00, 0x07, 0x01, 0x02, 0x03, 0x05, 0x06,
    /* Table set B, code table 5, wordlen 6 - 31 entries */
    0x00, 0x01, 0x1F, 0x02, 0x1E, 0x03, 0x04, 0x0D, 0x1D, 0x05, 0x06, 0x07,
    0x0E, 0x0F, 0x11, 0x12, 0x13, 0x1A, 0x1B, 0x1C, 0x08, 0x09, 0x0C, 0x14,
    0x15, 0x16, 0x17, 0x18, 0x19, 0x0A, 0x0B,
    /* Table set B, code table 6, wordlen 2 - 81 entries */
    0x00, 0x40, 0x01, 0x10, 0x04, 0x02, 0x80, 0x50, 0x90, 0x05, 0x06, 0x20,
    0x60, 0x44, 0x14, 0x54, 0x24, 0x08, 0x18, 0x41, 0x11, 0x15, 0x09, 0xA0,
    0x84, 0x94, 0x64, 0xA4, 0x28, 0x51, 0x45, 0x55, 0x19, 0x12, 0x16, 0x0A,
    0x1A, 0x48, 0x58, 0x68, 0x81, 0x91, 0x21, 0x61, 0x85, 0x95, 0x25, 0x65,
    0x49, 0x59, 0x29, 0x69, 0x42, 0x46, 0x56, 0x88, 0x98, 0xA8, 0xA1, 0xA5,
    0x99, 0xA9, 0x52, 0x22, 0x26, 0x66, 0x4A, 0x5A, 0x2A, 0x6A, 0x89, 0x82,
    0x92, 0x62, 0x86, 0x96, 0xA6, 0x8A, 0xAA, 0xA2, 0x9A,
    /* Table set B, code table 6, wordlen 3 - 7 entries */
    0x00, 0x01, 0x07, 0x02, 0x03, 0x05, 0x06,
    /* Table set B, code table 6, wordlen 4 - 6 entries */
    0x01, 0x00, 0x02, 0x05, 0x03, 0x04,
    /* Table set B, code table 6, wordlen 5 - 225 entries */
    0x00, 0xF0, 0x01, 0x10, 0x0F, 0x11, 0xF1, 0x20, 0xE0, 0x02, 0x0E, 0x1F,
    0xFF, 0xD0, 0x21, 0xE1, 0x12, 0xF2, 0x07, 0x0A, 0x0D, 0x1E, 0xFE, 0x2F,
    0xEF, 0x30, 0x70, 0x90, 0xA0, 0xC0, 0x71, 0x91, 0xC1, 0xD1, 0x32, 0x92,
    0xE2, 0x03, 0x13, 0x63, 0x04, 0x06, 0xE6, 0xE7, 0xF7, 0x09, 0x19, 0x39,
    0xFA, 0x0C, 0x1C, 0xDD, 0xED, 0xFD, 0x2E, 0x7E, 0x9E, 0x3F, 0x9F, 0x40,
    0x50, 0x60, 0xB0, 0x31, 0x41, 0x61, 0xA1, 0xB1, 0x22, 0x42, 0x72, 0xA2,
    0xB2, 0xC2, 0xD2, 0x23, 0x33, 0x73, 0xA3, 0xC3, 0xD3, 0xE3, 0xF3, 0x14,
    0x24, 0x34, 0x44, 0x74, 0xD4, 0xE4, 0x05, 0x25, 0x45, 0x65, 0x95, 0xA5,
    0x16, 0x26, 0x46, 0x76, 0xA6, 0xB6, 0xC6, 0xD6, 0xF6, 0x17, 0x27, 0x37,
    0x47, 0x67, 0xA7, 0xD7, 0x29, 0x69, 0xB9, 0xD9, 0xE9, 0xF9, 0x1A, 0x2A,
    0x3A, 0x9A, 0xCA, 0xDA, 0xEA, 0x0B, 0x1B, 0x3B, 0x6B, 0xEB, 0xFB, 0x2C,
    0x6C, 0xEC, 0xFC, 0x1D, 0x2D, 0x4D, 0x6D, 0x9D, 0xAD, 0x3E, 0x4E, 0x6E,
    0xAE, 0xCE, 0xEE, 0x4F, 0x5F, 0x6F, 0xDF, 0x51, 0x52, 0x62, 0x43, 0x93,
    0xB3, 0x54, 0x94, 0xA4, 0xF4, 0x15, 0x75, 0xB5, 0xE5, 0xF5, 0x36, 0x56,
    0x66, 0x96, 0x57, 0x77, 0x49, 0x59, 0xA9, 0xC9, 0x4A, 0x5A, 0x6A, 0x7A,
    0xAA, 0xBA, 0x2B, 0x4B, 0x7B, 0x9B, 0xAB, 0xDB, 0x3C, 0x4C, 0x7C, 0x9C,
    0xAC, 0xBC, 0xCC, 0x3D, 0x5D, 0x7D, 0xBD, 0xCD, 0x5E, 0xBE, 0xDE, 0xBF,
    0xCF, 0x53, 0x64, 0xB4, 0xC4, 0x35, 0x55, 0xC5, 0xD5, 0x97, 0xB7, 0xC7,
    0x79, 0x99, 0x5B, 0xBB, 0xCB, 0x5C, 0xDC, 0x7F, 0xAF,
    /* Table set B, code table 6, wordlen 6 - 256 entries */
    0x00, 0x10, 0x01, 0x11, 0x21, 0x02, 0x12, 0x20, 0x22, 0x13, 0x30, 0x31,
    0x41, 0xD1, 0xE1, 0x32, 0x52, 0x03, 0x23, 0x2D, 0x40, 0x50, 0x60, 0x80,
    0xD0, 0xE0, 0x51, 0x61, 0xF1, 0x42, 0x62, 0xD2, 0xE2, 0xF2, 0x33, 0x43,
    0xC3, 0xD3, 0xE3, 0x04, 0x14, 0xD4, 0xF4, 0x25, 0x35, 0x16, 0x17, 0xF7,
    0xD8, 0x1C, 0x3C, 0x0D, 0x1D, 0x3D, 0x5D, 0x0E, 0x1E, 0x2E, 0x7E, 0x2F,
    0xC0, 0xF0, 0x71, 0x81, 0x91, 0xC1, 0x72, 0x82, 0x92, 0xB2, 0xC2, 0x53,
    0x63, 0x73, 0x93, 0xA3, 0xF3, 0x24, 0x44, 0x64, 0x84, 0xA4, 0xB4, 0x05,
    0x15, 0x95, 0xD5, 0x06, 0x26, 0x36, 0x46, 0x96, 0xD6, 0xE6, 0xF6, 0x07,
    0x27, 0x37, 0xD7, 0xE7, 0x08, 0x18, 0x28, 0x38, 0xE8, 0xF8, 0x09, 0x19,
    0x29, 0xE9, 0xF9, 0x0A, 0x1A, 0xCA, 0xDA, 0xEA, 0x0B, 0x1B, 0xDB, 0xEB,
    0xFB, 0x2C, 0x4C, 0x5C, 0x7C, 0x8C, 0x4D, 0x6D, 0x8D, 0x9D, 0xFD, 0x3E,
    0x5E, 0x6E, 0x8E, 0x9E, 0xEE, 0x0F, 0x1F, 0x3F, 0x4F, 0x5F, 0x6F, 0x7F,
    0xCF, 0x70, 0xA1, 0xA2, 0x83, 0xB3, 0x34, 0x74, 0xC4, 0xE4, 0x55, 0x65,
    0x85, 0xA5, 0xC5, 0xE5, 0xF5, 0x56, 0x66, 0x76, 0x86, 0xA6, 0xC6, 0x57,
    0x67, 0x77, 0x97, 0xA7, 0x48, 0x88, 0x98, 0x49, 0x59, 0x79, 0x99, 0x3A,
    0x4A, 0x8A, 0xBA, 0xFA, 0x2B, 0x7B, 0x0C, 0xAC, 0xBC, 0xCC, 0xEC, 0x7D,
    0xAD, 0xBD, 0xDD, 0x4E, 0xBE, 0xCE, 0xFE, 0x8F, 0x9F, 0xAF, 0xBF, 0xDF,
    0xEF, 0xFF, 0x90, 0xA0, 0xB0, 0xB1, 0x54, 0x94, 0x45, 0x75, 0xB5, 0xB6,
    0x47, 0x87, 0xB7, 0xC7, 0x58, 0x68, 0x78, 0xA8, 0xB8, 0xC8, 0x39, 0x69,
    0x89, 0xA9, 0xB9, 0xC9, 0xD9, 0x2A, 0x5A, 0x6A, 0x7A, 0x9A, 0xAA, 0x3B,
    0x4B, 0x5B, 0x6B, 0x8B, 0x9B, 0xAB, 0xBB, 0xCB, 0x6C, 0x9C, 0xDC, 0xFC,
    0xCD, 0xED, 0xAE, 0xDE,
    /* Table set B, code table 6, wordlen 7 - 63 entries */
    0x00, 0x01, 0x3F, 0x3E, 0x02, 0x03, 0x3C, 0x3D, 0x04, 0x05, 0x06, 0x07,
    0x39, 0x3A, 0x3B, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x34, 0x35, 0x36, 0x37,
    0x38, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x19, 0x1A, 0x1B, 0x1C, 0x1D,
    0x1E, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2E, 0x2F, 0x30,
    0x31, 0x32, 0x33, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x28, 0x29, 0x2A,
    0x2B, 0x2C, 0x2D,
    /* Table set B, code table 7, wordlen 1 - 81 entries */
    0x00, 0x03, 0x40, 0xC0, 0x10, 0x30, 0x04, 0x0C, 0x01, 0x50, 0xD0, 0x70,
    0xF0, 0xC4, 0x14, 0x34, 0x4C, 0x1C, 0x3C, 0xC1, 0x11, 0x31, 0x05, 0x0D,
    0x13, 0x33, 0x07, 0x0F, 0x44, 0xCC, 0x41, 0x43, 0xC3, 0x54, 0x74, 0xDC,
    0xFC, 0xF1, 0xC5, 0x15, 0x1D, 0x53, 0xC7, 0x37, 0x4F, 0x3F, 0xD4, 0xF4,
    0x5C, 0x7C, 0x51, 0xD1, 0x71, 0x45, 0x55, 0x35, 0x4D, 0xCD, 0xDD, 0x3D,
    0xD3, 0x73, 0xF3, 0x47, 0x17, 0x77, 0xCF, 0x1F, 0xFF, 0xD5, 0x75, 0xF5,
    0x5D, 0x7D, 0xFD, 0x57, 0xD7, 0xF7, 0x5F, 0xDF, 0x7F,
    /* Table set B, code table 7, wordlen 3 - 256 entries */
    0x00, 0x40, 0x10, 0x04, 0x01, 0x05, 0x50, 0x14, 0x54, 0x41, 0x11, 0x51,
    0x45, 0x15, 0x55, 0x44, 0x95, 0x6A, 0x03, 0x80, 0xC0, 0x90, 0xD0, 0x94,
    0xD4, 0x24, 0x64, 0x58, 0x91, 0xA1, 0x85, 0xD5, 0x25, 0x65, 0xA5, 0xE5,
    0x75, 0xB5, 0xF5, 0x19, 0x59, 0x99, 0xD9, 0x69, 0xA9, 0xE9, 0x79, 0xB9,
    0xF9, 0x4D, 0x5D, 0x9D, 0xDD, 0x6D, 0xAD, 0xED, 0x7D, 0xBD, 0xFD, 0x02,
    0x42, 0x52, 0x06, 0x46, 0x16, 0x56, 0x96, 0xD6, 0x26, 0x66, 0xA6, 0xE6,
    0x76, 0xB6, 0xF6, 0x1A, 0x5A, 0x9A, 0xDA, 0xAA, 0xEA, 0x7A, 0xBA, 0xFA,
    0x5E, 0x9E, 0xDE, 0x6E, 0xAE, 0xEE, 0x7E, 0xBE, 0xFE, 0x07, 0x47, 0x57,
    0x97, 0xD7, 0x67, 0xA7, 0xE7, 0x77, 0xB7, 0xF7, 0x5B, 0x9B, 0xDB, 0x6B,
    0xAB, 0xEB, 0x7B, 0xBB, 0xFB, 0x5F, 0x9F, 0xDF, 0x6F, 0xAF, 0xEF, 0x7F,
    0xBF, 0xFF, 0x20, 0x60, 0x70, 0xB0, 0xF0, 0x84, 0xC4, 0xA4, 0xE4, 0x74,
    0xB4, 0xF4, 0x08, 0x88, 0x18, 0x98, 0xD8, 0x68, 0xA8, 0xE8, 0x78, 0xB8,
    0xF8, 0x1C, 0x5C, 0x9C, 0xDC, 0x6C, 0xAC, 0xEC, 0x3C, 0x7C, 0xBC, 0xFC,
    0x81, 0xD1, 0x21, 0x61, 0xE1, 0x71, 0xB1, 0xF1, 0xC5, 0x35, 0x09, 0x49,
    0x89, 0xC9, 0x29, 0x39, 0x0D, 0x8D, 0xCD, 0x1D, 0x2D, 0x3D, 0x92, 0xD2,
    0x22, 0x62, 0xA2, 0xE2, 0x72, 0xB2, 0xF2, 0x86, 0xC6, 0x36, 0x0A, 0x4A,
    0x8A, 0xCA, 0x2A, 0x3A, 0x0E, 0x4E, 0x8E, 0xCE, 0x1E, 0x2E, 0x3E, 0x13,
    0x53, 0x93, 0xD3, 0x63, 0xA3, 0xE3, 0x73, 0xB3, 0xF3, 0x87, 0xC7, 0x17,
    0x27, 0x37, 0x0B, 0x4B, 0x8B, 0xCB, 0x1B, 0x2B, 0x3B, 0x0F, 0x4F, 0x8F,
    0xCF, 0x1F, 0x2F, 0x3F, 0xA0, 0xE0, 0x30, 0x34, 0x48, 0xC8, 0x28, 0x38,
    0x0C, 0x4C, 0x8C, 0xCC, 0x2C, 0xC1, 0x31, 0x82, 0xC2, 0x12, 0x32, 0x43,
    0x83, 0xC3, 0x23, 0x33,
    /* Table set B, code table 7, wordlen 4 - 11 entries */
    0x00, 0x01, 0x0F, 0x02, 0x0E, 0x05, 0x0D, 0x03, 0x04, 0x0B, 0x0C,
    /* Table set B, code table 7, wordlen 5 - 225 entries */
    0x00, 0x10, 0xF0, 0x01, 0x0F, 0x20, 0xE0, 0x11, 0xF1, 0x02, 0x0E, 0x1F,
    0xFF, 0xD0, 0x21, 0xE1, 0x12, 0xF2, 0x03, 0x0D, 0x1E, 0xFE, 0x2F, 0xEF,
    0x30, 0x40, 0x60, 0x70, 0x90, 0xA0, 0xC0, 0x31, 0xD1, 0x22, 0xE2, 0x13,
    0xF3, 0x04, 0x06, 0x07, 0x09, 0x0C, 0x1D, 0xFD, 0x2E, 0xEE, 0x3F, 0xDF,
    0x50, 0xB0, 0x41, 0x61, 0x71, 0x91, 0xA1, 0xC1, 0x32, 0x62, 0x72, 0x92,
    0xA2, 0xD2, 0x23, 0xD3, 0xE3, 0x14, 0xF4, 0x05, 0x16, 0x26, 0xE6, 0xF6,
    0x17, 0x27, 0xE7, 0xF7, 0x19, 0x29, 0xF9, 0x0A, 0x1A, 0x2A, 0xFA, 0x0B,
    0x1C, 0x2C, 0xFC, 0x2D, 0x3D, 0xED, 0x3E, 0x4E, 0x7E, 0x9E, 0xDE, 0x4F,
    0x6F, 0x7F, 0x9F, 0xAF, 0xCF, 0x51, 0xB1, 0x42, 0x52, 0xB2, 0xC2, 0x33,
    0x63, 0x73, 0x93, 0xA3, 0xB3, 0xC3, 0x24, 0x34, 0x74, 0xA4, 0xD4, 0xE4,
    0x15, 0x25, 0x65, 0x95, 0xE5, 0xF5, 0x36, 0xD6, 0x37, 0x47, 0xC7, 0xD7,
    0x39, 0x59, 0xB9, 0xC9, 0xD9, 0xE9, 0x3A, 0x6A, 0xDA, 0xEA, 0x1B, 0x2B,
    0x9B, 0xAB, 0xEB, 0xFB, 0x6C, 0x7C, 0x9C, 0xAC, 0xEC, 0x4D, 0x6D, 0x7D,
    0x9D, 0xAD, 0xBD, 0xDD, 0x5E, 0x6E, 0xAE, 0xCE, 0x5F, 0x43, 0x53, 0x44,
    0x54, 0x64, 0x94, 0xB4, 0xC4, 0x35, 0x45, 0x55, 0x75, 0xA5, 0xB5, 0xC5,
    0xD5, 0x46, 0x56, 0x66, 0x76, 0x96, 0xA6, 0xB6, 0xC6, 0x57, 0x67, 0x77,
    0x97, 0xA7, 0xB7, 0x49, 0x69, 0x79, 0x99, 0xA9, 0x4A, 0x5A, 0x7A, 0x9A,
    0xAA, 0xBA, 0xCA, 0x3B, 0x4B, 0x5B, 0x6B, 0x7B, 0xBB, 0xCB, 0xDB, 0x3C,
    0x4C, 0x5C, 0xBC, 0xCC, 0xDC, 0x5D, 0xCD, 0xBE, 0xBF,
    /* Table set B, code table 7, wordlen 7 - 63 entries */
    0x00, 0x01, 0x02, 0x3E, 0x3F, 0x03, 0x04, 0x05, 0x3B, 0x3C, 0x3D, 0x06,
    0x07, 0x08, 0x09, 0x0A, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x0B, 0x0C, 0x0D,
    0x0E, 0x0F, 0x10, 0x2F, 0x31, 0x32, 0x33, 0x34, 0x35, 0x11, 0x12, 0x13,
    0x14, 0x2D, 0x2E, 0x30, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x1C, 0x1D, 0x1E, 0x23, 0x1F,
    0x21, 0x22, 0x24,
    /* Table set B, code table 7, wordlen 7 - 8 entries */
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    /* Table set B, code table 7, wordlen 7 - 8 entries */
    0x00, 0x01, 0x07, 0x02, 0x06, 0x03, 0x04, 0x05,
    /* Table set B, code table 7, wordlen 7 - 16 entries */
    0x07, 0x05, 0x08, 0x06, 0x09, 0x04, 0x0A, 0x0B, 0x00, 0x01, 0x02, 0x03,
    0x0C, 0x0D, 0x0E, 0x0F,
    /* Table set B, code table 7, wordlen 7 - 15 entries */
    0x0F, 0x0E, 0x01, 0x0D, 0x02, 0x03, 0x0C, 0x04, 0x05, 0x06, 0x07, 0x08,
    0x09, 0x0A, 0x0B,
    /* Table set B, code table 7, wordlen 7 - 16 entries */
    0x00, 0x01, 0x0E, 0x0F, 0x02, 0x0D, 0x03, 0x0C, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B,
    /* Table set B, code table 7, wordlen 7 - 16 entries */
    0x00, 0x01, 0x0F, 0x0E, 0x02, 0x0D, 0x03, 0x0C, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x00, 0x01, 0x1F, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x1A, 0x1B, 0x1C,
    0x1D, 0x1E, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11,
    0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19,
    /* Table set B, code table 7, wordlen 7 - 31 entries */
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C,
    0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
    0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x00, 0x1C, 0x1D, 0x01, 0x02, 0x03, 0x04, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B,
    0x1E, 0x1F, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A,
    /* Table set B, code table 7, wordlen 7 - 31 entries */
    0x02, 0x03, 0x04, 0x05, 0x06, 0x01, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C,
    0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
    0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x00, 0x01, 0x02, 0x1F, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x1D, 0x1E,
    0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14,
    0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C,
    /* Table set B, code table 7, wordlen 7 - 16 entries */
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
    0x0C, 0x0D, 0x0E, 0x0F,
    /* Table set B, code table 7, wordlen 7 - 8 entries */
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    /* Table set B, code table 7, wordlen 7 - 8 entries */
    0x00, 0x01, 0x07, 0x02, 0x03, 0x04, 0x05, 0x06,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x05, 0x06,
    0x07, 0x12, 0x13, 0x14, 0x15, 0x16, 0x04, 0x17, 0x18, 0x19, 0x1A, 0x1B,
    0x00, 0x01, 0x02, 0x03, 0x1C, 0x1D, 0x1E, 0x1F,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x0E,
    0x0F, 0x10, 0x11, 0x1D, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1E, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x1F, 0x00, 0x01, 0x02, 0x03,
    /* Table set B, code table 7, wordlen 7 - 32 entries */
    0x00, 0x01, 0x02, 0x1F, 0x03, 0x1D, 0x1E, 0x04, 0x05, 0x06, 0x1B, 0x1C,
    0x07, 0x18, 0x19, 0x1A, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
    /* Table set B, code table 7, wordlen 7 - 256 entries */
    0x00, 0x01, 0xFF, 0x02, 0xFE, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0xFB,
    0xFC, 0xFD, 0x09, 0x0A, 0x0B, 0x0C, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0x0D,
    0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19,
    0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25,
    0x26, 0xF3, 0xF4, 0xF5, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E,
    0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A,
    0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46,
    0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x52,
    0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0xC2,
    0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE,
    0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xDB, 0xDC, 0xDD, 0xDE, 0xDF, 0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6,
    0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF2,
    0x5E, 0x5F, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D,
    0x8E, 0x8F, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF, 0xB0, 0xB1,
    0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD,
    0xBE, 0xBF, 0xC0, 0xC1,
};

/** Tables for spectrum coding. */
struct Atrac3pSpecCodeTab {
    uint8_t group_size;  ///< number of coefficients grouped together
    uint8_t num_coeffs;  ///< 1 - map index to a single value, > 1 - map index to a vector of values
    uint8_t bits;        ///< number of bits a single coefficient occupy
    uint8_t is_signed;   ///< 1 - values in that table are signed ones, otherwise - absolute ones
};

static const Atrac3pSpecCodeTab atrac3p_spectra_tabs[112] = {
    /* table set = A */
    /* code table = 0 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 1, 3, 0 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 1, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 1 */
    { 4, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 2 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 2, 3, 1 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 1, 3, 0 }, // wordlen = 4
    { 1, 1, 3, 0 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 3 */
    { 1, 2, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 4, 2, 0 }, // wordlen = 3
    { 1, 1, 3, 0 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 4 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 1, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 1, 3, 0 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 5 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 2, 3, 1 }, // wordlen = 2
    { 1, 1, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 1, 3, 0 }, // wordlen = 5
    { 1, 1, 5, 1 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 6 */
    { 2, 4, 2, 1 }, // wordlen = 1
    { 1, 2, 3, 1 }, // wordlen = 2
    { 1, 4, 2, 0 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 1, 4, 1 }, // wordlen = 5
    { 1, 1, 5, 1 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 7 */
    { 1, 2, 1, 0 }, // wordlen = 1
    { 2, 4, 2, 0 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 1, 4, 1 }, // wordlen = 5
    { 2, 2, 4, 0 }, // wordlen = 6
    { 4, 1, 6, 1 }, // wordlen = 7

    /* table set = B */
    /* code table = 0 */
    { 4, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 4, 2, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 1, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 1 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 2 */
    { 4, 4, 2, 1 }, // wordlen = 1
    { 4, 4, 2, 0 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 1, 2, 4, 1 }, // wordlen = 4
    { 2, 2, 4, 1 }, // wordlen = 5
    { 2, 2, 4, 0 }, // wordlen = 6
    { 4, 1, 6, 1 }, // wordlen = 7

    /* code table = 3 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 4, 2, 0 }, // wordlen = 3
    { 2, 2, 4, 1 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 4 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 4, 2, 3, 1 }, // wordlen = 2
    { 1, 2, 3, 1 }, // wordlen = 3
    { 4, 2, 4, 1 }, // wordlen = 4
    { 1, 1, 3, 0 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 5 */
    { 2, 4, 2, 1 }, // wordlen = 1
    { 1, 2, 3, 1 }, // wordlen = 2
    { 4, 1, 3, 1 }, // wordlen = 3
    { 1, 1, 3, 0 }, // wordlen = 4
    { 1, 1, 3, 0 }, // wordlen = 5
    { 1, 1, 5, 1 }, // wordlen = 6
    { 2, 1, 6, 1 }, // wordlen = 7

    /* code table = 6 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 1, 4, 2, 0 }, // wordlen = 2
    { 1, 1, 3, 1 }, // wordlen = 3
    { 1, 1, 3, 0 }, // wordlen = 4
    { 4, 2, 4, 1 }, // wordlen = 5
    { 1, 2, 4, 0 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7

    /* code table = 7 */
    { 1, 4, 2, 1 }, // wordlen = 1
    { 4, 4, 2, 0 }, // wordlen = 2
    { 4, 4, 2, 0 }, // wordlen = 3
    { 1, 1, 4, 1 }, // wordlen = 4
    { 1, 2, 4, 1 }, // wordlen = 5
    { 1, 1, 5, 1 }, // wordlen = 6
    { 1, 1, 6, 1 }, // wordlen = 7
};

/* Huffman tables for gain control data. */
static const uint8_t atrac3p_gain_cbs[][12] = {
    {  1,  1,  1,  1,  1,  1,  2,  0,  0,  0,  0,  0 },
    {  1,  1,  1,  1,  1,  1,  2,  0,  0,  0,  0,  0 },
    {  1,  0,  2,  2,  1,  2,  8,  0,  0,  0,  0,  0 },
    {  1,  1,  1,  1,  1,  0,  2,  0,  8,  0,  0,  0 },
    {  1,  0,  3,  1,  1,  0,  2,  0,  8,  0,  0,  0 },
    {  1,  1,  1,  1,  1,  0,  1,  2,  8,  0,  0,  0 },
    {  0,  1,  0,  2, 11, 18,  0,  0,  0,  0,  0,  0 },
    {  0,  1,  2,  4,  4,  4,  0, 16,  0,  0,  0,  0 },
    {  0,  0,  0,  3, 23,  6,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  5,  3,  2,  3,  2, 16,  0,  0,  0,  0 },
    {  1,  0,  0,  3,  2,  6, 20,  0,  0,  0,  0,  0 },
};

static const uint8_t atrac3p_gain_xlats[] = {
    /* Number of gain control points 1 - 8 entries */
     0,  1,  2,  3,  4,  5,  6,  7,
    /* Number of gain control points 2 - 8 entries */
     0,  1,  7,  2,  6,  3,  4,  5,
    /* Gain compensation level 1 - 16 entries */
     7,  5,  8,  6,  9,  4, 10, 11,  0,  1,  2,  3, 12, 13, 14, 15,
    /* Gain compensation level 2 - 15 entries */
    15, 14,  1, 13,  2,  3, 12,  4,  5,  6,  7,  8,  9, 10, 11,
    /* Gain compensation level 3 - 16 entries */
     0,  1, 14, 15,  2, 13,  3, 12,  4,  5,  6,  7,  8,  9, 10, 11,
    /* Gain compensation level 4 - 16 entries */
     0,  1, 15, 14,  2, 13,  3, 12,  4,  5,  6,  7,  8,  9, 10, 11,
    /* Gain compensation location 3 - 32 entries */
     0,  1, 31,  2,  3,  4,  5,  6,  7, 26, 27, 28, 29, 30,  8,  9, 10, 11, 12,
    13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    /* Gain compensation location 1 - 31 entries */
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    /* Gain compensation location 4 - 32 entries */
     0, 28, 29,  1,  2,  3,  4, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 30, 31,  5,  6,  7,  8,  9, 10,
    /* Gain compensation location 2 - 31 entries */
     2,  3,  4,  5,  6,  1,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    /* Gain compensation location 5 - 32 entries */
     0,  1,  2, 31,  3,  4,  5,  6,  7,  8, 29, 30,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
};

/* Huffman tables for GHA waves data. */
static const uint8_t atrac3p_tone_cbs[][12] = {
    {  1,  0,  1,  2,  4,  8,  0,  0,  0,  0,  0,  0 },
    {  1,  1,  1,  1,  1,  1,  2,  0,  0,  0,  0,  0 },
    {  1,  1,  1,  1,  0,  4,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0, 10,  8,  6,  0,  8,  0,  0,  0,  0 },
    {  0,  0,  0, 11,  5,  6,  6,  4,  0,  0,  0,  0 },
    {  0,  1,  3,  3,  1,  4,  4, 16,  0,  0,  0,  0 },
    {  1,  0,  0,  2,  2,  0,  9,  9, 29,104, 100, 0 },
};

static const uint8_t atrac3p_tone_xlats[] = {
    /* Number of tone bands - 16 entries */
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,
     15,
    /* Number of tones 1 - 8 entries */
      0,   1,   2,   3,   4,   5,   6,   7,
    /* Number of tones 2 - 8 entries */
      0,   1,   7,   2,   3,   4,   5,   6,
    /* Amplitude information 1 - 32 entries */
      8,   9,  10,  11,  12,  13,  14,  15,  16,  17,   5,   6,   7,  18,  19,
     20,  21,  22,   4,  23,  24,  25,  26,  27,   0,   1,   2,   3,  28,  29,
     30,  31,
    /* Amplitude information 2 - 32 entries */
     18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  14,  15,  16,  17,
     29,   9,  10,  11,  12,  13,  30,   4,   5,   6,   7,   8,  31,   0,   1,
      2,   3,
    /* Amplitude information 3 - 32 entries */
      0,   1,   2,  31,   3,  29,  30,   4,   5,   6,  27,  28,   7,  24,  25,
     26,   8,   9,  10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  20,  21,
     22,  23,
    /* Frequencies - 256 entries */
      0,   1, 255,   2, 254,   3,   4,   5,   6,   7,   8, 251, 252, 253,   9,
     10,  11,  12, 246, 247, 248, 249, 250,  13,  14,  15,  16,  17,  18,  19,
     20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,
     35,  36,  37,  38, 243, 244, 245,  39,  40,  41,  42,  43,  44,  45,  46,
     47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,
     62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,
     77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
     92,  93, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206,
    207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221,
    222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236,
    237, 238, 239, 240, 241, 242,  94,  95,  96,  97,  98,  99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162,
    163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177,
    178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192,
    193,
};

static const uint16_t ff_atrac3p_qu_to_spec_pos[33] = {
      0,    16,   32,   48,   64,   80,   96,  112,
    128,   160,  192,  224,  256,  288,  320,  352,
    384,   448,  512,  576,  640,  704,  768,  896,
    1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920,
    2048
};

static const float ff_atrac3p_sf_tab[64] = {
    0.027852058,  0.0350914, 0.044212341, 0.055704117,  0.0701828,
    0.088424683, 0.11140823,   0.1403656,  0.17684937, 0.22281647, 0.2807312, 0.35369873,
    0.44563293,   0.5614624,  0.70739746,  0.89126587,  1.1229248, 1.4147949,  1.7825317,
    2.2458496,    2.8295898,   3.5650635,   4.4916992,  5.6591797,  7.130127,  8.9833984,
    11.318359,    14.260254,   17.966797,   22.636719,  28.520508, 35.933594,  45.273438,
    57.041016,    71.867188,   90.546875,   114.08203,  143.73438, 181.09375,  228.16406,
    287.46875,     362.1875,   456.32812,    574.9375,    724.375, 912.65625,   1149.875,
    1448.75,      1825.3125,     2299.75,      2897.5,   3650.625,    4599.5,     5795.0,
    7301.25,         9199.0,     11590.0,     14602.5,    18398.0,   23180.0,    29205.0,
    36796.0,        46360.0,     58410.0
};

static const float ff_atrac3p_mant_tab[8] = {
    0.0,
    0.74801636,
    0.44882202,
    0.32058716,
    0.20400238,
    0.1496048,
    0.07239151,
    0.035619736
};

static const uint8_t subband_to_powgrp[ATRAC3P_SUBBANDS] = {
    0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4
};

static const float noise_tab[1024] = {
    -0.01358032,  -0.05593872,   0.01696777,  -0.14871216,  -0.26412964,  -0.09893799,   0.25723267,
     0.02008057,  -0.72235107,  -0.44351196,  -0.22985840,   0.16833496,   0.46902466,   0.05917358,
    -0.15179443,   0.41299438,  -0.01287842,   0.13360596,   0.43557739,  -0.09530640,  -0.58422852,
     0.39266968,  -0.08343506,  -0.25604248,   0.22848511,   0.26013184,  -0.65588379,   0.17288208,
    -0.08673096,  -0.05203247,   0.07299805,  -0.28665161,  -0.35806274,   0.06552124,  -0.09387207,
     0.21099854,  -0.28347778,  -0.72402954,   0.05050659,  -0.10635376,  -0.18853760,   0.29724121,
     0.20703125,  -0.29791260,  -0.37634277,   0.47970581,  -0.09976196,   0.32641602,  -0.29248047,
    -0.28237915,   0.26028442,  -0.36157227,   0.22042847,  -0.03222656,  -0.37268066,  -0.03759766,
     0.09909058,   0.23284912,   0.19320679,   0.14453125,  -0.02139282,  -0.19702148,   0.31533813,
    -0.16741943,   0.35031128,  -0.35656738,  -0.66128540,  -0.00701904,   0.20898438,   0.26837158,
    -0.33706665,  -0.04568481,   0.12600708,   0.10284424,   0.07321167,  -0.18280029,   0.38101196,
     0.21301270,   0.04541016,   0.01156616,  -0.26391602,  -0.02346802,  -0.22125244,   0.29760742,
    -0.36233521,  -0.31314087,  -0.13967896,  -0.11276245,  -0.19433594,   0.34490967,   0.02343750,
     0.21963501,  -0.02777100,  -0.67678833,  -0.08999634,   0.14233398,  -0.27697754,   0.51422119,
    -0.05047607,   0.48327637,   0.37167358,  -0.60806274,   0.18728638,  -0.15191650,   0.00637817,
     0.02832031,  -0.15618896,   0.60644531,   0.21826172,   0.06384277,  -0.31863403,   0.08816528,
     0.15447998,  -0.07015991,  -0.08154297,  -0.40966797,  -0.39785767,  -0.11709595,   0.22052002,
     0.18466187,  -0.17257690,   0.03759766,  -0.06195068,   0.00433350,   0.12176514,   0.34011841,
     0.25610352,  -0.05294800,   0.41033936,   0.16854858,  -0.76187134,   0.13845825,  -0.19418335,
    -0.21524048,  -0.44412231,  -0.08160400,  -0.28195190,  -0.01873779,   0.15524292,  -0.37438965,
    -0.44860840,   0.43096924,  -0.24746704,   0.49856567,   0.14859009,   0.38159180,   0.20541382,
    -0.39175415,  -0.65850830,  -0.43716431,   0.13037109,  -0.05111694,   0.39956665,   0.21447754,
    -0.04861450,   0.33654785,   0.10589600,  -0.88085938,  -0.30822754,   0.38577271,   0.30047607,
     0.38836670,   0.09118652,  -0.36477661,  -0.01641846,  -0.23031616,   0.26058960,   0.18859863,
    -0.21868896,  -0.17861938,  -0.29754639,   0.09777832,   0.10806274,  -0.51605225,   0.00076294,
     0.13259888,   0.11090088,  -0.24084473,   0.24957275,   0.01379395,  -0.04141235,  -0.04937744,
     0.57394409,   0.27410889,   0.27587891,   0.45013428,  -0.32592773,   0.11160278,  -0.00970459,
     0.29092407,   0.03356934,  -0.70925903,   0.04882812,   0.43499756,   0.07720947,  -0.27554321,
    -0.01742554,  -0.08413696,  -0.04028320,  -0.52850342,  -0.07330322,   0.05181885,   0.21362305,
    -0.18765259,   0.07058716,  -0.03009033,   0.32662964,   0.27023315,  -0.28002930,   0.17568970,
     0.03338623,   0.30242920,  -0.03921509,   0.32174683,  -0.23733521,   0.08575439,  -0.38269043,
     0.09194946,  -0.07238770,   0.17941284,  -0.51278687,  -0.25146484,   0.19790649,  -0.19195557,
     0.16549683,   0.42456055,   0.39129639,  -0.02868652,   0.17980957,   0.24902344,  -0.76583862,
    -0.20959473,   0.61013794,   0.37011719,   0.36859131,  -0.04486084,   0.10678101,  -0.15994263,
    -0.05328369,   0.28463745,  -0.06420898,  -0.36987305,  -0.28009033,  -0.11764526,   0.04312134,
    -0.08038330,   0.04885864,  -0.03067017,  -0.00042725,   0.34289551,  -0.00988770,   0.34838867,
     0.32516479,  -0.16271973,   0.38269043,   0.03240967,   0.12417603,  -0.14331055,  -0.34902954,
    -0.18325806,   0.29421997,   0.44284058,   0.75170898,  -0.67245483,  -0.12176514,   0.27914429,
    -0.29806519,   0.19863892,   0.30087280,   0.22680664,  -0.36633301,  -0.32534790,  -0.57553101,
    -0.16641235,   0.43811035,   0.08331299,   0.15942383,   0.26516724,  -0.24240112,  -0.11761475,
    -0.16827393,  -0.14260864,   0.46343994,   0.11804199,  -0.55514526,  -0.02520752,  -0.14309692,
     0.00448608,   0.02749634,  -0.30545044,   0.70965576,   0.45108032,   0.66439819,  -0.68255615,
    -0.12496948,   0.09146118,  -0.21109009,  -0.23791504,   0.79943848,  -0.35205078,  -0.24963379,
     0.18719482,  -0.19079590,   0.07458496,   0.07623291,  -0.28781128,  -0.37121582,  -0.19580078,
    -0.01773071,  -0.16717529,   0.13040161,   0.14672852,   0.42379761,   0.03582764,   0.11431885,
     0.05145264,   0.44702148,   0.08963013,   0.01367188,  -0.54519653,  -0.12692261,   0.21176147,
     0.04925537,   0.30670166,  -0.11029053,   0.19555664,  -0.27740479,   0.23043823,   0.15554810,
    -0.19299316,  -0.25729370,   0.17800903,  -0.03579712,  -0.05065918,  -0.06933594,  -0.09500122,
    -0.07821655,   0.23889160,  -0.31900024,   0.03073120,  -0.00415039,   0.61315918,   0.37176514,
    -0.13442993,  -0.15536499,  -0.19216919,  -0.37899780,   0.19992065,   0.02630615,  -0.12573242,
     0.25927734,  -0.02447510,   0.29629517,  -0.40731812,  -0.17333984,   0.24310303,  -0.10607910,
     0.14828491,   0.08792114,  -0.18743896,  -0.05572510,  -0.04833984,   0.10473633,  -0.29028320,
    -0.67687988,  -0.28170776,  -0.41687012,   0.05413818,  -0.23284912,   0.09555054,  -0.08969116,
    -0.15112305,   0.12738037,   0.35986328,   0.28948975,   0.30691528,   0.23956299,   0.06973267,
    -0.31198120,  -0.18450928,   0.22280884,  -0.21600342,   0.23522949,  -0.61840820,  -0.13012695,
     0.26412964,   0.47320557,  -0.26440430,   0.38757324,   0.17352295,  -0.26104736,  -0.25866699,
    -0.12274170,  -0.29733276,   0.07687378,   0.18588257,  -0.08880615,   0.31185913,   0.05313110,
    -0.10885620,  -0.14901733,  -0.22323608,  -0.08538818,   0.19812012,   0.19732666,  -0.18927002,
     0.29058838,   0.25555420,  -0.48599243,   0.18768311,   0.01345825,   0.34887695,   0.21530151,
     0.19857788,   0.18661499,  -0.01394653,  -0.09063721,  -0.38781738,   0.27160645,  -0.20379639,
    -0.32119751,  -0.23889160,   0.27096558,   0.24951172,   0.07922363,   0.07479858,  -0.50946045,
     0.10220337,   0.58364868,  -0.19503784,  -0.18560791,  -0.01165771,   0.47195435,   0.22430420,
    -0.38635254,  -0.03732300,  -0.09179688,   0.06991577,   0.15106201,   0.20605469,  -0.05969238,
    -0.41821289,   0.12231445,  -0.04672241,  -0.05117798,  -0.11523438,  -0.51849365,  -0.04077148,
     0.44284058,  -0.64086914,   0.17019653,   0.02236938,   0.22848511,  -0.23214722,  -0.32354736,
    -0.14068604,  -0.29690552,  -0.19891357,   0.02774048,  -0.20965576,  -0.52191162,  -0.19299316,
    -0.07290649,   0.49053955,  -0.22302246,   0.05642700,   0.13122559,  -0.20819092,  -0.83590698,
    -0.08181763,   0.26797485,  -0.00091553,  -0.09457397,   0.17089844,  -0.27020264,   0.30270386,
     0.05496216,   0.09564209,  -0.08590698,   0.02130127,   0.35931396,   0.21728516,  -0.15396118,
    -0.05053711,   0.02719116,   0.16302490,   0.43212891,   0.10229492,  -0.40820312,   0.21646118,
     0.08435059,  -0.11145020,  -0.39962769,  -0.05618286,  -0.10223389,  -0.60839844,   0.33724976,
    -0.06341553,  -0.47369385,  -0.32852173,   0.05242920,   0.19635010,  -0.19137573,  -0.67901611,
     0.16180420,   0.05133057,  -0.22283936,   0.09646606,   0.24288940,  -0.45007324,   0.08804321,
     0.14053345,   0.22619629,  -0.01000977,   0.36355591,  -0.19863892,  -0.30364990,  -0.24118042,
    -0.57461548,   0.26498413,   0.04345703,  -0.09796143,  -0.47714233,  -0.23739624,   0.18737793,
     0.08926392,  -0.02795410,   0.00305176,  -0.08700562,  -0.38711548,   0.03222656,   0.10940552,
    -0.41906738,  -0.01620483,  -0.47061157,   0.37985229,  -0.21624756,   0.47976685,  -0.20046997,
    -0.62533569,  -0.26907349,  -0.02877808,   0.00671387,  -0.29071045,  -0.24685669,  -0.15722656,
    -0.26055908,   0.29968262,   0.28225708,  -0.08990479,  -0.16748047,  -0.46759033,  -0.25067139,
    -0.25183105,  -0.45932007,   0.05828857,   0.29006958,   0.23840332,  -0.17974854,   0.26931763,
     0.10696411,  -0.06848145,  -0.17126465,  -0.10522461,  -0.55386353,  -0.42306519,  -0.07608032,
     0.24380493,   0.38586426,   0.16882324,   0.26751709,   0.17303467,   0.35809326,  -0.22094727,
    -0.30703735,  -0.28497314,  -0.04321289,   0.15219116,  -0.17071533,  -0.39334106,   0.03439331,
    -0.10809326,  -0.30590820,   0.26449585,  -0.07412720,   0.13638306,  -0.01062012,   0.27996826,
     0.04397583,  -0.05557251,  -0.56933594,   0.03363037,  -0.00949097,   0.52642822,  -0.44329834,
     0.28308105,  -0.05499268,  -0.23312378,  -0.29870605,  -0.05123901,   0.26831055,  -0.35238647,
    -0.30993652,   0.34646606,  -0.19775391,   0.44595337,   0.13769531,   0.45358276,   0.19961548,
     0.42681885,   0.15722656,   0.00128174,   0.23757935,   0.40988159,   0.25164795,  -0.00732422,
    -0.12405396,  -0.43420410,  -0.00402832,   0.34243774,   0.36264038,   0.18807983,  -0.09301758,
    -0.10296631,   0.05532837,  -0.31652832,   0.14337158,   0.35040283,   0.32540894,   0.05728149,
    -0.12030029,  -0.25942993,  -0.20312500,  -0.16491699,  -0.46051025,  -0.08004761,   0.50772095,
     0.16168213,   0.28439331,   0.08105469,  -0.19104004,   0.38589478,  -0.16400146,  -0.25454712,
     0.20281982,  -0.20730591,  -0.06311035,   0.32937622,   0.15032959,  -0.05340576,   0.30487061,
    -0.11648560,   0.38009644,  -0.20062256,   0.43466187,   0.01150513,   0.35754395,  -0.13146973,
     0.67489624,   0.05212402,   0.27914429,  -0.39431763,   0.75308228,  -0.13366699,   0.24453735,
     0.42248535,  -0.65905762,  -0.00546265,  -0.03491211,  -0.13659668,  -0.08294678,  -0.45666504,
     0.27188110,   0.12731934,   0.61148071,   0.10449219,  -0.28836060,   0.00091553,   0.24618530,
     0.13119507,   0.05685425,   0.17355347,   0.42034912,   0.08514404,   0.24536133,   0.18951416,
    -0.19107056,  -0.15036011,   0.02334595,   0.54986572,   0.32321167,  -0.16104126,  -0.03054810,
     0.43594360,   0.17309570,   0.61053467,   0.24731445,   0.33334351,   0.15240479,   0.15588379,
     0.36425781,  -0.30407715,  -0.13302612,   0.00427246,   0.04171753,  -0.33178711,   0.34216309,
    -0.12463379,  -0.02764893,   0.05905151,  -0.31436157,   0.16531372,   0.34542847,  -0.03292847,
     0.12527466,  -0.12313843,  -0.13171387,   0.04757690,  -0.45095825,  -0.19085693,   0.35342407,
    -0.23239136,  -0.34387207,   0.11264038,  -0.15740967,   0.05273438,   0.74942017,   0.21505737,
     0.08514404,  -0.42391968,  -0.19531250,   0.35293579,   0.25305176,   0.15731812,  -0.70324707,
    -0.21591187,   0.35604858,   0.14132690,   0.11724854,   0.15853882,  -0.24597168,   0.07019043,
     0.02127075,   0.12658691,   0.06390381,  -0.12292480,   0.15441895,  -0.47640991,   0.06195068,
     0.58981323,  -0.15151978,  -0.03604126,  -0.45059204,  -0.01672363,  -0.46997070,   0.25750732,
     0.18084717,   0.06661987,   0.13253784,   0.67828369,   0.11370850,   0.11325073,  -0.04611206,
    -0.07791138,  -0.36544800,  -0.06747437,  -0.31594849,   0.16131592,   0.41983032,   0.11071777,
    -0.36889648,   0.30963135,  -0.37875366,   0.58508301,   0.00393677,   0.12338257,   0.03424072,
    -0.21728516,  -0.12838745,  -0.46981812,   0.05868530,  -0.25015259,   0.27407837,   0.65240479,
    -0.34429932,  -0.15179443,   0.14056396,   0.33505249,   0.28826904,   0.09921265,   0.34390259,
     0.13656616,  -0.23608398,   0.00863647,   0.02627563,  -0.19119263,   0.19775391,  -0.07214355,
     0.07809448,   0.03454590,  -0.03417969,   0.00033569,  -0.23095703,   0.18673706,   0.05798340,
     0.03814697,  -0.04318237,   0.05487061,   0.08633423,   0.55950928,  -0.06347656,   0.10333252,
     0.25305176,   0.05853271,   0.12246704,  -0.25543213,  -0.34262085,  -0.36437988,  -0.21304321,
    -0.05093384,   0.02777100,   0.07620239,  -0.21215820,  -0.09326172,   0.19021606,  -0.40579224,
    -0.01193237,   0.19845581,  -0.35336304,  -0.07397461,   0.20104980,   0.08615112,  -0.44375610,
     0.11419678,   0.24453735,  -0.16555786,  -0.05081177,  -0.01406860,   0.27893066,  -0.18692017,
     0.07473755,   0.03451538,  -0.39733887,   0.21548462,  -0.22534180,  -0.39651489,  -0.04989624,
    -0.57662964,   0.06390381,   0.62020874,  -0.13470459,   0.04345703,  -0.21862793,  -0.02789307,
     0.51696777,  -0.27587891,   0.39004517,   0.09857178,  -0.00738525,   0.31317139,   0.00048828,
    -0.46572876,   0.29531860,  -0.10009766,  -0.27856445,   0.03594971,   0.25048828,  -0.74584961,
    -0.25350952,  -0.03302002,   0.31188965,   0.01571655,   0.46710205,   0.21591187,   0.07260132,
    -0.42132568,  -0.53900146,  -0.13674927,  -0.16571045,  -0.34454346,   0.12359619,  -0.11184692,
     0.00967407,   0.34576416,  -0.05761719,   0.34848022,   0.17645264,  -0.39395142,   0.10339355,
     0.18215942,   0.20697021,   0.59109497,  -0.11560059,  -0.07385254,   0.10397339,   0.35437012,
    -0.22863770,   0.01794434,   0.17559814,  -0.17495728,   0.12142944,   0.10928345,  -1.00000000,
    -0.01379395,   0.21237183,  -0.27035522,   0.27319336,  -0.37066650,   0.41354370,  -0.40054321,
     0.00689697,   0.26321411,   0.39266968,   0.65298462,   0.41625977,  -0.13909912,   0.78375244,
    -0.30941772,   0.20169067,  -0.39367676,   0.94021606,  -0.24066162,   0.05557251,  -0.24533081,
    -0.05444336,  -0.76754761,  -0.19375610,  -0.11041260,  -0.17532349,   0.16006470,   0.02188110,
     0.17465210,  -0.04342651,  -0.56777954,  -0.40988159,   0.26687622,   0.11700439,  -0.00344849,
    -0.05395508,   0.37426758,  -0.40719604,  -0.15032959,  -0.01660156,   0.04196167,  -0.04559326,
    -0.12969971,   0.12011719,   0.08419800,  -0.11199951,   0.35174561,   0.10275269,  -0.25686646,
     0.48446655,   0.03225708,   0.28408813,  -0.18701172,   0.36282349,  -0.03280640,   0.32302856,
     0.17233276,   0.48269653,   0.31112671,  -0.04946899,   0.12774658,   0.52685547,   0.10211182,
     0.05953979,   0.05999756,   0.20144653,   0.00744629,   0.27316284,   0.24377441,   0.39672852,
     0.01702881,  -0.35513306,   0.11364746,  -0.13555908,   0.48880005,  -0.15417480,  -0.09149170,
    -0.02615356,   0.46246338,  -0.72250366,   0.22332764,   0.23849487,  -0.25686646,  -0.08514404,
    -0.02062988,  -0.34494019,  -0.02297974,  -0.80386353,  -0.08074951,  -0.12689209,  -0.06896973,
     0.24099731,  -0.35650635,  -0.09558105,   0.29254150,   0.23132324,  -0.16726685,   0.00000000,
    -0.24237061,   0.30899048,   0.29504395,  -0.20898438,   0.17059326,  -0.07672119,  -0.14395142,
     0.05572510,   0.20602417,  -0.51550293,  -0.03167725,  -0.48840332,  -0.20425415,   0.14144897,
     0.07275391,  -0.76669312,  -0.22488403,   0.20651245,   0.03259277,   0.00085449,   0.03039551,
     0.47555542,   0.38351440
};

static const float pwc_levs[16] = {
    3.96875, 3.15625,     2.5,    2.0, 1.59375,   1.25,     1.0, 0.78125,
    0.625,       0.5, 0.40625, 0.3125,    0.25, 0.1875, 0.15625, 0.0
};

static const uint8_t subband_to_qu[17] = {
    0, 8, 12, 16, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
};

static const int mod23_lut[26] = {
    23,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 0
};

static const float ipqf_coeffs1[ATRAC3P_PQF_FIR_LEN][16] = {
    { -5.8336207e-7,    -8.0604229e-7,    -4.2005411e-7,    -4.4400572e-8,
       3.226247e-8,      3.530856e-8,      1.2660377e-8,     0.000010516783,
      -0.000011838618,   6.005389e-7,      0.0000014333754,  0.0000023108685,
       0.0000032569742,  0.0000046192422,  0.0000063894258,  0.0000070302972 },
    { -0.0000091622824, -0.000010502935,  -0.0000079212787, -0.0000041712024,
      -0.0000026336629, -0.0000015432918, -5.7168614e-7,     0.0000018111954,
       0.000023530851,   0.00002780562,    0.000032302323,   0.000036968919,
       0.000041575615,   0.000045337845,   0.000046043948,   0.000048585582 },
    { -0.000064464548,  -0.000068306952,  -0.000073081472,  -0.00007612785,
      -0.000074850752,  -0.000070208509,  -0.000062285151,  -0.000058270442,
      -0.000056296329,  -0.000049888811,  -0.000035615325,  -0.000018532943,
       0.0000016657353,  0.00002610587,    0.000053397067,   0.00008079566 },
    { -0.00054488552,   -0.00052537228,   -0.00049731287,   -0.00045778,
      -0.00040612387,   -0.00034301577,   -0.00026866337,   -0.00018248901,
      -0.000084307925,   0.000025081157,   0.00014135583,    0.00026649953,
       0.00039945057,    0.00053928449,    0.00068422867,    0.00083093712 },
    { -0.0014771431,    -0.001283227,     -0.0010566821,    -0.00079780724,
      -0.00050782406,   -0.00018855913,    0.00015771533,    0.00052769453,
       0.00091862219,    0.001326357,      0.0017469483,     0.0021754825,
       0.0026067684,     0.0030352892,     0.0034549395,     0.0038591374 },
    { -0.0022995141,    -0.001443546,     -0.00049266568,    0.00055068987,
       0.001682895,      0.0028992873,     0.0041943151,     0.0055614738,
       0.0069935122,     0.0084823566,     0.010018963,      0.011593862,
       0.013196872,      0.014817309,      0.016444042,      0.018065533 },
    { -0.034426283,     -0.034281436,     -0.033992987,     -0.033563249,
      -0.032995768,     -0.032295227,     -0.031467363,     -0.030518902,
      -0.02945766,      -0.028291954,     -0.027031265,     -0.025685543,
      -0.024265358,     -0.022781773,     -0.021246184,     -0.019670162 },
    { -0.0030586775,    -0.0037203205,    -0.0042847847,    -0.0047529764,
      -0.0051268316,    -0.0054091476,    -0.0056034233,    -0.005714261,
      -0.0057445862,    -0.0057025906,    -0.0055920109,    -0.0054194843,
      -0.0051914565,    -0.0049146507,    -0.0045959447,    -0.0042418269 },
    { -0.0016376863,    -0.0017651899,    -0.0018608454,    -0.0019252141,
      -0.0019593791,    -0.0019653172,    -0.0019450618,    -0.0018990048,
      -0.00183808,      -0.0017501717,    -0.0016481078,    -0.0015320742,
      -0.0014046903,    -0.0012685474,    -0.001125814,     -0.00097943726 },
    { -0.00055432378,   -0.00055472925,   -0.00054783461,   -0.00053276919,
      -0.00051135791,   -0.00048466062,   -0.00045358928,   -0.00042499689,
      -0.00036942671,   -0.0003392619,    -0.00030001783,   -0.00025986304,
      -0.0002197204,    -0.00018116167,   -0.00014691355,   -0.00011279432 },
    { -0.000064147389,  -0.00006174868,   -0.000054267788,  -0.000047133824,
      -0.000042927582,  -0.000039477309,  -0.000036340745,  -0.000029687517,
      -0.000049787737,  -0.000041577889,  -0.000033864744,  -0.000026534748,
      -0.000019841305,  -0.000014789486,  -0.000013131184,  -0.0000099198869 },
    { -0.0000062990207, -0.0000072701259, -0.000011984052,  -0.000017348082,
      -0.000019907106,  -0.000021348773,  -0.000021961965,  -0.000012203576,
      -0.000010840992,   4.6299544e-7,     5.2588763e-7,     2.7792686e-7,
      -2.3649704e-7,    -0.0000010897784, -9.171448e-7,     -5.22682e-7 }
};

static const float ipqf_coeffs2[ATRAC3P_PQF_FIR_LEN][16] = {
    {  5.22682e-7,       9.171448e-7,      0.0000010897784,  2.3649704e-7,
      -2.7792686e-7,    -5.2588763e-7,    -4.6299544e-7,     0.000010840992,
      -0.000012203576,  -0.000021961965,  -0.000021348773,  -0.000019907106,
      -0.000017348082,  -0.000011984052,  -0.0000072701259, -0.0000062990207 },
    {  0.0000099198869,  0.000013131184,   0.000014789486,   0.000019841305,
       0.000026534748,   0.000033864744,   0.000041577889,   0.000049787737,
      -0.000029687517,  -0.000036340745,  -0.000039477309,  -0.000042927582,
      -0.000047133824,  -0.000054267788,  -0.00006174868,   -0.000064147389 },
    {  0.00011279432,    0.00014691355,    0.00018116167,    0.0002197204,
       0.00025986304,    0.00030001783,    0.0003392619,     0.00036942671,
      -0.00042499689,   -0.00045358928,   -0.00048466062,   -0.00051135791,
      -0.00053276919,   -0.00054783461,   -0.00055472925,   -0.00055432378 },
    {  0.00097943726,    0.001125814,      0.0012685474,     0.0014046903,
       0.0015320742,     0.0016481078,     0.0017501717,     0.00183808,
      -0.0018990048,    -0.0019450618,    -0.0019653172,    -0.0019593791,
      -0.0019252141,    -0.0018608454,    -0.0017651899,    -0.0016376863 },
    {  0.0042418269,     0.0045959447,     0.0049146507,     0.0051914565,
       0.0054194843,     0.0055920109,     0.0057025906,     0.0057445862,
      -0.005714261,     -0.0056034233,    -0.0054091476,    -0.0051268316,
      -0.0047529764,    -0.0042847847,    -0.0037203205,    -0.0030586775 },
    {  0.019670162,      0.021246184,      0.022781773,      0.024265358,
       0.025685543,      0.027031265,      0.028291954,      0.02945766,
      -0.030518902,     -0.031467363,     -0.032295227,     -0.032995768,
      -0.033563249,     -0.033992987,     -0.034281436,     -0.034426283 },
    { -0.018065533,     -0.016444042,     -0.014817309,     -0.013196872,
      -0.011593862,     -0.010018963,     -0.0084823566,    -0.0069935122,
       0.0055614738,     0.0041943151,     0.0028992873,     0.001682895,
       0.00055068987,   -0.00049266568,   -0.001443546,     -0.0022995141 },
    { -0.0038591374,    -0.0034549395,    -0.0030352892,    -0.0026067684,
      -0.0021754825,    -0.0017469483,    -0.001326357,     -0.00091862219,
       0.00052769453,    0.00015771533,   -0.00018855913,   -0.00050782406,
      -0.00079780724,   -0.0010566821,    -0.001283227,     -0.0014771431 },
    { -0.00083093712,   -0.00068422867,   -0.00053928449,   -0.00039945057,
      -0.00026649953,   -0.00014135583,   -0.000025081157,   0.000084307925,
      -0.00018248901,   -0.00026866337,   -0.00034301577,   -0.00040612387,
      -0.00045778,      -0.00049731287,   -0.00052537228,   -0.00054488552 },
    { -0.00008079566,   -0.000053397067,  -0.00002610587,   -0.0000016657353,
       0.000018532943,   0.000035615325,   0.000049888811,   0.000056296329,
      -0.000058270442,  -0.000062285151,  -0.000070208509,  -0.000074850752,
      -0.00007612785,   -0.000073081472,  -0.000068306952,  -0.000064464548 },
    { -0.000048585582,  -0.000046043948,  -0.000045337845,  -0.000041575615,
      -0.000036968919,  -0.000032302323,  -0.00002780562,   -0.000023530851,
       0.0000018111954, -5.7168614e-7,    -0.0000015432918, -0.0000026336629,
      -0.0000041712024, -0.0000079212787, -0.000010502935,  -0.0000091622824 },
    { -0.0000070302972, -0.0000063894258, -0.0000046192422, -0.0000032569742,
      -0.0000023108685, -0.0000014333754, -6.005389e-7,      0.000011838618,
       0.000010516783,   1.2660377e-8,     3.530856e-8,      3.226247e-8,
      -4.4400572e-8,    -4.2005411e-7,    -8.0604229e-7,    -5.8336207e-7 }
};

/* VLC tables */

static const uint8_t atrac3_hufftabs[][2] = {
    /* Spectral coefficient 1 - 9 entries */
    { 31, 1 }, { 32, 3 }, { 33, 3 }, { 34, 4 }, { 35, 4 },
    { 36, 5 }, { 37, 5 }, { 38, 5 }, { 39, 5 },
    /* Spectral coefficient 2 - 5 entries */
    { 31, 1 }, { 32, 3 }, { 30, 3 }, { 33, 3 }, { 29, 3 },
    /* Spectral coefficient 3 - 7 entries */
    { 31, 1 }, { 32, 3 }, { 30, 3 }, { 33, 4 },
    { 29, 4 }, { 34, 4 }, { 28, 4 },
    /* Spectral coefficient 4 - 9 entries */
    { 31, 1 }, { 32, 3 }, { 30, 3 }, { 33, 4 }, { 29, 4 },
    { 34, 5 }, { 28, 5 }, { 35, 5 }, { 27, 5 },
    /* Spectral coefficient 5 - 15 entries */
    { 31, 2 }, { 32, 3 }, { 30, 3 }, { 33, 4 }, { 29, 4 },
    { 34, 4 }, { 28, 4 }, { 38, 4 }, { 24, 4 }, { 35, 5 },
    { 27, 5 }, { 36, 6 }, { 26, 6 }, { 37, 6 }, { 25, 6 },
    /* Spectral coefficient 6 - 31 entries */
    { 31, 3 }, { 32, 4 }, { 30, 4 }, { 33, 4 }, { 29, 4 }, { 34, 4 },
    { 28, 4 }, { 46, 4 }, { 16, 4 }, { 35, 5 }, { 27, 5 }, { 36, 5 },
    { 26, 5 }, { 37, 5 }, { 25, 5 }, { 38, 6 }, { 24, 6 }, { 39, 6 },
    { 23, 6 }, { 40, 6 }, { 22, 6 }, { 41, 6 }, { 21, 6 }, { 42, 7 },
    { 20, 7 }, { 43, 7 }, { 19, 7 }, { 44, 7 }, { 18, 7 }, { 45, 7 },
    { 17, 7 },
    /* Spectral coefficient 7 - 63 entries */
    { 31, 3 }, { 62, 4 }, {  0, 4 }, { 32, 5 }, { 30, 5 }, { 33, 5 },
    { 29, 5 }, { 34, 5 }, { 28, 5 }, { 35, 5 }, { 27, 5 }, { 36, 5 },
    { 26, 5 }, { 37, 6 }, { 25, 6 }, { 38, 6 }, { 24, 6 }, { 39, 6 },
    { 23, 6 }, { 40, 6 }, { 22, 6 }, { 41, 6 }, { 21, 6 }, { 42, 6 },
    { 20, 6 }, { 43, 6 }, { 19, 6 }, { 44, 6 }, { 18, 6 }, { 45, 7 },
    { 17, 7 }, { 46, 7 }, { 16, 7 }, { 47, 7 }, { 15, 7 }, { 48, 7 },
    { 14, 7 }, { 49, 7 }, { 13, 7 }, { 50, 7 }, { 12, 7 }, { 51, 7 },
    { 11, 7 }, { 52, 8 }, { 10, 8 }, { 53, 8 }, {  9, 8 }, { 54, 8 },
    {  8, 8 }, { 55, 8 }, {  7, 8 }, { 56, 8 }, {  6, 8 }, { 57, 8 },
    {  5, 8 }, { 58, 8 }, {  4, 8 }, { 59, 8 }, {  3, 8 }, { 60, 8 },
    {  2, 8 }, { 61, 8 }, {  1, 8 },
};

static const uint8_t huff_tab_sizes[7] = {
    9, 5, 7, 9, 15, 31, 63,
};

/* selector tables */

static const uint8_t clc_length_tab[8] = { 0, 4, 3, 3, 4, 4, 5, 6 };

static const int8_t mantissa_clc_tab[4] = { 0, 1, -2, -1 };

static const int8_t mantissa_vlc_tab[18] = {
    0, 0,  0, 1,  0, -1,  1, 0,  -1, 0,  1, 1,  1, -1,  -1, 1,  -1, -1
};


/* tables for the scalefactor decoding */

static const float inv_max_quant[8] = {
      0.0,       1.0 / 1.5, 1.0 /  2.5, 1.0 /  3.5,
      1.0 / 4.5, 1.0 / 7.5, 1.0 / 15.5, 1.0 / 31.5
};

static const uint16_t subband_tab[33] = {
      0,   8,  16,  24,  32,  40,  48,  56,
     64,  80,  96, 112, 128, 144, 160, 176,
    192, 224, 256, 288, 320, 352, 384, 416,
    448, 480, 512, 576, 640, 704, 768, 896,
    1024
};

/* joint stereo related tables */
static const float matrix_coeffs[8] = {
    0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0
};


struct BitReader {
    const uint8_t* data       = nullptr;
    size_t         size_bytes = 0;
    size_t         bit_pos    = 0;

    void init(const uint8_t* buf, size_t bytes) noexcept {
        data       = buf;
        size_bytes = bytes;
        bit_pos    = 0;
    }

    [[nodiscard]] int bits_left() const noexcept {
        const size_t total = size_bytes * 8u;
        return (bit_pos <= total) ? static_cast<int>(total - bit_pos) : 0;
    }

    [[nodiscard]] uint32_t show_bits(int n) const noexcept {
        if (n <= 0 || n > 32) {
            return 0u;
        }
        const size_t byte_pos = bit_pos >> 3u;
        const int    bit_off  = static_cast<int>(bit_pos & 7u);
        uint64_t val = 0u;
        for (int i = 0; i < 5; ++i) {
            const size_t idx = byte_pos + static_cast<size_t>(i);
            const uint8_t b  = (data != nullptr && idx < size_bytes) ? data[idx] : 0u;
            val = (val << 8u) | b;
        }
        const int shift = 40 - bit_off - n;
        const uint64_t mask = (n == 32) ? 0xFFFFFFFFULL : ((1ULL << n) - 1ULL);
        return static_cast<uint32_t>((val >> shift) & mask);
    }

    void skip_bits(int n) noexcept {
        if (n > 0) {
            bit_pos += static_cast<size_t>(n);
        }
    }

    uint32_t get_bits(int n) noexcept {
        if (n <= 0) {
            return 0u;
        }
        const uint32_t v = show_bits(n);
        bit_pos += static_cast<size_t>(n);
        return v;
    }

    uint32_t get_bits1() noexcept {
        return get_bits(1);
    }

    uint32_t get_bitsz(int n) noexcept {
        return (n > 0) ? get_bits(n) : 0u;
    }

    int32_t get_sbits(int n) noexcept {
        if (n <= 0) {
            return 0;
        }
        const uint32_t v = get_bits(n);
        return static_cast<int32_t>(v << (32 - n)) >> (32 - n);
    }
};

[[nodiscard]] constexpr int32_t sign_extend(uint32_t val, int bits) noexcept {
    return static_cast<int32_t>(val << (32 - bits)) >> (32 - bits);
}

[[nodiscard]] constexpr uint32_t zero_extend(uint32_t val, int bits) noexcept {
    return (bits >= 32) ? val : (val & ((1u << bits) - 1u));
}

[[nodiscard]] inline int av_log2_u32(int v) noexcept {
    return (v > 1) ? (static_cast<int>(std::bit_width(static_cast<uint32_t>(v))) - 1) : 0;
}

struct VlcEntry {
    int16_t sym = 0;
    uint8_t len = 0;
};

struct VlcTable {
    uint32_t offset = 0;
    int      bits   = 0;
};

static std::vector<VlcEntry>       g_atrac3p_vlc_data;
static std::array<VlcTable, 4>     g_wl_vlc{};
static std::array<VlcTable, 8>     g_sf_vlc{};
static std::array<VlcTable, 4>     g_ct_vlc{};
static std::array<VlcTable, 112>   g_spec_vlc{};
static std::array<VlcTable, 11>    g_gain_vlc{};
static std::array<VlcTable, 7>     g_tone_vlc{};

static std::array<VlcEntry, 7 * 256> g_atrac3_vlc_data{};
static std::array<VlcTable, 7>       g_atrac3_vlc{};

static std::array<float, 64>   g_sine_64{};
static std::array<float, 128>  g_sine_128{};
static std::array<float, 2048> g_wave_sine_table{};
static std::array<float, 256>  g_hann_window{};
static std::array<float, 64>   g_amp_sf_tab{};
static std::array<float, 64>   g_atrac_sf_table{};
static std::array<float, 48>   g_qmf_window{};
static std::array<float, 512>  g_atrac3_mdct_window{};

template <int HalfN, int InN>
struct MdctHalfTable {
    std::array<std::array<float, InN>, HalfN> cos_d{};
    std::array<std::array<float, InN>, HalfN> cos_u{};

    void init(double scale) noexcept {
        const double phase = kPi / (4.0 * static_cast<double>(InN));
        for (int i = 0; i < HalfN; ++i) {
            const double i_d = phase * static_cast<double>(4 * HalfN - 2 * i - 1);
            const double i_u = phase * static_cast<double>(3 * InN + 2 * i + 1);
            for (int j = 0; j < InN; ++j) {
                const double a = static_cast<double>(2 * j + 1);
                cos_d[i][j] = static_cast<float>( scale * std::cos(a * i_d));
                cos_u[i][j] = static_cast<float>(-scale * std::cos(a * i_u));
            }
        }
    }

    void half_imdct(float* dst, const float* src) const noexcept {
        for (int i = 0; i < HalfN; ++i) {
            double sd = 0.0;
            double su = 0.0;
            const float* rd = cos_d[i].data();
            const float* ru = cos_u[i].data();
            for (int j = 0; j < InN; ++j) {
                const float s = src[j];
                sd += static_cast<double>(rd[j]) * static_cast<double>(s);
                su += static_cast<double>(ru[j]) * static_cast<double>(s);
            }
            dst[i]         = static_cast<float>(sd);
            dst[i + HalfN] = static_cast<float>(su);
        }
    }

    void full_imdct(float* dst, const float* src) const noexcept {
        constexpr int full_len = InN * 2;
        half_imdct(dst + HalfN, src);
        for (int i = 0; i < HalfN; ++i) {
            dst[i]                = -dst[InN - i - 1];
            dst[full_len - i - 1] =  dst[InN + i];
        }
    }
};

static MdctHalfTable<8, 16>    g_ipqf_dct{};
static MdctHalfTable<64, 128>  g_atrac3p_mdct{};
static MdctHalfTable<128, 256> g_atrac3_mdct{};
static std::once_flag          g_atrac_init_once;

inline void build_canonical_huff(const int16_t* cb, const uint8_t** xlat, VlcTable& out_vlc) {
    uint8_t lens[260]{};
    int count = 0;
    for (int b = 1; b <= 12; ++b) {
        for (int k = *cb++; k > 0; --k) {
            lens[count++] = static_cast<uint8_t>(b);
        }
    }
    const int max_len = (count > 0) ? lens[count - 1] : 1;
    const uint32_t tab_size = 1u << max_len;
    const uint32_t base = static_cast<uint32_t>(g_atrac3p_vlc_data.size());
    g_atrac3p_vlc_data.resize(base + tab_size);

    uint32_t code = 0u;
    for (int i = 0; i < count; ++i) {
        const int len = lens[i];
        const int16_t sym = static_cast<int16_t>((*xlat)[i]);
        const uint32_t prefix = code >> (32 - max_len);
        const uint32_t repeat = 1u << (max_len - len);
        for (uint32_t r = 0; r < repeat; ++r) {
            g_atrac3p_vlc_data[base + prefix + r] = VlcEntry{sym, static_cast<uint8_t>(len)};
        }
        code += 1u << (32 - len);
    }
    out_vlc.offset = base;
    out_vlc.bits   = max_len;
    *xlat += count;
}

inline void build_canonical_huff_u8(const uint8_t* cb, const uint8_t** xlat, VlcTable& out_vlc) {
    int16_t wide_cb[12];
    for (int i = 0; i < 12; ++i) {
        wide_cb[i] = static_cast<int16_t>(cb[i]);
    }
    build_canonical_huff(wide_cb, xlat, out_vlc);
}

inline int get_vlc(BitReader& gb, const VlcTable& vlc, const std::vector<VlcEntry>& storage) noexcept {
    if (vlc.bits <= 0) {
        return 0;
    }
    const uint32_t idx = gb.show_bits(vlc.bits);
    const VlcEntry e   = storage[vlc.offset + idx];
    gb.skip_bits(e.len > 0u ? static_cast<int>(e.len) : 1);
    return e.sym;
}

inline int get_vlc_at3(BitReader& gb, int tab_idx) noexcept {
    const VlcTable& vlc = g_atrac3_vlc[static_cast<size_t>(tab_idx)];
    const uint32_t idx  = gb.show_bits(vlc.bits);
    const VlcEntry e    = g_atrac3_vlc_data[vlc.offset + idx];
    gb.skip_bits(e.len > 0u ? static_cast<int>(e.len) : 1);
    return e.sym;
}

void init_atrac_static_tables() {
    std::call_once(g_atrac_init_once, []() {
        g_atrac3p_vlc_data.reserve(160000);
        const uint8_t* xlats = atrac3p_wl_ct_xlats;
        for (int i = 0; i < 4; ++i) {
            build_canonical_huff_u8(atrac3p_wl_cbs[i], &xlats, g_wl_vlc[static_cast<size_t>(i)]);
            build_canonical_huff_u8(atrac3p_ct_cbs[i], &xlats, g_ct_vlc[static_cast<size_t>(i)]);
        }
        xlats = atrac3p_sf_xlats;
        for (int i = 0; i < 8; ++i) {
            build_canonical_huff_u8(atrac3p_sf_cbs[i], &xlats, g_sf_vlc[static_cast<size_t>(i)]);
        }
        xlats = atrac3p_spectra_xlats;
        for (int i = 0; i < 112; ++i) {
            if (atrac3p_spectra_cbs[i][0] >= 0) {
                build_canonical_huff(atrac3p_spectra_cbs[i], &xlats, g_spec_vlc[static_cast<size_t>(i)]);
            } else {
                g_spec_vlc[static_cast<size_t>(i)] = g_spec_vlc[static_cast<size_t>(-atrac3p_spectra_cbs[i][0])];
            }
        }
        xlats = atrac3p_gain_xlats;
        for (int i = 0; i < 11; ++i) {
            build_canonical_huff_u8(atrac3p_gain_cbs[i], &xlats, g_gain_vlc[static_cast<size_t>(i)]);
        }
        xlats = atrac3p_tone_xlats;
        for (int i = 0; i < 7; ++i) {
            build_canonical_huff_u8(atrac3p_tone_cbs[i], &xlats, g_tone_vlc[static_cast<size_t>(i)]);
        }

        int huff_off = 0;
        for (int i = 0; i < 7; ++i) {
            const uint32_t base = static_cast<uint32_t>(i) * 256u;
            const int cnt = huff_tab_sizes[i];
            uint32_t code = 0u;
            for (int j = 0; j < cnt; ++j) {
                const int16_t sym = static_cast<int16_t>(atrac3_hufftabs[huff_off + j][0]) - 31;
                const int     len = static_cast<int>(atrac3_hufftabs[huff_off + j][1]);
                const uint32_t prefix = code >> (32 - 8);
                const uint32_t repeat = 1u << (8 - len);
                for (uint32_t r = 0; r < repeat; ++r) {
                    g_atrac3_vlc_data[base + prefix + r] = VlcEntry{sym, static_cast<uint8_t>(len)};
                }
                code += 1u << (32 - len);
            }
            g_atrac3_vlc[static_cast<size_t>(i)] = VlcTable{base, 8};
            huff_off += cnt;
        }

        for (int i = 0; i < 64; ++i) {
            g_sine_64[static_cast<size_t>(i)] = static_cast<float>(std::sin((i + 0.5) * (kPi / 128.0)));
        }
        for (int i = 0; i < 128; ++i) {
            g_sine_128[static_cast<size_t>(i)] = static_cast<float>(std::sin((i + 0.5) * (kPi / 256.0)));
        }
        for (int i = 0; i < 2048; ++i) {
            g_wave_sine_table[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * i / 2048.0));
        }
        for (int i = 0; i < 256; ++i) {
            g_hann_window[static_cast<size_t>(i)] = static_cast<float>((1.0 - std::cos(2.0 * kPi * i / 256.0)) * 0.5);
        }
        for (int i = 0; i < 64; ++i) {
            g_amp_sf_tab[static_cast<size_t>(i)] = std::exp2f((static_cast<float>(i) - 3.0f) / 4.0f);
            g_atrac_sf_table[static_cast<size_t>(i)] = static_cast<float>(std::pow(2.0, (i - 15) / 3.0));
        }

        static constexpr float qmf_48tap_half[24] = {
           -0.00001461907f, -0.00009205479f,-0.000056157569f,0.00030117269f,
            0.0002422519f,  -0.00085293897f,-0.0005205574f,  0.0020340169f,
            0.00078333891f, -0.0042153862f, -0.00075614988f, 0.0078402944f,
           -0.000061169922f,-0.01344162f,    0.0024626821f,  0.021736089f,
           -0.007801671f,   -0.034090221f,   0.01880949f,    0.054326009f,
           -0.043596379f,   -0.099384367f,   0.13207909f,    0.46424159f
        };
        for (int i = 0; i < 24; ++i) {
            const float s = qmf_48tap_half[i] * 2.0f;
            g_qmf_window[static_cast<size_t>(i)]      = s;
            g_qmf_window[static_cast<size_t>(47 - i)] = s;
        }
        for (int i = 0, j = 255; i < 128; ++i, --j) {
            const double wi = std::sin(((i + 0.5) / 256.0 - 0.5) * kPi) + 1.0;
            const double wj = std::sin(((j + 0.5) / 256.0 - 0.5) * kPi) + 1.0;
            const double w  = 0.5 * (wi * wi + wj * wj);
            g_atrac3_mdct_window[static_cast<size_t>(i)]       = static_cast<float>(wi / w);
            g_atrac3_mdct_window[static_cast<size_t>(511 - i)] = static_cast<float>(wi / w);
            g_atrac3_mdct_window[static_cast<size_t>(j)]       = static_cast<float>(wj / w);
            g_atrac3_mdct_window[static_cast<size_t>(511 - j)] = static_cast<float>(wj / w);
        }

        g_ipqf_dct.init(32.0 / 32768.0);
        g_atrac3p_mdct.init(-1.0);
        g_atrac3_mdct.init(1.0 / 32768.0);
    });
}

struct AtracGainInfo {
    int num_points = 0;
    int lev_code[7]{};
    int loc_code[7]{};
};

struct AtracGCContext {
    float gain_tab1[16]{};
    float gain_tab2[31]{};
    int   id2exp_offset = 0;
    int   loc_scale     = 0;
    int   loc_size      = 1;

    void init(int offset, int scale) noexcept {
        loc_scale     = scale;
        loc_size      = 1 << scale;
        id2exp_offset = offset;
        for (int i = 0; i < 16; ++i) {
            gain_tab1[i] = std::pow(2.0f, static_cast<float>(offset - i));
        }
        for (int i = -15; i < 16; ++i) {
            gain_tab2[i + 15] = std::pow(2.0f, -1.0f / static_cast<float>(loc_size) * static_cast<float>(i));
        }
    }

    void gain_compensation(const float* in, float* prev, const AtracGainInfo* gc_now,
                           const AtracGainInfo* gc_next, int num_samples, float* out) const noexcept {
        const float gc_scale = gc_next->num_points ? gain_tab1[gc_next->lev_code[0]] : 1.0f;
        if (!gc_now->num_points) {
            for (int pos = 0; pos < num_samples; ++pos) {
                out[pos] = in[pos] * gc_scale + prev[pos];
            }
        } else {
            int pos = 0;
            for (int i = 0; i < gc_now->num_points; ++i) {
                const int lastpos = gc_now->loc_code[i] << loc_scale;
                float lev = gain_tab1[gc_now->lev_code[i]];
                const int next_lev = (i + 1 < gc_now->num_points) ? gc_now->lev_code[i + 1] : id2exp_offset;
                const float gain_inc = gain_tab2[next_lev - gc_now->lev_code[i] + 15];
                for (; pos < lastpos && pos < num_samples; ++pos) {
                    out[pos] = (in[pos] * gc_scale + prev[pos]) * lev;
                }
                for (; pos < lastpos + loc_size && pos < num_samples; ++pos) {
                    out[pos] = (in[pos] * gc_scale + prev[pos]) * lev;
                    lev *= gain_inc;
                }
            }
            for (; pos < num_samples; ++pos) {
                out[pos] = in[pos] * gc_scale + prev[pos];
            }
        }
        std::memcpy(prev, &in[num_samples], static_cast<size_t>(num_samples) * sizeof(float));
    }
};

inline void atrac_iqmf(const float* inlo, const float* inhi, unsigned int nIn, float* pOut,
                       float* delayBuf, float* temp) noexcept {
    std::memcpy(temp, delayBuf, 46u * sizeof(float));
    float* p3 = temp + 46;
    for (unsigned int i = 0; i < nIn; i += 2u) {
        p3[2u * i + 0u] = inlo[i]      + inhi[i];
        p3[2u * i + 1u] = inlo[i]      - inhi[i];
        p3[2u * i + 2u] = inlo[i + 1u] + inhi[i + 1u];
        p3[2u * i + 3u] = inlo[i + 1u] - inhi[i + 1u];
    }
    const float* p1 = temp;
    for (unsigned int j = nIn; j != 0u; --j) {
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int i = 0; i < 48; i += 2) {
            s1 += p1[i]     * g_qmf_window[static_cast<size_t>(i)];
            s2 += p1[i + 1] * g_qmf_window[static_cast<size_t>(i + 1)];
        }
        pOut[0] = s2;
        pOut[1] = s1;
        p1 += 2;
        pOut += 2;
    }
    std::memcpy(delayBuf, temp + nIn * 2u, 46u * sizeof(float));
}

struct Atrac3pIPQFChannelCtx {
    float buf1[ATRAC3P_PQF_FIR_LEN * 2][8]{};
    float buf2[ATRAC3P_PQF_FIR_LEN * 2][8]{};
    int   pos = 0;
};

struct Atrac3pWaveEnvelope {
    int has_start_point = 0;
    int has_stop_point  = 0;
    int start_pos       = 0;
    int stop_pos        = 0;
};

struct Atrac3pWavesData {
    Atrac3pWaveEnvelope pend_env{};
    Atrac3pWaveEnvelope curr_env{};
    int num_wavs    = 0;
    int start_index = 0;
};

struct Atrac3pWaveParam {
    int freq_index  = 0;
    int amp_sf      = 0;
    int amp_index   = 0;
    int phase_index = 0;
};

struct Atrac3pChanParams {
    int     ch_num            = 0;
    int     num_coded_vals    = 0;
    int     fill_mode         = 0;
    int     split_point       = 0;
    int     table_type        = 0;
    int     qu_wordlen[32]{};
    int     qu_sf_idx[32]{};
    int     qu_tab_idx[32]{};
    int16_t spectrum[2048]{};
    uint8_t power_levs[5]{};

    uint8_t          wnd_shape_hist[2][ATRAC3P_SUBBANDS]{};
    AtracGainInfo    gain_data_hist[2][ATRAC3P_SUBBANDS]{};
    int              num_gain_subbands = 0;
    Atrac3pWavesData tones_info_hist[2][ATRAC3P_SUBBANDS]{};
};

struct Atrac3pWaveSynthParams {
    int              tones_present  = 0;
    int              amplitude_mode = 0;
    int              num_tone_bands = 0;
    uint8_t          tone_sharing[ATRAC3P_SUBBANDS]{};
    uint8_t          tone_master[ATRAC3P_SUBBANDS]{};
    uint8_t          invert_phase[ATRAC3P_SUBBANDS]{};
    int              tones_index    = 0;
    Atrac3pWaveParam waves[48]{};
};

struct Atrac3pChanUnitCtx {
    int                    unit_type          = 0;
    int                    num_quant_units    = 0;
    int                    num_subbands       = 0;
    int                    used_quant_units   = 0;
    int                    num_coded_subbands = 0;
    int                    mute_flag          = 0;
    int                    use_full_table     = 0;
    int                    noise_present      = 0;
    int                    noise_level_index  = 0;
    int                    noise_table_index  = 0;
    uint8_t                swap_channels[ATRAC3P_SUBBANDS]{};
    uint8_t                negate_coeffs[ATRAC3P_SUBBANDS]{};
    Atrac3pChanParams      channels[2]{};
    Atrac3pWaveSynthParams wave_synth_hist[2]{};
    int                    hist_idx           = 0;
    Atrac3pIPQFChannelCtx  ipqf_ctx[2]{};
    float                  prev_buf[2][ATRAC3P_FRAME_SAMPLES]{};
};

class Atrac3pDecoder {
public:
    bool init(int channels, int block_align) {
        init_atrac_static_tables();
        if (channels < 1 || channels > 2 || block_align <= 0) {
            return false;
        }
        channels_    = channels;
        block_align_ = block_align;
        gainc_ctx_.init(6, 2);
        ch_unit_ = Atrac3pChanUnitCtx{};
        ch_unit_.channels[0].ch_num = 0;
        ch_unit_.channels[1].ch_num = 1;
        return true;
    }

    void reset() {
        const int ch = channels_;
        const int ba = block_align_;
        init(ch, ba);
    }

    bool decode_frame(const uint8_t* pkt_data, int pkt_size, int16_t* out_stereo_s16) {
        if (!pkt_data || pkt_size <= 0 || !out_stereo_s16) {
            return false;
        }
        BitReader gb;
        gb.init(pkt_data, static_cast<size_t>(pkt_size));
        if (gb.get_bits1()) {
            return false;
        }
        while (gb.bits_left() >= 2) {
            const int ch_unit_id = static_cast<int>(gb.get_bits(2));
            if (ch_unit_id == CH_UNIT_TERMINATOR) {
                break;
            }
            if (ch_unit_id == CH_UNIT_EXTENSION) {
                return false;
            }
            const int expected = (channels_ == 1) ? CH_UNIT_MONO : CH_UNIT_STEREO;
            if (ch_unit_id != expected) {
                return false;
            }
            ch_unit_.unit_type = ch_unit_id;
            const int nch = ch_unit_id + 1;
            if (!decode_channel_unit(gb, nch)) {
                return false;
            }
            decode_residual_spectrum(nch);
            reconstruct_frame(nch);

            for (int s = 0; s < ATRAC3P_FRAME_SAMPLES; ++s) {
                const float fl = outp_buf_[0][s];
                const float fr = (nch >= 2) ? outp_buf_[1][s] : fl;
                const int32_t il = std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(fl * 32767.0f)), -32768, 32767);
                const int32_t ir = std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(fr * 32767.0f)), -32768, 32767);
                out_stereo_s16[s * 2 + 0] = static_cast<int16_t>(il);
                out_stereo_s16[s * 2 + 1] = static_cast<int16_t>(ir);
            }
            return true;
        }
        return false;
    }

private:
    int                channels_    = 2;
    int                block_align_ = 744;
    AtracGCContext     gainc_ctx_{};
    Atrac3pChanUnitCtx ch_unit_{};
    float samples_[2][ATRAC3P_FRAME_SAMPLES]{};
    float mdct_buf_[2][ATRAC3P_FRAME_SAMPLES]{};
    float time_buf_[2][ATRAC3P_FRAME_SAMPLES]{};
    float outp_buf_[2][ATRAC3P_FRAME_SAMPLES]{};

    static void unpack_vq_shape(int start_val, const int8_t* shape_vec, int* dst, int num_values) noexcept {
        if (num_values > 0) {
            dst[0] = dst[1] = dst[2] = start_val;
            for (int i = 3; i < num_values; ++i) {
                dst[i] = start_val - shape_vec[atrac3p_qu_num_to_seg[i] - 1];
            }
        }
    }

    bool num_coded_units(BitReader& gb, Atrac3pChanParams& chan) const noexcept {
        chan.fill_mode = static_cast<int>(gb.get_bits(2));
        if (!chan.fill_mode) {
            chan.num_coded_vals = ch_unit_.num_quant_units;
        } else {
            chan.num_coded_vals = static_cast<int>(gb.get_bits(5));
            if (chan.num_coded_vals > ch_unit_.num_quant_units) {
                return false;
            }
            if (chan.fill_mode == 3) {
                chan.split_point = static_cast<int>(gb.get_bits(2)) + (chan.ch_num << 1) + 1;
            }
        }
        return true;
    }

    bool add_wordlen_weights(Atrac3pChanParams& chan, int wtab_idx) const noexcept {
        const int8_t* weights_tab = &atrac3p_wl_weights[chan.ch_num * 3 + wtab_idx - 1][0];
        for (int i = 0; i < ch_unit_.num_quant_units; ++i) {
            chan.qu_wordlen[i] += weights_tab[i];
            if (chan.qu_wordlen[i] < 0 || chan.qu_wordlen[i] > 7) {
                return false;
            }
        }
        return true;
    }

    bool subtract_sf_weights(Atrac3pChanParams& chan, int wtab_idx) const noexcept {
        const int8_t* weights_tab = &atrac3p_sf_weights[wtab_idx - 1][0];
        for (int i = 0; i < ch_unit_.used_quant_units; ++i) {
            chan.qu_sf_idx[i] -= weights_tab[i];
            if (chan.qu_sf_idx[i] < 0 || chan.qu_sf_idx[i] > 63) {
                return false;
            }
        }
        return true;
    }

    bool decode_channel_wordlen(BitReader& gb, int ch_num) noexcept {
        Atrac3pChanParams& chan     = ch_unit_.channels[ch_num];
        Atrac3pChanParams& ref_chan = ch_unit_.channels[0];
        int weight_idx = 0;
        chan.fill_mode = 0;

        switch (gb.get_bits(2)) {
        case 0:
            for (int i = 0; i < ch_unit_.num_quant_units; ++i) {
                chan.qu_wordlen[i] = static_cast<int>(gb.get_bits(3));
            }
            break;
        case 1:
            if (ch_num) {
                if (!num_coded_units(gb, chan)) return false;
                if (chan.num_coded_vals) {
                    const VlcTable& vlc = g_wl_vlc[gb.get_bits(2)];
                    for (int i = 0; i < chan.num_coded_vals; ++i) {
                        const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                        chan.qu_wordlen[i] = (ref_chan.qu_wordlen[i] + delta) & 7;
                    }
                }
            } else {
                weight_idx = static_cast<int>(gb.get_bits(2));
                if (!num_coded_units(gb, chan)) return false;
                if (chan.num_coded_vals) {
                    const int pos = static_cast<int>(gb.get_bits(5));
                    if (pos > chan.num_coded_vals) return false;
                    const int delta_bits = static_cast<int>(gb.get_bits(2));
                    const int min_val    = static_cast<int>(gb.get_bits(3));
                    for (int i = 0; i < pos; ++i) {
                        chan.qu_wordlen[i] = static_cast<int>(gb.get_bits(3));
                    }
                    for (int i = pos; i < chan.num_coded_vals; ++i) {
                        chan.qu_wordlen[i] = (min_val + static_cast<int>(gb.get_bitsz(delta_bits))) & 7;
                    }
                }
            }
            break;
        case 2:
            if (!num_coded_units(gb, chan)) return false;
            if (ch_num && chan.num_coded_vals) {
                const VlcTable& vlc = g_wl_vlc[gb.get_bits(2)];
                int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                chan.qu_wordlen[0] = (ref_chan.qu_wordlen[0] + delta) & 7;
                for (int i = 1; i < chan.num_coded_vals; ++i) {
                    const int diff = ref_chan.qu_wordlen[i] - ref_chan.qu_wordlen[i - 1];
                    delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                    chan.qu_wordlen[i] = (chan.qu_wordlen[i - 1] + diff + delta) & 7;
                }
            } else if (chan.num_coded_vals) {
                const int flag = static_cast<int>(gb.get_bits1());
                const VlcTable& vlc = g_wl_vlc[gb.get_bits1()];
                const int start_val = static_cast<int>(gb.get_bits(3));
                unpack_vq_shape(start_val, &atrac3p_wl_shapes[start_val][gb.get_bits(4)][0],
                                chan.qu_wordlen, chan.num_coded_vals);
                if (!flag) {
                    for (int i = 0; i < chan.num_coded_vals; ++i) {
                        const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                        chan.qu_wordlen[i] = (chan.qu_wordlen[i] + delta) & 7;
                    }
                } else {
                    int i = 0;
                    for (; i < (chan.num_coded_vals & ~1); i += 2) {
                        if (!gb.get_bits1()) {
                            chan.qu_wordlen[i]     = (chan.qu_wordlen[i]     + get_vlc(gb, vlc, g_atrac3p_vlc_data)) & 7;
                            chan.qu_wordlen[i + 1] = (chan.qu_wordlen[i + 1] + get_vlc(gb, vlc, g_atrac3p_vlc_data)) & 7;
                        }
                    }
                    if (chan.num_coded_vals & 1) {
                        chan.qu_wordlen[i] = (chan.qu_wordlen[i] + get_vlc(gb, vlc, g_atrac3p_vlc_data)) & 7;
                    }
                }
            }
            break;
        case 3:
            weight_idx = static_cast<int>(gb.get_bits(2));
            if (!num_coded_units(gb, chan)) return false;
            if (chan.num_coded_vals) {
                const VlcTable& vlc = g_wl_vlc[gb.get_bits(2)];
                chan.qu_wordlen[0] = static_cast<int>(gb.get_bits(3));
                for (int i = 1; i < chan.num_coded_vals; ++i) {
                    const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                    chan.qu_wordlen[i] = (chan.qu_wordlen[i - 1] + delta) & 7;
                }
            }
            break;
        }

        if (chan.fill_mode == 2) {
            for (int i = chan.num_coded_vals; i < ch_unit_.num_quant_units; ++i) {
                chan.qu_wordlen[i] = ch_num ? static_cast<int>(gb.get_bits1()) : 1;
            }
        } else if (chan.fill_mode == 3) {
            int pos = ch_num ? (chan.num_coded_vals + chan.split_point)
                             : (ch_unit_.num_quant_units - chan.split_point);
            pos = std::min<int>(pos, 32);
            for (int i = chan.num_coded_vals; i < pos; ++i) {
                chan.qu_wordlen[i] = 1;
            }
        }

        if (weight_idx) {
            return add_wordlen_weights(chan, weight_idx);
        }
        return true;
    }

    bool decode_channel_sf_idx(BitReader& gb, int ch_num) noexcept {
        Atrac3pChanParams& chan     = ch_unit_.channels[ch_num];
        Atrac3pChanParams& ref_chan = ch_unit_.channels[0];
        int weight_idx = 0;

        auto unpack_sf_vq = [&](int* dst, int nvals) {
            const int start_val = static_cast<int>(gb.get_bits(6));
            unpack_vq_shape(start_val, &atrac3p_sf_shapes[gb.get_bits(6)][0], dst, nvals);
        };

        switch (gb.get_bits(2)) {
        case 0:
            for (int i = 0; i < ch_unit_.used_quant_units; ++i) {
                chan.qu_sf_idx[i] = static_cast<int>(gb.get_bits(6));
            }
            break;
        case 1:
            if (ch_num) {
                const VlcTable& vlc = g_sf_vlc[gb.get_bits(2)];
                for (int i = 0; i < ch_unit_.used_quant_units; ++i) {
                    const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                    chan.qu_sf_idx[i] = (ref_chan.qu_sf_idx[i] + delta) & 0x3F;
                }
            } else {
                weight_idx = static_cast<int>(gb.get_bits(2));
                if (weight_idx == 3) {
                    unpack_sf_vq(chan.qu_sf_idx, ch_unit_.used_quant_units);
                    const int num_long_vals = static_cast<int>(gb.get_bits(5));
                    const int delta_bits    = static_cast<int>(gb.get_bits(2));
                    const int min_val       = static_cast<int>(gb.get_bits(4)) - 7;
                    if (num_long_vals > 32) return false;
                    for (int i = 0; i < num_long_vals; ++i) {
                        chan.qu_sf_idx[i] = (chan.qu_sf_idx[i] + static_cast<int>(gb.get_bits(4)) - 7) & 0x3F;
                    }
                    for (int i = num_long_vals; i < ch_unit_.used_quant_units; ++i) {
                        chan.qu_sf_idx[i] = (chan.qu_sf_idx[i] + min_val + static_cast<int>(gb.get_bitsz(delta_bits))) & 0x3F;
                    }
                } else {
                    const int num_long_vals = static_cast<int>(gb.get_bits(5));
                    const int delta_bits    = static_cast<int>(gb.get_bits(3));
                    const int min_val       = static_cast<int>(gb.get_bits(6));
                    if (num_long_vals > ch_unit_.used_quant_units || delta_bits == 7) return false;
                    for (int i = 0; i < num_long_vals; ++i) {
                        chan.qu_sf_idx[i] = static_cast<int>(gb.get_bits(6));
                    }
                    for (int i = num_long_vals; i < ch_unit_.used_quant_units; ++i) {
                        chan.qu_sf_idx[i] = (min_val + static_cast<int>(gb.get_bitsz(delta_bits))) & 0x3F;
                    }
                }
            }
            break;
        case 2:
            if (ch_num) {
                const VlcTable& vlc = g_sf_vlc[gb.get_bits(2)];
                int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                chan.qu_sf_idx[0] = (ref_chan.qu_sf_idx[0] + delta) & 0x3F;
                for (int i = 1; i < ch_unit_.used_quant_units; ++i) {
                    const int diff = ref_chan.qu_sf_idx[i] - ref_chan.qu_sf_idx[i - 1];
                    delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                    chan.qu_sf_idx[i] = (chan.qu_sf_idx[i - 1] + diff + delta) & 0x3F;
                }
            } else {
                const VlcTable& vlc = g_sf_vlc[gb.get_bits(2) + 4];
                unpack_sf_vq(chan.qu_sf_idx, ch_unit_.used_quant_units);
                for (int i = 0; i < ch_unit_.used_quant_units; ++i) {
                    const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                    chan.qu_sf_idx[i] = (chan.qu_sf_idx[i] + sign_extend(static_cast<uint32_t>(delta), 4)) & 0x3F;
                }
            }
            break;
        case 3:
            if (ch_num) {
                for (int i = 0; i < ch_unit_.used_quant_units; ++i) {
                    chan.qu_sf_idx[i] = ref_chan.qu_sf_idx[i];
                }
            } else {
                weight_idx = static_cast<int>(gb.get_bits(2));
                const int vlc_sel = static_cast<int>(gb.get_bits(2));
                if (weight_idx == 3) {
                    const VlcTable& vlc = g_sf_vlc[vlc_sel + 4];
                    unpack_sf_vq(chan.qu_sf_idx, ch_unit_.used_quant_units);
                    int diff = (static_cast<int>(gb.get_bits(4)) + 56) & 0x3F;
                    chan.qu_sf_idx[0] = (chan.qu_sf_idx[0] + diff) & 0x3F;
                    for (int i = 1; i < ch_unit_.used_quant_units; ++i) {
                        const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                        diff = (diff + sign_extend(static_cast<uint32_t>(delta), 4)) & 0x3F;
                        chan.qu_sf_idx[i] = (diff + chan.qu_sf_idx[i]) & 0x3F;
                    }
                } else {
                    const VlcTable& vlc = g_sf_vlc[vlc_sel];
                    chan.qu_sf_idx[0] = static_cast<int>(gb.get_bits(6));
                    for (int i = 1; i < ch_unit_.used_quant_units; ++i) {
                        const int delta = get_vlc(gb, vlc, g_atrac3p_vlc_data);
                        chan.qu_sf_idx[i] = (chan.qu_sf_idx[i - 1] + delta) & 0x3F;
                    }
                }
            }
            break;
        }

        if (weight_idx && weight_idx < 3) {
            return subtract_sf_weights(chan, weight_idx);
        }
        return true;
    }

    bool decode_quant_wordlen(BitReader& gb, int num_channels) noexcept {
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            std::memset(ch_unit_.channels[ch_num].qu_wordlen, 0, sizeof(ch_unit_.channels[ch_num].qu_wordlen));
            if (!decode_channel_wordlen(gb, ch_num)) return false;
        }
        int i = ch_unit_.num_quant_units - 1;
        for (; i >= 0; --i) {
            if (ch_unit_.channels[0].qu_wordlen[i] ||
                (num_channels == 2 && ch_unit_.channels[1].qu_wordlen[i])) {
                break;
            }
        }
        ch_unit_.used_quant_units = i + 1;
        return true;
    }

    bool decode_scale_factors(BitReader& gb, int num_channels) noexcept {
        if (!ch_unit_.used_quant_units) return true;
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            std::memset(ch_unit_.channels[ch_num].qu_sf_idx, 0, sizeof(ch_unit_.channels[ch_num].qu_sf_idx));
            if (!decode_channel_sf_idx(gb, ch_num)) return false;
        }
        return true;
    }

    int get_num_ct_values(BitReader& gb) const noexcept {
        if (gb.get_bits1()) {
            const int n = static_cast<int>(gb.get_bits(5));
            return (n <= ch_unit_.used_quant_units) ? n : -1;
        }
        return ch_unit_.used_quant_units;
    }

    bool decode_channel_code_tab(BitReader& gb, int ch_num) noexcept {
        Atrac3pChanParams& chan     = ch_unit_.channels[ch_num];
        Atrac3pChanParams& ref_chan = ch_unit_.channels[0];
        const int mask = ch_unit_.use_full_table ? 7 : 3;
        chan.table_type = static_cast<int>(gb.get_bits1());
        const int mode = static_cast<int>(gb.get_bits(2));

        if (mode == 3 && !ch_num) {
            return true;
        }
        const int num_vals = get_num_ct_values(gb);
        if (num_vals < 0) return false;

        int pred = 0;
        const int num_bits = ch_unit_.use_full_table + 2;
        const VlcTable* vlc_tab = nullptr;
        const VlcTable* delta_vlc = nullptr;
        if (mode == 1) {
            vlc_tab = ch_unit_.use_full_table ? &g_ct_vlc[1] : &g_ct_vlc[0];
        } else if (mode == 2) {
            if (ch_unit_.use_full_table) {
                vlc_tab   = &g_ct_vlc[1];
                delta_vlc = &g_ct_vlc[2];
            } else {
                vlc_tab   = &g_ct_vlc[0];
                delta_vlc = &g_ct_vlc[0];
            }
        } else if (mode == 3) {
            vlc_tab = ch_unit_.use_full_table ? &g_ct_vlc[3] : &g_ct_vlc[0];
        }

        for (int i = 0; i < num_vals; ++i) {
            if (chan.qu_wordlen[i]) {
                int val = 0;
                switch (mode) {
                case 0:
                    val = static_cast<int>(gb.get_bits(num_bits));
                    break;
                case 1:
                    val = get_vlc(gb, *vlc_tab, g_atrac3p_vlc_data);
                    break;
                case 2:
                    val = (!i) ? get_vlc(gb, *vlc_tab, g_atrac3p_vlc_data)
                               : ((pred + get_vlc(gb, *delta_vlc, g_atrac3p_vlc_data)) & mask);
                    pred = val;
                    break;
                case 3:
                    val = (ref_chan.qu_tab_idx[i] + get_vlc(gb, *vlc_tab, g_atrac3p_vlc_data)) & mask;
                    break;
                }
                chan.qu_tab_idx[i] = val;
            } else if (ch_num && ref_chan.qu_wordlen[i]) {
                chan.qu_tab_idx[i] = static_cast<int>(gb.get_bits1());
            }
        }
        return true;
    }

    bool decode_code_table_indexes(BitReader& gb, int num_channels) noexcept {
        if (!ch_unit_.used_quant_units) return true;
        ch_unit_.use_full_table = static_cast<int>(gb.get_bits1());
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            std::memset(ch_unit_.channels[ch_num].qu_tab_idx, 0, sizeof(ch_unit_.channels[ch_num].qu_tab_idx));
            if (!decode_channel_code_tab(gb, ch_num)) return false;
        }
        return true;
    }

    static void decode_qu_spectra(BitReader& gb, const Atrac3pSpecCodeTab& tab,
                                  const VlcTable& vlc, int16_t* out, int num_specs) noexcept {
        const int group_size = tab.group_size;
        const int num_coeffs = tab.num_coeffs;
        const int bits       = tab.bits;
        const int is_signed  = tab.is_signed;

        for (int pos = 0; pos < num_specs;) {
            if (group_size == 1 || gb.get_bits1()) {
                for (int j = 0; j < group_size; ++j) {
                    uint32_t val = static_cast<uint32_t>(get_vlc(gb, vlc, g_atrac3p_vlc_data));
                    for (int i = 0; i < num_coeffs; ++i) {
                        int cf = static_cast<int>(zero_extend(val, bits));
                        if (is_signed) {
                            cf = sign_extend(static_cast<uint32_t>(cf), bits);
                        } else if (cf && gb.get_bits1()) {
                            cf = -cf;
                        }
                        if (pos < num_specs) {
                            out[pos++] = static_cast<int16_t>(cf);
                        }
                        val >>= bits;
                    }
                }
            } else {
                pos += group_size * num_coeffs;
            }
        }
    }

    void decode_spectrum(BitReader& gb, int num_channels) noexcept {
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            Atrac3pChanParams& chan = ch_unit_.channels[ch_num];
            std::memset(chan.spectrum, 0, sizeof(chan.spectrum));
            std::memset(chan.power_levs, ATRAC3P_POWER_COMP_OFF, sizeof(chan.power_levs));

            for (int qu = 0; qu < ch_unit_.used_quant_units; ++qu) {
                const int num_specs = ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu];
                const int wordlen = chan.qu_wordlen[qu];
                int       codetab = chan.qu_tab_idx[qu];
                if (wordlen) {
                    if (!ch_unit_.use_full_table) {
                        codetab = atrac3p_ct_restricted_to_full[chan.table_type][wordlen - 1][codetab & 3];
                    }
                    const int tab_index = (chan.table_type * 8 + codetab) * 7 + wordlen - 1;
                    decode_qu_spectra(gb, atrac3p_spectra_tabs[tab_index], g_spec_vlc[tab_index],
                                      &chan.spectrum[ff_atrac3p_qu_to_spec_pos[qu]], num_specs);
                } else if (ch_num && ch_unit_.channels[0].qu_wordlen[qu] && !codetab) {
                    std::memcpy(&chan.spectrum[ff_atrac3p_qu_to_spec_pos[qu]],
                                &ch_unit_.channels[0].spectrum[ff_atrac3p_qu_to_spec_pos[qu]],
                                static_cast<size_t>(num_specs) * sizeof(int16_t));
                    chan.qu_wordlen[qu] = ch_unit_.channels[0].qu_wordlen[qu];
                }
            }

            if (ch_unit_.used_quant_units > 2) {
                const int npow = atrac3p_subband_to_num_powgrps[ch_unit_.num_coded_subbands - 1];
                for (int i = 0; i < npow; ++i) {
                    chan.power_levs[i] = static_cast<uint8_t>(gb.get_bits(4));
                }
            }
        }
    }

    static int get_subband_flags(BitReader& gb, uint8_t* out, int num_flags) noexcept {
        std::memset(out, 0, static_cast<size_t>(num_flags));
        const int result = static_cast<int>(gb.get_bits1());
        if (result) {
            if (gb.get_bits1()) {
                for (int i = 0; i < num_flags; ++i) {
                    out[i] = static_cast<uint8_t>(gb.get_bits1());
                }
            } else {
                std::memset(out, 1, static_cast<size_t>(num_flags));
            }
        }
        return result;
    }

    void decode_window_shape(BitReader& gb, int num_channels) noexcept {
        const int cur = ch_unit_.hist_idx;
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            get_subband_flags(gb, ch_unit_.channels[ch_num].wnd_shape_hist[cur], ch_unit_.num_subbands);
        }
    }

    bool decode_gainc_npoints(BitReader& gb, int ch_num, int coded_subbands) noexcept {
        const int cur = ch_unit_.hist_idx;
        AtracGainInfo* dst = ch_unit_.channels[ch_num].gain_data_hist[cur];
        const AtracGainInfo* ref = ch_unit_.channels[0].gain_data_hist[cur];

        switch (gb.get_bits(2)) {
        case 0:
            for (int i = 0; i < coded_subbands; ++i) {
                dst[i].num_points = static_cast<int>(gb.get_bits(3));
            }
            break;
        case 1:
            for (int i = 0; i < coded_subbands; ++i) {
                dst[i].num_points = get_vlc(gb, g_gain_vlc[0], g_atrac3p_vlc_data);
            }
            break;
        case 2:
            if (ch_num) {
                for (int i = 0; i < coded_subbands; ++i) {
                    const int delta = get_vlc(gb, g_gain_vlc[1], g_atrac3p_vlc_data);
                    dst[i].num_points = (ref[i].num_points + delta) & 7;
                }
            } else {
                dst[0].num_points = get_vlc(gb, g_gain_vlc[0], g_atrac3p_vlc_data);
                for (int i = 1; i < coded_subbands; ++i) {
                    const int delta = get_vlc(gb, g_gain_vlc[1], g_atrac3p_vlc_data);
                    dst[i].num_points = (dst[i - 1].num_points + delta) & 7;
                }
            }
            break;
        case 3:
            if (ch_num) {
                for (int i = 0; i < coded_subbands; ++i) {
                    dst[i].num_points = ref[i].num_points;
                }
            } else {
                const int delta_bits = static_cast<int>(gb.get_bits(2));
                const int min_val    = static_cast<int>(gb.get_bits(3));
                for (int i = 0; i < coded_subbands; ++i) {
                    dst[i].num_points = min_val + static_cast<int>(gb.get_bitsz(delta_bits));
                    if (dst[i].num_points > 7) return false;
                }
            }
            break;
        }
        return true;
    }

    static void gainc_level_mode3s(AtracGainInfo& dst, const AtracGainInfo& ref) noexcept {
        for (int i = 0; i < dst.num_points; ++i) {
            dst.lev_code[i] = (i >= ref.num_points) ? 7 : ref.lev_code[i];
        }
    }

    static void gainc_level_mode1m(BitReader& gb, AtracGainInfo& dst) noexcept {
        if (dst.num_points > 0) {
            dst.lev_code[0] = get_vlc(gb, g_gain_vlc[2], g_atrac3p_vlc_data);
        }
        for (int i = 1; i < dst.num_points; ++i) {
            const int delta = get_vlc(gb, g_gain_vlc[3], g_atrac3p_vlc_data);
            dst.lev_code[i] = (dst.lev_code[i - 1] + delta) & 0xF;
        }
    }

    bool decode_gainc_levels(BitReader& gb, int ch_num, int coded_subbands) noexcept {
        const int cur = ch_unit_.hist_idx;
        AtracGainInfo* dst = ch_unit_.channels[ch_num].gain_data_hist[cur];
        const AtracGainInfo* ref = ch_unit_.channels[0].gain_data_hist[cur];

        switch (gb.get_bits(2)) {
        case 0:
            for (int sb = 0; sb < coded_subbands; ++sb) {
                for (int i = 0; i < dst[sb].num_points; ++i) {
                    dst[sb].lev_code[i] = static_cast<int>(gb.get_bits(4));
                }
            }
            break;
        case 1:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    for (int i = 0; i < dst[sb].num_points; ++i) {
                        const int delta = get_vlc(gb, g_gain_vlc[5], g_atrac3p_vlc_data);
                        const int pred = (i >= ref[sb].num_points) ? 7 : ref[sb].lev_code[i];
                        dst[sb].lev_code[i] = (pred + delta) & 0xF;
                    }
                }
            } else {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    gainc_level_mode1m(gb, dst[sb]);
                }
            }
            break;
        case 2:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    if (dst[sb].num_points > 0) {
                        if (gb.get_bits1()) {
                            gainc_level_mode1m(gb, dst[sb]);
                        } else {
                            gainc_level_mode3s(dst[sb], ref[sb]);
                        }
                    }
                }
            } else {
                if (dst[0].num_points > 0) {
                    gainc_level_mode1m(gb, dst[0]);
                }
                for (int sb = 1; sb < coded_subbands; ++sb) {
                    for (int i = 0; i < dst[sb].num_points; ++i) {
                        const int delta = get_vlc(gb, g_gain_vlc[4], g_atrac3p_vlc_data);
                        const int pred = (i >= dst[sb - 1].num_points) ? 7 : dst[sb - 1].lev_code[i];
                        dst[sb].lev_code[i] = (pred + delta) & 0xF;
                    }
                }
            }
            break;
        case 3:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    gainc_level_mode3s(dst[sb], ref[sb]);
                }
            } else {
                const int delta_bits = static_cast<int>(gb.get_bits(2));
                const int min_val    = static_cast<int>(gb.get_bits(4));
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    for (int i = 0; i < dst[sb].num_points; ++i) {
                        dst[sb].lev_code[i] = min_val + static_cast<int>(gb.get_bitsz(delta_bits));
                        if (dst[sb].lev_code[i] > 15) return false;
                    }
                }
            }
            break;
        }
        return true;
    }

    static void gainc_loc_mode0(BitReader& gb, AtracGainInfo& dst, int pos) noexcept {
        if (!pos || dst.loc_code[pos - 1] < 15) {
            dst.loc_code[pos] = static_cast<int>(gb.get_bits(5));
        } else if (dst.loc_code[pos - 1] >= 30) {
            dst.loc_code[pos] = 31;
        } else {
            const int delta_bits = av_log2_u32(30 - dst.loc_code[pos - 1]) + 1;
            dst.loc_code[pos] = dst.loc_code[pos - 1] + static_cast<int>(gb.get_bits(delta_bits)) + 1;
        }
    }

    static void gainc_loc_mode1(BitReader& gb, AtracGainInfo& dst) noexcept {
        if (dst.num_points > 0) {
            dst.loc_code[0] = static_cast<int>(gb.get_bits(5));
            for (int i = 1; i < dst.num_points; ++i) {
                const VlcTable& tab = (dst.lev_code[i] <= dst.lev_code[i - 1]) ? g_gain_vlc[7] : g_gain_vlc[9];
                dst.loc_code[i] = dst.loc_code[i - 1] + get_vlc(gb, tab, g_atrac3p_vlc_data);
            }
        }
    }

    bool decode_gainc_loc_codes(BitReader& gb, int ch_num, int coded_subbands) noexcept {
        const int cur = ch_unit_.hist_idx;
        AtracGainInfo* dst_arr = ch_unit_.channels[ch_num].gain_data_hist[cur];
        const AtracGainInfo* ref_arr = ch_unit_.channels[0].gain_data_hist[cur];

        switch (gb.get_bits(2)) {
        case 0:
            for (int sb = 0; sb < coded_subbands; ++sb) {
                for (int i = 0; i < dst_arr[sb].num_points; ++i) {
                    gainc_loc_mode0(gb, dst_arr[sb], i);
                }
            }
            break;
        case 1:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    AtracGainInfo& dst = dst_arr[sb];
                    const AtracGainInfo& ref = ref_arr[sb];
                    if (dst.num_points <= 0) continue;
                    int delta = get_vlc(gb, g_gain_vlc[10], g_atrac3p_vlc_data);
                    const int pred = (ref.num_points > 0) ? ref.loc_code[0] : 0;
                    dst.loc_code[0] = (pred + delta) & 0x1F;
                    for (int i = 1; i < dst.num_points; ++i) {
                        const bool more_than_ref = (i >= ref.num_points);
                        if (dst.lev_code[i] > dst.lev_code[i - 1]) {
                            if (more_than_ref) {
                                delta = get_vlc(gb, g_gain_vlc[9], g_atrac3p_vlc_data);
                                dst.loc_code[i] = dst.loc_code[i - 1] + delta;
                            } else {
                                if (gb.get_bits1()) gainc_loc_mode0(gb, dst, i);
                                else dst.loc_code[i] = ref.loc_code[i];
                            }
                        } else {
                            const VlcTable& tab = more_than_ref ? g_gain_vlc[7] : g_gain_vlc[10];
                            delta = get_vlc(gb, tab, g_atrac3p_vlc_data);
                            dst.loc_code[i] = more_than_ref ? (dst.loc_code[i - 1] + delta)
                                                            : ((ref.loc_code[i] + delta) & 0x1F);
                        }
                    }
                }
            } else {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    gainc_loc_mode1(gb, dst_arr[sb]);
                }
            }
            break;
        case 2:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    AtracGainInfo& dst = dst_arr[sb];
                    const AtracGainInfo& ref = ref_arr[sb];
                    if (dst.num_points <= 0) continue;
                    if (dst.num_points > ref.num_points || gb.get_bits1()) {
                        gainc_loc_mode1(gb, dst);
                    } else {
                        for (int i = 0; i < dst.num_points; ++i) dst.loc_code[i] = ref.loc_code[i];
                    }
                }
            } else {
                for (int i = 0; i < dst_arr[0].num_points; ++i) {
                    gainc_loc_mode0(gb, dst_arr[0], i);
                }
                for (int sb = 1; sb < coded_subbands; ++sb) {
                    AtracGainInfo& dst = dst_arr[sb];
                    const AtracGainInfo& prev_sb = dst_arr[sb - 1];
                    if (dst.num_points <= 0) continue;
                    int delta = get_vlc(gb, g_gain_vlc[6], g_atrac3p_vlc_data);
                    const int pred = (prev_sb.num_points > 0) ? prev_sb.loc_code[0] : 0;
                    dst.loc_code[0] = (pred + delta) & 0x1F;
                    for (int i = 1; i < dst.num_points; ++i) {
                        const int more_than_ref = (i >= prev_sb.num_points) ? 1 : 0;
                        const VlcTable& tab = g_gain_vlc[(dst.lev_code[i] > dst.lev_code[i - 1]) * 2 + more_than_ref + 6];
                        delta = get_vlc(gb, tab, g_atrac3p_vlc_data);
                        dst.loc_code[i] = more_than_ref ? (dst.loc_code[i - 1] + delta)
                                                        : ((prev_sb.loc_code[i] + delta) & 0x1F);
                    }
                }
            }
            break;
        case 3:
            if (ch_num) {
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    for (int i = 0; i < dst_arr[sb].num_points; ++i) {
                        if (i >= ref_arr[sb].num_points) gainc_loc_mode0(gb, dst_arr[sb], i);
                        else dst_arr[sb].loc_code[i] = ref_arr[sb].loc_code[i];
                    }
                }
            } else {
                const int delta_bits = static_cast<int>(gb.get_bits(2)) + 1;
                const int min_val    = static_cast<int>(gb.get_bits(5));
                for (int sb = 0; sb < coded_subbands; ++sb) {
                    for (int i = 0; i < dst_arr[sb].num_points; ++i) {
                        dst_arr[sb].loc_code[i] = min_val + i + static_cast<int>(gb.get_bits(delta_bits));
                    }
                }
            }
            break;
        }

        for (int sb = 0; sb < coded_subbands; ++sb) {
            const AtracGainInfo& dst = dst_arr[sb];
            for (int i = 0; i < dst.num_points; ++i) {
                if (dst.loc_code[i] < 0 || dst.loc_code[i] > 31 ||
                    (i && dst.loc_code[i] <= dst.loc_code[i - 1])) {
                    return false;
                }
            }
        }
        return true;
    }

    bool decode_gainc_data(BitReader& gb, int num_channels) noexcept {
        const int cur = ch_unit_.hist_idx;
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            Atrac3pChanParams& chan = ch_unit_.channels[ch_num];
            std::memset(chan.gain_data_hist[cur], 0, sizeof(chan.gain_data_hist[cur]));
            if (gb.get_bits1()) {
                const int coded_subbands = static_cast<int>(gb.get_bits(4)) + 1;
                if (gb.get_bits1()) {
                    chan.num_gain_subbands = static_cast<int>(gb.get_bits(4)) + 1;
                } else {
                    chan.num_gain_subbands = coded_subbands;
                }
                if (!decode_gainc_npoints(gb, ch_num, coded_subbands) ||
                    !decode_gainc_levels(gb, ch_num, coded_subbands) ||
                    !decode_gainc_loc_codes(gb, ch_num, coded_subbands)) {
                    return false;
                }
                if (coded_subbands > 0) {
                    for (int sb = coded_subbands; sb < chan.num_gain_subbands; ++sb) {
                        chan.gain_data_hist[cur][sb] = chan.gain_data_hist[cur][sb - 1];
                    }
                }
            } else {
                chan.num_gain_subbands = 0;
            }
        }
        return true;
    }

    void decode_tones_envelope(BitReader& gb, int ch_num, const int band_has_tones[]) noexcept {
        const int cur = ch_unit_.hist_idx;
        Atrac3pWavesData* dst = ch_unit_.channels[ch_num].tones_info_hist[cur];
        const Atrac3pWavesData* ref = ch_unit_.channels[0].tones_info_hist[cur];
        const int nbands = ch_unit_.wave_synth_hist[cur].num_tone_bands;
        if (!ch_num || !gb.get_bits1()) {
            for (int sb = 0; sb < nbands; ++sb) {
                if (!band_has_tones[sb]) continue;
                dst[sb].pend_env.has_start_point = static_cast<int>(gb.get_bits1());
                dst[sb].pend_env.start_pos = dst[sb].pend_env.has_start_point ? static_cast<int>(gb.get_bits(5)) : -1;
                dst[sb].pend_env.has_stop_point  = static_cast<int>(gb.get_bits1());
                dst[sb].pend_env.stop_pos  = dst[sb].pend_env.has_stop_point ? static_cast<int>(gb.get_bits(5)) : 32;
            }
        } else {
            for (int sb = 0; sb < nbands; ++sb) {
                if (!band_has_tones[sb]) continue;
                dst[sb].pend_env = ref[sb].pend_env;
            }
        }
    }

    bool decode_band_numwavs(BitReader& gb, int ch_num, const int band_has_tones[]) noexcept {
        const int cur = ch_unit_.hist_idx;
        Atrac3pWavesData* dst = ch_unit_.channels[ch_num].tones_info_hist[cur];
        const Atrac3pWavesData* ref = ch_unit_.channels[0].tones_info_hist[cur];
        Atrac3pWaveSynthParams& ws = ch_unit_.wave_synth_hist[cur];
        const int mode = static_cast<int>(gb.get_bits(ch_num + 1));

        switch (mode) {
        case 0:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb)
                if (band_has_tones[sb]) dst[sb].num_wavs = static_cast<int>(gb.get_bits(4));
            break;
        case 1:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb)
                if (band_has_tones[sb]) dst[sb].num_wavs = get_vlc(gb, g_tone_vlc[1], g_atrac3p_vlc_data);
            break;
        case 2:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (band_has_tones[sb]) {
                    int delta = get_vlc(gb, g_tone_vlc[2], g_atrac3p_vlc_data);
                    delta = sign_extend(static_cast<uint32_t>(delta), 3);
                    dst[sb].num_wavs = (ref[sb].num_wavs + delta) & 0xF;
                }
            }
            break;
        case 3:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb)
                if (band_has_tones[sb]) dst[sb].num_wavs = ref[sb].num_wavs;
            break;
        }

        for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
            if (band_has_tones[sb]) {
                if (ws.tones_index + dst[sb].num_wavs > 48) return false;
                dst[sb].start_index = ws.tones_index;
                ws.tones_index += dst[sb].num_wavs;
            }
        }
        return true;
    }

    void decode_tones_frequency(BitReader& gb, int ch_num, const int band_has_tones[]) noexcept {
        const int cur = ch_unit_.hist_idx;
        Atrac3pWavesData* dst = ch_unit_.channels[ch_num].tones_info_hist[cur];
        const Atrac3pWavesData* ref = ch_unit_.channels[0].tones_info_hist[cur];
        Atrac3pWaveSynthParams& ws = ch_unit_.wave_synth_hist[cur];

        if (!ch_num || !gb.get_bits1()) {
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                Atrac3pWaveParam* iwav = &ws.waves[dst[sb].start_index];
                const int direction = (dst[sb].num_wavs > 1) ? static_cast<int>(gb.get_bits1()) : 0;
                if (direction) {
                    if (dst[sb].num_wavs) {
                        iwav[dst[sb].num_wavs - 1].freq_index = static_cast<int>(gb.get_bits(10));
                    }
                    for (int i = dst[sb].num_wavs - 2; i >= 0; --i) {
                        const int nbits = av_log2_u32(iwav[i + 1].freq_index) + 1;
                        iwav[i].freq_index = static_cast<int>(gb.get_bits(nbits));
                    }
                } else {
                    for (int i = 0; i < dst[sb].num_wavs; ++i) {
                        if (!i || iwav[i - 1].freq_index < 512) {
                            iwav[i].freq_index = static_cast<int>(gb.get_bits(10));
                        } else {
                            const int nbits = av_log2_u32(1023 - iwav[i - 1].freq_index) + 1;
                            iwav[i].freq_index = static_cast<int>(gb.get_bits(nbits)) + 1024 - (1 << nbits);
                        }
                    }
                }
            }
        } else {
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                const Atrac3pWaveParam* iwav = &ws.waves[ref[sb].start_index];
                Atrac3pWaveParam* owav       = &ws.waves[dst[sb].start_index];
                for (int i = 0; i < dst[sb].num_wavs; ++i) {
                    int delta = get_vlc(gb, g_tone_vlc[6], g_atrac3p_vlc_data);
                    delta = sign_extend(static_cast<uint32_t>(delta), 8);
                    const int pred = (i < ref[sb].num_wavs) ? iwav[i].freq_index
                                     : (ref[sb].num_wavs ? iwav[ref[sb].num_wavs - 1].freq_index : 0);
                    owav[i].freq_index = (pred + delta) & 0x3FF;
                }
            }
        }
    }

    void decode_tones_amplitude(BitReader& gb, int ch_num, const int band_has_tones[]) noexcept {
        const int cur = ch_unit_.hist_idx;
        Atrac3pWavesData* dst = ch_unit_.channels[ch_num].tones_info_hist[cur];
        const Atrac3pWavesData* ref = ch_unit_.channels[0].tones_info_hist[cur];
        Atrac3pWaveSynthParams& ws = ch_unit_.wave_synth_hist[cur];
        int refwaves[48]{};

        if (ch_num) {
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                const Atrac3pWaveParam* wsrc = &ws.waves[dst[sb].start_index];
                const Atrac3pWaveParam* wref = &ws.waves[ref[sb].start_index];
                for (int j = 0; j < dst[sb].num_wavs; ++j) {
                    int fi = 0, maxdiff = 1024;
                    for (int i = 0; i < ref[sb].num_wavs; ++i) {
                        const int diff = std::abs(wsrc[j].freq_index - wref[i].freq_index);
                        if (diff < maxdiff) {
                            maxdiff = diff;
                            fi = i;
                        }
                    }
                    if (maxdiff < 8) refwaves[dst[sb].start_index + j] = fi + ref[sb].start_index;
                    else if (j < ref[sb].num_wavs) refwaves[dst[sb].start_index + j] = j + ref[sb].start_index;
                    else refwaves[dst[sb].start_index + j] = -1;
                }
            }
        }

        const int mode = static_cast<int>(gb.get_bits(ch_num + 1));
        switch (mode) {
        case 0:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                if (ws.amplitude_mode) {
                    for (int i = 0; i < dst[sb].num_wavs; ++i) {
                        ws.waves[dst[sb].start_index + i].amp_sf = static_cast<int>(gb.get_bits(6));
                    }
                } else {
                    ws.waves[dst[sb].start_index].amp_sf = static_cast<int>(gb.get_bits(6));
                }
            }
            break;
        case 1:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                if (ws.amplitude_mode) {
                    for (int i = 0; i < dst[sb].num_wavs; ++i) {
                        ws.waves[dst[sb].start_index + i].amp_sf = get_vlc(gb, g_tone_vlc[3], g_atrac3p_vlc_data) + 20;
                    }
                } else {
                    ws.waves[dst[sb].start_index].amp_sf = get_vlc(gb, g_tone_vlc[4], g_atrac3p_vlc_data) + 24;
                }
            }
            break;
        case 2:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb] || !dst[sb].num_wavs) continue;
                for (int i = 0; i < dst[sb].num_wavs; ++i) {
                    int delta = get_vlc(gb, g_tone_vlc[5], g_atrac3p_vlc_data);
                    delta = sign_extend(static_cast<uint32_t>(delta), 5);
                    const int pred = (refwaves[dst[sb].start_index + i] >= 0)
                                     ? ws.waves[refwaves[dst[sb].start_index + i]].amp_sf : 34;
                    ws.waves[dst[sb].start_index + i].amp_sf = (pred + delta) & 0x3F;
                }
            }
            break;
        case 3:
            for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
                if (!band_has_tones[sb]) continue;
                for (int i = 0; i < dst[sb].num_wavs; ++i) {
                    ws.waves[dst[sb].start_index + i].amp_sf =
                        (refwaves[dst[sb].start_index + i] >= 0)
                        ? ws.waves[refwaves[dst[sb].start_index + i]].amp_sf : 32;
                }
            }
            break;
        }
    }

    void decode_tones_phase(BitReader& gb, int ch_num, const int band_has_tones[]) noexcept {
        const int cur = ch_unit_.hist_idx;
        const Atrac3pWavesData* dst = ch_unit_.channels[ch_num].tones_info_hist[cur];
        Atrac3pWaveSynthParams& ws = ch_unit_.wave_synth_hist[cur];
        for (int sb = 0; sb < ws.num_tone_bands; ++sb) {
            if (!band_has_tones[sb]) continue;
            Atrac3pWaveParam* wparam = &ws.waves[dst[sb].start_index];
            for (int i = 0; i < dst[sb].num_wavs; ++i) {
                wparam[i].phase_index = static_cast<int>(gb.get_bits(5));
            }
        }
    }

    bool decode_tones_info(BitReader& gb, int num_channels) noexcept {
        const int cur = ch_unit_.hist_idx;
        int band_has_tones[16]{};
        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            std::memset(ch_unit_.channels[ch_num].tones_info_hist[cur], 0,
                        sizeof(ch_unit_.channels[ch_num].tones_info_hist[cur]));
        }
        Atrac3pWaveSynthParams& ws = ch_unit_.wave_synth_hist[cur];
        ws.tones_present = static_cast<int>(gb.get_bits1());
        if (!ws.tones_present) return true;

        std::memset(ws.waves, 0, sizeof(ws.waves));
        ws.amplitude_mode = static_cast<int>(gb.get_bits1());
        if (!ws.amplitude_mode) return false;

        ws.num_tone_bands = get_vlc(gb, g_tone_vlc[0], g_atrac3p_vlc_data) + 1;
        if (num_channels == 2) {
            get_subband_flags(gb, ws.tone_sharing, ws.num_tone_bands);
            get_subband_flags(gb, ws.tone_master,  ws.num_tone_bands);
            get_subband_flags(gb, ws.invert_phase, ws.num_tone_bands);
        }
        ws.tones_index = 0;

        for (int ch_num = 0; ch_num < num_channels; ++ch_num) {
            for (int i = 0; i < ws.num_tone_bands; ++i) {
                band_has_tones[i] = !ch_num ? 1 : !ws.tone_sharing[i];
            }
            decode_tones_envelope(gb, ch_num, band_has_tones);
            if (!decode_band_numwavs(gb, ch_num, band_has_tones)) return false;
            decode_tones_frequency(gb, ch_num, band_has_tones);
            decode_tones_amplitude(gb, ch_num, band_has_tones);
            decode_tones_phase(gb, ch_num, band_has_tones);
        }

        if (num_channels == 2) {
            for (int i = 0; i < ws.num_tone_bands; ++i) {
                if (ws.tone_sharing[i]) {
                    ch_unit_.channels[1].tones_info_hist[cur][i] = ch_unit_.channels[0].tones_info_hist[cur][i];
                }
                if (ws.tone_master[i]) {
                    std::swap(ch_unit_.channels[0].tones_info_hist[cur][i],
                              ch_unit_.channels[1].tones_info_hist[cur][i]);
                }
            }
        }
        return true;
    }

    bool decode_channel_unit(BitReader& gb, int num_channels) noexcept {
        ch_unit_.num_quant_units = static_cast<int>(gb.get_bits(5)) + 1;
        if (ch_unit_.num_quant_units > 28 && ch_unit_.num_quant_units < 32) {
            return false;
        }
        ch_unit_.mute_flag = static_cast<int>(gb.get_bits1());
        if (!decode_quant_wordlen(gb, num_channels)) return false;

        ch_unit_.num_subbands = atrac3p_qu_to_subband[ch_unit_.num_quant_units - 1] + 1;
        ch_unit_.num_coded_subbands = ch_unit_.used_quant_units
                                      ? (atrac3p_qu_to_subband[ch_unit_.used_quant_units - 1] + 1) : 0;

        if (!decode_scale_factors(gb, num_channels)) return false;
        if (!decode_code_table_indexes(gb, num_channels)) return false;
        decode_spectrum(gb, num_channels);

        if (num_channels == 2) {
            get_subband_flags(gb, ch_unit_.swap_channels, ch_unit_.num_coded_subbands);
            get_subband_flags(gb, ch_unit_.negate_coeffs, ch_unit_.num_coded_subbands);
        }

        decode_window_shape(gb, num_channels);
        if (!decode_gainc_data(gb, num_channels)) return false;
        if (!decode_tones_info(gb, num_channels)) return false;

        ch_unit_.noise_present = static_cast<int>(gb.get_bits1());
        if (ch_unit_.noise_present) {
            ch_unit_.noise_level_index = static_cast<int>(gb.get_bits(4));
            ch_unit_.noise_table_index = static_cast<int>(gb.get_bits(4));
        }
        return true;
    }

    void power_compensation(int ch_index, float* sp, int rng_index, int sb) const noexcept {
        const int cur  = ch_unit_.hist_idx;
        const int prev = cur ^ 1;
        const int swap_ch = (ch_unit_.unit_type == CH_UNIT_STEREO && ch_unit_.swap_channels[sb]) ? 1 : 0;
        const Atrac3pChanParams& src_ch = ch_unit_.channels[ch_index ^ swap_ch];
        if (src_ch.power_levs[subband_to_powgrp[sb]] == ATRAC3P_POWER_COMP_OFF) {
            return;
        }
        float pwcsp[ATRAC3P_SUBBAND_SAMPLES]{};
        for (int i = 0; i < ATRAC3P_SUBBAND_SAMPLES; ++i, ++rng_index) {
            pwcsp[i] = noise_tab[rng_index & 0x3FF];
        }
        const AtracGainInfo& g1 = src_ch.gain_data_hist[cur][sb];
        const AtracGainInfo& g2 = src_ch.gain_data_hist[prev][sb];
        const int gain_lev = (g1.num_points > 0) ? (6 - g1.lev_code[0]) : 0;
        int gcv = 0;
        for (int i = 0; i < g2.num_points; ++i) gcv = std::max(gcv, gain_lev - (g2.lev_code[i] - 6));
        for (int i = 0; i < g1.num_points; ++i) gcv = std::max(gcv, 6 - g1.lev_code[i]);

        const float grp_lev = pwc_levs[src_ch.power_levs[subband_to_powgrp[sb]]] / static_cast<float>(1 << gcv);
        const Atrac3pChanParams& ch = ch_unit_.channels[ch_index];
        for (int qu = subband_to_qu[sb] + (!sb ? 2 : 0); qu < subband_to_qu[sb + 1]; ++qu) {
            if (ch.qu_wordlen[qu] <= 0) continue;
            const float qu_lev = ff_atrac3p_sf_tab[ch.qu_sf_idx[qu]] *
                                 ff_atrac3p_mant_tab[ch.qu_wordlen[qu]] /
                                 static_cast<float>(1 << ch.qu_wordlen[qu]) * grp_lev;
            float* dst = &sp[ff_atrac3p_qu_to_spec_pos[qu]];
            const int nsp = ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu];
            for (int i = 0; i < nsp; ++i) {
                dst[i] += pwcsp[i] * qu_lev;
            }
        }
    }

    void decode_residual_spectrum(int num_channels) noexcept {
        int sb_RNG_index[ATRAC3P_SUBBANDS]{};
        if (ch_unit_.mute_flag) {
            for (int ch = 0; ch < num_channels; ++ch) {
                std::memset(samples_[ch], 0, sizeof(samples_[ch]));
            }
            return;
        }
        int rng_index = 0;
        for (int qu = 0; qu < ch_unit_.used_quant_units; ++qu) {
            rng_index += ch_unit_.channels[0].qu_sf_idx[qu] + ch_unit_.channels[1].qu_sf_idx[qu];
        }
        for (int sb = 0; sb < ch_unit_.num_coded_subbands; ++sb, rng_index += 128) {
            sb_RNG_index[sb] = rng_index & 0x3FC;
        }
        for (int ch = 0; ch < num_channels; ++ch) {
            std::memset(samples_[ch], 0, sizeof(samples_[ch]));
            for (int qu = 0; qu < ch_unit_.used_quant_units; ++qu) {
                const int16_t* src = &ch_unit_.channels[ch].spectrum[ff_atrac3p_qu_to_spec_pos[qu]];
                float*         dst = &samples_[ch][ff_atrac3p_qu_to_spec_pos[qu]];
                const int nsp = ff_atrac3p_qu_to_spec_pos[qu + 1] - ff_atrac3p_qu_to_spec_pos[qu];
                if (ch_unit_.channels[ch].qu_wordlen[qu] > 0) {
                    const float q = ff_atrac3p_sf_tab[ch_unit_.channels[ch].qu_sf_idx[qu]] *
                                    ff_atrac3p_mant_tab[ch_unit_.channels[ch].qu_wordlen[qu]];
                    for (int i = 0; i < nsp; ++i) {
                        dst[i] = static_cast<float>(src[i]) * q;
                    }
                }
            }
            for (int sb = 0; sb < ch_unit_.num_coded_subbands; ++sb) {
                power_compensation(ch, samples_[ch], sb_RNG_index[sb], sb);
            }
        }
        if (ch_unit_.unit_type == CH_UNIT_STEREO) {
            for (int sb = 0; sb < ch_unit_.num_coded_subbands; ++sb) {
                if (ch_unit_.swap_channels[sb]) {
                    for (int i = 0; i < ATRAC3P_SUBBAND_SAMPLES; ++i) {
                        std::swap(samples_[0][sb * ATRAC3P_SUBBAND_SAMPLES + i],
                                  samples_[1][sb * ATRAC3P_SUBBAND_SAMPLES + i]);
                    }
                }
                if (ch_unit_.negate_coeffs[sb]) {
                    for (int i = 0; i < ATRAC3P_SUBBAND_SAMPLES; ++i) {
                        samples_[1][sb * ATRAC3P_SUBBAND_SAMPLES + i] = -samples_[1][sb * ATRAC3P_SUBBAND_SAMPLES + i];
                    }
                }
            }
        }
    }

    static void waves_synth(const Atrac3pWaveSynthParams& synth_param, const Atrac3pWavesData& waves_info,
                            const Atrac3pWaveEnvelope& envelope, int invert_phase, int reg_offset, float* out) noexcept {
        const Atrac3pWaveParam* wave_param = &synth_param.waves[waves_info.start_index];
        for (int wn = 0; wn < waves_info.num_wavs; ++wn, ++wave_param) {
            const float amp = g_amp_sf_tab[wave_param->amp_sf] *
                              (!synth_param.amplitude_mode ? (static_cast<float>(wave_param->amp_index + 1) / 15.13f) : 1.0f);
            const int inc = wave_param->freq_index;
            int pos = (((wave_param->phase_index & 0x1F) << 6) - (reg_offset ^ 128) * inc) & 2047;
            for (int i = 0; i < 128; ++i) {
                out[i] += g_wave_sine_table[pos] * amp;
                pos = (pos + inc) & 2047;
            }
        }
        if (invert_phase) {
            for (int i = 0; i < 128; ++i) out[i] = -out[i];
        }
        if (envelope.has_start_point) {
            const int pos = (envelope.start_pos << 2) - reg_offset;
            if (pos > 0 && pos <= 128) {
                std::memset(out, 0, static_cast<size_t>(pos) * sizeof(float));
                if (!envelope.has_stop_point || envelope.start_pos != envelope.stop_pos) {
                    if (pos + 0 < 128) out[pos + 0] *= g_hann_window[0];
                    if (pos + 1 < 128) out[pos + 1] *= g_hann_window[32];
                    if (pos + 2 < 128) out[pos + 2] *= g_hann_window[64];
                    if (pos + 3 < 128) out[pos + 3] *= g_hann_window[96];
                }
            }
        }
        if (envelope.has_stop_point) {
            const int pos = ((envelope.stop_pos + 1) << 2) - reg_offset;
            if (pos > 0 && pos <= 128) {
                if (pos >= 4) out[pos - 4] *= g_hann_window[96];
                if (pos >= 3) out[pos - 3] *= g_hann_window[64];
                if (pos >= 2) out[pos - 2] *= g_hann_window[32];
                if (pos >= 1) out[pos - 1] *= g_hann_window[0];
                if (pos < 128) std::memset(&out[pos], 0, static_cast<size_t>(128 - pos) * sizeof(float));
            }
        }
    }

    void generate_tones(int ch_num, int sb, float* out) noexcept {
        float wavreg1[128]{};
        float wavreg2[128]{};
        const int cur  = ch_unit_.hist_idx;
        const int prev = cur ^ 1;
        const Atrac3pWavesData& tones_now = ch_unit_.channels[ch_num].tones_info_hist[prev][sb];
        Atrac3pWavesData& tones_next      = ch_unit_.channels[ch_num].tones_info_hist[cur][sb];

        if (tones_next.pend_env.has_start_point && tones_next.pend_env.start_pos < tones_next.pend_env.stop_pos) {
            tones_next.curr_env.has_start_point = 1;
            tones_next.curr_env.start_pos       = tones_next.pend_env.start_pos + 32;
        } else if (tones_now.pend_env.has_start_point) {
            tones_next.curr_env.has_start_point = 1;
            tones_next.curr_env.start_pos       = tones_now.pend_env.start_pos;
        } else {
            tones_next.curr_env.has_start_point = 0;
            tones_next.curr_env.start_pos       = 0;
        }

        if (tones_now.pend_env.has_stop_point && tones_now.pend_env.stop_pos >= tones_next.curr_env.start_pos) {
            tones_next.curr_env.has_stop_point = 1;
            tones_next.curr_env.stop_pos       = tones_now.pend_env.stop_pos;
        } else if (tones_next.pend_env.has_stop_point) {
            tones_next.curr_env.has_stop_point = 1;
            tones_next.curr_env.stop_pos       = tones_next.pend_env.stop_pos + 32;
        } else {
            tones_next.curr_env.has_stop_point = 0;
            tones_next.curr_env.stop_pos       = 64;
        }

        const int reg1_nonzero = (tones_now.curr_env.stop_pos < 32) ? 0 : 1;
        const int reg2_nonzero = (tones_next.curr_env.start_pos >= 32) ? 0 : 1;

        if (tones_now.num_wavs && reg1_nonzero) {
            waves_synth(ch_unit_.wave_synth_hist[prev], tones_now, tones_now.curr_env,
                        ch_unit_.wave_synth_hist[prev].invert_phase[sb] & ch_num, 128, wavreg1);
        }
        if (tones_next.num_wavs && reg2_nonzero) {
            waves_synth(ch_unit_.wave_synth_hist[cur], tones_next, tones_next.curr_env,
                        ch_unit_.wave_synth_hist[cur].invert_phase[sb] & ch_num, 0, wavreg2);
        }

        if (tones_now.num_wavs && tones_next.num_wavs && reg1_nonzero && reg2_nonzero) {
            for (int i = 0; i < 128; ++i) {
                wavreg1[i] *= g_hann_window[128 + i];
                wavreg2[i] *= g_hann_window[i];
            }
        } else {
            if (tones_now.num_wavs && !tones_now.curr_env.has_stop_point) {
                for (int i = 0; i < 128; ++i) wavreg1[i] *= g_hann_window[128 + i];
            }
            if (tones_next.num_wavs && !tones_next.curr_env.has_start_point) {
                for (int i = 0; i < 128; ++i) wavreg2[i] *= g_hann_window[i];
            }
        }
        for (int i = 0; i < 128; ++i) {
            out[i] += wavreg1[i] + wavreg2[i];
        }
    }

    static void atrac3p_imdct(float* pIn, float* pOut, int wind_id, int sb) noexcept {
        if (sb & 1) {
            for (int i = 0; i < ATRAC3P_SUBBAND_SAMPLES / 2; ++i) {
                std::swap(pIn[i], pIn[ATRAC3P_SUBBAND_SAMPLES - 1 - i]);
            }
        }
        g_atrac3p_mdct.full_imdct(pOut, pIn);
        if (wind_id & 2) {
            std::memset(pOut, 0, sizeof(float) * 32u);
            for (int i = 0; i < 64; ++i) pOut[32 + i] *= g_sine_64[i];
        } else {
            for (int i = 0; i < 128; ++i) pOut[i] *= g_sine_128[i];
        }
        if (wind_id & 1) {
            for (int i = 0; i < 64; ++i) pOut[160 + i] *= g_sine_64[63 - i];
            std::memset(&pOut[224], 0, sizeof(float) * 32u);
        } else {
            for (int i = 0; i < 128; ++i) pOut[128 + i] *= g_sine_128[127 - i];
        }
    }

    static void atrac3p_ipqf(Atrac3pIPQFChannelCtx& hist, const float* in, float* out) noexcept {
        float idct_in[ATRAC3P_SUBBANDS]{};
        float idct_out[ATRAC3P_SUBBANDS]{};
        std::memset(out, 0, sizeof(float) * ATRAC3P_FRAME_SAMPLES);
        for (int s = 0; s < ATRAC3P_SUBBAND_SAMPLES; ++s) {
            for (int sb = 0; sb < ATRAC3P_SUBBANDS; ++sb) {
                idct_in[sb] = in[sb * ATRAC3P_SUBBAND_SAMPLES + s];
            }
            g_ipqf_dct.half_imdct(idct_out, idct_in);
            for (int i = 0; i < 8; ++i) {
                hist.buf1[hist.pos][i] = idct_out[i + 8];
                hist.buf2[hist.pos][i] = idct_out[7 - i];
            }
            int pos_now  = hist.pos;
            int pos_next = mod23_lut[pos_now + 2];
            for (int t = 0; t < ATRAC3P_PQF_FIR_LEN; ++t) {
                for (int i = 0; i < 8; ++i) {
                    out[s * 16 + i + 0] += hist.buf1[pos_now][i]      * ipqf_coeffs1[t][i] +
                                           hist.buf2[pos_next][i]     * ipqf_coeffs2[t][i];
                    out[s * 16 + i + 8] += hist.buf1[pos_now][7 - i]  * ipqf_coeffs1[t][i + 8] +
                                           hist.buf2[pos_next][7 - i] * ipqf_coeffs2[t][i + 8];
                }
                pos_now  = mod23_lut[pos_next + 2];
                pos_next = mod23_lut[pos_now + 2];
            }
            hist.pos = mod23_lut[hist.pos];
        }
    }

    void reconstruct_frame(int num_channels) noexcept {
        const int cur  = ch_unit_.hist_idx;
        const int prev = cur ^ 1;
        for (int ch = 0; ch < num_channels; ++ch) {
            Atrac3pChanParams& chan = ch_unit_.channels[ch];
            for (int sb = 0; sb < ch_unit_.num_subbands; ++sb) {
                const int wind_id = (chan.wnd_shape_hist[prev][sb] << 1) + chan.wnd_shape_hist[cur][sb];
                atrac3p_imdct(&samples_[ch][sb * ATRAC3P_SUBBAND_SAMPLES],
                              &mdct_buf_[ch][sb * ATRAC3P_SUBBAND_SAMPLES], wind_id, sb);
                gainc_ctx_.gain_compensation(&mdct_buf_[ch][sb * ATRAC3P_SUBBAND_SAMPLES],
                                             &ch_unit_.prev_buf[ch][sb * ATRAC3P_SUBBAND_SAMPLES],
                                             &chan.gain_data_hist[prev][sb],
                                             &chan.gain_data_hist[cur][sb],
                                             ATRAC3P_SUBBAND_SAMPLES,
                                             &time_buf_[ch][sb * ATRAC3P_SUBBAND_SAMPLES]);
            }
            const int unused_samples = (ATRAC3P_SUBBANDS - ch_unit_.num_subbands) * ATRAC3P_SUBBAND_SAMPLES;
            if (unused_samples > 0) {
                const int off = ch_unit_.num_subbands * ATRAC3P_SUBBAND_SAMPLES;
                std::memset(&ch_unit_.prev_buf[ch][off], 0, static_cast<size_t>(unused_samples) * sizeof(float));
                std::memset(&time_buf_[ch][off], 0, static_cast<size_t>(unused_samples) * sizeof(float));
            }
            if (ch_unit_.wave_synth_hist[cur].tones_present || ch_unit_.wave_synth_hist[prev].tones_present) {
                for (int sb = 0; sb < ch_unit_.num_subbands; ++sb) {
                    if (chan.tones_info_hist[cur][sb].num_wavs || chan.tones_info_hist[prev][sb].num_wavs) {
                        generate_tones(ch, sb, &time_buf_[ch][sb * ATRAC3P_SUBBAND_SAMPLES]);
                    }
                }
            }
            atrac3p_ipqf(ch_unit_.ipqf_ctx[ch], time_buf_[ch], outp_buf_[ch]);
        }
        ch_unit_.hist_idx ^= 1;
    }
};

class Atrac3Decoder {
public:
    static constexpr int SAMPLES_PER_FRAME = 1024;
    static constexpr int JOINT_STEREO      = 0x12;
    static constexpr int SINGLE            = 0x02;

    bool init(int channels, int block_align, int is_joint_stereo) {
        init_atrac_static_tables();
        if (channels < 1 || channels > 2 || block_align <= 0 || block_align > 4096) {
            return false;
        }
        channels_    = channels;
        block_align_ = block_align;
        coding_mode_ = (channels == 2 && is_joint_stereo != 0) ? JOINT_STEREO : SINGLE;
        gainc_ctx_.init(4, 3);
        units_[0] = ChannelUnit{};
        units_[1] = ChannelUnit{};
        weighting_delay_[0] = 0; weighting_delay_[1] = 7;
        weighting_delay_[2] = 0; weighting_delay_[3] = 7;
        weighting_delay_[4] = 0; weighting_delay_[5] = 7;
        for (int i = 0; i < 4; ++i) {
            matrix_coeff_index_prev_[i] = 3;
            matrix_coeff_index_now_[i]  = 3;
            matrix_coeff_index_next_[i] = 3;
        }
        return true;
    }

    void reset() {
        const int ch = channels_;
        const int ba = block_align_;
        const int js = (coding_mode_ == JOINT_STEREO) ? 1 : 0;
        init(ch, ba, js);
    }

    bool decode_frame(const uint8_t* pkt_data, int pkt_size, int16_t* out_stereo_s16) {
        if (!pkt_data || pkt_size < block_align_ || !out_stereo_s16) {
            return false;
        }
        float out_samples[2][SAMPLES_PER_FRAME]{};
        if (coding_mode_ == JOINT_STEREO) {
            BitReader gb;
            gb.init(pkt_data, static_cast<size_t>(block_align_));
            if (!decode_channel_sound_unit(gb, units_[0], out_samples[0], 0)) return false;

            std::array<uint8_t, 4096 + 8> rev{};
            for (int i = 0; i < block_align_; ++i) {
                rev[static_cast<size_t>(i)] = pkt_data[block_align_ - 1 - i];
            }
            const uint8_t* ptr1 = rev.data();
            int skip = 4;
            while (*ptr1 == 0xF8u) {
                if (skip >= block_align_) return false;
                ++skip;
                ++ptr1;
            }
            const int rem_bytes = static_cast<int>(rev.data() + block_align_ - ptr1);
            if (rem_bytes <= 0) return false;
            gb.init(ptr1, static_cast<size_t>(rem_bytes));
            std::memmove(&weighting_delay_[0], &weighting_delay_[2], 4u * sizeof(int));
            weighting_delay_[4] = static_cast<int>(gb.get_bits1());
            weighting_delay_[5] = static_cast<int>(gb.get_bits(3));
            for (int i = 0; i < 4; ++i) {
                matrix_coeff_index_prev_[i] = matrix_coeff_index_now_[i];
                matrix_coeff_index_now_[i]  = matrix_coeff_index_next_[i];
                matrix_coeff_index_next_[i] = static_cast<int>(gb.get_bits(2));
            }
            if (!decode_channel_sound_unit(gb, units_[1], out_samples[1], 1)) return false;
            reverse_matrixing(out_samples[0], out_samples[1], matrix_coeff_index_prev_, matrix_coeff_index_now_);
            channel_weighting(out_samples[0], out_samples[1], weighting_delay_);
        } else {
            const int per_ch = block_align_ / channels_;
            for (int ch = 0; ch < channels_; ++ch) {
                BitReader gb;
                gb.init(pkt_data + ch * per_ch, static_cast<size_t>(per_ch));
                if (!decode_channel_sound_unit(gb, units_[ch], out_samples[ch], ch)) return false;
            }
        }

        for (int ch = 0; ch < channels_; ++ch) {
            float* p1 = out_samples[ch];
            float* p2 = p1 + 256;
            float* p3 = p2 + 256;
            float* p4 = p3 + 256;
            atrac_iqmf(p1, p2, 256u, p1, units_[ch].delay_buf1, temp_buf_);
            atrac_iqmf(p4, p3, 256u, p3, units_[ch].delay_buf2, temp_buf_);
            atrac_iqmf(p1, p3, 512u, p1, units_[ch].delay_buf3, temp_buf_);
        }
        for (int s = 0; s < SAMPLES_PER_FRAME; ++s) {
            const float fl = out_samples[0][s];
            const float fr = (channels_ >= 2) ? out_samples[1][s] : fl;
            out_stereo_s16[s * 2 + 0] = static_cast<int16_t>(std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(fl * 32767.0f)), -32768, 32767));
            out_stereo_s16[s * 2 + 1] = static_cast<int16_t>(std::clamp<int32_t>(static_cast<int32_t>(std::lrintf(fr * 32767.0f)), -32768, 32767));
        }
        return true;
    }

private:
    struct TonalComponent {
        int   pos       = 0;
        int   num_coefs = 0;
        float coef[8]{};
    };
    struct GainBlock {
        AtracGainInfo g_block[4]{};
    };
    struct ChannelUnit {
        int            bands_coded    = 0;
        int            num_components = 0;
        float          prev_frame[SAMPLES_PER_FRAME]{};
        int            gc_blk_switch  = 0;
        TonalComponent components[64]{};
        GainBlock      gain_block[2]{};
        float          spectrum[SAMPLES_PER_FRAME]{};
        float          imdct_buf[SAMPLES_PER_FRAME]{};
        float          delay_buf1[46]{};
        float          delay_buf2[46]{};
        float          delay_buf3[46]{};
    };

    int            channels_    = 2;
    int            block_align_ = 384;
    int            coding_mode_ = JOINT_STEREO;
    ChannelUnit    units_[2]{};
    int            matrix_coeff_index_prev_[4]{3, 3, 3, 3};
    int            matrix_coeff_index_now_[4]{3, 3, 3, 3};
    int            matrix_coeff_index_next_[4]{3, 3, 3, 3};
    int            weighting_delay_[6]{0, 7, 0, 7, 0, 7};
    float          temp_buf_[1070]{};
    AtracGCContext gainc_ctx_{};

    static void read_quant_spectral_coeffs(BitReader& gb, int selector, int coding_flag,
                                           int* mantissas, int num_codes) noexcept {
        if (selector == 1) num_codes /= 2;
        if (coding_flag != 0) {
            const int num_bits = clc_length_tab[selector];
            if (selector > 1) {
                for (int i = 0; i < num_codes; ++i) {
                    mantissas[i] = num_bits ? gb.get_sbits(num_bits) : 0;
                }
            } else {
                for (int i = 0; i < num_codes; ++i) {
                    const int code = num_bits ? static_cast<int>(gb.get_bits(num_bits)) : 0;
                    mantissas[i * 2 + 0] = mantissa_clc_tab[code >> 2];
                    mantissas[i * 2 + 1] = mantissa_clc_tab[code & 3];
                }
            }
        } else {
            if (selector != 1) {
                for (int i = 0; i < num_codes; ++i) {
                    mantissas[i] = get_vlc_at3(gb, selector - 1);
                }
            } else {
                for (int i = 0; i < num_codes; ++i) {
                    const int huff_symb = get_vlc_at3(gb, selector - 1);
                    const int idx = std::clamp(huff_symb, 0, 8);
                    mantissas[i * 2 + 0] = mantissa_vlc_tab[idx * 2 + 0];
                    mantissas[i * 2 + 1] = mantissa_vlc_tab[idx * 2 + 1];
                }
            }
        }
    }

    static int decode_spectrum(BitReader& gb, float* output) noexcept {
        const int num_subbands = static_cast<int>(gb.get_bits(5));
        const int coding_mode  = static_cast<int>(gb.get_bits1());
        int subband_vlc_index[32]{};
        int sf_index[32]{};
        int mantissas[128]{};
        for (int i = 0; i <= num_subbands; ++i) subband_vlc_index[i] = static_cast<int>(gb.get_bits(3));
        for (int i = 0; i <= num_subbands; ++i) {
            if (subband_vlc_index[i] != 0) sf_index[i] = static_cast<int>(gb.get_bits(6));
        }
        int i = 0;
        for (; i <= num_subbands; ++i) {
            int       first = subband_tab[i];
            const int last  = subband_tab[i + 1];
            const int size  = last - first;
            if (subband_vlc_index[i] != 0) {
                read_quant_spectral_coeffs(gb, subband_vlc_index[i], coding_mode, mantissas, size);
                const float sf = g_atrac_sf_table[sf_index[i]] * inv_max_quant[subband_vlc_index[i]];
                for (int j = 0; first < last; ++first, ++j) {
                    output[first] = static_cast<float>(mantissas[j]) * sf;
                }
            } else {
                std::memset(output + first, 0, static_cast<size_t>(size) * sizeof(float));
            }
        }
        const int tail_first = subband_tab[i];
        std::memset(output + tail_first, 0, static_cast<size_t>(SAMPLES_PER_FRAME - tail_first) * sizeof(float));
        return num_subbands;
    }

    static int decode_tonal_components(BitReader& gb, TonalComponent* components, int num_bands) noexcept {
        const int nb_components = static_cast<int>(gb.get_bits(5));
        if (nb_components == 0) return 0;
        const int coding_mode_selector = static_cast<int>(gb.get_bits(2));
        if (coding_mode_selector == 2) return -1;
        int coding_mode = coding_mode_selector & 1;
        int component_count = 0;
        int band_flags[4]{};
        int mantissa[8]{};
        for (int i = 0; i < nb_components; ++i) {
            for (int b = 0; b <= num_bands; ++b) band_flags[b] = static_cast<int>(gb.get_bits1());
            const int coded_values_per_component = static_cast<int>(gb.get_bits(3));
            const int quant_step_index           = static_cast<int>(gb.get_bits(3));
            if (quant_step_index <= 1) return -1;
            if (coding_mode_selector == 3) coding_mode = static_cast<int>(gb.get_bits1());
            for (int b = 0; b < (num_bands + 1) * 4; ++b) {
                if (band_flags[b >> 2] == 0) continue;
                const int coded_components = static_cast<int>(gb.get_bits(3));
                for (int c = 0; c < coded_components; ++c) {
                    if (component_count >= 64) return -1;
                    TonalComponent& cmp = components[component_count];
                    const int sf_index = static_cast<int>(gb.get_bits(6));
                    cmp.pos = b * 64 + static_cast<int>(gb.get_bits(6));
                    const int max_vals = SAMPLES_PER_FRAME - cmp.pos;
                    const int coded_vals = std::min(max_vals, coded_values_per_component + 1);
                    const float sf = g_atrac_sf_table[sf_index] * inv_max_quant[quant_step_index];
                    read_quant_spectral_coeffs(gb, quant_step_index, coding_mode, mantissa, coded_vals);
                    cmp.num_coefs = coded_vals;
                    for (int m = 0; m < coded_vals; ++m) {
                        cmp.coef[m] = static_cast<float>(mantissa[m]) * sf;
                    }
                    ++component_count;
                }
            }
        }
        return component_count;
    }

    static bool decode_gain_control(BitReader& gb, GainBlock& block, int num_bands) noexcept {
        int b = 0;
        for (; b <= num_bands; ++b) {
            AtracGainInfo& g = block.g_block[b];
            g.num_points = static_cast<int>(gb.get_bits(3));
            for (int j = 0; j < g.num_points; ++j) {
                g.lev_code[j] = static_cast<int>(gb.get_bits(4));
                g.loc_code[j] = static_cast<int>(gb.get_bits(5));
                if (j && g.loc_code[j] <= g.loc_code[j - 1]) return false;
            }
        }
        for (; b < 4; ++b) block.g_block[b].num_points = 0;
        return true;
    }

    static int add_tonal_components(float* spectrum, int num_components, const TonalComponent* components) noexcept {
        int last_pos = -1;
        for (int i = 0; i < num_components; ++i) {
            last_pos = std::max(components[i].pos + components[i].num_coefs, last_pos);
            for (int j = 0; j < components[i].num_coefs; ++j) {
                spectrum[components[i].pos + j] += components[i].coef[j];
            }
        }
        return last_pos;
    }

    static void imlt(float* input, float* output, int odd_band) noexcept {
        if (odd_band) {
            for (int i = 0; i < 128; ++i) std::swap(input[i], input[255 - i]);
        }
        g_atrac3_mdct.full_imdct(output, input);
        for (int i = 0; i < 512; ++i) output[i] *= g_atrac3_mdct_window[i];
    }

    bool decode_channel_sound_unit(BitReader& gb, ChannelUnit& snd, float* output, int channel_num) noexcept {
        GainBlock& gain1 = snd.gain_block[snd.gc_blk_switch];
        GainBlock& gain2 = snd.gain_block[1 - snd.gc_blk_switch];
        if (coding_mode_ == JOINT_STEREO && (channel_num % 2) == 1) {
            if (gb.get_bits(2) != 3u) return false;
        } else {
            if (gb.get_bits(6) != 0x28u) return false;
        }
        snd.bands_coded = static_cast<int>(gb.get_bits(2));
        if (!decode_gain_control(gb, gain2, snd.bands_coded)) return false;
        snd.num_components = decode_tonal_components(gb, snd.components, snd.bands_coded);
        if (snd.num_components < 0) return false;
        const int num_subbands = decode_spectrum(gb, snd.spectrum);
        const int last_tonal   = add_tonal_components(snd.spectrum, snd.num_components, snd.components);
        int num_bands = (subband_tab[num_subbands + 1] - 1) >> 8;
        if (last_tonal >= 0) num_bands = std::max((last_tonal + 256) >> 8, num_bands);
        for (int band = 0; band < 4; ++band) {
            if (band <= num_bands) imlt(&snd.spectrum[band * 256], snd.imdct_buf, band & 1);
            else std::memset(snd.imdct_buf, 0, sizeof(float) * 512u);
            gainc_ctx_.gain_compensation(snd.imdct_buf, &snd.prev_frame[band * 256],
                                         &gain1.g_block[band], &gain2.g_block[band],
                                         256, &output[band * 256]);
        }
        snd.gc_blk_switch ^= 1;
        return true;
    }

    static void reverse_matrixing(float* su1, float* su2, const int* prev_code, const int* curr_code) noexcept {
        for (int i = 0, band = 0; band < 4 * 256; band += 256, ++i) {
            const int s1 = prev_code[i];
            const int s2 = curr_code[i];
            int nsample = band;
            if (s1 != s2) {
                const float mc1_l = matrix_coeffs[s1 * 2 + 0];
                const float mc1_r = matrix_coeffs[s1 * 2 + 1];
                const float mc2_l = matrix_coeffs[s2 * 2 + 0];
                const float mc2_r = matrix_coeffs[s2 * 2 + 1];
                for (; nsample < band + 8; ++nsample) {
                    const float t  = static_cast<float>(nsample - band) * 0.125f;
                    const float c1 = su1[nsample];
                    const float c2 = su2[nsample];
                    const float out1 = c1 * (mc1_l + t * (mc2_l - mc1_l)) + c2 * (mc1_r + t * (mc2_r - mc1_r));
                    su1[nsample] = out1;
                    su2[nsample] = c1 * 2.0f - out1;
                }
            }
            switch (s2) {
            case 0:
                for (; nsample < band + 256; ++nsample) {
                    const float c1 = su1[nsample], c2 = su2[nsample];
                    su1[nsample] = c2 * 2.0f;
                    su2[nsample] = (c1 - c2) * 2.0f;
                }
                break;
            case 1:
                for (; nsample < band + 256; ++nsample) {
                    const float c1 = su1[nsample], c2 = su2[nsample];
                    su1[nsample] = (c1 + c2) * 2.0f;
                    su2[nsample] = c2 * -2.0f;
                }
                break;
            default:
                for (; nsample < band + 256; ++nsample) {
                    const float c1 = su1[nsample], c2 = su2[nsample];
                    su1[nsample] = c1 + c2;
                    su2[nsample] = c1 - c2;
                }
                break;
            }
        }
    }

    static void get_channel_weights(int index, int flag, float ch[2]) noexcept {
        if (index == 7) {
            ch[0] = 1.0f; ch[1] = 1.0f;
        } else {
            ch[0] = static_cast<float>(index & 7) / 7.0f;
            ch[1] = std::sqrt(2.0f - ch[0] * ch[0]);
            if (flag) std::swap(ch[0], ch[1]);
        }
    }

    static void channel_weighting(float* su1, float* su2, const int* p3) noexcept {
        if (p3[1] != 7 || p3[3] != 7) {
            float w[2][2]{};
            get_channel_weights(p3[1], p3[0], w[0]);
            get_channel_weights(p3[3], p3[2], w[1]);
            for (int band = 256; band < 4 * 256; band += 256) {
                int nsample = band;
                for (; nsample < band + 8; ++nsample) {
                    const float t = static_cast<float>(nsample - band) * 0.125f;
                    su1[nsample] *= w[0][0] + t * (w[0][1] - w[0][0]);
                    su2[nsample] *= w[1][0] + t * (w[1][1] - w[1][0]);
                }
                for (; nsample < band + 256; ++nsample) {
                    su1[nsample] *= w[1][0];
                    su2[nsample] *= w[1][1];
                }
            }
        }
    }
};

struct AtracDecoder {
    static constexpr uint32_t STASH_CAP_FRAMES = 4096u;
    static constexpr uint32_t STASH_MASK       = STASH_CAP_FRAMES - 1u;

    uint16_t format_tag        = 0;
    uint32_t samples_per_frame = 2048;
    uint32_t delay_remaining   = 0;
    uint32_t stash_read        = 0;
    uint32_t stash_count       = 0;
    std::unique_ptr<Atrac3pDecoder> at3p;
    std::unique_ptr<Atrac3Decoder>  at3;
    std::array<int16_t, STASH_CAP_FRAMES * 2u> stash_pcm{};
    std::array<int16_t, 2048u * 2u>            frame_pcm{};

    bool init(uint16_t fmt, uint16_t channels, uint16_t block_align, uint16_t at3_coding_mode, uint32_t enc_delay) {
        format_tag        = fmt;
        samples_per_frame = (fmt == 0x0270u) ? 1024u : 2048u;
        delay_remaining   = enc_delay;
        stash_read        = 0u;
        stash_count       = 0u;
        at3p.reset();
        at3.reset();
        if (fmt == 0xFFFEu) {
            at3p = std::make_unique<Atrac3pDecoder>();
            return at3p->init(channels, block_align);
        } else if (fmt == 0x0270u) {
            at3 = std::make_unique<Atrac3Decoder>();
            return at3->init(channels, block_align, at3_coding_mode);
        }
        return false;
    }

    void reset_for_seek(uint32_t skip_samples) {
        delay_remaining = skip_samples;
        stash_read      = 0u;
        stash_count     = 0u;
        if (at3p) at3p->reset();
        if (at3)  at3->reset();
    }

    void pop_stereo_s16(uint8_t* dst, uint32_t frames) noexcept {
        const uint32_t take = std::min<uint32_t>(frames, stash_count);
        if (dst != nullptr && take > 0u) {
            const uint32_t first = std::min<uint32_t>(take, STASH_CAP_FRAMES - stash_read);
            std::memcpy(dst, &stash_pcm[static_cast<size_t>(stash_read) * 2u],
                        static_cast<size_t>(first) * 2u * sizeof(int16_t));
            const uint32_t second = take - first;
            if (second > 0u) {
                std::memcpy(dst + static_cast<size_t>(first) * 2u * sizeof(int16_t),
                            stash_pcm.data(),
                            static_cast<size_t>(second) * 2u * sizeof(int16_t));
            }
        }
        stash_read   = (stash_read + take) & STASH_MASK;
        stash_count -= take;
    }

    bool decode_and_push(const uint8_t* frame_data, int frame_size) {
        bool ok = false;
        if (at3p) {
            ok = at3p->decode_frame(frame_data, frame_size, frame_pcm.data());
        } else if (at3) {
            ok = at3->decode_frame(frame_data, frame_size, frame_pcm.data());
        }
        if (!ok) {
            std::memset(frame_pcm.data(), 0, static_cast<size_t>(samples_per_frame) * 2u * sizeof(int16_t));
        }
        uint32_t start = 0u;
        if (delay_remaining > 0u) {
            start = std::min<uint32_t>(delay_remaining, samples_per_frame);
            delay_remaining -= start;
        }
        if (start < samples_per_frame) {
            const uint32_t push_frames = std::min<uint32_t>(
                samples_per_frame - start, STASH_CAP_FRAMES - stash_count);
            if (push_frames > 0u) {
                const uint32_t write_idx = (stash_read + stash_count) & STASH_MASK;
                const uint32_t first     = std::min<uint32_t>(push_frames, STASH_CAP_FRAMES - write_idx);
                std::memcpy(&stash_pcm[static_cast<size_t>(write_idx) * 2u],
                            &frame_pcm[static_cast<size_t>(start) * 2u],
                            static_cast<size_t>(first) * 2u * sizeof(int16_t));
                const uint32_t second = push_frames - first;
                if (second > 0u) {
                    std::memcpy(stash_pcm.data(),
                                &frame_pcm[static_cast<size_t>(start + first) * 2u],
                                static_cast<size_t>(second) * 2u * sizeof(int16_t));
                }
                stash_count += push_frames;
            }
        }
        return ok;
    }
};

std::array<std::unique_ptr<AtracDecoder>, MAX_ATRAC_IDS> g_atrac_decoders{};

} // namespace atrac_codec

// ============================================================================
// sceAtrac3plus: RIFF/AT3/AT3+ header parsing + stream state machine
// ============================================================================

AtracContext* get_atrac(int32_t id) {
    if (id < 0 || id >= MAX_ATRAC_IDS) {
        return nullptr;
    }
    auto& atrac = g_atracs[static_cast<size_t>(id)];
    return atrac.in_use ? &atrac : nullptr;
}

void parse_atrac_riff(AtracContext& a, uint32_t initial_valid_bytes, const GuestMemory& mem) {
    a.format_tag        = 0xFFFEu;
    a.channels          = 2u;
    a.sample_rate       = SAMPLE_RATE_HZ;
    a.block_align       = 744u;
    a.at3_coding_mode   = 1u;
    a.samples_per_frame = 2048u;
    a.data_offset       = 0u;
    a.data_size         = 0u;
    a.total_file_size   = a.buf_size;
    a.end_sample        = 0u;
    a.enc_delay         = 0u;
    a.loop_start_sample = 0xFFFFFFFFu;
    a.loop_end_sample   = 0xFFFFFFFFu;
    a.current_sample    = 0u;
    a.ended             = false;
    a.last_error        = 0u;

    const uint32_t inspect_bytes = std::min<uint32_t>(initial_valid_bytes, 4096u);
    if (a.buf_addr != 0u && inspect_bytes >= 44u && mem.is_valid(a.buf_addr, inspect_bytes)) {
        const uint8_t* p = mem.ptr(a.buf_addr);
        if (p[0] == 'R' && p[1] == 'I' && p[2] == 'F' && p[3] == 'F' &&
            p[8] == 'W' && p[9] == 'A' && p[10] == 'V' && p[11] == 'E') {
            const uint32_t riff_size = read_le32(p + 4u);
            if (riff_size >= 36u && riff_size <= 0x7FFFFFF0u) {
                a.total_file_size = riff_size + 8u;
            }
            uint32_t off = 12u;
            while (off + 8u <= inspect_bytes) {
                const uint8_t* cid        = p + off;
                const uint32_t chunk_size = read_le32(p + off + 4u);
                const uint32_t payload    = off + 8u;
                const bool     payload_ok = (chunk_size <= inspect_bytes - payload);

                if (cid[0] == 'f' && cid[1] == 'm' && cid[2] == 't' && cid[3] == ' ' && payload_ok && chunk_size >= 16u) {
                    const uint8_t* fmt = p + payload;
                    a.format_tag       = read_le16(fmt + 0u);
                    a.channels         = std::max<uint16_t>(1u, read_le16(fmt + 2u));
                    a.sample_rate      = read_le32(fmt + 4u);
                    a.block_align      = read_le16(fmt + 12u);
                    if (a.format_tag == 0x0270u) {
                        a.samples_per_frame = 1024u;
                        if (chunk_size >= 26u) {
                            a.at3_coding_mode = read_le16(fmt + 24u);
                        }
                    } else if (a.format_tag == 0x0001u) {
                        a.samples_per_frame = 1024u;
                    } else {
                        a.samples_per_frame = 2048u;
                    }
                } else if (cid[0] == 'f' && cid[1] == 'a' && cid[2] == 'c' && cid[3] == 't' && payload_ok && chunk_size >= 4u) {
                    const uint8_t* fact = p + payload;
                    a.end_sample        = read_le32(fact + 0u);
                    if (chunk_size >= 8u) {
                        a.enc_delay = read_le32(fact + 4u);
                    }
                } else if (cid[0] == 's' && cid[1] == 'm' && cid[2] == 'p' && cid[3] == 'l' && payload_ok && chunk_size >= 60u) {
                    const uint8_t* smpl      = p + payload;
                    const uint32_t num_loops = read_le32(smpl + 28u);
                    if (num_loops > 0u) {
                        a.loop_start_sample = read_le32(smpl + 44u);
                        a.loop_end_sample   = read_le32(smpl + 48u);
                    }
                } else if (cid[0] == 'd' && cid[1] == 'a' && cid[2] == 't' && cid[3] == 'a') {
                    a.data_offset = payload;
                    a.data_size   = chunk_size;
                    break;
                }

                if (chunk_size > 0x7FFFFFF0u) {
                    break;
                }
                const uint32_t step = 8u + ((chunk_size + 1u) & ~1u);
                if (step < 8u || off > inspect_bytes - step) {
                    break;
                }
                off += step;
            }
        }
    }

    if (a.block_align == 0u) {
        a.block_align = (a.format_tag == 0x0270u) ? 384u : 744u;
    }
    if (a.data_offset == 0u) {
        a.data_offset = std::min<uint32_t>(64u, a.total_file_size);
        a.data_size   = (a.total_file_size > a.data_offset) ? (a.total_file_size - a.data_offset) : 0u;
    }
    if (a.total_file_size < a.data_offset + a.data_size) {
        a.total_file_size = a.data_offset + a.data_size;
    }
    if (a.end_sample == 0u && a.data_size > 0u) {
        if (a.format_tag == 0x0001u) {
            const uint32_t frame_bytes = static_cast<uint32_t>(a.channels) * sizeof(int16_t);
            a.end_sample = (frame_bytes > 0u) ? (a.data_size / frame_bytes) : 0u;
        } else {
            a.end_sample = (a.data_size / a.block_align) * a.samples_per_frame;
        }
    }

    a.is_streaming          = (a.buf_size > 0u) && (a.buf_size < a.total_file_size);
    a.stream_bytes_fed      = std::min<uint32_t>(initial_valid_bytes, a.total_file_size);
    a.stream_bytes_consumed = std::min<uint32_t>(a.data_offset, a.stream_bytes_fed);
    a.ended                 = (a.end_sample == 0u);
}

int32_t alloc_atrac_slot(uint32_t buf_addr, uint32_t read_size, uint32_t buf_size, const GuestMemory& mem) {
    for (int32_t i = 0; i < MAX_ATRAC_IDS; ++i) {
        auto& atrac = g_atracs[static_cast<size_t>(i)];
        if (!atrac.in_use) {
            atrac          = AtracContext{};
            atrac.in_use   = true;
            atrac.buf_addr = buf_addr;
            atrac.buf_size = buf_size;
            parse_atrac_riff(atrac, read_size, mem);
            atrac_codec::g_atrac_decoders[static_cast<size_t>(i)].reset();
            if (atrac.format_tag == 0xFFFEu || atrac.format_tag == 0x0270u) {
                auto dec = std::make_unique<atrac_codec::AtracDecoder>();
                if (dec->init(atrac.format_tag, atrac.channels, atrac.block_align, atrac.at3_coding_mode,
                              atrac.enc_delay)) {
                    atrac_codec::g_atrac_decoders[static_cast<size_t>(i)] = std::move(dec);
                }
            }
            return i;
        }
    }
    return -1;
}

void hle_sceAtracSetDataAndGetID(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t buf_addr = ctx.gpr[4];
    const uint32_t buf_size = ctx.gpr[5];
    const int32_t  id       = alloc_atrac_slot(buf_addr, buf_size, buf_size, mem);
    ctx.gpr[2] = (id >= 0) ? static_cast<uint32_t>(id) : SCE_ATRAC_ERROR_NO_ATRACID;
}

void hle_sceAtracSetHalfwayBufferAndGetID(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t buf_addr  = ctx.gpr[4];
    const uint32_t read_size = ctx.gpr[5];
    const uint32_t buf_size  = ctx.gpr[6];
    const int32_t  id        = alloc_atrac_slot(buf_addr, read_size, buf_size, mem);
    ctx.gpr[2] = (id >= 0) ? static_cast<uint32_t>(id) : SCE_ATRAC_ERROR_NO_ATRACID;
}

void hle_sceAtracReleaseAtracID(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    *atrac     = AtracContext{};
    if (id >= 0 && id < MAX_ATRAC_IDS) {
        atrac_codec::g_atrac_decoders[static_cast<size_t>(id)].reset();
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetSecondBufferInfo(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t pos_addr  = ctx.gpr[5];
    const uint32_t size_addr = ctx.gpr[6];
    const bool need_second =
        atrac->is_streaming &&
        atrac->loop_end_sample != 0xFFFFFFFFu &&
        atrac->end_sample > 0u &&
        (atrac->loop_end_sample + atrac->samples_per_frame < atrac->end_sample);
    if (!need_second) {
        if (pos_addr != 0u && mem.is_valid(pos_addr, 4u)) {
            mem.write32(pos_addr, 0u);
        }
        if (size_addr != 0u && mem.is_valid(size_addr, 4u)) {
            mem.write32(size_addr, 0u);
        }
        ctx.gpr[2] = SCE_ATRAC_ERROR_SECOND_BUFFER_NOT_NEEDED;
        return;
    }
    if (pos_addr != 0u && mem.is_valid(pos_addr, 4u)) {
        mem.write32(pos_addr, atrac->second_buf_addr);
    }
    if (size_addr != 0u && mem.is_valid(size_addr, 4u)) {
        mem.write32(size_addr, atrac->second_buf_size);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracDecodeData(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t out_samples_addr = ctx.gpr[5];
    const uint32_t out_n_addr       = ctx.gpr[6];
    const uint32_t out_end_addr     = ctx.gpr[7];
    const uint32_t out_remain_addr  = ctx.gpr[8];

    if (atrac->ended) {
        if (out_n_addr != 0u && mem.is_valid(out_n_addr, 4u)) {
            mem.write32(out_n_addr, 0u);
        }
        if (out_end_addr != 0u && mem.is_valid(out_end_addr, 4u)) {
            mem.write32(out_end_addr, 1u);
        }
        if (out_remain_addr != 0u && mem.is_valid(out_remain_addr, 4u)) {
            mem.write32(out_remain_addr, 0xFFFFFFFFu);
        }
        ctx.gpr[2] = SCE_ATRAC_ERROR_ALL_DECODED;
        return;
    }

    const uint32_t frame_bytes = (atrac->format_tag == 0x0001u)
        ? (atrac->samples_per_frame * static_cast<uint32_t>(atrac->channels) * static_cast<uint32_t>(sizeof(int16_t)))
        : static_cast<uint32_t>(atrac->block_align);

    const uint32_t buffered = (atrac->stream_bytes_fed > atrac->stream_bytes_consumed)
        ? (atrac->stream_bytes_fed - atrac->stream_bytes_consumed)
        : 0u;
    if (atrac->is_streaming && atrac->stream_bytes_fed < atrac->total_file_size && buffered < frame_bytes) {
        if (out_n_addr != 0u && mem.is_valid(out_n_addr, 4u)) {
            mem.write32(out_n_addr, 0u);
        }
        if (out_end_addr != 0u && mem.is_valid(out_end_addr, 4u)) {
            mem.write32(out_end_addr, 0u);
        }
        if (out_remain_addr != 0u && mem.is_valid(out_remain_addr, 4u)) {
            mem.write32(out_remain_addr, 0u);
        }
        atrac->last_error = SCE_ATRAC_ERROR_BUFFER_EMPTY;
        ctx.gpr[2]        = SCE_ATRAC_ERROR_BUFFER_EMPTY;
        return;
    }

    const uint32_t rem = (atrac->end_sample > atrac->current_sample)
        ? (atrac->end_sample - atrac->current_sample)
        : 0u;
    const uint32_t n         = std::min<uint32_t>(atrac->samples_per_frame, rem);
    const uint32_t out_bytes = n * 2u * static_cast<uint32_t>(sizeof(int16_t));

    atrac_codec::AtracDecoder* dec = (id >= 0 && id < MAX_ATRAC_IDS)
        ? atrac_codec::g_atrac_decoders[static_cast<size_t>(id)].get()
        : nullptr;

    if (atrac->format_tag == 0xFFFEu || atrac->format_tag == 0x0270u) {
        if (dec != nullptr && n > 0u) {
            while (dec->stash_count < n) {
                const uint32_t cur_buf = (atrac->stream_bytes_fed > atrac->stream_bytes_consumed)
                    ? (atrac->stream_bytes_fed - atrac->stream_bytes_consumed)
                    : 0u;
                if (frame_bytes == 0u || cur_buf < frame_bytes) {
                    if (atrac->is_streaming && atrac->stream_bytes_fed < atrac->total_file_size) {
                        if (out_n_addr != 0u && mem.is_valid(out_n_addr, 4u)) {
                            mem.write32(out_n_addr, 0u);
                        }
                        if (out_end_addr != 0u && mem.is_valid(out_end_addr, 4u)) {
                            mem.write32(out_end_addr, 0u);
                        }
                        if (out_remain_addr != 0u && mem.is_valid(out_remain_addr, 4u)) {
                            mem.write32(out_remain_addr, 0u);
                        }
                        atrac->last_error = SCE_ATRAC_ERROR_BUFFER_EMPTY;
                        ctx.gpr[2]        = SCE_ATRAC_ERROR_BUFFER_EMPTY;
                        return;
                    }
                    break;
                }

                uint8_t pkt_buf[4096 + 8]{};
                const uint32_t copy_bytes = std::min<uint32_t>(frame_bytes, 4096u);
                if (atrac->buf_addr != 0u && atrac->buf_size > 0u) {
                    const uint32_t off1 = atrac->stream_bytes_consumed % atrac->buf_size;
                    const uint32_t c1   = std::min<uint32_t>(copy_bytes, atrac->buf_size - off1);
                    const uint32_t c2   = copy_bytes - c1;
                    if (c1 > 0u && mem.is_valid(atrac->buf_addr + off1, c1)) {
                        std::memcpy(pkt_buf, mem.ptr(atrac->buf_addr + off1), c1);
                    }
                    if (c2 > 0u && mem.is_valid(atrac->buf_addr, c2)) {
                        std::memcpy(pkt_buf + c1, mem.ptr(atrac->buf_addr), c2);
                    }
                }
                atrac->stream_bytes_consumed = std::min<uint32_t>(
                    atrac->stream_bytes_fed,
                    atrac->stream_bytes_consumed + frame_bytes);
                dec->decode_and_push(pkt_buf, static_cast<int>(copy_bytes));
            }
        }

        const uint32_t avail_smp = dec ? dec->stash_count : 0u;
        const uint32_t take_smp  = std::min<uint32_t>(n, avail_smp);
        if (out_samples_addr != 0u && out_bytes > 0u && mem.is_valid(out_samples_addr, out_bytes)) {
            uint8_t* dst = mem.ptr(out_samples_addr);
            const uint32_t copy_out_bytes = take_smp * 2u * static_cast<uint32_t>(sizeof(int16_t));
            if (take_smp > 0u && dec) {
                dec->pop_stereo_s16(dst, take_smp);
            }
            if (copy_out_bytes < out_bytes) {
                std::memset(dst + copy_out_bytes, 0, out_bytes - copy_out_bytes);
            }
        } else if (dec && take_smp > 0u) {
            dec->pop_stereo_s16(nullptr, take_smp);
        }
    } else {
        if (out_samples_addr != 0u && out_bytes > 0u && mem.is_valid(out_samples_addr, out_bytes)) {
            if (atrac->format_tag == 0x0001u && atrac->buf_addr != 0u && atrac->buf_size > 0u) {
                uint8_t* dst = mem.ptr(out_samples_addr);
                const uint32_t src_stride = static_cast<uint32_t>(atrac->channels) * static_cast<uint32_t>(sizeof(int16_t));
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t file_off = atrac->stream_bytes_consumed + i * src_stride;
                    const uint32_t ring_off = file_off % atrac->buf_size;
                    int16_t l = 0;
                    int16_t r = 0;
                    if (mem.is_valid(atrac->buf_addr + ring_off, src_stride)) {
                        const uint8_t* sp = mem.ptr(atrac->buf_addr + ring_off);
                        l = read_s16_le(sp);
                        r = (atrac->channels >= 2u) ? read_s16_le(sp + 2u) : l;
                    }
                    std::memcpy(dst + (i * 2u + 0u) * sizeof(int16_t), &l, sizeof(int16_t));
                    std::memcpy(dst + (i * 2u + 1u) * sizeof(int16_t), &r, sizeof(int16_t));
                }
            } else {
                std::memset(mem.ptr(out_samples_addr), 0, out_bytes);
            }
        }
        atrac->stream_bytes_consumed = std::min<uint32_t>(
            atrac->stream_bytes_fed,
            atrac->stream_bytes_consumed + frame_bytes);
    }

    atrac->current_sample += n;

    bool frame_is_end = false;
    auto seek_loop_target = [&](uint32_t target_sample) {
        atrac->current_sample = target_sample;
        const uint32_t total_smp = target_sample + atrac->enc_delay;
        const uint32_t frame_idx = (atrac->samples_per_frame > 0u) ? (total_smp / atrac->samples_per_frame) : 0u;
        const uint32_t skip_smp  = (atrac->samples_per_frame > 0u) ? (total_smp % atrac->samples_per_frame) : 0u;
        const uint32_t target_off = std::min<uint32_t>(atrac->total_file_size, atrac->data_offset + frame_idx * frame_bytes);
        if (!atrac->is_streaming) {
            atrac->stream_bytes_consumed = std::min<uint32_t>(atrac->stream_bytes_fed, target_off);
        } else if (atrac->stream_bytes_fed >= target_off &&
                   (atrac->stream_bytes_fed - target_off) <= atrac->buf_size) {
            atrac->stream_bytes_consumed = target_off;
        } else {
            atrac->stream_bytes_consumed = target_off;
            atrac->stream_bytes_fed      = target_off;
        }
        if (dec) {
            dec->reset_for_seek(skip_smp);
        }
    };

    if (atrac->loop_num != 0 &&
        atrac->loop_end_sample != 0xFFFFFFFFu &&
        atrac->loop_start_sample != 0xFFFFFFFFu &&
        atrac->current_sample >= atrac->loop_end_sample) {
        if (atrac->loop_num > 0) {
            --atrac->loop_num;
        }
        seek_loop_target(atrac->loop_start_sample);
    } else if (atrac->current_sample >= atrac->end_sample) {
        if (atrac->loop_num != 0) {
            if (atrac->loop_num > 0) {
                --atrac->loop_num;
            }
            const uint32_t target_smp = (atrac->loop_start_sample != 0xFFFFFFFFu) ? atrac->loop_start_sample : 0u;
            seek_loop_target(target_smp);
        } else {
            atrac->ended = true;
            frame_is_end = true;
        }
    }

    uint32_t remain_frames = 0xFFFFFFFFu;
    if (atrac->is_streaming && atrac->stream_bytes_fed < atrac->total_file_size) {
        const uint32_t new_buf = (atrac->stream_bytes_fed > atrac->stream_bytes_consumed)
            ? (atrac->stream_bytes_fed - atrac->stream_bytes_consumed)
            : 0u;
        remain_frames = (frame_bytes > 0u) ? (new_buf / frame_bytes) : 0u;
    }

    if (out_n_addr != 0u && mem.is_valid(out_n_addr, 4u)) {
        mem.write32(out_n_addr, n);
    }
    if (out_end_addr != 0u && mem.is_valid(out_end_addr, 4u)) {
        mem.write32(out_end_addr, frame_is_end ? 1u : 0u);
    }
    if (out_remain_addr != 0u && mem.is_valid(out_remain_addr, 4u)) {
        mem.write32(out_remain_addr, remain_frames);
    }
    atrac->last_error = 0u;
    ctx.gpr[2]        = 0u;
}

void hle_sceAtracGetRemainFrame(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    uint32_t remain_frames = 0xFFFFFFFFu;
    if (atrac->is_streaming && atrac->stream_bytes_fed < atrac->total_file_size && !atrac->ended) {
        const uint32_t buffered = (atrac->stream_bytes_fed > atrac->stream_bytes_consumed)
            ? (atrac->stream_bytes_fed - atrac->stream_bytes_consumed)
            : 0u;
        const uint32_t divisor = std::max<uint32_t>(1u, atrac->block_align);
        remain_frames = buffered / divisor;
    }
    const uint32_t out_remain_addr = ctx.gpr[5];
    if (out_remain_addr != 0u && mem.is_valid(out_remain_addr, 4u)) {
        mem.write32(out_remain_addr, remain_frames);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetNextSample(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    uint32_t next_n = 0u;
    if (!atrac->ended && atrac->end_sample > atrac->current_sample) {
        next_n = std::min<uint32_t>(atrac->samples_per_frame, atrac->end_sample - atrac->current_sample);
    }
    const uint32_t out_n_addr = ctx.gpr[5];
    if (out_n_addr != 0u && mem.is_valid(out_n_addr, 4u)) {
        mem.write32(out_n_addr, next_n);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetStreamDataInfo(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t write_ptr_addr = ctx.gpr[5];
    const uint32_t avail_addr     = ctx.gpr[6];
    const uint32_t read_off_addr  = ctx.gpr[7];

    uint32_t write_ptr = atrac->buf_addr;
    uint32_t writable  = 0u;
    const uint32_t read_off = atrac->stream_bytes_fed;

    if (atrac->buf_size > 0u && atrac->total_file_size > atrac->stream_bytes_fed) {
        const uint32_t file_rem    = atrac->total_file_size - atrac->stream_bytes_fed;
        const uint32_t buffered    = (atrac->stream_bytes_fed > atrac->stream_bytes_consumed)
            ? (atrac->stream_bytes_fed - atrac->stream_bytes_consumed)
            : 0u;
        const uint32_t free_space  = (atrac->buf_size > buffered) ? (atrac->buf_size - buffered) : 0u;
        const uint32_t write_off   = atrac->stream_bytes_fed % atrac->buf_size;
        const uint32_t contig_free = atrac->buf_size - write_off;
        write_ptr = atrac->buf_addr + write_off;
        writable  = std::min<uint32_t>({file_rem, free_space, contig_free});
    }

    if (write_ptr_addr != 0u && mem.is_valid(write_ptr_addr, 4u)) {
        mem.write32(write_ptr_addr, write_ptr);
    }
    if (avail_addr != 0u && mem.is_valid(avail_addr, 4u)) {
        mem.write32(avail_addr, writable);
    }
    if (read_off_addr != 0u && mem.is_valid(read_off_addr, 4u)) {
        mem.write32(read_off_addr, read_off);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracAddStreamData(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t  id          = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t bytes_added = ctx.gpr[5];
    auto* atrac = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    atrac->stream_bytes_fed = std::min<uint32_t>(atrac->total_file_size, atrac->stream_bytes_fed + bytes_added);
    ctx.gpr[2] = 0u;
}

void hle_sceAtracSetLoopNum(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    atrac->loop_num = static_cast<int32_t>(ctx.gpr[5]);
    ctx.gpr[2]      = 0u;
}

void hle_sceAtracGetSoundSample(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t end_addr        = ctx.gpr[5];
    const uint32_t loop_start_addr = ctx.gpr[6];
    const uint32_t loop_end_addr   = ctx.gpr[7];
    if (end_addr != 0u && mem.is_valid(end_addr, 4u)) {
        mem.write32(end_addr, atrac->end_sample);
    }
    if (loop_start_addr != 0u && mem.is_valid(loop_start_addr, 4u)) {
        mem.write32(loop_start_addr, atrac->loop_start_sample);
    }
    if (loop_end_addr != 0u && mem.is_valid(loop_end_addr, 4u)) {
        mem.write32(loop_end_addr, atrac->loop_end_sample);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetInternalErrorInfo(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t result_addr = ctx.gpr[5];
    if (result_addr != 0u && mem.is_valid(result_addr, 4u)) {
        mem.write32(result_addr, atrac->last_error);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetMaxSample(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t out_addr = ctx.gpr[5];
    if (out_addr != 0u && mem.is_valid(out_addr, 4u)) {
        mem.write32(out_addr, atrac->samples_per_frame);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracGetChannel(CpuContext& ctx, GuestMemory& mem) {
    const int32_t id = static_cast<int32_t>(ctx.gpr[4]);
    auto* atrac      = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    const uint32_t out_addr = ctx.gpr[5];
    if (out_addr != 0u && mem.is_valid(out_addr, 4u)) {
        mem.write32(out_addr, static_cast<uint32_t>(atrac->channels));
    }
    ctx.gpr[2] = 0u;
}

void hle_sceAtracResetPlayPosition(CpuContext& ctx, GuestMemory& /*mem*/) {
    const int32_t  id               = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t sample           = ctx.gpr[5];
    const uint32_t write_bytes_1st  = ctx.gpr[6];
    auto* atrac = get_atrac(id);
    if (!atrac) {
        ctx.gpr[2] = SCE_ATRAC_ERROR_BAD_ATRACID;
        return;
    }
    atrac->current_sample = std::min<uint32_t>(sample, atrac->end_sample);
    atrac->ended          = (atrac->current_sample >= atrac->end_sample);
    const uint32_t total_smp = atrac->current_sample + atrac->enc_delay;
    const uint32_t frame_idx = (atrac->samples_per_frame > 0u) ? (total_smp / atrac->samples_per_frame) : 0u;
    const uint32_t skip_smp  = (atrac->samples_per_frame > 0u) ? (total_smp % atrac->samples_per_frame) : 0u;
    const uint32_t frame_bytes = (atrac->format_tag == 0x0001u)
        ? (static_cast<uint32_t>(atrac->channels) * static_cast<uint32_t>(sizeof(int16_t)))
        : static_cast<uint32_t>(atrac->block_align);
    const uint32_t byte_off = (atrac->format_tag == 0x0001u)
        ? (atrac->current_sample * frame_bytes)
        : (frame_idx * frame_bytes);
    if (!atrac->is_streaming) {
        atrac->stream_bytes_consumed = std::min<uint32_t>(atrac->stream_bytes_fed, atrac->data_offset + byte_off);
    } else if (write_bytes_1st > 0u) {
        atrac->stream_bytes_consumed = std::min<uint32_t>(atrac->total_file_size, atrac->data_offset + byte_off);
        atrac->stream_bytes_fed      = std::min<uint32_t>(atrac->total_file_size,
                                                          atrac->stream_bytes_consumed + write_bytes_1st);
    }
    if (id >= 0 && id < MAX_ATRAC_IDS && atrac_codec::g_atrac_decoders[static_cast<size_t>(id)]) {
        atrac_codec::g_atrac_decoders[static_cast<size_t>(id)]->reset_for_seek(skip_smp);
    }
    ctx.gpr[2] = 0u;
}

/// Sound of the movies (sceMpegAtracDecode).
class MovieAtrac3p final : public MovieAudioDecoder {
public:
    bool init(int channels, int frame_bytes) { return decoder_.init(channels, frame_bytes); }
    bool decode(const uint8_t* data, int size, int16_t* out) override { return decoder_.decode_frame(data, size, out); }

private:
    atrac_codec::Atrac3pDecoder decoder_;
};

} // namespace

std::unique_ptr<MovieAudioDecoder> make_movie_audio_decoder(int channels, int frame_bytes) {
    auto decoder = std::make_unique<MovieAtrac3p>();
    if (!decoder->init(channels, frame_bytes)) return nullptr;
    return decoder;
}

void shutdown_audio_hle() {
    g_audio_shutting_down.store(true, std::memory_order_release);

    SDL_AudioStream* stream = g_audio_stream;
    g_audio_stream          = nullptr;
    if (stream != nullptr) {
        if (SDL_WasInit(SDL_INIT_AUDIO) != 0) {
            SDL_PauseAudioStreamDevice(stream);
            SDL_SetAudioStreamGetCallback(stream, nullptr, nullptr);
            SDL_DestroyAudioStream(stream);
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_audio_mutex);
        for (auto& ch : g_channels) {
            reset_channel(ch);
            ch.fifo.fill(0);
        }
        for (auto& d : atrac_codec::g_atrac_decoders) {
            d.reset();
        }
    }

    if (g_sdl_audio_by_us) {
        if (SDL_WasInit(SDL_INIT_AUDIO) != 0) {
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
        }
        g_sdl_audio_by_us = false;
    }
    g_audio_init_attempted = false;
    g_audio_shutting_down.store(false, std::memory_order_release);
}

void init_audio_hle() {
    shutdown_audio_hle();
    std::call_once(g_atexit_once, []() { std::atexit(shutdown_audio_hle); });

    {
        std::lock_guard<std::mutex> lock(g_audio_mutex);
        for (auto& ch : g_channels) {
            reset_channel(ch);
            ch.fifo.fill(0);
        }
        g_atracs.fill(AtracContext{});
        for (auto& d : atrac_codec::g_atrac_decoders) {
            d.reset();
        }
        g_sas_voices.fill(SasVoice{});
        g_sas_grain_samples = 256u;
        g_sas_end_flag      = 0xFFFFFFFFu;
        g_sas_pause_flag    = 0u;
        mpeg_reset();
    }
    g_stats_callback_pulls.store(0u, std::memory_order_relaxed);
    g_stats_frames_pulled.store(0u, std::memory_order_relaxed);
    g_stats_nonzero_frames.store(0u, std::memory_order_relaxed);
    g_stats_underrun_fades.store(0u, std::memory_order_relaxed);
    g_stats_true_underruns.store(0u, std::memory_order_relaxed);
    g_stats_overrun_drops.store(0u, std::memory_order_relaxed);
}

AudioStreamStats get_audio_stream_stats() {
    AudioStreamStats s{};
    s.callback_pulls = g_stats_callback_pulls.load(std::memory_order_relaxed);
    s.frames_pulled  = g_stats_frames_pulled.load(std::memory_order_relaxed);
    s.nonzero_frames = g_stats_nonzero_frames.load(std::memory_order_relaxed);
    s.underrun_fades = g_stats_underrun_fades.load(std::memory_order_relaxed);
    s.true_underruns = g_stats_true_underruns.load(std::memory_order_relaxed);
    s.overrun_drops  = g_stats_overrun_drops.load(std::memory_order_relaxed);
    return s;
}

void register_audio_hle() {
    auto& nids = NidTable::global();
    nids.register_handler(0x5ec81c55u, "sceAudio", "sceAudioChReserve", hle_sceAudioChReserve);
    nids.register_handler(0x6fc46853u, "sceAudio", "sceAudioChRelease", hle_sceAudioChRelease);
    nids.register_handler(0x136caf51u, "sceAudio", "sceAudioOutputBlocking", hle_sceAudioOutputBlocking);
    nids.register_handler(0x13f592bcu, "sceAudio", "sceAudioOutputPannedBlocking", hle_sceAudioOutputPannedBlocking);
    nids.register_handler(0xe2d56b2du, "sceAudio", "sceAudioOutputPanned", hle_sceAudioOutputPanned);
    nids.register_handler(0x8c1009b2u, "sceAudio", "sceAudioOutput", hle_sceAudioOutput);
    nids.register_handler(0x38553111u, "sceAudio", "sceAudioSRCChReserve", hle_sceAudioSRCChReserve);
    nids.register_handler(0x5c37c0aeu, "sceAudio", "sceAudioSRCChRelease", hle_sceAudioSRCChRelease);
    nids.register_handler(0xe0727056u, "sceAudio", "sceAudioSRCOutputBlocking", hle_sceAudioSRCOutputBlocking);
    nids.register_handler(0x95fd0c2du, "sceAudio", "sceAudioChangeChannelConfig", hle_sceAudioChangeChannelConfig);
    nids.register_handler(0xb7e1d8e7u, "sceAudio", "sceAudioChangeChannelVolume", hle_sceAudioChangeChannelVolume);
    nids.register_handler(0xcb2e439eu, "sceAudio", "sceAudioSetChannelDataLen", hle_sceAudioSetChannelDataLen);
    nids.register_handler(0xb011922fu, "sceAudio", "sceAudioGetChannelRestLength", hle_sceAudioGetChannelRestLength);
    nids.register_handler(0xe9d97901u, "sceAudio", "sceAudioGetChannelRestLen", hle_sceAudioGetChannelRestLength);
    nids.register_handler(0x6d4bec68u, "sceAudio", "sceAudioInput", hle_sceAudioInputStub);
    nids.register_handler(0x87b2e651u, "sceAudio", "sceAudioWaitInputEnd", hle_sceAudioInputStub);
    nids.register_handler(0xe926d3fbu, "sceAudio", "sceAudioInputInitEx", hle_sceAudioInputStub);

    // sceAtrac3plus
    nids.register_handler(0x7a20e7afu, "sceAtrac3plus", "sceAtracSetDataAndGetID", hle_sceAtracSetDataAndGetID);
    nids.register_handler(0x0fae370eu, "sceAtrac3plus", "sceAtracSetHalfwayBufferAndGetID", hle_sceAtracSetHalfwayBufferAndGetID);
    nids.register_handler(0x61eb33f5u, "sceAtrac3plus", "sceAtracReleaseAtracID", hle_sceAtracReleaseAtracID);
    nids.register_handler(0x83e85ea0u, "sceAtrac3plus", "sceAtracGetSecondBufferInfo", hle_sceAtracGetSecondBufferInfo);
    nids.register_handler(0x6a8c3cd5u, "sceAtrac3plus", "sceAtracDecodeData", hle_sceAtracDecodeData);
    nids.register_handler(0x9ae849a7u, "sceAtrac3plus", "sceAtracGetRemainFrame", hle_sceAtracGetRemainFrame);
    nids.register_handler(0x36faabfbu, "sceAtrac3plus", "sceAtracGetNextSample", hle_sceAtracGetNextSample);
    nids.register_handler(0x5d268707u, "sceAtrac3plus", "sceAtracGetStreamDataInfo", hle_sceAtracGetStreamDataInfo);
    nids.register_handler(0x7db31251u, "sceAtrac3plus", "sceAtracAddStreamData", hle_sceAtracAddStreamData);
    nids.register_handler(0x868120b5u, "sceAtrac3plus", "sceAtracSetLoopNum", hle_sceAtracSetLoopNum);
    nids.register_handler(0xa2bba8beu, "sceAtrac3plus", "sceAtracGetSoundSample", hle_sceAtracGetSoundSample);
    nids.register_handler(0xe88f759bu, "sceAtrac3plus", "sceAtracGetInternalErrorInfo", hle_sceAtracGetInternalErrorInfo);
    nids.register_handler(0xd6a5f2f7u, "sceAtrac3plus", "sceAtracGetMaxSample", hle_sceAtracGetMaxSample);
    nids.register_handler(0x31668baau, "sceAtrac3plus", "sceAtracGetChannel", hle_sceAtracGetChannel);
    nids.register_handler(0x644e5607u, "sceAtrac3plus", "sceAtracResetPlayPosition", hle_sceAtracResetPlayPosition);

    // sceSasCore
    nids.register_handler(0x42778a9fu, "sceSasCore", "__sceSasInit", hle_sceSasInit);
    nids.register_handler(0xa3589d81u, "sceSasCore", "__sceSasCore", hle_sceSasCore);
    nids.register_handler(0x50a14dfcu, "sceSasCore", "__sceSasCoreWithMix", hle_sceSasCoreWithMix);
    nids.register_handler(0x68a46b95u, "sceSasCore", "__sceSasGetEndFlag", hle_sceSasGetEndFlag);
    nids.register_handler(0x2c8e6ab3u, "sceSasCore", "__sceSasGetPauseFlag", hle_sceSasGetPauseFlag);
    nids.register_handler(0x787d04d5u, "sceSasCore", "__sceSasSetPause", hle_sceSasSetPause);
    nids.register_handler(0x76f01acau, "sceSasCore", "__sceSasSetKeyOn", hle_sceSasSetKeyOn);
    nids.register_handler(0xa0cf2fa4u, "sceSasCore", "__sceSasSetKeyOff", hle_sceSasSetKeyOff);
    nids.register_handler(0x99944089u, "sceSasCore", "__sceSasSetVoice", hle_sceSasSetVoice);
    nids.register_handler(0x440ca7d8u, "sceSasCore", "__sceSasSetVolume", hle_sceSasSetVolume);
    nids.register_handler(0xad84d37fu, "sceSasCore", "__sceSasSetPitch", hle_sceSasSetPitch);
    nids.register_handler(0x019b25ebu, "sceSasCore", "__sceSasSetADSR", hle_sceSasSetADSR);
    nids.register_handler(0x9ec3676au, "sceSasCore", "__sceSasSetADSRmode", hle_sceSasSetADSRmode);
    nids.register_handler(0xcbcd4f79u, "sceSasCore", "__sceSasSetSimpleADSR", hle_sceSasSetSimpleADSR);
    nids.register_handler(0x5f9529f6u, "sceSasCore", "__sceSasSetSL", hle_sceSasSetSL);
    nids.register_handler(0xb7660a23u, "sceSasCore", "__sceSasSetNoise", hle_sceSasSetNoise);
    nids.register_handler(0x74ae582au, "sceSasCore", "__sceSasGetEnvelopeHeight", hle_sceSasGetEnvelopeHeight);
    nids.register_handler(0x33d4ab37u, "sceSasCore", "__sceSasRevType", hle_sceSasNoopZero);
    nids.register_handler(0x267a6dd2u, "sceSasCore", "__sceSasRevParam", hle_sceSasNoopZero);
    nids.register_handler(0xf983b186u, "sceSasCore", "__sceSasRevVON", hle_sceSasNoopZero);
    nids.register_handler(0xd5a229c9u, "sceSasCore", "__sceSasRevEVOL", hle_sceSasNoopZero);

    mpeg_register(nids);
}

} // namespace psp_hle
