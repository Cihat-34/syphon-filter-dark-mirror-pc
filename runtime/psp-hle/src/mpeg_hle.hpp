// sceMpeg: movie playback (PMF files) for the game's own player.
#pragma once

#include <cstdint>
#include <memory>

namespace psp_hle {

class GuestMemory;
class NidTable;

/// Atrac3+ decoder for the movie sound; implemented next to the other audio codecs in audio_hle.cpp.
class MovieAudioDecoder {
public:
    virtual ~MovieAudioDecoder() = default;
    /// Decodes one frame into 2048 interleaved stereo samples.
    virtual bool decode(const uint8_t* data, int size, int16_t* out) = 0;
};
std::unique_ptr<MovieAudioDecoder> make_movie_audio_decoder(int channels, int frame_bytes);

void mpeg_reset();

/// Called for DMA copies: when a decoded picture goes to video memory, also shows it on the GPU-side display.
void mpeg_notice_copy(GuestMemory& mem, uint32_t dst, uint32_t src, uint32_t size);
void mpeg_register(NidTable& nids);

}  // namespace psp_hle
