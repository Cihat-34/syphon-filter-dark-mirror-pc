#pragma once

#include <cstdint>

namespace psp_hle {

struct AudioStreamStats {
    uint64_t callback_pulls = 0;
    uint64_t frames_pulled  = 0;
    uint64_t nonzero_frames = 0;
    uint64_t underrun_fades = 0;
    uint64_t true_underruns = 0;
    uint64_t overrun_drops  = 0;
};

void init_audio_hle();
void shutdown_audio_hle();
void register_audio_hle();
AudioStreamStats get_audio_stream_stats();

} // namespace psp_hle
