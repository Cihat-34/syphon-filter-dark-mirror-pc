// H.264 decoder for the PSP's movie files (PMF). It covers what the PSP encoder produces and all movies of the
// game use: progressive I and P frames, CABAC, 4:2:0, one reference frame, one slice group, no reordering.
// Plain C++ without platform code, so it runs the same on every CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace psp_hle::avc {

class Decoder {
public:
    Decoder();
    ~Decoder();
    Decoder(const Decoder&)            = delete;
    Decoder& operator=(const Decoder&) = delete;

    void reset();

    /// Decodes one access unit (Annex B NAL units). Returns true if it held a picture that was decoded.
    bool decode(const uint8_t* data, size_t size);

    [[nodiscard]] int width() const noexcept;
    [[nodiscard]] int height() const noexcept;
    /// Planes of the last decoded picture: 0 = Y (stride = width), 1 = Cb, 2 = Cr (stride = width / 2).
    [[nodiscard]] const uint8_t* plane(int index) const noexcept;

    /// Writes the last picture as R, G, B, 0xFF bytes. `stride` is in pixels; the copy is clipped to it.
    void write_rgba(uint8_t* dst, int stride, int max_height) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace psp_hle::avc
