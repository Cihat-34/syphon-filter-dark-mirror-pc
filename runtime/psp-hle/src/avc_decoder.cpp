#include "avc_decoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "avc_tables.hpp"

namespace psp_hle::avc {
namespace {

inline uint8_t clip8(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }
inline int     clip3(int lo, int hi, int v) { return v < lo ? lo : (v > hi ? hi : v); }

// Position of the n-th 4x4 block of a macroblock in decoding order, and the inverse.
constexpr uint8_t kBlkX[16] = {0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3};
constexpr uint8_t kBlkY[16] = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3};
constexpr uint8_t kBlkIdx[4][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}, {10, 11, 14, 15}};  // [y][x]

constexpr uint8_t kZigzag[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15};

constexpr uint8_t kDequant[6][3] = {{10, 16, 13}, {11, 18, 14}, {13, 20, 16}, {14, 23, 18}, {16, 25, 20}, {18, 29, 23}};

constexpr uint8_t kChromaQp[52] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
                                   18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33,
                                   34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39};

constexpr uint8_t kTransLps[64] = {0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9,  11, 11, 12, 13, 13, 15, 15, 16, 16,
                                   18, 18, 19, 19, 21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30,
                                   31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63};

constexpr uint8_t kAlpha[52] = {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   4,   4,
                                5,  6,  7,  8,  9,  10, 12, 13, 15, 17, 20, 22,  25,  28,  32,  36,  40,  45,
                                50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255};
constexpr uint8_t kBeta[52]  = {0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  2,  2,
                                2, 3, 3, 3, 3, 4, 4, 4, 6,  6,  7,  7,  8,  8,  9,  9,  10, 10,
                                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18};
constexpr uint8_t kTc0[52][3] = {
    {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
    {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 1},
    {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 1, 1}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
    {1, 1, 2}, {1, 1, 2}, {1, 1, 2}, {1, 1, 2}, {1, 2, 3}, {1, 2, 3}, {2, 2, 3}, {2, 2, 4}, {2, 3, 4},
    {2, 3, 4}, {3, 3, 5}, {3, 4, 6}, {3, 4, 6}, {4, 5, 7}, {4, 5, 8}, {4, 6, 9}, {5, 7, 10}, {6, 8, 11},
    {6, 8, 13}, {7, 10, 14}, {8, 11, 16}, {9, 12, 18}, {10, 13, 20}, {11, 15, 23}, {13, 17, 25}};

/// Exp-Golomb and fixed bit reader over an unescaped NAL unit. Reads zeros past the end.
struct Bits {
    const uint8_t* data = nullptr;
    size_t         size = 0;  // bytes
    size_t         pos  = 0;  // bits

    uint32_t u1() {
        const size_t   byte = pos >> 3;
        const uint32_t bit  = byte < size ? (data[byte] >> (7u - (pos & 7u))) & 1u : 0u;
        ++pos;
        return bit;
    }
    uint32_t u(int n) {
        uint32_t v = 0;
        while (n-- > 0) v = (v << 1) | u1();
        return v;
    }
    uint32_t ue() {
        int zeros = 0;
        while (zeros < 32 && u1() == 0u) ++zeros;
        return zeros >= 32 ? 0xFFFFFFFFu : ((1u << zeros) - 1u + u(zeros));
    }
    int se() {
        const uint32_t v = ue();
        return (v & 1u) ? static_cast<int>((v + 1u) >> 1) : -static_cast<int>(v >> 1);
    }
};

class Cabac {
public:
    void start(const uint8_t* data, size_t size, size_t byte_pos) {
        data_ = data;
        size_ = size;
        pos_  = byte_pos;
        cache_ = 0;
        bits_  = 0;
        range_ = 510;
        offset_ = read(9);
    }
    void init_contexts(int table, int qp) {
        for (int i = 0; i < 277; ++i) {
            const int pre = clip3(1, 126, ((kCabacInit[table][i][0] * clip3(0, 51, qp)) >> 4) + kCabacInit[table][i][1]);
            state_[i] = static_cast<uint8_t>(pre <= 63 ? ((63 - pre) << 1) : (((pre - 64) << 1) | 1));
        }
    }
    uint32_t bit(int ctx) {
        uint8_t&       s     = state_[ctx];
        const uint32_t p     = s >> 1;
        const uint32_t lps   = kRangeLps[p][(range_ >> 6) & 3u];
        uint32_t       value = s & 1u;
        range_ -= lps;
        if (offset_ >= range_) {
            offset_ -= range_;
            range_ = lps;
            value ^= 1u;
            if (p == 0u) s ^= 1u;
            s = static_cast<uint8_t>((kTransLps[p] << 1) | (s & 1u));
        } else if (p < 62u) {
            s = static_cast<uint8_t>(s + 2u);
        }
        if (range_ < 256u) {
            const int shift = std::countl_zero(range_) - 23;
            range_ <<= shift;
            offset_ = (offset_ << shift) | read(shift);
        }
        return value;
    }
    uint32_t bypass() {
        offset_ = (offset_ << 1) | read(1);
        if (offset_ < range_) return 0u;
        offset_ -= range_;
        return 1u;
    }
    bool terminate() {
        range_ -= 2u;
        if (offset_ >= range_) return true;
        if (range_ < 256u) {
            range_ <<= 1;
            offset_ = (offset_ << 1) | read(1);
        }
        return false;
    }
    /// First whole byte after the bits read so far (start of raw macroblock samples).
    [[nodiscard]] size_t byte_position() const { return pos_ - static_cast<size_t>(bits_ >> 3); }
    [[nodiscard]] bool   overrun() const { return pos_ > size_ + 8u; }
    void                 restart(size_t byte_pos) { start(data_, size_, byte_pos); }

private:
    uint32_t read(int n) {
        while (bits_ < n) {
            cache_ = (cache_ << 8) | (pos_ < size_ ? data_[pos_] : 0u);
            ++pos_;
            bits_ += 8;
        }
        bits_ -= n;
        return static_cast<uint32_t>(cache_ >> bits_) & ((1u << n) - 1u);
    }

    const uint8_t* data_ = nullptr;
    size_t         size_ = 0;
    size_t         pos_  = 0;
    uint64_t       cache_ = 0;
    int            bits_  = 0;
    uint32_t       range_ = 510;
    uint32_t       offset_ = 0;
    uint8_t        state_[277] = {};
};

struct Mv {
    int16_t x = 0;
    int16_t y = 0;
    bool operator==(const Mv&) const = default;
};

enum class MbKind : uint8_t { NONE, I4, I16, PCM, INTER, SKIP };

struct Mb {
    MbKind   kind        = MbKind::NONE;
    uint8_t  cbp         = 0;  // bits 0-3 luma, 4-5 chroma
    uint8_t  chroma_mode = 0;
    uint8_t  qp          = 0;
    uint8_t  dc_flags    = 0;  // coded DC block: bit 0 luma, 1 Cb, 2 Cr
    uint16_t luma_flags  = 0;  // coded 4x4 luma blocks, bit y * 4 + x
    uint8_t  chroma_flags[2] = {0, 0};  // coded AC blocks, bit y * 2 + x
    uint8_t  pred_mode[16]   = {};      // I4 only, [y * 4 + x]

    [[nodiscard]] bool intra() const { return kind == MbKind::I4 || kind == MbKind::I16 || kind == MbKind::PCM; }
};

struct Picture {
    std::vector<uint8_t> plane[3];
};

void idct4(uint8_t* dst, int stride, int16_t* c) {
    int t[16];
    for (int i = 0; i < 4; ++i) {
        const int16_t* r = c + i * 4;
        const int e = r[0] + r[2], f = r[0] - r[2], g = (r[1] >> 1) - r[3], h = r[1] + (r[3] >> 1);
        t[i * 4 + 0] = e + h;
        t[i * 4 + 1] = f + g;
        t[i * 4 + 2] = f - g;
        t[i * 4 + 3] = e - h;
    }
    for (int i = 0; i < 4; ++i) {
        const int e = t[i] + t[8 + i], f = t[i] - t[8 + i];
        const int g = (t[4 + i] >> 1) - t[12 + i], h = t[4 + i] + (t[12 + i] >> 1);
        uint8_t* d = dst + i;
        d[0]          = clip8(d[0] + ((e + h + 32) >> 6));
        d[stride]     = clip8(d[stride] + ((f + g + 32) >> 6));
        d[stride * 2] = clip8(d[stride * 2] + ((f - g + 32) >> 6));
        d[stride * 3] = clip8(d[stride * 3] + ((e - h + 32) >> 6));
    }
}

inline int six_tap(int a, int b, int c, int d, int e, int f) { return a - 5 * b + 20 * c + 20 * d - 5 * e + f; }

/// Quarter-sample luma prediction. `s` points at the integer position; 2 samples before and 3 after are readable.
void predict_luma(uint8_t* dst, int dst_stride, const uint8_t* s, int st, int w, int h, int dx, int dy) {
    if (dx == 0 && dy == 0) {
        for (int y = 0; y < h; ++y) std::memcpy(dst + y * dst_stride, s + y * st, static_cast<size_t>(w));
        return;
    }
    uint8_t    a[16 * 16], b[16 * 16];
    const auto half_h = [&](uint8_t* out, const uint8_t* p) {
        for (int y = 0; y < h; ++y, p += st) {
            for (int x = 0; x < w; ++x) {
                out[y * 16 + x] = clip8((six_tap(p[x - 2], p[x - 1], p[x], p[x + 1], p[x + 2], p[x + 3]) + 16) >> 5);
            }
        }
    };
    const auto half_v = [&](uint8_t* out, const uint8_t* p) {
        for (int y = 0; y < h; ++y, p += st) {
            for (int x = 0; x < w; ++x) {
                out[y * 16 + x] = clip8(
                    (six_tap(p[x - 2 * st], p[x - st], p[x], p[x + st], p[x + 2 * st], p[x + 3 * st]) + 16) >> 5);
            }
        }
    };
    const auto center = [&](uint8_t* out) {
        int            t[21 * 16];
        const uint8_t* p = s - 2 * st;
        for (int y = 0; y < h + 5; ++y, p += st) {
            for (int x = 0; x < w; ++x) {
                t[y * 16 + x] = six_tap(p[x - 2], p[x - 1], p[x], p[x + 1], p[x + 2], p[x + 3]);
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int* q = t + y * 16 + x;
                out[y * 16 + x] = clip8((six_tap(q[0], q[16], q[32], q[48], q[64], q[80]) + 512) >> 10);
            }
        }
    };
    const auto copy = [&](uint8_t* out, const uint8_t* p) {
        for (int y = 0; y < h; ++y) std::memcpy(out + y * 16, p + y * st, static_cast<size_t>(w));
    };

    bool average = true;
    if (dy == 0) {
        half_h(a, s);
        if (dx == 2) average = false;
        else copy(b, s + (dx == 3 ? 1 : 0));
    } else if (dx == 0) {
        half_v(a, s);
        if (dy == 2) average = false;
        else copy(b, s + (dy == 3 ? st : 0));
    } else if (dx == 2 && dy == 2) {
        center(a);
        average = false;
    } else if (dx == 2) {
        center(a);
        half_h(b, s + (dy == 3 ? st : 0));
    } else if (dy == 2) {
        center(a);
        half_v(b, s + (dx == 3 ? 1 : 0));
    } else {
        half_h(a, s + (dy == 3 ? st : 0));
        half_v(b, s + (dx == 3 ? 1 : 0));
    }
    for (int y = 0; y < h; ++y) {
        uint8_t* d = dst + y * dst_stride;
        for (int x = 0; x < w; ++x) {
            d[x] = average ? static_cast<uint8_t>((a[y * 16 + x] + b[y * 16 + x] + 1) >> 1) : a[y * 16 + x];
        }
    }
}

}  // namespace

struct Decoder::Impl {
    // Sequence and picture parameters
    int  mb_w = 0, mb_h = 0, frame_num_bits = 4, poc_type = 2, poc_lsb_bits = 4;
    bool sps_ok = false, delta_pic_order_always_zero = false;
    struct Pps {
        bool ok = false, pic_order_present = false, deblock_control = false, weighted = false, redundant = false;
        int  init_qp = 26, chroma_offset = 0, num_ref = 1;
    };
    std::array<Pps, 8> pps{};

    Picture cur, ref;
    bool    has_picture = false;

    std::vector<Mb>      mbs;
    std::vector<Mv>      mvs;   // per 4x4 block
    std::vector<uint8_t> mvd;   // per 4x4 block: |x|, |y| of the coded difference, limited to 255
    std::vector<uint8_t> nal;   // unescaped NAL unit

    // Slice state
    Cabac cabac;
    int   qp = 0, chroma_offset = 0, mx = 0, my = 0;
    bool  last_dqp = false, p_slice = false;
    Mb*   mb = nullptr;
    const Mb* left = nullptr;
    const Mb* top  = nullptr;
    alignas(16) int16_t coef[16];

    [[nodiscard]] int  width() const { return mb_w * 16; }
    [[nodiscard]] int  b4_stride() const { return mb_w * 4; }
    [[nodiscard]] Mv&  mv_at(int x, int y) { return mvs[static_cast<size_t>(y * b4_stride() + x)]; }
    [[nodiscard]] uint8_t* mvd_at(int x, int y) { return &mvd[static_cast<size_t>(y * b4_stride() + x) * 2u]; }

    void parse_sps(Bits b) {
        const uint32_t profile = b.u(8);
        b.u(16);
        b.ue();
        sps_ok = false;
        if (profile != 66u && profile != 77u) return;
        frame_num_bits = static_cast<int>(b.ue()) + 4;
        poc_type       = static_cast<int>(b.ue());
        if (poc_type == 0) poc_lsb_bits = static_cast<int>(b.ue()) + 4;
        else if (poc_type != 2) return;
        b.ue();
        b.u1();
        const uint32_t w = b.ue() + 1u, h = b.ue() + 1u;
        const bool     frames_only = b.u1() != 0u;
        if (!frames_only || w > 64u || h > 64u || frame_num_bits > 16 || poc_lsb_bits > 16) return;
        if (static_cast<int>(w) != mb_w || static_cast<int>(h) != mb_h) {
            mb_w = static_cast<int>(w);
            mb_h = static_cast<int>(h);
            for (Picture* p : {&cur, &ref}) {
                p->plane[0].assign(static_cast<size_t>(w) * h * 256u, 16u);
                p->plane[1].assign(static_cast<size_t>(w) * h * 64u, 128u);
                p->plane[2].assign(static_cast<size_t>(w) * h * 64u, 128u);
            }
            mbs.assign(static_cast<size_t>(w) * h, Mb{});
            mvs.assign(static_cast<size_t>(w) * h * 16u, Mv{});
            mvd.assign(static_cast<size_t>(w) * h * 32u, 0u);
            has_picture = false;
        }
        sps_ok = true;
    }

    void parse_pps(Bits b) {
        const uint32_t id = b.ue();
        b.ue();
        if (id >= pps.size()) return;
        Pps& p = pps[id];
        p      = Pps{};
        const bool cabac_mode = b.u1() != 0u;
        p.pic_order_present   = b.u1() != 0u;
        if (!cabac_mode || b.ue() != 0u) return;
        p.num_ref = static_cast<int>(b.ue()) + 1;
        b.ue();
        p.weighted = b.u1() != 0u;
        b.u(2);
        p.init_qp = 26 + b.se();
        b.se();
        p.chroma_offset   = b.se();
        p.deblock_control = b.u1() != 0u;
        b.u1();
        p.redundant = b.u1() != 0u;
        p.ok = !p.weighted && !p.redundant;
    }

    // ----- Entropy decoding ---------------------------------------------------------------------------------------

    /// Coded-block flag context increment from the neighbouring blocks.
    static int flag_of(const Mb* n, bool cur_intra, bool flag) {
        if (!n) return cur_intra ? 1 : 0;
        return (n->kind == MbKind::PCM || flag) ? 1 : 0;
    }

    /// Reads one block into coef[] (positions start at `first` of the zigzag scan). Returns the coded flag.
    bool residual(int cat, int cbf_ctx, int max_coef, int first) {
        static constexpr uint8_t kSigOff[5] = {0, 15, 29, 44, 47};
        static constexpr uint8_t kAbsOff[5] = {0, 10, 20, 30, 39};
        if (cabac.bit(85 + cat * 4 + cbf_ctx) == 0u) return false;
        const int sig = 105 + kSigOff[cat], last = 166 + kSigOff[cat], abs_ctx = 227 + kAbsOff[cat];
        uint8_t   index[16];
        int       count = 0, i = 0;
        for (; i < max_coef - 1; ++i) {
            const int c = cat == 3 ? std::min(i, 2) : i;
            if (cabac.bit(sig + c)) {
                index[count++] = static_cast<uint8_t>(i);
                if (cabac.bit(last + c)) break;
            }
        }
        if (i == max_coef - 1) index[count++] = static_cast<uint8_t>(i);
        int ones = 0, larger = 0;
        while (count-- > 0) {
            int level = 1;
            if (cabac.bit(abs_ctx + (larger != 0 ? 0 : std::min(4, 1 + ones)))) {
                const int c = abs_ctx + 5 + std::min(4 - (cat == 3 ? 1 : 0), larger);
                level = 2;
                while (level < 15 && cabac.bit(c)) ++level;
                if (level == 15) {
                    int k = 0;
                    while (k < 20 && cabac.bypass()) level += 1 << k++;
                    while (k-- > 0) level += static_cast<int>(cabac.bypass()) << k;
                }
                ++larger;
            } else {
                ++ones;
            }
            const int pos = cat == 3 ? index[count] : kZigzag[index[count] + first];
            coef[pos]     = static_cast<int16_t>(cabac.bypass() ? -level : level);
        }
        return true;
    }

    void dequant(int q, int first) {
        const uint8_t* v = kDequant[q % 6];
        const int      s = q / 6;
        for (int i = first; i < 16; ++i) {
            const int odd = (i & 1) + ((i >> 2) & 1);  // 0: both even, 2: both odd
            coef[i] = static_cast<int16_t>((coef[i] * v[odd == 0 ? 0 : (odd == 2 ? 1 : 2)]) << s);
        }
    }

    [[nodiscard]] int luma_cbf_ctx(int bx, int by) const {
        const bool intra = mb->intra();
        const int  a = bx > 0 ? (mb->luma_flags >> (by * 4 + bx - 1)) & 1 : flag_of(left, intra, left && ((left->luma_flags >> (by * 4 + 3)) & 1));
        const int  b = by > 0 ? (mb->luma_flags >> (by * 4 - 4 + bx)) & 1 : flag_of(top, intra, top && ((top->luma_flags >> (12 + bx)) & 1));
        return a + 2 * b;
    }
    [[nodiscard]] int dc_cbf_ctx(int bit) const {
        const bool intra = mb->intra();
        return flag_of(left, intra, left && ((left->dc_flags >> bit) & 1)) + 2 * flag_of(top, intra, top && ((top->dc_flags >> bit) & 1));
    }
    [[nodiscard]] int chroma_cbf_ctx(int c, int bx, int by) const {
        const bool intra = mb->intra();
        const int  a = bx > 0 ? (mb->chroma_flags[c] >> (by * 2)) & 1 : flag_of(left, intra, left && ((left->chroma_flags[c] >> (by * 2 + 1)) & 1));
        const int  b = by > 0 ? (mb->chroma_flags[c] >> bx) & 1 : flag_of(top, intra, top && ((top->chroma_flags[c] >> (2 + bx)) & 1));
        return a + 2 * b;
    }

    /// I macroblock type after the first bin; `ctx` is the context of the second one. 1-24 = 16x16, 25 = PCM.
    int intra16_type(int c1, int c2, int c3, int c4, int c5) {
        if (cabac.terminate()) return 25;
        int t = 1;
        if (cabac.bit(c1)) t += 12;
        if (cabac.bit(c2)) t += 4 + 4 * static_cast<int>(cabac.bit(c3));
        t += 2 * static_cast<int>(cabac.bit(c4));
        t += static_cast<int>(cabac.bit(c5));
        return t;
    }

    void read_cbp() {
        int cbp = 0;
        for (int b = 0; b < 4; ++b) {
            const int  x = b & 1, y = b >> 1;
            const auto zero = [&](const Mb* n, int bit) { return n && n->kind != MbKind::PCM && ((n->cbp >> bit) & 1) == 0; };
            const int  a = x > 0 ? ((cbp >> (b - 1)) & 1) == 0 : zero(left, b + 1);
            const int  c = y > 0 ? ((cbp >> (b - 2)) & 1) == 0 : zero(top, b + 2);
            cbp |= static_cast<int>(cabac.bit(73 + a + 2 * c)) << b;
        }
        const auto chroma = [](const Mb* n) { return !n ? 0 : (n->kind == MbKind::PCM ? 2 : n->cbp >> 4); };
        const int  ca = chroma(left), cb = chroma(top);
        if (cabac.bit(77 + (ca != 0) + 2 * (cb != 0))) {
            cbp |= cabac.bit(81 + (ca == 2) + 2 * (cb == 2)) ? 32 : 16;
        }
        mb->cbp = static_cast<uint8_t>(cbp);
    }

    void read_dqp() {
        int ctx = last_dqp ? 1 : 0, val = 0;
        while (val < 104 && cabac.bit(60 + ctx)) {
            ctx = 2 + (ctx >> 1);
            ++val;
        }
        last_dqp = val != 0;
        qp = (qp + ((val & 1) ? (val + 1) >> 1 : -(val >> 1)) + 104) % 52;
    }

    // ----- Intra prediction ---------------------------------------------------------------------------------------

    void predict4(uint8_t* d, int st, int mode, bool has_l, bool has_t, bool has_tr) {
        // e[0..3] = left from bottom to top, e[4] = corner, e[5..12] = top and top right
        int  buf[13];
        int* e = buf + 4;
        for (int i = 0; i < 4; ++i) e[-1 - i] = has_l ? d[i * st - 1] : 128;
        e[0] = (has_l && has_t) ? d[-st - 1] : 128;
        for (int i = 0; i < 4; ++i) e[1 + i] = has_t ? d[i - st] : 128;
        for (int i = 4; i < 8; ++i) e[1 + i] = has_t ? (has_tr ? d[i - st] : d[3 - st]) : 128;
        const int* t = e + 1;
        const auto l = [&](int i) { return e[-1 - i]; };
        const auto f3 = [](int a, int b, int c) { return static_cast<uint8_t>((a + 2 * b + c + 2) >> 2); };
        const auto f2 = [](int a, int b) { return static_cast<uint8_t>((a + b + 1) >> 1); };
        const auto px = [&](int x, int y) -> uint8_t& { return d[y * st + x]; };
        switch (mode) {
            case 0:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) px(x, y) = static_cast<uint8_t>(t[x]);
                break;
            case 1:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) px(x, y) = static_cast<uint8_t>(l(y));
                break;
            case 2: {
                const int st4 = t[0] + t[1] + t[2] + t[3], sl4 = l(0) + l(1) + l(2) + l(3);
                const int v = (has_l && has_t) ? (st4 + sl4 + 4) >> 3 : has_l ? (sl4 + 2) >> 2 : has_t ? (st4 + 2) >> 2 : 128;
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) px(x, y) = static_cast<uint8_t>(v);
                break;
            }
            case 3:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int i = x + y;
                    px(x, y) = i == 6 ? f3(t[6], t[7], t[7]) : f3(t[i], t[i + 1], t[i + 2]);
                }
                break;
            case 4:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int i = x - y;
                    px(x, y) = f3(e[i - 1], e[i], e[i + 1]);
                }
                break;
            case 5:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int z = 2 * x - y, i = x - (y >> 1);
                    px(x, y) = z >= 0 ? ((z & 1) ? f3(e[i - 1], e[i], e[i + 1]) : f2(e[i], e[i + 1]))
                                      : (z == -1 ? f3(e[-1], e[0], e[1]) : f3(e[-y], e[-y + 1], e[-y + 2]));
                }
                break;
            case 6:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int z = 2 * y - x, i = y - (x >> 1);
                    px(x, y) = z >= 0 ? ((z & 1) ? f3(e[-(i - 1)], e[-i], e[-(i + 1)]) : f2(e[-i], e[-(i + 1)]))
                                      : (z == -1 ? f3(e[-1], e[0], e[1]) : f3(e[x], e[x - 1], e[x - 2]));
                }
                break;
            case 7:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int i = x + (y >> 1);
                    px(x, y) = (y & 1) ? f3(t[i], t[i + 1], t[i + 2]) : f2(t[i], t[i + 1]);
                }
                break;
            default:
                for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
                    const int z = x + 2 * y, i = y + (x >> 1);
                    px(x, y) = z > 5 ? static_cast<uint8_t>(l(3)) : z == 5 ? f3(l(2), l(3), l(3))
                             : (z & 1) ? f3(l(i), l(i + 1), l(i + 2)) : f2(l(i), l(i + 1));
                }
                break;
        }
    }

    /// Vertical, horizontal and plane prediction of a square block (16 luma, 8 chroma).
    static void predict_dir(uint8_t* d, int st, int n, int kind) {
        if (kind == 0) {
            for (int y = 0; y < n; ++y) std::memcpy(d + y * st, d - st, static_cast<size_t>(n));
        } else if (kind == 1) {
            for (int y = 0; y < n; ++y) std::memset(d + y * st, d[y * st - 1], static_cast<size_t>(n));
        } else {
            const int half = n / 2;
            int       h = 0, v = 0;
            for (int i = 1; i <= half; ++i) {
                h += i * (d[half - 1 + i - st] - d[half - 1 - i - st]);
                v += i * (d[(half - 1 + i) * st - 1] - d[(half - 1 - i) * st - 1]);
            }
            const int a = 16 * (d[(n - 1) * st - 1] + d[n - 1 - st]);
            const int b = n == 16 ? (5 * h + 32) >> 6 : (34 * h + 32) >> 6;
            const int c = n == 16 ? (5 * v + 32) >> 6 : (34 * v + 32) >> 6;
            for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
                d[y * st + x] = clip8((a + b * (x - half + 1) + c * (y - half + 1) + 16) >> 5);
            }
        }
    }

    void predict16(uint8_t* d, int st, int mode) const {
        if (mode != 2) {
            if ((mode != 1 && !top) || (mode != 0 && !left)) return;
            predict_dir(d, st, 16, mode == 3 ? 2 : mode);
            return;
        }
        int sum = 0;
        if (top) for (int i = 0; i < 16; ++i) sum += d[i - st];
        if (left) for (int i = 0; i < 16; ++i) sum += d[i * st - 1];
        const int v = (top && left) ? (sum + 16) >> 5 : (top || left) ? (sum + 8) >> 4 : 128;
        for (int y = 0; y < 16; ++y) std::memset(d + y * st, v, 16);
    }

    void predict_chroma_intra(uint8_t* d, int st, int mode) const {
        if (mode != 0) {
            if ((mode != 1 && !top) || (mode != 2 && !left)) return;
            predict_dir(d, st, 8, mode == 1 ? 1 : (mode == 2 ? 0 : 2));
            return;
        }
        for (int b = 0; b < 4; ++b) {
            const int bx = b & 1, by = b >> 1;
            uint8_t*  p  = d + by * 4 * st + bx * 4;
            int       sl = 0, stp = 0;
            if (left) for (int i = 0; i < 4; ++i) sl += d[(by * 4 + i) * st - 1];
            if (top) for (int i = 0; i < 4; ++i) stp += d[bx * 4 + i - st];
            int v = 128;
            if (bx == by) {
                v = (left && top) ? (sl + stp + 4) >> 3 : left ? (sl + 2) >> 2 : top ? (stp + 2) >> 2 : 128;
            } else if (bx == 1) {
                v = top ? (stp + 2) >> 2 : left ? (sl + 2) >> 2 : 128;
            } else {
                v = left ? (sl + 2) >> 2 : top ? (stp + 2) >> 2 : 128;
            }
            for (int y = 0; y < 4; ++y) std::memset(p + y * st, v, 4);
        }
    }

    // ----- Inter prediction ---------------------------------------------------------------------------------------

    struct Neighbour { bool available = false, inter = false; Mv mv; };

    /// Motion data at a 4x4 position relative to this macroblock; `cur_idx` is the decoding index of the block asking.
    Neighbour neighbour(int x, int y, int cur_idx) {
        Neighbour n;
        const int gx = mx * 4 + x, gy = my * 4 + y;
        if (gx < 0 || gy < 0 || gx >= mb_w * 4) return n;
        if (x >= 0 && x < 4 && y >= 0) {
            if (kBlkIdx[y][x] > cur_idx) return n;
            n.available = n.inter = true;
        } else {
            if (y >= 0 && x >= 4) return n;
            const Mb& m = mbs[static_cast<size_t>((gy >> 2) * mb_w + (gx >> 2))];
            if (m.kind == MbKind::NONE) return n;
            n.available = true;
            n.inter     = !m.intra();
        }
        if (n.inter) n.mv = mv_at(gx, gy);
        return n;
    }

    Mv predict_mv(int x, int y, int w, int h, int shape) {
        const int idx = kBlkIdx[y][x];
        Neighbour a = neighbour(x - 1, y, idx), b = neighbour(x, y - 1, idx), c = neighbour(x + w, y - 1, idx);
        if (!c.available) c = neighbour(x - 1, y - 1, idx);
        if (shape == 1) {  // 16x8
            if (y == 0 && b.inter) return b.mv;
            if (y != 0 && a.inter) return a.mv;
        } else if (shape == 2) {  // 8x16
            if (x == 0 && a.inter) return a.mv;
            if (x != 0 && c.inter) return c.mv;
        }
        (void)h;
        if (!b.available && !c.available && a.available) return a.mv;
        const int n = a.inter + b.inter + c.inter;
        if (n == 1) return a.inter ? a.mv : (b.inter ? b.mv : c.mv);
        const auto med = [](int p, int q, int r) { return static_cast<int16_t>(std::max(std::min(p, q), std::min(std::max(p, q), r))); };
        return {med(a.mv.x, b.mv.x, c.mv.x), med(a.mv.y, b.mv.y, c.mv.y)};
    }

    int read_mvd_part(int base, int sum) {
        if (!cabac.bit(base + (sum < 3 ? 0 : (sum > 32 ? 2 : 1)))) return 0;
        int v = 1, ctx = base + 3;
        while (v < 9 && cabac.bit(ctx)) {
            if (v < 4) ++ctx;
            ++v;
        }
        if (v >= 9) {
            int k = 3;
            while (k < 20 && cabac.bypass()) v += 1 << k++;
            while (k-- > 0) v += static_cast<int>(cabac.bypass()) << k;
        }
        return cabac.bypass() ? -v : v;
    }

    void read_partition(int x, int y, int w, int h, int shape) {
        const int gx = mx * 4 + x, gy = my * 4 + y;
        const Mv  pred = predict_mv(x, y, w, h, shape);
        int       sum[2] = {0, 0};
        if (gx > 0) { sum[0] += mvd_at(gx - 1, gy)[0]; sum[1] += mvd_at(gx - 1, gy)[1]; }
        if (gy > 0) { sum[0] += mvd_at(gx, gy - 1)[0]; sum[1] += mvd_at(gx, gy - 1)[1]; }
        const int dx = read_mvd_part(40, sum[0]);
        const int dy = read_mvd_part(47, sum[1]);
        const Mv  mv{static_cast<int16_t>(pred.x + dx), static_cast<int16_t>(pred.y + dy)};
        const auto ax = static_cast<uint8_t>(std::min(255, std::abs(dx))), ay = static_cast<uint8_t>(std::min(255, std::abs(dy)));
        for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) {
            mv_at(gx + i, gy + j) = mv;
            uint8_t* d = mvd_at(gx + i, gy + j);
            d[0] = ax;
            d[1] = ay;
        }
        compensate(gx, gy, w, h, mv);
    }

    void compensate(int gx, int gy, int w4, int h4, Mv mv) {
        const int w = w4 * 4, h = h4 * 4, st = width(), pw = width(), ph = mb_h * 16;
        const int x = gx * 4 + (mv.x >> 2), y = gy * 4 + (mv.y >> 2);
        uint8_t   edge[21 * 24];
        const uint8_t* src = nullptr;
        int            ss  = st;
        if (x >= 2 && y >= 2 && x + w + 3 <= pw && y + h + 3 <= ph) {
            src = ref.plane[0].data() + y * st + x;
        } else {
            for (int j = 0; j < h + 5; ++j) {
                const uint8_t* row = ref.plane[0].data() + clip3(0, ph - 1, y - 2 + j) * st;
                for (int i = 0; i < w + 5; ++i) edge[j * 24 + i] = row[clip3(0, pw - 1, x - 2 + i)];
            }
            src = edge + 2 * 24 + 2;
            ss  = 24;
        }
        predict_luma(cur.plane[0].data() + gy * 4 * st + gx * 4, st, src, ss, w, h, mv.x & 3, mv.y & 3);

        const int cw = w / 2, ch = h / 2, cs = st / 2, cpw = pw / 2, cph = ph / 2;
        const int cx = gx * 2 + (mv.x >> 3), cy = gy * 2 + (mv.y >> 3), fx = mv.x & 7, fy = mv.y & 7;
        for (int p = 1; p < 3; ++p) {
            src = nullptr;
            ss  = cs;
            if (cx >= 0 && cy >= 0 && cx + cw + 1 <= cpw && cy + ch + 1 <= cph) {
                src = ref.plane[p].data() + cy * cs + cx;
            } else {
                for (int j = 0; j <= ch; ++j) {
                    const uint8_t* row = ref.plane[p].data() + clip3(0, cph - 1, cy + j) * cs;
                    for (int i = 0; i <= cw; ++i) edge[j * 24 + i] = row[clip3(0, cpw - 1, cx + i)];
                }
                src = edge;
                ss  = 24;
            }
            uint8_t* d = cur.plane[p].data() + gy * 2 * cs + gx * 2;
            for (int j = 0; j < ch; ++j, d += cs, src += ss) {
                for (int i = 0; i < cw; ++i) {
                    d[i] = static_cast<uint8_t>(((8 - fx) * (8 - fy) * src[i] + fx * (8 - fy) * src[i + 1] +
                                                 (8 - fx) * fy * src[i + ss] + fx * fy * src[i + ss + 1] + 32) >> 6);
                }
            }
        }
    }

    void clear_motion(bool clear_mv) {
        for (int j = 0; j < 4; ++j) {
            if (clear_mv) std::fill_n(&mv_at(mx * 4, my * 4 + j), 4, Mv{});
            std::memset(mvd_at(mx * 4, my * 4 + j), 0, 8);
        }
    }

    // ----- Macroblock ---------------------------------------------------------------------------------------------

    void chroma_residual() {
        const int cs = width() / 2, qpc = kChromaQp[clip3(0, 51, qp + chroma_offset)];
        int16_t   dc[2][4] = {};
        if (mb->cbp >> 4) {
            for (int c = 0; c < 2; ++c) {
                std::memset(coef, 0, sizeof(coef));
                if (!residual(3, dc_cbf_ctx(1 + c), 4, 0)) continue;
                mb->dc_flags |= static_cast<uint8_t>(2 << c);
                const int a = coef[0] + coef[1], b = coef[0] - coef[1], d = coef[2] + coef[3], e = coef[2] - coef[3];
                const int f[4] = {a + d, b + e, a - d, b - e};
                for (int i = 0; i < 4; ++i) dc[c][i] = static_cast<int16_t>(((f[i] * 16 * kDequant[qpc % 6][0]) << (qpc / 6)) >> 5);
            }
        }
        for (int c = 0; c < 2; ++c) {
            uint8_t* base = cur.plane[1 + c].data() + my * 8 * cs + mx * 8;
            for (int b = 0; b < 4; ++b) {
                const int bx = b & 1, by = b >> 1;
                std::memset(coef, 0, sizeof(coef));
                if ((mb->cbp >> 4) == 2 && residual(4, chroma_cbf_ctx(c, bx, by), 15, 1)) {
                    mb->chroma_flags[c] |= static_cast<uint8_t>(1 << b);
                    dequant(qpc, 1);
                } else if (dc[c][b] == 0) {
                    continue;
                }
                coef[0] = dc[c][b];
                idct4(base + by * 4 * cs + bx * 4, cs, coef);
            }
        }
    }

    void decode_intra4() {
        const int st = width();
        mb->kind = MbKind::I4;
        for (int i = 0; i < 16; ++i) {
            const int  x = kBlkX[i], y = kBlkY[i];
            const auto mode_of = [](const Mb* n, int idx) { return !n ? -1 : (n->kind == MbKind::I4 ? n->pred_mode[idx] : 2); };
            const int  a = x > 0 ? mb->pred_mode[y * 4 + x - 1] : mode_of(left, y * 4 + 3);
            const int  b = y > 0 ? mb->pred_mode[y * 4 - 4 + x] : mode_of(top, 12 + x);
            int        mode = (a < 0 || b < 0) ? 2 : std::min(a, b);
            if (!cabac.bit(68)) {
                int rem = static_cast<int>(cabac.bit(69));
                rem |= static_cast<int>(cabac.bit(69)) << 1;
                rem |= static_cast<int>(cabac.bit(69)) << 2;
                mode = rem < mode ? rem : rem + 1;
            }
            mb->pred_mode[y * 4 + x] = static_cast<uint8_t>(mode);
        }
        read_chroma_mode();
        read_cbp();
        if (mb->cbp) read_dqp();
        else last_dqp = false;
        const bool has_tr_mb = my > 0 && mx + 1 < mb_w;
        uint8_t*   base = cur.plane[0].data() + my * 16 * st + mx * 16;
        for (int i = 0; i < 16; ++i) {
            const int x = kBlkX[i], y = kBlkY[i];
            uint8_t*  d = base + y * 4 * st + x * 4;
            const bool tr = y == 0 ? (x < 3 ? top != nullptr : has_tr_mb) : (x < 3 && kBlkIdx[y - 1][x + 1] < i);
            predict4(d, st, mb->pred_mode[y * 4 + x], x > 0 || left, y > 0 || top, tr);
            if ((mb->cbp >> (i >> 2)) & 1) luma_block(d, st, x, y);
        }
    }

    void luma_block(uint8_t* d, int st, int x, int y) {
        std::memset(coef, 0, sizeof(coef));
        if (!residual(2, luma_cbf_ctx(x, y), 16, 0)) return;
        mb->luma_flags |= static_cast<uint16_t>(1u << (y * 4 + x));
        dequant(qp, 0);
        idct4(d, st, coef);
    }

    void decode_intra16(int type) {
        const int st = width();
        mb->kind = MbKind::I16;
        mb->cbp  = static_cast<uint8_t>((type >= 13 ? 15 : 0) | ((((type - 1) / 4) % 3) << 4));
        read_chroma_mode();
        read_dqp();
        uint8_t* base = cur.plane[0].data() + my * 16 * st + mx * 16;
        predict16(base, st, (type - 1) & 3);
        std::memset(coef, 0, sizeof(coef));
        int dc[16] = {};
        if (residual(0, dc_cbf_ctx(0), 16, 0)) {
            mb->dc_flags |= 1u;
            int t[16];
            for (int i = 0; i < 4; ++i) {
                const int16_t* r = coef + i * 4;
                const int a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
                t[i * 4] = a + c; t[i * 4 + 1] = a - c; t[i * 4 + 2] = b - d; t[i * 4 + 3] = b + d;
            }
            const int scale = 16 * kDequant[qp % 6][0], s = qp / 6;
            for (int i = 0; i < 4; ++i) {
                const int a = t[i] + t[4 + i], b = t[i] - t[4 + i], c = t[8 + i] + t[12 + i], d = t[8 + i] - t[12 + i];
                const int f[4] = {a + c, a - c, b - d, b + d};
                for (int j = 0; j < 4; ++j) {
                    dc[j * 4 + i] = s >= 6 ? (f[j] * scale) << (s - 6) : (f[j] * scale + (1 << (5 - s))) >> (6 - s);
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            const int x = kBlkX[i], y = kBlkY[i];
            std::memset(coef, 0, sizeof(coef));
            if ((mb->cbp & 15) && residual(1, luma_cbf_ctx(x, y), 15, 1)) {
                mb->luma_flags |= static_cast<uint16_t>(1u << (y * 4 + x));
                dequant(qp, 1);
            } else if (dc[y * 4 + x] == 0) {
                continue;
            }
            coef[0] = static_cast<int16_t>(dc[y * 4 + x]);
            idct4(base + y * 4 * st + x * 4, st, coef);
        }
    }

    void read_chroma_mode() {
        const auto set = [](const Mb* n) { return n && n->intra() && n->chroma_mode != 0; };
        int        m   = 0;
        if (cabac.bit(64 + set(left) + set(top))) {
            m = 1;
            while (m < 3 && cabac.bit(67)) ++m;
        }
        mb->chroma_mode = static_cast<uint8_t>(m);
    }

    void decode_pcm() {
        size_t pos = cabac.byte_position();
        mb->kind = MbKind::PCM;
        mb->cbp  = 0x2F;
        mb->dc_flags = 7;
        mb->luma_flags = 0xFFFF;
        mb->chroma_flags[0] = mb->chroma_flags[1] = 15;
        for (int p = 0; p < 3; ++p) {
            const int n = p == 0 ? 16 : 8, st = p == 0 ? width() : width() / 2;
            for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x, ++pos) {
                cur.plane[p][static_cast<size_t>((my * n + y) * st + mx * n + x)] = pos < nal.size() ? nal[pos] : 0;
            }
        }
        cabac.restart(pos);
        last_dqp = false;
    }

    void decode_intra(int type) {
        clear_motion(true);
        if (type == 25) {
            decode_pcm();
            return;
        }
        mb->kind = type == 0 ? MbKind::I4 : MbKind::I16;
        if (type == 0) decode_intra4();
        else decode_intra16(type);
        const int cs = width() / 2;
        for (int c = 1; c < 3; ++c) predict_chroma_intra(cur.plane[c].data() + my * 8 * cs + mx * 8, cs, mb->chroma_mode);
        chroma_residual();
    }

    void decode_inter(int type) {
        mb->kind = MbKind::INTER;
        if (type == 0) {
            read_partition(0, 0, 4, 4, 0);
        } else if (type == 1) {
            read_partition(0, 0, 4, 2, 1);
            read_partition(0, 2, 4, 2, 1);
        } else if (type == 2) {
            read_partition(0, 0, 2, 4, 2);
            read_partition(2, 0, 2, 4, 2);
        } else {
            int sub[4];
            for (int& s : sub) s = cabac.bit(21) ? 0 : (!cabac.bit(22) ? 1 : (cabac.bit(23) ? 2 : 3));
            for (int i = 0; i < 4; ++i) {
                const int x = (i & 1) * 2, y = (i >> 1) * 2, w = (sub[i] & 2) ? 1 : 2, h = (sub[i] & 1) ? 1 : 2;
                for (int j = 0; j < 2; j += h) for (int k = 0; k < 2; k += w) read_partition(x + k, y + j, w, h, 0);
            }
        }
        read_cbp();
        if (mb->cbp) read_dqp();
        else last_dqp = false;
        const int st   = width();
        uint8_t*  base = cur.plane[0].data() + my * 16 * st + mx * 16;
        for (int i = 0; i < 16; ++i) {
            if ((mb->cbp >> (i >> 2)) & 1) luma_block(base + kBlkY[i] * 4 * st + kBlkX[i] * 4, st, kBlkX[i], kBlkY[i]);
        }
        chroma_residual();
    }

    void decode_skip() {
        mb->kind = MbKind::SKIP;
        last_dqp = false;
        const Neighbour a = neighbour(-1, 0, 0), b = neighbour(0, -1, 0);
        Mv mv{};
        if (a.available && b.available && !(a.inter && a.mv == Mv{}) && !(b.inter && b.mv == Mv{})) mv = predict_mv(0, 0, 4, 4, 0);
        for (int j = 0; j < 4; ++j) std::fill_n(&mv_at(mx * 4, my * 4 + j), 4, mv);
        clear_motion(false);
        compensate(mx * 4, my * 4, 4, 4, mv);
    }

    void decode_macroblock() {
        const auto not_i4 = [](const Mb* n) { return n && n->kind != MbKind::I4; };
        if (p_slice) {
            const auto coded = [](const Mb* n) { return n && n->kind != MbKind::SKIP; };
            if (cabac.bit(11 + coded(left) + coded(top))) {
                decode_skip();
                return;
            }
            if (!cabac.bit(14)) {
                const int type = !cabac.bit(15) ? (cabac.bit(16) ? 3 : 0) : (cabac.bit(17) ? 1 : 2);
                decode_inter(type);
                return;
            }
            decode_intra(cabac.bit(17) ? intra16_type(18, 19, 19, 20, 20) : 0);
            return;
        }
        decode_intra(cabac.bit(3 + not_i4(left) + not_i4(top)) ? intra16_type(6, 7, 8, 9, 10) : 0);
    }

    // ----- Slice --------------------------------------------------------------------------------------------------

    bool decode_slice(int nal_type, int ref_idc) {
        if (!sps_ok) return false;
        Bits b{nal.data(), nal.size(), 0};
        const uint32_t first = b.ue(), type = b.ue() % 5u, pps_id = b.ue();
        if (first != 0u || (type != 0u && type != 2u) || pps_id >= pps.size() || !pps[pps_id].ok) return false;
        const Pps& pp = pps[pps_id];
        p_slice = type == 0u;
        b.u(frame_num_bits);
        if (nal_type == 5) b.ue();
        if (poc_type == 0) {
            b.u(poc_lsb_bits);
            if (pp.pic_order_present) b.se();
        }
        if (p_slice) {
            int refs = pp.num_ref;
            if (b.u1()) refs = static_cast<int>(b.ue()) + 1;
            if (refs != 1) return false;
            if (b.u1()) {
                for (int i = 0; i < 66 && b.ue() != 3u; ++i) b.ue();
            }
        }
        if (ref_idc != 0) {
            if (nal_type == 5) {
                b.u(2);
            } else if (b.u1()) {
                for (uint32_t op = b.ue(), i = 0; op != 0u && i < 66u; op = b.ue(), ++i) {
                    b.ue();
                    if (op == 3u) b.ue();
                }
            }
        }
        const int table = p_slice ? 1 + static_cast<int>(std::min(b.ue(), 2u)) : 0;
        qp            = clip3(0, 51, pp.init_qp + b.se());
        chroma_offset = pp.chroma_offset;
        bool deblock  = true;
        int  alpha_offset = 0, beta_offset = 0;
        if (pp.deblock_control) {
            deblock = b.ue() != 1u;
            if (deblock) {
                alpha_offset = b.se() * 2;
                beta_offset  = b.se() * 2;
            }
        }
        cabac.init_contexts(table, qp);
        cabac.start(nal.data(), nal.size(), (b.pos + 7u) >> 3);
        last_dqp = false;
        std::fill(mbs.begin(), mbs.end(), Mb{});
        const int total = mb_w * mb_h;
        for (int i = 0; i < total; ++i) {
            mx   = i % mb_w;
            my   = i / mb_w;
            mb   = &mbs[static_cast<size_t>(i)];
            left = mx > 0 ? mb - 1 : nullptr;
            top  = my > 0 ? mb - mb_w : nullptr;
            decode_macroblock();
            mb->qp = static_cast<uint8_t>(mb->kind == MbKind::PCM ? 0 : qp);
            if (cabac.terminate() || cabac.overrun()) break;
        }
        if (deblock) deblock_picture(alpha_offset, beta_offset);
        return true;
    }

    // ----- Deblocking ---------------------------------------------------------------------------------------------

    /// Filters `count` samples along an edge. `step` crosses the edge, `next` moves along it.
    static void filter_edge(uint8_t* p, int step, int next, int count, int bs, int alpha, int beta, int tc0, bool luma) {
        for (int i = 0; i < count; ++i, p += next) {
            const int p0 = p[-step], p1 = p[-2 * step], q0 = p[0], q1 = p[step];
            if (std::abs(p0 - q0) >= alpha || std::abs(p1 - p0) >= beta || std::abs(q1 - q0) >= beta) continue;
            if (!luma) {
                if (bs == 4) {
                    p[-step] = static_cast<uint8_t>((2 * p1 + p0 + q1 + 2) >> 2);
                    p[0]     = static_cast<uint8_t>((2 * q1 + q0 + p1 + 2) >> 2);
                } else {
                    const int d = clip3(-tc0 - 1, tc0 + 1, ((q0 - p0) * 4 + p1 - q1 + 4) >> 3);
                    p[-step] = clip8(p0 + d);
                    p[0]     = clip8(q0 - d);
                }
                continue;
            }
            const int  p2 = p[-3 * step], q2 = p[2 * step];
            const bool ap = std::abs(p2 - p0) < beta, aq = std::abs(q2 - q0) < beta;
            if (bs == 4) {
                const bool strong = std::abs(p0 - q0) < ((alpha >> 2) + 2);
                if (strong && ap) {
                    const int p3 = p[-4 * step];
                    p[-step]     = static_cast<uint8_t>((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                    p[-2 * step] = static_cast<uint8_t>((p2 + p1 + p0 + q0 + 2) >> 2);
                    p[-3 * step] = static_cast<uint8_t>((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
                } else {
                    p[-step] = static_cast<uint8_t>((2 * p1 + p0 + q1 + 2) >> 2);
                }
                if (strong && aq) {
                    const int q3 = p[3 * step];
                    p[0]        = static_cast<uint8_t>((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                    p[step]     = static_cast<uint8_t>((p0 + q0 + q1 + q2 + 2) >> 2);
                    p[2 * step] = static_cast<uint8_t>((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
                } else {
                    p[0] = static_cast<uint8_t>((2 * q1 + q0 + p1 + 2) >> 2);
                }
            } else {
                const int tc = tc0 + ap + aq;
                const int d  = clip3(-tc, tc, ((q0 - p0) * 4 + p1 - q1 + 4) >> 3);
                if (ap) p[-2 * step] = static_cast<uint8_t>(p1 + clip3(-tc0, tc0, (p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1));
                if (aq) p[step] = static_cast<uint8_t>(q1 + clip3(-tc0, tc0, (q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1));
                p[-step] = clip8(p0 + d);
                p[0]     = clip8(q0 - d);
            }
        }
    }

    void deblock_picture(int alpha_offset, int beta_offset) {
        const int st = width(), cs = st / 2;
        for (int y = 0; y < mb_h; ++y) for (int x = 0; x < mb_w; ++x) {
            const Mb& q = mbs[static_cast<size_t>(y * mb_w + x)];
            for (int dir = 0; dir < 2; ++dir) {
                for (int edge = 0; edge < 4; ++edge) {
                    if (edge == 0 && (dir == 0 ? x : y) == 0) continue;
                    const Mb& p = edge > 0 ? q : (dir == 0 ? *(&q - 1) : *(&q - mb_w));
                    if (edge > 0 && q.kind == MbKind::SKIP) break;
                    int bs[4];
                    for (int i = 0; i < 4; ++i) {
                        if (p.intra() || q.intra()) {
                            bs[i] = edge == 0 ? 4 : 3;
                            continue;
                        }
                        const int qx = dir == 0 ? edge : i, qy = dir == 0 ? i : edge;
                        const int px = dir == 0 ? (edge + 3) & 3 : i, py = dir == 0 ? i : (edge + 3) & 3;
                        if (((q.luma_flags >> (qy * 4 + qx)) & 1) || ((p.luma_flags >> (py * 4 + px)) & 1)) {
                            bs[i] = 2;
                            continue;
                        }
                        const int gx = x * 4 + qx, gy = y * 4 + qy;
                        const Mv  a = mv_at(gx, gy), b = dir == 0 ? mv_at(gx - 1, gy) : mv_at(gx, gy - 1);
                        bs[i] = (std::abs(a.x - b.x) >= 4 || std::abs(a.y - b.y) >= 4) ? 1 : 0;
                    }
                    if ((bs[0] | bs[1] | bs[2] | bs[3]) == 0) continue;
                    for (int pl = 0; pl < 3; ++pl) {
                        if (pl > 0 && (edge & 1)) break;
                        const auto level = [&](int v) { return pl == 0 ? v : kChromaQp[clip3(0, 51, v + chroma_offset)]; };
                        const int  avg = (level(p.qp) + level(q.qp) + 1) >> 1;
                        const int  ia = clip3(0, 51, avg + alpha_offset), ib = clip3(0, 51, avg + beta_offset);
                        if (kAlpha[ia] == 0 || kBeta[ib] == 0) continue;
                        const int stride = pl == 0 ? st : cs, n = pl == 0 ? 16 : 8, off = pl == 0 ? edge * 4 : edge * 2;
                        uint8_t*  base = cur.plane[pl].data() + y * n * stride + x * n + (dir == 0 ? off : off * stride);
                        const int step = dir == 0 ? 1 : stride, next = dir == 0 ? stride : 1, len = n / 4;
                        for (int i = 0; i < 4; ++i) {
                            if (bs[i] == 0) continue;
                            filter_edge(base + i * len * next, step, next, len, bs[i], kAlpha[ia], kBeta[ib],
                                        bs[i] < 4 ? kTc0[ia][bs[i] - 1] : 0, pl == 0);
                        }
                    }
                }
            }
        }
    }

    bool decode_unit(const uint8_t* d, size_t n) {
        if (n < 2) return false;
        const int type = d[0] & 31, ref_idc = (d[0] >> 5) & 3;
        if (type != 1 && type != 5 && type != 7 && type != 8) return false;
        nal.clear();
        int zeros = 0;
        for (size_t i = 1; i < n; ++i) {
            if (zeros >= 2 && d[i] == 3) {
                zeros = 0;
                continue;
            }
            zeros = d[i] == 0 ? zeros + 1 : 0;
            nal.push_back(d[i]);
        }
        if (type == 7) {
            parse_sps(Bits{nal.data(), nal.size(), 0});
            return false;
        }
        if (type == 8) {
            parse_pps(Bits{nal.data(), nal.size(), 0});
            return false;
        }
        // The previous picture becomes the reference. Every picture of these streams is a reference picture.
        std::swap(cur, ref);
        if (!decode_slice(type, ref_idc)) {
            std::swap(cur, ref);
            return false;
        }
        has_picture = true;
        return true;
    }
};

Decoder::Decoder() : impl_(std::make_unique<Impl>()) {}
Decoder::~Decoder() = default;

void Decoder::reset() { impl_ = std::make_unique<Impl>(); }

bool Decoder::decode(const uint8_t* data, size_t size) {
    bool   picture = false;
    size_t start = size;
    for (size_t i = 0; i + 3 <= size; ++i) {
        if (data[i + 2] > 1) {
            i += 2;
            continue;
        }
        if (data[i] != 0 || data[i + 1] != 0 || data[i + 2] != 1) continue;
        if (start < i) picture |= impl_->decode_unit(data + start, i - start);
        start = i + 3;
        i += 2;
    }
    if (start < size) picture |= impl_->decode_unit(data + start, size - start);
    return picture;
}

int Decoder::width() const noexcept { return impl_->has_picture ? impl_->width() : 0; }
int Decoder::height() const noexcept { return impl_->has_picture ? impl_->mb_h * 16 : 0; }

const uint8_t* Decoder::plane(int index) const noexcept {
    return impl_->has_picture && index >= 0 && index < 3 ? impl_->cur.plane[index].data() : nullptr;
}

void Decoder::write_rgba(uint8_t* dst, int stride, int max_height) const {
    const int w = std::min(width(), stride), h = std::min(height(), max_height), st = width();
    for (int y = 0; y < h; ++y) {
        const uint8_t* py = plane(0) + y * st;
        const uint8_t* pu = plane(1) + (y / 2) * (st / 2);
        const uint8_t* pv = plane(2) + (y / 2) * (st / 2);
        uint8_t*       d  = dst + static_cast<size_t>(y) * static_cast<size_t>(stride) * 4u;
        for (int x = 0; x < w; ++x, d += 4) {  // ITU-R BT.601; the PSP's movies use the full 0-255 range
            const int l = 256 * py[x] + 128, u = pu[x / 2] - 128, v = pv[x / 2] - 128;
            d[0] = clip8((l + 359 * v) >> 8);
            d[1] = clip8((l - 88 * u - 183 * v) >> 8);
            d[2] = clip8((l + 454 * u) >> 8);
            d[3] = 0xFF;
        }
    }
}

}  // namespace psp_hle::avc
