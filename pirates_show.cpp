#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <thread>
#include <functional>
#include <unistd.h>
#include <vector>

static constexpr float PI = 3.14159265358979323846f;
static volatile sig_atomic_t g_quit = 0;
static volatile sig_atomic_t g_resized = 0;
static pid_t g_audio_pid = -1;

static void handle_sig(int sig) {
    if (sig == SIGWINCH) g_resized = 1;
    else g_quit = 1;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
template <int N>
static constexpr float powi(float v) { // v to a constant whole power
    if constexpr (N == 1) return v;
    else if constexpr (N % 2) return powi<N - 1>(v) * v;
    else return powi<N / 2>(v * v);
}
static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}
static inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Persistent worker threads for loops whose iterations are independent (rows or columns of the picture).
// Iterations are claimed in shrinking blocks, so a thread that wakes late or sits on a slower core does less,
// and the caller never waits for a worker that has not claimed anything.
class WorkerPool {
    static constexpr int WORKERS = 3; // plus the calling thread
    using Call = void (*)(const void*, int);
    std::array<std::thread, WORKERS> threads;
    std::atomic<uint64_t> range{0};  // next unclaimed iteration (high half) and end (low half)
    std::atomic<int> left{0};        // iterations not finished yet
    std::atomic<uint32_t> epoch{0};  // bumped for every loop; idle workers sleep on it
    std::atomic<bool> stop{false};
    Call call = nullptr;             // read only after a successful claim, which keeps the loop open
    const void* body = nullptr;

    void work() {
        uint64_t r = range.load(std::memory_order_acquire);
        for (;;) {
            const int i = int(r >> 32), end = int(uint32_t(r));
            if (i >= end) return;
            const int n = std::clamp((end - i) / (2 * (WORKERS + 1)), 1, 16);
            if (!range.compare_exchange_weak(r, (uint64_t(i + n) << 32) | uint32_t(end), std::memory_order_acq_rel)) continue;
            for (int k = i; k < i + n; ++k) call(body, k);
            if (left.fetch_sub(n, std::memory_order_acq_rel) == n) left.notify_one();
            r = range.load(std::memory_order_acquire);
        }
    }

public:
    WorkerPool() {
        sigset_t all, old; // signals stay with the main thread
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &old);
        for (auto& th : threads) th = std::thread([this] {
            for (uint32_t seen = 0;;) {
                epoch.wait(seen);
                seen = epoch.load();
                if (stop) return;
                work();
            }
        });
        pthread_sigmask(SIG_SETMASK, &old, nullptr);
    }
    ~WorkerPool() {
        stop = true;
        ++epoch;
        epoch.notify_all();
        for (auto& th : threads) th.join();
    }
    void run(int begin, int end, Call fn, const void* ctx) {
        call = fn;
        body = ctx;
        left.store(end - begin, std::memory_order_relaxed);
        range.store((uint64_t(begin) << 32) | uint32_t(end), std::memory_order_release);
        ++epoch;
        epoch.notify_all();
        work();
        for (int v; (v = left.load(std::memory_order_acquire)) != 0;) left.wait(v);
    }
};

// Calls fn(i) for begin <= i < end on several threads; begin must not be negative
template <class F>
static void parallel_for(int begin, int end, const F& fn) {
    static WorkerPool pool;
    if (begin < end) pool.run(begin, end, [](const void* f, int i) { (*static_cast<const F*>(f))(i); }, &fn);
}

// Fast deterministic RNG
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed = 171717u) : s(seed ? seed : 1u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        return s = x;
    }
    float frand() { return (next() & 0xFFFFFFu) / float(0x1000000u); }
    float range(float a, float b) { return a + (b - a) * frand(); }
};

struct Color {
    float r, g, b;
    Color(float r_=0, float g_=0, float b_=0) : r(r_), g(g_), b(b_) {}
    Color operator+(const Color& o) const { return {r+o.r, g+o.g, b+o.b}; }
    Color operator*(float k) const { return {r*k, g*k, b*k}; }
};

static inline Color lerp_col(const Color& a, const Color& b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return {a.r + (b.r - a.r)*t, a.g + (b.g - a.g)*t, a.b + (b.b - a.b)*t};
}

// Rows that the shapes below may touch on this thread; see draw_in_bands
struct RowClip { int y0 = 0, y1 = 1 << 30; };
static thread_local RowClip g_clip;

// Framebuffer in virtual half-block pixels (W x H)
struct Canvas {
    int W = 160;
    int H = 90;
    std::vector<float> r, g, b;

    void resize(int w, int h) {
        W = std::max(40, w);
        H = std::max(24, h);
        size_t n = size_t(W) * size_t(H);
        r.assign(n, 0.0f);
        g.assign(n, 0.0f);
        b.assign(n, 0.0f);
    }

    void clear(const Color& c = {0,0,0}) {
        std::fill(r.begin(), r.end(), c.r);
        std::fill(g.begin(), g.end(), c.g);
        std::fill(b.begin(), b.end(), c.b);
    }

    inline void set_px(int x, int y, const Color& c) {
        if ((unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return;
        size_t i = size_t(y) * W + x;
        r[i] = c.r; g[i] = c.g; b[i] = c.b;
    }

    inline void blend_px(int x, int y, const Color& c, float a) {
        if (a <= 0.001f || (unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return;
        if (a >= 0.999f) { set_px(x, y, c); return; }
        size_t i = size_t(y) * W + x;
        float inv = 1.0f - a;
        r[i] = r[i] * inv + c.r * a;
        g[i] = g[i] * inv + c.g * a;
        b[i] = b[i] * inv + c.b * a;
    }

    inline void add_px(int x, int y, const Color& c, float a = 1.0f) {
        if (a <= 0.001f || (unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return;
        size_t i = size_t(y) * W + x;
        r[i] += c.r * a;
        g[i] += c.g * a;
        b[i] += c.b * a;
    }

    void fill_circle(float cx, float cy, float rad, const Color& c, float alpha = 1.0f, bool additive = false) {
        int x0 = std::max(0, int(std::floor(cx - rad - 1)));
        int x1 = std::min(W - 1, int(std::ceil(cx + rad + 1)));
        int y0 = std::max(g_clip.y0, int(std::floor(cy - rad - 1)));
        int y1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(cy + rad + 1)));
        for (int y = y0; y <= y1; ++y) {
            float dy = y + 0.5f - cy;
            for (int x = x0; x <= x1; ++x) {
                float dx = x + 0.5f - cx;
                float d = std::sqrt(dx*dx + dy*dy);
                float cov = clampf(rad - d + 0.6f, 0.0f, 1.0f);
                if (cov > 0.0f) {
                    if (additive) add_px(x, y, c, alpha * cov);
                    else blend_px(x, y, c, alpha * cov);
                }
            }
        }
    }

    void soft_circle(float cx, float cy, float rad, const Color& c, float alpha = 1.0f) {
        int x0 = std::max(0, int(std::floor(cx - rad)));
        int x1 = std::min(W - 1, int(std::ceil(cx + rad)));
        int y0 = std::max(g_clip.y0, int(std::floor(cy - rad)));
        int y1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(cy + rad)));
        float inv_r = 1.0f / std::max(rad, 0.001f);
        for (int y = y0; y <= y1; ++y) {
            float dy = (y + 0.5f - cy) * inv_r;
            for (int x = x0; x <= x1; ++x) {
                float dx = (x + 0.5f - cx) * inv_r;
                float d2 = dx*dx + dy*dy;
                if (d2 < 1.0f) {
                    float fall = 1.0f - d2;
                    blend_px(x, y, c, fall * fall * alpha);
                }
            }
        }
    }

    void glow_circle(float cx, float cy, float rad, const Color& c, float intensity = 1.0f) {
        int x0 = std::max(0, int(std::floor(cx - rad)));
        int x1 = std::min(W - 1, int(std::ceil(cx + rad)));
        int y0 = std::max(g_clip.y0, int(std::floor(cy - rad)));
        int y1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(cy + rad)));
        float inv_r = 1.0f / std::max(rad, 0.001f);
        for (int y = y0; y <= y1; ++y) {
            float dy = (y + 0.5f - cy) * inv_r;
            for (int x = x0; x <= x1; ++x) {
                float dx = (x + 0.5f - cx) * inv_r;
                float d2 = dx*dx + dy*dy;
                if (d2 < 1.0f) {
                    float fall = (1.0f - d2);
                    fall = fall * fall;
                    add_px(x, y, c, fall * intensity);
                }
            }
        }
    }

    void draw_ring(float cx, float cy, float rad, float thick, const Color& c, float alpha = 1.0f, bool additive = true) {
        float outer = rad + thick;
        int x0 = std::max(0, int(std::floor(cx - outer - 1)));
        int x1 = std::min(W - 1, int(std::ceil(cx + outer + 1)));
        int y0 = std::max(g_clip.y0, int(std::floor(cy - outer - 1)));
        int y1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(cy + outer + 1)));
        for (int y = y0; y <= y1; ++y) {
            float dy = y + 0.5f - cy;
            for (int x = x0; x <= x1; ++x) {
                float dx = x + 0.5f - cx;
                float d = std::fabs(std::sqrt(dx*dx + dy*dy) - rad);
                float cov = clampf(1.0f - d / std::max(thick, 0.5f), 0.0f, 1.0f);
                if (cov > 0.0f) {
                    if (additive) add_px(x, y, c, alpha * cov);
                    else blend_px(x, y, c, alpha * cov);
                }
            }
        }
    }

    void draw_thick_line(float x0, float y0, float x1, float y1, float thick, const Color& c, float alpha = 1.0f, bool additive = false) {
        float minx = std::min(x0, x1) - thick - 1;
        float maxx = std::max(x0, x1) + thick + 1;
        float miny = std::min(y0, y1) - thick - 1;
        float maxy = std::max(y0, y1) + thick + 1;
        int ix0 = std::max(0, int(std::floor(minx)));
        int ix1 = std::min(W - 1, int(std::ceil(maxx)));
        int iy0 = std::max(g_clip.y0, int(std::floor(miny)));
        int iy1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(maxy)));
        float dx = x1 - x0, dy = y1 - y0;
        float len2 = dx*dx + dy*dy;
        const float reach = thick * 0.5f + 0.70f; // beyond this distance from the segment nothing is drawn
        const float inner = std::max(0.0f, thick * 0.5f - 0.35f); // up to here the line covers a pixel fully
        const float inner2 = (inner > 0.0f) ? inner * inner : -1.0f, outer2 = (thick * 0.5f + 0.65f) * (thick * 0.5f + 0.65f);
        for (int y = iy0; y <= iy1; ++y) {
            // Part of the segment within reach of this row
            float u0 = 0.0f, u1 = 1.0f;
            const float row = y + 0.5f - y0;
            if (std::fabs(dy) > 1e-3f) {
                const float ua = (row - reach) / dy, ub = (row + reach) / dy;
                u0 = std::max(0.0f, std::min(ua, ub));
                u1 = std::min(1.0f, std::max(ua, ub));
                if (u0 > u1) continue;
            }
            const float xa = x0 + dx * u0, xb = x0 + dx * u1;
            const int rx0 = std::max(ix0, int(std::floor(std::min(xa, xb) - reach - 1.0f)));
            const int rx1 = std::min(ix1, int(std::ceil(std::max(xa, xb) + reach + 1.0f)));
            for (int x = rx0; x <= rx1; ++x) {
                float px = x + 0.5f - x0, py = y + 0.5f - y0;
                float t = len2 > 1e-6f ? clampf((px*dx + py*dy) / len2, 0.0f, 1.0f) : 0.0f;
                float cx = px - dx * t, cy = py - dy * t;
                const float d2 = cx*cx + cy*cy;
                if (d2 >= outer2) continue;
                const float cov = (d2 <= inner2) ? 1.0f : clampf(thick * 0.5f - std::sqrt(d2) + 0.65f, 0.0f, 1.0f);
                if (cov > 0.0f) {
                    if (additive) add_px(x, y, c, alpha * cov);
                    else blend_px(x, y, c, alpha * cov);
                }
            }
        }
    }

    void fill_poly(const std::vector<std::pair<float,float>>& pts, const Color& c, float alpha = 1.0f) {
        if (pts.size() < 3) return;
        float miny = pts[0].second, maxy = pts[0].second;
        for (auto& p : pts) { miny = std::min(miny, p.second); maxy = std::max(maxy, p.second); }
        int iy0 = std::max(g_clip.y0, int(std::floor(miny)));
        int iy1 = std::min(std::min(H, g_clip.y1) - 1, int(std::ceil(maxy)));
        std::vector<float> nodes;
        nodes.reserve(pts.size());
        for (int y = iy0; y <= iy1; ++y) {
            float fy = y + 0.5f;
            nodes.clear();
            size_t j = pts.size() - 1;
            for (size_t i = 0; i < pts.size(); ++i) {
                float yi = pts[i].second, yj = pts[j].second;
                if ((yi < fy && yj >= fy) || (yj < fy && yi >= fy)) {
                    float xi = pts[i].first, xj = pts[j].first;
                    nodes.push_back(xi + (fy - yi) / (yj - yi) * (xj - xi));
                }
                j = i;
            }
            std::sort(nodes.begin(), nodes.end());
            for (size_t k = 0; k + 1 < nodes.size(); k += 2) {
                int x0 = std::max(0, int(std::ceil(nodes[k] - 0.5f)));
                int x1 = std::min(W - 1, int(std::floor(nodes[k+1] - 0.5f)));
                for (int x = x0; x <= x1; ++x) blend_px(x, y, c, alpha);
            }
        }
    }

    // Antialiased polygon for shapes that move or scale by fractions of a pixel: 8 sub-scanlines per row,
    // each with exact horizontal coverage. Polygons that share an edge show a faint seam with it.
    void fill_poly_aa(const std::vector<std::pair<float,float>>& pts, const Color& c, float alpha = 1.0f) {
        if (pts.size() < 3) return;
        float minx = pts[0].first, maxx = minx, miny = pts[0].second, maxy = miny;
        for (auto& p : pts) {
            minx = std::min(minx, p.first);  maxx = std::max(maxx, p.first);
            miny = std::min(miny, p.second); maxy = std::max(maxy, p.second);
        }
        const int ix0 = std::max(0, int(std::floor(minx))), ix1 = std::min(W - 1, int(std::floor(maxx)));
        const int iy0 = std::max(g_clip.y0, int(std::floor(miny))), iy1 = std::min(std::min(H, g_clip.y1) - 1, int(std::floor(maxy)));
        if (ix0 > ix1) return;
        const int SUB = 8;
        std::vector<float> nodes, cov(size_t(ix1 - ix0 + 1));
        for (int y = iy0; y <= iy1; ++y) {
            std::fill(cov.begin(), cov.end(), 0.0f);
            for (int k = 0; k < SUB; ++k) {
                float fy = y + (k + 0.5f) / SUB;
                nodes.clear();
                for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
                    float yi = pts[i].second, yj = pts[j].second;
                    if ((yi < fy) != (yj < fy))
                        nodes.push_back(pts[i].first + (fy - yi) / (yj - yi) * (pts[j].first - pts[i].first));
                }
                std::sort(nodes.begin(), nodes.end());
                for (size_t n = 0; n + 1 < nodes.size(); n += 2) {
                    float a = std::max(nodes[n], float(ix0)), b = std::min(nodes[n + 1], float(ix1 + 1));
                    for (int x = int(a); x <= ix1 && float(x) < b; ++x)
                        cov[size_t(x - ix0)] += std::max(0.0f, std::min(b, x + 1.0f) - std::max(a, float(x))) / SUB;
                }
            }
            for (int x = ix0; x <= ix1; ++x) blend_px(x, y, c, alpha * std::min(1.0f, cov[size_t(x - ix0)]));
        }
    }
};

// Runs draw() once per horizontal band of the picture, several bands at a time. draw() may use only the shapes of
// Canvas (circles, rings, lines, polygons) and must not change anything else; the result equals one plain call.
template <class F>
static void draw_in_bands(const Canvas& cv, const F& draw) {
    const int BANDS = 12;
    parallel_for(0, BANDS, [&](int b) {
        g_clip = {b * cv.H / BANDS, (b + 1) * cv.H / BANDS};
        draw();
        g_clip = RowClip{};
    });
}

// 5x7 crisp bitmap font
static const uint8_t* get_glyph(char ch) {
    static const uint8_t BLANK[7] = {0,0,0,0,0,0,0};
    struct Entry { char c; uint8_t rows[7]; };
    static const Entry FONT[] = {
        {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}},
        {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}},
        {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}},
        {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}},
        {'J', {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}},
        {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}},
        {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}},
        {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}},
        {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}},
        {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}},
        {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}},
        {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}},
        {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}},
        {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}},
        {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2', {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}},
        {'3', {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}},
        {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}},
        {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6', {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E}},
        {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}},
        {'9', {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E}},
        {'!', {0x04,0x04,0x04,0x04,0x04,0x00,0x04}},
        {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}},
        {',', {0x00,0x00,0x00,0x00,0x04,0x04,0x08}},
        {'\'',{0x04,0x04,0x08,0x00,0x00,0x00,0x00}},
        {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}},
        {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}},
        {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}},
        {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}},
        {'&', {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D}},
        {'?', {0x0E,0x11,0x01,0x06,0x04,0x00,0x04}},
    };
    if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
    for (const auto& e : FONT) if (e.c == ch) return e.rows;
    return BLANK;
}

static void draw_text_at(Canvas& cv, const std::string& text, int x0, int y0, int scale,
                         const Color& col, float alpha = 1.0f) {
    int char_w = 6 * scale;
    for (size_t idx = 0; idx < text.size(); ++idx) {
        const uint8_t* g = get_glyph(text[idx]);
        int gx = x0 + int(idx) * char_w;
        for (int r = 0; r < 7; ++r) {
            uint8_t row = g[r];
            if (!row) continue;
            for (int c = 0; c < 5; ++c) {
                if (row & (1 << (4 - c))) {
                    for (int sy = 0; sy < scale; ++sy)
                        for (int sx = 0; sx < scale; ++sx)
                            cv.blend_px(gx + c*scale + sx, y0 + r*scale + sy, col, alpha);
                }
            }
        }
    }
}

static void draw_text_line(Canvas& cv, const std::string& text, float cy, int scale,
                           const Color& top_col, const Color& bot_col, float alpha) {
    int char_w = 6 * scale;
    int total_w = int(text.size()) * char_w - scale;
    int x0 = int(cv.W * 0.5f - total_w * 0.5f);
    int y0 = int(cy - 3.5f * scale);
    // Dark outline/shadow for razor readability
    for (size_t idx = 0; idx < text.size(); ++idx) {
        const uint8_t* g = get_glyph(text[idx]);
        int gx = x0 + int(idx) * char_w;
        for (int r = 0; r < 7; ++r) {
            uint8_t row = g[r];
            if (!row) continue;
            for (int c = 0; c < 5; ++c) {
                if (row & (1 << (4 - c))) {
                    for (int sy = 0; sy < scale; ++sy) {
                        for (int sx = 0; sx < scale; ++sx) {
                            int px = gx + c*scale + sx;
                            int py = y0 + r*scale + sy;
                            cv.blend_px(px + 1, py + 1, {0.0f, 0.0f, 0.02f}, alpha * 0.85f);
                            cv.blend_px(px - 1, py,     {0.0f, 0.0f, 0.02f}, alpha * 0.45f);
                            cv.blend_px(px + 1, py,     {0.0f, 0.0f, 0.02f}, alpha * 0.45f);
                            cv.blend_px(px,     py - 1, {0.0f, 0.0f, 0.02f}, alpha * 0.45f);
                        }
                    }
                }
            }
        }
    }
    // Foreground gradient
    for (size_t idx = 0; idx < text.size(); ++idx) {
        const uint8_t* g = get_glyph(text[idx]);
        int gx = x0 + int(idx) * char_w;
        for (int r = 0; r < 7; ++r) {
            uint8_t row = g[r];
            if (!row) continue;
            float frac = r / 6.0f;
            Color col = lerp_col(top_col, bot_col, frac);
            for (int c = 0; c < 5; ++c) {
                if (row & (1 << (4 - c))) {
                    for (int sy = 0; sy < scale; ++sy) {
                        for (int sx = 0; sx < scale; ++sx) {
                            cv.blend_px(gx + c*scale + sx, y0 + r*scale + sy, col, alpha);
                        }
                    }
                }
            }
        }
    }
}

static void draw_text_centered(Canvas& cv, const std::string& text, float cy, int scale,
                               const Color& top_col, const Color& bot_col, float alpha = 1.0f) {
    if (alpha <= 0.01f || text.empty()) return;
    int max_w = std::max(24, int(cv.W * 0.90f));
    // Clamp scale so single line fits if possible
    while (scale > 1 && int(text.size()) * 6 * scale - scale > max_w) {
        --scale;
    }
    int max_chars = std::max(8, (max_w + scale) / (6 * scale));
    if (int(text.size()) <= max_chars) {
        draw_text_line(cv, text, cy, scale, top_col, bot_col, alpha);
        return;
    }
    // Auto-wrap into balanced centered lines on word boundaries
    std::vector<std::string> lines;
    std::string cur;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && text[i] == ' ') ++i;
        size_t j = i;
        while (j < text.size() && text[j] != ' ') ++j;
        std::string word = text.substr(i, j - i);
        if (word.empty()) break;
        if (cur.empty()) {
            cur = word;
        } else if (int(cur.size() + 1 + word.size()) <= max_chars) {
            cur += ' ' + word;
        } else {
            lines.push_back(cur);
            cur = word;
        }
        i = j;
    }
    if (!cur.empty()) lines.push_back(cur);

    float line_h = 9.0f * scale;
    float start_y = cy - 0.5f * (float(lines.size()) - 1.0f) * line_h;
    // Keep wrapped block safely inside canvas top/bottom
    float min_y = 4.5f * scale + 1.0f;
    float max_y = cv.H - 4.5f * scale - 1.0f;
    if (start_y < min_y) start_y = min_y;
    if (start_y + (float(lines.size()) - 1.0f) * line_h > max_y) {
        start_y = std::max(min_y, max_y - (float(lines.size()) - 1.0f) * line_h);
    }
    for (size_t k = 0; k < lines.size(); ++k) {
        draw_text_line(cv, lines[k], start_y + float(k) * line_h, scale, top_col, bot_col, alpha);
    }
}

// Audio Analyzer loading soundtrack.wav for live spectrum & beat energy!
struct AudioAnalyzer {
    std::vector<float> mono;
    int sr = 44100;
    bool loaded = false;

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        f.seekg(0, std::ios::end);
        const std::streamoff bytes = f.tellg();
        if (bytes <= 44) return;
        f.seekg(44); // standard PCM WAV header
        std::vector<int16_t> raw(size_t(bytes - 44) / sizeof(int16_t));
        f.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(int16_t));
        size_t got = size_t(f.gcount()) / sizeof(int16_t);
        size_t frames = got / 2;
        mono.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            mono[i] = 0.5f * (raw[2*i] + raw[2*i+1]) / 32768.0f;
        }
        loaded = !mono.empty();
    }

    // Compute 24 frequency bands + bass energy at time t using lightweight DFT bins
    void sample(float t, std::array<float, 24>& bands, float& bass, float& rms) const {
        bands.fill(0.0f);
        bass = 0.0f;
        rms = 0.0f;
        if (!loaded) return;
        int center = int(t * sr);
        const int WIN = 512;
        if (center < WIN || center + WIN >= int(mono.size())) return;
        float sum2 = 0.0f;
        for (int i = 0; i < WIN; ++i) {
            float v = mono[center - WIN/2 + i];
            sum2 += v * v;
        }
        rms = std::sqrt(sum2 / WIN);

        // 24 log-spaced center frequencies from 55 Hz to 5500 Hz
        static constexpr float FREQS[24] = {
            55, 72, 92, 118, 150, 190, 240, 300,
            375, 470, 585, 725, 900, 1100, 1360, 1680,
            2050, 2500, 3050, 3650, 4300, 5000, 5800, 6800
        };
        const int STEP = 2; // subsample for extreme speed
        struct Tables { float win[WIN / STEP], c[24][WIN / STEP], s[24][WIN / STEP]; };
        static const Tables tab = [&] {
            Tables tb;
            for (int k = 0; k < WIN / STEP; ++k) {
                const int i = k * STEP;
                tb.win[k] = 0.5f - 0.5f * std::cos(2.0f * PI * i / float(WIN));
                for (int b = 0; b < 24; ++b) {
                    float w = 2.0f * PI * FREQS[b] / float(sr);
                    tb.c[b][k] = std::cos(w * i);
                    tb.s[b][k] = std::sin(w * i);
                }
            }
            return tb;
        }();
        for (int b = 0; b < 24; ++b) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < WIN / STEP; ++k) {
                float v = mono[center - WIN/2 + k * STEP] * tab.win[k];
                re += v * tab.c[b][k];
                im += v * tab.s[b][k];
            }
            float mag = std::sqrt(re*re + im*im) / (WIN / float(STEP) * 0.35f);
            bands[b] = clampf(std::pow(mag * 2.8f, 0.72f), 0.0f, 1.0f);
        }
        bass = clampf((bands[0] + bands[1] + bands[2] + bands[3]) * 0.30f, 0.0f, 1.0f);
    }
};

// Fast Aperiodic 2D Value Noise & Rotated Fluid FBM (zero periodic grid or honeycomb artifacts)
static inline float hash2i_f(int x, int y) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return float(h & 0x00FFFFFFu) * (1.0f / 16777215.0f);
}

static inline float vnoise2(float x, float y) {
    int ix = int(std::floor(x));
    int iy = int(std::floor(y));
    float fx = x - float(ix);
    float fy = y - float(iy);
    // Quintic C2 curve removes all derivative seams between lattice cells
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float n00 = hash2i_f(ix,     iy);
    float n10 = hash2i_f(ix + 1, iy);
    float n01 = hash2i_f(ix,     iy + 1);
    float n11 = hash2i_f(ix + 1, iy + 1);
    return lerpf(lerpf(n00, n10, ux), lerpf(n01, n11, ux), uy);
}

// 3-octave incommensurately rotated FBM for organic, non-repeating ocean swells & foam streamers
static inline float sea_fbm3(float x, float y) {
    float v = 0.54f * vnoise2(x, y);
    // Rotate ~36.8 deg & scale by ~2.02 between octaves so axes never align
    float x1 = 1.62f * x - 1.21f * y + 17.3f;
    float y1 = 1.21f * x + 1.62f * y + 31.7f;
    v += 0.30f * vnoise2(x1, y1);
    float x2 = 1.62f * x1 - 1.21f * y1 - 23.1f;
    float y2 = 1.21f * x1 + 1.62f * y1 + 11.9f;
    v += 0.16f * vnoise2(x2, y2);
    return v;
}

// AAA Particle & Hydrodynamic Splash System with Depth-Plane Sorting
struct Particle {
    float x, y, vx, vy;
    float life, max_life;
    float size;
    Color col;
    bool  additive;
    float gravity;
    float drag;      // aerodynamic deceleration (turns fast jets into drifting mist)
    float stretch;   // velocity-aligned fluid streak factor (0 = round, >0 = liquid jet/droplet)
    float water_y;   // >0 enables water-surface collision/foam skittering
    int   z_layer;   // 0 = behind mid/ship occluders, 1 = midground/ship plane, 2 = front plane, 3 = closest overlay
};

struct ParticleSystem {
    std::vector<Particle> ps;
    Rng rng;
    int default_layer = 2;
    ParticleSystem() : rng(777123u) { ps.reserve(9500); }

    void spawn(float x, float y, float vx, float vy, float life, float sz, const Color& c,
               bool add = true, float grav = 0.0f, float drag = 0.0f, float stretch = 0.0f,
               float water_y = -1.0f, int z_layer = -1) {
        if (ps.size() >= 9000) return;
        int zl = (z_layer >= 0) ? z_layer : default_layer;
        ps.push_back({x, y, vx, vy, life, life, sz, c, add, grav, drag, stretch, water_y, zl});
    }

    void explode(float x, float y, int count, float speed, const Color& c1, const Color& c2,
                 float grav = 28.0f, int z_layer = -1) {
        for (int i = 0; i < count; ++i) {
            float a = rng.range(0.0f, 2.0f * PI);
            float sp = speed * rng.range(0.25f, 1.25f);
            Color c = lerp_col(c1, c2, rng.frand());
            spawn(x, y, std::cos(a)*sp, std::sin(a)*sp - speed*0.25f,
                  rng.range(0.35f, 1.15f), rng.range(0.8f, 2.5f), c, true, grav, 1.1f, 0.018f, -1.0f, z_layer);
        }
    }

    // Multi-stage hydrodynamic water impact geyser
    void hydro_splash(float x, float y, int count, float power, float sc = 1.9f,
                      const Color& tint = {0.74f, 0.91f, 0.98f}, float wind_vx = -12.0f, int z_layer = 1) {
        int n_core  = std::max(6, int(count * 0.34f));
        int n_crown = std::max(8, int(count * 0.38f));
        int n_mist  = std::max(5, int(count * 0.16f));
        int n_boil  = std::max(4, count - n_core - n_crown - n_mist);
        Color pure_white = {0.97f, 0.99f, 1.0f};

        for (int i = 0; i < n_core; ++i) {
            float u = float(i) / std::max(1, n_core - 1);
            float vx = rng.range(-0.11f, 0.11f) * power + wind_vx * 0.15f;
            float vy = -power * rng.range(0.65f, 1.55f) * (1.05f - 0.35f * u);
            Color c = lerp_col(tint, pure_white, rng.range(0.55f, 1.0f));
            spawn(x + rng.range(-2.2f, 2.2f) * sc, y, vx, vy,
                  rng.range(0.50f, 1.15f), rng.range(0.65f, 1.25f) * (sc * 0.55f),
                  c, false, 92.0f * (sc * 0.52f), 1.00f, 0.052f, y + rng.range(-1.0f, 3.0f) * sc, z_layer);
        }
        for (int i = 0; i < n_crown; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float ang  = side * rng.range(0.22f, 0.78f);
            float spd  = power * rng.range(0.55f, 1.22f);
            float vx   = std::sin(ang) * spd + wind_vx * 0.25f;
            float vy   = -std::cos(ang) * spd;
            Color c = lerp_col(tint, pure_white, rng.range(0.35f, 0.95f));
            spawn(x + side * rng.range(0.5f, 3.5f) * sc, y, vx, vy,
                  rng.range(0.45f, 1.05f), rng.range(0.55f, 1.10f) * (sc * 0.55f),
                  c, false, 96.0f * (sc * 0.52f), 1.15f, 0.048f, y + rng.range(-0.5f, 4.0f) * sc, z_layer);
        }
        for (int i = 0; i < n_mist; ++i) {
            float vx = rng.range(-0.35f, 0.35f) * power + wind_vx * rng.range(0.6f, 1.3f);
            float vy = -power * rng.range(0.25f, 0.75f);
            Color c = lerp_col(tint, pure_white, 0.60f);
            spawn(x + rng.range(-3.5f, 3.5f) * sc, y - rng.range(0.0f, 3.0f) * sc, vx, vy,
                  rng.range(0.65f, 1.35f), rng.range(1.10f, 1.95f) * (sc * 0.55f),
                  c, false, 18.0f * (sc * 0.52f), 3.4f, 0.012f, -1.0f, z_layer);
        }
        for (int i = 0; i < n_boil; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float vx = side * power * rng.range(0.18f, 0.62f) + wind_vx * 0.2f;
            float vy = -power * rng.range(0.04f, 0.18f);
            spawn(x + side * rng.range(1.0f, 4.5f) * sc, y + rng.range(-0.6f, 1.2f) * sc, vx, vy,
                  rng.range(0.40f, 0.90f), rng.range(0.75f, 1.30f) * (sc * 0.55f),
                  pure_white, false, 24.0f * (sc * 0.52f), 3.8f, 0.032f, y + 0.5f * sc, z_layer);
        }
    }

    // Continuous hull bow-wave curl, waterline foam wake & explosive bow-slam whitewater sheets!
    void emit_hull_hydrodynamics(float ship_x, float ship_y, float pitch, float vy, float vpitch,
                                 float dir, float ship_sc, float sc, float water_y_bow,
                                 float storm_int, float wind_vx,
                                 const Color& tint = {0.76f, 0.91f, 0.98f}, int z_layer = 1) {
        float cp = std::cos(pitch), sp = std::sin(pitch);
        float bow_x   = ship_x + cp * (22.5f * ship_sc * dir);
        float bow_y   = ship_y + sp * (22.5f * ship_sc * dir) + 2.2f * ship_sc;
        float stern_x = ship_x - cp * (20.0f * ship_sc * dir);
        float stern_y = ship_y - sp * (20.0f * ship_sc * dir) + 2.8f * ship_sc;
        float bow_vy  = vy + (22.5f * ship_sc * dir) * vpitch;
        Color white   = {0.96f, 0.99f, 1.0f};

        // 1) Continuous curling Kelvin bow-wave plume peeling up & backward off the prow
        if (rng.frand() < 0.75f * (0.35f + 0.65f * storm_int)) {
            float pwr = (18.0f + 26.0f * storm_int) * (sc * 0.55f);
            float vx  = -dir * rng.range(0.45f, 1.15f) * pwr + wind_vx * 0.35f;
            float vy_p = -rng.range(0.45f, 1.05f) * pwr;
            spawn(bow_x + rng.range(-1.8f, 1.2f) * sc, std::min(bow_y, water_y_bow + 1.5f * sc),
                  vx, vy_p, rng.range(0.38f, 0.85f), rng.range(0.85f, 1.75f) * (sc * 0.55f),
                  lerp_col(tint, white, rng.range(0.45f, 0.95f)), false,
                  82.0f * (sc * 0.52f), 1.6f, 0.030f, water_y_bow + 2.5f * sc, z_layer);
        }

        // 2) Churning turbulent foam ribbon & bubbles streaming along the hull waterline to the stern
        if (rng.frand() < 0.85f * (0.30f + 0.70f * storm_int)) {
            float u = rng.frand();
            float hx = lerpf(stern_x, bow_x, u);
            float hy = lerpf(stern_y, bow_y, u) + rng.range(0.4f, 2.2f) * sc;
            spawn(hx, hy, -dir * rng.range(10.0f, 26.0f) + wind_vx * 0.25f, rng.range(-3.0f, 2.0f),
                  rng.range(0.35f, 0.85f), rng.range(0.8f, 1.8f) * (sc * 0.52f),
                  lerp_col(tint, white, 0.65f), false, 4.0f, 3.2f, 0.025f, -1.0f, z_layer);
        }

        // 3) Explosive Bow-Slam Whitewater Sheet when the bow plunges hard into an oncoming wave!
        float immersion = bow_y - (water_y_bow - 4.8f * sc);
        if (bow_vy > 4.2f * sc && immersion > 0.0f) {
            float slam_strength = clampf((bow_vy / (14.0f * sc)) * (0.5f + 0.5f * storm_int), 0.35f, 1.45f);
            int burst_n = std::max(3, int(std::round(11.0f * slam_strength)));
            float pwr   = (34.0f + 44.0f * slam_strength) * (sc * 0.55f);
            for (int i = 0; i < burst_n; ++i) {
                float fan = rng.range(-1.15f, 0.65f);
                float vx  = dir * fan * pwr * 0.78f + wind_vx * 0.45f;
                float vy_p = -rng.range(0.55f, 1.38f) * pwr;
                bool is_mist = (i % 4 == 0);
                spawn(bow_x + rng.range(-3.5f, 2.5f) * sc, std::min(bow_y, water_y_bow + 1.0f * sc),
                      vx, vy_p * (is_mist ? 0.7f : 1.0f),
                      is_mist ? rng.range(0.65f, 1.30f) : rng.range(0.45f, 1.00f),
                      (is_mist ? rng.range(1.6f, 2.9f) : rng.range(0.9f, 1.95f)) * (sc * 0.55f),
                      lerp_col(tint, white, rng.range(0.50f, 1.0f)),
                      false, (is_mist ? 22.0f : 88.0f) * (sc * 0.52f),
                      is_mist ? 3.1f : 1.15f, is_mist ? 0.008f : 0.034f,
                      is_mist ? -1.0f : (water_y_bow + 3.0f * sc), z_layer);
            }
        }
    }

    // Step physics once per frame
    void update(float dt) {
        size_t w = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            Particle& p = ps[i];
            p.life -= dt;
            if (p.life <= 0.0f) continue;

            if (p.drag > 0.0f) {
                float d = std::exp(-p.drag * dt);
                p.vx *= d;
                p.vy *= d;
            }
            p.vy += p.gravity * dt;
            p.x  += p.vx * dt;
            p.y  += p.vy * dt;

            if (p.water_y > 0.0f && p.vy > 0.0f && p.y >= p.water_y) {
                p.y = p.water_y;
                p.vy = -p.vy * 0.16f;
                p.vx *= 0.55f;
                p.gravity *= 0.15f;
                p.drag = std::max(p.drag, 4.5f);
                p.life = std::min(p.life, 0.22f);
                p.size *= 1.25f;
            }
            ps[w++] = p;
        }
        ps.resize(w);
    }

    // Render only particles assigned to a specific depth plane (0..3)
    void draw_layer(Canvas& cv, int target_layer) const {
        for (const Particle& p : ps) {
            if (p.z_layer != target_layer) continue;
            float f = clampf(p.life / std::max(0.001f, p.max_life), 0.0f, 1.0f);
            float alpha = f * (p.additive ? 0.88f : 0.82f);
            float rad = p.size * (0.45f + 0.55f * f);

            float spd = std::hypot(p.vx, p.vy);
            float tail = spd * p.stretch;
            if (tail > 0.85f && spd > 1e-3f) {
                float dx = (p.vx / spd) * std::min(tail, 9.0f);
                float dy = (p.vy / spd) * std::min(tail, 9.0f);
                cv.draw_thick_line(p.x - dx, p.y - dy, p.x, p.y,
                                   std::max(0.55f, std::min(rad * 1.25f, p.stretch > 0.0f ? 1.65f : 3.2f)),
                                   p.col, alpha, p.additive);
            } else if (rad <= 1.0f) {
                if (p.additive) cv.add_px(int(p.x), int(p.y), p.col, alpha);
                else cv.blend_px(int(p.x), int(p.y), p.col, alpha);
            } else if (!p.additive && p.stretch > 0.0f) {
                // Keep slow liquid/ink droplets fine & crisp rather than fat snowball polka dots!
                cv.fill_circle(p.x, p.y, std::min(rad, 1.28f), p.col, alpha * 0.86f, false);
            } else if (!p.additive && p.stretch == 0.0f && rad > 1.35f) {
                // Soft feathered radial smoke/soot puffs (zero crisp grey polka-dot circles!)
                cv.soft_circle(p.x, p.y, rad * 1.15f, p.col, alpha * 0.58f);
            } else {
                cv.fill_circle(p.x, p.y, rad, p.col, alpha, p.additive);
            }
        }
    }
};

// Quintic C2 easing for cinema-grade camera dollies (zero acceleration pops!)
static inline float smoothstep5(float edge0, float edge1, float x) {
    float t = clampf((x - edge0) / std::max(1e-6f, edge1 - edge0), 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// Analytical Nyquist-band-limited perspective ocean plane sampler.
// Maps screen (x, y) onto a true flat 3D water plane beneath `hor` with exact
// per-pixel sampling derivatives so high-frequency octaves fade smoothly before
// reaching the 0.50 cells/px Nyquist limit (ZERO horizon moire or zoom crawling!).
struct OceanPlaneRow { // everything that is constant along one screen row
    float z_pl;      // perspective world depth Z (decreases toward foreground)
    float dz_dy_px;  // sampling derivatives
    float dx_dx_px;
    float aa_rip;    // band-limit visibility weights
    float aa_glt;
    float aa_fine;
};
struct OceanPlaneSample {
    float n_rip;     // primary horizontal wave facet [0..1]
    float n_glt;     // secondary perspective glint octave [0..1]
    float n_fine;    // close-range crisp capillary ripple [0..1]
    float wx_pl;     // perspective world X
};

// Three perspective-stretched anisotropic ripple octaves (wide horizontally, compressed vertically)
static constexpr float RIP_FX[3] = {0.36f, 0.78f, 1.55f}, RIP_FY[3] = {4.2f, 8.8f, 16.5f};

static inline OceanPlaneRow ocean_plane_row(float y_px, float hor, float sc, float k_pl, float y0_pl) {
    const float inv_sc   = 1.0f / std::max(0.35f, sc);
    const float dy_sc    = std::max(0.0f, (y_px - hor) * inv_sc);
    const float denom    = dy_sc + y0_pl;
    const float z_pl     = k_pl / denom;
    const float dz_dy_px = (k_pl / (denom * denom)) * inv_sc;
    const float dx_dx_px = z_pl * 0.16f * inv_sc;
    // Analytic Nyquist attenuation: smoothly low-pass toward 0.5 mean well before 0.50 cells/px!
    auto aa = [&](int k) { return 1.0f - smoothstep(0.18f, 0.40f, std::max(RIP_FX[k] * dx_dx_px, RIP_FY[k] * dz_dy_px)); };
    return {z_pl, dz_dy_px, dx_dx_px, aa(0), aa(1), aa(2)};
}

static inline OceanPlaneSample sample_ocean_plane(
    const OceanPlaneRow& row, float x_px, int W, float sc,
    float wx_drift, float wz_drift, float slope_x_tilt, float phase_off)
{
    const float inv_sc = 1.0f / std::max(0.35f, sc);
    // Gentle optical slope tilt on wave faces (only ~0.4-0.8 world units, never wallpaper shear!)
    const float wx_pl = ((x_px - float(W) * 0.5f) * inv_sc) * (row.z_pl * 0.16f) + wx_drift + slope_x_tilt * 0.45f;
    const float wz_pl = row.z_pl + wz_drift - slope_x_tilt * 0.05f;

    // Unified drift direction (all octaves travel smoothly with wind, zero opposing-phase shimmer!)
    float n0 = (row.aa_rip > 0.005f)
        ? lerpf(0.5f, vnoise2(wx_pl * RIP_FX[0] + phase_off * 5.3f, wz_pl * RIP_FY[0] + phase_off * 1.7f), row.aa_rip)
        : 0.5f;
    float n1 = (row.aa_glt > 0.005f)
        ? lerpf(0.5f, vnoise2(wx_pl * RIP_FX[1] + wz_drift * 0.18f + 13.7f + phase_off * 8.9f,
                              wz_pl * RIP_FY[1] + phase_off * 3.1f), row.aa_glt)
        : 0.5f;
    float n2 = (row.aa_fine > 0.005f)
        ? lerpf(0.5f, vnoise2(wx_pl * RIP_FX[2] + 27.1f + phase_off * 2.3f,
                              wz_pl * RIP_FY[2] - 11.4f), row.aa_fine)
        : 0.5f;
    return {n0, n1, n2, wx_pl};
}

// Band-limited 2-octave FBM for world-water foam lace (never sparkles near the horizon)
struct FoamLaceRow {
    float base_fx, base_fz, seed_off, aa0, aa1;
    FoamLaceRow(const OceanPlaneRow& row, float fx, float fz, float seed) : base_fx(fx), base_fz(fz), seed_off(seed) {
        float f0 = std::max(base_fx * row.dx_dx_px, base_fz * row.dz_dy_px);
        aa0 = 1.0f - smoothstep(0.20f, 0.44f, f0);
        aa1 = 1.0f - smoothstep(0.20f, 0.44f, f0 * 2.02f);
    }
    float at(float wx, float wz) const {
        float x0 = wx * base_fx + seed_off;
        float y0 = wz * base_fz + seed_off * 0.61f;
        float v0 = (aa0 > 0.005f) ? lerpf(0.5f, vnoise2(x0, y0), aa0) : 0.5f;
        if (aa1 <= 0.005f) return v0;
        float x1 = 1.62f * x0 - 1.21f * y0 + 17.3f;
        float y1 = 1.21f * x0 + 1.62f * y0 + 31.7f;
        float v1 = lerpf(0.5f, vnoise2(x1, y1), aa1);
        return 0.64f * v0 + 0.36f * v1;
    }
};

// Coherent unidirectional forward-leaning Gerstner-like swell train!
// All components propagate LEFT (+scroll) following deep-water dispersion speeds
// (shorter harmonics travel slightly slower, ZERO counter-propagating standing waves!).
static float storm_swell_scroll(float x_px, float sc, float scroll, float base_y, float amp,
                                float phase_off, float chop = 1.0f) {
    const float u  = x_px / std::max(sc, 0.25f);
    const float ck = clampf(chop, 0.0f, 1.25f);

    // Primary oceanic swell (broad flat troughs, sharp crests leaning forward/LEFT)
    const float p1 = (u + scroll) * 0.056f + phase_off;
    // Secondary & wind harmonics locked close to primary phase speed (unidirectional wave train,
    // minimal beat-envelope bobbing so eyes smoothly track each swell across the frame!)
    const float p2 = (u + scroll * 0.88f) * 0.102f + phase_off * 1.63f + 1.35f;
    const float p3 = (u + scroll * 0.82f) * 0.158f + phase_off * 2.41f + 0.68f;

    // -cos(p) peaks upward (min y) at p=0; -k_sharp*cos(2p) sharpens crest & widens trough;
    // +k_lean*sin(2p) steepens the LEFT plunging front face relative to the trailing back slope!
    const float sharp1 = 0.21f * (0.35f + 0.65f * ck);
    const float lean1  = 0.13f * ck;
    const float w1 = -std::cos(p1) - sharp1 * std::cos(2.0f * p1) + lean1 * std::sin(2.0f * p1);

    const float sharp2 = 0.14f * ck;
    const float w2 = (-std::cos(p2) - sharp2 * std::cos(2.0f * p2) + 0.07f * ck * std::sin(2.0f * p2))
                     * (0.19f + 0.13f * ck);

    const float w3 = -std::cos(p3) * (0.03f + 0.06f * ck);

    // Slow co-moving wave-group envelope keeps individual crests intact across the whole screen
    const float grp = 0.80f + 0.24f * std::sin((u + scroll * 0.88f) * 0.021f + phase_off * 2.7f);
    return base_y + (w1 * grp + w2 + w3) * amp;
}

[[maybe_unused]] static float storm_swell(float x_px, float sc, float t, float base_y, float amp,
                                          float spd, float phase_off, float chop = 1.0f) {
    return storm_swell_scroll(x_px, sc, t * spd, base_y, amp, phase_off, chop);
}

// Volumetric Ocean Wave Layer Renderer (Un-Warped World-Plane Texture + Coherent Traveling Crests):
// - Surface ripples & foam lace sit on the FIXED perspective world-water plane (ZERO rubber-sheet paste!)
// - Breaking wave packets co-move with the crests instead of pinning to static screen X
// - Full analytic Nyquist band-limiting prevents horizon sparkle & moire at every zoom level
struct WaveLayer {
    Color deep_col;        // abyssal trough color
    Color body_col;        // mid-water body color
    Color sss_col;         // subsurface scattering turquoise crest glow
    Color foam_col;        // breaking whitewater & foam streamer color
    Color sky_spec_col;    // sky / lightning / sunset reflection tint
    float sky_spec_amt;    // specular reflection intensity
    float foam_intensity;  // 0..1 overall whitecap & foam trail coverage
    float sss_intensity;   // 0..1 subsurface crest translucency
    float layer_alpha;     // layer opacity
    float spindrift_rate;  // >0 spawns wind-sheared spray droplets off sharp breaking crests
    float wind_vx;         // horizontal storm wind velocity for spindrift spray
    int   particle_layer = 2; // z_layer assigned to spawned spindrift droplets

    float base_y, amp, phase_off, chop, scroll, y_shake;
    std::vector<float> top;   // water surface height in each column

    void place(int W, float sc, float scroll_, float base_y_, float amp_, float phase_off_, float chop_, float y_shake_) {
        scroll = scroll_; base_y = base_y_; amp = amp_; phase_off = phase_off_; chop = chop_; y_shake = y_shake_;
        top.resize(W);
        for (int x = 0; x < W; ++x) top[x] = storm_swell_scroll(float(x), sc, scroll, base_y, amp, phase_off, chop) + y_shake;
    }
};

// For each column, the first row that an opaque layer drawn later paints over; water below it is never seen.
struct HiddenBelow {
    std::vector<int> row;
    HiddenBelow(int W, int H) : row(W, H) {}
    void add(const WaveLayer& l) {
        if (l.layer_alpha < 0.995f) return;
        for (size_t x = 0; x < row.size(); ++x) row[x] = std::min(row[x], std::max(0, int(std::floor(l.top[x])) + 1));
    }
    int deepest() const { return *std::max_element(row.begin(), row.end()); }
};

static void draw_ocean_wave_layer(Canvas& cv, ParticleSystem& ps, Rng& rng, float sc, float t,
                                  const WaveLayer& st, const HiddenBelow& hidden,
                                  const std::function<Color(int, float)>& extra_light_fn = nullptr) {
    const int W = cv.W, H = cv.H;
    if (st.layer_alpha <= 0.005f || W <= 0 || H <= 0) return;

    const float base_y = st.base_y, amp = st.amp, scroll = st.scroll, phase_off = st.phase_off, y_shake = st.y_shake;
    const std::vector<float>& wy_f = st.top;
    const float chop_k = clampf(st.chop, 0.0f, 1.3f);
    const float inv_sc = 1.0f / std::max(0.35f, sc);
    // Fixed world-water plane reference above the wave trough (independent of local crest wy_f[x]!)
    // This breaks the "paste contorting to follow the silhouette" artifact completely.
    const float y_plane_ref = base_y + y_shake - amp * 2.15f - 10.0f * sc;
    // Slow wind-induced surface drift (orbital drift << phase velocity `scroll`!)
    const float wx_surface_drift = scroll * 0.055f;
    const float wz_surface_drift = -t * (0.055f + 0.030f * chop_k);

    // Per column: wave profile, slope, sharp crest factor, co-moving breaking packet and the lighting they imply
    struct Column {
        int   y0, y1;        // rows drawn: y0 <= y < y1
        float yf, slope, crest, crest_w, tilt_dark, tilt_lit, tilt_spec, curl, sss, rim;
        float active, front_w, wake_h, wake_on, ambient, edge_a;
        Color light;
    };
    std::vector<Column> cols(W);
    const float inv_amp = 1.0f / std::max(1.0f, amp * 1.15f);
    const float chop_sp = smoothstep(0.32f, 0.85f, chop_k);
    int y_first = H, y_last = 0;
    for (int x = 0; x < W; ++x) {
        const float yf = wy_f[x];
        const int wy = int(std::floor(yf));
        Column& c = cols[x];
        c.y0 = std::max(0, wy);
        c.y1 = std::min(H, hidden.row[x]);
        if (wy >= H) { c.y1 = 0; continue; }

        float l4 = wy_f[std::max(0, x - 4)];
        float r4 = wy_f[std::min(W - 1, x + 4)];
        float l2 = wy_f[std::max(0, x - 2)];
        float r2 = wy_f[std::min(W - 1, x + 2)];
        const float sl = (r4 - l4) * 0.125f;
        float curv = (l2 + r2 - 2.0f * yf);
        float elev = clampf((base_y + y_shake - yf) * inv_amp, -1.0f, 1.5f);
        float ux = float(x) * inv_sc;
        // Co-moving wave-group breaking packet: travels WITH the crest (`scroll * 0.94f`) and evolves slowly!
        // Fixes the standing-wave illusion where peaks always broke at fixed screen X columns.
        float comove_p = vnoise2((ux + scroll * 0.94f) * 0.036f + phase_off * 4.7f,
                                 t * 0.22f + phase_off * 2.1f);
        const float bl = smoothstep(0.28f, 0.72f, comove_p);
        // Steep left-facing plunging front (sl < 0) breaks taller than smooth trailing back
        float steep_boost = clampf(-sl * 0.42f, -0.10f, 0.36f);
        float raw_peak = elev * 0.66f + curv * 0.85f * inv_sc + steep_boost;
        const float cr = clampf(raw_peak * (0.68f + 0.56f * bl), 0.0f, 1.45f);

        // Crisp intermittent ballistic crest splashes thrown off breaking left-plunging peaks
        if (st.spindrift_rate > 0.0f && cr > 0.62f && sl < 0.05f && bl > 0.48f && wy > 2 && wy < H - 4) {
            float gust_pulse = vnoise2((ux + scroll * 0.88f) * 0.16f + phase_off * 4.1f, t * 2.6f + phase_off * 1.9f);
            if (gust_pulse > 0.62f && rng.frand() < st.spindrift_rate * (cr - 0.56f) * 0.28f) {
                int burst = 1 + (rng.frand() < 0.45f ? 1 : 0) + (rng.frand() < 0.20f ? 1 : 0);
                for (int bi = 0; bi < burst; ++bi) {
                    float spd = (28.0f + 32.0f * cr) * (sc * 0.55f);
                    ps.spawn(float(x) + rng.range(-1.4f, 1.4f) * sc, yf + 0.4f,
                             st.wind_vx * rng.range(0.25f, 0.70f) - rng.range(6.0f, 22.0f),
                             -rng.range(0.58f, 1.25f) * spd,
                             rng.range(0.20f, 0.44f), rng.range(0.55f, 1.15f) * (sc * 0.52f),
                             st.foam_col, false, 168.0f * (sc * 0.52f), 0.58f, 0.020f,
                             yf + 7.5f * sc, st.particle_layer);
                }
            }
        }

        // Macro face lighting driven by the 3D wave normal (-sl, -0.4, 1) facing storm-sky top-left
        const float face_tilt = clampf(0.46f - sl * 0.62f, 0.05f, 1.22f);
        c.yf = yf;
        c.slope = sl;
        c.crest = cr;
        c.crest_w = clampf(cr, 0.0f, 1.2f);
        c.tilt_dark = (1.0f - face_tilt) * 0.38f;
        c.tilt_lit = 0.48f + 0.92f * face_tilt;
        c.tilt_spec = clampf(0.38f + 0.68f * face_tilt, 0.08f, 1.25f);
        c.curl = 0.88f + 0.22f * face_tilt;
        c.sss = (cr > 0.14f) ? smoothstep(0.14f, 0.88f, cr) : 0.0f;
        c.rim = clampf(0.45f + 0.65f * cr, 0.0f, 1.0f);
        c.active = clampf(cr * (0.64f + 0.58f * bl), 0.0f, 1.45f);
        c.front_w = clampf(0.90f - sl * 0.62f, 0.42f, 1.24f);
        c.wake_h = std::max(0.30f, (1.8f + c.active * c.active * 6.0f) * st.foam_intensity);
        c.wake_on = smoothstep(0.18f, 0.62f, c.active);
        c.ambient = 0.45f + 0.55f * bl;
        c.edge_a = (wy >= 0) ? clampf(1.0f - (yf - float(wy)), 0.20f, 1.0f) : 1.0f;
        c.light = extra_light_fn ? extra_light_fn(x, cr) : Color{0.0f, 0.0f, 0.0f};
        y_first = std::min(y_first, c.y0);
        y_last = std::max(y_last, c.y1);
    }

    parallel_for(y_first, y_last, [&](int y) {
        // World-anchored screen depth (independent of local crest yf!) so shading doesn't slide vertically
        const float world_depth = clampf((float(y) - (base_y + y_shake - amp)) / std::max(1.0f, float(H - (base_y + y_shake - amp))), 0.0f, 1.0f);
        const float trough_occ  = std::pow(std::max(0.0f, world_depth), 0.82f);
        const float ambient_row = (0.04f + 0.09f * chop_sp) * (1.0f - world_depth * 0.55f);
        // The texture lies on the FIXED flat perspective world-water plane;
        // only a gentle normal-tilt offset (the slope) couples the surface to the wave geometry.
        const OceanPlaneRow plane = ocean_plane_row(float(y), y_plane_ref, sc, 52.0f, 14.0f);
        const FoamLaceRow lace(plane, 1.05f, 3.85f, phase_off * 11.3f + 3.7f);

        for (int x = 0; x < W; ++x) {
            const Column& c = cols[x];
            if (y < c.y0 || y >= c.y1) continue;
            const float dy_sc = std::max(0.0f, (float(y) - c.yf) * inv_sc);

            // 1) Sample water facets
            const OceanPlaneSample wp = sample_ocean_plane(plane, float(x), W, sc, wx_surface_drift, wz_surface_drift, c.slope, phase_off);
            const float n_rip = wp.n_rip, n_glt = wp.n_glt, n_fine = wp.n_fine;

            // 2) High-contrast 3D Wave Slope + Deep World-Water Trough Shading
            float micro_lit  = clampf((n_rip - 0.5f) * 0.54f + (n_glt - 0.5f) * 0.30f, -0.36f, 0.40f);
            // Upper traveling shoulder catches sky light while deep trough drops rich & dark
            float shoulder   = (c.crest_w > 0.0f) ? 0.34f * std::exp(-dy_sc * 0.42f) * c.crest_w : 0.0f;
            float crest_lit  = clampf(c.tilt_lit + shoulder, 0.18f, 1.72f);
            Color col = lerp_col(st.body_col, st.deep_col, clampf(trough_occ * 0.78f + c.tilt_dark, 0.0f, 1.0f));
            col = col * clampf(crest_lit + micro_lit * 0.65f, 0.16f, 1.65f);

            // 3) Crisp Backlit Subsurface Scattering glowing through the plunging upper swell shoulder
            if (st.sss_intensity > 0.01f && dy_sc < 5.4f && c.crest > 0.14f) {
                float facet    = smoothstep(0.32f, 0.78f, n_rip * 0.55f + n_glt * 0.45f);
                float sss_thin = std::exp(-dy_sc * 0.58f) * c.sss;
                col = col + st.sss_col * (sss_thin * st.sss_intensity * (0.78f + 0.72f * facet));
            }

            // 4) Crisp Band-Limited Specular Glints (calm swells stay silky-smooth, storm swells glint cleanly)
            float wet_band  = smoothstep(0.42f, 0.82f, n_rip * 0.52f + n_glt * 0.48f);
            float spark     = 0.0f;
            if (plane.aa_glt > 0.0f)
                spark = std::pow(clampf(n_glt * 0.68f + n_fine * 0.42f, 0.0f, 1.0f), 4.2f) * plane.aa_glt * (0.14f + 0.86f * chop_sp);
            float spec_tot  = (0.18f * wet_band + 0.92f * spark + 0.22f * wet_band * (1.0f - world_depth))
                            * c.tilt_spec
                            * (1.0f - world_depth * 0.52f);
            col = col + st.sky_spec_col * (st.sky_spec_amt * (0.20f + 1.85f * spec_tot));
            col = col + c.light * ((1.0f - world_depth * 0.54f) * (0.46f + 0.82f * wet_band));

            // Crisp sky/moonlight wet silhouette rim tracing every rolling wave crest
            if (dy_sc < 1.35f) {
                float rim_edge = (1.0f - dy_sc / 1.35f) * c.rim;
                col = col + st.sky_spec_col * (rim_edge * (0.30f + st.sky_spec_amt * 0.78f));
            }

            // 5) World-Anchored Breaking Foam Lace + Crisp Tumbling Whitecap Lip!
            //    The lacy web lives in FIXED world-plane coordinates (wx_pl, z_pl) — zero paste warp!
            //    Strong whitecaps along the active plunging shoulder anchor eye-tracking to crest motion.
            if (st.foam_intensity > 0.01f) {
                float lace_fbm = lace.at(wp.wx_pl, plane.z_pl);
                float lace_v   = 1.0f - std::fabs(lace_fbm * 2.0f - 1.0f);

                // Pronounced churning whitecap lip right along active crests (clean visual anchor!)
                float lip_h = (1.15f + 1.55f * lace_fbm) * clampf(c.active * 1.15f, 0.0f, 1.35f);
                float lip = (dy_sc < lip_h && c.active > 0.18f)
                    ? smoothstep(0.20f, 0.62f, c.active + (lace_fbm - 0.5f) * 0.34f)
                      * c.front_w * smoothstep(0.0f, 1.0f, 1.0f - dy_sc / std::max(0.22f, lip_h))
                    : 0.0f;
                if (dy_sc >= lip_h && dy_sc < lip_h + 1.35f && c.active > 0.40f) {
                    col = col * 0.60f; // crisp overhang shadow beneath the curling whitecap
                }

                // Trailing frothy web strongest immediately beneath the moving crest (subdued ambient lace
                // on the open face so stationary surface veins never compete with traveling crests!)
                float crest_wake = clampf(1.0f - dy_sc / c.wake_h, 0.0f, 1.0f);
                float wake_mask  = crest_wake * (0.50f + 0.50f * crest_wake) * c.wake_on;
                float ambient_w  = ambient_row * c.ambient;
                float lace_th    = clampf(0.70f - (wake_mask * 0.30f + ambient_w * 0.08f), 0.36f, 0.80f);
                float lace_mask  = smoothstep(lace_th, 0.88f, lace_v * (0.82f + 0.30f * n_fine));
                float streaks    = lace_mask * clampf(wake_mask * 0.96f + ambient_w * 0.38f, 0.0f, 1.0f);

                float foam_a = clampf((lip * 1.10f + streaks * 0.82f) * st.foam_intensity, 0.0f, 0.97f);
                if (foam_a > 0.01f) {
                    float curl_lit = clampf(c.curl - 0.10f * clampf(dy_sc - 1.1f, 0.0f, 1.0f), 0.68f, 1.10f);
                    Color f_col = st.foam_col * curl_lit + c.light * 0.36f;
                    col = lerp_col(col, f_col, foam_a);
                }
            }

            float px_a = st.layer_alpha * ((y == c.y0) ? c.edge_a : 1.0f);
            if (px_a >= 0.995f) cv.set_px(x, y, col);
            else                cv.blend_px(x, y, col, px_a);
        }
    });
}

// Reusable damped spring-damper buoyancy simulator for heavy wooden galleons
struct ShipBuoyancy {
    bool  init = false;
    float y = 0.0f, vy = 0.0f;
    float pitch = 0.0f, vpitch = 0.0f;
    float surge_x = 0.0f, vx = 0.0f;

    void kick(float imp_vx, float imp_vy, float imp_vpitch) {
        vx += imp_vx;
        vy += imp_vy;
        vpitch += imp_vpitch;
    }

    void update_scroll(float base_x, float sc, float ship_sc, float dir,
                       float scroll, float dt,
                       float wave_base_y, float wave_amp, float phase_off,
                       float draft_offset_sc = 2.0f,
                       float k_y = 11.0f, float c_y = 4.4f,
                       float k_p = 8.5f,  float c_p = 3.4f,
                       float pitch_scale = 0.95f, float max_pitch = 0.26f,
                       float surge_gain = 14.0f, float chop = 1.0f,
                       float* out_wy_bow = nullptr) {
        float x_nom = base_x + surge_x * sc;
        float half_len = 23.5f * ship_sc;
        float wy_l = storm_swell_scroll(x_nom - half_len, sc, scroll, wave_base_y, wave_amp, phase_off, chop);
        float wy_m = storm_swell_scroll(x_nom,            sc, scroll, wave_base_y, wave_amp, phase_off, chop);
        float wy_r = storm_swell_scroll(x_nom + half_len, sc, scroll, wave_base_y, wave_amp, phase_off, chop);
        if (out_wy_bow) *out_wy_bow = (dir >= 0.0f) ? wy_r : wy_l;

        float target_y     = (0.28f * wy_l + 0.44f * wy_m + 0.28f * wy_r) - draft_offset_sc * sc;
        float target_pitch = clampf(std::atan2(wy_r - wy_l, 2.0f * half_len) * pitch_scale, -max_pitch, max_pitch);

        if (!init) {
            init = true;
            y = target_y; vy = 0.0f;
            pitch = target_pitch; vpitch = 0.0f;
            surge_x = 0.0f; vx = 0.0f;
            return;
        }
        int steps = std::max(1, int(std::ceil(dt / 0.01f)));
        float sdt = dt / float(steps);
        for (int st = 0; st < steps; ++st) {
            float ay = (target_y - y) * k_y - vy * c_y;
            vy += ay * sdt;
            y  += vy * sdt;

            float ap = (target_pitch - pitch) * k_p - vpitch * c_p;
            vpitch += ap * sdt;
            pitch  += vpitch * sdt;

            float target_surge = clampf(pitch * surge_gain, -5.0f, 5.0f);
            float ax = (target_surge - surge_x) * 4.5f - vx * 3.2f;
            vx      += ax * sdt;
            surge_x += vx * sdt;
        }
    }

    void update(float base_x, float sc, float ship_sc, float dir,
                float t, float dt,
                float wave_base_y, float wave_amp, float wave_spd, float phase_off,
                float draft_offset_sc = 2.0f,
                float k_y = 11.0f, float c_y = 4.4f,
                float k_p = 8.5f,  float c_p = 3.4f,
                float pitch_scale = 0.95f, float max_pitch = 0.26f,
                float surge_gain = 14.0f, float chop = 1.0f,
                float* out_wy_bow = nullptr) {
        update_scroll(base_x, sc, ship_sc, dir, t * wave_spd, dt,
                      wave_base_y, wave_amp, phase_off,
                      draft_offset_sc, k_y, c_y, k_p, c_p,
                      pitch_scale, max_pitch, surge_gain, chop, out_wy_bow);
    }
};

// Draw Lightning Bolt
static void draw_lightning(Canvas& cv, float x0, float y0, float x1, float y1, uint32_t seed, float intensity, int depth = 0) {
    if (intensity <= 0.05f || depth > 2) return;
    Rng rng(seed);
    int segs = depth == 0 ? 12 : 6;
    float px = x0, py = y0;
    for (int i = 1; i <= segs; ++i) {
        float frac = float(i) / segs;
        float nx = lerpf(x0, x1, frac) + (i < segs ? rng.range(-12.0f, 12.0f) / (depth + 1) : 0.0f);
        float ny = lerpf(y0, y1, frac) + (i < segs ? rng.range(-3.0f, 3.0f) : 0.0f);
        cv.draw_thick_line(px, py, nx, ny, depth == 0 ? 3.4f : 1.8f, {0.35f, 0.65f, 1.0f}, intensity * 0.45f, true);
        cv.draw_thick_line(px, py, nx, ny, depth == 0 ? 1.3f : 0.8f, {0.92f, 0.97f, 1.0f}, intensity * 0.95f, true);
        if (depth < 2 && i > 1 && i < segs - 1 && rng.frand() < 0.36f) {
            float bx = nx + rng.range(-22.0f, 22.0f);
            float by = ny + rng.range(10.0f, 28.0f);
            draw_lightning(cv, nx, ny, bx, by, seed * 31u + uint32_t(i * 97), intensity * 0.62f, depth + 1);
        }
        px = nx; py = ny;
    }
}

// Draw High-Detail Pirate Galleon (Black Pearl or Flying Dutchman or Silhouette)
enum ShipStyle { SHIP_PEARL, SHIP_DUTCHMAN, SHIP_SILHOUETTE };

static void draw_galleon(Canvas& cv, float cx, float cy, float sc, float pitch, float dir,
                         ShipStyle style, float t, float lightning_boost = 0.0f, float detail_blend = 1.0f) {
    float cs = std::cos(pitch), sn = std::sin(pitch);
    auto xf = [&](float lx, float ly) -> std::pair<float,float> {
        float rx = lx * dir * sc;
        float ry = ly * sc;
        return {cx + rx * cs - ry * sn, cy + rx * sn + ry * cs};
    };

    Color hull_dark, hull_mid, trim_col, sail_col, sail_hi, lantern_col;
    if (style == SHIP_PEARL) {
        Color p_hd = {0.07f + lightning_boost*0.18f, 0.06f + lightning_boost*0.20f, 0.08f + lightning_boost*0.24f};
        Color p_hm = {0.15f + lightning_boost*0.22f, 0.12f + lightning_boost*0.22f, 0.14f + lightning_boost*0.28f};
        Color p_tr = {0.72f, 0.54f, 0.18f};
        Color p_sc = {0.11f + lightning_boost*0.25f, 0.11f + lightning_boost*0.28f, 0.15f + lightning_boost*0.35f};
        Color p_sh = {0.22f + lightning_boost*0.35f, 0.23f + lightning_boost*0.38f, 0.30f + lightning_boost*0.45f};
        Color p_ln = {1.0f, 0.72f, 0.22f};
        float db = clampf(detail_blend, 0.0f, 1.0f);
        hull_dark   = lerp_col({0.05f + lightning_boost*0.10f, 0.03f + lightning_boost*0.11f, 0.07f + lightning_boost*0.14f}, p_hd, db);
        hull_mid    = lerp_col({0.09f + lightning_boost*0.12f, 0.05f + lightning_boost*0.13f, 0.10f + lightning_boost*0.16f}, p_hm, db);
        trim_col    = lerp_col({0.35f, 0.22f, 0.12f}, p_tr, db);
        sail_col    = lerp_col({0.06f + lightning_boost*0.14f, 0.04f + lightning_boost*0.15f, 0.09f + lightning_boost*0.18f}, p_sc, db);
        sail_hi     = lerp_col({0.18f + lightning_boost*0.20f, 0.10f + lightning_boost*0.22f, 0.14f + lightning_boost*0.26f}, p_sh, db);
        lantern_col = lerp_col({1.0f, 0.80f, 0.35f}, p_ln, db);
    } else if (style == SHIP_DUTCHMAN) {
        hull_dark   = {0.06f + lightning_boost*0.15f, 0.12f + lightning_boost*0.22f, 0.11f + lightning_boost*0.20f};
        hull_mid    = {0.11f + lightning_boost*0.18f, 0.22f + lightning_boost*0.25f, 0.19f + lightning_boost*0.22f};
        trim_col    = {0.25f, 0.78f, 0.62f};
        sail_col    = {0.10f + lightning_boost*0.20f, 0.20f + lightning_boost*0.28f, 0.18f + lightning_boost*0.25f};
        sail_hi     = {0.20f + lightning_boost*0.30f, 0.38f + lightning_boost*0.38f, 0.34f + lightning_boost*0.32f};
        lantern_col = {0.22f, 1.0f, 0.75f};
    } else { // Silhouette
        hull_dark   = {0.05f, 0.03f, 0.07f};
        hull_mid    = {0.09f, 0.05f, 0.10f};
        trim_col    = {0.35f, 0.22f, 0.12f};
        sail_col    = {0.06f, 0.04f, 0.09f};
        sail_hi     = {0.18f, 0.10f, 0.14f};
        lantern_col = {1.0f, 0.80f, 0.35f};
    }

    // Rigging shrouds (background)
    float mast_x[3] = {-13.0f, 0.0f, 12.5f};
    float mast_h[3] = {29.0f, 38.0f, 26.0f};
    for (int m = 0; m < 3; ++m) {
        auto top = xf(mast_x[m], -mast_h[m]);
        auto b1  = xf(mast_x[m] - 5.0f, -4.0f);
        auto b2  = xf(mast_x[m] + 5.0f, -4.0f);
        cv.draw_thick_line(top.first, top.second, b1.first, b1.second, 0.7f, hull_mid, 0.65f);
        cv.draw_thick_line(top.first, top.second, b2.first, b2.second, 0.7f, hull_mid, 0.65f);
    }
    // Stays between masts & bowsprit
    {
        auto btip = xf(33.0f, -15.0f);
        auto m0 = xf(mast_x[2], -mast_h[2]);
        auto m1 = xf(mast_x[1], -mast_h[1]);
        auto m2 = xf(mast_x[0], -mast_h[0]);
        cv.draw_thick_line(btip.first, btip.second, m0.first, m0.second, 0.8f, hull_mid, 0.7f);
        cv.draw_thick_line(m0.first, m0.second, m1.first, m1.second, 0.8f, hull_mid, 0.7f);
        cv.draw_thick_line(m1.first, m1.second, m2.first, m2.second, 0.8f, hull_mid, 0.7f);
    }

    // Jib sails (triangular foresails)
    for (int j = 0; j < 2; ++j) {
        float off = j * 5.0f;
        float bill = std::sin(t * 4.5f + j) * 1.4f;
        std::vector<std::pair<float,float>> jib = {
            xf(13.0f, -24.0f + off*0.6f),
            xf(28.5f - off, -13.0f + off*0.2f),
            xf(20.0f - off*0.6f + bill, -11.0f + off*0.3f)
        };
        cv.fill_poly(jib, sail_col, 0.94f);
    }

    // 3 Masts & Billowing Square Sails
    for (int m = 0; m < 3; ++m) {
        float mx = mast_x[m];
        float mh = mast_h[m];
        auto bot = xf(mx, -3.0f);
        auto top = xf(mx, -mh - 3.0f);
        cv.draw_thick_line(bot.first, bot.second, top.first, top.second, std::max(1.2f, 1.6f * sc), hull_mid, 1.0f);

        // Two tiers of sails per mast
        for (int tier = 0; tier < 2; ++tier) {
            float y_top = (tier == 0) ? (-mh + 2.0f) : (-mh * 0.56f);
            float y_bot = (tier == 0) ? (-mh * 0.58f) : (-9.0f);
            float sw    = (tier == 0) ? (m == 1 ? 6.8f : 5.2f) : (m == 1 ? 9.0f : 7.0f);
            float billow = 3.2f + 1.3f * std::sin(t * 3.8f + m * 1.1f + tier * 0.7f);
            // Curved billowing sail polygon
            std::vector<std::pair<float,float>> poly = {
                xf(mx - sw*0.55f, y_top),
                xf(mx + sw*0.55f, y_top),
                xf(mx + sw*0.68f + billow, (y_top + y_bot) * 0.5f),
                xf(mx + sw*0.55f + billow*0.45f, y_bot),
                xf(mx - sw*0.55f + billow*0.25f, y_bot),
                xf(mx - sw*0.42f + billow*0.65f, (y_top + y_bot) * 0.5f)
            };
            cv.fill_poly(poly, sail_col, 0.96f);
            // Highlight edge on windward curve
            auto h0 = xf(mx + sw*0.55f, y_top);
            auto h1 = xf(mx + sw*0.68f + billow, (y_top + y_bot) * 0.5f);
            auto h2 = xf(mx + sw*0.55f + billow*0.45f, y_bot);
            cv.draw_thick_line(h0.first, h0.second, h1.first, h1.second, 1.1f * sc, sail_hi, 0.85f);
            cv.draw_thick_line(h1.first, h1.second, h2.first, h2.second, 1.1f * sc, sail_hi, 0.85f);

            // Yardarm
            auto yl = xf(mx - sw*0.65f, y_top);
            auto yr = xf(mx + sw*0.65f, y_top);
            cv.draw_thick_line(yl.first, yl.second, yr.first, yr.second, 1.1f * sc, hull_dark, 1.0f);
        }
    }

    // Waving Jolly Roger flag on Mainmast!
    {
        float fx = mast_x[1], fy = -mast_h[1] - 3.0f;
        float w1 = std::sin(t * 7.5f) * 1.4f;
        float w2 = std::sin(t * 7.5f - 1.6f) * 2.0f;
        std::vector<std::pair<float,float>> flag = {
            xf(fx, fy),
            xf(fx - 4.0f, fy + w1*0.6f),
            xf(fx - 8.5f, fy + w2),
            xf(fx - 8.5f, fy + 4.2f + w2),
            xf(fx - 4.0f, fy + 4.2f + w1*0.6f),
            xf(fx, fy + 4.2f)
        };
        cv.fill_poly(flag, style == SHIP_DUTCHMAN ? Color{0.05f,0.18f,0.15f} : Color{0.04f,0.04f,0.06f}, 0.98f);
        // Tiny white skull emblem on flag
        auto sk = xf(fx - 4.2f, fy + 2.1f + w1*0.5f);
        cv.fill_circle(sk.first, sk.second, std::max(0.8f, 1.1f * sc),
                       style == SHIP_DUTCHMAN ? Color{0.4f, 1.0f, 0.8f} : Color{0.92f, 0.92f, 0.95f}, 0.95f);
    }

    // Bowsprit spar
    {
        auto b0 = xf(16.0f, -6.5f);
        auto b1 = xf(33.5f, -15.5f);
        cv.draw_thick_line(b0.first, b0.second, b1.first, b1.second, std::max(1.3f, 1.7f * sc), hull_mid, 1.0f);
    }

    // Hull polygon (stern castle + midship + dramatic swept prow)
    std::vector<std::pair<float,float>> hull = {
        xf(-24.0f, -13.0f), // stern castle top back
        xf(-14.5f, -11.5f), // poop deck drop
        xf(-13.5f,  -7.5f), // waist
        xf( 13.0f,  -7.5f), // forecastle
        xf( 22.5f, -10.5f), // figurehead prow
        xf( 20.0f,  -3.0f), // bow waterline
        xf( 14.5f,   3.5f), // keel front
        xf(-16.5f,   3.5f), // keel rear
        xf(-22.5f,  -2.5f), // stern bottom
    };
    cv.fill_poly(hull, hull_dark, 1.0f);

    // Upper hull plank highlight + Gold / Teal trim stripe
    auto t0 = xf(-23.0f, -9.0f), t1 = xf(-13.5f, -6.2f), t2 = xf(14.5f, -6.2f), t3 = xf(21.2f, -8.8f);
    cv.draw_thick_line(t0.first, t0.second, t1.first, t1.second, std::max(0.9f, 1.1f * sc), trim_col, 0.9f);
    cv.draw_thick_line(t1.first, t1.second, t2.first, t2.second, std::max(0.9f, 1.1f * sc), trim_col, 0.9f);
    cv.draw_thick_line(t2.first, t2.second, t3.first, t3.second, std::max(0.9f, 1.1f * sc), trim_col, 0.9f);

    // Gunports along broadside
    for (int gp = -10; gp <= 10; gp += 4) {
        auto p = xf(float(gp), -2.5f);
        cv.fill_circle(p.first, p.second, std::max(0.7f, 0.85f * sc), {0.02f, 0.02f, 0.03f}, 0.95f);
    }

    // Glowing stern cabin lantern windows + warm halo
    float flick = 0.85f + 0.15f * std::sin(t * 14.0f + cx);
    for (int w = 0; w < 3; ++w) {
        auto lp = xf(-21.5f + w * 2.2f, -9.8f + w * 0.25f);
        cv.fill_circle(lp.first, lp.second, std::max(0.8f, 1.0f * sc), lantern_col * flick, 1.0f);
        cv.glow_circle(lp.first, lp.second, 4.5f * sc, lantern_col, 0.35f * flick);
    }
    // Stern taffrail lantern
    auto sl = xf(-24.8f, -14.5f);
    cv.fill_circle(sl.first, sl.second, std::max(0.9f, 1.1f * sc), lantern_col, 1.0f);
    cv.glow_circle(sl.first, sl.second, 6.5f * sc, lantern_col, 0.45f * flick);
}

// 3D Rotating Enchanted Golden Compass (Act 1)
static void draw_3d_compass(Canvas& cv, float cx, float cy, float R, float t, float alpha) {
    if (alpha <= 0.01f) return;
    float tilt = 0.32f * std::sin(t * 1.1f);
    float yaw  = 0.45f * std::sin(t * 0.85f);
    float ct = std::cos(tilt), st = std::sin(tilt);
    float cyw = std::cos(yaw), syw = std::sin(yaw);

    auto proj = [&](float x, float y, float z) -> std::pair<float,float> {
        float x1 = x * cyw + z * syw;
        float z1 = -x * syw + z * cyw;
        float y2 = y * ct - z1 * st;
        float z2 = y * st + z1 * ct;
        float p = 2.8f / (2.8f + z2 * 0.45f);
        return {cx + x1 * R * p, cy + y2 * R * p};
    };

    // Ambient golden aura
    cv.glow_circle(cx, cy, R * 1.75f, {0.95f, 0.65f, 0.15f}, 0.28f * alpha);

    // Dark obsidian compass face with smooth subpixel-antialiased brass bezel
    float rx_face = R * std::max(0.65f, cyw);
    float ry_face = R * std::max(0.65f, ct);
    float aa = 1.25f / std::max(R, 4.0f);
    int x0 = std::max(0, int(cx - R*1.15f - 2)), x1 = std::min(cv.W-1, int(cx + R*1.15f + 2));
    int y0 = std::max(0, int(cy - R*1.15f - 2)), y1 = std::min(cv.H-1, int(cy + R*1.15f + 2));
    parallel_for(y0, y1 + 1, [&](int y) {
        for (int x = x0; x <= x1; ++x) {
            float dx = (x + 0.5f - cx) / rx_face;
            float dy = (y + 0.5f - cy) / ry_face;
            float d = std::sqrt(dx*dx + dy*dy);
            float outer_cov = 1.0f - smoothstep(1.0f - aa, 1.0f + aa, d);
            if (outer_cov > 0.001f) {
                float bezel_mix = smoothstep(0.85f - aa, 0.85f + aa, d);
                float ang = std::atan2(dy, dx);
                float spec = 0.55f + 0.45f * std::cos(ang + 0.8f - t * 0.7f);
                Color brass = lerp_col({0.48f, 0.32f, 0.08f}, {1.0f, 0.88f, 0.42f}, spec);
                float sheen = std::exp(-((dx + 0.25f)*(dx + 0.25f) + (dy + 0.25f)*(dy + 0.25f)) * 3.5f);
                Color dial = Color{0.05f, 0.07f, 0.12f} + Color{0.25f, 0.35f, 0.45f} * (sheen * 0.5f);
                Color col = lerp_col(dial, brass, bezel_mix);
                float a_px = lerpf(0.92f, 1.0f, bezel_mix) * outer_cov * alpha;
                cv.blend_px(x, y, col, a_px);
            }
        }
    });

    // 3D Outer rotating gimbal ring
    const int SEG = 72;
    for (int i = 0; i < SEG; ++i) {
        float a0 = 2.0f * PI * i / SEG;
        float a1 = 2.0f * PI * (i + 1) / SEG;
        float g_ang = t * 1.4f;
        auto ring_pt = [&](float a) {
            float rx = std::cos(a) * 1.18f;
            float ry = std::sin(a) * 1.18f * std::cos(g_ang);
            float rz = std::sin(a) * 1.18f * std::sin(g_ang);
            return proj(rx, ry, rz);
        };
        auto p0 = ring_pt(a0), p1 = ring_pt(a1);
        float bright = 0.65f + 0.35f * std::sin(a0 + t * 2.0f);
        cv.draw_thick_line(p0.first, p0.second, p1.first, p1.second, 1.5f,
                           Color{1.0f, 0.80f, 0.28f} * bright, alpha * 0.9f, false);
    }

    // 8-point Compass Rose star
    for (int k = 0; k < 8; ++k) {
        float a = k * PI / 4.0f + 0.15f * std::sin(t * 0.5f);
        float len = (k % 2 == 0) ? 0.80f : 0.52f;
        auto p_tip = proj(std::cos(a)*len, std::sin(a)*len, 0.0f);
        auto p_c   = proj(0, 0, 0);
        Color col = (k % 2 == 0) ? Color{0.95f, 0.78f, 0.30f} : Color{0.55f, 0.44f, 0.18f};
        cv.draw_thick_line(p_c.first, p_c.second, p_tip.first, p_tip.second, (k%2==0)?1.8f:1.1f, col, alpha);
    }

    // Enchanted wobbling needle that seeks what your heart desires most!
    float needle_a = (t < 4.5f)
        ? (t * 4.2f + std::sin(t * 7.0f) * 0.8f)
        : (-PI * 0.5f + std::exp(-(t - 4.5f) * 1.4f) * std::sin((t - 4.5f) * 11.0f) * 1.8f);
    auto n_tip  = proj(std::cos(needle_a)*0.76f, std::sin(needle_a)*0.76f, -0.05f);
    auto n_tail = proj(-std::cos(needle_a)*0.55f, -std::sin(needle_a)*0.55f, -0.05f);
    auto n_c    = proj(0, 0, -0.05f);
    cv.draw_thick_line(n_c.first, n_c.second, n_tip.first, n_tip.second, 2.4f, {1.0f, 0.22f, 0.15f}, alpha);
    cv.draw_thick_line(n_c.first, n_c.second, n_tail.first, n_tail.second, 2.0f, {0.82f, 0.86f, 0.92f}, alpha);
    cv.glow_circle(n_tip.first, n_tip.second, 4.5f, {1.0f, 0.55f, 0.15f}, 0.75f * alpha);
    cv.fill_circle(n_c.first, n_c.second, 2.3f, {1.0f, 0.90f, 0.45f}, alpha);
}

// Classic Scary Jolly Roger Skull & Crossbones — Flicker-Free AAA SDF Relief & Forged Cutlasses
static inline float smin_f(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / std::max(k, 1e-4f), 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

static inline float sd_ell_jr(float x, float y, float rx, float ry) {
    float ex = x / rx, ey = y / ry;
    float k0 = std::sqrt(ex * ex + ey * ey);
    if (k0 < 1e-5f) return -std::min(rx, ry);
    float k1 = std::sqrt((ex / rx) * (ex / rx) + (ey / ry) * (ey / ry));
    return k0 * (k0 - 1.0f) / std::max(k1, 1e-5f);
}

static inline float sd_box_taper(float lx, float ly) {
    // Classic menacing square-tapered jaw matching original silhouette
    float hw = 6.9f - std::max(0.0f, ly - 5.6f) * 0.30f;
    float dx = std::fabs(lx) - hw;
    float dy = std::fabs(ly - 8.2f) - 5.1f;
    float ox = std::max(dx, 0.0f), oy = std::max(dy, 0.0f);
    return std::hypot(ox, oy) + std::min(std::max(dx, dy), 0.0f);
}

// Fades everything drawn since `before` was copied as one finished picture. Fading each layer on its own
// would let the layers behind show through the ones in front until the fade ends.
static void fade_group(Canvas& cv, const Canvas& before, float opacity) {
    for (size_t i = 0; i < cv.r.size(); ++i) {
        cv.r[i] = lerpf(before.r[i], cv.r[i], opacity);
        cv.g[i] = lerpf(before.g[i], cv.g[i], opacity);
        cv.b[i] = lerpf(before.b[i], cv.b[i], opacity);
    }
}

static void draw_jolly_roger(Canvas& cv, float cx, float cy, float sc, float t,
                             bool cursed_emerald, float opacity) {
    if (opacity <= 0.01f) return;
    if (opacity < 1.0f) {
        const Canvas before = cv;
        draw_jolly_roger(cv, cx, cy, sc, t, cursed_emerald, 1.0f);
        fade_group(cv, before, opacity);
        return;
    }

    // -------------------------------------------------------------------------
    // 1) Symmetrical Crossed Forged Cutlasses (clean X framing behind skull)
    // -------------------------------------------------------------------------
    Color steel_dark = cursed_emerald ? Color{0.15f, 0.32f, 0.35f} : Color{0.27f, 0.32f, 0.40f};
    Color steel_mid  = cursed_emerald ? Color{0.44f, 0.76f, 0.74f} : Color{0.73f, 0.79f, 0.87f};
    Color steel_edge = cursed_emerald ? Color{0.80f, 1.00f, 0.94f} : Color{0.97f, 0.99f, 1.00f};
    Color brass_lo   = cursed_emerald ? Color{0.18f, 0.44f, 0.36f} : Color{0.45f, 0.27f, 0.06f};
    Color brass_hi   = cursed_emerald ? Color{0.58f, 0.98f, 0.76f} : Color{1.00f, 0.84f, 0.32f};
    Color grip_col   = cursed_emerald ? Color{0.07f, 0.14f, 0.14f} : Color{0.22f, 0.11f, 0.05f};

    for (int side = -1; side <= 1; side += 2) {
        float ang = side * 0.62f;
        float ca = std::cos(ang), sa = std::sin(ang);
        // Flip local v per side so blade taper & sweeping sheen stay cleanly symmetric!
        auto pt = [&](float u, float v) -> std::pair<float,float> {
            float sv = v * float(side);
            return {cx + (u * ca - sv * sa) * sc, cy + 4.4f * sc + (u * sa + sv * ca) * sc};
        };

        // Per-pixel SDF anti-aliased forged cutlass blade (zero polygon aliasing/flicker!)
        // The glint enters before the hilt and leaves past the tip, so it is dark when its sweep restarts
        float glint_u = -41.0f + std::fmod(t * 28.0f + (side > 0 ? 43.0f : 0.0f), 86.0f);
        const float b_aa = std::max(0.75f / std::max(0.5f, sc), 0.22f);
        float bcx = cx, bcy = cy + 4.4f * sc;
        int bx0 = std::max(0, int(cx - 28.0f * sc));
        int bx1 = std::min(cv.W - 1, int(cx + 28.0f * sc));
        int by0 = std::max(0, int(bcy - 22.0f * sc));
        int by1 = std::min(cv.H - 1, int(bcy + 22.0f * sc));
        parallel_for(by0, by1 + 1, [&](int y) {
            float py = (y + 0.5f - bcy) / sc;
            for (int x = bx0; x <= bx1; ++x) {
                float px = (x + 0.5f - bcx) / sc;
                // Inverse transform into blade local (u, v) space matching pt()
                float u = px * ca + py * sa;
                if (u < -24.2f || u > 27.6f) continue;
                float v = (-px * sa + py * ca) * float(side);
                if (std::fabs(v) > 3.2f) continue;

                // Smooth blade spine (v_top < 0) and cutting belly/tip taper (v_bot > 0)
                float v_top, v_bot;
                if (u <= 18.0f) {
                    float f = clampf((u + 23.2f) / 41.2f, 0.0f, 1.0f);
                    v_top = lerpf(-1.60f, -2.02f, f);
                    v_bot = lerpf( 1.48f,  2.18f, f);
                } else {
                    float f = clampf((u - 18.0f) / 8.8f, 0.0f, 1.0f);
                    v_top = lerpf(-2.02f,  0.0f, f * f);
                    v_bot = lerpf( 2.18f,  0.0f, std::pow(f, 1.15f));
                }
                float d_u = std::max(-23.2f - u, u - 26.8f);
                float d_v = std::max(v_top - v, v - v_bot);
                float d_blade = std::max(d_u, d_v);
                if (d_blade > b_aa + 0.58f) continue;

                // Soft dark forged contour halo fading continuously (zero seam pop!)
                float b_cov = 1.0f - smoothstep(-b_aa, b_aa, d_blade);
                float out_cov = 1.0f - smoothstep(0.0f, 0.62f, d_blade);
                float sh_a = out_cov * (1.0f - b_cov) * 0.68f;
                if (sh_a > 0.001f) cv.blend_px(x, y, {0.02f, 0.02f, 0.04f}, sh_a);
                if (b_cov <= 0.001f) continue;

                // Smooth bevel across blade spine -> fuller groove -> razor cutting edge
                float bevel_t = smoothstep(-0.32f, 0.36f, v);
                Color col = lerp_col(steel_dark, steel_mid, bevel_t);
                // Recessed blood-fuller groove along upper spine flat
                if (u > -20.5f && u < 18.8f) {
                    float f_dist = std::fabs(v + 0.78f);
                    float f_end  = smoothstep(-20.5f, -18.5f, u) * (1.0f - smoothstep(16.8f, 18.8f, u));
                    float fuller = (1.0f - smoothstep(0.14f, 0.42f, f_dist)) * f_end;
                    col = lerp_col(col, {0.06f, 0.08f, 0.12f}, fuller * 0.58f);
                }
                // Razor-bright cutting edge bevel + sweeping specular glint
                float edge_d = v_bot - v;
                float edge_band = (1.0f - smoothstep(0.12f, 0.72f, edge_d)) * smoothstep(-22.5f, -20.5f, u);
                float sh = std::exp(-std::pow((u - glint_u) / 6.0f, 2.0f));
                Color ec = lerp_col(steel_edge * 0.78f, {1.0f, 1.0f, 1.0f}, sh);
                col = lerp_col(col, ec, edge_band * (0.72f + 0.28f * sh));
                // Sweeping glint wash across the beveled steel flat
                col = col + Color{0.92f, 0.96f, 1.0f} * (sh * 0.24f * (0.4f + 0.6f * bevel_t));

                cv.blend_px(x, y, col, b_cov);
            }
        });

        // Brass guard shell, knuckle-bow, ribbed leather grip & faceted pommel
        auto g_top = pt(-22.0f, -5.2f), g_mid = pt(-21.2f, 0.0f), g_bot = pt(-22.0f, 5.2f);
        auto k_mid = pt(-26.8f,  4.5f), h_end = pt(-30.5f, 0.0f), h_beg = pt(-22.0f, 0.0f);
        std::vector<std::pair<float,float>> cup = {
            pt(-22.0f, -4.8f), pt(-20.4f, -2.4f), pt(-20.0f, 0.0f),
            pt(-20.4f,  2.6f), pt(-22.0f,  5.0f), pt(-23.6f, 2.8f), pt(-23.5f, -2.8f)
        };
        cv.fill_poly_aa(cup, brass_lo, 0.96f);
        cv.draw_thick_line(g_top.first, g_top.second, g_mid.first, g_mid.second, 1.45f * sc, brass_hi, 1.0f);
        cv.draw_thick_line(g_mid.first, g_mid.second, g_bot.first, g_bot.second, 1.50f * sc, brass_hi, 1.0f);
        cv.draw_thick_line(g_bot.first, g_bot.second, k_mid.first, k_mid.second, 1.05f * sc, brass_lo, 1.0f);
        cv.draw_thick_line(k_mid.first, k_mid.second, h_end.first, h_end.second, 1.05f * sc, brass_hi, 0.90f);
        cv.draw_thick_line(h_beg.first, h_beg.second, h_end.first, h_end.second, 2.35f * sc, grip_col, 1.0f);
        for (int r = 1; r <= 3; ++r) {
            float u = lerpf(-23.2f, -29.2f, float(r) / 4.0f);
            auto r0 = pt(u, -1.2f), r1 = pt(u, 1.2f);
            cv.draw_thick_line(r0.first, r0.second, r1.first, r1.second, 0.55f * sc, brass_lo, 0.72f);
        }
        cv.fill_circle(h_end.first, h_end.second, 2.15f * sc, brass_lo, 1.0f);
        cv.fill_circle(h_end.first - 0.3f * sc, h_end.second - 0.3f * sc, 1.30f * sc, brass_hi, 1.0f);
    }

    // -------------------------------------------------------------------------
    // 2) Subtle fluttering bandana tails tucked behind the right temple
    // -------------------------------------------------------------------------
    Color band_deep = cursed_emerald ? Color{0.03f, 0.14f, 0.15f} : Color{0.30f, 0.025f, 0.04f};
    Color band_mid  = cursed_emerald ? Color{0.09f, 0.36f, 0.35f} : Color{0.72f, 0.08f,  0.10f};
    Color band_hi   = cursed_emerald ? Color{0.28f, 0.72f, 0.65f} : Color{0.96f, 0.26f,  0.22f};
    {
        float fl1 = std::sin(t * 4.0f) * 1.1f;
        float fl2 = std::sin(t * 4.0f - 1.1f) * 1.8f;
        auto wp = [&](float lx, float ly) -> std::pair<float,float> {
            return {cx + lx * sc, cy + ly * sc};
        };
        std::vector<std::pair<float,float>> tail_back = {
            wp(11.0f, -9.2f), wp(16.5f, -7.2f + fl1 * 0.5f),
            wp(21.2f, -3.2f + fl2), wp(18.0f, -2.0f + fl2 * 0.8f),
            wp(14.5f, -5.0f + fl1 * 0.4f), wp(10.5f, -7.0f)
        };
        std::vector<std::pair<float,float>> tail_front = {
            wp(11.5f, -8.8f), wp(17.5f, -10.5f - fl1 * 0.4f),
            wp(22.5f, -7.6f + fl2 * 0.65f), wp(19.6f, -5.6f + fl2 * 0.5f),
            wp(15.6f, -7.5f + fl1 * 0.3f), wp(10.8f, -6.8f)
        };
        cv.fill_poly_aa(tail_back,  band_deep, 0.94f);
        cv.fill_poly_aa(tail_front, band_mid,  0.96f);
        auto ts0 = wp(12.2f, -8.8f), ts1 = wp(20.6f, -7.1f + fl2 * 0.55f);
        cv.draw_thick_line(ts0.first, ts0.second, ts1.first, ts1.second, 0.72f * sc, band_hi, 0.75f);
        auto kn = wp(11.4f, -8.2f);
        cv.fill_circle(kn.first, kn.second, 2.15f * sc, band_deep, 1.0f);
        cv.fill_circle(kn.first - 0.25f * sc, kn.second - 0.25f * sc, 1.45f * sc, band_mid, 1.0f);
    }

    // -------------------------------------------------------------------------
    // 3) Classic Scary Skull Silhouette + Flicker-Free AAA 3D Relief Shading!
    // -------------------------------------------------------------------------
    int x0 = std::max(0, int(cx - 21.0f * sc));
    int x1 = std::min(cv.W - 1, int(cx + 21.0f * sc));
    int y0 = std::max(0, int(cy - 21.0f * sc));
    int y1 = std::min(cv.H - 1, int(cy + 21.0f * sc));

    Color bone_abyss = cursed_emerald ? Color{0.05f, 0.14f, 0.16f} : Color{0.15f, 0.11f, 0.08f};
    Color bone_lo    = cursed_emerald ? Color{0.17f, 0.42f, 0.44f} : Color{0.42f, 0.34f, 0.24f};
    Color bone_mid   = cursed_emerald ? Color{0.48f, 0.80f, 0.74f} : Color{0.77f, 0.69f, 0.54f};
    Color bone_hi    = cursed_emerald ? Color{0.85f, 1.00f, 0.94f} : Color{0.99f, 0.95f, 0.84f};
    Color eye_core_c = cursed_emerald ? Color{0.16f, 1.00f, 0.62f} : Color{1.00f, 0.72f, 0.18f};
    Color eye_hot_c  = cursed_emerald ? Color{0.82f, 1.00f, 0.92f} : Color{1.00f, 0.97f, 0.76f};
    float pulse = 0.78f + 0.22f * std::sin(t * 7.0f);

    // Classic silhouette SDF (smooth-unioned slightly at joins so lighting wraps smoothly, zero blocky seams)
    auto skull_sdf = [](float lx, float ly) -> float {
        float ax = std::fabs(lx);
        float d_cr = sd_ell_jr(lx, ly + 3.2f, 13.2f, 12.0f);
        float d_ck = sd_ell_jr(ax - 7.5f, ly - 3.0f, 5.0f, 4.2f);
        float d_jw = sd_box_taper(lx, ly);
        float d_b  = smin_f(d_cr, d_ck, 1.0f);
        return smin_f(d_b, d_jw, 0.95f);
    };

    // Classic BIG hollow menacing eye sockets!
    auto eye_sdf = [](float lx, float ly) -> float {
        float ax = std::fabs(lx);
        return sd_ell_jr(ax - 4.8f, ly + 0.8f, 3.65f, 3.45f);
    };

    // Classic deep nasal cavity (ly > 2.2f cut smoothly)
    auto nose_sdf = [](float lx, float ly) -> float {
        float d_e = sd_ell_jr(lx, ly - 4.5f, 2.05f, 2.55f);
        return std::max(d_e, 2.2f - ly);
    };

    // Smooth continuous signed distance to the classic chunky teeth slits (POSITIVE = bone tooth, NEGATIVE = dark gap!)
    // Because it's a smooth SDF blended across aa_px, teeth NEVER pop or flicker!
    auto tooth_gap_sdf = [](float lx, float ly) -> float {
        // Horizontal bite split across the middle of the big square jaw
        float d_horiz = std::fabs(ly - 10.2f) - 0.50f;
        // Wrap cleanly around 0..2.2 so gaps center symmetrically at |lx| = 1.3, 3.5, 5.7 with zero seam
        float m = std::fmod(std::fabs(lx) + 0.90f, 2.20f);
        float d_wrap = std::min(m, 2.20f - m) - 0.32f;
        float d_gap_box = std::max({std::fabs(lx) - 6.0f, 7.6f - ly, ly - 12.6f});
        float d_slit = std::min(d_horiz, d_wrap);
        // Positive outside tooth-slit box OR on solid tooth enamel; negative inside dark slit cavity!
        return std::max(d_slit, d_gap_box);
    };

    // 3D Anatomical Relief Heightfield matching the classic scary silhouette!
    auto bone_height = [&](float lx, float ly) -> float {
        float ax = std::fabs(lx);
        float ds = skull_sdf(lx, ly);
        float dome = std::sqrt(clampf(-ds * 0.20f, 0.0f, 1.0f)) * 4.5f;
        // Heavy scowling brow overhang arcing right above the big sockets
        float brow = std::exp(-std::pow((ly + 4.35f - std::cos(lx * 0.26f) * 0.45f) / 1.10f, 2.0f))
                   * std::exp(-std::pow(ax / 8.8f, 3.0f)) * 1.45f;
        // High cheekbones framing the wide sockets
        float cheek = std::exp(-std::pow((ax - 7.5f) / 2.9f, 2.0f) - std::pow((ly - 2.9f) / 2.0f, 2.0f)) * 1.30f;
        // Hollow recesses below cheekbones for gaunt skeletal menace
        float hollow = std::exp(-std::pow((ax - 7.4f) / 2.3f, 2.0f) - std::pow((ly - 6.4f) / 1.9f, 2.0f)) * 1.25f;
        // Soft orbital & nasal bevels
        float de = eye_sdf(lx, ly);
        float orb_dip = (de < 1.3f) ? -(1.3f - std::max(-0.5f, de)) * 1.25f : 0.0f;
        float dn = nose_sdf(lx, ly);
        float nos_dip = (dn < 0.8f) ? -(0.8f - std::max(-0.3f, dn)) * 1.10f : 0.0f;
        // Smoothly windowed tooth relief (zero hard step at ly=7.4 / 12.8 / |lx|=6.2!)
        float dt = tooth_gap_sdf(lx, ly);
        float t_win = smoothstep(7.0f, 8.2f, ly) * (1.0f - smoothstep(12.0f, 13.1f, ly))
                    * (1.0f - smoothstep(5.4f, 6.4f, ax));
        float tooth_bump = t_win * clampf(dt * 0.72f, -0.65f, 0.45f);
        // Subtle wide-scale bone texture (low frequency so it never sparkles on movement!)
        float grain = (vnoise2(lx * 0.28f + 11.3f, ly * 0.28f + 7.1f) - 0.5f) * 0.28f;
        return dome + brow + cheek - hollow + orb_dip + nos_dip + tooth_bump + grain;
    };

    const float aa_px = 0.85f / std::max(0.5f, sc);
    const float eps   = 0.45f;
    // Key light: moody upper-left + crisp subtle right rim
    const float l1x = -0.44f, l1y = -0.58f, l1z = 0.68f;
    const float l2x =  0.74f, l2y = -0.18f, l2z = 0.65f;

    parallel_for(y0, y1 + 1, [&](int y) {
        float ly = (y + 0.5f - cy) / sc;
        for (int x = x0; x <= x1; ++x) {
            float lx = (x + 0.5f - cx) / sc;
            float ds = skull_sdf(lx, ly);
            if (ds > aa_px + 1.35f) continue;

            // Continuous C0-smooth contour shadow fading monotonically across the AA edge
            // (eliminates the ds == aa_px discontinuity that flickered bright cutlass pixels by 0.44x!)
            float cov = 1.0f - smoothstep(-aa_px, aa_px, ds);
            float sh_outer = 1.0f - smoothstep(0.0f, 1.55f, ds);
            float sh_eff = sh_outer * (1.0f - cov) * 0.52f;
            if (sh_eff > 0.001f) {
                cv.blend_px(x, y, {0.01f, 0.01f, 0.025f}, sh_eff);
            }
            if (ds > aa_px) continue;

            float px_a = cov;
            float ax = std::fabs(lx);

            // Finite-difference 3D surface normal from our sculpted classic heightfield
            float h0 = bone_height(lx, ly);
            float hx = bone_height(lx + eps, ly) - h0;
            float hy = bone_height(lx, ly + eps) - h0;
            float nx = -hx * 0.90f;
            float ny = -hy * 0.90f;
            float nz = 1.0f;
            float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            nx /= nlen; ny /= nlen; nz /= nlen;

            float ndotl1 = clampf(nx * l1x + ny * l1y + nz * l1z, 0.0f, 1.0f);
            float ndotl2 = clampf(nx * l2x + ny * l2y + nz * l2z, 0.0f, 1.0f);
            float fres   = std::pow(clampf(1.0f - nz, 0.0f, 1.0f), 2.4f);
            float ao     = clampf(0.36f + 0.64f * smoothstep(0.0f, 3.0f, -ds), 0.28f, 1.0f);

            // Classic slanted forehead bandana sash (exposing the menacing rounded skull crown above!)
            float band_bot = -6.8f + 0.9f * std::sin(lx * 0.25f);
            float band_top = band_bot - 5.2f;
            float d_band   = std::max(ly - band_bot, band_top - ly); // < 0 strictly inside sash
            float band_cov = 1.0f - smoothstep(-aa_px, aa_px, d_band);

            // Contact AO around sockets, nose & beneath the bandana lower rim
            float de = eye_sdf(lx, ly);
            float dn = nose_sdf(lx, ly);
            ao *= clampf(0.50f + 0.50f * smoothstep(0.0f, 1.45f, de), 0.36f, 1.0f);
            ao *= clampf(0.58f + 0.42f * smoothstep(0.0f, 1.15f, dn), 0.44f, 1.0f);
            if (ly > band_bot - 2.6f) { // also just above the hem, where the bone shows through its antialiased edge
                ao *= lerpf(0.45f, 1.0f, clampf((ly - band_bot) / 2.1f, 0.0f, 1.0f));
            }

            // Base weathered AAA bone shader
            float grain = vnoise2(lx * 0.34f + 3.7f, ly * 0.34f - 2.1f);
            float spec  = std::pow(clampf(nx * (-0.30f) + ny * (-0.45f) + nz * 0.84f, 0.0f, 1.0f), 14.0f);
            float shade = clampf((0.12f + 0.84f * ndotl1 + 0.16f * ndotl2) * ao * (0.90f + 0.18f * grain), 0.0f, 1.25f);
            Color bone_c;
            if (shade < 0.30f)      bone_c = lerp_col(bone_abyss, bone_lo,  shade / 0.30f);
            else if (shade < 0.70f) bone_c = lerp_col(bone_lo,    bone_mid, (shade - 0.30f) / 0.40f);
            else                    bone_c = lerp_col(bone_mid,   bone_hi,  clampf((shade - 0.70f) / 0.48f, 0.0f, 1.0f));
            bone_c = bone_c + bone_hi * (spec * 0.28f + fres * 0.18f);
            bone_c = bone_c + (cursed_emerald ? Color{0.18f, 0.88f, 0.82f} : Color{0.68f, 0.78f, 0.98f}) * (fres * ndotl2 * 0.34f);

            // Subtle menacing inner-socket bounce light (keeps outer rim dark & scary!)
            float rim_bounce = std::exp(-std::max(0.0f, de) * 1.15f) * (0.50f + 0.50f * pulse);
            bone_c = bone_c + eye_core_c * (rim_bounce * 0.28f);

            // Smooth AA blend of the classic woven bandana sash across the forehead
            Color col = bone_c;
            if (band_cov > 0.001f) {
                float fold_w = 0.5f + 0.5f * std::sin(lx * 0.42f + (ly - band_bot) * 0.85f);
                float lit    = clampf((0.20f + 0.85f * ndotl1) * (0.72f + 0.32f * fold_w) + fres * 0.22f, 0.08f, 1.15f);
                Color bc = (lit < 0.48f)
                    ? lerp_col(band_deep, band_mid, lit / 0.48f)
                    : lerp_col(band_mid,  band_hi,  clampf((lit - 0.48f) / 0.62f, 0.0f, 1.0f));
                bc = bc + Color{0.95f, 0.86f, 0.78f} * (std::pow(ndotl1, 10.0f) * 0.15f);
                col = lerp_col(col, bc, band_cov);
            }

            // Smooth AA blend of the classic chunky grinning teeth slits (box-filtered width prevents bass-pulse flicker)
            float t_aa = std::max(aa_px, 0.36f);
            float d_tooth = tooth_gap_sdf(lx, ly);
            // Enamel polish first, then the dark gaps over it, so both fade continuously across the tooth edge
            float e_win = smoothstep(7.0f, 8.2f, ly) * (1.0f - smoothstep(12.0f, 13.1f, ly))
                        * (1.0f - smoothstep(5.4f, 6.4f, ax));
            if (e_win > 0.001f) col = col * (1.0f + e_win * (-0.18f + 0.22f * smoothstep(0.0f, 0.9f, d_tooth)));
            if (d_tooth < t_aa) {
                float gap_cov = 1.0f - smoothstep(-t_aa, t_aa, d_tooth);
                Color gap_c = {0.03f, 0.02f, 0.035f};
                col = lerp_col(col, gap_c, gap_cov * (1.0f - band_cov));
            }

            // Smooth AA blend of the BIG hollow nasal cavity
            if (dn < aa_px) {
                float n_cov = 1.0f - smoothstep(-aa_px, aa_px, dn);
                float n_dep = clampf(-dn / 1.4f, 0.0f, 1.0f);
                Color nc = lerp_col({0.07f, 0.045f, 0.055f}, {0.012f, 0.010f, 0.018f}, smoothstep(0.0f, 0.65f, n_dep));
                col = lerp_col(col, nc, n_cov * (1.0f - band_cov));
            }

            // Smooth AA blend of the BIG classic hollow eye sockets + smaller pinpoint menacing glowing cores!
            if (de < aa_px) {
                float e_cov = 1.0f - smoothstep(-aa_px, aa_px, de);
                // Pitch-black outer orbital void makes the skull look truly haunted & menacing!
                Color sock_c = {0.015f, 0.012f, 0.024f};
                float ex_c = (ax - 4.8f) / 3.65f;
                float ey_c = (ly + 0.8f) / 3.45f;
                float core_r = std::sqrt(ex_c * ex_c + ey_c * ey_c);
                if (core_r < 0.62f) {
                    float g = 1.0f - core_r / 0.62f;
                    sock_c = sock_c + eye_core_c * (g * g * 1.45f * pulse);
                    if (core_r < 0.24f) {
                        sock_c = sock_c + eye_hot_c * ((1.0f - core_r / 0.24f) * 1.05f * pulse);
                    }
                }
                // Subtle brow shadow across very top of eye cavity
                sock_c = sock_c * lerpf(0.55f, 1.0f, smoothstep(-2.6f - aa_px, -2.6f + aa_px, ly));
                col = lerp_col(col, sock_c, e_cov * (1.0f - band_cov));
            }

            cv.blend_px(x, y, col, px_a);
        }
    });

    // Menacing tight halos deep inside the big eye sockets (keeps outer dark socket ring crisp!)
    Color eye_glow = cursed_emerald ? Color{0.10f, 1.0f, 0.55f} : Color{1.0f, 0.65f, 0.14f};
    cv.glow_circle(cx - 4.8f * sc, cy - 0.8f * sc, 5.4f * sc, eye_glow, (0.42f + 0.20f * pulse));
    cv.glow_circle(cx + 4.8f * sc, cy - 0.8f * sc, 5.4f * sc, eye_glow, (0.42f + 0.20f * pulse));
}

// ---------------------------------------------------------------------------
// 3D rotating Aztec gold medallion (Act 3): a ray-traced thick disc in perspective.
// The direction of its rotation is readable because only the edge that faces the camera shows, the near
// half is larger, brighter and sits lower than the far half, the lights stay fixed in the room, and the
// two faces differ (cursed skull / sun stone).
// ---------------------------------------------------------------------------
// Obverse relief: Aztec skull with a slight frown inside the calendar rings. fx, fy in -1..1, y down.
static float coin_height_skull(float fx, float fy) {
    float r = std::sqrt(fx * fx + fy * fy);
    float ang = std::atan2(fy, fx);
    float h = 0.0f;
    // Raised outer bevel rim + 20 Aztec calendar sun notches
    if (r > 0.84f) h += 0.65f * (0.55f + 0.45f * std::cos(ang * 20.0f));
    // Recessed circular channel
    if (r > 0.70f && r <= 0.84f) h -= 0.42f;
    // Inner beaded sunburst ring
    if (r > 0.60f && r <= 0.70f) h += 0.55f * (0.5f + 0.5f * std::cos(ang * 16.0f));
    // Radial glyphs in the mid-field, recessed around the skull
    if (r <= 0.60f) h = 0.22f * std::cos(ang * 8.0f) * smoothstep(0.46f, 0.52f, r) - 0.34f;

    const float x = fx / 1.13f, y = (fy + 0.015f) / 1.13f, ax = std::fabs(x);
    auto ell = [](float px, float py, float rx, float ry) { return std::sqrt(px * px / (rx * rx) + py * py / (ry * ry)); };
    const float cranium = ell(x, y + 0.12f, 0.36f, 0.34f);
    const float cheek   = ell(ax - 0.22f, y - 0.05f, 0.16f, 0.14f);
    const bool  jaw     = ax < 0.23f && y > 0.06f && y < 0.46f;
    if (cranium >= 1.0f && cheek >= 1.0f && !jaw) return h;

    h = 0.40f;
    if (cranium < 1.0f) h = 0.78f - 0.50f * cranium * cranium;
    if (cheek < 1.0f)   h = std::max(h, 0.80f - 0.34f * cheek); // cheekbones stand out over the jaw
    // Brow ridge dipping toward the nose; it trims the top of the round sockets into a frown
    const float brow = -0.105f - 0.42f * (ax - 0.05f);
    const float above = brow - y;
    if (above > 0.0f && above < 0.06f && ax > 0.03f && ax < 0.27f) h = 1.0f - above * 3.0f;
    // Deep eye sockets
    if (above < 0.0f && ell(ax - 0.142f, y + 0.07f, 0.122f, 0.128f) < 1.0f) h = -1.35f;
    // Triangular nasal cavity
    if (y > 0.02f && y < 0.19f && ax < 0.012f + 0.075f * (y - 0.02f) / 0.17f) h = -1.20f;
    // Two rows of square teeth, grinning
    if (ax < 0.205f && y > 0.245f && y < 0.435f) {
        float tooth = std::cos(x * 62.0f);
        h = (tooth < -0.30f || std::fabs(y - 0.335f) < 0.024f) ? -1.25f : 0.82f;
    }
    // Hairline crack from the crown toward one brow
    if (std::fabs(x - (0.150f + 0.022f * std::sin(y * 52.0f))) < 0.011f && y > -0.44f && above > 0.05f) h = -0.35f;
    return h;
}

// Reverse relief: sun stone with a ringed boss, eight long rays and a stepped fret band.
static float coin_height_sun(float fx, float fy) {
    float r = std::sqrt(fx * fx + fy * fy);
    float ang = std::atan2(fy, fx);
    if (r > 0.84f) return 0.65f * (0.55f + 0.45f * std::cos(ang * 20.0f)); // same rim as the obverse
    if (r > 0.76f) return -0.42f;
    if (r > 0.58f) { // stepped fret band
        float u = ang / (2.0f * PI) * 16.0f;
        u -= std::floor(u);
        float step = (r < 0.67f) ? 0.78f : 0.42f;
        return (u < step) ? 0.50f : -0.45f;
    }
    if (r > 0.53f) return -0.55f;
    if (r > 0.24f) { // eight rays tapering outward
        float u = ang / (2.0f * PI) * 8.0f;
        u = std::fabs(u - std::floor(u + 0.5f)) * 2.0f;
        float w = 0.92f * (0.54f - r) / 0.30f;
        return (u < w) ? 0.62f - 0.45f * u : -0.40f;
    }
    if (r > 0.19f) return -0.60f;
    return 0.80f - 9.0f * r * r;
}

// Reliefs baked once into prefiltered height maps, so carved lines do not crawl while the coin turns.
struct CoinRelief {
    static constexpr int N = 256;
    std::vector<float> h;
    explicit CoinRelief(float (*fn)(float, float)) : h(size_t(N) * N) {
        std::vector<float> raw(size_t(N) * N);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                float acc = 0.0f;
                for (int j = 0; j < 3; ++j)
                    for (int i = 0; i < 3; ++i)
                        acc += fn((x + (i + 0.5f) / 3.0f) / N * 2.0f - 1.0f, (y + (j + 0.5f) / 3.0f) / N * 2.0f - 1.0f);
                raw[size_t(y) * N + x] = acc / 9.0f;
            }
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                float acc = 0.0f, wsum = 0.0f;
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) {
                        float w = float((2 - std::abs(i)) * (2 - std::abs(j)));
                        acc += w * raw[size_t(std::clamp(y + j, 0, N - 1)) * N + std::clamp(x + i, 0, N - 1)];
                        wsum += w;
                    }
                h[size_t(y) * N + x] = acc / wsum;
            }
    }
    float at(float u, float v) const { // bilinear; u, v in -1..1
        float x = clampf((u * 0.5f + 0.5f) * N - 0.5f, 0.0f, N - 1.001f);
        float y = clampf((v * 0.5f + 0.5f) * N - 0.5f, 0.0f, N - 1.001f);
        int xi = int(x), yi = int(y);
        float fx = x - xi, fy = y - yi;
        const float* p = &h[size_t(yi) * N + xi];
        return lerpf(lerpf(p[0], p[1], fx), lerpf(p[N], p[N + 1], fx), fy);
    }
};

// The skull and sun faces; baked on the first call, which main makes before the show starts
static const std::array<CoinRelief, 2>& coin_faces() {
    static const std::array<CoinRelief, 2> faces{CoinRelief(coin_height_skull), CoinRelief(coin_height_sun)};
    return faces;
}

static void draw_aztec_coin(Canvas& cv, float cx, float cy, float R, float t, float curse_mix) {
    const CoinRelief &skull = coin_faces()[0], &sun = coin_faces()[1];

    Color gold_hi   = lerp_col({1.00f, 0.94f, 0.48f}, {0.55f, 1.00f, 0.88f}, curse_mix * 0.78f);
    Color gold_mid  = lerp_col({0.84f, 0.56f, 0.10f}, {0.16f, 0.58f, 0.50f}, curse_mix * 0.78f);
    Color gold_lo   = lerp_col({0.26f, 0.13f, 0.02f}, {0.03f, 0.16f, 0.18f}, curse_mix * 0.78f);
    Color gold_deep = lerp_col({0.10f, 0.045f, 0.008f},{0.01f, 0.06f, 0.07f}, curse_mix * 0.78f);

    cv.glow_circle(cx, cy, R * 1.55f, gold_hi, 0.24f + 0.25f * curse_mix);

    // Units: coin radius = 1. View space: x right, y down, z toward the camera.
    struct V3 { float x, y, z; };
    const float HALF_T = 0.090f;  // half thickness
    const float CAM_D  = 2.7f;    // camera distance; close enough for clear perspective
    const float PITCH  = 0.21f;   // camera looks slightly down on the coin
    const float RELIEF = 0.055f;  // carving depth
    const float spin = t * 1.65f;
    const float cs = std::cos(spin), sn = std::sin(spin);
    const float cp = std::cos(PITCH), sp = std::sin(PITCH);
    auto to_view = [&](const V3& p) -> V3 { // spin around the vertical axis, then pitch
        float x = p.x * cs + p.z * sn, z = -p.x * sn + p.z * cs;
        return {x, p.y * cp + z * sp, -p.y * sp + z * cp};
    };
    auto to_coin = [&](const V3& p) -> V3 {
        float y = p.y * cp - p.z * sp, z = p.y * sp + p.z * cp;
        return {p.x * cs - z * sn, y, p.x * sn + z * cs};
    };
    auto dot = [](const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto norm = [&](const V3& a) -> V3 { float l = 1.0f / std::sqrt(std::max(1e-9f, dot(a, a))); return {a.x * l, a.y * l, a.z * l}; };

    // Lights fixed in the room: bright key from the upper left, a dimmer torch on the right, warm bounce from the hoard
    const V3 key = norm({-0.55f, -0.50f, 0.70f}), torch = norm({0.86f, -0.12f, 0.50f}), bounce = norm({0.20f, 0.85f, 0.45f});

    const V3 key_c = to_coin(key);
    auto shade_hit = [&](const V3& n_view, const V3& p_view, const V3& ray, float cavity, float lit) -> Color {
        V3 v = {-ray.x, -ray.y, -ray.z};
        float kd = std::max(0.0f, dot(n_view, key));
        float td = std::max(0.0f, dot(n_view, torch));
        float bd = std::max(0.0f, dot(n_view, bounce));
        float nv = dot(n_view, v);
        V3 refl = {2.0f * nv * n_view.x - v.x, 2.0f * nv * n_view.y - v.y, 2.0f * nv * n_view.z - v.z};
        float rk = std::max(0.0f, dot(refl, key)), rt = std::max(0.0f, dot(refl, torch));
        float gleam = powi<5>(rk) * 0.34f + powi<26>(rk) * 0.80f + powi<9>(rt) * 0.26f;
        float depth = lerpf(0.72f, 1.16f, clampf(p_view.z * 0.5f + 0.5f, 0.0f, 1.0f)); // far side falls into shadow
        float sh = clampf(((0.09f + 0.60f * kd * lit + 0.18f * td + 0.15f * bd) * cavity + gleam * cavity * lit) * depth, 0.0f, 1.5f);
        Color col = (sh < 0.28f) ? lerp_col(gold_deep, gold_lo, sh / 0.28f)
                  : (sh < 0.62f) ? lerp_col(gold_lo, gold_mid, (sh - 0.28f) / 0.34f)
                                 : lerp_col(gold_mid, gold_hi, clampf((sh - 0.62f) / 0.45f, 0.0f, 1.0f));
        return col + Color{1.0f, 0.95f, 0.82f} * (clampf(sh - 1.07f, 0.0f, 0.4f) * 0.9f);
    };

    // Traces one ray through the coin; false when it misses
    auto trace = [&](float px, float py, Color& out) -> bool {
        const V3 ray = norm({px, py, -CAM_D});
        const V3 o = to_coin({0.0f, 0.0f, CAM_D}), d = to_coin(ray);
        const float side = (o.z >= 0.0f) ? 1.0f : -1.0f; // the face turned to the camera
        if (std::fabs(o.z) > HALF_T && d.z * side < -1e-5f) {
            float s = (side * HALF_T - o.z) / d.z;
            float hx = o.x + d.x * s, hy = o.y + d.y * s;
            float r2 = hx * hx + hy * hy;
            if (r2 <= 1.0f) {
                const CoinRelief& rel = (side > 0.0f) ? skull : sun;
                // Walk the ray down into the carving, so near walls hide what lies behind them
                // (the crossing is interpolated between steps, so the hit moves continuously while the coin turns)
                const int STEPS = std::clamp(int(4.0f / std::fabs(d.z)) + 1, 5, 12);
                float inv = std::min(1.0f / std::fabs(d.z), 3.0f) * RELIEF / STEPS;
                float u = hx, w = hy, lvl = 0.80f, h = rel.at(u * side, w);
                for (int k = 0; k < STEPS && h < lvl; ++k) {
                    float nu = u + d.x * inv, nw = w + d.y * inv;
                    if (nu * nu + nw * nw > 0.985f) break;
                    float nlvl = lvl - 1.65f / STEPS, nh = rel.at(nu * side, nw);
                    float q = (nh < nlvl) ? 1.0f : (lvl - h) / std::max(1e-6f, (lvl - h) + (nh - nlvl));
                    u = lerpf(u, nu, q); w = lerpf(w, nw, q); lvl = lerpf(lvl, nlvl, q);
                    h = (q < 1.0f) ? rel.at(u * side, w) : nh;
                    if (q < 1.0f) break;
                }
                const float e = 0.022f;
                float gx = (rel.at((u + e) * side, w) - rel.at((u - e) * side, w)) * 0.5f;
                float gy = (rel.at(u * side, w + e) - rel.at(u * side, w - e)) * 0.5f;
                float r = std::sqrt(u * u + w * w);
                float bevel = smoothstep(0.93f, 1.0f, r) * 0.9f; // rounded outer lip
                float lit = 1.0f; // shadow cast by the relief: walk from the hit toward the key light
                if (key_c.z * side > 0.05f) {
                    float su = key_c.x / std::fabs(key_c.z) * 0.075f, sw = key_c.y / std::fabs(key_c.z) * 0.075f;
                    float sl = std::hypot(su, sw);
                    if (sl > 0.22f) { su *= 0.22f / sl; sw *= 0.22f / sl; }
                    for (int k = 1; k <= 4; ++k) {
                        float q = k / 4.0f;
                        float over = rel.at((u + su * q) * side, w + sw * q) - (h + 1.5f * q);
                        lit = std::min(lit, 1.0f - clampf(over * 2.2f, 0.0f, 0.88f));
                    }
                }
                V3 n = norm({-gx * 2.3f + u * (0.10f + bevel), -gy * 2.3f + w * (0.10f + bevel), side});
                out = shade_hit(to_view(n), to_view({u, w, side * HALF_T}), ray, clampf(0.74f + 0.66f * h, 0.02f, 1.10f), lit);
                return true;
            }
        }
        // Milled edge: only the part of the cylinder that faces the camera can be hit first
        float a = d.x * d.x + d.y * d.y, b = o.x * d.x + o.y * d.y, c = o.x * o.x + o.y * o.y - 1.0f;
        float disc = b * b - a * c;
        if (disc < 0.0f || a < 1e-7f) return false;
        float s = (-b - std::sqrt(disc)) / a;
        float hz = o.z + d.z * s;
        if (s <= 0.0f || std::fabs(hz) > HALF_T) return false;
        float ex = o.x + d.x * s, ey = o.y + d.y * s;
        float ang = std::atan2(ey, ex) * 36.0f;
        float groove = std::cos(ang);
        float tilt = 0.55f * std::sin(ang); // reeds lean alternately along the rim
        float lip = smoothstep(0.62f, 1.0f, std::fabs(hz) / HALF_T) * 0.7f * ((hz > 0.0f) ? 1.0f : -1.0f);
        V3 n = norm({ex - ey * tilt, ey + ex * tilt, lip});
        out = shade_hit(to_view(n), to_view({ex, ey, hz}), ray, 0.66f + 0.30f * groove, 1.0f);
        return true;
    };

    const float ext = R * 1.24f + 1.0f;
    const float ext_x = R * 1.26f * (std::fabs(cs) + HALF_T * std::fabs(sn)) + 2.0f;
    const int x0 = std::max(0, int(cx - ext_x)), x1 = std::min(cv.W - 1, int(cx + ext_x));
    const int y0 = std::max(0, int(cy - ext)), y1 = std::min(cv.H - 1, int(cy + ext));
    // The coin is sampled on a grid of MX x MY points per pixel and reduced with a 2 px wide tent filter, which keeps
    // thin highlights at constant brightness as they glide. Neighbouring pixels share the samples where their filters
    // overlap. The turned face squeezes its carving horizontally, so MX grows with the foreshortening.
    const int MY = 3, MX = std::clamp(int(std::ceil(2.5f / std::max(0.05f, std::fabs(cs)))), 3, 9);
    const int w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (w <= 0 || h <= 0) return;
    struct Acc { Color c; float hit = 0.0f; };
    std::vector<Acc> lines(size_t(h + 1) * MY * w); // sample rows, already filtered horizontally
    parallel_for(0, (h + 1) * MY, [&](int j) {
        Acc* line = &lines[size_t(j) * w];
        const float py = (y0 - 0.5f + (j + 0.5f) / MY - cy) / R;
        for (int i = 0; i < (w + 1) * MX; ++i) {
            Color c;
            if (!trace((x0 - 0.5f + (i + 0.5f) / MX - cx) / R, py, c)) continue;
            const int q = i / MX;
            const float f = (i % MX + 0.5f) / MX;
            if (q < w) { line[q].c = line[q].c + c * f; line[q].hit += f; }
            if (q > 0) { line[q - 1].c = line[q - 1].c + c * (1.0f - f); line[q - 1].hit += 1.0f - f; }
        }
    });
    parallel_for(0, h, [&](int r) {
        for (int q = 0; q < w; ++q) {
            Acc acc;
            for (int k = 0; k < 2 * MY; ++k) {
                const Acc& l = lines[size_t(r * MY + k) * w + q];
                const float wy = 1.0f - std::fabs((k + 0.5f) / MY - 1.0f);
                acc.c = acc.c + l.c * wy;
                acc.hit += l.hit * wy;
            }
            if (acc.hit > 0.0f) cv.blend_px(x0 + q, y0 + r, acc.c * (1.0f / acc.hit), acc.hit / float(MX * MY));
        }
    });
}

// Razor-crisp 4-point diamond specular glint for gold, jewels, and wet highlights
static void draw_star_glint(Canvas& cv, float cx, float cy, float rad, const Color& col, float alpha) {
    if (alpha <= 0.02f || rad < 0.8f) return;
    cv.glow_circle(cx, cy, rad * 0.55f, col, alpha * 0.35f);
    cv.draw_thick_line(cx - rad, cy, cx + rad, cy, 0.65f, col, alpha * 0.82f, true);
    cv.draw_thick_line(cx, cy - rad, cx, cy + rad, 0.65f, col, alpha * 0.82f, true);
    float d = rad * 0.38f;
    cv.draw_thick_line(cx - d, cy - d, cx + d, cy + d, 0.45f, col, alpha * 0.42f, true);
    cv.draw_thick_line(cx - d, cy + d, cx + d, cy - d, 0.45f, col, alpha * 0.42f, true);
    cv.fill_circle(cx, cy, std::min(1.05f, std::max(0.55f, rad * 0.18f)), {1.0f, 0.99f, 0.94f}, alpha * 0.92f, true);
}

// AAA Isla de Muerta Treasure Cavern Hoard:
// Multi-tier sculpted coin mountains, Chest of Cortez on stone altar, chalices, crown, sword, jewels & lagoon
static void draw_treasure_hoard(Canvas& cv, float sc, float t, float curse, float torch_flick) {
    const int W = cv.W, H = cv.H;
    const float cx = W * 0.50f;
    const float water_y = H * 0.895f;

    // Gold palette shifts smoothly from warm torchlit bullion to eerie cursed moonlight silver-emerald
    Color gold_shadow = lerp_col({0.14f, 0.07f, 0.015f}, {0.02f, 0.09f, 0.10f}, curse * 0.82f);
    Color gold_bronze = lerp_col({0.48f, 0.27f, 0.045f}, {0.08f, 0.34f, 0.32f}, curse * 0.78f);
    Color gold_rich   = lerp_col({0.88f, 0.62f, 0.12f},  {0.24f, 0.74f, 0.62f}, curse * 0.72f);
    Color gold_bright = lerp_col({1.00f, 0.90f, 0.38f},  {0.58f, 1.00f, 0.86f}, curse * 0.68f);

    // Deterministic hash for per-pixel metallic coin grain & sparkle facets
    auto hash2 = [](int x, int y) -> float {
        uint32_t h = uint32_t(x * 374761393u + y * 668265263u);
        h = (h ^ (h >> 13)) * 1274126177u;
        return float((h ^ (h >> 16)) & 0xFFFFu) / 65535.0f;
    };

    // Helper: draw a depth-shaded sculpted mountain of coins with 3D slope lighting & coin-disc micro-relief
    auto draw_mound_layer = [&](float base_y, float peak_h, float spread, float shift_x,
                                float shade_mul, float seed_off, float y_limit) {
        std::vector<float> top_y(W);
        for (int x = 0; x < W; ++x) {
            float nx = (float(x) - (cx + shift_x * W)) / std::max(1.0f, W * spread);
            float bell = std::exp(-nx * nx * 2.1f);
            // Secondary flanking heaps & organic tumbled gold contours
            float flank1 = std::exp(-std::pow((nx + 0.72f) * 1.9f, 2.0f)) * 0.55f;
            float flank2 = std::exp(-std::pow((nx - 0.76f) * 1.8f, 2.0f)) * 0.58f;
            float ridge  = std::sin(nx * 11.5f + seed_off) * 0.09f
                         + std::cos(nx * 23.0f - seed_off * 1.7f) * 0.045f;
            float h = clampf(bell + flank1 + flank2 + ridge * (0.4f + bell), 0.0f, 1.35f) * peak_h * sc;
            top_y[x] = base_y - h;
        }
        int y_max = std::min(H - 1, int(y_limit));
        parallel_for(0, W, [&](int x) {
            int y0 = std::max(0, int(top_y[x]));
            float slope = (x > 0 && x < W - 1) ? (top_y[x + 1] - top_y[x - 1]) * 0.5f : 0.0f;
            // Light comes predominantly from overhead center beam + subtle warm side torches
            float beam_prox = std::exp(-std::pow((float(x) - cx) / (W * 0.30f), 2.0f));
            float torch_l = std::exp(-std::pow((float(x) - W * 0.14f) / (W * 0.22f), 2.0f)) * (1.0f - curse * 0.75f);
            float torch_r = std::exp(-std::pow((float(x) - W * 0.86f) / (W * 0.22f), 2.0f)) * (1.0f - curse * 0.75f);
            // Normal-based overhead & directional lighting
            float nx_n = clampf(-slope / std::max(1.2f, sc * 1.6f), -0.85f, 0.85f);
            float ny_n = -std::sqrt(std::max(0.05f, 1.0f - nx_n * nx_n));
            float light_dir_x = clampf((cx - float(x)) / (W * 0.45f), -0.7f, 0.7f);
            float ndotl = clampf(nx_n * light_dir_x - ny_n * 0.88f, 0.15f, 1.15f);

            for (int y = y0; y <= y_max; ++y) {
                float depth = float(y - y0) / std::max(1.0f, (y_max - y0) + 6.0f * sc);
                // Procedural overlapping oval coin texture (rows of staggered tiny elliptical coins)
                int cy_cell = int(float(y) / std::max(1.0f, 1.15f * sc));
                int cx_cell = int((float(x) + (cy_cell & 1) * 1.1f * sc) / std::max(1.0f, 2.2f * sc));
                float cell_h = hash2(cx_cell + int(seed_off * 17), cy_cell + int(seed_off * 31));
                float fx_c = std::fmod((float(x) + (cy_cell & 1) * 1.1f * sc), std::max(1.0f, 2.2f * sc)) / std::max(1.0f, 2.2f * sc) - 0.5f;
                float fy_c = std::fmod(float(y), std::max(1.0f, 1.15f * sc)) / std::max(1.0f, 1.15f * sc) - 0.5f;
                float coin_dome = clampf(1.0f - (fx_c * fx_c * 3.2f + fy_c * fy_c * 3.6f), 0.0f, 1.0f);
                // Subtle crevice AO between coins
                float coin_lit = (0.38f + 0.62f * coin_dome) * (0.72f + 0.42f * cell_h);

                // Animated specular flash as flickering torch/moonlight catches random coin facets
                float glint_wave = std::sin(cell_h * 45.0f + t * (2.6f + cell_h * 2.4f) + x * 0.05f);
                float spec = powi<10>(clampf(glint_wave, 0.0f, 1.0f)) * (0.55f + 0.75f * beam_prox);

                // Combine AO, ridge lighting, torch warmth, and beam illumination
                float ridge_rim = (y - y0 < std::max(1, int(1.6f * sc))) ? 0.24f : 0.0f;
                float ao = 1.0f - depth * 0.55f;
                float lit = (ndotl * coin_lit * ao * (0.62f + 0.52f * beam_prox) + ridge_rim + spec * 0.85f) * shade_mul;

                Color col;
                if (lit < 0.35f)      col = lerp_col(gold_shadow, gold_bronze, lit / 0.35f);
                else if (lit < 0.78f) col = lerp_col(gold_bronze, gold_rich, (lit - 0.35f) / 0.43f);
                else                  col = lerp_col(gold_rich,   gold_bright, clampf((lit - 0.78f) / 0.52f, 0.0f, 1.0f));

                // Warm amber bounce on outer edges from cavern wall torches
                float torch_w = (torch_l + torch_r) * (0.35f + 0.25f * torch_flick) * (1.0f - depth * 0.5f);
                col = col + Color{0.42f, 0.16f, 0.02f} * torch_w;

                // Subtle embedded gems (rubies, emeralds, sapphires) scattered organically in the pile
                if (cell_h > 0.968f && coin_dome > 0.42f) {
                    int gem_type = (cx_cell + cy_cell) % 3;
                    Color gem_c = (gem_type == 0) ? Color{0.98f, 0.12f, 0.18f}
                                : (gem_type == 1) ? Color{0.12f, 0.95f, 0.48f}
                                                  : Color{0.18f, 0.48f, 1.00f};
                    col = lerp_col(col, gem_c * (0.75f + 0.55f * spec), 0.85f);
                }

                cv.set_px(x, y, col);
            }
        });
    };

    // 1) Far background shadow dunes + Midground gold mountain BEHIND the Stone Altar
    draw_mound_layer(H * 0.84f, 20.5f, 0.48f, -0.04f, 0.62f, 1.3f, water_y);
    draw_mound_layer(H * 0.89f, 13.2f, 0.46f,  0.02f, 0.94f, 4.7f, water_y);

    // 2) Carved Stone Aztec Pedestal & Overflowing Chest of Cortez prominently in center!
    {
        float ped_y = H * 0.790f;
        float ped_w = 20.0f * sc, ped_h = 8.8f * sc;
        Color stone_dark = lerp_col({0.14f, 0.11f, 0.09f}, {0.04f, 0.13f, 0.14f}, curse * 0.8f);
        Color stone_hi   = lerp_col({0.34f, 0.27f, 0.20f}, {0.14f, 0.36f, 0.38f}, curse * 0.8f);
        // Stepped stone altar block
        std::vector<std::pair<float,float>> ped = {
            {cx - ped_w * 0.85f, ped_y},
            {cx + ped_w * 0.85f, ped_y},
            {cx + ped_w * 1.12f, ped_y + ped_h},
            {cx - ped_w * 1.12f, ped_y + ped_h},
        };
        cv.fill_poly(ped, stone_dark, 0.98f);
        cv.draw_thick_line(cx - ped_w * 0.85f, ped_y, cx + ped_w * 0.85f, ped_y, std::max(1.0f, 1.3f * sc), stone_hi, 0.9f);
        // Carved Aztec relief band on pedestal
        for (int k = -4; k <= 4; ++k) {
            float gx = cx + k * 3.1f * sc;
            cv.draw_thick_line(gx, ped_y + 2.0f * sc, gx, ped_y + 5.0f * sc, std::max(0.8f, 1.0f * sc), stone_hi, 0.55f);
        }

        // Open Stone/Iron-bound Chest of Cortez overflowing with glowing gold!
        float ch_w = 12.2f * sc, ch_h = 6.2f * sc;
        float ch_top = ped_y - ch_h;
        Color wood_dk = lerp_col({0.18f, 0.10f, 0.05f}, {0.05f, 0.14f, 0.14f}, curse * 0.75f);
        Color iron_c  = lerp_col({0.58f, 0.44f, 0.18f}, {0.22f, 0.62f, 0.56f}, curse * 0.7f);

        // Open hinged chest lid tilted back behind the mound of gold
        std::vector<std::pair<float,float>> lid = {
            {cx - ch_w * 0.96f, ch_top - 4.8f * sc},
            {cx + ch_w * 0.96f, ch_top - 4.8f * sc},
            {cx + ch_w * 0.88f, ch_top + 0.5f * sc},
            {cx - ch_w * 0.88f, ch_top + 0.5f * sc},
        };
        cv.fill_poly(lid, wood_dk * 0.78f, 0.98f);
        cv.draw_thick_line(cx - ch_w * 0.96f, ch_top - 4.8f * sc, cx + ch_w * 0.96f, ch_top - 4.8f * sc,
                           std::max(1.0f, 1.2f * sc), iron_c, 0.95f);

        // Overflowing radiant pile of Aztec coins heaped inside & spilling over chest lip!
        Color chest_glow = lerp_col({1.0f, 0.82f, 0.22f}, {0.22f, 1.0f, 0.78f}, curse);
        cv.glow_circle(cx, ch_top - 1.0f * sc, 16.0f * sc, chest_glow, 0.35f + 0.25f * curse);
        for (int c_i = -10; c_i <= 10; ++c_i) {
            float u = float(c_i) / 10.0f;
            float hx = cx + u * ch_w * 0.88f;
            float hy = ch_top - (1.0f - u * u) * 3.4f * sc;
            cv.fill_circle(hx, hy, (1.8f + (1.0f - std::fabs(u)) * 1.1f) * sc,
                           lerp_col(gold_rich, gold_bright, 0.45f + 0.45f * std::cos(u * 2.2f)), 0.98f);
        }

        // Chest front body with riveted brass/gold bands & skull lockplate
        std::vector<std::pair<float,float>> body = {
            {cx - ch_w, ch_top},
            {cx + ch_w, ch_top},
            {cx + ch_w * 0.94f, ped_y + 0.4f * sc},
            {cx - ch_w * 0.94f, ped_y + 0.4f * sc},
        };
        cv.fill_poly(body, wood_dk, 1.0f);
        cv.draw_thick_line(cx - ch_w, ch_top, cx + ch_w, ch_top, std::max(1.0f, 1.3f * sc), iron_c, 1.0f);
        cv.draw_thick_line(cx - ch_w * 0.94f, ped_y, cx + ch_w * 0.94f, ped_y, std::max(0.9f, 1.1f * sc), iron_c, 0.95f);
        for (float bx : {-0.75f, -0.35f, 0.35f, 0.75f}) {
            cv.draw_thick_line(cx + ch_w * bx, ch_top, cx + ch_w * bx * 0.95f, ped_y,
                               std::max(0.9f, 1.2f * sc), iron_c, 0.95f);
        }
        // Ornate lockplate center
        cv.fill_circle(cx, ch_top + 2.4f * sc, 1.7f * sc, gold_bright, 0.98f);
        cv.fill_circle(cx, ch_top + 2.4f * sc, 0.7f * sc, {0.05f, 0.03f, 0.02f}, 0.98f);

        // Cascading golden stream spilling out the left & right corners of the chest!
        for (int side = -1; side <= 1; side += 2) {
            for (int k = 0; k < 6; ++k) {
                float fk = float(k) / 5.0f;
                float sx = cx + side * (ch_w * 0.72f + fk * 4.5f * sc);
                float sy = ch_top + 0.5f * sc + fk * (ped_h + ch_h) * 0.85f;
                cv.fill_circle(sx, sy, (1.3f + fk * 0.6f) * sc, lerp_col(gold_bright, gold_rich, fk * 0.6f), 0.96f);
            }
        }
    }

    // 3) Foreground flanking gold dunes framing the left & right of the altar without burying the Chest of Cortez!
    draw_mound_layer(H * 0.925f, 8.8f, 0.34f, -0.33f, 1.06f, 9.1f, water_y);
    draw_mound_layer(H * 0.925f, 9.2f, 0.34f,  0.34f, 1.08f, 13.4f, water_y);

    // 4) Iconic Pirate Artifacts nestled into the gold mounds (chalices, crown, cutlass, pearl strand, gems!)
    // Left ornate golden chalice (tilted in the coins)
    {
        float gx = W * 0.24f, gy = H * 0.805f;
        std::vector<std::pair<float,float>> cup = {
            {gx - 2.6f*sc, gy - 4.2f*sc}, {gx + 2.2f*sc, gy - 3.4f*sc},
            {gx + 1.0f*sc, gy - 0.5f*sc}, {gx - 1.4f*sc, gy - 0.9f*sc}
        };
        cv.fill_poly(cup, gold_rich, 0.98f);
        cv.draw_thick_line(gx - 2.6f*sc, gy - 4.2f*sc, gx + 2.2f*sc, gy - 3.4f*sc, std::max(0.9f, 1.1f*sc), gold_bright, 1.0f);
        cv.draw_thick_line(gx - 0.2f*sc, gy - 0.7f*sc, gx - 0.8f*sc, gy + 2.6f*sc, std::max(1.0f, 1.2f*sc), gold_bronze, 1.0f);
        cv.draw_thick_line(gx - 2.8f*sc, gy + 2.4f*sc, gx + 1.4f*sc, gy + 3.0f*sc, std::max(1.0f, 1.2f*sc), gold_rich, 1.0f);
        cv.fill_circle(gx - 0.2f*sc, gy - 2.2f*sc, 0.95f*sc, {0.98f, 0.12f, 0.20f}, 0.98f); // ruby inset
    }
    // Right gilded goblet + tilted pirate cutlass thrust into the treasure!
    {
        float sx = W * 0.76f, sy = H * 0.80f;
        // Steel blade jutting diagonally out of the gold
        Color steel_lo = lerp_col({0.58f, 0.62f, 0.70f}, {0.32f, 0.75f, 0.78f}, curse * 0.55f);
        Color steel_hi = {0.95f, 0.98f, 1.00f};
        cv.draw_thick_line(sx, sy + 2.5f*sc, sx + 9.5f*sc, sy - 11.5f*sc, std::max(1.2f, 1.7f*sc), steel_lo, 0.98f);
        cv.draw_thick_line(sx + 0.5f*sc, sy + 2.0f*sc, sx + 9.8f*sc, sy - 11.2f*sc, std::max(0.7f, 0.75f*sc), steel_hi, 0.90f);
        // Brass basket hilt & grip
        cv.draw_thick_line(sx + 5.8f*sc, sy - 10.2f*sc, sx + 11.6f*sc, sy - 6.6f*sc, std::max(1.1f, 1.5f*sc), gold_bright, 0.98f);
        cv.draw_thick_line(sx + 9.4f*sc, sy - 11.4f*sc, sx + 12.2f*sc, sy - 15.0f*sc, std::max(1.2f, 1.7f*sc), {0.32f, 0.16f, 0.06f}, 0.98f);
        cv.fill_circle(sx + 12.4f*sc, sy - 15.2f*sc, 1.15f*sc, gold_bright, 0.98f);
    }
    // Jeweled Royal Crown resting prominently on the left-center slope
    {
        float kx = W * 0.36f, ky = H * 0.835f;
        std::vector<std::pair<float,float>> crown = {
            {kx - 4.2f*sc, ky + 1.2f*sc},
            {kx - 4.6f*sc, ky - 2.6f*sc},
            {kx - 2.2f*sc, ky - 0.6f*sc},
            {kx,           ky - 3.6f*sc},
            {kx + 2.2f*sc, ky - 0.6f*sc},
            {kx + 4.6f*sc, ky - 2.6f*sc},
            {kx + 4.2f*sc, ky + 1.2f*sc},
        };
        cv.fill_poly(crown, gold_bright, 0.98f);
        cv.draw_thick_line(kx - 4.2f*sc, ky + 0.9f*sc, kx + 4.2f*sc, ky + 0.9f*sc, std::max(1.0f, 1.3f*sc), gold_bronze, 0.95f);
        cv.fill_circle(kx, ky - 0.2f*sc, 1.0f*sc, {0.98f, 0.10f, 0.22f}, 0.98f);
        cv.fill_circle(kx - 2.4f*sc, ky - 0.1f*sc, 0.8f*sc, {0.14f, 0.95f, 0.45f}, 0.98f);
        cv.fill_circle(kx + 2.4f*sc, ky - 0.1f*sc, 0.8f*sc, {0.18f, 0.52f, 1.00f}, 0.98f);
    }
    // Draped Pearl Necklace & Ornate Chalice on right-center slope
    {
        float px0 = W * 0.61f, py0 = H * 0.825f;
        for (int p_i = 0; p_i < 9; ++p_i) {
            float u = float(p_i) / 8.0f;
            float px = px0 + (u - 0.5f) * 11.0f * sc;
            float py = py0 + std::sin(u * PI) * 3.4f * sc;
            cv.fill_circle(px, py, 0.85f * sc, lerp_col({0.95f, 0.92f, 0.84f}, {0.72f, 1.0f, 0.95f}, curse * 0.5f), 0.96f);
        }
    }

    // 5) Crisp Foreground Individual Gold Coins & Animated 4-Point Specular Star Glints!
    Rng trng(8821u);
    for (int i = 0; i < 65; ++i) {
        float fx = trng.range(0.06f, 0.94f);
        float gx = fx * W;
        float dist_c = std::fabs(fx - 0.50f);
        float gy = H * trng.range(0.79f + dist_c * 0.10f, 0.885f);
        float cr = trng.range(0.85f, 1.55f) * sc;
        float ph = trng.range(0.0f, 6.28f);
        float tw = 0.5f + 0.5f * std::sin(t * trng.range(2.2f, 4.8f) + ph);
        cv.fill_circle(gx, gy, cr, lerp_col(gold_bronze, gold_rich, 0.35f + 0.65f * tw), 0.92f);
        cv.fill_circle(gx - cr * 0.25f, gy - cr * 0.25f, cr * 0.45f, gold_bright, 0.70f * tw);
    }
    // High-impact twinkling 4-point star glints across the hoard & chest!
    const float glint_pos[14][3] = {
        {0.50f, 0.675f, 0.0f}, {0.46f, 0.695f, 1.1f}, {0.54f, 0.695f, 2.3f},
        {0.36f, 0.815f, 0.7f}, {0.24f, 0.785f, 1.9f}, {0.77f, 0.725f, 3.1f},
        {0.62f, 0.835f, 4.2f}, {0.18f, 0.845f, 2.8f}, {0.84f, 0.835f, 5.1f},
        {0.42f, 0.775f, 3.7f}, {0.58f, 0.770f, 0.4f}, {0.30f, 0.855f, 4.9f},
        {0.70f, 0.850f, 1.5f}, {0.50f, 0.810f, 2.6f},
    };
    Color glint_col = lerp_col({1.0f, 0.96f, 0.72f}, {0.72f, 1.0f, 0.94f}, curse * 0.75f);
    for (int g = 0; g < 14; ++g) {
        float pulse = std::pow(0.5f + 0.5f * std::sin(t * 3.1f + glint_pos[g][2]), 4.0f);
        if (pulse > 0.18f) {
            draw_star_glint(cv, W * glint_pos[g][0], H * glint_pos[g][1],
                            (1.5f + 1.9f * pulse) * sc, glint_col, pulse * 0.85f);
        }
    }

    // 6) Underground Cavern Lagoon in the immediate foreground with perspective aperiodic gold/emerald shimmer!
    int wy0 = std::max(0, int(water_y));
    for (int y = wy0; y < H; ++y) {
        float fy = float(y - wy0) / std::max(1.0f, float(H - wy0));
        float p_depth = std::pow(fy + 0.12f, 0.55f);
        float r_row = std::pow(fy + 0.04f, 0.52f) * 18.0f;
        Color water_base = lerp_col(lerp_col({0.05f, 0.03f, 0.015f}, {0.01f, 0.06f, 0.07f}, curse),
                                    lerp_col({0.02f, 0.012f, 0.008f}, {0.005f, 0.03f, 0.04f}, curse), fy);
        Color ref_c = lerp_col({0.95f, 0.68f, 0.16f}, {0.22f, 0.95f, 0.82f}, curse * 0.82f);
        for (int x = 0; x < W; ++x) {
            float ux = float(x) / std::max(0.35f, sc);
            float n_rip = vnoise2(ux * 0.11f / p_depth + 6.1f, r_row - t * 0.70f);
            float n_glt = vnoise2(ux * 0.25f / p_depth - t * 0.25f + 14.9f, r_row * 1.6f + t * 0.50f);
            float center_gl = std::exp(-std::pow((float(x) - cx) / (W * (0.28f + fy * 0.15f)), 2.0f));
            float band = smoothstep(0.38f, 0.80f, n_rip * 0.55f + n_glt * 0.55f);
            float ref_amt = center_gl * (0.14f + 0.58f * band) * (1.0f - fy * 0.40f);
            float edge = (y - wy0 <= 1) ? 0.30f : 0.0f;
            cv.set_px(x, y, water_base * (0.86f + 0.28f * n_rip) + ref_c * (ref_amt + edge * (0.4f + 0.6f * center_gl)));
        }
    }
}

// AAA Kraken Tentacle Renderer: volumetric wet-skin shading, 3D cupped suckers, breach foam,
// visceral shock-whipping, scorching, limp death-buckling & independent physical submersion!
struct KrakenTentacle {
    float base_x, base_y, len, dir, phase, speed, thick;
    float curl_sign;   // +1 curls right, -1 curls left
    float depth_shade; // 0.65 (far background) -> 1.0 (foreground hero)
};

static void draw_kraken_tentacle(Canvas& cv, const KrakenTentacle& td,
                                 float cx, float cy, float sc, float t,
                                 float roar_amt, float rise, float l_flash,
                                 float blast_shock, float agony_thrash, float collapse,
                                 float limb_sink, float scorch, float impact_sil,
                                 float sever_frac = 1.0f, float droop_scale = 1.0f,
                                 float collar_phase = 0.0f) {
    // Physical plunge beneath waterline: never alpha-ghost!
    if (limb_sink >= 1.25f) return;

    const float sink_px = limb_sink * (td.len * 0.84f + 12.0f) * sc;
    const float bx = cx + td.base_x * sc;
    const float by = cy + td.base_y * sc;

    // Subtle flat whitewater breach wisps at waterline socket (fade out early as limb sinks; smooth phase!)
    const float foam_r = td.thick * sc * (1.45f + 0.38f * agony_thrash + 0.28f * std::sin(t * 6.0f + td.phase));
    const Color collar_c = lerp_col({0.76f, 0.91f, 0.98f}, {0.95f, 0.98f, 1.0f}, clampf(agony_thrash, 0.0f, 1.0f));
    const float collar_a = (0.48f + 0.26f * agony_thrash) * clampf(rise * 1.15f, 0.0f, 1.0f)
                         * (1.0f - smoothstep(0.28f, 0.85f, limb_sink));
    if (collar_a > 0.02f) {
        for (int f_i = 0; f_i < 7; ++f_i) {
            float ang = float(f_i) * (2.0f * PI / 7.0f) + collar_phase + td.phase;
            float fx = bx + std::cos(ang) * foam_r * 0.92f;
            float fy = by + std::sin(ang) * foam_r * 0.34f;
            float seg_w = (1.6f + 0.75f * std::sin(t * 7.5f + f_i)) * sc;
            float seg_h = (0.55f + 0.25f * agony_thrash) * sc;
            Color fc = (f_i % 3 == 0 && scorch > 0.25f) ? Color{0.10f, 0.05f, 0.11f} : collar_c;
            cv.draw_thick_line(fx - seg_w * 0.5f, fy, fx + seg_w * 0.5f, fy, seg_h, fc, collar_a * 0.82f);
        }
    }

    Color skin_abyss = Color{0.055f, 0.020f, 0.055f} * td.depth_shade;
    Color skin_dark  = Color{0.15f,  0.048f, 0.125f} * td.depth_shade;
    Color skin_mid   = Color{0.34f,  0.105f, 0.195f} * td.depth_shade;
    Color skin_hi    = Color{0.62f,  0.25f,  0.34f}  * td.depth_shade + Color{0.32f, 0.44f, 0.58f} * (l_flash * 0.7f);
    Color wet_spec   = lerp_col({0.78f, 0.52f, 0.62f}, {0.92f, 0.96f, 1.0f}, 0.35f + 0.65f * l_flash);
    Color sucker_rim = Color{0.54f, 0.24f, 0.28f} * td.depth_shade;
    Color sucker_cup = Color{0.88f, 0.66f, 0.58f} * td.depth_shade;
    Color sucker_pit = Color{0.14f, 0.04f, 0.06f} * td.depth_shade;
    Color bio_vein   = {1.0f, 0.32f, 0.12f};

    // Soot / blast-burn darkening nearest the mantle explosion
    if (scorch > 0.01f) {
        float dist_k = clampf(1.0f - (std::fabs(td.base_x) - 18.0f) / 76.0f, 0.25f, 1.0f);
        float sb = clampf(scorch * dist_k * 0.72f, 0.0f, 0.78f);
        skin_dark  = lerp_col(skin_dark,  {0.055f, 0.025f, 0.028f}, sb);
        skin_mid   = lerp_col(skin_mid,   {0.16f,  0.048f, 0.052f}, sb);
        sucker_cup = lerp_col(sucker_cup, {0.42f,  0.28f,  0.24f},  sb * 0.65f);
    }
    // True darkened impact silhouette matching the head (near-black flesh, crisp rim only!)
    if (impact_sil > 0.05f) {
        skin_abyss = lerp_col(skin_abyss, {0.010f, 0.004f, 0.008f}, impact_sil);
        skin_dark  = lerp_col(skin_dark,  {0.022f, 0.008f, 0.014f}, impact_sil);
        skin_mid   = lerp_col(skin_mid,   {0.048f, 0.014f, 0.020f}, impact_sil);
        skin_hi    = lerp_col(skin_hi,    {0.96f,  0.46f,  0.14f},  impact_sil * 0.85f);
        wet_spec   = lerp_col(wet_spec,   {1.0f,   0.92f,  0.66f},  impact_sil * 0.90f);
        sucker_rim = lerp_col(sucker_rim, {0.08f,  0.022f, 0.024f}, impact_sil * 0.88f);
        sucker_cup = lerp_col(sucker_cup, {0.16f,  0.045f, 0.038f}, impact_sil * 0.86f);
        sucker_pit = lerp_col(sucker_pit, {0.015f, 0.005f, 0.006f}, impact_sil * 0.90f);
    }

    const float side_sgn = (td.base_x < 0.0f) ? -1.0f : 1.0f;
    float px = bx + side_sgn * blast_shock * 6.5f * sc;
    float py = by + (1.0f - rise) * 42.0f * sc + sink_px;
    const int SEGS = 28;
    const int DRAW_SEGS = std::clamp(int(std::round(SEGS * sever_frac)), 6, SEGS);

    float sx[SEGS + 1], sy[SEGS + 1], sr[SEGS + 1], nx_v[SEGS + 1], ny_v[SEGS + 1];
    sx[0] = px; sy[0] = py;
    for (int s = 0; s < DRAW_SEGS; ++s) {
        float f = float(s) / SEGS;
        // Electrocuted rigid stretch on blast impact, then sag/limp buckle during death collapse!
        float len_mul = (0.86f + 0.26f * roar_amt + 0.22f * blast_shock - 0.16f * collapse) * (0.45f + 0.55f * rise);
        float seg_len = (td.len * sc / SEGS) * std::max(0.45f, len_mul);

        // Normal sinuous swim
        float wave = std::sin(t * td.speed + td.phase - f * 4.8f) * (0.38f + f * 0.92f)
                   + std::cos(t * (td.speed * 0.57f) + td.phase * 1.4f - f * 2.5f) * (0.18f + f * 0.36f);
        // Explosive radial outward recoil whip straight away from the exploding mantle!
        float shock_splay = side_sgn * blast_shock * (0.55f + f * 0.95f);
        // Violent uncoordinated spasming flails after detonations
        float spasm = agony_thrash * (1.0f - 0.70f * collapse) * 0.62f * (
            std::sin(t * (9.0f + td.speed * 1.1f) + td.phase * 2.7f - f * 6.2f) * (0.55f + f * 1.15f)
            + std::cos(t * 15.0f + td.phase * 4.1f + f * 3.6f) * (0.28f + f * 0.62f)
        );
        // Dying limbs buckle heavily outward/downward like wet heavy rope losing muscle tone
        float droop = side_sgn * collapse * (0.48f + f * f * 1.55f) * droop_scale;

        float curl = td.dir + wave * (1.0f - collapse * 0.6f) + shock_splay + spasm + droop;
        if (f > 0.56f) {
            float cf = (f - 0.56f) / 0.44f;
            float tip_tight = 1.0f - blast_shock * 0.72f + agony_thrash * 0.35f * std::sin(t * 10.0f + td.phase);
            curl += td.curl_sign * cf * cf * (3.2f + 1.1f * roar_amt) * tip_tight;
        }
        float dx = std::sin(curl) * seg_len;
        float dy = -std::cos(curl) * seg_len;
        sx[s + 1] = sx[s] + dx;
        sy[s + 1] = sy[s] + dy;
        float len = std::max(0.001f, std::sqrt(dx * dx + dy * dy));
        nx_v[s] = dy / len;
        ny_v[s] = -dx / len;
        sr[s] = td.thick * sc * (1.08f * std::pow(std::max(0.0f, 1.0f - f), 0.78f) + 0.08f);
    }
    nx_v[DRAW_SEGS] = nx_v[DRAW_SEGS - 1];
    ny_v[DRAW_SEGS] = ny_v[DRAW_SEGS - 1];
    sr[DRAW_SEGS]   = (sever_frac < 0.99f) ? sr[DRAW_SEGS - 1] * 0.85f : td.thick * sc * 0.12f;

    float light_side = side_sgn;

    // Pass 1A: Continuous full-spine abyssal shadow silhouette
    for (int s = 0; s < DRAW_SEGS; ++s) {
        cv.draw_thick_line(sx[s], sy[s], sx[s + 1], sy[s + 1], sr[s] * 2.18f, skin_abyss, 0.98f);
    }
    // Pass 1B: Continuous muscular flesh core
    for (int s = 0; s < DRAW_SEGS; ++s) {
        float f = float(s) / SEGS;
        float r0 = sr[s], r1 = sr[s + 1];
        float mottle = 0.5f + 0.5f * std::sin(f * 18.0f + td.phase * 3.0f);
        Color body_c = lerp_col(skin_dark, skin_mid, 0.28f + 0.52f * f + 0.16f * mottle);
        // Subtle warm firelight bounce strictly near the exploding mantle root (suppressed on silhouette frames!)
        if (blast_shock > 0.05f && impact_sil < 0.45f && f < 0.38f) {
            float bg = (1.0f - f / 0.38f) * blast_shock * (1.0f - impact_sil);
            body_c = body_c + Color{0.92f, 0.30f, 0.05f} * (bg * 0.36f);
        }
        float ox0 = nx_v[s] * r0 * 0.15f * light_side, oy0 = ny_v[s] * r0 * 0.15f * light_side;
        float ox1 = nx_v[s + 1] * r1 * 0.15f * light_side, oy1 = ny_v[s + 1] * r1 * 0.15f * light_side;
        cv.draw_thick_line(sx[s] + ox0, sy[s] + oy0, sx[s + 1] + ox1, sy[s + 1] + oy1, r0 * 1.72f, body_c, 1.0f);
    }
    // Pass 1C: Wet highlight ridge (razor-thin outer edge rim during impact_sil, NO hot-dog spine stripe!)
    for (int s = 0; s < DRAW_SEGS; ++s) {
        float r0 = sr[s], r1 = sr[s + 1];
        float rim_off = lerpf(0.42f, 0.80f, impact_sil);
        float hi_w    = std::max(0.55f, r0 * lerpf(0.52f, 0.22f, impact_sil));
        float hx0 = nx_v[s] * r0 * rim_off * light_side, hy0 = ny_v[s] * r0 * rim_off * light_side;
        float hx1 = nx_v[s + 1] * r1 * rim_off * light_side, hy1 = ny_v[s + 1] * r1 * rim_off * light_side;
        cv.draw_thick_line(sx[s] + hx0, sy[s] + hy0, sx[s + 1] + hx1, sy[s + 1] + hy1,
                           hi_w, skin_hi, lerpf(0.68f, 0.90f, impact_sil));
        if (impact_sil < 0.25f) {
            cv.draw_thick_line(sx[s] + hx0 * 1.12f, sy[s] + hy0 * 1.12f, sx[s + 1] + hx1 * 1.12f, sy[s + 1] + hy1 * 1.12f,
                               std::max(0.45f, r0 * 0.18f), wet_spec,
                               clampf(0.34f + 0.50f * l_flash + 0.22f * blast_shock, 0.0f, 0.92f));
        }
        if (impact_sil < 0.20f && (roar_amt > 0.10f || agony_thrash > 0.25f) && (s % 4 == 2) && s < DRAW_SEGS - 3) {
            cv.glow_circle(sx[s] + hx0 * 0.4f, sy[s] + hy0 * 0.4f, r0 * 0.82f, bio_vein,
                           std::max(roar_amt * 0.26f, agony_thrash * 0.14f) * (1.0f - impact_sil));
        }
    }

    // Blasted/severed ragged charred stump cap if a limb got blown short!
    if (sever_frac < 0.99f) {
        float ex = sx[DRAW_SEGS], ey = sy[DRAW_SEGS], er = sr[DRAW_SEGS];
        cv.fill_circle(ex, ey, er * 1.15f, {0.06f, 0.015f, 0.018f}, 1.0f);
        cv.fill_circle(ex, ey, er * 0.72f, lerp_col({0.52f, 0.08f, 0.10f}, {1.0f, 0.42f, 0.08f}, clampf(blast_shock + 0.25f, 0.0f, 1.0f)), 0.95f);
        cv.glow_circle(ex, ey, er * 2.2f, {1.0f, 0.32f, 0.06f}, clampf(blast_shock * 0.85f + 0.20f, 0.0f, 1.0f));
    }

    // Pass 2: Twin rows of 3D cupped suckers along the inner grasping surface
    for (int s = 2; s < DRAW_SEGS - 1; s += 2) {
        float r0 = sr[s];
        if (r0 < 0.75f) continue;
        float mx = (sx[s] + sx[s + 1]) * 0.5f;
        float my = (sy[s] + sy[s + 1]) * 0.5f;
        float side_in = -light_side;
        for (int row = 0; row < 2; ++row) {
            float off_n = (row == 0 ? 0.58f : 0.30f) * r0 * side_in;
            float off_t = (row == 0 ? 0.0f  : 0.45f) * r0;
            float tx = (sx[s + 1] - sx[s]), ty = (sy[s + 1] - sy[s]);
            float tl = std::max(0.001f, std::sqrt(tx * tx + ty * ty));
            float px_s = mx + nx_v[s] * off_n + (tx / tl) * off_t;
            float py_s = my + ny_v[s] * off_n + (ty / tl) * off_t;
            float srad = std::max(0.65f, r0 * (row == 0 ? 0.36f : 0.28f));
            cv.fill_circle(px_s, py_s, srad * 1.25f, sucker_rim, 0.92f);
            cv.fill_circle(px_s, py_s, srad * 0.90f, sucker_cup, 0.95f);
            if (srad > 1.0f) {
                cv.fill_circle(px_s, py_s, srad * 0.42f, sucker_pit, 0.96f);
            }
        }
    }
}

// Show timeline in seconds. gen_audio.py reads this block, so picture and score share the same beats.
namespace tl {
constexpr float HIT1 = 62.50f;        // detonation #1
constexpr float HIT2 = 62.72f;        // detonation #2
constexpr float HEARTBEAT[5] = {63.75f, 64.65f, 65.75f, 67.35f, 69.05f}; // slowing; embers pulse in the throat
constexpr float TOPPLE = 64.60f;      // the wreck starts to tip over (lightning + thunder)
constexpr float PLUNGE = 66.70f;      // the head slams into the sea
constexpr float HEAD_GONE = 69.20f;   // the crown has slid under
constexpr float ARM_FALL[8] = {65.30f, 66.00f, 63.90f, 64.40f, 67.10f, 65.70f, 64.90f, 66.50f}; // bg 0..5, fg left, fg right
constexpr float ARM_DROP = 1.10f;     // seconds from giving way to hitting the water
constexpr float BUBBLES[3] = {69.20f, 69.55f, 69.85f}; // last air breaking the surface
constexpr float CLAW_SINK = 69.00f;   // the last claw starts to slip
constexpr float CLAW_GONE = 70.10f;   // and is under
constexpr float ACT6 = 71.00f;
constexpr float ACT7 = 82.00f;
constexpr float END = 91.50f;
}

struct KrakenState {
    float roar_amt       = 0.0f;
    float rise           = 1.0f;
    float l_flash        = 0.0f;
    float blast_flinch   = 0.0f;  // lingering stun recoil
    float inner_blast    = 0.0f;  // 0..1.3 internal fire intensity
    float jaw_open_boost = 0.0f;
    float chomp          = 0.0f;  // 0..1 jaws clamping violently shut
    float bulge          = 0.0f;  // 0..1 swallowed barrel bulge inflating throat/mantle
    float bulge_pos      = 0.0f;  // 0=mouth -> 1=deep mantle/stomach
    float lunge          = 0.0f;  // 0..1 snapping toward Black Pearl to snatch barrel
    float eye_shock      = 0.0f;  // 0..1 terrified wide-eyed pinpoint pupil reaction
    float choke_tremor   = 0.0f;  // pre-detonation spasm tremor
    float gill_vent      = 0.0f;  // 0..1 turbulent pressurized flame/steam gill blowout
    float drool_amt      = 0.0f;  // 0..1 thick glossy saliva strands stretching across jaws
    float suction        = 0.0f;  // 0..1 vacuum vortex streaks spiraling into throat
    float target_dx      = -1.0f; // normalized direction toward incoming bomb/ship
    float target_dy      = 0.25f;

    // --- Visceral Blast Reaction & Physical Death State (NO ghost alpha fade!) ---
    float impact_sil     = 0.0f;  // 0..1 2-frame stark detonation impact silhouette
    float blast_shock    = 0.0f;  // 0..1 crisp radial recoil spike right on booms
    float inflate        = 0.0f;  // -0.22 (deflated wreck) .. +0.44 (pressurized bloat)
    float head_tilt      = 0.0f;  // radians: violent backward/sideways whiplash rotation
    float recoil_x       = 0.0f;  // px*sc offset whipping away from Pearl/boom
    float recoil_y       = 0.0f;  // px*sc offset kicking UP then slamming DOWN
    float head_sink      = 0.0f;  // 0..1.3 physical plunge straight beneath boiling waterline
    float rupture        = 0.0f;  // 0..1 permanent torn-open mantle crown cracks & craters
    float scorch         = 0.0f;  // 0..1 permanent blast soot/charring across flesh & eyes
    float agony          = 0.0f;  // 0..1 brow flip (angry -> panicked scream) & unhinged jaw
    float eye_roll       = 0.0f;  // 0..1 blind rolled-back milky-scorched eyes after boom #2
    float jaw_unhinge    = 0.0f;  // 0..1 asymmetrical twisted blown-wide jaw
    float agony_thrash   = 0.0f;  // 0..1 chaotic tentacle flailing / whipping
    float death_collapse = 0.0f;  // 0..1 life leaving the head (stops the tremor)
    float bg_falls[6]    = {0,0,0,0,0,0}; // 0..1 limp fall of each arm
    float fg_falls[3]    = {0,0,0};
    int   teeth_damage   = 0;     // 0=intact, 1=boom1 snapped fangs, 2=boom2 shattered jaw
    bool  sever_on       = false; // blast #2 blows short chunks off two inner arms
    float bg_sinks[6]    = {0,0,0,0,0,0};
    float fg_sinks[3]    = {0,0,0};
    float head_y         = 0.0f; // canvas y of the head center, before the tremor
    float head_y_min     = -1e9f; // highest center position that keeps the crown below the title
    float collar_phase   = 0.0f; // smoothly integrated phase (prevents t * variable whip!)
};

// Computes concave maelstrom engulfment lip Y for any column x so Kraken vanishes *behind* boiling water!
// Vertical radius of the mantle; blast pressure bloats it mostly sideways so the crown keeps its headroom.
static inline float kraken_head_ry(float bulge, float inflate, float sc) {
    return (24.2f + bulge * 2.2f) * (1.0f + inflate * 0.12f - clampf(-inflate, 0.0f, 0.25f) * 0.6f) * sc;
}
static inline float kraken_head_rx(float bulge, float inner_blast, float inflate, float sc) {
    return (20.8f + bulge * 3.8f + inner_blast * 2.4f) * (1.0f + inflate) * sc;
}
// Distance from the head's rotation center up to the top of the tilted, finned silhouette.
static inline float kraken_crown_h(float head_rx, float head_ry, float tilt) {
    return std::hypot(head_ry * 1.08f * std::cos(tilt), head_rx * 1.12f * std::sin(tilt));
}

static inline float kraken_waterline_y(float x, float cx, float cy, float sc, float t, float boil_amt) {
    float dx = (x - cx) / std::max(1.0f, 44.0f * sc);
    float bowl = -std::exp(-dx * dx * 1.25f) * 2.8f * sc;
    // Broad rolling swell contour + delicate ripple (zero jagged sawtooth spikes!)
    float roll = std::sin(x * 0.065f + t * 4.2f) * (0.65f + 0.55f * boil_amt) * sc
               + std::cos(x * 0.125f - t * 5.8f) * (0.30f + 0.25f * boil_amt) * sc;
    return cy + 19.6f * sc + bowl + roll;
}

static void draw_kraken_back(Canvas& cv, float cx, float cy, float sc, float t,
                             const KrakenState& ks) {
    // Only stop when completely swallowed beneath the waterline (never fade ghost-transparent!)
    if (ks.head_sink >= 1.25f) {
        bool any_bg = false;
        for (int k = 0; k < 6; ++k) if (ks.bg_sinks[k] < 1.25f) any_bg = true;
        if (!any_bg) return;
    }

    const float roar_amt     = ks.roar_amt;
    const float rise         = ks.rise;
    const float l_flash      = ks.l_flash;
    const float inner_blast  = ks.inner_blast;
    const float chomp        = clampf(ks.chomp, 0.0f, 1.0f);
    const float bulge        = clampf(ks.bulge, 0.0f, 1.0f);
    const float lunge        = clampf(ks.lunge, 0.0f, 1.0f);
    const float eye_shock    = clampf(ks.eye_shock, 0.0f, 1.0f);
    const float agony        = clampf(ks.agony, 0.0f, 1.0f);
    const float rupture      = clampf(ks.rupture, 0.0f, 1.0f);
    const float scorch       = clampf(ks.scorch, 0.0f, 1.0f);
    const float imp          = clampf(ks.impact_sil, 0.0f, 1.0f);

    // 6 massive towering background tentacles with independent shock/agony/sever/submerge!
    const KrakenTentacle bg_tents[6] = {
        {-64, 24, 52, -0.44f, 0.3f, 2.7f, 4.4f,  1.0f, 0.72f},
        {-42, 22, 66, -0.22f, 1.4f, 3.1f, 5.8f,  1.0f, 0.85f},
        {-19, 24, 58, -0.06f, 2.6f, 2.5f, 4.9f, -1.0f, 0.80f},
        { 19, 24, 60,  0.07f, 0.9f, 2.9f, 5.0f,  1.0f, 0.80f},
        { 43, 22, 68,  0.24f, 2.0f, 3.3f, 6.0f, -1.0f, 0.86f},
        { 65, 24, 51,  0.46f, 3.2f, 2.8f, 4.4f, -1.0f, 0.72f},
    };
    draw_in_bands(cv, [&] {
        for (int k = 0; k < 6; ++k) {
            float sev = (ks.sever_on && k == 2) ? 0.62f : (ks.sever_on && k == 3) ? 0.72f : 1.0f;
            draw_kraken_tentacle(cv, bg_tents[k], cx, cy, sc, t, roar_amt, rise, l_flash,
                                 ks.blast_shock, ks.agony_thrash, ks.bg_falls[k],
                                 ks.bg_sinks[k], scorch, imp, sev, 1.0f, ks.collar_phase);
        }
    });

    if (ks.head_sink >= 1.25f) return;

    // Colossal Armored Cephalopod Mantle / Head + Funnel Maw with full rigid-body whiplash & tilt!
    float maw_open  = std::max({roar_amt, ks.jaw_open_boost, ks.jaw_unhinge * 0.95f});
    const float alive = 1.0f - clampf(ks.death_collapse, 0.0f, 1.0f); // the tremor dies with the beast
    float trem_x    = (ks.choke_tremor * 0.85f + ks.blast_shock * 1.15f + agony * 0.35f) * alive * std::sin(t * 34.0f) * sc;
    float trem_y    = (ks.choke_tremor * 0.60f + ks.blast_shock * 0.95f + agony * 0.28f) * alive * std::cos(t * 41.0f) * sc;
    float hcx_w     = cx - lunge * 6.5f * sc + ks.recoil_x * sc + trem_x;
    float head_y_w  = std::max(ks.head_y + trem_y, ks.head_y_min);
    float maw_off_y = (15.5f - maw_open * 3.2f + chomp * 2.2f + ks.jaw_unhinge * 3.8f) * sc;

    // Head-local <-> world rotation around center of cranium (`(hcx_w, head_y_w)`)
    const float cs_t = std::cos(ks.head_tilt), sn_t = std::sin(ks.head_tilt);
    auto to_world = [&](float lx, float ly) -> std::pair<float,float> {
        return {hcx_w + lx * cs_t - ly * sn_t, head_y_w + lx * sn_t + ly * cs_t};
    };
    auto to_local = [&](float wx, float wy) -> std::pair<float,float> {
        float dx = wx - hcx_w, dy = wy - head_y_w;
        return {dx * cs_t + dy * sn_t, -dx * sn_t + dy * cs_t};
    };

    // Pressurized balloon bloat on blast -> rapid hollow collapse/deflation afterward!
    float head_rx = kraken_head_rx(bulge, inner_blast, ks.inflate, sc);
    float head_ry = kraken_head_ry(bulge, ks.inflate, sc);

    // 1) Per-pixel 3D Volumetric Armored Cranium / Finned Mantle
    //    (violent bloat/deflate, torn permanent rupture fissures, scorched flesh, 2-frame impact silhouette!)
    {
        float max_rad = std::max(head_rx, head_ry) * 1.72f;
        int x0 = std::max(0, int(hcx_w - max_rad));
        int x1 = std::min(cv.W - 1, int(hcx_w + max_rad));
        int y0 = std::max(0, int(head_y_w - max_rad * 1.15f));
        int y1 = std::min(cv.H - 1, int(head_y_w + max_rad * 1.25f));

        Color m_abyss = {0.042f, 0.014f, 0.048f};
        Color m_dark  = lerp_col({0.130f, 0.040f, 0.112f}, {0.048f, 0.022f, 0.026f}, scorch * 0.78f);
        Color m_mid   = lerp_col({0.305f, 0.092f, 0.180f}, {0.145f, 0.048f, 0.048f}, scorch * 0.76f);
        Color m_spec  = lerp_col({0.68f, 0.42f, 0.56f}, {0.90f, 0.96f, 1.0f}, 0.30f + 0.70f * l_flash);
        Color bio_c   = {1.0f, 0.34f, 0.10f};
        float bulge_dy = lerpf(0.32f, 0.85f, ks.bulge_pos);

        parallel_for(y0, y1 + 1, [&](int y) {
            for (int x = x0; x <= x1; ++x) {
                auto [lx, ly] = to_local(float(x) + 0.5f, float(y) + 0.5f);
                float dy = ly / std::max(1.0f, head_ry);
                float dx = lx / std::max(1.0f, head_rx);
                float b_env = bulge * std::exp(-std::pow((dy - bulge_dy) / 0.28f, 2.0f));
                // Asymmetrical blast dent / warped crown once ruptured
                float dent = rupture * 0.18f * std::sin(dx * 5.2f + 1.3f) * smoothstep(-0.25f, -0.95f, dy);
                float width_mod = 1.0f - 0.24f * clampf(-dy, 0.0f, 1.0f)
                                + 0.22f * std::exp(-std::pow((dy + 0.45f) * 3.0f, 2.0f))
                                + 0.24f * b_env
                                + ks.blast_shock * 0.12f * std::sin(dy * 9.0f + t * 22.0f)
                                - dent;
                float u = dx / std::max(0.35f, width_mod);
                float fin = std::exp(-std::pow((std::fabs(dx) - 0.95f) * 3.2f, 2.0f)
                                     - std::pow((dy + 0.55f) * 2.8f, 2.0f)) * 0.30f;
                float r2 = u * u + dy * dy * 0.86f - fin;
                if (r2 >= 1.0f) continue;

                // Permanent crown rupture chunk torn out near top-left after detonation #2!
                float tear_v = 0.0f;
                if (rupture > 0.05f) {
                    float t_ang = std::atan2(dy + 0.12f, dx * 1.1f);
                    float jag = vnoise2(t_ang * 4.5f + 3.1f, dy * 3.5f + 7.2f);
                    float crown_split = std::fabs(dx - 0.14f - std::sin(dy * 7.5f + 0.8f) * 0.08f);
                    float split_w = rupture * (0.045f + 0.12f * jag) * smoothstep(0.15f, -0.82f, dy);
                    if (crown_split < split_w && dy < -0.15f) {
                        tear_v = 1.0f - crown_split / std::max(0.005f, split_w);
                    }
                    // Notch eaten out of upper-right skull silhouette
                    if (rupture > 0.45f && dx > 0.25f && dy < -0.62f && (jag + r2 * 0.5f) > 1.08f) {
                        continue;
                    }
                }

                float edge_aa = clampf((1.0f - r2) * 8.0f, 0.0f, 1.0f);
                float nz = std::sqrt(std::max(0.02f, 1.0f - clampf(r2, 0.0f, 0.99f)));
                float ribs  = std::sin(u * 14.0f) * 0.14f + std::cos(dy * 12.0f + u * 6.0f) * 0.08f;
                float nx_n  = clampf(u * 0.85f + ribs * 0.6f, -1.0f, 1.0f);
                float ny_n  = clampf(dy * 0.72f - 0.20f - b_env * 0.28f, -1.0f, 1.0f);
                float ndotl = clampf(-nx_n * 0.30f - ny_n * 0.62f + nz * 0.68f, 0.0f, 1.2f);
                float rim   = std::pow(clampf(1.0f - nz, 0.0f, 1.0f), 2.6f) * (0.45f + 1.15f * l_flash);
                float spec  = std::pow(clampf(-nx_n * 0.25f - ny_n * 0.55f + nz * 0.80f, 0.0f, 1.0f), 14.0f);

                float shade = clampf(ndotl * 0.82f + ribs * 0.35f, 0.0f, 1.15f);
                Color col = (shade < 0.45f)
                    ? lerp_col(m_abyss, m_dark, shade / 0.45f)
                    : lerp_col(m_dark,  m_mid,  clampf((shade - 0.45f) / 0.65f, 0.0f, 1.0f));
                col = col + m_spec * (spec * (0.40f + 0.65f * l_flash) + rim * 0.48f);

                // Focused blast charring around the ruptured crown fissure, mouth collar & gill vents
                if (scorch > 0.05f) {
                    float grain = 0.65f * vnoise2(u * 9.5f + 5.2f, dy * 9.5f + 9.4f)
                                + 0.35f * vnoise2(u * 19.0f - 2.1f, dy * 19.0f + 3.7f);
                    float d_mouth = std::exp(-(u * u * 1.4f + (dy - 0.58f) * (dy - 0.58f) * 3.8f));
                    float d_crack = std::exp(-std::pow((dx - 0.14f) / 0.28f, 2.0f)) * smoothstep(0.10f, -0.75f, dy);
                    float d_gill  = std::exp(-std::pow((std::fabs(u) - 0.84f) / 0.28f, 2.0f) - std::pow((dy - 0.42f) / 0.32f, 2.0f));
                    float soot_m  = clampf((d_mouth * 0.62f + d_crack * 0.72f + d_gill * 0.58f) * (0.62f + 0.55f * grain) * scorch, 0.0f, 0.82f);
                    col = lerp_col(col, {0.035f, 0.015f, 0.018f}, soot_m);
                }

                // Pulsing bioluminescent war-stripes while roaring
                if (roar_amt > 0.08f && dy < 0.15f && scorch < 0.5f) {
                    float vein = std::pow(clampf(std::sin(std::fabs(u) * 16.0f - dy * 7.0f - t * 5.0f), 0.0f, 1.0f), 6.0f);
                    col = col + bio_c * (vein * roar_amt * 0.55f * (1.0f - std::fabs(u) * 0.5f));
                }

                // Razor-thin hairline magma fractures glowing through dark bruised flesh (zero giraffe spots!)
                float xray_str = clampf(b_env * 0.95f + inner_blast * 1.05f + rupture * 0.28f, 0.0f, 1.35f);
                if (xray_str > 0.03f) {
                    // Localized throat heat + crown-rupture heat mask (keeps cheeks dark & volumetric!)
                    float throat_m = std::exp(-(u * u * 2.2f + (dy - 0.46f) * (dy - 0.46f) * 3.8f));
                    float fissure_m = std::exp(-std::pow((dx - 0.14f) / 0.24f, 2.0f)) * smoothstep(0.18f, -0.78f, dy) * rupture;
                    float local_m = clampf(throat_m * 1.25f + fissure_m * 0.95f + b_env * 0.45f, 0.0f, 1.0f);

                    // Domain-warped high-frequency ridged noise -> sharp hairline splits radiating from maw/crown
                    float wx = u * 7.8f + (vnoise2(u * 3.2f + 1.1f, dy * 3.2f + 4.7f) - 0.5f) * 2.1f;
                    float wy = dy * 9.2f + (vnoise2(u * 3.2f - 2.3f, dy * 3.2f - 1.9f) - 0.5f) * 2.1f;
                    float r1 = 1.0f - std::fabs(vnoise2(wx + 1.9f, wy - (inner_blast > 0.1f ? t * 1.4f : 0.0f)) * 2.0f - 1.0f);
                    float r2 = 1.0f - std::fabs(vnoise2(wx * 1.85f + 9.4f, wy * 1.85f + 3.2f) * 2.0f - 1.0f);
                    float c1 = smoothstep(0.845f, 0.965f, r1);
                    float c2 = smoothstep(0.865f, 0.975f, r2) * 0.55f;
                    float crack = clampf((c1 + c2) * (0.28f + 0.72f * local_m), 0.0f, 1.0f);
                    float core_hot = crack * crack * clampf(inner_blast + 0.18f, 0.0f, 1.0f);
                    float flick = 0.80f + 0.20f * std::sin(t * 48.0f + dy * 9.0f);

                    Color sub_c = Color{0.92f, 0.20f, 0.03f} * (throat_m * (0.36f * inner_blast + 0.24f * b_env) * flick);
                    Color cr_c  = lerp_col({0.95f, 0.18f, 0.02f}, {1.0f, 0.92f, 0.44f}, core_hot) * (crack * xray_str * 1.15f * flick);
                    col = col + sub_c + cr_c;
                }

                // Torn open glowing rupture fissure running down the skull crown!
                if (tear_v > 0.01f) {
                    Color wound_c = lerp_col({0.20f, 0.015f, 0.02f}, {1.0f, 0.78f, 0.26f},
                                             clampf(tear_v * (0.35f + inner_blast * 1.1f), 0.0f, 1.0f));
                    col = lerp_col(col, wound_c, clampf(tear_v * 1.5f, 0.0f, 1.0f));
                }

                // Stark 2-frame impact silhouette inversion (pure blackened flesh + scorching incandescent rim!)
                if (imp > 0.04f) {
                    Color sil = (nz < 0.34f) ? Color{1.0f, 0.92f, 0.56f} : Color{0.03f, 0.008f, 0.012f};
                    col = lerp_col(col, sil, imp * (nz < 0.34f ? 0.96f : 0.88f));
                } else if (inner_blast > 0.05f && nz < 0.44f) {
                    float irim = (1.0f - nz / 0.44f);
                    col = col + Color{1.0f, 0.44f, 0.08f} * (irim * irim * inner_blast * 0.85f);
                }

                // 100% solid opaque inside silhouette (ONLY anti-aliased edge, ZERO ghost fade!)
                float bot_fade = 1.0f - smoothstep(0.76f, 1.05f, dy);
                cv.blend_px(x, y, col, edge_aa * (0.45f + 0.55f * bot_fade));
            }
        });
    }

    // 1.5) Torn Side Gill Blowout Craters + Turbulent Billowing Flame/Steam Plumes
    //      (Replaces flat orange paper triangles with organic pressurized bursts!)
    if (ks.gill_vent > 0.02f || rupture > 0.15f) {
        for (int s = -1; s <= 1; s += 2) {
            auto [gx, gy] = to_world(float(s) * head_rx * 0.82f, maw_off_y * 0.80f);
            // Permanent scorched gill tear crater once blown open
            float cr_r = (2.6f + 2.0f * rupture + 1.4f * ks.gill_vent) * sc;
            cv.fill_circle(gx, gy, cr_r * 1.15f, {0.04f, 0.012f, 0.015f}, 0.92f);
            // Narrow vertical tear, pointed at both ends, glowing from the pressure behind it
            std::vector<std::pair<float,float>> slit;
            for (int k = 0; k < 12; ++k) {
                float a = float(k) * (2.0f * PI / 12.0f);
                float ca = std::cos(a), sa = std::sin(a);
                slit.push_back(to_world(float(s) * head_rx * 0.82f + ca * std::fabs(ca) * cr_r * 0.30f,
                                        maw_off_y * 0.80f + sa * cr_r * 0.92f));
            }
            cv.fill_poly(slit, lerp_col({0.35f, 0.04f, 0.04f}, {1.0f, 0.46f, 0.08f}, clampf(ks.gill_vent, 0.0f, 1.0f)), 0.95f);

            if (ks.gill_vent > 0.02f) {
                const float gv = clampf(ks.gill_vent, 0.0f, 1.25f);
                // Keep left jet slightly shorter so it stays cleanly clear of the Black Pearl's masts!
                const float side_len = (s < 0) ? 0.68f : 0.96f;
                const float jlen = (15.0f + 20.0f * gv) * side_len * sc;
                const float jw0  = (2.2f + 1.5f * gv) * sc;
                const float fs   = float(s);

                // Continuous dark soot/steam outer exhaust ribbon curving upward with turbulence
                std::vector<std::pair<float,float>> soot_up, soot_lo;
                const int N_RIB = 9;
                for (int r_i = 0; r_i < N_RIB; ++r_i) {
                    float f = float(r_i) / float(N_RIB - 1);
                    float rx = gx + fs * (f * jlen * 1.28f);
                    float cy_r = gy - f * f * 8.2f * sc + std::sin(t * 22.0f - f * 7.5f + fs * 1.7f) * (0.7f + f * 2.4f) * sc;
                    float hw = jw0 * (0.85f + f * 1.55f) * (1.0f - smoothstep(0.68f, 1.0f, f) * 0.72f);
                    soot_up.push_back({rx, cy_r - hw});
                    soot_lo.push_back({rx, cy_r + hw});
                }
                std::vector<std::pair<float,float>> soot_poly = soot_up;
                for (int r_i = N_RIB - 1; r_i >= 0; --r_i) soot_poly.push_back(soot_lo[r_i]);
                cv.fill_poly(soot_poly, {0.10f, 0.06f, 0.07f}, clampf(gv * 0.62f, 0.0f, 0.68f));

                // Continuous jagged crimson-orange flame tongue tapering right out of the torn gill slit
                std::vector<std::pair<float,float>> fl_up, fl_lo;
                for (int r_i = 0; r_i < 8; ++r_i) {
                    float f = float(r_i) / 7.0f;
                    float rx = gx + fs * (f * jlen * 0.96f);
                    float wob = std::sin(t * 32.0f - f * 9.0f + fs * 2.3f) * (0.5f + f * 1.6f) * sc;
                    float root_env = smoothstep(0.0f, 0.18f, f);
                    float jag = (r_i == 0) ? 1.0f : ((r_i % 2 == 1) ? 1.24f : 0.76f);
                    float cy_f = gy - f * f * 4.2f * sc + wob * root_env;
                    float hw = jw0 * lerpf(0.28f, 1.0f, root_env) * (1.0f - f * 0.88f) * jag;
                    fl_up.push_back({rx, cy_f - hw});
                    fl_lo.push_back({rx, cy_f + hw});
                }
                std::vector<std::pair<float,float>> fl_poly = fl_up;
                for (int r_i = 7; r_i >= 0; --r_i) fl_poly.push_back(fl_lo[r_i]);
                cv.fill_poly(fl_poly, {1.0f, 0.28f, 0.04f}, clampf(gv * 0.92f, 0.0f, 0.96f));

                // Pointed lancet inner jet core tapered cleanly to a vertex inside the dark gill slit (zero flat edge!)
                std::vector<std::pair<float,float>> core_poly = {
                    {gx - fs * 0.35f * sc, gy},
                    {gx + fs * jlen * 0.10f, gy - jw0 * 0.38f},
                    {gx + fs * jlen * 0.26f, gy - jw0 * 0.44f},
                    {gx + fs * jlen * 0.50f, gy - jw0 * 0.20f + std::sin(t * 34.0f + fs) * 0.45f * sc},
                    {gx + fs * jlen * 0.72f, gy - 1.0f * sc + std::cos(t * 30.0f + fs) * 0.65f * sc},
                    {gx + fs * jlen * 0.50f, gy + jw0 * 0.18f},
                    {gx + fs * jlen * 0.26f, gy + jw0 * 0.40f},
                    {gx + fs * jlen * 0.10f, gy + jw0 * 0.36f}
                };
                cv.fill_poly(core_poly, {1.0f, 0.95f, 0.64f}, clampf(gv * 0.94f, 0.0f, 0.98f));

            }
        }
    }

    // 2) Deep Volumetric Abyssal Funnel Maw: rotated, unhinged asymmetrically & permanently chipped fangs!
    float squash_y = 1.0f - chomp * 0.72f;
    float widen_x  = 1.0f + chomp * 0.18f + bulge * 0.12f - ks.jaw_unhinge * 0.08f;
    float maw_rx   = (13.6f + maw_open * 5.2f + inner_blast * 3.8f) * widen_x * sc;
    float maw_ry   = std::max(3.2f * sc, (10.8f + maw_open * 5.0f + inner_blast * 3.4f + ks.jaw_unhinge * 4.5f) * squash_y * sc);
    auto [maw_xw, maw_yw] = to_world(0.0f, maw_off_y);

    {
        float mrad = std::max(maw_rx, maw_ry) * 1.48f;
        int x0 = std::max(0, int(maw_xw - mrad));
        int x1 = std::min(cv.W - 1, int(maw_xw + mrad));
        int y0 = std::max(0, int(maw_yw - mrad));
        int y1 = std::min(cv.H - 1, int(maw_yw + mrad));

        parallel_for(y0, y1 + 1, [&](int y) {
            for (int x = x0; x <= x1; ++x) {
                auto [lx, ly] = to_local(float(x) + 0.5f, float(y) + 0.5f);
                float dx = lx / std::max(1.0f, maw_rx);
                float dy = (ly - maw_off_y) / std::max(1.0f, maw_ry);
                // Asymmetric jaw twist when blown wide open in agony!
                float twist = ks.jaw_unhinge * (0.14f * std::sin(dx * 3.1f + 0.9f) + 0.12f * dx * dy);
                float r  = std::sqrt(dx * dx + dy * dy);
                float ang = std::atan2(dy, dx);
                float lip_n = (vnoise2(std::cos(ang) * 2.8f + 3.7f, std::sin(ang) * 2.8f + 8.1f) - 0.5f) * 2.0f;
                float lip_j = (vnoise2(std::cos(ang) * 7.2f + 1.1f + t * 0.6f, std::sin(ang) * 7.2f - 4.3f) - 0.5f) * 2.0f;
                float lip_amp = 0.055f + 0.075f * ks.blast_shock + 0.055f * ks.jaw_unhinge;
                float lip_wobble = 1.0f + twist + (0.64f * lip_n + 0.36f * lip_j) * lip_amp;
                float rn = r / std::max(0.55f, lip_wobble);
                if (rn > 1.26f) continue;

                if (rn > 0.90f) {
                    float lip_t = clampf(1.0f - std::fabs(rn - 1.07f) / 0.19f, 0.0f, 1.0f);
                    float fold  = 0.5f + 0.5f * std::sin(ang * 16.0f + t * 2.1f);
                    Color lip_c = lerp_col({0.12f, 0.025f, 0.07f}, {0.48f, 0.10f, 0.16f}, lip_t * (0.55f + 0.45f * fold));
                    if (scorch > 0.05f) lip_c = lerp_col(lip_c, {0.07f, 0.02f, 0.02f}, scorch * 0.68f);
                    float wet_s = std::pow(lip_t, 3.0f) * (0.35f + 0.65f * clampf(-dy, 0.0f, 1.0f));
                    lip_c = lip_c + Color{0.62f, 0.56f, 0.68f} * (wet_s * (0.30f + 0.55f * l_flash));
                    lip_c = lip_c + Color{1.0f, 0.42f, 0.08f} * (inner_blast * (1.0f - clampf((rn - 0.90f) / 0.36f, 0.0f, 1.0f)) * 0.95f);
                    if (imp > 0.04f) lip_c = lerp_col(lip_c, {0.02f, 0.005f, 0.008f}, imp * 0.92f);
                    cv.blend_px(x, y, lip_c, smoothstep(1.26f, 1.12f, rn));
                } else {
                    float depth = clampf(rn / 0.90f, 0.0f, 1.0f);
                    float rib   = 0.5f + 0.5f * std::sin(ang * 14.0f + depth * 8.5f - t * 5.2f);
                    Color throat = lerp_col({0.015f, 0.003f, 0.010f}, {0.26f, 0.032f, 0.062f}, depth * depth * (0.52f + 0.48f * rib));
                    // Dark smoking ember cavity after explosion dims
                    if (scorch > 0.1f && inner_blast < 0.25f) {
                        throat = lerp_col(throat, {0.10f, 0.018f, 0.014f}, scorch * 0.55f);
                        float embers = smoothstep(0.68f, 0.92f, vnoise2(dx * 5.5f + t * 0.4f, dy * 5.5f - t * 0.9f));
                        throat = throat + Color{0.95f, 0.24f, 0.04f} * (embers * (1.0f - depth * 0.6f) * scorch * 0.45f);
                    }
                    float pre_glow = std::max(maw_open * 0.55f, bulge * 0.95f);
                    if (pre_glow > 0.05f && depth < 0.62f && scorch < 0.1f) {
                        float g = 1.0f - depth / 0.62f;
                        throat = throat + Color{1.0f, 0.24f, 0.04f} * (g * g * pre_glow);
                    }
                    if (inner_blast > 0.01f) {
                        float core = 1.0f - depth;
                        float tongues = 0.72f + 0.28f * std::sin(ang * 7.0f + t * 28.0f);
                        Color blast_c = lerp_col({0.95f, 0.24f, 0.03f}, {1.0f, 0.98f, 0.78f},
                                                 clampf(core * 1.55f * tongues, 0.0f, 1.0f));
                        throat = throat + blast_c * (inner_blast * (0.35f + 1.55f * core * core));
                    }
                    cv.set_px(x, y, throat);
                }
            }
        });

        // Vacuum suction wind streaks spiraling hungrily into the gaping maw
        if (ks.suction > 0.04f && chomp < 0.4f) {
            for (int si = 0; si < 10; ++si) {
                float a0 = float(si) * (2.0f * PI / 10.0f) + t * 3.8f;
                float prog = std::fmod(t * 2.4f + si * 0.37f, 1.0f);
                float r_out = lerpf(2.25f, 0.95f, prog);
                float r_in  = std::max(0.28f, r_out - 0.55f);
                auto [xa, ya] = to_world(std::cos(a0) * maw_rx * r_out, maw_off_y + std::sin(a0) * maw_ry * r_out);
                auto [xb, yb] = to_world(std::cos(a0 + 0.22f) * maw_rx * r_in, maw_off_y + std::sin(a0 + 0.22f) * maw_ry * r_in);
                float env = std::sin(prog * PI) * ks.suction * (1.0f - chomp);
                cv.draw_thick_line(xa, ya, xb, yb, 0.72f * sc, {0.72f, 0.92f, 1.0f}, env * 0.42f, true);
            }
        }

        // Thin tapered outer-corner saliva wisps (keeps the dark gaping gullet center terrifyingly clear!)
        if (ks.drool_amt > 0.04f && maw_ry > 5.0f * sc && inner_blast < 0.25f) {
            const float strand_u[4] = {-0.76f, -0.56f, 0.58f, 0.78f};
            for (int si = 0; si < 4; ++si) {
                float u = strand_u[si];
                float rim_y = std::sqrt(std::max(0.0f, 1.0f - u * u)) * maw_ry * 0.92f;
                float lx_s = u * maw_rx * 0.90f;
                float bow  = (u < 0 ? 1.0f : -1.0f) * (1.25f + 0.55f * std::sin(t * 8.2f + si * 2.1f)) * sc;
                Color slime_c = lerp_col({0.64f, 0.86f, 0.82f}, {0.94f, 1.0f, 0.96f}, 0.50f + 0.50f * l_flash);
                float sa = ks.drool_amt * (0.34f + 0.22f * (si % 2)) * (1.0f - inner_blast * 3.2f);
                if (sa > 0.02f) {
                    auto [x0s, y0s] = to_world(lx_s, maw_off_y - rim_y);
                    auto [xms, yms] = to_world(lx_s + bow, maw_off_y);
                    auto [x1s, y1s] = to_world(lx_s, maw_off_y + rim_y);
                    cv.draw_thick_line(x0s, y0s, xms, yms, 0.36f * sc, slime_c, sa);
                    cv.draw_thick_line(xms, yms, x1s, y1s, 0.32f * sc, slime_c, sa * 0.82f);
                    float bead_f = std::fmod(t * 0.85f + si * 0.37f, 1.0f);
                    auto [bxd, byd] = to_world(lx_s + bow * std::sin(bead_f * PI), lerpf(maw_off_y - rim_y, maw_off_y + rim_y, bead_f));
                    cv.fill_circle(bxd, byd, 0.48f * sc, {0.95f, 1.0f, 0.98f}, sa * 0.85f);
                }
            }
        }

        // 2 Concentric Rings of Curved Hooked Fangs — blown apart / broken stubs after blast!
        for (int ring = 0; ring < 2; ++ring) {
            int teeth  = (ring == 0) ? 14 : 10;
            float radf = (ring == 0) ? 0.94f : 0.64f;
            float base_tlen = (ring == 0 ? 5.2f : 3.6f) * sc * (0.86f + 0.24f * maw_open + 0.14f * inner_blast)
                            * lerpf(1.0f, 0.72f, chomp);
            float twid = (ring == 0 ? 1.85f : 1.25f) * sc;
            float spin = t * (ring == 0 ? 0.16f : -0.28f) + (ring == 1 ? 0.22f : 0.0f);
            Color fang_dark = lerp_col(ring == 0 ? Color{0.42f, 0.19f, 0.16f} : Color{0.32f, 0.13f, 0.12f},
                                       {0.05f, 0.012f, 0.012f}, clampf(inner_blast * 0.85f + imp, 0.0f, 1.0f));
            Color fang_edge = lerp_col({0.98f, 0.94f, 0.82f}, {1.0f, 0.68f, 0.22f}, clampf(inner_blast * 0.90f + imp * 0.4f, 0.0f, 1.0f));

            for (int i = 0; i < teeth; ++i) {
                // Permanently knocked-out / snapped fangs on blast #1 and blast #2!
                bool missing = false;
                float tlen = base_tlen;
                if (ks.teeth_damage >= 1 && ((ring == 0 && (i == 2 || i == 9 || i == 12)) || (ring == 1 && (i == 4 || i == 7)))) {
                    missing = true;
                }
                if (ks.teeth_damage >= 2 && ((ring == 0 && (i == 0 || i == 5 || i == 6 || i == 11)) || (ring == 1 && (i == 1 || i == 8)))) {
                    tlen *= 0.34f; // jagged shattered tooth stub!
                }
                if (missing) {
                    if (ks.teeth_damage >= 2 && ring == 0 && (i == 2 || i == 9)) continue; // clean gap
                    tlen *= 0.24f; // tiny blown stub
                }

                float a  = 2.0f * PI * float(i) / float(teeth) + spin;
                float ca = std::cos(a), sa = std::sin(a);
                float bx = ca * maw_rx * radf;
                float by = maw_off_y + sa * maw_ry * radf;
                float tx = -sa * twid, ty = ca * twid * 0.78f;
                float hook = (ring == 0 ? 0.24f : -0.22f);
                float mx = bx + (-ca * 0.56f + (-sa) * hook * 0.45f) * tlen;
                float my = by + ((-sa * 0.56f + ca * hook * 0.45f) * tlen) * 0.86f;
                float ix = bx + (-ca + (-sa) * hook) * tlen;
                float iy = by + ((-sa + ca * hook) * tlen) * 0.86f;

                std::vector<std::pair<float,float>> fang = {
                    to_world(bx - tx, by - ty),
                    to_world(bx + tx, by + ty),
                    to_world(mx + tx * 0.46f, my + ty * 0.46f),
                    to_world(ix, iy),
                    to_world(mx - tx * 0.42f, my - ty * 0.42f)
                };
                cv.fill_poly(fang, fang_dark, 0.99f);
                auto [r0x, r0y] = to_world(bx + tx * 0.45f, by + ty * 0.45f);
                auto [r1x, r1y] = to_world(mx + tx * 0.42f, my + ty * 0.42f);
                auto [r2x, r2y] = to_world(ix, iy);
                cv.draw_thick_line(r0x, r0y, r1x, r1y, std::max(0.65f, twid * 0.30f), fang_edge, 0.94f);
                cv.draw_thick_line(r1x, r1y, r2x, r2y, std::max(0.55f, twid * 0.24f), fang_edge, 0.96f);
            }
        }
    }

    // 3) Symmetrical Recessed Orbital Sockets -> Agonized Brow Flip, Shocked Pinpoints & Rolled-Back Eyes!
    float eye_off_y = (-4.2f - maw_open * 1.9f - eye_shock * 1.4f + ks.blast_shock * 0.6f) * sc;
    for (int s = -1; s <= 1; s += 2) {
        float ex_l = float(s) * (8.6f + bulge * 1.2f + agony * 0.8f) * sc;
        float ey_l = eye_off_y + (s > 0 ? ks.eye_roll * 0.9f * sc : -ks.eye_roll * 0.5f * sc);
        float erx  = (3.9f + eye_shock * 1.05f + agony * 0.55f) * sc;
        float ery  = (2.15f + 0.55f * roar_amt + eye_shock * 1.65f + agony * 0.65f) * sc;
        auto [ex, eye_y] = to_world(ex_l, ey_l);

        // Dark recessed orbital socket halo
        cv.fill_circle(ex, eye_y, std::max(erx, ery) * 1.28f, {0.032f, 0.008f, 0.025f}, 0.95f);

        float e_rad = std::max(erx, ery) * 1.45f;
        int ex0 = std::max(0, int(ex - e_rad - 2)), ex1 = std::min(cv.W - 1, int(ex + e_rad + 2));
        int ey0 = std::max(0, int(eye_y - e_rad - 2)), ey1 = std::min(cv.H - 1, int(eye_y + e_rad + 2));
        for (int y = ey0; y <= ey1; ++y) {
            for (int x = ex0; x <= ex1; ++x) {
                auto [plx, ply] = to_local(float(x) + 0.5f, float(y) + 0.5f);
                float lx = (plx - ex_l) / erx;
                // FLIP brow slant from angry (+0.42) to agonized scream/shock (-0.42)!
                float slant = lerpf(lerpf(0.42f, 0.08f, eye_shock), -0.44f, agony);
                float ly = ((ply - ey_l) - float(s) * lx * slant * ery) / ery;
                float d  = lx * lx + ly * ly;
                if (d < 1.0f) {
                    float core = 1.0f - std::sqrt(d);
                    // Angry molten red -> shocked blazing gold -> blind rolled-back pale-amber/bloodshot!
                    Color iris = lerp_col({0.88f, 0.12f, 0.02f}, {1.0f, 0.92f, 0.34f},
                                          clampf(core * 1.35f + eye_shock * 0.45f + agony * 0.35f, 0.0f, 1.0f));
                    if (ks.eye_roll > 0.05f) {
                        // High-contrast dark-crimson branching veins over bruised bone-grey dead sclera!
                        float vn1 = 1.0f - std::fabs(vnoise2(lx * 3.4f + float(s) * 4.7f + 2.3f, ly * 3.4f + 6.1f) * 2.0f - 1.0f);
                        float vn2 = 1.0f - std::fabs(vnoise2(lx * 6.8f - 1.2f, ly * 6.8f + float(s) * 3.3f) * 2.0f - 1.0f);
                        float outer_k = smoothstep(0.14f, 0.90f, std::sqrt(d));
                        float vein = smoothstep(0.62f, 0.86f, 0.60f * vn1 + 0.40f * vn2) * outer_k;
                        Color dead_eye = lerp_col({0.58f, 0.54f, 0.46f}, {0.42f, 0.04f, 0.05f},
                                                  clampf(vein * 1.15f + outer_k * outer_k * 0.46f, 0.0f, 1.0f));
                        // Subtle clouded cataract film strictly near center
                        dead_eye = lerp_col(dead_eye, {0.74f, 0.70f, 0.60f}, (1.0f - std::sqrt(d)) * 0.36f);
                        iris = lerp_col(iris, dead_eye, ks.eye_roll * 0.94f);
                    }
                    // Impact frame burns eyes pure blinding white-hot!
                    if (imp > 0.04f) iris = lerp_col(iris, {1.0f, 1.0f, 0.96f}, imp);

                    // Swollen bruised eyelids squint unevenly shut in pain!
                    float squint = ks.eye_roll * (s < 0 ? 0.62f : 0.44f);
                    if (ly < -1.0f + squint * 1.15f) {
                        iris = lerp_col({0.07f, 0.02f, 0.03f}, {0.16f, 0.04f, 0.05f}, clampf(scorch, 0.0f, 1.0f));
                    } else if (ly > 1.0f - squint * 0.48f) {
                        iris = Color{0.08f, 0.025f, 0.035f};
                    } else {
                        float lid = smoothstep(-1.05f + squint * 1.15f, -0.45f + squint * 0.85f, ly);
                        iris = iris * lerpf(0.28f, 1.0f, lid);
                    }

                    // Pupil shrinks to terrified pinprick & rolls wildly UP into the skull after boom #2!
                    float px_shift = lx - clampf(ks.target_dx * 0.28f * (1.0f - ks.eye_roll), -0.32f, 0.32f)
                                   + (ks.eye_roll > 0.1f ? float(s) * 0.18f * std::sin(t * 11.0f + float(s)) : 0.0f);
                    float py_shift = ly - clampf(ks.target_dy * 0.22f * (1.0f - ks.eye_roll), -0.24f, 0.24f)
                                   + ks.eye_roll * 0.56f;
                    float slit_w = lerpf(0.22f, 0.09f, clampf(std::max(eye_shock, agony), 0.0f, 1.0f));
                    float slit_h = lerpf(0.84f, 0.36f, clampf(std::max(eye_shock, agony), 0.0f, 1.0f));
                    float slit = std::hypot(px_shift / slit_w, py_shift / slit_h);
                    if (slit < 1.0f) {
                        iris = lerp_col({0.015f, 0.005f, 0.005f}, iris, smoothstep(0.55f, 1.0f, slit));
                    }
                    cv.blend_px(x, y, iris, smoothstep(1.0f, 0.78f, d));
                }
            }
        }
        // Wet catchlight + outer glare that extinguishes completely once eyes cloud & roll back!
        const float life_gl = 1.0f - smoothstep(0.05f, 0.62f, ks.eye_roll) * 0.95f;
        auto [clx, cly] = to_world(ex_l - float(s) * 1.0f * sc, ey_l - 0.55f * sc);
        cv.fill_circle(clx, cly, 0.52f * sc, {1.0f, 0.98f, 0.92f}, 0.92f * (1.0f - ks.eye_roll * 0.82f), true);
        if (life_gl > 0.04f) {
            Color eg_col = lerp_col({1.0f, 0.26f, 0.04f}, {1.0f, 0.86f, 0.40f}, std::max(inner_blast, eye_shock) * 0.55f);
            cv.glow_circle(ex, eye_y, (5.8f + 3.6f * maw_open + 2.4f * eye_shock) * sc, eg_col,
                           (0.28f + 0.24f * maw_open + 0.20f * eye_shock) * life_gl);
        }

        // Chitinous brow line flips V-angry -> ^-agonized scream!
        float b_in_y  = lerpf(-1.2f, -3.7f, agony) - eye_shock * 0.8f;
        float b_out_y = lerpf(-2.8f, -0.8f, agony) - eye_shock * 0.5f;
        auto [bx0, by0] = to_world(ex_l - float(s) * 4.2f * sc, ey_l + b_in_y * sc);
        auto [bx1, by1] = to_world(ex_l + float(s) * 3.8f * sc, ey_l + b_out_y * sc);
        cv.draw_thick_line(bx0, by0, bx1, by1, 1.20f * sc, {0.09f, 0.02f, 0.06f}, 0.98f);
        auto [bh0, bhy0] = to_world(ex_l - float(s) * 4.2f * sc, ey_l + (b_in_y - 0.7f) * sc);
        auto [bh1, bhy1] = to_world(ex_l + float(s) * 3.8f * sc, ey_l + (b_out_y - 0.7f) * sc);
        cv.draw_thick_line(bh0, bhy0, bh1, bhy1, 0.75f * sc,
                           lerp_col({0.46f, 0.18f, 0.28f}, {1.0f, 0.45f, 0.14f}, inner_blast * 0.7f), 0.82f);
        // Dark glistening ink/soot tears streaming off outer corners when ruptured!
        if (ks.eye_roll > 0.12f) {
            auto [tx0, ty0] = to_world(ex_l + float(s) * erx * 0.65f, ey_l + ery * 0.52f);
            float tlen = (2.8f + ks.eye_roll * 4.8f + 1.2f * std::sin(t * 7.0f + float(s))) * sc;
            cv.draw_thick_line(tx0, ty0, tx0 + float(s) * 0.7f * sc, ty0 + tlen, 0.62f * sc, {0.06f, 0.015f, 0.045f}, ks.eye_roll * 0.88f);
        }
    }
}

// Draw Foreground Hero Parallax Tentacles (in FRONT of the Black Pearl for huge depth & scale!)
static void draw_kraken_front(Canvas& cv, float cx, float cy, float sc, float t,
                              float roar_amt, float rise, float l_flash,
                              const KrakenState& ks, float snatch_amt = 0.0f) {
    // As death advances, the surviving right hero claw curls inward toward the vortex throat
    // rather than flopping out of frame behind the right border!
    const float late_claw = smoothstep(0.25f, 0.90f, ks.fg_falls[1]);
    const KrakenTentacle fg_tents[3] = {
        {-74 + snatch_amt * 14.0f, 34, 62, -0.18f + snatch_amt * 0.34f, 0.6f, 3.0f, 6.2f,  1.0f, 1.05f},
        { 58 - snatch_amt * 8.0f - late_claw * 18.0f, 36, 70 + late_claw * 6.0f,
          0.14f - snatch_amt * 0.22f - late_claw * 0.36f, 2.4f, 3.4f, 6.8f, -1.0f, 1.08f},
        { 86, 38, 56,  0.34f, 4.1f, 3.1f, 5.5f, -1.0f, 1.02f},
    };
    draw_in_bands(cv, [&] {
        for (int k = 0; k < 3; ++k) {
            float droop_k = (k == 1) ? lerpf(1.0f, 0.14f, late_claw) : 1.0f;
            draw_kraken_tentacle(cv, fg_tents[k], cx, cy, sc, t, roar_amt, rise, l_flash,
                                 ks.blast_shock, ks.agony_thrash, ks.fg_falls[k],
                                 ks.fg_sinks[k], ks.scorch, ks.impact_sil, 1.0f, droop_k, ks.collar_phase);
        }
    });
}

// Fast ANSI u8 formatter
static inline void append_u8(std::string& out, uint8_t v) {
    if (v >= 100) {
        out.push_back(char('0' + v / 100));
        out.push_back(char('0' + (v / 10) % 10));
        out.push_back(char('0' + v % 10));
    } else if (v >= 10) {
        out.push_back(char('0' + v / 10));
        out.push_back(char('0' + v % 10));
    } else {
        out.push_back(char('0' + v));
    }
}

static inline uint8_t to_u8(float v) {
    return uint8_t(int((v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f) * 255.0f + 0.5f));
}

// The picture as half-block cells (64 levels per channel). Remembers what the terminal shows and sends only the
// cells that changed.
struct CellScreen {
    static constexpr uint64_t UNKNOWN = ~uint64_t(0);
    std::vector<uint64_t> shown; // top and bottom color of each cell; empty = unknown, so everything is sent

    // A terminal repaints every changed cell, and a fine font has 70,000 of them. A cell is therefore left as it is
    // while both its colors are within a tolerance of the true ones. The tolerance grows with brightness, because
    // small steps show most in dark, smooth areas. Level 1 looks the same as the exact picture; levels 2 and 3 are
    // used only while the terminal cannot keep up.
    int level = 1;
    int late_frames = 0, on_time = 0, since_lowered = 1000, hold = 60;

    void pace(bool late) { // once per frame: did it miss the 60 fps beat?
        ++since_lowered;
        if (late) {
            on_time = 0;
            if (level < 3 && ++late_frames >= 2) {
                if (since_lowered < 60) hold = std::min(hold * 2, 960); // lowering was too early: wait longer next time
                ++level;
                late_frames = 0;
            }
        } else if (++on_time >= hold) {
            on_time = late_frames = 0;
            if (level > 1) { --level; since_lowered = 0; }
            else hold = 60;
        }
    }

    static int tolerance(uint32_t c, int lv) { return lv * (2 + int(std::max({c >> 16, (c >> 8) & 0xFFu, c & 0xFFu})) / 40); }
    static int difference(uint32_t a, uint32_t b) {
        int d = 0;
        for (int shift = 0; shift < 24; shift += 8) d = std::max(d, std::abs(int((a >> shift) & 0xFFu) - int((b >> shift) & 0xFFu)));
        return d;
    }
    static void rgb(std::string& out, uint32_t c) {
        append_u8(out, uint8_t(c >> 16)); out.push_back(';');
        append_u8(out, uint8_t(c >> 8));  out.push_back(';');
        append_u8(out, uint8_t(c));
    }

    void append(std::string& out, const Canvas& cv, int first_row) { // first_row: terminal row, counted from 1
        const int W = cv.W, rows = cv.H / 2;
        if (shown.size() != size_t(W) * rows) shown.assign(size_t(W) * rows, UNKNOWN);
        auto color = [&](size_t i) { return (uint32_t(to_u8(cv.r[i])) << 16) | (uint32_t(to_u8(cv.g[i])) << 8) | to_u8(cv.b[i]); };
        uint32_t last_fg = ~0u, last_bg = ~0u;
        for (int y = 0; y < rows; ++y) {
            int cursor = -1; // column of the cursor when it is in this row
            for (int x = 0; x < W; ++x) {
                const uint32_t top = color(size_t(y * 2) * W + x), bottom = color(size_t(y * 2 + 1) * W + x);
                uint64_t& old = shown[size_t(y) * W + x];
                if (old != UNKNOWN && difference(top, uint32_t(old >> 32)) <= tolerance(top, level) + 1
                                   && difference(bottom, uint32_t(old)) <= tolerance(bottom, level) + 1) continue;
                uint32_t fg = top & 0xFCFCFCu, bg = bottom & 0xFCFCFCu;
                // Nearly equal halves become one plain cell, which the terminal paints with one fill instead of two
                if (fg != bg && difference(top, bottom) <= tolerance(top, level))
                    fg = bg = (((top ^ bottom) >> 1 & 0x7F7F7Fu) + (top & bottom)) & 0xFCFCFCu; // average per channel
                // Within the tolerance the row goes on in the colors of the cell to the left: one fill for the whole run
                if (x > 0) {
                    const uint32_t left_top = uint32_t(shown[size_t(y) * W + x - 1] >> 32), left_bottom = uint32_t(shown[size_t(y) * W + x - 1]);
                    auto fits = [&](uint32_t half, uint32_t left) { return difference(half, left) <= tolerance(half, level) + 1; };
                    if (fits(bottom, left_bottom)) bg = left_bottom;
                    if (bg == left_bottom && fits(top, left_bottom)) fg = bg;
                    else if (fits(top, left_top) && fg != bg) fg = left_top;
                }
                const uint64_t cell = (uint64_t(fg) << 32) | bg;
                if (cell == old) continue;
                old = cell;
                if (cursor != x) {
                    out.append("\x1b[");
                    if (cursor < 0) out.append(std::to_string(first_row + y)).append(";").append(std::to_string(x + 1)).append("H");
                    else            out.append(std::to_string(x - cursor)).append("C");
                }
                cursor = x + 1;
                const bool new_fg = fg != bg && fg != last_fg, new_bg = bg != last_bg;
                if (new_fg || new_bg) {
                    out.append("\x1b[");
                    if (new_fg) { out.append("38;2;"); rgb(out, last_fg = fg); }
                    if (new_fg && new_bg) out.push_back(';');
                    if (new_bg) { out.append("48;2;"); rgb(out, last_bg = bg); }
                    out.push_back('m');
                }
                out.append(fg == bg ? " " : "\xe2\x96\x80"); // upper half block
            }
        }
    }
};

// Terminal raw mode guard
struct TermGuard {
    termios orig{};
    bool active = false;
    void enable() {
        if (tcgetattr(STDIN_FILENO, &orig) == 0) {
            termios raw = orig;
            raw.c_lflag &= ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            // Use poll() for non-blocking stdin so shared PTY stdout stays blocking!
            active = true;
        }
        // Alt screen + hide cursor + clear
        const char* seq = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H";
        (void)!write(STDOUT_FILENO, seq, std::strlen(seq));
    }
    void disable() {
        if (!active) return;
        const char* seq = "\x1b[0m\x1b[?25h\x1b[?1049l";
        (void)!write(STDOUT_FILENO, seq, std::strlen(seq));
        tcsetattr(STDIN_FILENO, TCSANOW, &orig);
        active = false;
    }
    ~TermGuard() { disable(); }
};

struct CannonShot {
    float t0;
    bool from_left; // true = Pearl -> Dutchman, false = Dutchman -> Pearl
    bool exploded = false;
    bool splashed = false;
};

// The folder of the running program. The sound files are next to it.
static std::string show_dir() {
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::string(".") : exe.parent_path().string();
}

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGWINCH, handle_sig);
    std::signal(SIGCHLD, SIG_IGN);

    const std::string cannon_path = show_dir() + "/cannon_sfx.wav";
    std::string wav_path = (argc > 1) ? argv[1] : show_dir() + "/soundtrack.wav";
    bool no_audio = false;
    bool render_raw = false;
    int raw_fps = 60;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-audio") no_audio = true;
        else if (a == "--render-raw") { render_raw = true; no_audio = true; }
    }

    AudioAnalyzer audio;
    audio.load(wav_path);

    TermGuard term;
    if (!render_raw) term.enable();

    auto get_size = []() -> std::pair<int,int> {
        winsize ws{};
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40 && ws.ws_row >= 14) {
            return {ws.ws_col, ws.ws_row};
        }
        return {140, 42};
    };

    int cols = 140, rows = 42;
    Canvas cv;
    Canvas full_cv;
    std::vector<uint8_t> raw_rgb;
    if (render_raw) {
        // 320x180 exact 16:9 (scales x6 cleanly to 1920x1080)
        // Top HUD: 11px, Main Scene: 154px, Bottom HUD: 15px
        cv.resize(320, 154);
        full_cv.resize(320, 180);
        raw_rgb.resize(320 * 180 * 3);
    } else {
        auto sz = get_size();
        cols = sz.first; rows = sz.second;
        cv.resize(cols, (rows - 3) * 2);
    }

    coin_faces();

    // Launch audio player cleanly in background
    if (!no_audio) {
        pid_t pid = fork();
        if (pid == 0) {
            int devnull = open("/dev/null", O_RDWR);
            if (devnull >= 0) { dup2(devnull, 0); dup2(devnull, 1); dup2(devnull, 2); close(devnull); }
            execlp("pw-play", "pw-play", wav_path.c_str(), (char*)nullptr);
            execlp("paplay", "paplay", wav_path.c_str(), (char*)nullptr);
            execlp("ffplay", "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path.c_str(), (char*)nullptr);
            _exit(1);
        } else if (pid > 0) {
            g_audio_pid = pid;
        }
    }

    ParticleSystem ps;
    Rng rng(1707u);

    // Pre-generate starfield & cave gold coins
    struct Star { float x, y, b, ph; };
    std::vector<Star> stars(160);
    for (auto& s : stars) s = {rng.frand(), rng.range(0.0f, 0.58f), rng.range(0.35f, 1.0f), rng.range(0.0f, 6.28f)};

    // Pre-scheduled cannon volleys matching gen_audio.py timestamps!
    std::vector<CannonShot> shots = {
        {38.00f, true},  {38.35f, true},
        {40.50f, false}, {40.80f, false},
        {42.80f, true},  {43.10f, false},
        {44.60f, false}, {46.20f, true},
        {48.00f, false}, {49.50f, true},
    };
    std::vector<float> sword_times = {44.20f, 45.10f, 45.65f, 46.80f, 47.35f, 48.60f};
    std::vector<bool> sword_fired(sword_times.size(), false);
    bool kraken_fire1 = false, kraken_fire2 = false, kraken_chomp1 = false, kraken_chomp2 = false, kraken_blast1 = false, kraken_blast2 = false, kraken_splash = false; bool kraken_claw_snap = false;
    std::array<bool, 8> kraken_arm_down{};
    std::array<bool, 3> kraken_bubble{};

    CellScreen screen;
    std::string out_buf;
    out_buf.reserve(4 * 1024 * 1024);

    constexpr float TOTAL_DUR = tl::END;
    auto t_origin = std::chrono::steady_clock::now();
    auto t_prev = t_origin;
    auto next_frame = t_origin;
    float fps_smooth = 60.0f;
    float shake = 0.0f;
    float flash_white = 0.0f;
    std::array<float, 24> smooth_bands{};
    float smooth_bass = 0.0f;
    ShipBuoyancy act12_pearl;
    float wscroll_bg0 = 0.0f, wscroll_bg1 = 0.0f;
    float wscroll_ship = 0.0f, wscroll_fg0 = 0.0f, wscroll_fg1 = 0.0f;
    float cam_dolly_z = 0.0f;
    float mael_phase = 0.0f;
    float kraken_collar_phase = 0.0f;
    bool storm_drop_hit = false;
    int prev_scene_id = 0;
    ShipBuoyancy act4_pearl;
    ShipBuoyancy act4_dutch;
    ShipBuoyancy act5_pearl;
    ShipBuoyancy act6_pearl;

    int raw_frame = 0;
    const int total_raw_frames = int(TOTAL_DUR * raw_fps);
    while (!g_quit) {
        auto now = std::chrono::steady_clock::now();
        float t = 0.0f, dt = 1.0f / float(raw_fps);
        if (render_raw) {
            if (raw_frame >= total_raw_frames) break;
            t = float(raw_frame) / float(raw_fps);
            fps_smooth = float(raw_fps);
            ++raw_frame;
        } else {
            t = std::chrono::duration<float>(now - t_origin).count();
            dt = clampf(std::chrono::duration<float>(now - t_prev).count(), 0.001f, 0.05f);
            t_prev = now;
            fps_smooth = lerpf(fps_smooth, 1.0f / dt, 0.08f);

            if (g_resized) {
                g_resized = 0;
                auto sz = get_size();
                cols = sz.first; rows = sz.second;
                cv.resize(cols, (rows - 3) * 2);
                screen.shown.clear();
            }

            // Check keyboard input via poll() without setting O_NONBLOCK on shared PTY fd
            char ch = 0;
            auto has_key = []() {
                pollfd pfd{STDIN_FILENO, POLLIN, 0};
                return poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN);
            };
            while (has_key() && read(STDIN_FILENO, &ch, 1) == 1) {
                if (ch == 'q' || ch == 'Q' || ch == 27 || ch == 3) {
                    g_quit = 1;
                } else if (ch == ' ') {
                    // Interactive bonus cannonball/firework blast!
                    shake = std::max(shake, 3.2f);
                    flash_white = std::max(flash_white, 0.45f);
                    if (!no_audio) {
                        pid_t sfx = fork();
                        if (sfx == 0) {
                            int dn = open("/dev/null", O_RDWR);
                            if (dn >= 0) { dup2(dn, 0); dup2(dn, 1); dup2(dn, 2); close(dn); }
                            execlp("pw-play", "pw-play", cannon_path.c_str(), (char*)nullptr);
                            _exit(0);
                        }
                    }
                    ps.explode(cv.W * rng.range(0.25f, 0.75f), cv.H * rng.range(0.25f, 0.65f),
                               95, 55.0f, {1.0f, 0.94f, 0.45f}, {1.0f, 0.22f, 0.05f}, 24.0f);
                } else if (t > TOTAL_DUR - 1.5f) {
                    g_quit = 1;
                }
            }
            if (t > TOTAL_DUR + 2.5f) break;
        }

        // Sample real-time audio spectrum!
        std::array<float, 24> raw_bands{};
        float bass = 0.0f, rms = 0.0f;
        audio.sample(t, raw_bands, bass, rms);
        for (int i = 0; i < 24; ++i) {
            smooth_bands[i] = std::max(raw_bands[i], smooth_bands[i] * std::exp(-dt * 9.0f));
        }
        float bass_rate = (bass > smooth_bass) ? 8.0f : 3.5f;
        smooth_bass = lerpf(smooth_bass, bass, 1.0f - std::exp(-dt * bass_rate));

        shake *= std::exp(-dt * 6.5f);
        flash_white *= std::exp(-dt * 7.5f);

        const int W = cv.W, H = cv.H;
        const float sc = std::min(W / 150.0f, H / 80.0f);
        float shx = (shake > 0.05f) ? rng.range(-shake, shake) * sc * 1.4f : 0.0f;
        float shy = (shake > 0.05f) ? rng.range(-shake, shake) * sc * 1.0f : 0.0f;
        if (t >= 51.5f && t < tl::ACT6) {
            // Kraken act: a continuous sway instead of a new random offset per frame, so the detail stays readable
            shx = (vnoise2(t * 9.0f, 3.7f) * 2.0f - 1.0f) * shake * 0.35f * sc * 1.4f;
            shy = (vnoise2(t * 8.0f, 17.3f) * 2.0f - 1.0f) * shake * 0.35f * sc;
        }

        // Lightning intensity helper (synced to soundtrack thunder timestamps!)
        auto lightning_at = [&](float lt) -> float {
            float d = t - lt;
            if (d < 0.0f || d > 0.95f) return 0.0f;
            float env = std::exp(-d * 4.5f) * (0.55f + 0.45f * std::sin(d * 46.0f));
            return clampf(env, 0.0f, 1.0f);
        };

        std::string act_title = "PIRATES OF THE CARIBBEAN";
        std::string subtitle  = "";

        // Clear previous location's leftover particles cleanly on non-continuous location shifts
        int cur_scene_id = (t < 24.5f) ? 1 : (t < 36.5f) ? 3 : (t < 51.5f) ? 4
                         : (t < tl::ACT6) ? 5 : (t < tl::ACT7) ? 6 : 7;
        if (prev_scene_id != 0 && cur_scene_id != prev_scene_id) {
            ps.ps.clear();
        }
        prev_scene_id = cur_scene_id;

        // Advance particle physics once per frame; scenes draw depth planes 0..3 in back-to-front order!
        ps.update(dt);
        ps.default_layer = 2;
        uint32_t ps_drawn_mask = 0;
        auto draw_ps_plane = [&](int layer) {
            if (!(ps_drawn_mask & (1u << layer))) {
                ps.draw_layer(cv, layer);
                ps_drawn_mask |= (1u << layer);
            }
        };

        // =====================================================================
        // ACT 1 -> ACT 2 (0.0 - 24.5s): CONTINUOUS CALM-TO-STORM CAMERA PUSH-IN
        // Moonlit Overture & Compass -> Gathering Tempest -> Hoist the Colours!
        // =====================================================================
        if (t < 24.5f) {
            act_title = (t < 11.5f) ? "ACT I : DEAD MEN TELL NO TALES"
                                    : "ACT II : HOIST THE COLOURS";

            // Continuous calm-to-storm envelopes with quintic C2 easing (ZERO acceleration jerk!)
            float storm      = smoothstep5(7.0f, 12.4f, t);
            float cam_push   = smoothstep5(5.8f, 12.6f, t);
            float cloud_cov  = smoothstep5(6.2f, 11.6f, t);
            float moon_vis   = 1.0f - smoothstep5(7.8f, 11.8f, t);
            float star_vis   = 1.0f - smoothstep5(6.4f, 10.6f, t);
            float rain_int   = smoothstep5(8.0f, 12.2f, t);
            float fg0_rise   = smoothstep5(6.8f, 12.4f, t);
            float fg1_rise   = smoothstep5(7.4f, 12.8f, t);
            float detail_b   = smoothstep5(7.2f, 11.8f, t);

            // Lightning synced to distant intro thunder (0.5s), storm-break (11.48s), and storm claps
            float l0 = lightning_at(0.50f);
            float ld = lightning_at(11.48f);
            float l1 = lightning_at(14.0f), l2 = lightning_at(18.5f), l3 = lightning_at(22.2f);
            float l_flash = std::max({l0, ld, l1, l2, l3});
            if (ld > 0.75f || l1 > 0.72f || l2 > 0.72f || l3 > 0.72f) {
                shake = std::max(shake, 1.55f);
            }
            if (!storm_drop_hit && t >= 11.48f) {
                storm_drop_hit = true;
                shake = std::max(shake, 2.0f);
                flash_white = std::max(flash_white, 0.14f); // crisp strike without washing sea milky grey
                act12_pearl.kick(3.2f, -1.8f * sc, -0.16f);
            }

            // Gentle subtle horizon shift (~5.4px total instead of 18px!) keeps camera anchored & smooth
            float hor = lerpf(H * 0.585f, H * 0.555f, smoothstep5(6.4f, 12.4f, t));

            // Weighted oceanic phase-integrated scroll speeds (monotonic parallax: far slow -> near fast)
            wscroll_bg0  += lerpf( 7.5f, 17.5f, storm) * dt;
            wscroll_bg1  += lerpf(10.5f, 24.5f, storm) * dt;
            wscroll_ship += lerpf(13.0f, 30.0f, storm) * dt;
            wscroll_fg0  += lerpf(16.0f, 37.0f, storm) * dt;
            wscroll_fg1  += lerpf(20.0f, 46.0f, storm) * dt;
            // Water surface glides subtly toward the viewer as the camera dollies forward into the storm
            cam_dolly_z  += (0.045f + 0.085f * storm) * dt;

            // 1) Sky: Moonlit midnight gradient smoothly consumed by swirling storm clouds
            int sky_bot = std::min(H, int(hor + 6));
            {
                const Color flash_tint = lerp_col({0.30f, 0.42f, 0.60f}, {0.42f, 0.58f, 0.88f}, storm);
                const bool  cloudy = cloud_cov > 0.005f;
                std::vector<float> front(W), c1_x(W);
                for (int x = 0; x < W; ++x) {
                    front[x] = smoothstep(-0.25f, 0.85f, cloud_cov * 1.35f - (float(x) / std::max(1, W)) * 0.45f);
                    c1_x[x] = std::sin(x * 0.045f + t * 0.72f);
                }
                parallel_for(0, sky_bot, [&](int y) {
                    const float fy = float(y) / std::max(1.0f, hor);
                    const Color calm_sky = lerp_col({0.015f, 0.025f, 0.075f}, {0.052f, 0.092f, 0.185f}, clampf(fy, 0.0f, 1.0f));
                    const float c1_y = std::cos(y * 0.09f - t * 0.35f);
                    for (int x = 0; x < W; ++x) {
                        Color sky = calm_sky;
                        float cloud = 0.0f;
                        if (cloudy) {
                            float c1 = c1_x[x] * c1_y;
                            float c2 = std::sin(x * 0.11f - t * 1.25f + y * 0.05f) * 0.5f;
                            cloud = clampf(0.5f + 0.35f * (c1 + c2), 0.0f, 1.0f);
                            Color storm_sky = lerp_col({0.018f, 0.028f, 0.058f}, {0.075f, 0.115f, 0.182f}, cloud * (0.4f + 0.6f * clampf(fy, 0.0f, 1.0f)));
                            sky = lerp_col(sky, storm_sky, front[x] * cloud_cov);
                        }
                        float flash_w = lerpf(0.45f, 0.28f + 0.38f * cloud, storm);
                        cv.set_px(x, y, sky + flash_tint * (l_flash * flash_w));
                    }
                });
            }

            // 2) Twinkling stars fading as clouds thicken
            if (star_vis > 0.01f) {
                for (const auto& s : stars) {
                    int sx = int(s.x * W), sy = int(s.y * hor);
                    float tw = 0.5f + 0.5f * std::sin(t * 2.5f + s.ph);
                    cv.add_px(sx, sy, {0.80f, 0.88f, 1.0f}, s.b * tw * 0.85f * star_vis);
                }
            }

            // 3) Colossal Full Moon with craters & halo, gradually veiled by rolling storm front
            float mx = W * 0.74f, my = lerpf(H * 0.23f, H * 0.18f, storm), mr = 12.2f * sc;
            if (moon_vis > 0.01f) {
                cv.glow_circle(mx, my, mr * 3.8f, {0.42f, 0.58f, 0.85f}, (0.35f + smooth_bass * 0.15f) * moon_vis);
                cv.fill_circle(mx, my, mr, {0.93f, 0.95f, 1.0f}, 0.98f * moon_vis);
                cv.fill_circle(mx - mr*0.25f, my - mr*0.18f, mr*0.28f, {0.76f, 0.80f, 0.88f}, 0.45f * moon_vis);
                cv.fill_circle(mx + mr*0.30f, my + mr*0.22f, mr*0.20f, {0.76f, 0.80f, 0.88f}, 0.40f * moon_vis);
            }

            // 4) Lightning Bolts!
            if (l0 > 0.05f) draw_lightning(cv, W*0.22f, 0, W*0.17f, hor,     101u, l0);
            if (ld > 0.05f) draw_lightning(cv, W*0.66f, 0, W*0.61f, hor + 5, 199u, ld);
            if (l1 > 0.05f) draw_lightning(cv, W*0.78f, 0, W*0.72f, hor + 5, 201u, l1);
            if (l2 > 0.05f) draw_lightning(cv, W*0.24f, 0, W*0.30f, hor + 4, 202u, l2);
            if (l3 > 0.05f) draw_lightning(cv, W*0.58f, 0, W*0.52f, hor + 5, 203u, l3);

            // The four storm wave layers, back to front: two behind the ship, two in front of it
            std::array<WaveLayer, 4> waves{};
            for (int l = 0; l < 2; ++l) {
                WaveLayer& wst = waves[l];
                if (storm <= 0.01f) continue; // transparent
                wst.deep_col       = (l == 0) ? Color{0.004f, 0.014f, 0.038f} : Color{0.003f, 0.011f, 0.032f};
                wst.body_col       = (l == 0) ? Color{0.014f, 0.044f, 0.096f} : Color{0.011f, 0.044f, 0.096f};
                wst.sss_col        = {0.04f, 0.26f, 0.36f};
                wst.foam_col       = {0.84f, 0.92f, 0.99f};
                wst.sky_spec_col   = {0.56f, 0.72f, 0.94f};
                wst.sky_spec_amt   = 0.24f + l_flash * 0.52f;
                wst.foam_intensity = (l == 0 ? 0.48f : 0.72f) * storm;
                wst.sss_intensity  = (l == 0 ? 0.24f : 0.34f) * storm;
                wst.layer_alpha    = smoothstep5(0.05f, 0.55f, storm);
                wst.spindrift_rate = (l == 1) ? (0.40f * storm) : 0.0f;
                wst.wind_vx        = -22.0f * storm;
                wst.particle_layer = 0;
                wst.place(W, sc, (l == 0) ? wscroll_bg0 : wscroll_bg1,
                          hor + lerpf(l == 0 ? 3.5f : 9.5f, l == 0 ? 1.5f : 7.0f, storm) * sc,
                          lerpf(0.45f, l == 0 ? 2.6f : 4.1f, storm) * sc,
                          (l == 0 ? 0.0f : 2.1f), storm, shy * storm * 0.5f);
            }
            for (int l = 0; l < 2; ++l) {
                WaveLayer& wst = waves[2 + l];
                float lr = (l == 0) ? fg0_rise : fg1_rise;
                if (lr <= 0.005f) continue; // still below the picture
                float target_by = hor + (l == 0 ? 14.5f : 24.5f) * sc;
                float start_by  = float(H) + (l == 0 ? 1.5f : 7.5f) * sc;
                wst.deep_col       = (l == 0) ? Color{0.003f, 0.011f, 0.032f} : Color{0.002f, 0.008f, 0.022f};
                wst.body_col       = (l == 0) ? Color{0.011f, 0.046f, 0.104f} : Color{0.008f, 0.038f, 0.086f};
                wst.sss_col        = (l == 0) ? Color{0.04f, 0.30f, 0.40f}    : Color{0.03f, 0.25f, 0.35f};
                wst.foam_col       = {0.88f, 0.94f, 1.00f};
                wst.sky_spec_col   = {0.58f, 0.74f, 0.96f};
                wst.sky_spec_amt   = 0.24f + l_flash * 0.56f;
                wst.foam_intensity = (l == 0 ? 0.86f : 0.92f) * lr;
                wst.sss_intensity  = (l == 0 ? 0.36f : 0.30f) * lr;
                wst.layer_alpha    = 1.0f;
                wst.spindrift_rate = (l == 0 ? 0.90f : 1.15f) * storm;
                wst.wind_vx        = -28.0f * storm;
                wst.place(W, sc, (l == 0) ? wscroll_fg0 : wscroll_fg1, lerpf(start_by, target_by, lr),
                          lerpf(1.6f, l == 0 ? 4.4f : 5.8f, lr) * sc, (l == 0 ? 0.8f : 3.4f), storm, shy * storm);
            }
            // unseen[l]: what the layers in front of layer l hide; sea_unseen: what all four hide
            std::array<HiddenBelow, 4> unseen{HiddenBelow(W, H), HiddenBelow(W, H), HiddenBelow(W, H), HiddenBelow(W, H)};
            for (int l = 2; l >= 0; --l) {
                unseen[l] = unseen[l + 1];
                unseen[l].add(waves[l + 1]);
            }
            HiddenBelow sea_unseen = unseen[0];
            sea_unseen.add(waves[0]);

            // 5) Base Midnight Ocean: Restored high-res aperiodic calm sea texture + moon path
            //    with analytical adaptive anisotropic SSAA (kills horizon moire & dolly crawling
            //    without blurring away the crisp glittering liquid ripples!), plus clamped fy >= 0
            //    (eliminates negative-fy std::pow NaN black horizon line!) & sub-pixel horizon AA.
            {
                const float inv_sc  = 1.0f / std::max(0.35f, sc);
                const float sea_h   = std::max(1.0f, float(H) - hor);
                const float inv_sh  = 1.0f / sea_h;
                const bool  dollying = (cam_push > 0.002f && storm < 0.99f);
                const float rip_tz  = -t * 0.65f - cam_dolly_z * 0.75f;
                const float glt_tx  = -t * 0.28f + 19.1f;
                const float glt_tz  =  t * 0.52f - cam_dolly_z * 1.31f;
                const float flash_b = l_flash * 0.36f;
                const int   y_sea0  = std::max(0, int(std::floor(hor)));

                parallel_for(y_sea0, std::max(y_sea0, sea_unseen.deepest()), [&](int y) {
                    thread_local std::vector<Color> row_acc;
                    const float fy_c = clampf((float(y) - hor) * inv_sh, 0.0f, 1.0f);
                    // Exact pixel-footprint derivatives of the high-res glint octave
                    const float p_depth_c = std::pow(fy_c + 0.06f, 0.58f);
                    const float dr_dy_c   = 0.52f * std::pow(fy_c + 0.02f, -0.48f) * 28.0f * inv_sh;
                    const float fx_glt    = 0.22f * inv_sc / p_depth_c;
                    const float fy_glt    = dr_dy_c * 1.75f;
                    // Stratified anisotropic SSAA: >= 3.2 taps per noise cell near horizon, smooth 2x2 during dolly
                    int nx = std::clamp(int(std::ceil(fx_glt * 3.2f)), dollying ? 2 : 1, 4);
                    int ny = std::clamp(int(std::ceil(fy_glt * 3.2f)), dollying ? 2 : 1, 10);
                    const float inv_taps = 1.0f / float(nx * ny);

                    row_acc.assign(W, Color{0.0f, 0.0f, 0.0f});
                    for (int iy = 0; iy < ny; ++iy) {
                        const float sy = (float(iy) + 0.5f) / float(ny) - 0.5f;
                        const float y_s = std::max(hor, float(y) + sy);
                        const float fy = clampf((y_s - hor) * inv_sh, 0.0f, 1.0f);
                        const float p_depth = std::pow(fy + 0.06f, 0.58f);
                        const float inv_pd  = 1.0f / p_depth;
                        const float r_row   = std::pow(fy + 0.02f, 0.52f) * 28.0f;
                        const float k_rx    = 0.085f * inv_sc * inv_pd;
                        const float k_gx    = 0.22f  * inv_sc * inv_pd;
                        const float r_y     = r_row + rip_tz;
                        const float g_y     = r_row * 1.75f + glt_tz;
                        const float inv_mw  = 1.0f / (mr * (1.15f + fy * 3.8f));
                        const float moon_fy = (0.62f - fy * 0.22f) * moon_vis;
                        const Color base_r  = lerp_col({0.020f, 0.052f, 0.115f}, {0.008f, 0.022f, 0.058f}, fy);

                        for (int ix = 0; ix < nx; ++ix) {
                            const float sx = (float(ix) + 0.5f) / float(nx) - 0.5f;
                            for (int x = 0; x < W; ++x) {
                                const float x_s = float(x) + sx;
                                const float n_rip = vnoise2(x_s * k_rx + 4.3f, r_y);
                                Color sea = base_r * (0.85f + 0.30f * n_rip);
                                const float ref_dx = (x_s - mx + (n_rip - 0.5f) * 5.0f * sc) * inv_mw;
                                if (moon_vis > 0.01f && ref_dx * ref_dx < 6.5f) { // outside, the moon path is below 1e-6
                                    const float n_glt = vnoise2(x_s * k_gx + glt_tx, g_y);
                                    float env = std::exp(-ref_dx * ref_dx * 2.2f);
                                    float glint_band = smoothstep(0.36f, 0.78f, n_rip * 0.55f + n_glt * 0.55f);
                                    float spark = powi<4>(clampf(n_glt * 1.08f, 0.0f, 1.0f)) * 0.65f;
                                    float moon_ref = env * (0.14f + 0.72f * glint_band + spark);
                                    sea = sea + Color{0.64f, 0.78f, 0.98f} * (moon_ref * moon_fy);
                                }
                                row_acc[x] = row_acc[x] + sea;
                            }
                        }
                    }

                    const Color flash_add = Color{0.22f, 0.34f, 0.52f} * flash_b;
                    const float sea_cov = (y == y_sea0) ? clampf(float(y + 1) - hor, 0.0f, 1.0f) : 1.0f;
                    if (sea_cov >= 0.995f) {
                        for (int x = 0; x < W; ++x) cv.set_px(x, y, row_acc[x] * inv_taps + flash_add);
                    } else {
                        for (int x = 0; x < W; ++x) cv.blend_px(x, y, row_acc[x] * inv_taps + flash_add, sea_cov);
                    }
                });
            }

            // 6) Far & Mid-Background Volumetric Storm Ocean Layers (un-warped world texture + coherent swells)
            for (int l = 0; l < 2; ++l) draw_ocean_wave_layer(cv, ps, rng, sc, t, waves[l], unseen[l]);

            // 7) The Black Pearl: True inverse-distance quintic dolly zoom!
            //    Smoothly approaches 0.54*sc -> 0.62*sc -> 1.04*sc so full masts & Jolly Roger
            //    stay 100% visible below "HOIST THE COLOURS!" (zero top clipping or jump!).
            float early_dolly = smoothstep5(0.0f, 6.2f, t);
            float cam_dist    = lerpf(lerpf(1.0f / 0.54f, 1.0f / 0.62f, early_dolly), 1.0f / 1.04f, cam_push);
            float pearl_sc    = (1.0f / cam_dist) * sc;
            float base_ship_x = W * (0.24f + 0.19f * smoothstep5(0.0f, 11.2f, t)
                                           + 0.08f * smoothstep5(11.2f, 24.5f, t));

            float ship_wave_y   = hor + lerpf(9.0f, 13.8f, storm) * sc;
            float ship_wave_amp = lerpf(1.1f, 4.6f, storm) * sc;
            float wy_bow        = ship_wave_y;
            act12_pearl.update_scroll(
                base_ship_x, sc, pearl_sc, 1.0f, wscroll_ship, dt,
                ship_wave_y, ship_wave_amp, 0.8f,
                lerpf(1.2f, 2.2f, storm),
                lerpf(7.0f, 11.0f, storm), lerpf(3.8f, 4.4f, storm),
                lerpf(6.0f,  8.5f, storm), lerpf(3.0f, 3.4f, storm),
                lerpf(0.80f, 0.94f, storm), lerpf(0.10f, 0.24f, storm),
                lerpf(6.0f, 13.0f, storm), lerpf(0.22f, 0.95f, storm),
                &wy_bow
            );

            float ship_x = base_ship_x + act12_pearl.surge_x * sc + shx * storm;
            float ship_y = act12_pearl.y + shy * storm;
            float pitch  = act12_pearl.pitch;

            draw_galleon(cv, ship_x, ship_y, pearl_sc, pitch, 1.0f, SHIP_PEARL, t, l_flash, detail_b);

            if (storm > 0.08f) {
                ps.emit_hull_hydrodynamics(ship_x, ship_y, pitch, act12_pearl.vy, act12_pearl.vpitch,
                                           1.0f, pearl_sc, sc, wy_bow, storm, -24.0f * storm,
                                           lerp_col({0.74f, 0.89f, 0.97f}, {0.90f, 0.96f, 1.0f}, l_flash * 0.5f), 1);
            }
            draw_ps_plane(0);
            draw_ps_plane(1);

            // 8) Foreground Rolling Storm Waves gently rising into the bottom third (zero wall snap!)
            for (int l = 2; l < 4; ++l) draw_ocean_wave_layer(cv, ps, rng, sc, t, waves[l], unseen[l]);

            // 9) Driving Diagonal Storm Rain building seamlessly from first drizzle to torrential gale
            int rain_count = int(std::round(95.0f * rain_int));
            if (rain_count > 0) {
                float wind_dx = lerpf(0.9f, 2.2f, rain_int);
                float drop_a  = (0.36f * rain_int) + l_flash * 0.28f * rain_int;
                for (int r = 0; r < rain_count; ++r) {
                    float rx = std::fmod(rng.frand() * W * 1.4f - t * 65.0f + W * 10.0f, float(W));
                    float ry = std::fmod(rng.frand() * H + t * 145.0f, float(H));
                    cv.draw_thick_line(rx, ry, rx - wind_dx, ry + 4.8f, 0.7f, {0.60f, 0.76f, 0.92f}, drop_a, true);
                }
            }

            // 10) Act I Enchanted Golden Compass (clears cleanly by 7.8s before the storm push ramps!)
            if (t < 8.2f) {
                float comp_a = smoothstep(1.2f, 2.6f, t) * (1.0f - smoothstep5(6.0f, 7.8f, t));
                float comp_r = (17.2f + 0.45f * std::sin(t * 1.8f)) * sc * (0.86f + 0.14f * smoothstep(1.2f, 3.0f, t));
                if (comp_a > 0.01f) {
                    draw_3d_compass(cv, W * 0.50f, H * 0.46f, comp_r, t, comp_a);
                }
                if (t > 3.6f && t < 7.2f && rng.frand() < 0.7f) {
                    float a = rng.range(0, 2*PI), d = rng.range(0.5f, 1.3f) * comp_r;
                    ps.spawn(W*0.5f + std::cos(a)*d, H*0.46f + std::sin(a)*d,
                             rng.range(-8, 8), rng.range(-14, -3), rng.range(0.6f, 1.3f), 1.0f,
                             {1.0f, 0.85f, 0.30f}, true, 0.0f);
                }
            }

            // 11) Act I & Act II Cinematic Title Overlays
            if (t < 10.8f) {
                float tit_a = smoothstep(2.0f, 3.3f, t) * (1.0f - smoothstep(6.8f, 8.2f, t));
                int t_sc = std::max(1, int(std::round(W / 115.0f)));
                draw_text_centered(cv, "PIRATES OF THE CARIBBEAN", H * 0.16f, t_sc,
                                   {1.0f, 0.94f, 0.55f}, {0.85f, 0.48f, 0.08f}, tit_a);
                draw_text_centered(cv, "DEAD MEN TELL NO TALES", H * 0.84f, std::max(1, t_sc - (t_sc>1?1:0)),
                                   {0.80f, 0.90f, 1.0f}, {0.42f, 0.58f, 0.82f}, smoothstep(3.5f, 4.8f, t) * (1.0f - smoothstep(8.8f, 10.3f, t)));
            }
            if (t > 11.8f) {
                float cap_a = smoothstep(12.0f, 13.2f, t) * (1.0f - smoothstep(16.8f, 18.0f, t));
                draw_text_centered(cv, "HOIST THE COLOURS!", H * 0.105f, std::max(1, int(std::round(W / 145.0f))),
                                   {1.0f, 0.90f, 0.45f}, {0.88f, 0.42f, 0.10f}, cap_a);
                float q_a = smoothstep(18.8f, 19.8f, t) * (1.0f - smoothstep(23.2f, 24.2f, t));
                draw_text_centered(cv, "DRINK UP ME HEARTIES, YO HO!", H * 0.105f, std::max(1, int(std::round(W / 160.0f))),
                                   {0.85f, 0.95f, 1.0f}, {0.45f, 0.72f, 0.95f}, q_a);
            }
        }

        // =====================================================================
        // ACT 3 (24.5 - 36.5s): THE AZTEC CURSE — ISLA DE MUERTA
        // =====================================================================
        else if (t < 36.5f) {
            act_title = "ACT III : ISLA DE MUERTA";
            float curse = smoothstep(29.7f, 30.8f, t); // Moonlight snaps on at 30.0s!
            if (t >= 29.95f && t < 30.08f) { flash_white = 0.65f; shake = 2.2f; }
            float torch_flick = 0.78f + 0.22f * std::sin(t * 11.3f) * std::cos(t * 6.7f);

            // Rich sculpted cavern vault with rocky strata, skylight opening & stalactite arches
            Color bg_top = lerp_col({0.055f, 0.025f, 0.012f}, {0.008f, 0.042f, 0.068f}, curse);
            Color bg_bot = lerp_col({0.145f, 0.068f, 0.022f}, {0.018f, 0.115f, 0.125f}, curse);
            const Color rim = lerp_col({0.42f, 0.22f, 0.06f}, {0.20f, 0.72f, 0.78f}, curse);
            std::vector<float> roof(W); // height of the hanging rock in each column
            for (int x = 0; x < W; ++x) {
                float arch = std::fabs(float(x) / W - 0.50f) * 2.0f;
                roof[x] = (5.5f + arch * arch * 18.0f + std::sin(x * 0.14f) * 4.5f + std::cos(x * 0.37f) * 2.4f) * sc;
                // Carve skylight opening right at center roof
                if (arch < 0.24f) roof[x] *= smoothstep(0.10f, 0.24f, arch);
            }
            parallel_for(0, H, [&](int y) {
                float fy = float(y) / H;
                Color row_c = lerp_col(bg_top, bg_bot, fy);
                const float strata = std::sin(y * 0.07f) * 2.1f;
                for (int x = 0; x < W; ++x) {
                    float arch = std::fabs(float(x) / W - 0.50f) * 2.0f;
                    const float stal_h = roof[x];
                    // Textured cavern rock ribs & vaulted ceiling
                    float rock_tex = 0.5f + 0.5f * std::sin(x * 0.09f + strata);
                    Color c = row_c * (0.78f + 0.34f * rock_tex);
                    if (y < int(stal_h)) {
                        // Dark silhouette rock stalactite with rim light on its lower edge
                        float edge = clampf(1.0f - (stal_h - float(y)) / std::max(1.2f, 2.2f * sc), 0.0f, 1.0f);
                        c = row_c * 0.24f + rim * (edge * edge * 0.45f * (1.0f - arch * 0.5f));
                    }
                    cv.set_px(x, y, c);
                }
            });

            // Flickering cavern wall torches with tapered dancing flame tongues & iron brazier sconces
            for (int side = -1; side <= 1; side += 2) {
                float tx = W * (side < 0 ? 0.11f : 0.89f);
                float ty = H * 0.47f;
                float t_str = (1.0f - curse * 0.62f) * torch_flick;
                // Wall bracket + iron torch handle + flared cup
                cv.draw_thick_line(tx - side * 5.0f * sc, ty + 7.0f * sc, tx, ty + 5.5f * sc, 1.2f * sc, {0.12f, 0.09f, 0.07f}, 0.95f);
                cv.draw_thick_line(tx, ty + 1.5f * sc, tx, ty + 12.5f * sc, 1.6f * sc, {0.18f, 0.11f, 0.06f}, 0.98f);
                cv.draw_thick_line(tx - 2.2f * sc, ty + 1.6f * sc, tx + 2.2f * sc, ty + 1.6f * sc, 1.4f * sc, {0.26f, 0.18f, 0.10f}, 0.98f);
                // Warm cavern wall light bounce
                float sway1 = std::sin(t * 13.0f + side * 2.0f) * 1.1f * sc;
                float sway2 = std::cos(t * 19.0f + side * 3.1f) * 1.6f * sc;
                cv.glow_circle(tx + sway1 * 0.4f, ty - 2.5f * sc, 28.0f * sc, {0.95f, 0.36f, 0.05f}, 0.30f * t_str);
                // Tapered dancing flame teardrop (outer orange-red -> mid gold -> white-hot core)
                std::vector<std::pair<float,float>> f_out = {
                    {tx - 2.3f*sc, ty + 1.2f*sc}, {tx + 2.3f*sc, ty + 1.2f*sc},
                    {tx + 1.6f*sc + sway1*0.5f, ty - 3.0f*sc},
                    {tx + sway2, ty - 8.2f*sc - torch_flick * 2.2f * sc},
                    {tx - 1.6f*sc + sway1*0.5f, ty - 3.0f*sc}
                };
                cv.fill_poly(f_out, {0.98f, 0.34f, 0.04f}, 0.92f * t_str);
                std::vector<std::pair<float,float>> f_mid = {
                    {tx - 1.5f*sc, ty + 1.0f*sc}, {tx + 1.5f*sc, ty + 1.0f*sc},
                    {tx + sway1*0.8f, ty - 5.2f*sc - torch_flick * 1.4f * sc}
                };
                cv.fill_poly(f_mid, {1.00f, 0.76f, 0.16f}, 0.95f * t_str);
                cv.fill_circle(tx + sway1 * 0.3f, ty - 0.8f * sc, 1.15f * sc, {1.00f, 0.97f, 0.78f}, 0.95f * t_str, true);
                if (rng.frand() < 0.25f * t_str) {
                    ps.spawn(tx + sway1, ty - 4.5f * sc, rng.range(-4, 4), rng.range(-18, -8),
                             rng.range(0.45f, 0.95f), 0.75f, {1.0f, 0.65f, 0.15f}, true, -3.0f);
                }
            }

            // Multi-shaft Volumetric God-Rays descending through the cavern skylight!
            {
                float beam_int = lerpf(0.18f, 0.62f, curse);
                Color beam_col = lerp_col({0.95f, 0.76f, 0.38f}, {0.22f, 0.82f, 0.88f}, curse);
                parallel_for(0, H, [&](int y) {
                    float fy = float(y) / H;
                    float beam_w = (14.0f + fy * 38.0f) * sc;
                    float beam_cx = W * 0.50f + (fy - 0.35f) * 11.0f * sc;
                    int bx0 = std::max(0, int(beam_cx - beam_w));
                    int bx1 = std::min(W - 1, int(beam_cx + beam_w));
                    for (int x = bx0; x <= bx1; ++x) {
                        float d = std::fabs(x - beam_cx) / beam_w;
                        float env = (1.0f - d * d);
                        env *= env;
                        // Discrete diagonal light shafts + gentle atmospheric shimmer
                        float shafts = 0.68f + 0.32f * std::sin((x - beam_cx) / std::max(1.0f, sc) * 0.42f + fy * 2.2f);
                        float dust   = 0.88f + 0.12f * std::sin(y * 0.09f - t * 2.4f);
                        cv.add_px(x, y, beam_col, env * shafts * dust * beam_int * (1.0f - fy * 0.28f));
                    }
                });
            }

            // AAA Multi-tier Treasure Mountains, Chest of Cortez, Artifacts, Jewels & Reflecting Lagoon!
            draw_treasure_hoard(cv, sc, t, curse, torch_flick);

            // Before 30s: Spinning 3D Aztec Medallion hovering above the Chest of Cortez!
            // After 30s: transforms into Cursed Emerald Pirate Skull!
            if (t < 30.8f) {
                float coin_r = (16.5f + smooth_bass * 1.1f) * sc * (1.0f - smoothstep(30.1f, 30.8f, t));
                draw_aztec_coin(cv, W * 0.50f + shx, H * 0.40f + shy, std::max(2.0f, coin_r), t, curse);
            }
            if (curse > 0.05f) {
                float skull_sc = (1.02f + smooth_bass * 0.07f) * sc * smoothstep(29.8f, 30.8f, t);
                draw_jolly_roger(cv, W * 0.50f + shx, H * 0.40f + shy, skull_sc, t, true, curse);
            }

            // Floating cursed emerald wisps / golden dust motes
            if (rng.frand() < 0.85f) {
                Color mc = lerp_col({1.0f, 0.82f, 0.28f}, {0.15f, 1.0f, 0.65f}, curse);
                ps.spawn(rng.range(W*0.18f, W*0.82f), H * 0.82f, rng.range(-7, 7), rng.range(-24, -8),
                         rng.range(0.9f, 2.0f), rng.range(0.8f, 1.6f), mc, true, -4.0f);
            }

            if (t < 29.7f) {
                draw_text_centered(cv, "THE AZTEC GOLD OF CORTEZ", H * 0.11f, std::max(1, int(std::round(W / 145.0f))),
                                   {1.0f, 0.92f, 0.48f}, {0.82f, 0.48f, 0.08f}, smoothstep(25.2f, 26.2f, t) * (1.0f - smoothstep(28.8f, 29.6f, t)));
            } else {
                draw_text_centered(cv, "YOU BEST START BELIEVIN' IN GHOST STORIES...", H * 0.10f, std::max(1, int(std::round(W / 195.0f))),
                                   {0.55f, 1.0f, 0.86f}, {0.15f, 0.72f, 0.64f}, smoothstep(30.4f, 31.4f, t) * (1.0f - smoothstep(35.3f, 36.3f, t)));
                float q2_a = smoothstep(31.2f, 32.0f, t) * (1.0f - smoothstep(35.3f, 36.3f, t));
                if (q2_a > 0.02f) {
                    draw_text_centered(cv, "YOU'RE IN ONE!", H * 0.935f, std::max(1, int(std::round(W / 155.0f))),
                                       {0.88f, 1.0f, 0.95f}, {0.22f, 0.96f, 0.64f}, q2_a);
                }
            }
        }

        // =====================================================================
        // ACT 4 (36.5 - 51.5s): BROADSIDE! — BLACK PEARL VS FLYING DUTCHMAN
        // =====================================================================
        else if (t < 51.5f) {
            act_title = "ACT IV : PEARL VS DUTCHMAN";
            float hor = H * 0.56f;

            // Compute active directional battle light from recent cannon volleys (warm gold left vs cursed teal right)
            float left_flash = 0.0f, right_flash = 0.0f;
            for (const auto& shot : shots) {
                float age = t - shot.t0;
                if (age >= 0.0f && age < 0.35f) {
                    float f = (1.0f - age / 0.35f);
                    f *= f;
                    if (shot.from_left) left_flash  = std::max(left_flash,  f);
                    else                right_flash = std::max(right_flash, f);
                }
                if (age >= 0.72f && age < 1.05f) {
                    float f = (1.0f - (age - 0.72f) / 0.33f);
                    f *= f;
                    if (shot.from_left) right_flash = std::max(right_flash, f * 0.8f);
                    else                left_flash  = std::max(left_flash,  f * 0.8f);
                }
            }
            // Distant lightning foreshadowing the Maelstrom as Act IV approaches 51.5s
            float pre_mael_l = lightning_at(49.8f) * 0.75f;

            // Churning gunpowder-haze & storm-cloud battle sky lit dynamically by broadsides!
            {
                struct SkyColumn { float c1, dutch_side, lf_fall, rf_fall; };
                std::vector<SkyColumn> sky_col(W);
                for (int x = 0; x < W; ++x) {
                    float nx = float(x) / W;
                    sky_col[x] = {std::sin(x * 0.048f + t * 0.9f), smoothstep(0.45f, 0.95f, nx),
                                  std::exp(-std::pow((nx - 0.25f) / 0.32f, 2.0f)), std::exp(-std::pow((nx - 0.75f) / 0.32f, 2.0f))};
                }
                parallel_for(0, int(hor + 6), [&](int y) {
                    const float fy = float(y) / std::max(1.0f, hor);
                    const float c1_y = std::cos(y * 0.095f - t * 0.35f);
                    for (int x = 0; x < W; ++x) {
                        const SkyColumn& c = sky_col[x];
                        float c1 = c.c1 * c1_y;
                        float c2 = std::sin(x * 0.11f - t * 1.3f + y * 0.05f) * 0.5f;
                        float cl = clampf(0.5f + 0.36f * (c1 + c2), 0.0f, 1.0f);
                        Color sky = lerp_col({0.022f, 0.026f, 0.058f}, {0.15f, 0.085f, 0.085f}, fy * (0.45f + 0.55f * cl));
                        // Subtle ghostly emerald atmospheric pall on the Flying Dutchman's side (right)
                        sky = sky + Color{0.02f, 0.11f, 0.10f} * (c.dutch_side * fy * (0.55f + 0.45f * cl));
                        // Directional orange cannon flash (left) + spectral teal flash (right)
                        sky = sky + Color{0.85f, 0.42f, 0.10f} * (left_flash  * c.lf_fall * (0.45f + 0.55f * cl));
                        sky = sky + Color{0.18f, 0.85f, 0.68f} * (right_flash * c.rf_fall * (0.42f + 0.58f * cl));
                        sky = sky + Color{0.45f, 0.62f, 0.90f} * (pre_mael_l * (0.35f + 0.55f * cl));
                        cv.set_px(x, y, sky);
                    }
                });
            }
            if (pre_mael_l > 0.06f) {
                draw_lightning(cv, W * 0.52f, 0, W * 0.48f, hor + 4, 498u, pre_mael_l);
            }

            // Both wave layers are placed first, so the water behind them can skip what they hide
            WaveLayer mid_wave{};
            mid_wave.deep_col       = {0.008f, 0.032f, 0.065f};
            mid_wave.body_col       = {0.025f, 0.120f, 0.175f};
            mid_wave.sss_col        = {0.06f,  0.46f,  0.48f};
            mid_wave.foam_col       = {0.78f,  0.90f,  0.95f};
            mid_wave.sky_spec_col   = {0.42f,  0.56f,  0.75f};
            mid_wave.sky_spec_amt   = 0.10f + pre_mael_l * 0.45f;
            mid_wave.foam_intensity = 0.62f;
            mid_wave.sss_intensity  = 0.52f;
            mid_wave.layer_alpha    = 1.0f;
            mid_wave.spindrift_rate = 0.35f;
            mid_wave.wind_vx        = -20.0f;
            mid_wave.particle_layer = 0;
            mid_wave.place(W, sc, t * 24.0f, hor + 4.5f * sc, 3.4f * sc, 1.9f, 0.85f, shy * 0.5f);
            WaveLayer front_wave{};
            front_wave.deep_col       = {0.006f, 0.030f, 0.072f};
            front_wave.body_col       = {0.025f, 0.145f, 0.210f};
            front_wave.sss_col        = {0.08f,  0.54f,  0.56f};
            front_wave.foam_col       = {0.86f,  0.95f,  0.99f};
            front_wave.sky_spec_col   = {0.45f,  0.60f,  0.80f};
            front_wave.sky_spec_amt   = 0.11f + pre_mael_l * 0.50f;
            front_wave.foam_intensity = 0.88f;
            front_wave.sss_intensity  = 0.68f;
            front_wave.layer_alpha    = 1.0f;
            front_wave.spindrift_rate = 0.95f;
            front_wave.wind_vx        = -28.0f;
            front_wave.place(W, sc, t * 38.0f, hor + 13.5f * sc, 4.9f * sc, 2.7f, 1.05f, shy);
            HiddenBelow mid_unseen(W, H);
            mid_unseen.add(front_wave);
            HiddenBelow sea_unseen = mid_unseen;
            sea_unseen.add(mid_wave);

            // Reach of each ship's muzzle flash across the water
            std::vector<float> lf_water(W), rf_water(W);
            for (int x = 0; x < W; ++x) {
                float nx = float(x) / W;
                lf_water[x] = std::exp(-std::pow((nx - 0.25f) / 0.26f, 2.0f));
                rf_water[x] = std::exp(-std::pow((nx - 0.75f) / 0.26f, 2.0f));
            }
            // Distant battle sea reflecting cannon fire & ghostly teal mist via band-limited plane
            parallel_for(int(hor), std::max(int(hor), sea_unseen.deepest()), [&](int y) {
                float fy = (float(y) - hor) / std::max(1.0f, float(H) - hor);
                float hor_b = smoothstep(0.0f, 0.10f, fy);
                Color base_r = lerp_col({0.018f, 0.082f, 0.128f}, {0.006f, 0.028f, 0.056f}, fy);
                const OceanPlaneRow plane = ocean_plane_row(float(y), hor, sc, 46.0f, 13.0f);
                for (int x = 0; x < W; ++x) {
                    OceanPlaneSample op = sample_ocean_plane(plane, float(x), W, sc, t * 0.35f, -t * 0.05f, 0.0f, 2.3f);
                    float w_gl = lerpf(0.55f, smoothstep(0.28f, 0.80f, op.n_rip * 0.6f + op.n_glt * 0.4f), hor_b);
                    Color sc_c = base_r * lerpf(1.0f, 0.82f + 0.38f * op.n_rip, hor_b);
                    sc_c = sc_c + Color{0.55f, 0.26f, 0.06f} * (left_flash  * lf_water[x] * w_gl * 0.65f);
                    sc_c = sc_c + Color{0.10f, 0.52f, 0.44f} * ((0.18f + right_flash * 0.65f) * rf_water[x] * w_gl);
                    cv.set_px(x, y, sc_c);
                }
            });
            auto battle_wave_light = [&](int x, float cr) -> Color {
                float crest_boost = 0.45f + 0.75f * cr;
                return Color{0.62f, 0.28f, 0.06f} * (left_flash * lf_water[x] * crest_boost)
                     + Color{0.10f, 0.62f, 0.52f} * ((0.16f + right_flash * 0.85f) * rf_water[x] * crest_boost);
            };
            draw_ocean_wave_layer(cv, ps, rng, sc, t, mid_wave, mid_unseen, battle_wave_light);
            ps.default_layer = 1;

            // Both warships riding the same heavy trochoidal battle swell with damped buoyancy & cannon recoil!
            float b_sc = 1.12f * sc;
            float pearl_base_x = W * 0.23f;
            float dutch_base_x = W * 0.77f;
            float pearl_bow_wy = hor + 9.0f * sc;
            float dutch_bow_wy = hor + 9.0f * sc;

            act4_pearl.update(pearl_base_x, sc, b_sc,  1.0f, t, dt,
                              hor + 9.2f * sc, 4.6f * sc, 32.0f, 0.5f,
                              1.8f, 10.5f, 4.2f, 8.2f, 3.3f, 0.95f, 0.22f, 11.0f, 0.95f, &pearl_bow_wy);
            act4_dutch.update(dutch_base_x, sc, b_sc, -1.0f, t, dt,
                              hor + 9.2f * sc, 4.6f * sc, 32.0f, 0.5f,
                              1.8f,  9.5f, 4.0f, 7.4f, 3.1f, 0.95f, 0.22f, 11.0f, 0.95f, &dutch_bow_wy);

            float pearl_x = pearl_base_x + act4_pearl.surge_x * sc + shx;
            float pearl_y = act4_pearl.y + shy;
            float dutch_x = dutch_base_x + act4_dutch.surge_x * sc + shx;
            float dutch_y = act4_dutch.y + shy;

            // Eerie spectral sea-mist halo trailing behind the Flying Dutchman!
            cv.glow_circle(dutch_x, dutch_y - 4.0f * sc, 30.0f * sc, {0.08f, 0.65f, 0.55f}, 0.20f + right_flash * 0.22f);

            float battle_glow_l = clampf(left_flash * 0.85f + pre_mael_l * 0.5f, 0.0f, 0.85f);
            float battle_glow_r = clampf(right_flash * 0.85f + pre_mael_l * 0.5f, 0.0f, 0.85f);
            draw_galleon(cv, pearl_x, pearl_y, b_sc, act4_pearl.pitch,  1.0f, SHIP_PEARL,    t, battle_glow_l);
            draw_galleon(cv, dutch_x, dutch_y, b_sc, act4_dutch.pitch, -1.0f, SHIP_DUTCHMAN, t, battle_glow_r);

            // Continuous hull bow-wave curls, waterline foam wakes & bow-slam whitewater sheets on both warships!
            ps.emit_hull_hydrodynamics(pearl_x, pearl_y, act4_pearl.pitch, act4_pearl.vy, act4_pearl.vpitch,
                                       1.0f, b_sc, sc, pearl_bow_wy, 0.88f, -18.0f, {0.80f, 0.92f, 0.98f});
            ps.emit_hull_hydrodynamics(dutch_x, dutch_y, act4_dutch.pitch, act4_dutch.vy, act4_dutch.vpitch,
                                       -1.0f, b_sc, sc, dutch_bow_wy, 0.88f, -18.0f, {0.58f, 0.96f, 0.88f});

            // Drifting fiery battle embers & spectral Dutchman mist motes
            if (rng.frand() < 0.55f) {
                bool from_d = rng.frand() < 0.45f;
                ps.spawn(from_d ? rng.range(W*0.58f, W*0.92f) : rng.range(W*0.08f, W*0.42f),
                         rng.range(H*0.30f, H*0.66f),
                         rng.range(-18.0f, -6.0f), rng.range(-10.0f, 4.0f),
                         rng.range(0.6f, 1.4f), rng.range(0.6f, 1.1f),
                         from_d ? Color{0.25f, 0.95f, 0.76f} : Color{1.0f, 0.58f, 0.14f}, true, 0.0f);
            }

            // Process synchronized Cannon Broadsides with real recoil, contrasting colors & hull-impact rocking!
            for (auto& shot : shots) {
                float age = t - shot.t0;
                if (age < 0.0f || age > 1.45f) continue;

                float x_start = shot.from_left ? (pearl_x + 16.0f*b_sc) : (dutch_x - 16.0f*b_sc);
                float y_start = (shot.from_left ? pearl_y : dutch_y) - 3.5f*b_sc;
                float x_end   = shot.from_left ? (dutch_x - 8.0f*b_sc)  : (pearl_x + 8.0f*b_sc);
                float y_end   = (shot.from_left ? dutch_y : pearl_y) - 4.0f*b_sc;

                Color flash_c1 = shot.from_left ? Color{1.0f, 0.92f, 0.42f} : Color{0.55f, 1.0f, 0.88f};
                Color flash_c2 = shot.from_left ? Color{0.96f, 0.34f, 0.06f} : Color{0.10f, 0.72f, 0.62f};
                Color smoke_c  = shot.from_left ? Color{0.55f, 0.56f, 0.60f} : Color{0.28f, 0.56f, 0.54f};

                // Muzzle flash, billowing smoke burst & physical broadside recoil at t0!
                if (!shot.exploded) {
                    shot.exploded = true;
                    shake = std::max(shake, 2.8f);
                    if (shot.from_left) act4_pearl.kick(-9.5f, 2.2f * sc, -0.32f);
                    else                act4_dutch.kick( 9.5f, 2.2f * sc,  0.32f);
                    ps.explode(x_start, y_start, 38, 38.0f, flash_c1, flash_c2, 12.0f);
                    for (int s_i = 0; s_i < 16; ++s_i) {
                        ps.spawn(x_start, y_start, (shot.from_left ? 1.0f : -1.0f)*rng.range(8, 30), rng.range(-14, 6),
                                 rng.range(0.65f, 1.45f), rng.range(2.2f, 4.4f), smoke_c, false, -6.0f);
                    }
                }
                if (age < 0.20f) {
                    float mf = 1.0f - age / 0.20f;
                    cv.glow_circle(x_start, y_start, 15.5f*sc*mf, flash_c1, 1.15f * mf);
                    cv.draw_ring(x_start, y_start, (3.0f + (1.0f - mf) * 11.0f) * sc, 1.4f * sc, flash_c1, mf * 0.65f, true);
                }

                // Parabolic flying cannonball! (flight time = 0.72s to match +0.75s splash SFX!)
                constexpr float FLIGHT = 0.72f;
                if (age < FLIGHT) {
                    float u = age / FLIGHT;
                    float bx = lerpf(x_start, x_end, u);
                    float by = lerpf(y_start, y_end, u) - 4.0f * u * (1.0f - u) * 20.0f * sc;
                    cv.fill_circle(bx, by, 1.85f * sc, {0.14f, 0.14f, 0.16f}, 1.0f);
                    cv.glow_circle(bx, by, 5.2f * sc, flash_c2, 0.90f);
                    ps.spawn(bx, by, rng.range(-4, 4), rng.range(-4, 4), 0.24f, 1.35f, flash_c2, true, 0.0f);
                } else {
                    if (!shot.splashed) {
                        shot.splashed = true;
                        shake = std::max(shake, 2.5f);
                        if (shot.from_left) act4_dutch.kick( 7.5f, 3.8f * sc,  0.40f);
                        else                act4_pearl.kick(-7.5f, 3.8f * sc, -0.40f);
                        ps.explode(x_end, y_end, 44, 44.0f, flash_c1, flash_c2, 30.0f);
                        // Towering hydrodynamic cannonball water-column geyser + V-crown spray!
                        Color geyser_tint = shot.from_left ? Color{0.68f, 0.96f, 0.92f} : Color{0.82f, 0.92f, 0.98f};
                        ps.hydro_splash(x_end + (shot.from_left ? -6.0f : 6.0f) * sc, hor + 10.5f * sc,
                                        72, 68.0f * sc, sc, geyser_tint, -18.0f);
                    }
                    // Expanding perspective water-impact shockwave ring & base foam column!
                    float sp_age = age - FLIGHT;
                    if (sp_age < 0.65f) {
                        float su = sp_age / 0.65f;
                        float gx = x_end + (shot.from_left ? -6.0f : 6.0f) * sc;
                        float gy = hor + 11.0f * sc;
                        float rx = (3.5f + su * 18.0f) * sc;
                        cv.draw_thick_line(gx - rx, gy, gx + rx, gy, (1.8f - su * 1.1f) * sc,
                                           {0.88f, 0.96f, 1.0f}, (1.0f - su) * 0.78f);
                        // Rising & collapsing liquid trunk column
                        float col_h = std::sin(clampf(su * 1.35f, 0.0f, 1.0f) * PI) * 20.0f * sc;
                        if (col_h > 1.0f) {
                            cv.draw_thick_line(gx, gy, gx, gy - col_h, (3.6f - su * 2.2f) * sc,
                                               {0.86f, 0.96f, 1.0f}, (1.0f - su * 0.7f) * 0.85f);
                        }
                    }
                }
            }

            // Sword-clash metallic spark bursts synced to sword SFX!
            for (size_t i = 0; i < sword_times.size(); ++i) {
                float age = t - sword_times[i];
                if (age >= 0.0f && age < 0.45f) {
                    float sx = W * (0.45f + 0.10f * std::sin(float(i) * 2.1f));
                    float sy = H * (0.42f + 0.08f * std::cos(float(i) * 1.7f));
                    if (!sword_fired[i]) {
                        sword_fired[i] = true;
                        ps.explode(sx, sy, 28, 48.0f, {1.0f, 1.0f, 0.90f}, {0.65f, 0.85f, 1.0f}, 35.0f);
                    }
                    float k = 1.0f - age / 0.45f;
                    cv.draw_thick_line(sx - 12*sc*k, sy - 9*sc*k, sx + 12*sc*k, sy + 9*sc*k, 1.8f, {0.95f, 0.98f, 1.0f}, k, true);
                    cv.draw_thick_line(sx - 12*sc*k, sy + 9*sc*k, sx + 12*sc*k, sy - 9*sc*k, 1.8f, {1.0f, 0.92f, 0.55f}, k, true);
                    cv.glow_circle(sx, sy, 10.0f*sc*k, {1.0f, 0.95f, 0.70f}, k * 0.95f);
                }
            }

            // Render midground ship wakes, cannon smoke & water-geyser plumes BEFORE the foreground wave occludes their bases!
            draw_ps_plane(0);
            draw_ps_plane(1);
            ps.default_layer = 2;

            // Foreground crashing battle waves with SSS turquoise crests, organic foam streamers, spindrift & fire/teal bounce!
            draw_ocean_wave_layer(cv, ps, rng, sc, t, front_wave, HiddenBelow(W, H), battle_wave_light);

            float cap_a = smoothstep(37.0f, 38.0f, t) * (1.0f - smoothstep(42.0f, 43.2f, t));
            draw_text_centered(cv, "FIRE ALL CANNONS!", H * 0.085f, std::max(1, int(std::round(W / 155.0f))),
                               {1.0f, 0.88f, 0.35f}, {1.0f, 0.25f, 0.05f}, cap_a);
            float q_a = smoothstep(44.5f, 45.5f, t) * (1.0f - smoothstep(50.2f, 51.2f, t));
            draw_text_centered(cv, "TAKE WHAT YOU CAN - GIVE NOTHING BACK!", H * 0.12f, std::max(1, int(std::round(W / 190.0f))),
                               {1.0f, 0.95f, 0.70f}, {0.95f, 0.50f, 0.12f}, q_a);
        }

        // =====================================================================
        // ACT 5 (51.5s - tl::ACT6): RELEASE THE KRAKEN! — MAELSTROM BOSS BATTLE
        // =====================================================================
        else if (t < tl::ACT6) {
            act_title = "ACT V : RELEASE THE KRAKEN!";
            float l_flash = std::max({lightning_at(51.5f), lightning_at(57.5f), lightning_at(tl::TOPPLE)});
            float roar1 = clampf(1.0f - std::fabs(t - 55.8f) / 1.8f, 0.0f, 1.0f);
            float roar2 = clampf(1.0f - std::fabs(t - 61.0f) / 1.8f, 0.0f, 1.0f);
            float roar  = std::max(roar1, roar2);
            if (roar > 0.35f) shake = std::max(shake, roar * 2.5f);

            // Ink-stain spreading organically into the maelstrom abyss as the Kraken bleeds & sinks!
            float ink_stain = smoothstep(62.65f, tl::PLUNGE + 0.8f, t);
            float boil_amt  = smoothstep(62.48f, 63.10f, t) * (1.0f - smoothstep(tl::ACT6 - 0.60f, tl::ACT6 - 0.05f, t));
            // Integrate angular phase smoothly (fixes violent backwards whip from t * (6.4 + boil * 2.4)!)
            if (t < 51.6f) mael_phase = t * 6.4f;
            else mael_phase += (6.4f + boil_amt * 2.2f) * dt;

            // Swirling 3D Maelstrom Whirlpool + Churning Hurricane Sky rendered per-pixel!
            float vcx = W * 0.52f + shx;
            float vcy = H * 0.66f + shy;
            float hor = H * 0.34f;
            const int hor_y = std::clamp(int(hor), 0, H);
            // Fiery orange-crimson atmospheric reflection flaring into the storm clouds on detonation!
            const float boom_sky = (t >= 62.50f && t < 63.80f)
                ? (std::exp(-(t - 62.50f) * 4.5f) * 0.55f + (t >= 62.72f ? std::exp(-(t - 62.72f) * 3.2f) * 0.85f : 0.0f))
                : 0.0f;
            std::vector<float> c1_x(W), eye_x(W);
            for (int x = 0; x < W; ++x) {
                c1_x[x] = std::sin(x * 0.042f + t * 1.1f);
                eye_x[x] = std::exp(-std::pow((float(x) - vcx) / (W * 0.28f), 2.0f));
            }
            parallel_for(0, hor_y, [&](int y) {
                const float fy = float(y) / std::max(1.0f, hor);
                const float c1_y = std::cos(y * 0.11f - t * 0.5f);
                for (int x = 0; x < W; ++x) {
                    float c1 = c1_x[x] * c1_y;
                    float c2 = std::sin(x * 0.095f - t * 1.9f + y * 0.06f) * 0.55f;
                    float cl = clampf(0.5f + 0.36f * (c1 + c2), 0.0f, 1.0f);
                    Color sky = lerp_col({0.015f, 0.022f, 0.048f}, {0.075f, 0.13f, 0.18f}, cl * (0.35f + 0.65f * fy));
                    float eye_gl = eye_x[x] * fy;
                    sky = sky + Color{0.42f, 0.12f, 0.05f} * (eye_gl * roar * 0.65f);
                    sky = sky + Color{0.95f, 0.36f, 0.08f} * (eye_gl * boom_sky);
                    sky = sky + Color{0.48f, 0.68f, 0.96f} * (l_flash * (0.38f + 0.55f * cl));
                    cv.set_px(x, y, sky);
                }
            });
            parallel_for(hor_y, H, [&](int y) {
                const float dy = (y - vcy) / (H * 0.21f);
                const float mist = 1.0f - smoothstep(0.0f, 10.0f * sc, float(y) - hor);
                for (int x = 0; x < W; ++x) {
                    float dx = (x - vcx) / (W * 0.44f);
                    float r  = std::sqrt(dx*dx + dy*dy);
                    float ang = std::atan2(dy, dx);
                    float spiral1 = std::sin(ang * 5.0f + 11.2f / (r + 0.26f) - mael_phase);
                    float spiral2 = std::sin(ang * 9.0f + 16.0f / (r + 0.35f) - t * 8.2f) * 0.45f;
                    float spiral3 = std::cos(ang * 15.0f + 22.0f / (r + 0.40f) - t * 11.0f) * 0.24f;
                    float ridge   = spiral1 + spiral2 + spiral3;
                    float sp_phase = ang * 2.4f + 7.5f / (r + 0.28f) - t * 3.2f;
                    float f_turb   = sea_fbm3(dx * 3.4f + sp_phase * 0.45f,
                                              dy * 3.4f - t * 0.9f);
                    float streaks  = smoothstep(0.46f, 0.78f, f_turb + ridge * 0.16f);
                    float rim_env  = smoothstep(0.10f, 0.40f, r) * (1.0f - smoothstep(1.25f, 1.98f, r));
                    float foam     = (smoothstep(0.52f, 1.08f, ridge + (f_turb - 0.5f) * 0.35f) * 0.76f
                                    + streaks * smoothstep(0.02f, 0.85f, ridge) * 0.56f) * rim_env;
                    float abyss   = smoothstep(0.05f, 0.88f, r);
                    Color sea = lerp_col({0.003f, 0.012f, 0.028f}, {0.022f, 0.155f, 0.225f}, abyss);
                    float sss = powi<2>(clampf(ridge * 0.65f + 0.25f, 0.0f, 1.0f)) * abyss;
                    sea = sea + Color{0.05f, 0.38f, 0.42f} * (sss * 0.62f);

                    // Expanding black-crimson kraken ink & churning death-boil staining the vortex!
                    if (ink_stain > 0.01f) {
                        float ink_r = lerpf(0.28f, 1.15f, ink_stain);
                        float ink_m = (1.0f - smoothstep(ink_r * 0.45f, ink_r, r)) * (0.45f + 0.55f * f_turb) * ink_stain;
                        Color ink_c = lerp_col({0.018f, 0.006f, 0.022f}, {0.14f, 0.020f, 0.032f}, smoothstep(0.35f, 0.85f, f_turb));
                        sea = lerp_col(sea, ink_c, clampf(ink_m * 0.88f, 0.0f, 0.88f));
                        foam = clampf(foam + boil_amt * (1.0f - smoothstep(0.18f, 0.62f, r)) * 0.42f * f_turb, 0.0f, 0.96f);
                    }
                    sea = lerp_col(sea, {0.84f, 0.96f, 1.0f}, clampf(foam, 0.0f, 0.94f));
                    sea = lerp_col(sea, {0.07f, 0.13f, 0.18f}, mist * 0.55f);
                    sea = sea + Color{0.28f, 0.48f, 0.65f} * (l_flash * 0.48f);
                    cv.set_px(x, y, sea);
                }
            });

            if (l_flash > 0.05f) {
                draw_lightning(cv, W*0.18f, 0, W*0.26f, hor + 14, 501u, l_flash);
                draw_lightning(cv, W*0.82f, 0, W*0.74f, hor + 12, 502u, l_flash);
            }

            float emerge = smoothstep(51.6f, 53.8f, t);

            // Visceral bomb-eating beat timeline locked to gen_audio.py (tl::HIT1 & tl::HIT2 cannon SFX, tl::PLUNGE splash):
            const float fire_t1  = 61.26f, catch_t1 = 61.88f;
            const float fire_t2  = 61.72f, catch_t2 = 62.22f;
            const float hit_t1   = tl::HIT1, hit_t2   = tl::HIT2;

            float gape_pre  = smoothstep(61.05f, 61.55f, t) * (1.0f - smoothstep(tl::PLUNGE, tl::HEAD_GONE, t));
            float chomp1    = smoothstep(catch_t1 - 0.05f, catch_t1 + 0.03f, t)
                            * (1.0f - smoothstep(catch_t1 + 0.11f, catch_t1 + 0.22f, t));
            float chomp2    = smoothstep(catch_t2 - 0.05f, catch_t2 + 0.03f, t)
                            * (1.0f - smoothstep(hit_t1 - 0.02f, hit_t1 + 0.06f, t));
            float chomp_amt = clampf(std::max(chomp1, chomp2), 0.0f, 1.0f);
            float jaw_open_boost = gape_pre * (1.0f - chomp_amt * 0.90f);

            float lunge_amt = clampf(
                std::exp(-std::pow((t - catch_t1) / 0.16f, 2.0f)) * 0.95f +
                std::exp(-std::pow((t - catch_t2) / 0.14f, 2.0f)) * 1.00f, 0.0f, 1.0f);

            float bulge_amt = smoothstep(catch_t1 + 0.04f, catch_t2 + 0.08f, t)
                            * (1.0f - smoothstep(hit_t1, hit_t2 + 0.25f, t));
            float bulge_pos = clampf((t - (catch_t1 + 0.04f)) / (hit_t1 - (catch_t1 + 0.04f)), 0.0f, 1.0f);
            float choke_tremor = smoothstep(catch_t2 - 0.02f, hit_t1 - 0.03f, t)
                               * (1.0f - smoothstep(hit_t2 + 0.25f, hit_t2 + 0.80f, t));
            float eye_shock = smoothstep(catch_t2 + 0.02f, catch_t2 + 0.12f, t)
                            * (1.0f - smoothstep(hit_t2 + 0.85f, hit_t2 + 1.45f, t));
            float drool_amt = smoothstep(61.10f, 61.55f, t) * (1.0f - smoothstep(hit_t1 - 0.04f, hit_t1 + 0.08f, t));
            float suction   = smoothstep(61.12f, 61.55f, t) * (1.0f - smoothstep(catch_t2 - 0.02f, catch_t2 + 0.08f, t));
            float snatch_amt = smoothstep(61.55f, 61.95f, t) * (1.0f - smoothstep(hit_t1 - 0.04f, hit_t1 + 0.14f, t));

            // --- VISCERAL DETONATION KINEMATICS ---
            float inner_blast = 0.0f, gill_vent = 0.0f, impact_sil = 0.0f, blast_shock = 0.0f;
            float inflate = 0.0f, recoil_x = 0.0f, recoil_y = 0.0f, head_tilt = 0.0f;
            // Collapse: the wreck slumps, hangs, tips over like a felled tree (accelerating until it slams into
            // the sea at tl::PLUNGE), then rolls on as it slides under.
            const float slump      = smoothstep(hit_t2 + 0.15f, tl::TOPPLE, t);
            const float topple_u   = clampf((t - tl::TOPPLE) / (tl::PLUNGE - tl::TOPPLE), 0.0f, 1.0f);
            const float topple     = topple_u * topple_u * topple_u;
            const float roll_under = smoothstep(tl::PLUNGE, tl::HEAD_GONE, t);
            if (t >= hit_t1) {
                float d1 = t - hit_t1;
                float d2 = (t >= hit_t2) ? (t - hit_t2) : -1.0f;

                // Crisp 2-frame stark impact silhouettes right on boom #1 & boom #2!
                if (d1 < 0.055f) impact_sil = std::max(impact_sil, 1.0f - smoothstep(0.015f, 0.055f, d1));
                if (d2 >= 0.0f && d2 < 0.068f) impact_sil = std::max(impact_sil, 1.0f - smoothstep(0.020f, 0.068f, d2));

                // Internal detonation fire & violent gill blowout jets
                float b1 = std::exp(-d1 * 3.8f);
                float b2 = (d2 >= 0.0f) ? std::exp(-d2 * 2.5f) * 1.25f : 0.0f;
                inner_blast = clampf(std::max(b1, b2), 0.0f, 1.35f);
                gill_vent   = clampf(std::exp(-d1 * 3.0f) * 0.95f +
                                     ((d2 >= 0.0f) ? std::exp(-d2 * 2.0f) * 1.25f : 0.0f), 0.0f, 1.25f);

                // Sharp explosive recoil jolt on tentacles & body
                float s1 = std::exp(-d1 * 6.5f);
                float s2 = (d2 >= 0.0f) ? std::exp(-d2 * 4.8f) * 1.15f : 0.0f;
                blast_shock = clampf(std::max(s1, s2), 0.0f, 1.25f);

                // Pressurized balloon bloat -> rapid punctured deflation/collapse!
                float inf1 = std::exp(-d1 * 5.2f) * 0.28f;
                float inf2 = (d2 >= 0.0f) ? (std::exp(-d2 * 4.2f) * 0.44f - smoothstep(0.30f, 2.60f, d2) * 0.20f) : 0.0f;
                inflate = clampf(inf1 + inf2, -0.22f, 0.44f);

                // Head WHIPLASH: snaps violently UP-RIGHT away from the bombs, double-whiplash on boom #2!
                float whip1 = std::exp(-d1 * 4.0f) * (1.0f - std::exp(-d1 * 45.0f));
                float whip2 = (d2 >= 0.0f) ? std::exp(-d2 * 3.0f) * (1.0f - std::exp(-d2 * 48.0f)) : 0.0f;
                recoil_x  = whip1 * 6.8f + whip2 * 11.0f + slump * 3.0f + topple * 10.0f + roll_under * 3.0f;
                recoil_y  = -whip1 * 2.0f - whip2 * 2.8f; // crisp upward jolt leaving clean sky under HELLO BEASTIE!
                head_tilt = whip1 * 0.24f + whip2 * 0.36f + slump * 0.18f + topple * 0.46f + roll_under * 0.16f;

                // Failing heartbeats: each one pushes a weaker ember glow up the throat and swells the hide
                for (int hb = 0; hb < 5; ++hb) {
                    float dh = t - tl::HEARTBEAT[hb];
                    if (dh < 0.0f) break;
                    float beat = (std::exp(-dh * 4.2f) * (1.0f - std::exp(-dh * 40.0f)) * 1.35f) * (1.0f - 0.17f * hb);
                    inner_blast = std::max(inner_blast, beat * 0.62f);
                    inflate += beat * 0.05f;
                }
            }

            float agony          = smoothstep(hit_t1 - 0.01f, hit_t1 + 0.06f, t);
            float rupture        = clampf(smoothstep(hit_t1, hit_t1 + 0.12f, t) * 0.45f
                                        + smoothstep(hit_t2, hit_t2 + 0.14f, t) * 0.65f, 0.0f, 1.0f);
            float scorch         = clampf(smoothstep(hit_t1, hit_t1 + 0.18f, t) * 0.50f
                                        + smoothstep(hit_t2, hit_t2 + 0.22f, t) * 0.55f, 0.0f, 1.0f);
            float eye_roll       = smoothstep(hit_t2 + 0.50f, tl::TOPPLE + 0.40f, t); // the light goes out of the eyes
            float jaw_unhinge    = smoothstep(hit_t1, hit_t1 + 0.10f, t);
            float agony_thrash   = smoothstep(hit_t1, hit_t1 + 0.08f, t) * (1.0f - 0.55f * smoothstep(hit_t2 + 0.10f, 63.40f, t)) * (1.0f - smoothstep(63.20f, tl::TOPPLE, t));
            float death_collapse = smoothstep(hit_t2 + 0.60f, tl::PLUNGE, t);
            int   teeth_damage   = (t >= hit_t2) ? 2 : (t >= hit_t1 ? 1 : 0);

            // The head sags while it hangs, drops with the topple, pauses in its own splash, then slides under.
            // (The crown disappears below the waterline at a sink of 0.71, reached at tl::HEAD_GONE.)
            const float under_u = std::max(0.0f, (t - tl::PLUNGE - 0.20f) / (tl::HEAD_GONE - tl::PLUNGE - 0.20f));
            float head_sink = std::min(1.30f, 0.10f * slump + 0.17f * topple + 0.44f * std::pow(under_u, 1.3f));
            // Arms give way one at a time: each falls with gravity, hits the water after tl::ARM_DROP, floats, sinks.
            auto arm_fall = [&](int a) { float u = clampf((t - tl::ARM_FALL[a]) / tl::ARM_DROP, 0.0f, 1.0f); return u * u; };
            auto arm_sink = [&](int a) { float d = t - tl::ARM_FALL[a] - tl::ARM_DROP; return smoothstep(0.15f, 2.20f, d) * 1.28f; };
            float bg_falls[6], bg_sinks[6];
            for (int a = 0; a < 6; ++a) { bg_falls[a] = arm_fall(a); bg_sinks[a] = arm_sink(a); }
            // The last claw curls toward the throat of the vortex, reaches up alone, and slips under at tl::CLAW_GONE
            // (it is hidden by the foreground swell at a sink of 0.35, which the ramp reaches 0.364 of the way in).
            float fg_falls[3] = {arm_fall(6), smoothstep(tl::TOPPLE, tl::PLUNGE + 0.6f, t), arm_fall(7)};
            float fg_sinks[3] = {arm_sink(6),
                                 smoothstep(tl::CLAW_SINK, tl::CLAW_SINK + (tl::CLAW_GONE - tl::CLAW_SINK) / 0.364f, t) * 1.25f,
                                 arm_sink(7)};

            float maw_open     = std::max({roar, jaw_open_boost, jaw_unhinge * 0.90f});
            float blast_flinch = smoothstep(62.48f, 62.74f, t) * (1.0f - smoothstep(63.00f, 64.15f, t));

            // World-space mouth coordinates matching draw_kraken_back()!
            const float k_sc = 1.08f * sc;
            const float k_cy = H * 0.575f + shy;
            const float head_free_y = k_cy - 4.0f * k_sc - maw_open * 3.2f * k_sc + lunge_amt * 1.8f * k_sc
                                    + (1.0f - emerge) * 34.0f * k_sc + recoil_y * k_sc + head_sink * 62.0f * k_sc;
            // While "HELLO BEASTIE!" is up, its bottom edge is a ceiling for the crown (blast recoil, bloat
            // and camera shake included); the ceiling lifts away as the title fades.
            const float beastie_a  = smoothstep(61.95f, 62.35f, t) * (1.0f - smoothstep(64.8f, 65.4f, t));
            const float beastie_cy = H * 0.058f;
            const int   beastie_sc = std::max(1, int(std::round(W / 150.0f)));
            const float crown_ceil = beastie_cy + 3.5f * beastie_sc + 2.0f * sc - (1.0f - beastie_a) * 30.0f * sc;
            const float crown_h    = kraken_crown_h(kraken_head_rx(clampf(bulge_amt, 0.0f, 1.0f), inner_blast, inflate, k_sc),
                                                    kraken_head_ry(clampf(bulge_amt, 0.0f, 1.0f), inflate, k_sc), head_tilt);
            const float head_y_min = crown_ceil + crown_h;
            const float ceil_soft  = 2.5f * k_sc; // eases into the ceiling
            const float ceil_h     = std::max(0.0f, ceil_soft - std::fabs(head_free_y - head_y_min)) / ceil_soft;
            const float k_head_y   = std::max(head_free_y, head_y_min) + ceil_h * ceil_h * ceil_soft * 0.25f;
            const float k_hcx    = vcx - lunge_amt * 6.5f * k_sc + recoil_x * k_sc;
            const float maw_off  = (15.5f - maw_open * 3.2f + chomp_amt * 2.2f + jaw_unhinge * 3.8f) * k_sc;
            const float maw_x    = k_hcx - std::sin(head_tilt) * maw_off;
            const float maw_y    = k_head_y + std::cos(head_tilt) * maw_off;

            // Smoothly integrated collar swirl phase (prevents t * variable whip!)
            if (t < 51.6f) kraken_collar_phase = t * 2.4f;
            else kraken_collar_phase += (2.4f + 4.8f * agony_thrash) * dt;

            // Tentacle breach spray (only emits while each individual arm is still above water!)
            if (emerge > 0.05f) {
                const float breach_x[7] = {-74.0f, -64.0f, -42.0f, 43.0f, 58.0f, 65.0f, 86.0f};
                const float breach_y[7] = { 34.0f,  24.0f,  22.0f, 22.0f, 36.0f, 24.0f, 38.0f};
                const int   breach_z[7] = {     2,      0,      0,     0,     2,     0,     2};
                const float breach_sink[7] = {fg_sinks[0], bg_sinks[0], bg_sinks[1], bg_sinks[4], fg_sinks[1], bg_sinks[5], fg_sinks[2]};
                float thrash_rate = 0.45f + 0.75f * roar + (1.0f - emerge) * 0.9f + agony_thrash * 1.6f;
                for (int b_i = 0; b_i < 7; ++b_i) {
                    if (breach_sink[b_i] > 0.72f) continue;
                    if (rng.frand() < 0.30f * thrash_rate) {
                        float bx = vcx + breach_x[b_i] * k_sc + rng.range(-3.8f, 3.8f) * sc;
                        float by = k_cy + breach_y[b_i] * k_sc;
                        float pwr = (24.0f + 26.0f * roar + 34.0f * agony_thrash) * (sc * 0.55f);
                        bool inky = (scorch > 0.35f && rng.frand() < 0.38f);
                        ps.spawn(bx, by, rng.range(-0.75f, 0.75f) * pwr - 10.0f, -rng.range(0.55f, 1.38f) * pwr,
                                 rng.range(0.35f, 0.78f), rng.range(0.65f, 1.25f) * (sc * 0.55f),
                                 inky ? Color{0.08f, 0.03f, 0.09f} : Color{0.84f, 0.95f, 1.0f},
                                 false, 88.0f * (sc * 0.52f), 1.4f, 0.032f, by + 2.0f * sc, breach_z[b_i]);
                    }
                }
            }

            // Suction mist droplets spiraling hungrily into the gaping throat
            if (suction > 0.12f && rng.frand() < suction * 0.95f) {
                float sa = rng.range(0.0f, 2.0f * PI);
                float sr = rng.range(24.0f, 44.0f) * sc;
                float sx = maw_x + std::cos(sa) * sr;
                float sy = maw_y + std::sin(sa) * sr * 0.72f;
                ps.spawn(sx, sy, (maw_x - sx) * 3.8f, (maw_y - sy) * 3.8f,
                         rng.range(0.18f, 0.30f), rng.range(0.65f, 1.25f),
                         {0.78f, 0.95f, 1.0f}, true, 0.0f, 0.2f, 0.035f, -1.0f, 2);
            }

            // Smoke & embers pouring out between clenched fangs (and venting from skull rupture post-blast!)
            if (choke_tremor > 0.15f && rng.frand() < choke_tremor * 0.95f) {
                float sx = maw_x + rng.range(-10.0f, 10.0f) * sc;
                float sy = maw_y + rng.range(-2.0f, 2.0f) * sc;
                bool is_spark = (rng.frand() < 0.45f);
                ps.spawn(sx, sy, rng.range(-28.0f, 28.0f) * sc, rng.range(-18.0f, 8.0f) * sc,
                         is_spark ? rng.range(0.18f, 0.32f) : rng.range(0.35f, 0.65f),
                         is_spark ? rng.range(0.8f, 1.4f) : rng.range(1.8f, 3.2f),
                         is_spark ? Color{1.0f, 0.78f, 0.22f} : Color{0.42f, 0.34f, 0.32f},
                         is_spark, is_spark ? 45.0f : -18.0f, 1.4f, is_spark ? 0.025f : 0.0f, -1.0f, 2);
            }
            if (rupture > 0.20f && head_sink < 0.45f && rng.frand() < 0.72f - 0.40f * death_collapse) {
                float sx = k_hcx + rng.range(-12.0f, 12.0f) * sc;
                float sy = k_head_y - rng.range(4.0f, 16.0f) * sc;
                bool ember = (rng.frand() < 0.28f && inner_blast > 0.1f);
                ps.spawn(sx, sy, rng.range(-16.0f, 22.0f) * sc, rng.range(-38.0f, -14.0f) * sc,
                         ember ? rng.range(0.25f, 0.52f) : rng.range(0.45f, 0.90f),
                         ember ? rng.range(0.75f, 1.25f) : rng.range(1.6f, 3.0f),
                         ember ? Color{1.0f, 0.68f, 0.18f} : Color{0.11f, 0.08f, 0.09f},
                         ember, ember ? 28.0f : -22.0f, 1.6f, 0.0f, -1.0f, 2);
            }

            // Precompute Black Pearl position
            float orbit = (t - 51.5f) * 0.32f;
            float m_sc = 0.92f * sc;
            float ship_base_x = W * (0.22f + 0.05f * std::cos(orbit));
            float mael_y = H * 0.57f + std::sin(orbit) * 2.2f * sc;
            float mael_bow_wy = mael_y;
            act5_pearl.update(ship_base_x, sc, m_sc, 1.0f, t, dt,
                              mael_y, 4.4f * sc, 42.0f, 1.2f,
                              0.5f, 11.5f, 4.0f, 9.0f, 3.2f, 1.05f, 0.24f, 12.0f, 1.25f, &mael_bow_wy);
            float ship_x = ship_base_x + act5_pearl.surge_x * sc + shx;
            float ship_y = act5_pearl.y + shy;
            float gun_x = ship_x + std::cos(act5_pearl.pitch) * 19.0f * m_sc;
            float gun_y = ship_y + std::sin(act5_pearl.pitch) * 19.0f * m_sc - 5.2f * m_sc;

            float look_x = gun_x, look_y = gun_y;
            if (t >= fire_t2 && t < catch_t2) {
                float u2 = clampf((t - fire_t2) / (catch_t2 - fire_t2), 0.0f, 1.0f);
                look_x = lerpf(gun_x, maw_x, u2);
                look_y = lerpf(gun_y, maw_y, u2) - 4.0f * u2 * (1.0f - u2) * 24.0f * sc;
            } else if (t >= fire_t1 && t < catch_t1) {
                float u1 = clampf((t - fire_t1) / (catch_t1 - fire_t1), 0.0f, 1.0f);
                look_x = lerpf(gun_x, maw_x, u1);
                look_y = lerpf(gun_y, maw_y, u1) - 4.0f * u1 * (1.0f - u1) * 19.0f * sc;
            }
            float tdx = look_x - maw_x, tdy = look_y - (k_cy - 6.0f * k_sc);
            float tdl = std::max(1.0f, std::hypot(tdx, tdy));

            // Launch & chomp particle bursts
            if (t >= fire_t1 && !kraken_fire1) {
                kraken_fire1 = true; shake = std::max(shake, 2.4f);
                act5_pearl.kick(-8.5f, 2.0f * sc, -0.30f);
                ps.explode(gun_x, gun_y, 34, 36.0f, {1.0f, 0.94f, 0.45f}, {1.0f, 0.32f, 0.05f}, 10.0f, 2);
                for (int si = 0; si < 14; ++si) {
                    ps.spawn(gun_x, gun_y, rng.range(10.0f, 36.0f), rng.range(-18.0f, 4.0f),
                             rng.range(0.55f, 1.15f), rng.range(2.0f, 3.8f), {0.62f, 0.58f, 0.54f}, false, -5.0f, 1.8f, 0.0f, -1.0f, 2);
                }
            }
            if (t >= fire_t2 && !kraken_fire2) {
                kraken_fire2 = true; shake = std::max(shake, 2.7f);
                act5_pearl.kick(-9.5f, 2.3f * sc, -0.34f);
                ps.explode(gun_x, gun_y, 36, 40.0f, {1.0f, 0.96f, 0.55f}, {1.0f, 0.38f, 0.06f}, 10.0f, 2);
            }
            if (t >= catch_t1 && !kraken_chomp1) {
                kraken_chomp1 = true; shake = std::max(shake, 3.8f);
                for (int k = 0; k < 42; ++k) {
                    float dir = (k % 2 == 0 ? -1.0f : 1.0f);
                    bool drool = (k < 24);
                    ps.spawn(maw_x + dir * rng.range(6.0f, 13.0f) * sc, maw_y + rng.range(-2.5f, 2.5f) * sc,
                             dir * rng.range(32.0f, 88.0f) * sc, rng.range(-28.0f, 14.0f) * sc,
                             drool ? rng.range(0.28f, 0.58f) : rng.range(0.22f, 0.45f),
                             drool ? rng.range(0.85f, 1.75f) : rng.range(0.8f, 1.5f),
                             drool ? Color{0.82f, 0.96f, 0.92f} : Color{1.0f, 0.78f, 0.25f},
                             !drool, 125.0f * (sc * 0.52f), 0.75f, 0.028f, -1.0f, 2);
                }
            }
            if (t >= catch_t2 && !kraken_chomp2) {
                kraken_chomp2 = true; shake = std::max(shake, 4.4f);
                for (int k = 0; k < 48; ++k) {
                    float dir = (k % 2 == 0 ? -1.0f : 1.0f);
                    bool wood = (k >= 22 && k < 32);
                    Color pc = wood ? Color{0.44f, 0.24f, 0.10f}
                             : (k < 22 ? Color{0.84f, 0.96f, 0.94f} : Color{1.0f, 0.86f, 0.30f});
                    ps.spawn(maw_x + dir * rng.range(6.0f, 13.0f) * sc, maw_y + rng.range(-2.5f, 2.5f) * sc,
                             dir * rng.range(38.0f, 96.0f) * sc, rng.range(-34.0f, 16.0f) * sc,
                             rng.range(0.26f, 0.62f), rng.range(0.9f, 1.9f),
                             pc, k >= 32, 120.0f * (sc * 0.52f), 0.70f, 0.026f, -1.0f, 2);
                }
            }
            // INTERNAL DETONATION #1 (62.50s): flame jets + shattered fangs + barrel staves + ink spray!
            if (t >= hit_t1 && !kraken_blast1) {
                kraken_blast1 = true; shake = 8.5f; flash_white = 0.08f;
                act5_pearl.kick(-11.0f, -2.5f * sc, -0.32f); // shockwave slams the Black Pearl back too!
                for (int k = 0; k < 120; ++k) {
                    float ang = rng.range(0.0f, 2.0f * PI);
                    float sp = rng.range(34.0f, 102.0f) * sc;
                    Color fc = lerp_col({1.0f, 0.96f, 0.58f}, {1.0f, 0.26f, 0.04f}, rng.frand());
                    ps.spawn(maw_x, maw_y, std::cos(ang) * sp, std::sin(ang) * sp * 0.82f,
                             rng.range(0.30f, 0.72f), rng.range(0.9f, 2.2f), fc, true, 26.0f, 1.25f, 0.025f, -1.0f, 2);
                }
                // Flying shattered white ivory fangs + oak staves + dark kraken ink globs!
                for (int k = 0; k < 44; ++k) {
                    float ang = rng.range(0.0f, 2.0f * PI);
                    float sp = rng.range(42.0f, 106.0f) * sc;
                    Color dc = (k < 12) ? Color{0.96f, 0.92f, 0.80f} // ivory fang shards!
                             : (k < 26) ? Color{0.48f, 0.26f, 0.10f} // barrel oak staves
                                        : Color{0.09f, 0.02f, 0.06f}; // dark crimson-purple ink!
                    ps.spawn(maw_x, maw_y, std::cos(ang) * sp, std::sin(ang) * sp - 18.0f,
                             rng.range(0.50f, 1.15f), rng.range(0.85f, 1.55f),
                             dc, false, 118.0f * (sc * 0.52f), 0.55f, 0.042f, -1.0f, 2);
                }
            }
            // INTERNAL DETONATION #2 (62.72s): skull crown rupture blast + massive ink & soot eruption!
            if (t >= hit_t2 && !kraken_blast2) {
                kraken_blast2 = true; shake = 11.0f; flash_white = 0.11f;
                act5_pearl.kick(-14.0f, -3.2f * sc, -0.40f);
                for (int k = 0; k < 145; ++k) {
                    float ang = rng.range(0.0f, 2.0f * PI);
                    float sp = rng.range(42.0f, 122.0f) * sc;
                    Color fc = lerp_col({1.0f, 0.98f, 0.72f}, {1.0f, 0.30f, 0.04f}, rng.frand());
                    ps.spawn(maw_x, maw_y - 4.0f * sc, std::cos(ang) * sp, std::sin(ang) * sp * 0.82f,
                             rng.range(0.36f, 0.85f), rng.range(1.0f, 2.4f), fc, true, 22.0f, 1.3f, 0.026f, -1.0f, 2);
                }
                // Heavy dark ink, charred tissue chunks & flying fangs from crown rupture!
                for (int k = 0; k < 56; ++k) {
                    float ang = rng.range(-PI * 0.92f, -PI * 0.08f);
                    float sp = rng.range(48.0f, 118.0f) * sc;
                    Color dc = (k < 24) ? Color{0.10f, 0.025f, 0.055f}
                             : (k < 40) ? Color{0.28f, 0.075f, 0.12f}
                                        : Color{0.96f, 0.91f, 0.78f};
                    ps.spawn(k_hcx + rng.range(-6.0f, 6.0f) * sc, k_head_y - 10.0f * sc,
                             std::cos(ang) * sp, std::sin(ang) * sp,
                             rng.range(0.58f, 1.25f), rng.range(0.85f, 1.60f),
                             dc, false, 134.0f * (sc * 0.52f), 0.50f, 0.040f, -1.0f, 2);
                }
                for (int k = 0; k < 34; ++k) {
                    ps.spawn(maw_x + rng.range(-8.0f, 8.0f) * sc, maw_y + rng.range(-6.0f, 6.0f) * sc,
                             rng.range(-42.0f, 42.0f) * sc, rng.range(-48.0f, -12.0f) * sc,
                             rng.range(0.60f, 1.18f), rng.range(1.8f, 3.6f),
                             lerp_col({0.10f, 0.08f, 0.09f}, {0.36f, 0.22f, 0.14f}, rng.frand()),
                             false, -14.0f, 2.2f, 0.0f, -1.0f, 2);
                }
            }
            // The head slams into the sea: wall of water, black ink, and a swell that throws the Pearl
            if (t >= tl::PLUNGE && !kraken_splash) {
                kraken_splash = true; shake = std::max(shake, 8.0f);
                act5_pearl.kick(-10.0f, -2.6f * sc, -0.30f);
                const float sy = k_cy + 19.0f * k_sc;
                ps.hydro_splash(k_hcx, sy, 260, 124.0f * sc, sc, {0.72f, 0.94f, 0.99f}, -20.0f, 2);
                ps.hydro_splash(k_hcx - 22.0f * k_sc, sy, 90, 70.0f * sc, sc, {0.72f, 0.94f, 0.99f}, -26.0f, 2);
                ps.hydro_splash(k_hcx + 24.0f * k_sc, sy, 110, 82.0f * sc, sc, {0.72f, 0.94f, 0.99f}, 18.0f, 2);
                for (int k = 0; k < 65; ++k) {
                    ps.spawn(k_hcx + rng.range(-22.0f, 22.0f) * sc, sy,
                             rng.range(-52.0f, 52.0f) * sc, -rng.range(42.0f, 118.0f) * sc,
                             rng.range(0.48f, 1.08f), rng.range(0.75f, 1.45f),
                             lerp_col({0.06f, 0.02f, 0.06f}, {0.18f, 0.06f, 0.14f}, rng.frand()),
                             false, 136.0f * (sc * 0.52f), 0.7f, 0.044f, -1.0f, 2);
                }
            }
            // Each arm slaps the water where its middle comes down
            const float arm_x[8] = {-64.0f, -42.0f, -19.0f, 19.0f, 43.0f, 65.0f, -60.0f, 86.0f};
            for (int a = 0; a < 8; ++a) {
                if (kraken_arm_down[a] || t < tl::ARM_FALL[a] + tl::ARM_DROP) continue;
                kraken_arm_down[a] = true; shake = std::max(shake, 2.2f);
                const bool  fg   = a >= 6;
                const float side = (arm_x[a] < 0.0f) ? -1.0f : 1.0f;
                const float ax   = clampf(vcx + (arm_x[a] + side * 16.0f) * k_sc, 10.0f * sc, W - 10.0f * sc);
                ps.hydro_splash(ax, fg ? H * 0.92f + shy : k_cy + 19.6f * k_sc, fg ? 110 : 80, (fg ? 66.0f : 54.0f) * sc, sc,
                                {0.78f, 0.94f, 1.0f}, side * 14.0f, fg ? 2 : 1);
            }
            // Its last air breaks the surface over the sinking head
            for (int a = 0; a < 3; ++a) {
                if (kraken_bubble[a] || t < tl::BUBBLES[a]) continue;
                kraken_bubble[a] = true;
                ps.hydro_splash(k_hcx + (a - 1) * 9.0f * k_sc, k_cy + 18.0f * k_sc, 46 - 10 * a, (34.0f - 7.0f * a) * sc, sc,
                                {0.70f, 0.86f, 0.92f}, 0.0f, 1);
            }
            if (t > tl::PLUNGE + 0.5f && t < tl::BUBBLES[2] + 0.4f && rng.frand() < 0.55f) {
                ps.spawn(k_hcx + rng.range(-15.0f, 15.0f) * k_sc, k_cy + rng.range(17.0f, 20.5f) * k_sc,
                         rng.range(-5.0f, 5.0f) * sc, -rng.range(4.0f, 13.0f) * sc, rng.range(0.25f, 0.60f),
                         rng.range(0.7f, 1.25f), {0.86f, 0.95f, 1.0f}, false, 26.0f * (sc * 0.52f), 1.2f, 0.02f, -1.0f, 1);
            }
            // The last claw closes on nothing and is gone
            if (t >= tl::CLAW_GONE - 0.05f && !kraken_claw_snap) {
                kraken_claw_snap = true;
                ps.hydro_splash(vcx + 34.0f * k_sc, H * 0.92f + shy, 58, 52.0f * sc, sc, {0.82f, 0.95f, 1.0f}, -8.0f, 2);
            }

            KrakenState ks;
            ks.roar_amt       = roar;
            ks.rise           = emerge;
            ks.l_flash        = l_flash;
            ks.blast_flinch   = blast_flinch;
            ks.inner_blast    = inner_blast;
            ks.jaw_open_boost = jaw_open_boost;
            ks.chomp          = chomp_amt;
            ks.bulge          = bulge_amt;
            ks.bulge_pos      = bulge_pos;
            ks.lunge          = lunge_amt;
            ks.eye_shock      = eye_shock;
            ks.choke_tremor   = choke_tremor;
            ks.gill_vent      = gill_vent;
            ks.drool_amt      = drool_amt;
            ks.suction        = suction;
            ks.target_dx      = tdx / tdl;
            ks.target_dy      = tdy / tdl;
            ks.impact_sil     = impact_sil;
            ks.blast_shock    = blast_shock;
            ks.inflate        = inflate;
            ks.head_tilt      = head_tilt;
            ks.recoil_x       = recoil_x;
            ks.recoil_y       = recoil_y;
            ks.head_sink      = head_sink;
            ks.rupture        = rupture;
            ks.scorch         = scorch;
            ks.agony          = agony;
            ks.eye_roll       = eye_roll;
            ks.jaw_unhinge    = jaw_unhinge;
            ks.agony_thrash   = agony_thrash;
            ks.death_collapse = death_collapse;
            ks.teeth_damage   = teeth_damage;
            ks.sever_on       = (t >= hit_t2);
            ks.head_y         = k_head_y;
            ks.head_y_min     = head_y_min;
            ks.collar_phase   = kraken_collar_phase;
            for (int i = 0; i < 6; ++i) { ks.bg_sinks[i] = bg_sinks[i]; ks.bg_falls[i] = bg_falls[i]; }
            for (int i = 0; i < 3; ++i) { ks.fg_sinks[i] = fg_sinks[i]; ks.fg_falls[i] = fg_falls[i]; }

            // LAYER 1: Kraken rendered 100% SOLID OPAQUE into scratch copy, then PHYSICALLY CLIPPED
            //          under the concave boiling vortex waterline (ZERO ghost alpha transparency!).
            {
                Canvas bg_snap = cv;
                draw_kraken_back(cv, vcx, k_cy, k_sc, t, ks);
                if (head_sink > 0.01f || boil_amt > 0.05f) {
                    const float ink_w = clampf(scorch * 0.85f, 0.0f, 1.0f);
                    for (int x = 0; x < W; ++x) {
                        float lip = kraken_waterline_y(float(x), vcx, k_cy, k_sc, t, boil_amt);
                        int y_lip = std::clamp(int(std::floor(lip)), 0, H - 1);
                        // Below vortex waterline: restore raging whirlpool water cleanly (occludes Kraken!)
                        for (int y = y_lip + 1; y < H; ++y) {
                            size_t idx = size_t(y) * W + x;
                            cv.r[idx] = bg_snap.r[idx];
                            cv.g[idx] = bg_snap.g[idx];
                            cv.b[idx] = bg_snap.b[idx];
                        }
                        // Soft clustered whitewater meniscus right where flesh breaks the smooth vortex lip!
                        if (head_sink > 0.02f && head_sink < 1.22f) {
                            size_t lip_idx = size_t(y_lip) * W + x;
                            float lip_diff = std::fabs(cv.r[lip_idx] - bg_snap.r[lip_idx])
                                           + std::fabs(cv.g[lip_idx] - bg_snap.g[lip_idx])
                                           + std::fabs(cv.b[lip_idx] - bg_snap.b[lip_idx]);
                            // Check 1px above too so thick tentacles crossing the lip get a lush wet seam
                            int y_up = std::max(0, y_lip - 1);
                            size_t up_idx = size_t(y_up) * W + x;
                            float up_diff = std::fabs(cv.r[up_idx] - bg_snap.r[up_idx])
                                          + std::fabs(cv.g[up_idx] - bg_snap.g[up_idx])
                                          + std::fabs(cv.b[up_idx] - bg_snap.b[up_idx]);
                            if (lip_diff > 0.06f || up_diff > 0.06f) {
                                float fn = vnoise2(float(x) * 0.28f + t * 5.0f, t * 3.5f);
                                float lip_frac = lip - float(y_lip);
                                // Subtle shadow band directly above lip (wet contact), frothy foam crest on lip
                                cv.blend_px(x, std::max(0, y_lip - 2), {0.06f, 0.12f, 0.18f}, 0.28f * fn);
                                cv.blend_px(x, y_up, lerp_col({0.66f, 0.86f, 0.94f}, {0.92f, 0.98f, 1.0f}, fn), (0.45f + 0.35f * fn) * (1.0f - lip_frac * 0.35f));
                                cv.blend_px(x, y_lip, lerp_col({0.80f, 0.94f, 0.99f}, {0.98f, 1.0f, 1.0f}, fn), 0.72f + 0.24f * fn);
                                if (y_lip + 1 < H) {
                                    cv.blend_px(x, y_lip + 1, lerp_col({0.58f, 0.80f, 0.90f}, {0.10f, 0.05f, 0.12f}, ink_w * 0.40f), 0.42f * fn);
                                }
                            }
                        }
                    }
                }
            }
            draw_ps_plane(0);

            // LAYER 2: Black Pearl desperately riding maelstrom swells
            draw_galleon(cv, ship_x, ship_y, m_sc, act5_pearl.pitch, 1.0f, SHIP_PEARL, t, l_flash);
            ps.emit_hull_hydrodynamics(ship_x, ship_y, act5_pearl.pitch, act5_pearl.vy, act5_pearl.vpitch,
                                       1.0f, m_sc, sc, mael_bow_wy, 1.0f, -28.0f, {0.78f, 0.93f, 0.99f}, 1);
            draw_ps_plane(1);

            // LAYER 3: Colossal Foreground Parallax Tentacles plunging solidly beneath bottom waterline!
            draw_kraken_front(cv, vcx, k_cy, k_sc, t, roar, emerge, l_flash, ks, snatch_amt);

            // LAYER 3.5: Heavy Tumbling Gunpowder Rum-Barrels arcing straight INTO THE KRAKEN'S WAITING FANGS!
            auto draw_rum_bomb = [&](float t_fire, float t_hit, float arc_h, float spin_dir) {
                if (t < t_fire || t >= t_hit) return;
                float u = clampf((t - t_fire) / (t_hit - t_fire), 0.0f, 1.0f);
                if (t - t_fire < 0.16f) {
                    float mf = 1.0f - (t - t_fire) / 0.16f;
                    cv.glow_circle(gun_x, gun_y, 14.0f * sc * mf, {1.0f, 0.88f, 0.35f}, 1.25f * mf);
                }
                float bx = lerpf(gun_x, maw_x, u);
                float by = lerpf(gun_y, maw_y, u) - 4.0f * u * (1.0f - u) * arc_h * sc;
                float depth_sc = (u > 0.80f) ? lerpf(1.0f, 0.50f, (u - 0.80f) / 0.20f) : 1.0f;
                float fade_maw = (u > 0.90f) ? lerpf(1.0f, 0.55f, (u - 0.90f) / 0.10f) : 1.0f;
                float rad = 4.1f * sc * depth_sc;
                float ang = (t - t_fire) * 13.5f * spin_dir;
                float ca = std::cos(ang), sa = std::sin(ang);

                for (int tr = 1; tr <= 8; ++tr) {
                    float tu = std::max(0.0f, u - tr * 0.028f);
                    float tx = lerpf(gun_x, maw_x, tu);
                    float ty = lerpf(gun_y, maw_y, tu) - 4.0f * tu * (1.0f - tu) * arc_h * sc;
                    float tf = 1.0f - float(tr) / 9.0f;
                    cv.glow_circle(tx, ty, rad * (1.25f + (1.0f - tf) * 0.85f),
                                   lerp_col({1.0f, 0.26f, 0.04f}, {1.0f, 0.88f, 0.32f}, tf), tf * 0.62f);
                }
                const float hw = rad * 1.18f, hh = rad * 0.90f;
                auto kp = [&](float lx, float ly) -> std::pair<float,float> {
                    return {bx + lx * ca - ly * sa, by + lx * sa + ly * ca};
                };
                std::vector<std::pair<float,float>> keg_out = {kp(-hw*1.08f, -hh*1.08f), kp(hw*1.08f, -hh*1.08f), kp(hw*1.08f, hh*1.08f), kp(-hw*1.08f, hh*1.08f)};
                std::vector<std::pair<float,float>> keg_lo  = {kp(-hw, -hh), kp(hw, -hh), kp(hw, hh), kp(-hw, hh)};
                std::vector<std::pair<float,float>> keg_hi  = {kp(-hw, -hh), kp(hw, -hh), kp(hw, -hh*0.05f), kp(-hw, -hh*0.05f)};
                cv.fill_poly(keg_out, {0.06f, 0.02f, 0.01f}, fade_maw * 0.85f);
                cv.fill_poly(keg_lo,  {0.34f, 0.16f, 0.06f}, fade_maw);
                cv.fill_poly(keg_hi,  {0.58f, 0.30f, 0.11f}, fade_maw);
                for (float hx_f : {-0.54f, 0.54f}) {
                    auto ha = kp(hx_f * hw, -hh), hb = kp(hx_f * hw, hh);
                    cv.draw_thick_line(ha.first, ha.second, hb.first, hb.second, 0.95f * sc * depth_sc, {0.14f, 0.15f, 0.19f}, fade_maw);
                }
                auto fu = kp(0.0f, -hh * 1.48f);
                cv.draw_thick_line(bx, by - hh * 0.2f * ca, fu.first, fu.second, 0.7f * sc * depth_sc, {0.82f, 0.62f, 0.36f}, fade_maw);
                cv.glow_circle(fu.first, fu.second, 6.8f * sc * depth_sc, {1.0f, 0.72f, 0.18f}, 1.35f * fade_maw);
                cv.fill_circle(fu.first, fu.second, 1.55f * sc * depth_sc, {1.0f, 1.0f, 0.86f}, fade_maw, true);
                if (rng.frand() < 0.92f) {
                    ps.spawn(fu.first, fu.second, rng.range(-18.0f, 8.0f), rng.range(-16.0f, 10.0f),
                             rng.range(0.18f, 0.36f), rng.range(0.8f, 1.55f), {1.0f, 0.82f, 0.28f}, true, 16.0f, 0.8f, 0.016f, -1.0f, 2);
                }
            };
            draw_rum_bomb(fire_t1, catch_t1, 19.0f,  1.0f);
            draw_rum_bomb(fire_t2, catch_t2, 25.0f, -1.20f);

            draw_ps_plane(2);

            // LAYER 4: Crashing Foreground Maelstrom Rim Swell framing the bottom edge of the vortex!
            {
                WaveLayer wst{};
                wst.deep_col       = {0.003f, 0.014f, 0.035f};
                wst.body_col       = {0.016f, 0.115f, 0.175f};
                wst.sss_col        = {0.06f,  0.48f,  0.52f};
                wst.foam_col       = {0.84f,  0.96f,  1.00f};
                wst.sky_spec_col   = {0.48f,  0.70f,  0.96f};
                wst.sky_spec_amt   = 0.10f + l_flash * 0.58f;
                wst.foam_intensity = 0.82f;
                wst.sss_intensity  = 0.58f;
                wst.layer_alpha    = 0.92f;
                wst.spindrift_rate = 0.85f;
                wst.wind_vx        = -34.0f;
                wst.particle_layer = 3;
                wst.place(W, sc, t * 46.0f, H * 0.92f, 3.6f * sc, 1.4f, 1.2f, shy);
                draw_ocean_wave_layer(cv, ps, rng, sc, t, wst, HiddenBelow(W, H));
            }

            // Driving hurricane spray & maelstrom rain whipping diagonally into the vortex!
            for (int r_i = 0; r_i < 65; ++r_i) {
                float rx = std::fmod(rng.frand() * W * 1.4f - t * 85.0f + W * 10.0f, float(W));
                float ry = std::fmod(rng.frand() * H + t * 155.0f, float(H));
                cv.draw_thick_line(rx, ry, rx - 2.6f, ry + 4.4f, 0.65f, {0.62f, 0.80f, 0.94f}, 0.26f + l_flash * 0.30f, true);
            }

            // Sonic roar shockwave rings!
            for (float rt : {54.5f, 59.8f}) {
                float ra = t - rt;
                if (ra > 0.0f && ra < 2.2f) {
                    for (int r_i = 0; r_i < 3; ++r_i) {
                        float rad = (ra * 42.0f - r_i * 11.0f) * sc;
                        if (rad > 2.0f) {
                            cv.draw_ring(vcx, H * 0.50f, rad, 2.2f * sc, {1.0f, 0.42f, 0.15f},
                                         clampf(1.0f - ra / 2.2f, 0.0f, 1.0f) * 0.65f, true);
                        }
                    }
                }
            }

            // Controlled directional blast core, crisp shockwave rings & anime radial impact lines!
            if (t >= 62.50f && t < 64.15f) {
                float bf = (t - 62.50f) / 1.65f;
                float br = (8.0f + bf * 52.0f) * sc;
                float bi = (1.0f - bf) * (1.0f - bf);
                cv.glow_circle(maw_x, maw_y, std::min(br * 0.80f, 20.0f * sc), {1.0f, 0.32f, 0.04f}, bi * 0.46f);
                cv.glow_circle(maw_x, maw_y, std::min(br * 0.38f, 10.5f * sc), {1.0f, 0.94f, 0.56f}, bi * 0.56f);
                cv.draw_ring(maw_x, maw_y, br * 1.15f, (2.6f - bf * 1.4f) * sc, {1.0f, 0.80f, 0.26f}, bi * 0.88f, true);
                if (t >= 62.72f) {
                    float bf2 = clampf((t - 62.72f) / 1.25f, 0.0f, 1.0f);
                    float bi2 = (1.0f - bf2) * (1.0f - bf2);
                    cv.draw_ring(maw_x, maw_y, (6.0f + bf2 * 60.0f) * sc, 2.0f * sc, {1.0f, 0.95f, 0.72f}, bi2 * 0.82f, true);
                }
                // Razor-sharp radial impact speed-lines on both detonation impact frames!
                auto draw_impact_rays = [&](float dt_hit, float dur, int seed_i, float max_len) {
                    if (dt_hit < 0.0f || dt_hit >= dur) return;
                    float ia = 1.0f - dt_hit / dur;
                    for (int ri = 0; ri < 16; ++ri) {
                        float a = float(ri) * (2.0f * PI / 16.0f) + std::sin(float(ri * 13 + seed_i)) * 0.16f;
                        float sa_r = std::sin(a);
                        // Shorten rays pointing straight upward so the title header stays razor-clean
                        float up_trim = (sa_r < -0.50f) ? 0.52f : 1.0f;
                        float r_in  = (14.0f + (ri % 3) * 6.0f + dt_hit * 180.0f * up_trim) * sc;
                        float r_out = r_in + (12.0f + (ri % 4) * 7.0f) * max_len * up_trim * sc * ia;
                        Color rc = (ri % 3 == 0) ? Color{1.0f, 0.98f, 0.84f} : Color{1.0f, 0.62f, 0.18f};
                        float y_end = std::max(float(H) * 0.125f, maw_y + sa_r * r_out * 0.84f);
                        float y_beg = maw_y + sa_r * r_in * 0.84f;
                        if (y_beg > float(H) * 0.135f) {
                            cv.draw_thick_line(maw_x + std::cos(a) * r_in, y_beg,
                                               maw_x + std::cos(a) * r_out, y_end,
                                               (0.42f + 0.52f * ia) * sc, rc, ia * 0.85f, true);
                        }
                    }
                };
                draw_impact_rays(t - hit_t1, 0.085f, 1, 1.0f);
                draw_impact_rays(t - hit_t2, 0.105f, 7, 1.25f);
            }

            // Tight 1px chromatic punch strictly on the detonation peak (0.09s) BEFORE title text!
            {
                bool punch = (t >= hit_t1 && t < hit_t1 + 0.075f) || (t >= hit_t2 && t < hit_t2 + 0.095f);
                if (punch) {
                    std::vector<float> r_copy = cv.r, b_copy = cv.b;
                    for (int y = 0; y < H; ++y) {
                        int row = y * W;
                        for (int x = 0; x < W; ++x) {
                            cv.r[row + x] = r_copy[row + std::max(0, x - 1)];
                            cv.b[row + x] = b_copy[row + std::min(W - 1, x + 1)];
                        }
                    }
                }
            }

            float cap_a = smoothstep(52.0f, 53.2f, t) * (1.0f - smoothstep(57.2f, 58.4f, t));
            draw_text_centered(cv, "RELEASE THE KRAKEN!", H * 0.068f, std::max(1, int(std::round(W / 145.0f))),
                               {1.0f, 0.60f, 0.25f}, {0.95f, 0.12f, 0.15f}, cap_a);
            draw_text_centered(cv, "HELLO BEASTIE!", beastie_cy, beastie_sc,
                               {1.0f, 0.98f, 0.68f}, {1.0f, 0.44f, 0.06f}, beastie_a);
        }

        // =====================================================================
        // ACT 6 (tl::ACT6 - tl::ACT7): THE GREEN FLASH — CARIBBEAN SUNSET HORIZON
        // =====================================================================
        else if (t < tl::ACT7) {
            act_title = "ACT VI : THE GREEN FLASH";
            float u = (t - tl::ACT6) / (tl::ACT7 - tl::ACT6);
            float hor = H * 0.58f;

            // Legendary emerald GREEN FLASH peaking 3.8s in as the last rim of the sun slips under!
            float green_flash = std::exp(-std::pow((t - tl::ACT6 - 3.8f) / 1.10f, 2.0f));
            float sun_x = W * 0.54f;
            float sun_y = lerpf(hor - 13.5f * sc, hor + 5.5f * sc, smoothstep(0.0f, 0.64f, u));
            float sun_r = 13.8f * sc;

            // Painterly Sunset Sky + Crepuscular Sunbeams + Gold/Emerald Underlit Tropical Clouds!
            const Color ray_col = lerp_col({1.0f, 0.72f, 0.28f}, {0.18f, 1.0f, 0.62f}, green_flash * 0.92f);
            const Color cl_dk   = lerp_col({0.20f, 0.08f, 0.22f}, {0.07f, 0.05f, 0.14f}, smoothstep(0.4f, 1.0f, u));
            const Color cl_rim  = lerp_col({1.00f, 0.68f, 0.24f}, {0.22f, 1.00f, 0.65f}, green_flash * 0.88f);
            const float ray_fade = 1.0f - smoothstep(0.68f, 0.98f, u) * 0.7f;
            std::vector<float> cw1_x(W), rim_x(W);
            for (int x = 0; x < W; ++x) {
                cw1_x[x] = std::sin(x * 0.035f + t * 0.22f);
                rim_x[x] = std::exp(-std::pow((float(x) - sun_x) / (W * 0.45f), 2.0f));
            }
            parallel_for(0, int(hor), [&](int y) {
                float fy = float(y) / std::max(1.0f, hor);
                Color top_c = lerp_col({0.06f, 0.035f, 0.17f}, {0.015f, 0.025f, 0.095f}, smoothstep(0.38f, 1.0f, u));
                Color mid_c = lerp_col({0.58f, 0.15f, 0.28f},  {0.18f,  0.065f, 0.20f},  smoothstep(0.38f, 1.0f, u));
                Color hor_c = lerp_col({1.00f, 0.54f, 0.13f},  {0.48f,  0.20f,  0.14f},  smoothstep(0.48f, 1.0f, u));
                Color base_sky = (fy < 0.54f) ? lerp_col(top_c, mid_c, fy / 0.54f)
                                              : lerp_col(mid_c, hor_c, (fy - 0.54f) / 0.46f);
                float g_band = std::exp(-std::pow((1.0f - fy) / 0.36f, 2.0f));
                const float sdy = (float(y) - std::min(sun_y, hor)) / std::max(1.0f, sc);
                const float cw1_y = std::cos(y * 0.16f - 0.5f);
                const float cloud_y = std::sin(clampf((fy - 0.14f) / 0.72f, 0.0f, 1.0f) * PI);
                const float rim_y = smoothstep(0.20f, 0.78f, fy);
                for (int x = 0; x < W; ++x) {
                    Color sky = base_sky;
                    // Radial crepuscular sunbeams fanning across the sky from the setting sun
                    float sdx = (float(x) - sun_x) / std::max(1.0f, sc);
                    float sdist = std::sqrt(sdx * sdx + sdy * sdy);
                    float sang  = std::atan2(sdy, sdx);
                    float rays  = powi<3>(0.5f + 0.5f * std::sin(sang * 9.0f + t * 0.25f));
                    float ray_env = std::exp(-sdist / 58.0f) * ray_fade;
                    sky = sky + ray_col * (rays * ray_env * (0.28f + 0.50f * green_flash));

                    // Sculpted drifting tropical cumulus bands lit fiery gold/emerald from underneath!
                    if (fy > 0.14f && fy < 0.86f) {
                        float cw1 = cw1_x[x] * cw1_y;
                        float cw2 = std::sin(x * 0.085f - t * 0.35f + y * 0.10f) * 0.48f;
                        float cloud = smoothstep(0.24f, 0.82f, 0.5f + 0.42f * (cw1 + cw2)) * cloud_y;
                        if (cloud > 0.01f) {
                            // Bottom edge of cloud catches bright sun/green-flash rim light
                            float rim = rim_y * rim_x[x];
                            Color cl_col = lerp_col(cl_dk, cl_rim, clampf(rim * (0.65f + 0.35f * cloud), 0.0f, 1.0f));
                            sky = lerp_col(sky, cl_col, cloud * 0.65f);
                        }
                    }

                    // Green flash emerald horizon radiance
                    sky = lerp_col(sky, {0.10f, 1.0f, 0.52f}, green_flash * g_band * 0.68f);
                    cv.set_px(x, y, sky);
                }
            });

            // Early evening stars emerging at top
            for (const auto& s : stars) {
                if (s.y < 0.42f) {
                    int sx = int(s.x * W), sy = int(s.y * hor);
                    float tw = (0.5f + 0.5f * std::sin(t * 2.5f + s.ph)) * smoothstep(0.32f, 0.92f, u);
                    cv.add_px(sx, sy, {0.95f, 0.92f, 1.0f}, s.b * tw);
                }
            }

            // Setting Sun clipped cleanly at the horizon with warm atmospheric halo
            if (sun_y - sun_r < hor) {
                cv.glow_circle(sun_x, std::min(sun_y, hor), sun_r * 2.4f,
                               lerp_col({1.0f, 0.62f, 0.18f}, {0.18f, 1.0f, 0.58f}, green_flash * 0.85f), 0.42f);
                int x0 = std::max(0, int(sun_x - sun_r - 2));
                int x1 = std::min(W - 1, int(sun_x + sun_r + 2));
                int y0 = std::max(0, int(sun_y - sun_r - 2));
                int y1 = std::min(int(hor) - 1, int(sun_y + sun_r + 2));
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        float d = std::hypot(x - sun_x, y - sun_y) / sun_r;
                        if (d < 1.0f) {
                            Color sc_sun = lerp_col({1.0f, 0.97f, 0.70f}, {1.0f, 0.52f, 0.12f}, d * d);
                            sc_sun = lerp_col(sc_sun, {0.35f, 1.0f, 0.68f}, green_flash * 0.88f);
                            cv.set_px(x, y, sc_sun);
                        }
                    }
                }
            }

            // Distant Caribbean Island Headland Silhouette on the far-right horizon (adds depth & scale!)
            {
                Color isl_col = lerp_col({0.09f, 0.045f, 0.10f}, {0.03f, 0.08f, 0.09f}, green_flash * 0.55f);
                for (int x = int(W * 0.72f); x < W; ++x) {
                    float ix = (float(x) - W * 0.89f) / (W * 0.16f);
                    float h = (std::exp(-ix * ix * 2.4f) * 9.5f
                               + std::exp(-std::pow((ix + 0.85f) * 2.6f, 2.0f)) * 4.5f
                               + std::sin(x * 0.15f) * 0.8f) * sc;
                    if (h > 0.5f) {
                        for (int y = std::max(0, int(hor - h)); y < int(hor); ++y) {
                            cv.set_px(x, y, isl_col);
                        }
                    }
                }
            }

            // Legendary Pure Horizontal Anamorphic Emerald Horizon Flare during the Green Flash!
            if (green_flash > 0.02f) {
                cv.glow_circle(sun_x, hor, 44.0f * sc, {0.10f, 1.0f, 0.52f}, green_flash * 0.92f);
                cv.draw_thick_line(0, hor, float(W), hor, 2.8f * sc, {0.26f, 1.0f, 0.66f}, green_flash * 0.78f, true);
                float streak_w = (48.0f + 36.0f * green_flash) * sc;
                cv.draw_thick_line(sun_x - streak_w, hor, sun_x + streak_w, hor, 1.2f * sc, {0.82f, 1.0f, 0.92f}, green_flash * 0.95f, true);
                cv.glow_circle(sun_x, hor, 12.0f * sc * green_flash, {0.75f, 1.0f, 0.88f}, green_flash * 0.75f);
            }

            // Calm glittering Caribbean ocean: restored high-res aperiodic sun/emerald path
            // with analytical adaptive anisotropic SSAA (crisp shimmering water, zero horizon moire!)
            {
                const float inv_sc = 1.0f / std::max(0.35f, sc);
                const float sea_h  = std::max(1.0f, float(H) - hor);
                const float inv_sh = 1.0f / sea_h;
                const Color ref_col = lerp_col({1.0f, 0.68f, 0.22f}, {0.15f, 1.0f, 0.58f}, green_flash * 0.88f);
                const float glt_tx  = -t * 0.26f + 27.3f;
                const int   y_sea0  = std::max(0, int(std::floor(hor)));

                parallel_for(y_sea0, H, [&](int y) {
                    thread_local std::vector<Color> row_acc;
                    const float fy_c      = clampf((float(y) - hor) * inv_sh, 0.0f, 1.0f);
                    const float p_depth_c = std::pow(fy_c + 0.06f, 0.58f);
                    const float dr_dy_c   = 0.52f * std::pow(fy_c + 0.02f, -0.48f) * 28.0f * inv_sh;
                    const float fx_glt    = 0.22f * inv_sc / p_depth_c;
                    const float fy_glt    = dr_dy_c * 1.75f;
                    int nx = std::clamp(int(std::ceil(fx_glt * 3.2f)), 1, 4);
                    int ny = std::clamp(int(std::ceil(fy_glt * 3.2f)), 1, 10);
                    const float inv_taps = 1.0f / float(nx * ny);

                    row_acc.assign(W, Color{0.0f, 0.0f, 0.0f});
                    for (int iy = 0; iy < ny; ++iy) {
                        const float sy = (float(iy) + 0.5f) / float(ny) - 0.5f;
                        const float y_s = std::max(hor, float(y) + sy);
                        const float fy = clampf((y_s - hor) * inv_sh, 0.0f, 1.0f);
                        const float p_depth  = std::pow(fy + 0.06f, 0.58f);
                        const float inv_pd   = 1.0f / p_depth;
                        const float r_row    = std::pow(fy + 0.02f, 0.52f) * 28.0f;
                        const float k_rx     = 0.085f * inv_sc * inv_pd;
                        const float k_gx     = 0.22f  * inv_sc * inv_pd;
                        const float r_y      = r_row - t * 0.60f;
                        const float g_y      = r_row * 1.75f + t * 0.48f;
                        const float inv_ww   = 1.0f / (sun_r * (2.6f + fy * 4.5f));
                        const float inv_cw   = 1.0f / (sun_r * (0.95f + fy * 3.1f));
                        const float wide_amp = 0.16f - fy * 0.06f;
                        const float core_amp = 0.92f - fy * 0.30f;
                        const Color base_row = lerp_col({0.14f, 0.105f, 0.21f}, {0.015f, 0.042f, 0.108f}, fy);

                        for (int ix = 0; ix < nx; ++ix) {
                            const float sx = (float(ix) + 0.5f) / float(nx) - 0.5f;
                            for (int x = 0; x < W; ++x) {
                                const float x_s = float(x) + sx;
                                const float n_rip = vnoise2(x_s * k_rx + 9.7f, r_y);
                                Color sea = base_row * (0.84f + 0.32f * n_rip);
                                float wd_dx = (x_s - sun_x) * inv_ww;
                                float wide_env = std::exp(-wd_dx * wd_dx);
                                sea = sea + ref_col * (wide_env * smoothstep(0.55f, 0.88f, n_rip) * wide_amp);
                                float ref_dx = (x_s - sun_x + (n_rip - 0.5f) * 5.2f * sc) * inv_cw;
                                if (ref_dx * ref_dx < 7.0f) { // outside, the core of the sun path is below 1e-6
                                    const float n_glt = vnoise2(x_s * k_gx + glt_tx, g_y);
                                    float env = std::exp(-ref_dx * ref_dx * 2.1f);
                                    float glint_band = smoothstep(0.34f, 0.78f, n_rip * 0.54f + n_glt * 0.56f);
                                    float spark = powi<4>(clampf(n_glt * 1.08f, 0.0f, 1.0f)) * 0.70f;
                                    sea = sea + ref_col * (env * (0.18f + 0.78f * glint_band + spark) * core_amp);
                                }
                                row_acc[x] = row_acc[x] + sea;
                            }
                        }
                    }
                    for (int x = 0; x < W; ++x) cv.set_px(x, y, row_acc[x] * inv_taps);
                });
            }

            // Gliding tropical seabirds silhouetted across the sunset
            for (int b = 0; b < 5; ++b) {
                float bx = std::fmod(W * (0.15f + b * 0.16f) + (t - tl::ACT6) * (6.5f + b * 1.1f), float(W));
                float by = H * (0.20f + 0.06f * std::sin(b * 2.3f)) + std::sin(t * 2.0f + b) * 2.0f;
                float flap = std::sin(t * 7.5f + b * 1.4f) * 2.2f * sc;
                cv.draw_thick_line(bx - 3.2f*sc, by + flap, bx, by, 0.9f, {0.08f, 0.04f, 0.08f}, 0.9f);
                cv.draw_thick_line(bx, by, bx + 3.2f*sc, by + flap, 0.9f, {0.08f, 0.04f, 0.08f}, 0.9f);
            }

            // Black Pearl sailing peacefully into the sunset horizon on gentle Caribbean swells + sunlit wake!
            float px_base = lerpf(W * 0.25f, W * 0.53f, u);
            float psc = lerpf(1.10f, 0.60f, u) * sc;
            float calm_amp = lerpf(1.6f, 0.65f, u) * sc;
            act6_pearl.update(px_base, sc, psc, 1.0f, t, dt,
                              hor + lerpf(10.0f, 2.2f, u) * sc, calm_amp, 12.0f, 0.3f,
                              0.8f, 6.5f, 3.8f, 5.5f, 3.2f, 0.75f, 0.07f, 4.0f, 0.15f);
            float ship_x = px_base + act6_pearl.surge_x * sc;
            float ship_y = act6_pearl.y;
            // Shimmering wake V-ribbon trailing behind the stern
            Color wake_c = lerp_col({1.0f, 0.74f, 0.36f}, {0.32f, 1.0f, 0.72f}, green_flash * 0.85f);
            for (int wk = 0; wk < 10; ++wk) {
                float wf = float(wk) / 9.0f;
                float wx = ship_x - (16.0f + wf * 24.0f) * psc;
                float wy = ship_y + (3.2f + wf * 2.5f) * psc + std::sin(t * 3.0f - wk) * 0.5f * sc;
                cv.draw_thick_line(wx - 2.2f*psc, wy, wx + 2.2f*psc, wy, 0.75f, wake_c, (1.0f - wf) * 0.42f, true);
            }
            draw_galleon(cv, ship_x, ship_y, psc, act6_pearl.pitch, 1.0f, SHIP_SILHOUETTE, t, green_flash * 0.45f);
            // Gentle sunlit bow-ripple droplets glinting gold/emerald off the Black Pearl's prow
            ps.emit_hull_hydrodynamics(ship_x, ship_y, act6_pearl.pitch, act6_pearl.vy, act6_pearl.vpitch,
                                       1.0f, psc, sc, ship_y + 2.5f * psc, 0.22f, -6.0f, wake_c, 1);
            draw_ps_plane(1);

            // Volumetric foreground Caribbean swell catching warm sunset gold & Green Flash emerald translucency!
            {
                WaveLayer wst{};
                wst.deep_col       = {0.008f, 0.018f, 0.052f};
                wst.body_col       = {0.028f, 0.055f, 0.130f};
                wst.sss_col        = lerp_col({0.45f, 0.22f, 0.08f}, {0.08f, 0.78f, 0.46f}, green_flash * 0.9f);
                wst.foam_col       = lerp_col({1.00f, 0.82f, 0.52f}, {0.55f, 1.00f, 0.80f}, green_flash * 0.85f);
                wst.sky_spec_col   = wake_c;
                wst.sky_spec_amt   = 0.18f + green_flash * 0.35f;
                wst.foam_intensity = 0.34f;
                wst.sss_intensity  = 0.52f + green_flash * 0.35f;
                wst.layer_alpha    = 1.0f;
                wst.spindrift_rate = 0.0f;
                wst.wind_vx        = -6.0f;
                wst.place(W, sc, t * 16.0f, H * 0.935f, 2.0f * sc, 1.1f, 0.30f, 0.0f);
                draw_ocean_wave_layer(cv, ps, rng, sc, t, wst, HiddenBelow(W, H));
            }

            float cap_a = smoothstep(tl::ACT6 + 2.7f, tl::ACT6 + 3.9f, t) * (1.0f - smoothstep(tl::ACT7 - 1.7f, tl::ACT7 - 0.3f, t));
            draw_text_centered(cv, "NOW... BRING ME THAT HORIZON.", H * 0.095f, std::max(1, int(std::round(W / 155.0f))),
                               lerp_col({1.0f, 0.94f, 0.58f}, {0.45f, 1.0f, 0.72f}, green_flash),
                               lerp_col({0.95f, 0.48f, 0.14f}, {0.10f, 0.75f, 0.45f}, green_flash), cap_a);
        }

        // =====================================================================
        // ACT 7 (tl::ACT7 - tl::END): GRAND FINALE — JOLLY ROGER & CREDITS
        // =====================================================================
        else {
            act_title = "FINALE : SAVVY?";
            float fade_in  = smoothstep(tl::ACT7, tl::ACT7 + 1.7f, t);
            float fade_out = 1.0f - smoothstep(tl::END - 1.8f, tl::END, t);
            float vis = fade_in * fade_out;

            // Deep Caribbean starfield & subtle twilight Milky Way glow
            parallel_for(0, H, [&](int y) {
                float fy = float(y) / H;
                for (int x = 0; x < W; ++x) {
                    float nx = float(x) / W;
                    float neb = std::exp(-std::pow((fy - 0.52f + (nx - 0.5f) * 0.45f) * 3.8f, 2.0f));
                    Color bg = lerp_col({0.008f, 0.012f, 0.040f}, {0.035f, 0.020f, 0.048f}, fy);
                    bg = bg + Color{0.055f, 0.038f, 0.085f} * (neb * 0.65f * vis);
                    cv.set_px(x, y, bg);
                }
            });
            // Stars, compass rose, glow and crest are drawn solid and fade in as one picture
            const Canvas night_sky = cv;
            for (const auto& s : stars) {
                int sx = int(s.x * W), sy = int(s.y * H * 1.5f);
                float tw = 0.5f + 0.5f * std::sin(t * 3.0f + s.ph);
                cv.add_px(sx, sy, {0.95f, 0.92f, 0.80f}, s.b * tw * 0.85f);
            }

            // Slowly rotating golden compass-rose medallion halo behind the Jolly Roger crest!
            float cx = W * 0.50f, cy = H * 0.43f;
            float rose_r = 28.0f * sc;
            cv.draw_ring(cx, cy, rose_r, 1.1f * sc, {0.85f, 0.62f, 0.18f}, 0.32f, true);
            cv.draw_ring(cx, cy, rose_r * 0.84f, 0.8f * sc, {0.95f, 0.76f, 0.28f}, 0.25f, true);
            for (int k = 0; k < 16; ++k) {
                float ang = k * (2.0f * PI / 16.0f) + t * 0.18f;
                float r0  = (k % 2 == 0) ? rose_r * 0.84f : rose_r * 0.90f;
                float r1  = (k % 2 == 0) ? rose_r * 1.18f : rose_r * 1.06f;
                cv.draw_thick_line(cx + std::cos(ang)*r0, cy + std::sin(ang)*r0,
                                   cx + std::cos(ang)*r1, cy + std::sin(ang)*r1,
                                   (k % 2 == 0 ? 1.1f : 0.7f) * sc, {1.0f, 0.82f, 0.30f}, 0.38f, true);
            }

            // Golden embers drifting gently upward
            if (rng.frand() < 0.75f && vis > 0.1f) {
                ps.spawn(rng.range(W*0.1f, W*0.9f), float(H), rng.range(-6, 6), rng.range(-22, -8),
                         rng.range(1.2f, 2.5f), rng.range(0.7f, 1.4f), {1.0f, 0.78f, 0.24f}, true, 0.0f);
            }

            // Grand Jolly Roger Crest!
            float j_sc = (1.16f + smooth_bass * 0.05f) * sc;
            cv.glow_circle(cx, cy, 32.0f * sc, {0.95f, 0.62f, 0.15f}, 0.30f);
            draw_jolly_roger(cv, cx, cy, j_sc, t, false, 1.0f);
            fade_group(cv, night_sky, vis);

            int t_sc = std::max(1, int(std::round(W / 125.0f)));
            draw_text_centered(cv, "PIRATES OF THE CARIBBEAN", H * 0.11f, t_sc,
                               {1.0f, 0.95f, 0.58f}, {0.88f, 0.48f, 0.08f}, vis);
            draw_text_centered(cv, "SAVVY?", H * 0.78f, t_sc,
                               {1.0f, 0.90f, 0.42f}, {0.85f, 0.35f, 0.08f}, smoothstep(tl::ACT7 + 1.5f, tl::ACT7 + 2.9f, t) * fade_out);
            draw_text_centered(cv, "C++20 TRUECOLOR ENGINE + PYTHON DSP ORCHESTRA", H * 0.91f, 1,
                               {0.72f, 0.84f, 0.96f}, {0.42f, 0.58f, 0.78f}, smoothstep(tl::ACT7 + 2.5f, tl::ACT7 + 4.0f, t) * fade_out);
        }

        // Render any remaining foreground particle planes on top of scene
        for (int L = 0; L < 4; ++L) {
            draw_ps_plane(L);
        }

        // Choreographed Cinematic Act Transitions (mist veils, storm surge, golden dawn & twilight dips)
        {
            // Helper: animated rolling atmospheric veil across a scene boundary
            auto apply_mist_transition = [&](float t_cut, float half_w, const Color& edge_col,
                                             const Color& core_before, const Color& core_after, float peak_op) {
                float d = std::fabs(t - t_cut);
                if (d >= half_w) return;
                float u = 1.0f - d / half_w;           // 0 at edges -> 1 right at cut
                float env = u * u * (3.0f - 2.0f * u); // smoothstep peak
                const Color core_col = lerp_col(core_before, core_after, smoothstep(t_cut - 0.4f, t_cut + 0.4f, t));
                parallel_for(0, H, [&](int y) {
                    float fy = float(y) / std::max(1.0f, float(H));
                    for (int x = 0; x < W; ++x) {
                        float nx = float(x) / std::max(1.0f, float(W));
                        // Rolling volumetric mist plumes that close in from the edges and part from the center
                        float w1 = std::sin(x * 0.055f + t * 2.4f + fy * 3.5f);
                        float w2 = std::cos(x * 0.11f - t * 3.1f - y * 0.06f) * 0.5f;
                        float radial = std::hypot((nx - 0.5f) * 1.45f, (fy - 0.5f) * 1.25f);
                        float mist = clampf(env * (1.18f + 0.16f * (w1 + w2)) + (radial - 0.52f) * (1.0f - env) * 0.55f, 0.0f, 1.0f);
                        float a = clampf(mist * env * peak_op, 0.0f, 0.98f);
                        Color mc = lerp_col(core_col, edge_col, clampf(radial * 0.9f, 0.0f, 1.0f));
                        cv.blend_px(x, y, mc, a);
                    }
                });
            };

            // 0.0s: Smooth opening fade-in from midnight black
            if (t < 0.85f) {
                float open_dark = 1.0f - smoothstep(0.0f, 0.85f, t);
                for (size_t i = 0; i < cv.r.size(); ++i) {
                    cv.r[i] *= (1.0f - open_dark);
                    cv.g[i] *= (1.0f - open_dark);
                    cv.b[i] *= (1.0f - open_dark);
                }
            }
            // 24.5s (Act II Storm -> Act III Isla de Muerta): Dark storm-fog sweeps in & parts with warm cave amber
            apply_mist_transition(24.5f, 0.85f, {0.015f, 0.025f, 0.045f},
                                  {0.03f, 0.06f, 0.09f}, {0.10f, 0.05f, 0.02f}, 0.98f);
            // 36.5s (Act III Cursed Cavern -> Act IV Broadside Battle): Spectral emerald mist -> gunpowder haze
            apply_mist_transition(36.5f, 0.80f, {0.015f, 0.045f, 0.050f},
                                  {0.06f, 0.24f, 0.22f}, {0.14f, 0.08f, 0.05f}, 0.98f);
            // 51.5s (Act IV Broadside -> Act V Release the Kraken!): Squall surge & lightning flash peak
            apply_mist_transition(51.5f, 0.65f, {0.015f, 0.035f, 0.055f},
                                  {0.16f, 0.28f, 0.38f}, {0.16f, 0.28f, 0.38f}, 0.90f);
            if (std::fabs(t - 51.5f) < 0.25f) {
                float lf = (1.0f - std::fabs(t - 51.5f) / 0.25f);
                flash_white = std::max(flash_white, lf * lf * 0.55f);
            }
            // tl::ACT6 (Act V Kraken Climax -> Act VI Green Flash Sunset): Storm mist clears into warm Caribbean gold
            apply_mist_transition(tl::ACT6, 0.95f, {0.05f, 0.05f, 0.09f},
                                  {0.12f, 0.16f, 0.20f}, {0.34f, 0.16f, 0.10f}, 0.98f);
            // tl::ACT7 (Act VI Sunset Horizon -> Act VII Grand Finale): Gentle deep-twilight dip into starry crest
            if (t > tl::ACT7 - 1.2f && t < tl::ACT7) {
                float dusk = smoothstep(tl::ACT7 - 1.2f, tl::ACT7, t);
                for (size_t i = 0; i < cv.r.size(); ++i) {
                    cv.r[i] = lerpf(cv.r[i], 0.008f, dusk * 0.94f);
                    cv.g[i] = lerpf(cv.g[i], 0.012f, dusk * 0.94f);
                    cv.b[i] = lerpf(cv.b[i], 0.035f, dusk * 0.94f);
                }
            }
        }

        // Subtle Filmic Radial Vignette (focuses eye on center drama & enriches deep shadows)
        {
            const float inv_hw = 2.0f / std::max(1, W);
            const float inv_hh = 2.0f / std::max(1, H);
            parallel_for(0, H, [&](int y) {
                float ny = (y + 0.5f) * inv_hh - 1.0f;
                float ny2 = ny * ny;
                size_t row = size_t(y) * W;
                for (int x = 0; x < W; ++x) {
                    float nx = (x + 0.5f) * inv_hw - 1.0f;
                    float r2 = nx * nx * 0.85f + ny2 * 0.95f;
                    float vig = 1.0f - clampf((r2 - 0.55f) * 0.30f, 0.0f, 0.34f);
                    size_t i = row + x;
                    cv.r[i] *= vig;
                    cv.g[i] *= vig;
                    cv.b[i] *= vig;
                }
            });
        }

        // Global screen flash overlay (thunder / climax / interactive cannon)
        if (flash_white > 0.01f) {
            float fw = clampf(flash_white, 0.0f, 0.85f);
            for (size_t i = 0; i < cv.r.size(); ++i) {
                cv.r[i] = lerpf(cv.r[i], 1.0f, fw);
                cv.g[i] = lerpf(cv.g[i], 0.97f, fw);
                cv.b[i] = lerpf(cv.b[i], 0.92f, fw);
            }
        }

        if (render_raw) {
            full_cv.clear({0.031f, 0.039f, 0.063f});
            // Copy 320x154 main canvas into rows 11..164
            for (int y = 0; y < cv.H; ++y) {
                size_t src = size_t(y) * cv.W;
                size_t dst = size_t(y + 11) * full_cv.W;
                std::memcpy(&full_cv.r[dst], &cv.r[src], size_t(cv.W) * sizeof(float));
                std::memcpy(&full_cv.g[dst], &cv.g[src], size_t(cv.W) * sizeof(float));
                std::memcpy(&full_cv.b[dst], &cv.b[src], size_t(cv.W) * sizeof(float));
            }
            // Subtle gold divider lines separating HUD from viewport
            for (int x = 0; x < 320; ++x) {
                full_cv.set_px(x, 10,  {0.22f, 0.17f, 0.07f});
                full_cv.set_px(x, 165, {0.22f, 0.17f, 0.07f});
            }
            // Top HUD bar: Act Title + Timestamp / FPS (with collision guard)
            char r_hud[64];
            std::snprintf(r_hud, sizeof(r_hud), "%02d:%02d / %02d:%02d 60FPS", int(t)/60, int(t)%60,
                          int(TOTAL_DUR)/60, int(TOTAL_DUR)%60);
            int rw = int(std::strlen(r_hud)) * 6 - 1;
            int r_x = 316 - rw;
            int max_left_chars = std::max(4, (r_x - 10 - 4) / 6);
            std::string left_hud = act_title;
            if (int(left_hud.size()) > max_left_chars) {
                left_hud = left_hud.substr(0, size_t(std::max(1, max_left_chars - 3))) + "...";
            }
            draw_text_at(full_cv, left_hud, 4, 2, 1, {0.96f, 0.78f, 0.28f});
            draw_text_at(full_cv, r_hud, r_x, 2, 1, {0.59f, 0.69f, 0.80f});

            // Bottom HUD bar row 1 (y=167..173): Live 24-Band Audio Spectrum
            draw_text_at(full_cv, "AUDIO", 4, 167, 1, {0.55f, 0.63f, 0.73f});
            for (int b = 0; b < 24; ++b) {
                float v = clampf(smooth_bands[b], 0.0f, 1.0f);
                int bh = int(std::round(v * 7.0f));
                int bx0 = 40 + b * 11;
                for (int dy = 0; dy < 7; ++dy) {
                    int py = 173 - dy;
                    Color bc = (dy < bh)
                        ? Color{lerpf(0.22f, 1.0f, float(dy)/6.0f), lerpf(0.60f, 0.88f, 1.0f - float(dy)/10.0f), lerpf(0.88f, 0.14f, float(dy)/6.0f)}
                        : Color{0.07f, 0.09f, 0.14f};
                    for (int dx = 0; dx < 9; ++dx) full_cv.set_px(bx0 + dx, py, bc);
                }
            }
            // Bottom HUD bar row 2 (y=176..178): Voyage Progress Bar
            int pb_x0 = 4, pb_w = 312;
            int filled = int(clampf(t / TOTAL_DUR, 0.0f, 1.0f) * pb_w);
            for (int i = 0; i < pb_w; ++i) {
                Color pc = (i < filled) ? Color{0.96f, 0.78f, 0.28f}
                         : (i == filled || i == filled + 1) ? Color{1.0f, 1.0f, 1.0f}
                         : Color{0.14f, 0.17f, 0.23f};
                full_cv.set_px(pb_x0 + i, 176, pc);
                full_cv.set_px(pb_x0 + i, 177, pc);
            }

            // Pack to RGB24 and write to stdout
            const size_t npx = size_t(full_cv.W) * size_t(full_cv.H);
            for (size_t i = 0; i < npx; ++i) {
                raw_rgb[3*i + 0] = to_u8(full_cv.r[i]);
                raw_rgb[3*i + 1] = to_u8(full_cv.g[i]);
                raw_rgb[3*i + 2] = to_u8(full_cv.b[i]);
            }
            const uint8_t* ptr = raw_rgb.data();
            size_t left = raw_rgb.size();
            while (left > 0) {
                ssize_t wr = write(STDOUT_FILENO, ptr, left);
                if (wr > 0) { ptr += wr; left -= size_t(wr); }
                else if (wr < 0 && errno == EINTR) continue;
                else { g_quit = 1; break; }
            }
            continue;
        }

        // =====================================================================
        // SERIALIZE FRAME TO SYNCHRONIZED 24-BIT TRUECOLOR ANSI BUFFER
        // =====================================================================
        out_buf.clear();
        out_buf.append("\x1b[?2026h\x1b[H");

        // Top cinematic letterbox bar (Row 1)
        out_buf.append("\x1b[48;2;8;10;16m\x1b[38;2;245;198;72m");
        char top_l[160], top_r[96];
        std::snprintf(top_l, sizeof(top_l), "  \xe2\x98\xa0  %s", act_title.c_str());
        std::snprintf(top_r, sizeof(top_r), "[SPACE: CANNON | Q: EXIT]  %02d:%02d / %02d:%02d  %2.0f FPS  ",
                      int(t)/60, int(t)%60, int(TOTAL_DUR) / 60, int(TOTAL_DUR) % 60, fps_smooth);
        int tl_vis = int(act_title.size()) + 6;
        int tr_vis = int(std::strlen(top_r));
        out_buf.append(top_l);
        int pad = cols - tl_vis - tr_vis;
        if (pad > 0) out_buf.append(size_t(pad), ' ');
        out_buf.append("\x1b[38;2;150;175;205m");
        out_buf.append(top_r);

        // Main Half-Block Canvas (Rows 2 .. rows-2)
        screen.append(out_buf, cv, 2);
        out_buf.append("\x1b[").append(std::to_string(2 + H / 2)).append(";1H");

        // Bottom Cinematic Bar 1: Live 24-Band Golden Audio Spectrum!
        static const char* BARS[9] = {" ", "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83",
                                      "\xe2\x96\x84", "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"};
        out_buf.append("\x1b[48;2;8;10;16m\x1b[38;2;140;160;185m  AUDIO SPECTRUM  ");
        int spec_w = std::min(cols - 26, 96);
        for (int i = 0; i < spec_w; ++i) {
            int bi = (i * 24) / std::max(1, spec_w);
            float v = clampf(smooth_bands[bi], 0.0f, 1.0f);
            int lv = clampf(v * 8.0f, 0.0f, 8.0f);
            uint8_t sr_c = to_u8(lerpf(0.25f, 1.0f, v));
            uint8_t sg_c = to_u8(lerpf(0.55f, 0.85f, 1.0f - v * 0.4f));
            uint8_t sb_c = to_u8(lerpf(0.85f, 0.15f, v));
            out_buf.append("\x1b[38;2;");
            append_u8(out_buf, sr_c); out_buf.push_back(';');
            append_u8(out_buf, sg_c); out_buf.push_back(';');
            append_u8(out_buf, sb_c); out_buf.push_back('m');
            out_buf.append(BARS[lv]);
        }
        int rem1 = cols - 18 - spec_w;
        if (rem1 > 0) out_buf.append(size_t(rem1), ' ');
        out_buf.append("\r\n");

        // Bottom Cinematic Bar 2: Timeline Progress Bar with Act Markers
        out_buf.append("\x1b[48;2;8;10;16m\x1b[38;2;245;198;72m  VOYAGE  [");
        int bar_w = std::max(10, cols - 16);
        int filled = int(clampf(t / TOTAL_DUR, 0.0f, 1.0f) * bar_w);
        for (int i = 0; i < bar_w; ++i) {
            if (i < filled) out_buf.append("\xe2\x96\x88");
            else if (i == filled) out_buf.append("\x1b[38;2;255;255;255m\xe2\x97\x86\x1b[38;2;60;72;90m");
            else out_buf.append("\xe2\x94\x80");
        }
        out_buf.append("\x1b[38;2;245;198;72m]  ");
        out_buf.append("\x1b[0m\x1b[?2026l");

        // Complete reliable write (retries EINTR / EAGAIN so frames are never truncated)
        const char* p = out_buf.data();
        size_t left = out_buf.size();
        while (left > 0 && !g_quit) {
            ssize_t wr = write(STDOUT_FILENO, p, left);
            if (wr > 0) {
                p += wr;
                left -= size_t(wr);
            } else if (wr < 0 && errno == EINTR) {
                continue;
            } else if (wr < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                pollfd pfd{STDOUT_FILENO, POLLOUT, 0};
                poll(&pfd, 1, 20);
            } else {
                break;
            }
        }

        // 60 FPS: frames start on a fixed beat; after a late frame the next one starts at once
        next_frame += std::chrono::nanoseconds(1'000'000'000 / 60);
        const auto done = std::chrono::steady_clock::now();
        screen.pace(done > next_frame);
        next_frame = std::max(next_frame, done);
        std::this_thread::sleep_until(next_frame);
    }

    if (g_audio_pid > 0) {
        kill(g_audio_pid, SIGTERM);
        waitpid(g_audio_pid, nullptr, WNOHANG);
    }
    return 0;
}
