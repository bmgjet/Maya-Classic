// Project Maya - qwen4moe
//
// q4g_moe.cu - the CUDA / HIP / emulation entry points and launchers of the MoE kernels (gpu/q4k_moe.h,
// docs/qwen4moe/GPU_DESIGN.md 4.7, row G7 of section 8). The SYCL twin is sycl/q4s_moe.cpp.
//
//   void q4g_router(q4g_stream_t s, const q4a_router & a);          grid (T), the router of every token
//   void q4g_moe_up(q4g_stream_t s, const q4a_moe & a);             grid (ceil(n_ff / 16), k_il, T)
//   void q4g_moe_down(q4g_stream_t s, const q4a_moe & a);           grid (ceil(n_embd / 16), T)
//   void q4g_moe_count(q4g_stream_t s, const q4a_moe & a);          grid (T), the dispatch's counts
//   void q4g_moe_scan(q4g_stream_t s, const q4a_moe & a);           grid (1), the prefix sums and tiles
//   void q4g_moe_fill(q4g_stream_t s, const q4a_moe & a);           grid (T), the slot lists
//   void q4g_moe_up_slots(q4g_stream_t s, const q4a_moe & a);       grid (ceil(n_ff / 16), T * k_il)
//   void q4g_moe_down_slots(q4g_stream_t s, const q4a_moe & a);     grid (ceil(n_embd / 16), T * k_il), into lane
//   void q4g_moe_combine(q4g_stream_t s, const q4a_moe & a);        grid (ceil(n_embd / 16), T), combine only
//   void q4g_moe_check();                                           at context creation (rule R4): every instance the
//                                                                   launchers use runs NT threads on this device
//
// The launchers check their arguments (q4a_check_* in the body header) and queue the kernel (Q4G_CHECK on the last
// error); a type without a decoder or a bad shape throws q4::error before anything is queued.

#include "q4k_moe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

// the work-group sizes of the launches (rule R4: a launcher launches exactly its kernel's NT; multiple of 64)
constexpr int q4g_moe_nt      = 256;
constexpr int q4g_moe_small_nt = 64;

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// A decode step's RAM-held experts, gathered: the row kernels read an expert over the bus in the order they compute,
// well under what the link carries. This launch first copies each selected RAM-held expert into a VRAM slot with wide
// reads over the whole device, then the same row kernels run with pointer tables that name the copies. It is a kernel
// like the others, so a captured decode graph takes it, and the tables it reads are the live ones at every replay.
// An expert inside a listed device block is left where it is; a wrong guess there only costs speed, as either address
// holds the expert's bytes. MAYA_Q4_GPU_DECODE_STAGE=0 turns it off.
struct q4a_moe_gather {
    q4_wdesc         w[3];       // gate, up, down
    uint64_t         bytes[3];   // of one expert, multiples of 16
    const int32_t *  sel;
    int32_t          lsel, k_il, T, gx;
    uint8_t *        slab;       // [T * k_il] slots of bytes[0] + bytes[1] + bytes[2]
    const uint8_t ** tab[3];     // [n_expert] each: only the selected experts' entries are written
    int32_t          n_dev;
    uint64_t         lo[8], hi[8];
};

__global__ void Q4_LAUNCH_BOUNDS(256) q4k_moe_gather_entry(const q4a_moe_gather a) {
    const q4_item  it;
    const int64_t  stride = (int64_t) a.gx * 256, me = (int64_t) it.bx() * 256 + it.tid();
    const uint64_t slot_b = a.bytes[0] + a.bytes[1] + a.bytes[2];
    int64_t        acc    = 0;  // 16-byte units of the slots before this one that are copied
    for (int s = 0; s < a.T * a.k_il; ++s) {
        const int e = a.sel[(int64_t) (s / a.k_il) * a.lsel + s % a.k_il];
        bool      seen = e < 0;
        for (int p = 0; p < s && !seen; ++p) {
            seen = a.sel[(int64_t) (p / a.k_il) * a.lsel + p % a.k_il] == e;
        }
        if (seen) {
            continue;
        }
        uint64_t at = (uint64_t) s * slot_b;
        for (int k = 0; k < 3; ++k) {
            const uint8_t * src = a.w[k].experts[e];
            const uint64_t  u   = (uint64_t) src;
            bool            dev = src == nullptr || (u & 15u) != 0u;
            for (int r = 0; r < a.n_dev; ++r) {
                dev = dev || (u >= a.lo[r] && u < a.hi[r]);
            }
            uint8_t * const dst = a.slab + at;
            at += a.bytes[k];
            if (me == 0) {
                a.tab[k][e] = dev ? src : dst;
            }
            if (dev) {
                continue;
            }
            const int64_t n  = (int64_t) (a.bytes[k] / 16u);
            int64_t       i  = (me - acc % stride + stride) % stride;
            const uint4 * s4 = reinterpret_cast<const uint4 *>(src);
            uint4 *       d4 = reinterpret_cast<uint4 *>(dst);
            for (; i + 3 * stride < n; i += 4 * stride) {  // four loads in flight a thread
                const uint4 v0 = s4[i], v1 = s4[i + stride], v2 = s4[i + 2 * stride], v3 = s4[i + 3 * stride];
                d4[i]              = v0;
                d4[i + stride]     = v1;
                d4[i + 2 * stride] = v2;
                d4[i + 3 * stride] = v3;
            }
            for (; i < n; i += stride) {
                d4[i] = s4[i];
            }
            acc += n;
        }
    }
}

namespace {
struct dev_block { int dev; uint64_t lo, hi; };
std::mutex             g_blk_mu;
std::vector<dev_block> g_blk;
struct gather_state {
    bool             tried = false;
    uint8_t *        slab  = nullptr;
    uint64_t         cap   = 0;
    const uint8_t ** tab   = nullptr;  // [3][4096]
};
gather_state g_gather[64];
constexpr int g_gather_t = 4, g_gather_ne = 4096;
}  // namespace

void q4g_note_device_block(int dev, const void * p, size_t n, bool live) {
    if (n < ((size_t) 16 << 20) && live) {
        return;
    }
    const uint64_t              u = (uint64_t) (uintptr_t) p;
    std::lock_guard<std::mutex> lk(g_blk_mu);
    g_blk.erase(std::remove_if(g_blk.begin(), g_blk.end(), [&](const dev_block & b) { return b.lo == u; }), g_blk.end());
    if (live) {
        g_blk.push_back({ dev, u, u + n });
        std::sort(g_blk.begin(), g_blk.end(), [](const dev_block & a, const dev_block & b) { return a.hi - a.lo > b.hi - b.lo; });
    }
}

// Queues the gather of a's experts and points `o` (a copy of a) at it; false: nothing queued, `o` untouched.
bool q4g_moe_gather(q4g_stream_t s, int dev, const q4a_moe & a, q4a_moe & o) {
    static const bool off = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_DECODE_STAGE");
        return e != nullptr && std::atoi(e) == 0;
    }();
    if (off || dev < 0 || dev >= 64 || a.T < 1 || a.T > g_gather_t || q4a_moe_merged(a) || a.gate.experts == nullptr ||
        a.up.experts == nullptr || a.down.experts == nullptr || a.gate.type == q4::T_FITQ || a.down.type == q4::T_FITQ ||
        a.n_expert > g_gather_ne) {
        return false;
    }
    q4a_moe_gather g{};
    g.w[0] = a.gate;
    g.w[1] = a.up;
    g.w[2] = a.down;
    uint64_t slot = 0;
    for (int k = 0; k < 3; ++k) {
        g.bytes[k] = g.w[k].row_bytes * (uint64_t) g.w[k].n_out;
        if (g.bytes[k] == 0 || g.bytes[k] % 16 != 0) {
            return false;
        }
        slot += g.bytes[k];
    }
    std::lock_guard<std::mutex> lk(g_blk_mu);
    gather_state &              d = g_gather[dev];
    if (!d.tried) {
        d.tried = true;
        d.cap   = slot * (uint64_t) a.k0 * g_gather_t;
        // the first decode step may be under capture, which refuses an allocation unless the thread asks for it
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        (void) cudaThreadExchangeStreamCaptureMode(&mode);
        if (cudaMalloc((void **) &d.slab, d.cap) != cudaSuccess ||
            cudaMalloc((void **) &d.tab, 3 * g_gather_ne * sizeof(void *)) != cudaSuccess) {
            (void) cudaGetLastError();
            d.slab = nullptr;
        }
        (void) cudaThreadExchangeStreamCaptureMode(&mode);
        std::fprintf(stderr, "maya-qwen4moe: decode steps %s RAM experts through %d MiB of VRAM\n",
                     d.slab != nullptr ? "gather" : "cannot gather", (int) (d.cap >> 20));
    }
    if (d.slab == nullptr || slot * (uint64_t) a.k_il * (uint64_t) a.T > d.cap) {
        return false;
    }
    g.sel  = a.sel;
    g.lsel = a.lsel;
    g.k_il = a.k_il;
    g.T    = a.T;
    g.gx   = 328;
    g.slab = d.slab;
    for (int k = 0; k < 3; ++k) {
        g.tab[k] = d.tab + k * g_gather_ne;
    }
    for (const dev_block & b : g_blk) {
        if (b.dev == dev && g.n_dev < 8) {
            g.lo[g.n_dev]   = b.lo;
            g.hi[g.n_dev++] = b.hi;
        }
    }
    Q4_LAUNCH(q4k_moe_gather_entry, dim3((unsigned) g.gx), dim3(256u), 0, s, g);
    Q4G_CHECK(Q4G(GetLastError)());
    o.gate.experts = g.tab[0];
    o.up.experts   = g.tab[1];
    o.down.experts = g.tab[2];
    return true;
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_up_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_down_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_down<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_up_slots_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up_slots<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_down_slots_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_down_slots<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_count_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_count<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_scan_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_scan<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_fill_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_fill<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_combine_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_combine<NT>(q4_item(), lds, a);
}

// the entry point a type runs on: the gate/up kernels on q4a_moe_gu_type(a), the down kernels on a.down.type
#define Q4M_ENTRY(entry, s, a, grid, type)                                            \
    do {                                                                              \
        void (*k_)(const q4a_moe) = nullptr;                                          \
        switch (type) {                                                               \
            Q4_WTYPES(Q4M_CASE_##entry)                                               \
            default:                                                                  \
                throw q4::error(#entry ": no decoder for type " + std::to_string(type)); \
        }                                                                             \
        Q4_LAUNCH(k_, grid, dim3((unsigned) q4g_moe_nt), 0, s, a);                    \
        Q4G_CHECK(Q4G(GetLastError)());                                               \
    } while (0)

#define Q4M_CASE_q4k_moe_up(type) \
    case q4::T_##type: k_ = &q4k_moe_up_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_down(type) \
    case q4::T_##type: k_ = &q4k_moe_down_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_up_slots(type) \
    case q4::T_##type: k_ = &q4k_moe_up_slots_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_down_slots(type) \
    case q4::T_##type: k_ = &q4k_moe_down_slots_entry<q4g_moe_nt, q4::T_##type>; break;

void q4g_router(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
    auto * k = &q4k_router_entry<q4g_moe_nt>;
    const size_t lds = q4a_router_lds(q4g_moe_nt, a.ne, a.k0, a.n_groups);
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_up(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) a.k_il, (unsigned) a.T);
    Q4M_ENTRY(q4k_moe_up, s, a, grid, q4a_moe_gu_type(a));
}

void q4g_moe_down(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_embd + 15) / 16), (unsigned) a.T, 1u);
    Q4M_ENTRY(q4k_moe_down, s, a, grid, a.down.type);
}

void q4g_moe_count(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.zero_counts) {
        Q4G_CHECK(Q4G(MemsetAsync)(a.counts, 0, (size_t) a.n_expert * sizeof(int32_t), s));
    }
    auto * k = &q4k_moe_count_entry<q4g_moe_small_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_scan(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    auto * k = &q4k_moe_scan_entry<q4g_moe_nt>;
    Q4_LAUNCH(k, dim3(1u), dim3((unsigned) q4g_moe_nt), q4k_moe_scan_lds(q4g_moe_nt), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_fill(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    auto * k = &q4k_moe_fill_entry<q4g_moe_small_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_up_slots(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) (a.T * a.k_il), 1u);
    Q4M_ENTRY(q4k_moe_up_slots, s, a, grid, q4a_moe_gu_type(a));
}

void q4g_moe_down_slots(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_embd + 15) / 16), (unsigned) (a.T * a.k_il), 1u);
    Q4M_ENTRY(q4k_moe_down_slots, s, a, grid, a.down.type);
}

void q4g_moe_combine(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    auto * k = &q4k_moe_combine_entry<q4g_moe_nt>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.n_embd + 15) / 16), (unsigned) a.T, 1u), dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_check() {
    q4g_check_kernel(&q4k_router_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_router<256>");
    q4g_check_kernel(&q4k_moe_count_entry<q4g_moe_small_nt>, q4g_moe_small_nt, "q4k_moe_count<64>");
    q4g_check_kernel(&q4k_moe_scan_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_scan<256>");
    q4g_check_kernel(&q4k_moe_fill_entry<q4g_moe_small_nt>, q4g_moe_small_nt, "q4k_moe_fill<64>");
    q4g_check_kernel(&q4k_moe_combine_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_combine<256>");
#define Q4_CASE_T(T)                                                                                       \
    q4g_check_kernel(&q4k_moe_up_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt, "q4k_moe_up<256, " #T ">");    \
    q4g_check_kernel(&q4k_moe_down_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt, "q4k_moe_down<256, " #T ">");\
    q4g_check_kernel(&q4k_moe_up_slots_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt,                           \
                     "q4k_moe_up_slots<256, " #T ">");                                                    \
    q4g_check_kernel(&q4k_moe_down_slots_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt,                         \
                     "q4k_moe_down_slots<256, " #T ">");
    Q4_WTYPES(Q4_CASE_T)
#undef Q4_CASE_T
}
