// Project Maya - qwen4moe
//
// gpu/q4g_pf_tc.cu - CUDA/HIP entry points and launchers for grouped MoE Tensor Core GEMM (gpu/q4k_pf_tc.h).

#include "q4k_pf_tc.h"
#include "q4k_pfil.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <string>

namespace {

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_x_to_f16<NT, false>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_512_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_512<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_2048_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_2048<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_8192_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_8192<NT>(q4_item(), lds, a);
}

#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_wmma_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma<NT, TYPE>(q4_item(), lds, a);
}
#endif

template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_ampere_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    q4k_pf_tc_ampere<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_volta_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    q4k_pf_tc_volta<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

bool q4g_pf_tc_ampere_ready() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, 80);
}
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// RAM-held experts of a grouped launch, staged: read in place over PCIe, the tile bodies fetch an expert's rows in
// small overlapping loads (several times the pool's bytes per chunk). Here each RAM-held expert the launch selects is
// copied once, in bulk, into one of two VRAM slots on a copy stream while the other slot's tiles compute; a batch is
// the unchanged kernel over a compact tile list with a pointer table that names the staged copies. The arithmetic,
// and the packed columns a tile writes, are the unstaged launch's. MAYA_Q4_GPU_EXPERT_STAGE=0 turns it off;
// MAYA_Q4_GPU_EXPERT_STAGE_MIB sets a slot's size.
struct pf_stage_state {
    bool             tried = false, ok = false;
    size_t           slot_bytes = 0;
    uint8_t *        vram = nullptr;
    cudaStream_t     cs   = nullptr;
    cudaEvent_t      dma[2] = {}, comp[2] = {}, vmap = nullptr;
    int              next = 0;
    int32_t *        h_in = nullptr;             // tiles read back
    const uint8_t ** h_tab = nullptr;            // pointer table read back
    int32_t *        h_tiles[3] = {}, * d_tiles[3] = {};
    const uint8_t ** h_ptr[2] = {}, ** d_ptr[2] = {};
    static constexpr size_t max_tiles = 65535, max_exp = 4096;
};

std::mutex     g_pf_stage_mu;
pf_stage_state g_pf_stage[64];

bool pf_stage_init(pf_stage_state & d) {
    if (d.tried) {
        return d.ok;
    }
    d.tried = true;
    const char * e = std::getenv("MAYA_Q4_GPU_EXPERT_STAGE");
    if (e != nullptr && std::atoi(e) == 0) {
        return false;
    }
    const char * m   = std::getenv("MAYA_Q4_GPU_EXPERT_STAGE_MIB");
    const int    mib = m != nullptr ? std::max(4, std::min(256, std::atoi(m))) : 32;
    d.slot_bytes     = (size_t) mib << 20;
    const size_t tb = d.max_tiles * 3 * sizeof(int32_t), pb = d.max_exp * sizeof(void *);
    bool ok = cudaMalloc(&d.vram, 2 * d.slot_bytes) == cudaSuccess &&
              cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&d.vmap, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc((void **) &d.h_in, tb, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void **) &d.h_tab, pb, cudaHostAllocDefault) == cudaSuccess;
    for (int i = 0; ok && i < 3; ++i) {
        ok = cudaHostAlloc((void **) &d.h_tiles[i], tb, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void **) &d.d_tiles[i], tb) == cudaSuccess;
    }
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaHostAlloc((void **) &d.h_ptr[i], pb, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void **) &d.d_ptr[i], pb) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.dma[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.comp[i], cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "maya-qwen4moe: no room for the expert staging slots, RAM experts are read in place\n");
    } else {
        std::fprintf(stderr, "maya-qwen4moe: prompt chunks stage RAM experts through 2 x %d MiB of VRAM\n", mib);
    }
    d.ok = ok;
    return ok;
}

// launch(pa): queues the tile kernel on s. Returns false when nothing was queued (the caller launches in place).
template <class F> bool pf_stage_run(q4g_stream_t s, const q4a_pf_tc & pa, F && launch) {
    const q4a_mm & a   = pa.mm;
    int            dev = -1;
    if (a.w.experts == nullptr || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_pf_stage_mu);
    pf_stage_state &            d  = g_pf_stage[dev];
    const size_t                sb = (size_t) a.w.n_out * (size_t) a.w.row_bytes;
    const size_t                al = (sb + 255u) & ~(size_t) 255u;
    if (!pf_stage_init(d) || al == 0 || al > d.slot_bytes || (size_t) a.n_tiles > d.max_tiles) {
        return false;
    }
    Q4G_CHECK(cudaMemcpyAsync(d.h_in, a.tiles, (size_t) a.n_tiles * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    Q4G_CHECK(cudaStreamSynchronize(s));
    int32_t ne = 0;
    for (int32_t i = 0; i < a.n_tiles; ++i) {
        if (d.h_in[3 * i + 2] > 0) {
            ne = std::max(ne, d.h_in[3 * i] + 1);
        }
    }
    if (ne <= 0) {
        return true;  // no live tile
    }
    if ((size_t) ne > d.max_exp) {
        return false;
    }
    Q4G_CHECK(cudaMemcpyAsync(d.h_tab, a.w.experts, (size_t) ne * sizeof(void *), cudaMemcpyDeviceToHost, s));
    Q4G_CHECK(cudaStreamSynchronize(s));

    std::vector<std::vector<int32_t>> of((size_t) ne);
    for (int32_t i = 0; i < a.n_tiles; ++i) {
        const int32_t e = d.h_in[3 * i];
        if (e >= 0 && d.h_in[3 * i + 2] > 0 && d.h_tab[e] != nullptr) {
            of[(size_t) e].push_back(i);
        }
    }
    std::vector<int32_t>      ram;
    std::vector<const void *> src((size_t) ne, nullptr);
    std::vector<int32_t>      vr;
    for (int32_t e = 0; e < ne; ++e) {
        if (of[(size_t) e].empty()) {
            continue;
        }
        cudaPointerAttributes at{};
        if (cudaPointerGetAttributes(&at, d.h_tab[e]) == cudaSuccess && at.type == cudaMemoryTypeHost &&
            at.hostPointer != nullptr) {
            src[(size_t) e] = at.hostPointer;
            ram.push_back(e);
        } else {
            vr.insert(vr.end(), of[(size_t) e].begin(), of[(size_t) e].end());
        }
    }
    (void) cudaGetLastError();
    if (ram.empty()) {
        return false;
    }
    const auto put = [&](int32_t * h, const std::vector<int32_t> & ti) {
        for (size_t k = 0; k < ti.size(); ++k) {
            std::memcpy(h + 3 * k, d.h_in + 3 * ti[k], 3 * sizeof(int32_t));
        }
    };
    if (!vr.empty()) {
        Q4G_CHECK(cudaEventSynchronize(d.vmap));
        put(d.h_tiles[2], vr);
        Q4G_CHECK(cudaMemcpyAsync(d.d_tiles[2], d.h_tiles[2], vr.size() * 3 * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, s));
        Q4G_CHECK(cudaEventRecord(d.vmap, s));
        q4a_pf_tc b  = pa;
        b.mm.tiles   = d.d_tiles[2];
        b.mm.n_tiles = (int32_t) vr.size();
        launch(b);
    }
    const size_t per = d.slot_bytes / al;
    for (size_t r0 = 0; r0 < ram.size(); r0 += per) {
        const size_t r1 = std::min(ram.size(), r0 + per);
        const int    sl = d.next;
        d.next ^= 1;
        Q4G_CHECK(cudaEventSynchronize(d.dma[sl]));                // the host arrays of the slot are free
        Q4G_CHECK(cudaStreamWaitEvent(d.cs, d.comp[sl], 0));       // and the last tiles that read the slot are done
        std::memset(d.h_ptr[sl], 0, (size_t) ne * sizeof(void *));
        std::vector<int32_t> ti;
        for (size_t r = r0; r < r1; ++r) {
            const int32_t e  = ram[r];
            uint8_t *     dp = d.vram + (size_t) sl * d.slot_bytes + (r - r0) * al;
            d.h_ptr[sl][e]   = dp;
            Q4G_CHECK(cudaMemcpyAsync(dp, src[(size_t) e], sb, cudaMemcpyHostToDevice, d.cs));
            ti.insert(ti.end(), of[(size_t) e].begin(), of[(size_t) e].end());
        }
        put(d.h_tiles[sl], ti);
        Q4G_CHECK(cudaMemcpyAsync(d.d_ptr[sl], d.h_ptr[sl], (size_t) ne * sizeof(void *), cudaMemcpyHostToDevice, d.cs));
        Q4G_CHECK(cudaMemcpyAsync(d.d_tiles[sl], d.h_tiles[sl], ti.size() * 3 * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, d.cs));
        Q4G_CHECK(cudaEventRecord(d.dma[sl], d.cs));
        Q4G_CHECK(cudaStreamWaitEvent(s, d.dma[sl], 0));
        q4a_pf_tc b    = pa;
        b.mm.w.experts = d.d_ptr[sl];
        b.mm.tiles     = d.d_tiles[sl];
        b.mm.n_tiles   = (int32_t) ti.size();
        launch(b);
        Q4G_CHECK(cudaEventRecord(d.comp[sl], s));
    }
    return true;
}
#endif

}  // namespace

bool q4g_pf_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c_volta;
    return q4g_pf_tc_ampere_ready() ||
           c_volta.query(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ1_S>, 70);
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    static int8_t cache[64] = {};
    if (dev >= 0 && dev < 64 && cache[dev] != 0) {
        return cache[dev] == 2;
    }
    q4g_device_prop_t p{};
    const bool        ok = Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) && q4k_wmma_amd_arch(p.gcnArchName);
    if (dev >= 0 && dev < 64) {
        cache[dev] = ok ? 2 : 1;
    }
    return ok;
#else
    return false;
#endif
}

void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x, int32_t x_div, bool fuse_swiglu,
               int32_t x_rows) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out <= 0) {
        return;
    }
    const int32_t ldk  = q4k_tc_ldk(a.w.n_in);
    const int32_t n_xr = (x_rows > 0) ? x_rows : ((x_div > 1) ? ((a.T + x_div - 1) / x_div) : a.T);
    // Stage 1: pre-convert X[n_xr, n_in] -> X_f16[n_xr, ldk] + inv_cs[n_xr] ONCE (skipped when reuse_x is true)
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = n_xr;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto *   kx  = &q4k_pftc_x_entry<Q4_TC_NT>;
        unsigned gx  = (unsigned) n_xr;
        size_t   lds = 16 * sizeof(float);
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if ((a.w.n_in & 7) == 0 && (ldk & 7) == 0) {
            if (a.w.n_in <= 512) {
                kx  = &q4k_pftc_x_512_entry<Q4_TC_NT>;
                gx  = (unsigned) ((n_xr + 7) / 8);
                lds = 0;
            } else if (a.w.n_in <= 2048) {
                kx = &q4k_pftc_x_2048_entry<Q4_TC_NT>;
                gx = (unsigned) ((n_xr + 1) / 2);
            } else if (a.w.n_in <= 8192) {
                kx = &q4k_pftc_x_8192_entry<Q4_TC_NT>;
                gx = (unsigned) n_xr;
            }
        }
#endif
        Q4_LAUNCH(kx, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), lds, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    // Stage 2: grouped MoE Tensor Core GEMM
    q4a_pf_tc pa{};
    pa.mm          = a;
    pa.x16         = b.x16;
    pa.inv_cs      = b.inv_cs;
    pa.ldk         = ldk;
    pa.is_f8       = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
    pa.x_div       = x_div > 1 ? x_div : 1;
    pa.fuse_swiglu = fuse_swiglu ? 1 : 0;

    void (*k)(const q4a_pf_tc) = nullptr;
    int    nt  = Q4_PFTC_NT;
    int    bm  = Q4_PFTC_BM;
#if defined(Q4_GPU_HIP)
    size_t lds = q4k_pf_tc_amd_lds();
#else
    size_t lds = q4k_pf_tc_lds();
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool use_ampere = q4g_pf_tc_ampere_ready();
    if (use_ampere) {
        if (a.w.n_out <= 512) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<128, 64, q4::T_##T>;                  \
            lds = q4k_pf_tc_ampere_lds<64, q4::T_##T>();                       \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>; \
            lds = q4k_pf_tc_ampere_lds<Q4_PFTC_A_BM, q4::T_##T>();             \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    } else {
        if (a.w.n_out <= 512) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<128, 64, q4::T_##T>;                   \
            lds = q4k_pf_tc_volta_lds<128, 64, q4::T_##T>();                   \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>;  \
            lds = q4k_pf_tc_volta_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>();  \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    }
#else
    {
        switch (a.w.type) {
#define Q4_CASE(T)                                            \
    case q4::T_##T:                                           \
        k = &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_##T>;      \
        break;
            Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
            default:
                throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
        }
    }
#endif
    const auto launch = [&](const q4a_pf_tc & b2) {
        const dim3 grid((unsigned) ((a.w.n_out + bm - 1) / bm), (unsigned) b2.mm.n_tiles, 1u);
        Q4_LAUNCH(k, grid, dim3((unsigned) nt), lds, s, b2);
        Q4G_CHECK(Q4G(GetLastError)());
    };
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (pf_stage_run(s, pa, launch)) {
        return;
    }
#endif
    launch(pa);
}

void q4g_pf_tc_check() {
    q4g_check_kernel(&q4k_pftc_x_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_to_f16<256>");
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_pftc_x_512_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_512<256>");
    q4g_check_kernel(&q4k_pftc_x_2048_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_2048<256>");
    q4g_check_kernel(&q4k_pftc_x_8192_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_8192<256>");
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    define Q4_CHECK_SET(T)                                                                                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_volta_entry<128, 64, q4::T_##T>,                         \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>,        \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_ampere_entry<128, 64, q4::T_##T>,                        \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>,       \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    Q4_WTYPES(Q4_CHECK_SET)
#    undef Q4_CHECK_SET
    if (q4g_pf_tc_ampere_ready()) {
        q4g_check_kernel(&q4k_pftc_ampere_entry<128, 64, q4::T_IQ4_XS>, 128, "q4k_pf_tc_ampere<128, 64, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, Q4_K>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ3_S>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ3_S>");
    } else if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_volta_entry<128, 64, q4::T_IQ1_S>, 128, "q4k_pf_tc_volta<128, 64, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ2_XXS>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, Q4_K>");
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, Q4_K>");
    }
#endif
}
