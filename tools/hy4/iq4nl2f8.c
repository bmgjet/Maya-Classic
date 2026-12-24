// iq4nl2f8.c - convert an IQ4_NL Engram table to the raw F8_E4M3 rows maya-hy4's pack expects.
//
// usage: iq4nl2f8 <in.gguf> <offset> <rows> <dim> <out.bin>
//
// The table is <rows> rows of <dim> values (96), each row = dim/32 IQ4_NL blocks of 18 bytes
// (fp16 scale + 16 nibble bytes -> 32 values, y[j] = d*kvalues_iq4nl[v&0xF], y[j+16] = d*kvalues_iq4nl[v>>4],
// the codebook verbatim from the engines' kernels).  Each value goes to a signed E4M3 byte (bias 7, 3 mantissa
// bits, subnormals m*2^-9, 0x7F = NaN, round-to-nearest-even, saturating at 448) - the format the engine's
// f8e4m3() decodes and its engram gather copies row by row.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

static const int8_t LUT[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113};

static inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const int e = (int) ((h >> 10) & 0x1fu);
    const int m = h & 0x3ff;
    uint32_t bits;
    if (e == 31) {
        bits = s | 0x7f800000u | ((uint32_t) m << 13);
    } else if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            int mm = m, ex = -24;
            while (!(mm & 0x400)) { mm <<= 1; ex--; }
            bits = s | ((uint32_t) (ex + 10 + 127) << 23) | ((uint32_t) (mm & 0x3ff) << 13);
        }
    } else {
        bits = s | ((uint32_t) (e + 112) << 23) | ((uint32_t) m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint8_t f32_to_e4m3(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    const uint32_t s = (b >> 31) << 7;
    const uint32_t ax = b & 0x7fffffffu;
    if (ax > 0x7f800000u) return (uint8_t) (0x7fu | s);   // NaN -> the NaN code
    if (ax >= 0x43800000u) return (uint8_t) (0x7eu | s);  // >= 448: the largest normal (RNE lands there too)
    if (ax < 0x3a800000u) return (uint8_t) s;             // < 2^-10: rounds to zero
    if (ax < 0x3c800000u) {                               // [2^-10, 2^-6): a subnormal, m * 2^-9
        const float t = ax * 512.0f;
        int m = (int) t;
        const float fr = t - (float) m;
        if (fr > 0.5f || (fr == 0.5f && (m & 1))) m++;
        if (m > 7) return (uint8_t) (0x08u | s);          // carries into the smallest normal
        return (uint8_t) (m | s);
    }
    int e = (int) ((ax >> 23) & 0xffu) - 120;             // bias 127 -> 7
    const uint32_t m23 = ax & 0x7fffffu;
    const uint32_t rem = m23 & 0xfffffu;
    uint32_t m = m23 >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) m++;
    if (m == 8u) { m = 0; e++; }
    if (e > 15) return (uint8_t) (0x7eu | s);
    return (uint8_t) ((e << 3) | m | s);
}

#define CHUNK 2000000LL

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <in.gguf> <offset> <rows> <dim> <out.bin>\n", argv[0]);
        return 2;
    }
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    const long long off = atoll(argv[2]);
    const long long rows = atoll(argv[3]);
    const int dim = atoi(argv[4]);
    const int blocks = dim / 32;
    if (blocks * 32 != dim) { fprintf(stderr, "dim %d is not a multiple of 32\n", dim); return 2; }
    FILE * fo = fopen(argv[5], "wb");
    if (!fo) { perror("fopen out"); return 1; }
    uint8_t * in_buf = malloc((size_t) CHUNK * blocks * 18);
    uint8_t * out_buf = malloc((size_t) CHUNK * dim);
    if (!in_buf || !out_buf) { fprintf(stderr, "out of memory\n"); return 1; }
    for (long long r0 = 0; r0 < rows; r0 += CHUNK) {
        const long long n = rows - r0 < CHUNK ? rows - r0 : CHUNK;
        const size_t in_bytes = (size_t) n * blocks * 18;
        ssize_t got = 0;
        while (got < (ssize_t) in_bytes) {
            const ssize_t r = pread(fd, in_buf + got, in_bytes - (size_t) got,
                                    off + (r0 + (long long) got) * (long long) (blocks * 18));
            if (r <= 0) { perror("pread"); return 1; }
            got += r;
        }
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) {
            uint8_t * ob = out_buf + (size_t) i * dim;
            const uint8_t * ib = in_buf + (size_t) i * blocks * 18;
            int o = 0;
            for (int b = 0; b < blocks; ++b) {
                const uint8_t * blk = ib + (size_t) b * 18;
                uint16_t h;
                memcpy(&h, blk, 2);
                const float d = f16_to_f32(h);
                float vals[32];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = blk[2 + j];
                    vals[j] = d * (float) LUT[v & 0xF];
                    vals[j + 16] = d * (float) LUT[v >> 4];
                }
                for (int j = 0; j < 32; ++j) ob[o++] = f32_to_e4m3(vals[j]);
            }
        }
        if (fwrite(out_buf, 1, (size_t) n * dim, fo) != (size_t) n * dim) { perror("fwrite"); return 1; }
        if ((r0 / CHUNK) % 50 == 0) fprintf(stderr, "rows %lld / %lld\n", r0 + n, rows);
    }
    fclose(fo);
    close(fd);
    fprintf(stderr, "done: %lld rows x %d -> %s\n", rows, dim, argv[5]);
    return 0;
}