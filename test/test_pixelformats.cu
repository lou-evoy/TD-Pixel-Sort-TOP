/* Every pixel format TouchDesigner can hand this node, end to end.
 *
 * The sort is a per-line permutation, so two things must hold for EVERY format:
 *   1. each output line holds exactly the pixels of the corresponding input line -- no bits
 *      invented, lost or reinterpreted, whatever the element size;
 *   2. the line is ordered by the selected channel, read back through the format's own decode.
 *
 * Checking the permutation property is what catches a wrong surface element size: read a
 * 16-bit frame as bytes and the output is still "an image", but it is not a permutation of the
 * input, and this notices.
 *
 * The two packed formats (RGB10A2Fixed, RGB11Float) must be REFUSED, not mangled.
 */
#include "PixelSortCUDA.h"
#include "PixelIO.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>

using namespace pixelsort;
using TD::OP_PixelFormat;

static int failures = 0;

struct Case { OP_PixelFormat pf; const char* name; };

static const Case kCases[] = {
    { OP_PixelFormat::BGRA8Fixed,   "BGRA8Fixed"   },
    { OP_PixelFormat::RGBA8Fixed,   "RGBA8Fixed"   },
    { OP_PixelFormat::RGBA16Fixed,  "RGBA16Fixed"  },
    { OP_PixelFormat::RGBA16Float,  "RGBA16Float"  },
    { OP_PixelFormat::RGBA32Float,  "RGBA32Float"  },
    { OP_PixelFormat::RG8Fixed,     "RG8Fixed"     },
    { OP_PixelFormat::RG16Fixed,    "RG16Fixed"    },
    { OP_PixelFormat::RG16Float,    "RG16Float"    },
    { OP_PixelFormat::RG32Float,    "RG32Float"    },
    { OP_PixelFormat::Mono8Fixed,   "Mono8Fixed"   },
    { OP_PixelFormat::Mono16Fixed,  "Mono16Fixed"  },
    { OP_PixelFormat::Mono16Float,  "Mono16Float"  },
    { OP_PixelFormat::Mono32Float,  "Mono32Float"  },
    { OP_PixelFormat::A8Fixed,      "A8Fixed"      },
    { OP_PixelFormat::A16Fixed,     "A16Fixed"     },
    { OP_PixelFormat::A16Float,     "A16Float"     },
    { OP_PixelFormat::A32Float,     "A32Float"     },
    { OP_PixelFormat::MonoA8Fixed,  "MonoA8Fixed"  },
    { OP_PixelFormat::MonoA16Fixed, "MonoA16Fixed" },
    { OP_PixelFormat::MonoA16Float, "MonoA16Float" },
    { OP_PixelFormat::MonoA32Float, "MonoA32Float" },
};

// A channel description matching the format's element layout, for cudaMallocArray.
static bool channelDesc(const pixio::Format& f, cudaChannelFormatDesc& cd)
{
    const int bits = pixio::chanBytes(f.prec) * 8;
    const cudaChannelFormatKind kind =
        (f.prec == pixio::Prec::U8 || f.prec == pixio::Prec::U16)
            ? cudaChannelFormatKindUnsigned : cudaChannelFormatKindFloat;
    switch (f.nch)
    {
        case 1: cd = cudaCreateChannelDesc(bits, 0, 0, 0, kind); return true;
        case 2: cd = cudaCreateChannelDesc(bits, bits, 0, 0, kind); return true;
        case 4: cd = cudaCreateChannelDesc(bits, bits, bits, bits, kind); return true;
        default: return false;
    }
}

// Decode one stored channel to a float, mirroring PixelIO's host-side view.
static float decodeChan(const uint8_t* px, int idx, pixio::Prec prec)
{
    if (prec == pixio::Prec::U8)  return px[idx] / 255.0f;
    if (prec == pixio::Prec::U16) { uint16_t v; memcpy(&v, px + idx * 2, 2); return v / 65535.0f; }
    if (prec == pixio::Prec::F16)
    {
        uint16_t v; memcpy(&v, px + idx * 2, 2);
        return __half2float(__ushort_as_half(v));
    }
    float v; memcpy(&v, px + idx * 4, 4); return v;
}

// The channel the sort was asked to order by, as a float.
static float keyOf(const uint8_t* px, const pixio::Format& f, Channel chan)
{
    const int idx = (chan == Channel::Red) ? 0 : (chan == Channel::Green) ? 1 : 0;
    switch (f.sem)
    {
        case pixio::Sem::Mono:
        case pixio::Sem::MonoAlpha: return decodeChan(px, 0, f.prec);
        case pixio::Sem::Alpha:     return decodeChan(px, 0, f.prec);
        case pixio::Sem::RG:        return decodeChan(px, idx, f.prec);
        case pixio::Sem::BGRA:      return decodeChan(px, (chan == Channel::Red) ? 2 : 1, f.prec);
        default:                    return decodeChan(px, idx, f.prec);
    }
}

// The channel that actually exists in this format and is safe to order by.
static Channel keyChannelFor(const pixio::Format& f)
{
    if (f.sem == pixio::Sem::Alpha) return Channel::Alpha;
    if (f.sem == pixio::Sem::Mono || f.sem == pixio::Sem::MonoAlpha) return Channel::Red;
    return Channel::Red;
}

static bool runCase(const Case& c, int W, int H)
{
    pixio::Format f;
    if (!pixio::describe(c.pf, f)) { printf("  %-14s describe() refused it\n", c.name); return false; }

    const int px = f.bytes;
    const size_t bytes = (size_t)W * H * px;

    // Random bytes are a valid bit pattern for fixed point; for float formats build finite
    // values on purpose (a random 32-bit word is often NaN, which has no sort order).
    std::vector<uint8_t> in(bytes);
    std::mt19937 rng(90210u ^ (unsigned)c.pf);
    if (f.prec == pixio::Prec::U8 || f.prec == pixio::Prec::U16)
        for (auto& b : in) b = (uint8_t)(rng() & 255);
    else if (f.prec == pixio::Prec::F16)
        for (size_t i = 0; i < bytes; i += 2)
        {
            float v = ((float)(rng() % 20001) - 10000.0f) / 1000.0f;   // -10 .. +10
            __half h = __float2half(v);
            uint16_t u; memcpy(&u, &h, 2); memcpy(&in[i], &u, 2);
        }
    else
        for (size_t i = 0; i < bytes; i += 4)
        {
            float v = ((float)(rng() % 2000001) - 1000000.0f) / 1000.0f;  // -1000 .. +1000
            memcpy(&in[i], &v, 4);
        }

    cudaChannelFormatDesc cd;
    if (!channelDesc(f, cd)) { printf("  %-14s no channel desc\n", c.name); return false; }

    cudaArray_t aIn = nullptr, aOut = nullptr;
    if (cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore) != cudaSuccess ||
        cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore) != cudaSuccess)
    { printf("  %-14s array alloc failed\n", c.name); return false; }
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W * px, W * px, H, cudaMemcpyHostToDevice);

    cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);

    Params p;
    p.width = W; p.height = H; p.fmt = f;
    p.mode = Mode::Full; p.amount = 1.0f;
    p.sortKey = keyChannelFor(f);
    p.order = Order::Ascending;

    PixelSorter sorter;
    const char* err = nullptr;
    cudaError_t st = sorter.process(sIn, sOut, p, 0, &err);
    cudaDeviceSynchronize();
    if (st != cudaSuccess || err)
    { printf("  %-14s process failed: %s\n", c.name, err ? err : cudaGetErrorString(st)); return false; }

    std::vector<uint8_t> out(bytes);
    cudaMemcpy2DFromArray(out.data(), W * px, aOut, 0, 0, W * px, H, cudaMemcpyDeviceToHost);

    // 1. every row is a permutation of the input row, bit for bit
    bool perm = true;
    for (int y = 0; y < H && perm; ++y)
    {
        std::vector<std::vector<uint8_t>> a(W), b(W);
        for (int x = 0; x < W; ++x)
        {
            const uint8_t* pa = &in[((size_t)y * W + x) * px];
            const uint8_t* pb = &out[((size_t)y * W + x) * px];
            a[x].assign(pa, pa + px);
            b[x].assign(pb, pb + px);
        }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        if (a != b) perm = false;
    }

    // 2. each row is ascending in the selected channel
    bool ordered = true;
    for (int y = 0; y < H && ordered; ++y)
        for (int x = 1; x < W; ++x)
        {
            float prev = keyOf(&out[((size_t)y * W + x - 1) * px], f, p.sortKey);
            float cur  = keyOf(&out[((size_t)y * W + x) * px], f, p.sortKey);
            if (cur < prev - 1e-6f * (fabsf(prev) + 1.0f)) { ordered = false; break; }
        }

    printf("  %-14s %2d B/px  %-12s %s  %s\n", c.name, px,
           (px <= 8) ? "pixel payload" : "index payload",
           perm ? "permutation ok" : "NOT A PERMUTATION",
           ordered ? "ordered" : "NOT ORDERED");

    cudaDestroySurfaceObject(sIn); cudaDestroySurfaceObject(sOut);
    cudaFreeArray(aIn); cudaFreeArray(aOut);
    return perm && ordered;
}

int main()
{
    const int W = 251, H = 37;   // odd on both axes
    printf("Pixel Sort, every supported format (%dx%d, Full sort ascending)\n\n", W, H);
    for (const Case& c : kCases)
        if (!runCase(c, W, H)) ++failures;

    printf("\nthe two packed formats must be refused, not mangled:\n");
    for (OP_PixelFormat pf : { OP_PixelFormat::RGB10A2Fixed, OP_PixelFormat::RGB11Float })
    {
        pixio::Format f;
        const bool refused = !pixio::describe(pf, f);
        printf("  %-14s %s\n", (pf == OP_PixelFormat::RGB10A2Fixed) ? "RGB10A2Fixed" : "RGB11Float",
               refused ? "refused" : "ACCEPTED -- WRONG");
        if (!refused) ++failures;
    }

    printf("\n%s (%d failure%s)\n", failures ? "FORMAT SUPPORT IS BROKEN" : "ALL FORMATS SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
