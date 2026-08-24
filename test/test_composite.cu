#include "PixelSortCUDA.h"
#include "PixelIO.h"
#include "Composite.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelsort;

static const int W = 129, H = 65;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Img
{
    cudaArray_t arr = nullptr;
    cudaSurfaceObject_t s = 0;
    void make()
    {
        cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore);
        cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaCreateSurfaceObject(&s, &rd);
    }
};

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(77);
      for (auto& c : in) c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, 255); }

    Img a, b; a.make(); b.make();
    cudaMemcpy2DToArray(a.arr, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);

    PixelSorter ps;
    std::vector<uchar4> out((size_t)W * H);

    auto run = [&](comp::Op op, float mix) {
        Params p;
        p.width = W; p.height = H;
        p.fmt.prec = pixio::Prec::U8; p.fmt.sem = pixio::Sem::RGBA;
        p.fmt.nch = 4; p.fmt.bytes = 4;
        p.mode = Mode::Full; p.amount = 1.0f; p.sortKey = Channel::Luminance;
        p.compositeOp = op; p.compositeMix = mix;
        const char* err = nullptr;
        ps.process(a.s, b.s, p, 0, &err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(), W * 4, b.arr, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };

    auto eq = [&](const std::vector<uchar4>& x, const std::vector<uchar4>& y) {
        return memcmp(x.data(), y.data(), x.size() * 4) == 0;
    };

    printf("Composite, 8-bit RGBA, %dx%d\n\n", W, H);

    run(comp::Op::Off, 1.0f);
    const std::vector<uchar4> fx = out;

    bool allMixZero = true, mixZeroFirstFail = false;
    for (int i = 1; i < comp::kNumOps; ++i)
    {
        run((comp::Op)i, 0.0f);
        if (!eq(out, in))
        {
            if (!mixZeroFirstFail)
            { printf("       first op failing Mix=0: %s\n", comp::kLabels[i]); mixZeroFirstFail = true; }
            allMixZero = false;
        }
    }
    check(allMixZero, "Mix = 0 returns the input exactly, for every operation");

    run(comp::Op::Over, 1.0f);
    check(eq(out, fx), "Over with an opaque effect equals the effect exactly (encode/decode round trip)");

    run(comp::Op::Interlace, 1.0f);
    bool interlace = true;
    for (int y = 0; y < H && interlace; ++y)
        for (int x = 0; x < W; ++x)
        {
            const uchar4 want = (y & 1) ? fx[(size_t)y * W + x] : in[(size_t)y * W + x];
            const uchar4 got  = out[(size_t)y * W + x];
            if (memcmp(&want, &got, 4) != 0) { interlace = false; break; }
        }
    check(interlace, "Interlace takes the effect on odd rows and the input on even rows");

    run(comp::Op::Checker, 1.0f);
    bool checker = true;
    for (int y = 0; y < H && checker; ++y)
        for (int x = 0; x < W; ++x)
        {
            const uchar4 want = ((x ^ y) & 1) ? fx[(size_t)y * W + x] : in[(size_t)y * W + x];
            const uchar4 got  = out[(size_t)y * W + x];
            if (memcmp(&want, &got, 4) != 0) { checker = false; break; }
        }
    check(checker, "Checker alternates per pixel");

    run(comp::Op::Darken, 1.0f);
    bool darken = true;
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i].x > fx[i].x || out[i].x > in[i].x) { darken = false; break; }
    check(darken, "Darken never exceeds either input");

    run(comp::Op::Lighten, 1.0f);
    bool lighten = true;
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i].x < fx[i].x || out[i].x < in[i].x) { lighten = false; break; }
    check(lighten, "Lighten is never below either input");

    run(comp::Op::Difference, 1.0f);
    bool diff = true;
    for (size_t i = 0; i < out.size(); ++i)
    {
        const int want = abs((int)fx[i].x - (int)in[i].x);
        if (abs((int)out[i].x - want) > 1) { diff = false; break; }
    }
    check(diff, "Difference equals |effect - input| within rounding");

    bool everyOpRuns = true;
    for (int i = 0; i < comp::kNumOps; ++i)
        if (!run((comp::Op)i, 1.0f)) { everyOpRuns = false; break; }
    check(everyOpRuns, "all 26 operations run without error");

    printf("\n%s (%d failure%s)\n", failures ? "COMPOSITE IS BROKEN" : "COMPOSITE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
