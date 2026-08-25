#include "PixelSortCUDA.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelsort;

static const int W = 160, H = 24;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

static cudaTextureObject_t makeTex(const std::vector<float>& v, int w, int h)
{
    cudaChannelFormatDesc cd = cudaCreateChannelDesc<float>();
    cudaArray_t a; cudaMallocArray(&a, &cd, w, h);
    cudaMemcpy2DToArray(a, 0, 0, v.data(), (size_t)w*4, (size_t)w*4, h, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd,0,sizeof(rd));
    rd.resType = cudaResourceTypeArray; rd.res.array.array = a;
    cudaTextureDesc td; memset(&td,0,sizeof(td));
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t t = 0; cudaCreateTextureObject(&t, &rd, &td, nullptr);
    return t;
}

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(17);
      for (auto& c : in) c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, 255); }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn, aOut;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W*4, W*4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd,0,sizeof(rd)); rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);

    std::vector<float> ramp((size_t)W*H), revRamp((size_t)W*H), tiny(16*4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            ramp[(size_t)y*W + x]    = (float)x / (float)(W - 1);
            revRamp[(size_t)y*W + x] = 1.0f - (float)x / (float)(W - 1);
        }
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 16; ++x) tiny[(size_t)y*16 + x] = (float)x / 15.0f;

    cudaTextureObject_t tRamp = makeTex(ramp, W, H);
    cudaTextureObject_t tRev  = makeTex(revRamp, W, H);
    cudaTextureObject_t tTiny = makeTex(tiny, 16, 4);

    PixelSorter ps;
    std::vector<uchar4> out((size_t)W*H);

    auto run = [&](cudaTextureObject_t drv, int dw, int dh, float mix, Channel key) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.sortKey = key; p.mode = Mode::Full; p.amount = 1.0f;
        if (drv)
        {
            p.driverTex.tex = drv; p.driverTex.width = dw; p.driverTex.height = dh;
            p.driverTex.nch = 1; p.driverTex.sem = auxtex::AuxSemantic::Mono;
        }
        p.driverMix = mix;
        const char* err = nullptr;
        ps.process(sIn, sOut, p, 0, &err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(), W*4, aOut, 0, 0, W*4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };

    auto isInput = [&]() { return memcmp(out.data(), in.data(), out.size()*4) == 0; };

    printf("Driver TOP, sorter, %dx%d\n\n", W, H);

    run(0, 0, 0, 1.0f, Channel::Luminance);
    const std::vector<uchar4> plain = out;
    check(!isInput(), "no driver: the sort still happens");

    run(tRamp, W, H, 1.0f, Channel::Luminance);
    check(isInput(), "driver = ramp along the axis, mix 1: keys already in order, input unchanged");

    run(tRev, W, H, 1.0f, Channel::Luminance);
    bool reversed = true;
    for (int y = 0; y < H && reversed; ++y)
        for (int x = 0; x < W; ++x)
            if (memcmp(&in[(size_t)y*W + (W-1-x)], &out[(size_t)y*W + x], 4) != 0)
            { reversed = false; break; }
    check(reversed, "driver = reversed ramp, mix 1: each line is exactly reversed");

    run(tRamp, W, H, 0.0f, Channel::Luminance);
    check(memcmp(out.data(), plain.data(), out.size()*4) == 0,
          "driver connected, mix 0: identical to no driver");

    run(tRamp, W, H, 0.5f, Channel::Luminance);
    bool between = memcmp(out.data(), plain.data(), out.size()*4) != 0 && !isInput();
    check(between, "mix 0.5: neither the plain sort nor the input");

    run(tTiny, 16, 4, 1.0f, Channel::Luminance);
    check(isInput(), "a 16x4 driver upscales to the frame and still orders the line");

    bool everyChannel = true;
    for (Channel c : { Channel::Luminance, Channel::Red, Channel::Green,
                       Channel::Blue, Channel::Alpha, Channel::Hue,
                       Channel::Saturation, Channel::Value })
        if (!run(tRamp, W, H, 1.0f, c)) everyChannel = false;
    check(everyChannel, "every driver channel runs without error");

    printf("\n%s (%d failure%s)\n", failures ? "DRIVER IS BROKEN" : "DRIVER SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
