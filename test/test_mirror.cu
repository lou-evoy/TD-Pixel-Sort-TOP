#include "PixelSortCUDA.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelsort;
static const int W = 160, H = 40;

struct Img {
    cudaArray_t arr = nullptr; cudaSurfaceObject_t s = 0;
    void make() {
        cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore);
        cudaResourceDesc rd; memset(&rd,0,sizeof(rd));
        rd.resType=cudaResourceTypeArray; rd.res.array.array=arr;
        cudaCreateSurfaceObject(&s,&rd);
    }
};

static cudaTextureObject_t makeMaskTex(const std::vector<float>& m)
{
    cudaChannelFormatDesc mcd = cudaCreateChannelDesc<float>();
    cudaArray_t a; cudaMallocArray(&a,&mcd,W,H);
    cudaMemcpy2DToArray(a,0,0,m.data(),(size_t)W*4,(size_t)W*4,H,cudaMemcpyHostToDevice);
    cudaResourceDesc r2; memset(&r2,0,sizeof(r2));
    r2.resType=cudaResourceTypeArray; r2.res.array.array=a;
    cudaTextureDesc t; memset(&t,0,sizeof(t));
    t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
    t.filterMode=cudaFilterModePoint; t.readMode=cudaReadModeElementType;
    cudaTextureObject_t tex=0; cudaCreateTextureObject(&tex,&r2,&t,nullptr);
    return tex;
}

int main()
{
    std::vector<uchar4> in((size_t)W*H), inFlip((size_t)W*H);
    { std::mt19937 rng(11);
      for (auto& c : in) c = make_uchar4(rng()&255, rng()&255, rng()&255, 255); }
    for (int y=0;y<H;++y) for (int x=0;x<W;++x)
        inFlip[(size_t)y*W + x] = in[(size_t)y*W + (W-1-x)];

    Img a, b; a.make(); b.make();
    PixelSorter ps;
    std::vector<uchar4> out((size_t)W*H);

    auto run = [&](const std::vector<uchar4>& src, cudaTextureObject_t mask,
                   Order o, bool confine) {
        cudaMemcpy2DToArray(a.arr,0,0,src.data(),(size_t)W*4,(size_t)W*4,H,cudaMemcpyHostToDevice);
        Params p;
        p.width=W; p.height=H;
        p.fmt={pixio::Prec::U8,pixio::Sem::RGBA,4,4};
        p.sortKey=Channel::Luminance; p.mode=Mode::Full; p.amount=1.f;
        p.order=o; p.confine=confine;
        p.maskTex.tex=mask; p.maskTex.width=W; p.maskTex.height=H;
        p.maskTex.nch=1; p.maskTex.sem=auxtex::AuxSemantic::Mono; p.maskThreshold=0.5f;
        const char* err=nullptr;
        ps.process(a.s,b.s,p,0,&err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(),(size_t)W*4,b.arr,0,0,(size_t)W*4,H,cudaMemcpyDeviceToHost);
        if (err) printf("  ERROR %s\n", err);
    };

    printf("Sorter: is Descending the exact mirror of Ascending?\n\n");
    printf("  ascending(image, mask)  vs  flip(descending(flip(image), flip(mask)))\n\n");
    printf("  %-16s %-12s %14s\n", "mask", "confine", "pixels differing");

    const char* names[3] = { "left half", "right half", "two stripes" };
    int totalBad = 0;
    for (int kind = 0; kind < 3; ++kind)
    {
        std::vector<float> m((size_t)W*H), mf((size_t)W*H);
        for (int y=0;y<H;++y) for (int x=0;x<W;++x)
        {
            bool on = (kind==0) ? (x < W/2) : (kind==1) ? (x >= W/2)
                                : ((x>=20&&x<50)||(x>=90&&x<120));
            m[(size_t)y*W+x] = on ? 1.f : 0.f;
        }
        for (int y=0;y<H;++y) for (int x=0;x<W;++x)
            mf[(size_t)y*W+x] = m[(size_t)y*W + (W-1-x)];
        cudaTextureObject_t tM = makeMaskTex(m), tMF = makeMaskTex(mf);

        for (int c = 0; c < 2; ++c)
        {
            run(in, tM, Order::Ascending, c != 0);
            const std::vector<uchar4> asc = out;
            run(inFlip, tMF, Order::Descending, c != 0);
            int diff = 0;
            for (int y=0;y<H;++y) for (int x=0;x<W;++x)
            {
                const uchar4 got = out[(size_t)y*W + (W-1-x)];
                if (memcmp(&asc[(size_t)y*W + x], &got, 4) != 0) ++diff;
            }
            printf("  %-16s %-12s %14d\n", c ? "" : names[kind], c ? "on" : "off", diff);
            totalBad += diff;
        }
    }
    printf("\n  %s\n", totalBad ? "DESCENDING IS NOT THE MIRROR OF ASCENDING"
                                : "DESCENDING IS EXACTLY THE MIRROR OF ASCENDING");
    return totalBad ? 1 : 0;
}
