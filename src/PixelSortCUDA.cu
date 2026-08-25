#include "PixelSortCUDA.h"
#include "CudaCheck.h"

#include "device_launch_parameters.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>

namespace pixelsort {

static constexpr int BITS_KEY = 16; static constexpr int SHIFT_KEY = 0;
static constexpr uint32_t KEY_QUANT_MAX = (1u << BITS_KEY) - 1u;

static constexpr int MAX_END_BIT    = 64;

static inline int bitsFor(int n)
{
    int b = 1;
    while ((1 << b) < n) ++b;
    return b;
}

static constexpr uint32_t SCAN_FLAG = 0x80000000u;
static __host__ __device__ __forceinline__ uint32_t scanPack(uint32_t pos, bool reset)
{
    return (reset ? SCAN_FLAG : 0u) | (pos & 0x7fffffffu);
}

struct RunStartOp
{
    __host__ __device__ __forceinline__
    uint32_t operator()(uint32_t a, uint32_t b) const
    {
        uint32_t value = (b & SCAN_FLAG) ? (b & 0x7fffffffu) : (a & 0x7fffffffu);
        return ((a | b) & SCAN_FLAG) | value;
    }
};

static __host__ __device__ __forceinline__ int divUp(int a, int b)
{
    return (a + b - 1) / b;
}

static __device__ __forceinline__ void lineOrderToXY(
    int k, int width, int height, Axis axis, int& x, int& y)
{
    if (axis == Axis::Horizontal)
    {

        y = k / width;
        x = k - y * width;
    }
    else
    {

        x = k / height;
        y = k - x * height;
    }
}

static __device__ __forceinline__ float channelValue(float4 c, Channel chan)
{
    switch (chan)
    {
        case Channel::Red:        return c.x;
        case Channel::Green:      return c.y;
        case Channel::Blue:       return c.z;
        case Channel::Alpha:      return c.w;
        // Multiply-add order pinned: implicit FMA contraction varies per call site and moves the key.

        case Channel::Luminance:
            return fmaf(0.0722f, c.z, fmaf(0.7152f, c.y, __fmul_rn(0.2126f, c.x)));
        case Channel::Value:      return fmaxf(c.x, fmaxf(c.y, c.z));
        case Channel::Saturation:
        {
            float mx = fmaxf(c.x, fmaxf(c.y, c.z));
            float mn = fminf(c.x, fminf(c.y, c.z));
            return (mx <= 0.0f) ? 0.0f : (mx - mn) / mx;
        }
        case Channel::Hue:
        default:
        {
            float mx = fmaxf(c.x, fmaxf(c.y, c.z));
            float mn = fminf(c.x, fminf(c.y, c.z));
            float d  = mx - mn;
            if (d < 1e-6f) return 0.0f;
            float h;
            if      (mx == c.x) h = fmodf((c.y - c.z) / d, 6.0f);
            else if (mx == c.y) h = (c.z - c.x) / d + 2.0f;
            else                h = (c.x - c.y) / d + 4.0f;
            h *= (1.0f / 6.0f);
            if (h < 0.0f) h += 1.0f;
            return h;
        }
    }
}

static __host__ __device__ __forceinline__ uint32_t hashU32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
static __host__ __device__ __forceinline__ uint32_t hash2(uint32_t a, uint32_t b)
{
    return hashU32((a * 0x9e3779b9U) ^ hashU32(b + 0x165667b1U));
}

static constexpr uint8_t FLAG_ELIGIBLE = 1u;
static constexpr uint8_t FLAG_DEPTH    = 2u;
static constexpr uint8_t FLAG_MASK     = 4u;

static __device__ __forceinline__ bool depthPasses(
    const auxtex::AuxTex& t, DepthCompare cmp, Channel chan,
    float value, float tol, float lo, float hi, int x, int y, int W, int H)
{
    if (t.tex == 0 || cmp == DepthCompare::Off) return true;
    float d = channelValue(auxtex::auxSample(t, x, y, W, H), chan);
    switch (cmp)
    {
        case DepthCompare::Less:    return d <  value;
        case DepthCompare::Greater: return d >  value;
        case DepthCompare::Equal:   return fabsf(d - value) <= tol;
        case DepthCompare::Range:   return (d >= lo) && (d <= hi);
        default:                    return true;
    }
}

static inline int
storedIndex(Channel chan, pixio::Sem sem)
{
    using S = pixio::Sem;
    switch (chan)
    {
        case Channel::Red:
            return (sem == S::RGBA || sem == S::RG) ? 0 : (sem == S::BGRA) ? 2
                 : (sem == S::Mono || sem == S::MonoAlpha) ? 0 : -1;
        case Channel::Green:
            return (sem == S::RGBA || sem == S::BGRA || sem == S::RG) ? 1
                 : (sem == S::Mono || sem == S::MonoAlpha) ? 0 : -1;
        case Channel::Blue:
            return (sem == S::RGBA) ? 2 : (sem == S::BGRA) ? 0
                 : (sem == S::Mono || sem == S::MonoAlpha) ? 0 : -1;
        case Channel::Alpha:
            return (sem == S::RGBA || sem == S::BGRA) ? 3 : (sem == S::MonoAlpha) ? 1
                 : (sem == S::Alpha) ? 0 : -1;
        default:
            return -1;
    }
}

static inline int
fieldBitsFor(const pixio::Format& f, Channel chan, Mode mode, bool driver)
{
    if (mode == Mode::Melt || driver) return BITS_KEY;
    if (f.prec == pixio::Prec::U8)
        return (storedIndex(chan, f.sem) >= 0) ? 8 : BITS_KEY;
    return (storedIndex(chan, f.sem) >= 0) ? pixio::exactChanBits(f.prec) : 32;
}

static __host__ __device__ __forceinline__ uint32_t
fieldMask(int fieldBits)
{
    return (fieldBits >= 32) ? 0xffffffffu : ((1u << fieldBits) - 1u);
}

template <pixio::Prec PREC, typename PX>
static __device__ __forceinline__ uint32_t
orderField(PX w, Channel chan, int storedIdx, Mode mode,
           int fieldBits, float4 rgba, uint32_t kq16, bool driver)
{
    if (mode == Mode::Melt || driver) return kq16;
    if constexpr (PREC == pixio::Prec::U8)
    {
        (void)w; (void)storedIdx; (void)chan; (void)rgba;
        return kq16 >> (BITS_KEY - fieldBits);
    }
    else
    {
        if (storedIdx >= 0)
        {
            const uint32_t raw = pixio::chanRaw<PREC, PX>(w, storedIdx);
            if constexpr (PREC == pixio::Prec::U16) return raw;
            else if constexpr (PREC == pixio::Prec::F16) return pixio::orderedF16(raw);
            else return pixio::orderedF32(raw);
        }
        return pixio::orderedF32(__float_as_uint(channelValue(rgba, chan)));
    }
}

template <typename W, bool BIG = (sizeof(W) > 8)> struct PayloadFor { using type = W; };
template <typename W> struct PayloadFor<W, true>  { using type = uint32_t; };

template <pixio::Prec PREC, pixio::Sem SEM, typename PX, typename SK>
__global__ void ingestKernel(
    cudaSurfaceObject_t inSurf, int width, int height, Axis axis,
    int storedIdx, int fieldBits,
    Channel sortKey, Mode mode, uint32_t revealThresh,
    auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan,
    float depthValue, float depthTol, float depthMin, float depthMax,
    auxtex::AuxTex maskTex, float maskThreshold,
    auxtex::AuxTex driverTex, float driverMix,
    typename PayloadFor<PX>::type* __restrict__ vals,
    SK* __restrict__ skey, uint8_t* __restrict__ flags)
{
    using PayloadT = typename PayloadFor<PX>::type;
    int N = width * height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        const PX w = pixio::readPixel<PX>(inSurf, x, y);
        if constexpr (sizeof(PX) <= 8) vals[k] = w;
        else                           vals[k] = (PayloadT)k;

        float4 rgba = pixio::decode<PREC, SEM, PX>(w);

        float sv = fminf(fmaxf(channelValue(rgba, sortKey), 0.0f), 1.0f);
        const bool driver = (driverTex.tex != 0);
        if (driver)
        {
            const float dv = fminf(fmaxf(channelValue(
                auxtex::auxSample(driverTex, x, y, width, height), sortKey), 0.0f), 1.0f);
            sv = sv + (dv - sv) * driverMix;
        }
        uint32_t kq = (uint32_t)(sv * (float)KEY_QUANT_MAX + 0.5f);
        skey[k] = (SK)orderField<PREC, PX>(
            w, sortKey, storedIdx, mode, fieldBits, rgba, kq, driver);

        bool s = true;
        if (mode == Mode::RevealDark)        s = (kq <= revealThresh);
        else if (mode == Mode::RevealBright) s = (kq >= (KEY_QUANT_MAX - revealThresh));

        uint8_t f = s ? FLAG_ELIGIBLE : (uint8_t)0u;
        if (depthPasses(depthTex, depthCmp, depthChan,
                        depthValue, depthTol, depthMin, depthMax, x, y, width, height))
            f |= FLAG_DEPTH;
        if (maskTex.tex == 0 ||
            auxtex::auxMaskValue(auxtex::auxSample(maskTex, x, y, width, height)) > maskThreshold)
            f |= FLAG_MASK;

        flags[k] = f;
    }
}

__global__ void lineBoundKernel(
    const uint8_t* __restrict__ flags, int L, int M, bool asc,
    uint32_t* __restrict__ bound)
{
    int line = blockIdx.x;
    if (line >= M) return;

    __shared__ uint32_t sBound;
    if (threadIdx.x == 0) sBound = asc ? 0xffffffffu : 0u;
    __syncthreads();

    const uint8_t both = (uint8_t)(FLAG_DEPTH | FLAG_MASK);
    if (asc)
    {
        uint32_t local = 0xffffffffu;
        for (int pos = threadIdx.x; pos < L; pos += blockDim.x)
            if ((flags[(size_t)line * L + pos] & both) == both) { local = (uint32_t)pos; break; }
        atomicMin(&sBound, local);
    }
    else
    {
        uint32_t local = 0u;
        for (int pos = L - 1 - threadIdx.x; pos >= 0; pos -= blockDim.x)
            if ((flags[(size_t)line * L + pos] & both) == both)
            { local = (uint32_t)pos + 1u; break; }
        atomicMax(&sBound, local);
    }
    __syncthreads();

    if (threadIdx.x == 0)
        bound[line] = (asc && sBound == 0xffffffffu) ? (uint32_t)L : sBound;
}

static __device__ __forceinline__ bool effectiveSortable(
    uint8_t f, int pos, int line, const uint32_t* __restrict__ bound, bool asc)
{
    if (!(f & FLAG_ELIGIBLE)) return false;
    if (!(f & FLAG_DEPTH))    return false;
    if (bound == nullptr) return (f & FLAG_MASK) != 0u;
    return asc ? ((uint32_t)pos >= bound[line]) : ((uint32_t)pos < bound[line]);
}

template <typename S>
__global__ void buildScanKernel(
    const uint8_t* __restrict__ flags, const S* __restrict__ skey,
    int width, int height, Axis axis, Mode mode, uint32_t seedU32,
    uint32_t breakProbU32, uint32_t edgeThresh,
    const uint32_t* __restrict__ bound, bool asc, uint32_t* __restrict__ scan)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int line = k / L;
        int pos  = k - line * L;
        bool thisSortable = effectiveSortable(flags[k], pos, line, bound, asc);
        bool prevSortable =
            (pos > 0) && effectiveSortable(flags[k - 1], pos - 1, line, bound, asc);
        bool reset = (pos == 0) || !thisSortable || !prevSortable;

        if (!reset)
        {
            bool brk = false;
            switch (mode)
            {
                case Mode::Random:

                    brk = hash2((uint32_t)line * 0x9e3779b9u + seedU32, (uint32_t)pos) < breakProbU32;
                    break;
                case Mode::Edges:
                {
                    uint32_t a = skey[k], b = skey[k - 1];
                    uint32_t ad = (a > b) ? (a - b) : (b - a);
                    brk = (ad > edgeThresh);
                    break;
                }
                default: break;
            }
            reset = brk;
        }

        scan[k] = scanPack((uint32_t)pos, reset);
    }
}

template <typename S, typename K, bool HAS_RUN>
__global__ void buildKeysKernel(
    const S* __restrict__ skey, const uint32_t* __restrict__ scan,
    int width, int height, Axis axis, Order order, Mode mode, float amount,
    float posScale, int fieldBits, int shiftRun, int shiftLine,
    const uint32_t* __restrict__ lineBound, K* __restrict__ keys)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int line = k / L;
        int pos  = k - line * L;

        uint32_t sf = skey[k];
        if (order == Order::Descending) sf = fieldMask(fieldBits) - sf;

        uint32_t field = sf;
        if (mode == Mode::Melt)
        {
            uint32_t pq = (uint32_t)((float)pos * posScale + 0.5f);
            float blended = (1.0f - amount) * (float)pq + amount * (float)sf;
            uint32_t f = (uint32_t)(blended + 0.5f);
            field = (f > KEY_QUANT_MAX) ? KEY_QUANT_MAX : f;
        }

        K key = ((K)line << shiftLine) | ((K)field << SHIFT_KEY);
        if constexpr (HAS_RUN)
        {

            uint32_t blockStart;
            if (lineBound)
            {
                const uint32_t b = lineBound[line];
                blockStart = (order == Order::Ascending)
                    ? (((uint32_t)pos >= b) ? b : (uint32_t)pos)
                    : (((uint32_t)pos <  b) ? 0u : (uint32_t)pos);
            }
            else
            {
                blockStart = scan ? (scan[k] & 0x7fffffffu) : 0u;
            }
            key |= ((K)blockStart << shiftRun);
        }
        keys[k] = key;
    }
}

template <typename PX>
__global__ void gatherKernel(
    const typename PayloadFor<PX>::type* __restrict__ sortedVals,
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height, Axis axis)
{
    int N = width * height;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < N; r += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(r, width, height, axis, x, y);
        if constexpr (sizeof(PX) <= 8)
        {
            pixio::writePixel<PX>(outSurf, x, y, sortedVals[r]);
        }
        else
        {

            int sx, sy;
            lineOrderToXY((int)sortedVals[r], width, height, axis, sx, sy);
            pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, sx, sy));
        }
    }
}

template <typename PX>
__global__ void passthroughKernel(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, x, y));
}

template <typename PX>
__global__ void clearKernel(cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::zeroWord<PX>());
}

PixelSorter::~PixelSorter()
{
    freeAll();
}

void PixelSorter::freeAllPerPixel()
{
    cudaFree(mySortKey);   mySortKey   = nullptr;
    cudaFree(myFlags);     myFlags     = nullptr;
    cudaFree(myScan);      myScan      = nullptr;
    cudaFree(myKeys);      myKeys      = nullptr;
    cudaFree(myKeysAlt);   myKeysAlt   = nullptr;
    cudaFree(myVals);      myVals      = nullptr;
    cudaFree(myValsAlt);   myValsAlt   = nullptr;
    cudaFree(myCubTemp);   myCubTemp   = nullptr;
    myCubTempBytes = 0;
    myCapacity = 0;
    mySkeyBytes = 0;
    myValBytes = 0;
    myAllocatedBytes = 0;
}

void PixelSorter::freeAll()
{
    freeAllPerPixel();
    cudaFree(myLineFirst); myLineFirst = nullptr;
    myLineCapacity = 0;
}

bool supportedResolution(int width, int height, const char** why)
{
    if (width <= 0 || height <= 0)
    {
        if (why) *why = "Input resolution is empty.";
        return false;
    }
    if ((int64_t)width * (int64_t)height > kMaxPixels)
    {
        if (why) *why = "Too many pixels: Pixel Sort can handle just under 2.15 billion "
                        "(the sort's item-count limit). Reduce the resolution.";
        return false;
    }
    const int L = (width > height) ? width : height;
    const int M = (width > height) ? height : width;

    if (32 + bitsFor(L) + bitsFor(M) > 64)
    {
        if (why) *why = "Resolution is too large for the 64-bit composite sort key.";
        return false;
    }
    return true;
}

cudaError_t PixelSorter::ensureCapacity(int width, int height, int skeyBytes, int valBytes,
                                        const char** outError)
{
    const int64_t N = (int64_t)width * (int64_t)height;
    const int64_t lines = (width > height) ? width : height;

    if (lines > myLineCapacity)
    {
        cudaFree(myLineFirst);
        myLineFirst = nullptr;
        PS_CUDA_RETURN(cudaMalloc(&myLineFirst, lines * sizeof(uint32_t)), outError);
        myLineCapacity = lines;
    }

    if (N <= myCapacity && skeyBytes == mySkeyBytes && valBytes == myValBytes)
        return cudaSuccess;

    freeAllPerPixel();

    PS_CUDA_RETURN(cudaMalloc(&mySortKey,  N * skeyBytes),                  outError);
    PS_CUDA_RETURN(cudaMalloc(&myFlags,    N * sizeof(uint8_t)),            outError);
    PS_CUDA_RETURN(cudaMalloc(&myScan,     N * sizeof(uint32_t)),           outError);
    PS_CUDA_RETURN(cudaMalloc(&myKeys,     N * sizeof(unsigned long long)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myKeysAlt,  N * sizeof(unsigned long long)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myVals,     N * valBytes),                   outError);
    PS_CUDA_RETURN(cudaMalloc(&myValsAlt,  N * valBytes),                   outError);

    size_t scanBytes = 0, sortBytes = 0;
    PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
        nullptr, scanBytes, myScan, myScan, RunStartOp(), (int)N), outError);
    PS_CUDA_RETURN(cub::DeviceRadixSort::SortPairs(
        nullptr, sortBytes,
        (unsigned long long*)myKeys, (unsigned long long*)myKeysAlt,
        (unsigned long long*)myVals, (unsigned long long*)myValsAlt,
        (int)N, 0, MAX_END_BIT), outError);

    myCubTempBytes = std::max(scanBytes, sortBytes);
    PS_CUDA_RETURN(cudaMalloc(&myCubTemp, myCubTempBytes), outError);

    myCapacity   = N;
    mySkeyBytes  = skeyBytes;
    myValBytes   = valBytes;
    myAllocatedBytes = N * (int64_t)(skeyBytes + 1 + 4 + 8 + 8 + valBytes + valBytes)
                     + myLineCapacity * (int64_t)sizeof(uint32_t)
                     + (int64_t)myCubTempBytes;
    return cudaSuccess;
}

struct Bufs
{
    void*     skey;
    uint8_t*  flags;
    uint32_t* scan;
    uint32_t* lineBound;
    void*     keys;
    void*     keysAlt;
    void*     vals;
    void*     valsAlt;
    void*     cubTemp;
    size_t    cubTempBytes;
};

template <typename PX, typename SK, typename K, bool HAS_RUN>
static cudaError_t
runPipeline(cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
            const Bufs& b, int grid, int BS, int fieldBits, int endBit,
            int shiftRun, int shiftLine, const uint32_t* lineBound,
            const uint32_t* scanForKeys, cudaStream_t stream, const char** outError)
{
    using PayloadT = typename PayloadFor<PX>::type;
    const int W_ = p.width, H_ = p.height, N = W_ * H_;
    const float amount = p.amount;
    const int L = (p.axis == Axis::Horizontal) ? W_ : H_;
    const float posScale = (L > 1) ? ((float)KEY_QUANT_MAX / (float)(L - 1)) : 0.0f;

    buildKeysKernel<SK, K, HAS_RUN><<<grid, BS, 0, stream>>>(
        (const SK*)b.skey, scanForKeys, W_, H_, p.axis, p.order, p.mode, amount,
        posScale, fieldBits, shiftRun, shiftLine, lineBound, (K*)b.keys);
    PS_CUDA_CHECK_LAUNCH(outError);

    size_t tempBytes = b.cubTempBytes;
    PS_CUDA_RETURN(cub::DeviceRadixSort::SortPairs(
        b.cubTemp, tempBytes,
        (K*)b.keys, (K*)b.keysAlt, (PayloadT*)b.vals, (PayloadT*)b.valsAlt,
        N, 0, endBit, stream), outError);

    gatherKernel<PX><<<grid, BS, 0, stream>>>(
        (const PayloadT*)b.valsAlt, inSurf, outSurf, W_, H_, p.axis);
    PS_CUDA_CHECK_LAUNCH(outError);
    return cudaSuccess;
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX, typename SK>
static cudaError_t
runTyped(cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
         const Bufs& b, int grid, int BS, int fieldBits, cudaStream_t stream,
         const char** outError)
{
    using PayloadT = typename PayloadFor<PX>::type;
    const int W_ = p.width, H_ = p.height, N = W_ * H_;
    const int L = (p.axis == Axis::Horizontal) ? W_ : H_;
    const int M = (p.axis == Axis::Horizontal) ? H_ : W_;
    const float amount = p.amount;

    const uint32_t revealThresh = (uint32_t)(amount * (float)KEY_QUANT_MAX);
    const uint32_t edgeThresh   = (uint32_t)(amount * (float)KEY_QUANT_MAX);

    float pBreak = (1.0f - amount) * powf((float)(L > 1 ? L : 2), -amount);
    if (pBreak < 0.0f) pBreak = 0.0f;
    const uint32_t breakProbU32 = (uint32_t)(pBreak * 4294967295.0);
    const uint32_t seedU32 = hashU32((uint32_t)(p.seed * 1000.0f + 0.5f));

    const bool depthActive  = (p.depthTex.tex != 0 && p.depthCompare != DepthCompare::Off);
    const bool maskActive   = (p.maskTex.tex  != 0);
    const bool regionActive = depthActive || maskActive;

    const bool modeBreaksRuns =
           p.mode == Mode::RevealDark || p.mode == Mode::RevealBright
        || p.mode == Mode::Random     || p.mode == Mode::Edges;

    const bool analyticBlockStart =
        maskActive && !p.confine && !depthActive && !modeBreaksRuns;

    const bool needScan = modeBreaksRuns || (regionActive && !analyticBlockStart);

    ingestKernel<PREC, SEM, PX, SK><<<grid, BS, 0, stream>>>(
        inSurf, W_, H_, p.axis,
        storedIndex(p.sortKey, p.fmt.sem), fieldBits,
        p.sortKey, p.mode, revealThresh,
        p.depthTex, p.depthCompare, p.depthChannel,
        p.depthValue, p.depthTol, p.depthMin, p.depthMax,
        p.maskTex, p.maskThreshold,
        p.driverTex, p.driverMix,
        (PayloadT*)b.vals, (SK*)b.skey, b.flags);
    PS_CUDA_CHECK_LAUNCH(outError);

    const uint32_t* boundForScan = nullptr;
    if (maskActive && !p.confine)
    {
        lineBoundKernel<<<M, 256, 0, stream>>>(
            b.flags, L, M, p.order == Order::Ascending, b.lineBound);
        PS_CUDA_CHECK_LAUNCH(outError);
        boundForScan = b.lineBound;
    }

    const uint32_t* scanForKeys = nullptr;
    if (needScan)
    {
        buildScanKernel<SK><<<grid, BS, 0, stream>>>(
            b.flags, (const SK*)b.skey, W_, H_, p.axis, p.mode, seedU32,
            breakProbU32, edgeThresh, boundForScan,
            p.order == Order::Ascending, b.scan);
        PS_CUDA_CHECK_LAUNCH(outError);

        size_t tempBytes = b.cubTempBytes;
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            b.cubTemp, tempBytes,
            b.scan, b.scan, RunStartOp(), N, stream), outError);

        scanForKeys = b.scan;
    }

    const bool hasRun = needScan || analyticBlockStart;

    const int shiftRun  = SHIFT_KEY + fieldBits;
    const int shiftLine = hasRun ? (shiftRun + bitsFor(L)) : shiftRun;
    const int endBit    = shiftLine + bitsFor(M);
    const uint32_t* boundAnalytic = analyticBlockStart ? b.lineBound : nullptr;

    if (endBit <= 32)
    {
        if (hasRun)
            return runPipeline<PX, SK, uint32_t, true>(inSurf, outSurf, p, b, grid, BS,
                fieldBits, endBit, shiftRun, shiftLine, boundAnalytic, scanForKeys, stream, outError);
        return runPipeline<PX, SK, uint32_t, false>(inSurf, outSurf, p, b, grid, BS,
            fieldBits, endBit, shiftRun, shiftLine, boundAnalytic, scanForKeys, stream, outError);
    }
    if (hasRun)
        return runPipeline<PX, SK, unsigned long long, true>(inSurf, outSurf, p, b, grid, BS,
            fieldBits, endBit, shiftRun, shiftLine, boundAnalytic, scanForKeys, stream, outError);
    return runPipeline<PX, SK, unsigned long long, false>(inSurf, outSurf, p, b, grid, BS,
        fieldBits, endBit, shiftRun, shiftLine, boundAnalytic, scanForKeys, stream, outError);
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
static cudaError_t
runWord(cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
        const Bufs& b, int grid, int BS, int fieldBits, cudaStream_t stream,
        const char** outError)
{
    if (fieldBits <= 16)
        return runTyped<PREC, SEM, PX, uint16_t>(inSurf, outSurf, p, b, grid, BS, fieldBits,
                                                 stream, outError);
    return runTyped<PREC, SEM, PX, uint32_t>(inSurf, outSurf, p, b, grid, BS, fieldBits,
                                             stream, outError);
}

cudaError_t PixelSorter::process(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf,
    const Params& p, cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;

    const int W = p.width, H = p.height;
    const int N = W * H;
    const int px = p.fmt.bytes;

    if (px != 1 && px != 2 && px != 4 && px != 8 && px != 16)
    {
        if (outError) *outError = "Unsupported pixel format on the input.";
        return cudaErrorInvalidValue;
    }

    if (!inSurf || p.bypass)
    {
        dim3 bl(16, 16, 1);
        dim3 g(divUp(W, bl.x), divUp(H, bl.y), 1);
        const bool clear = !inSurf;
        switch (px)
        {
            case 1:  if (clear) clearKernel<uint8_t> <<<g, bl, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint8_t> <<<g, bl, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 2:  if (clear) clearKernel<uint16_t><<<g, bl, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint16_t><<<g, bl, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 4:  if (clear) clearKernel<uint32_t><<<g, bl, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint32_t><<<g, bl, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 8:  if (clear) clearKernel<uint64_t><<<g, bl, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint64_t><<<g, bl, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            default: if (clear) clearKernel<pixio::Word16B><<<g, bl, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<pixio::Word16B><<<g, bl, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
        }

        PS_CUDA_CHECK_LAUNCH(outError);
        return cudaSuccess;
    }

    const int fieldBits =
        fieldBitsFor(p.fmt, p.sortKey, p.mode, p.driverTex.tex != 0);
    const int skeyBytes = (fieldBits <= 16) ? 2 : 4;
    const int valBytes  = (px <= 8) ? px : (int)sizeof(uint32_t);

    PS_CUDA_RETURN(ensureCapacity(W, H, skeyBytes, valBytes, outError), outError);

    const int BS = 256;

    const int grid = std::min(divUp(N, BS), 65535 * 4);

    const Bufs b = { mySortKey, myFlags, myScan, myLineFirst,
                     myKeys, myKeysAlt, myVals, myValsAlt,
                     myCubTemp, myCubTempBytes };

    #define PS_SORT_RUN(PREC, SEM, WORD)                                                 \
        return runWord<PREC, SEM, WORD>(inSurf, outSurf, p, b, grid, BS, fieldBits,       \
                                        stream, outError);
    PIXIO_DISPATCH_FORMAT(p.fmt, PS_SORT_RUN)
    #undef PS_SORT_RUN

    if (outError) *outError = "Unsupported pixel format on the input.";
    return cudaErrorInvalidValue;
}

}
