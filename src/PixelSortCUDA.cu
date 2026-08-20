// Pixel Sort — CUDA implementation
// validated: CUDA 13.3.33, CUB 3.3 (CCCL)
//
// whole-frame composite-key radix sort == per-scanline sort within masked runs
// line-order index k: line = k/L, pos = k%L, L = line length, N = W*H
// same k<->(x,y) map for ingest and scatter, so they are symmetric
// per frame: ingest -> buildScan -> InclusiveScan -> buildKeys -> SortPairs -> gather

#include "PixelSortCUDA.h"
#include "CudaCheck.h"

#include "device_launch_parameters.h"

// CUB / CCCL. In CUDA 13 the include root is <toolkit>/include/cccl (set by CMake).
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>

namespace pixelsort {

// --------------------------- composite key layout ---------------------------
// uint64 key, most-significant field first so a single ascending sort yields the
// final layout. Each line has exactly L pixels, so sorting by lineIndex groups
// lines contiguously; within a line, runStart orders the disjoint blocks (each
// sortable run or pinned non-sortable singleton starts at a unique position), and
// sortField orders pixels inside a run, with posInLine as a stable tie-break.
//
//   [ lineIndex ][ blockStart ][ sortField : 16 ]
//
// The line and run fields are only as wide as the CURRENT frame needs — bitsFor(M) and
// bitsFor(L) — so there is no fixed dimension ceiling. A uint64 leaves 48 bits for the two of
// them, i.e. 24 bits per axis, which no GPU texture comes close to. See supportedResolution().
//
// There is NO explicit tie-break field: CUB DeviceRadixSort::SortPairs is stable, so
// pixels with equal keys keep their input-array order. We fill the arrays in line
// order (index k = line*L + pos increasing with pos within a line), so equal keys
// stay in ascending position — exactly what an explicit tie-break would give, but
// for free. This trims the key from 55 to 42 bits => one fewer 8-bit radix pass.
//
// 16 bits => 65536 quantization levels for the sort field.
// blockStart < L and lineIndex < M, so 1080p needs 11 bits each where 8K would need 13.
// Radix sort cost is proportional to the number of 8-bit digit passes over
// end_bit, so trimming the key trims the dominant stage of the pipeline — measured on an
// RTX 5060: 1080p 42 bits 1.03 ms -> 38 bits 0.84 ms, 4K 42 bits 4.57 ms -> 40 bits 3.68 ms.
// Field ORDER is unchanged (line, then run, then key) so the sort result is identical.
//
// NARROW KEY. When no aux input gates the frame and the Sort Mode breaks no runs (Full and
// Melt), every blockStart is 0 and the run field carries nothing. It is dropped outright,
// leaving [ lineIndex ][ sortField ] — at most 29 bits, so the key becomes a uint32 sorted
// by buildKeys32Kernel. Half the key bandwidth and one fewer digit pass on the path V1 also
// took. Dropping a constant field cannot reorder anything, so the output is bit-identical.
//
// A segmented sort (one segment per scanline, dropping lineIndex too) was measured and
// rejected: cub::DeviceSegmentedRadixSort is far slower at the sizes that matter --
// 1080p +73%, 1440p +51%, only ahead at 4K (-3%) and 4096x4096 (-13%).
static constexpr int BITS_KEY = 16; static constexpr int SHIFT_KEY = 0;
static constexpr uint32_t KEY_QUANT_MAX = (1u << BITS_KEY) - 1u; // 65535

// CUB temp storage is sized for the WIDEST key of each width, never for the frame in hand.
// ensureCapacity() reuses its buffers whenever the pixel count has not grown, and two frames
// with the same pixel count can still want different key widths (4096x4096 needs 40 bits,
// 16777216x1 needs 41), so sizing to the current frame would leave the temp too small after a
// reshape. The whole-width query costs a little memory and removes the failure mode.
static constexpr int MAX_END_BIT    = 64;

// Bits needed to hold values 0..n-1.
static inline int bitsFor(int n)
{
    int b = 1;
    while ((1 << b) < n) ++b;
    return b;
}

// Runtime field layout for one frame.

// ------------------------------ scan element --------------------------------
// Run-start scan, packed into one uint32 (4 bytes, half the memory traffic of a
// struct): low 31 bits = posInLine of the most recent reset; bit 31 = reset flag.
static constexpr uint32_t SCAN_FLAG = 0x80000000u;
static __host__ __device__ __forceinline__ uint32_t scanPack(uint32_t pos, bool reset)
{
    return (reset ? SCAN_FLAG : 0u) | (pos & 0x7fffffffu);
}

// Associative (not commutative) combine: the rightmost reset in a range wins its
// value; the range is a reset-range if either side contains a reset. Because every
// line's first pixel is a reset, runs never carry across line boundaries.
struct RunStartOp
{
    __host__ __device__ __forceinline__
    uint32_t operator()(uint32_t a, uint32_t b) const
    {
        uint32_t value = (b & SCAN_FLAG) ? (b & 0x7fffffffu) : (a & 0x7fffffffu);
        return ((a | b) & SCAN_FLAG) | value;
    }
};

// ------------------------------ small helpers -------------------------------
static __host__ __device__ __forceinline__ int divUp(int a, int b)
{
    return (a + b - 1) / b;
}

// Map a line-order index k (or sorted rank r) to a pixel coordinate. Identical
// for ingest (k) and scatter (r) — that symmetry is what makes the gather correct.
static __device__ __forceinline__ void lineOrderToXY(
    int k, int width, int height, Axis axis, int& x, int& y)
{
    if (axis == Axis::Horizontal)
    {
        // L = width: line = row, pos = column
        y = k / width;
        x = k - y * width;
    }
    else
    {
        // L = height: line = column, pos = row
        x = k / height;
        y = k - x * height;
    }
}


// Scalar in [0,1] for the selected channel. Hue is normalized to [0,1).
static __device__ __forceinline__ float channelValue(float4 c, Channel chan)
{
    switch (chan)
    {
        case Channel::Red:        return c.x;
        case Channel::Green:      return c.y;
        case Channel::Blue:       return c.z;
        case Channel::Alpha:      return c.w;
        // Rec.709 luminance, with the multiply-add sequence PINNED.
        //
        // Written as a plain "0.2126f*r + 0.7152f*g + 0.0722f*b" the compiler is free to fuse
        // the multiplies and adds differently depending on which kernel inlined this, and it
        // does: the same colour then quantises to a key one step apart in two different call
        // sites. Two pixels whose luminance differs by less than 1/65535 swap places, and the
        // node's output stops being a function of its input alone. Spelling the operations out
        // fixes the result for good, and this exact form was verified to reproduce the v2.x
        // arithmetic over all 16777216 eight-bit colours, so no output moves.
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

// Integer hash, bit-identical on host and device (used by Random intervals and the
// per-line phase of Waves so the CPU reference can reproduce them exactly).
static __host__ __device__ __forceinline__ uint32_t hashU32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
static __host__ __device__ __forceinline__ uint32_t hash2(uint32_t a, uint32_t b)
{
    return hashU32((a * 0x9e3779b9U) ^ hashU32(b + 0x165667b1U));
}

// --------------------------------- kernels ----------------------------------

// Per-pixel flag bits produced by ingest.
//
// Depth and mask are kept apart because they do not behave alike. Depth ALWAYS confines: a
// pixel outside the depth slice is pinned where it is and no run may cross it, whatever the
// Confine toggle (which lives on the Mask page) says. Mask is the one Confine governs.
static constexpr uint8_t FLAG_ELIGIBLE = 1u;  // passes the Sort Mode's own gate
static constexpr uint8_t FLAG_DEPTH    = 2u;  // passes the depth comparison (1 when unwired)
static constexpr uint8_t FLAG_MASK     = 4u;  // passes the mask threshold  (1 when unwired)

// Depth test against the aux depth texture. No texture / Off => everything passes.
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

// 1. Read every pixel into linear line-order memory, quantize its sort key, and
//    compute eligibility (the Sort Mode's own gate) plus region membership
//    (depth comparison AND mask threshold).
// ------------------------------------------------------------------------------------
// How wide the ordering field has to be.
//
// The field only has to distinguish values the FORMAT can distinguish. A stored 8-bit channel
// has 256 of them, so 8 bits is exact and the remaining 8 bits of the old fixed-width field
// were paying for a radix pass that sorted nothing. Measured at 4K: dropping the key from 28
// to 24 bits removes a pass worth 23% of the sort, and in the wide path it also lets a
// 64-bit key collapse to 32 bits, which is worth 47%.
//
// Exactness, case by case:
//   stored channel, 8-bit   kq16 == 257*byte, so kq16 >> 8 == byte. A monotonic bijection of
//                           the same data: identical order, identical ties, identical output.
//   stored channel, 16-bit  the stored integer already IS the order.
//   stored channel, float   the IEEE pattern is monotonic within a sign, so orderedF16/F32
//                           sorts exactly as the value does -- including negatives and values
//                           above 1, which the old clamp-and-quantise field flattened.
//   computed (Luminance,    a float of the channel formula. On 8-bit input it keeps v1's
//   Hue, Saturation, Value) 16-bit quantisation exactly; on wider input it takes the full
//                           32-bit float so no precision is thrown away.
//   Melt                    blends position with the key, so it always works in the 16-bit
//                           quantised space -- on every format, which is also what makes an
//                           8-bit Melt frame bit-identical to v1.
// ------------------------------------------------------------------------------------

// Index of a channel as this format stores it, or -1 when the format does not carry it.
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
            return -1;   // Luminance / Hue / Saturation / Value are computed, never stored
    }
}

static inline int
fieldBitsFor(const pixio::Format& f, Channel chan, Mode mode)
{
    if (mode == Mode::Melt) return BITS_KEY;                  // blended in quantised space
    if (f.prec == pixio::Prec::U8)
        return (storedIndex(chan, f.sem) >= 0) ? 8 : BITS_KEY;
    return (storedIndex(chan, f.sem) >= 0) ? pixio::exactChanBits(f.prec) : 32;
}

// Largest value the field can hold; used to reverse the order for Descending.
static __host__ __device__ __forceinline__ uint32_t
fieldMask(int fieldBits)
{
    return (fieldBits >= 32) ? 0xffffffffu : ((1u << fieldBits) - 1u);
}

// The ordering field for one pixel. kq16 is the 16-bit quantised value, which is also what
// eligibility and Melt use.
template <pixio::Prec PREC, typename PX>
static __device__ __forceinline__ uint32_t
orderField(PX w, Channel chan, int storedIdx, Mode mode,
           int fieldBits, float4 rgba, uint32_t kq16)
{
    if (mode == Mode::Melt) return kq16;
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

// The sort payload is the pixel itself while it fits in 8 bytes, so the gather is a coalesced
// copy. A 16-byte pixel would cost four times as much to move through every radix pass, so it
// carries a 4-byte index instead and the gather fetches the colour.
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
        if constexpr (sizeof(PX) <= 8) vals[k] = w;                 // the pixel rides along
        else                           vals[k] = (PayloadT)k;       // too wide: carry the index

        float4 rgba = pixio::decode<PREC, SEM, PX>(w);

        // Eligibility is a coverage cutoff, quantised to 16 bits on every format so Reveal
        // means the same thing everywhere -- and so an 8-bit frame matches v1 exactly.
        float sv = fminf(fmaxf(channelValue(rgba, sortKey), 0.0f), 1.0f);
        uint32_t kq = (uint32_t)(sv * (float)KEY_QUANT_MAX + 0.5f);
        skey[k] = (SK)orderField<PREC, PX>(w, sortKey, storedIdx, mode, fieldBits, rgba, kq);

        // Eligibility: everything sorts, except Reveal modes gate by the sort-key cutoff.
        // Non-eligible pixels stay visible and pinned to their position.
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

// 1b. Bleeding mask only: first position per line where both gates are open. The sortable run then spans
//     [firstRegionPos, end of line), so region content sorts outward past the region's
//     edge instead of being trapped inside it. Lines with no region pixel get L, which
//     no position satisfies, leaving those lines untouched.
__global__ void lineFirstRegionKernel(
    const uint8_t* __restrict__ flags, int L, int M, uint32_t* __restrict__ lineFirst)
{
    int line = blockIdx.x;
    if (line >= M) return;

    __shared__ uint32_t sFirst;
    if (threadIdx.x == 0) sFirst = 0xffffffffu;
    __syncthreads();

    uint32_t local = 0xffffffffu;
    const uint8_t both = (uint8_t)(FLAG_DEPTH | FLAG_MASK);
    for (int pos = threadIdx.x; pos < L; pos += blockDim.x)
    {
        if ((flags[(size_t)line * L + pos] & both) == both) { local = (uint32_t)pos; break; }
    }
    atomicMin(&sFirst, local);
    __syncthreads();

    if (threadIdx.x == 0)
        lineFirst[line] = (sFirst == 0xffffffffu) ? (uint32_t)L : sFirst;
}

// Effective sortability.
//   Depth is absolute: fail it and the pixel is pinned, so a run can never cross the edge of
//   the depth slice. Confine has no say here — that is what makes depth always behave as if
//   it were confined.
//   Mask is what Confine governs. lineFirst == nullptr means confined (or no mask at all):
//   the pixel must sit inside the mask itself. Otherwise the run opens at the line's first
//   in-mask pixel and stays open to the end of the line, so the effect bleeds outward.
static __device__ __forceinline__ bool effectiveSortable(
    uint8_t f, int pos, int line, const uint32_t* __restrict__ lineFirst)
{
    if (!(f & FLAG_ELIGIBLE)) return false;
    if (!(f & FLAG_DEPTH))    return false;
    if (lineFirst == nullptr) return (f & FLAG_MASK) != 0u;
    return (uint32_t)pos >= lineFirst[line];
}

// 2. Emit ScanElem per k. A "reset" starts a new interval; the inclusive scan then
//    propagates each interval's start position (blockStart). Resets happen at line
//    starts, at sortable/non-sortable boundaries (so non-sortable pixels stay pinned
//    as singletons and runs never cross), and — inside a sortable run — wherever the
//    selected Mode introduces an interval break.
template <typename S>
__global__ void buildScanKernel(
    const uint8_t* __restrict__ flags, const S* __restrict__ skey,
    int width, int height, Axis axis, Mode mode, uint32_t seedU32,
    uint32_t breakProbU32, uint32_t edgeThresh,
    const uint32_t* __restrict__ lineFirst, uint32_t* __restrict__ scan)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int line = k / L;
        int pos  = k - line * L;
        bool thisSortable = effectiveSortable(flags[k], pos, line, lineFirst);
        bool prevSortable = (pos > 0) && effectiveSortable(flags[k - 1], pos - 1, line, lineFirst);
        bool reset = (pos == 0) || !thisSortable || !prevSortable;

        if (!reset)  // strictly inside a sortable run: apply the mode's interval break
        {
            bool brk = false;
            switch (mode)
            {
                case Mode::Random:
                    // Each candidate position has a fixed random rank; a break occurs
                    // when rank < breakProb. breakProb only decreases as Amount rises,
                    // so intervals merge monotonically (no reshuffle / jitter). seedU32
                    // shifts the whole random pattern.
                    brk = hash2((uint32_t)line * 0x9e3779b9u + seedU32, (uint32_t)pos) < breakProbU32;
                    break;
                case Mode::Edges:
                {
                    uint32_t a = skey[k], b = skey[k - 1];
                    uint32_t ad = (a > b) ? (a - b) : (b - a);
                    brk = (ad > edgeThresh);
                    break;
                }
                default: break; // Full, Reveal*, Melt -> no intra-run breaks
            }
            reset = brk;
        }

        scan[k] = scanPack((uint32_t)pos, reset);
    }
}

// 4. Build the composite key. blockStart (the interval start) comes from the scanned
//    value, or is 0 for every pixel when no interval breaks are possible (in which
//    case the whole line is one run and 'scan' is not computed — scan == nullptr).
//    The payload (packed color) is already in 'vals' from ingest and is left untouched.
// K is uint32_t when the composite key fits 32 bits and unsigned long long otherwise;
// HAS_RUN is false when every blockStart is 0, which drops the run field entirely.
template <typename S, typename K, bool HAS_RUN>
__global__ void buildKeysKernel(
    const S* __restrict__ skey, const uint32_t* __restrict__ scan,
    int width, int height, Axis axis, Order order, Mode mode, float amount,
    float posScale, int fieldBits, int shiftRun, int shiftLine,
    const uint32_t* __restrict__ lineFirstAnalytic, K* __restrict__ keys)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int line = k / L;
        int pos  = k - line * L;

        // blockStart normally comes from the run-start scan. In bleed mode with a region
        // and a Sort Mode that adds no interval breaks of its own (Full / Melt), the run
        // structure is fully known without scanning: every pixel from the line's first
        // in-mask pixel onward belongs to one run that starts there, and everything
        // before it is a pinned singleton. Deriving it here lets process() skip both the
        // buildScan pass and the CUB scan — the work V1 never had to do.
        // Reversing within the field's own range reverses the order: for a stored 8-bit
        // channel that is 255 - byte, which is exactly (65535 - 257*byte) >> 8.
        uint32_t sf = skey[k];
        if (order == Order::Descending) sf = fieldMask(fieldBits) - sf;

        // Within-interval ordering field. Melt interpolates between original position
        // (amount=0 -> identity) and the sort key (amount=1 -> sorted); all other modes
        // order purely by the key (their "amount" already shaped the intervals/eligibility).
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
            // blockStart normally comes from the run-start scan. In bleed mode with a region
            // and a Sort Mode that adds no interval breaks of its own (Full / Melt), the run
            // structure is known without scanning: every pixel from the line's first in-mask
            // pixel onward belongs to one run starting there, and everything before it is a
            // pinned singleton. Deriving it here lets process() skip both the buildScan pass
            // and the CUB scan -- work v1 never had to do either.
            uint32_t blockStart;
            if (lineFirstAnalytic)
            {
                const uint32_t lf = lineFirstAnalytic[line];
                blockStart = ((uint32_t)pos >= lf) ? lf : (uint32_t)pos;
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

// 4b. The narrow case -- every blockStart is 0, so the run field carries no information and
//     is dropped, leaving [ lineIndex ][ sortField ]. With the field sized to the format that
//     is at most 15 + 32 bits and usually far less, so the key is a uint32 rather than a
//     uint64: half the key bandwidth AND fewer digit passes. Radix sort is the node's dominant
//     stage and it moves the keys once per pass, so this is the largest win available.
//     Ordering is unchanged -- dropping a constant field cannot reorder anything -- and CUB's
//     radix sort is stable either way, so the output is bit-identical to the wide path.
//     This is buildKeysKernel<S, uint32_t, false>; there is no separate kernel any more.

// 6. Scatter.
//    Proof of mapping: keys sort ascending with lineIndex as the most-significant
//    field and every line holding exactly L pixels, so sorted ranks [line*L, line*L+L)
//    belong to 'line', in increasing within-line target position. Thus rank r lands
//    at line-order position r, i.e. coordinate lineOrderToXY(r). The payload is already
//    the moved pixel's packed color, so this is a coalesced read + a surface write.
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
            // Wide pixel: the sort moved an index, so fetch the colour now. The read is
            // scattered only within one line, which stays resident in L2.
            int sx, sy;
            lineOrderToXY((int)sortedVals[r], width, height, axis, sx, sy);
            pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, sx, sy));
        }
    }
}

// Bypass: copy input straight to output, unaffected (native TOP bypass behavior).
template <typename PX>
__global__ void passthroughKernel(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, x, y));
}

// Used when no input is connected: clear to transparent black.
template <typename PX>
__global__ void clearKernel(cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::zeroWord<PX>());
}

// ------------------------------ PixelSorter ---------------------------------

PixelSorter::~PixelSorter()
{
    freeAll();
}

// Everything sized by the pixel count. myLineFirst is sized by the LINE count instead and
// is grown separately, so it deliberately survives this.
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
    mySkeyBytes = 0;   // widths belong to the freed buffers; a stale value would skip a realloc
    myValBytes = 0;
    myAllocatedBytes = 0;
}

void PixelSorter::freeAll()
{
    freeAllPerPixel();
    cudaFree(myLineFirst); myLineFirst = nullptr;
    myLineCapacity = 0;
}

// A resolution is supported when the pixel count fits CUB's int item count and the composite
// key fits a uint64. The second is never the binding one in practice — it allows 2^24 per
// axis — so this is really just the item-count check, plus the memory pre-flight later.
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
    // 32 is the widest ordering field any format asks for (a full float channel), so this is
    // the format-independent worst case: it clears anything up to 65536 x 65536.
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
    const int64_t lines = (width > height) ? width : height;   // either axis may be the line axis

    // The per-line buffer is NOT monotonic in the pixel count: 4096x4096 and 16384x1024 hold
    // the same number of pixels but need 4096 and 16384 line entries. Grow it on its own so a
    // reshape that keeps N the same can never overrun it.
    if (lines > myLineCapacity)
    {
        cudaFree(myLineFirst);
        myLineFirst = nullptr;
        PS_CUDA_RETURN(cudaMalloc(&myLineFirst, lines * sizeof(uint32_t)), outError);
        myLineCapacity = lines;
    }

    // The payload and the ordering field are as wide as the PIXEL FORMAT needs, so switching
    // format reallocates even at the same resolution. Both only ever shrink or grow by a factor
    // of a few, and a format switch is a user action, not a per-frame event.
    if (N <= myCapacity && skeyBytes == mySkeyBytes && valBytes == myValBytes)
        return cudaSuccess;

    freeAllPerPixel();

    // NOTE: there was a cudaMemGetInfo() pre-flight here, refusing the allocation when free
    // VRAM looked short. It is gone. cudaMemGetInfo is a synchronizing, driver-wide query and
    // this runs inside TouchDesigner's beginCUDAOperations/endCUDAOperations bracket, where a
    // blocking driver call deadlocks the host against TD's external semaphores -- the same way
    // an explicit cudaStreamSynchronize did. If an allocation genuinely fails, cudaMalloc
    // below reports it through outError, which is enough.

    PS_CUDA_RETURN(cudaMalloc(&mySortKey,  N * skeyBytes),                  outError);
    PS_CUDA_RETURN(cudaMalloc(&myFlags,    N * sizeof(uint8_t)),            outError);
    PS_CUDA_RETURN(cudaMalloc(&myScan,     N * sizeof(uint32_t)),           outError);
    PS_CUDA_RETURN(cudaMalloc(&myKeys,     N * sizeof(unsigned long long)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myKeysAlt,  N * sizeof(unsigned long long)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myVals,     N * valBytes),                   outError);
    PS_CUDA_RETURN(cudaMalloc(&myValsAlt,  N * valBytes),                   outError);

    // CUB temp storage, queried at the WIDEST instantiation this node can reach: a 64-bit key
    // with a 64-bit payload over the full bit range. The requirement is monotonic in the key
    // and value widths and in the pass count, so that figure covers every narrower
    // instantiation a format might select -- and a narrower key is exactly what the format
    // sizing buys, so this is the one allocation that must not shrink with it.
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

// Everything the pipeline needs from the node, so the templated stages can be plain functions.
struct Bufs
{
    void*     skey;
    uint8_t*  flags;
    uint32_t* scan;
    uint32_t* lineFirst;
    void*     keys;
    void*     keysAlt;
    void*     vals;
    void*     valsAlt;
    void*     cubTemp;
    size_t    cubTempBytes;
};

// Stage 3 of the dispatch: the composite key type is settled, so this is the actual pipeline.
template <typename PX, typename SK, typename K, bool HAS_RUN>
static cudaError_t
runPipeline(cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
            const Bufs& b, int grid, int BS, int fieldBits, int endBit,
            int shiftRun, int shiftLine, const uint32_t* lineFirstAnalytic,
            const uint32_t* scanForKeys, cudaStream_t stream, const char** outError)
{
    using PayloadT = typename PayloadFor<PX>::type;
    const int W_ = p.width, H_ = p.height, N = W_ * H_;
    const float amount = p.amount;
    const int L = (p.axis == Axis::Horizontal) ? W_ : H_;
    const float posScale = (L > 1) ? ((float)KEY_QUANT_MAX / (float)(L - 1)) : 0.0f;

    buildKeysKernel<SK, K, HAS_RUN><<<grid, BS, 0, stream>>>(
        (const SK*)b.skey, scanForKeys, W_, H_, p.axis, p.order, p.mode, amount,
        posScale, fieldBits, shiftRun, shiftLine, lineFirstAnalytic, (K*)b.keys);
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

// Stage 2: the ordering-field storage is settled. Ingest, work out the run structure, then
// pick the narrowest composite key that still fits the frame.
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
    // Random: per-pixel break probability = (1-amount) * L^(-amount). This is 1 at amount=0
    // (break every pixel -> identity) and exactly 0 at amount=1 (no breaks -> fully sorted),
    // and decreases monotonically, so raising Amount only merges intervals.
    float pBreak = (1.0f - amount) * powf((float)(L > 1 ? L : 2), -amount);
    if (pBreak < 0.0f) pBreak = 0.0f;
    const uint32_t breakProbU32 = (uint32_t)(pBreak * 4294967295.0);
    const uint32_t seedU32 = hashU32((uint32_t)(p.seed * 1000.0f + 0.5f));

    // A depth comparison or a mask restricts which pixels take part, so the region acts exactly
    // like reveal eligibility: it breaks each line into intervals. The two are tracked apart --
    // depth always confines, only the mask answers to the Confine toggle.
    const bool depthActive  = (p.depthTex.tex != 0 && p.depthCompare != DepthCompare::Off);
    const bool maskActive   = (p.maskTex.tex  != 0);
    const bool regionActive = depthActive || maskActive;

    const bool modeBreaksRuns =
           p.mode == Mode::RevealDark || p.mode == Mode::RevealBright
        || p.mode == Mode::Random     || p.mode == Mode::Edges;

    // Bleed + a region + a mode that adds no breaks of its own => the run layout is known in
    // closed form (one run from the line's first in-mask pixel to the end, pinned singletons
    // before it), so buildKeys derives blockStart directly and both the buildScan pass and the
    // CUB scan are skipped. Depth pins the pixels it rejects, which breaks runs at arbitrary
    // places, so the closed form only holds for a bleeding mask with no depth gate in play.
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
        (PayloadT*)b.vals, (SK*)b.skey, b.flags);
    PS_CUDA_CHECK_LAUNCH(outError);

    // Bleed: open each line's run at its first region pixel (confine keeps the run inside the
    // region instead, which effectiveSortable() handles with a null lineFirst).
    const uint32_t* lineFirstForScan = nullptr;
    if (maskActive && !p.confine)
    {
        lineFirstRegionKernel<<<M, 256, 0, stream>>>(b.flags, L, M, b.lineFirst);
        PS_CUDA_CHECK_LAUNCH(outError);
        lineFirstForScan = b.lineFirst;
    }

    const uint32_t* scanForKeys = nullptr;
    if (needScan)
    {
        buildScanKernel<SK><<<grid, BS, 0, stream>>>(
            b.flags, (const SK*)b.skey, W_, H_, p.axis, p.mode, seedU32,
            breakProbU32, edgeThresh, lineFirstForScan, b.scan);
        PS_CUDA_CHECK_LAUNCH(outError);

        size_t tempBytes = b.cubTempBytes;
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            b.cubTemp, tempBytes,
            b.scan, b.scan, RunStartOp(), N, stream), outError);

        scanForKeys = b.scan;
    }

    // With no scan and no analytic derivation every blockStart is 0, so the run field carries
    // no information at all and is dropped.
    const bool hasRun = needScan || analyticBlockStart;

    const int shiftRun  = SHIFT_KEY + fieldBits;
    const int shiftLine = hasRun ? (shiftRun + bitsFor(L)) : shiftRun;
    const int endBit    = shiftLine + bitsFor(M);
    const uint32_t* lfa = analyticBlockStart ? b.lineFirst : nullptr;

    // A key that fits 32 bits halves the key bandwidth and usually removes a digit pass.
    if (endBit <= 32)
    {
        if (hasRun)
            return runPipeline<PX, SK, uint32_t, true>(inSurf, outSurf, p, b, grid, BS,
                fieldBits, endBit, shiftRun, shiftLine, lfa, scanForKeys, stream, outError);
        return runPipeline<PX, SK, uint32_t, false>(inSurf, outSurf, p, b, grid, BS,
            fieldBits, endBit, shiftRun, shiftLine, lfa, scanForKeys, stream, outError);
    }
    if (hasRun)
        return runPipeline<PX, SK, unsigned long long, true>(inSurf, outSurf, p, b, grid, BS,
            fieldBits, endBit, shiftRun, shiftLine, lfa, scanForKeys, stream, outError);
    return runPipeline<PX, SK, unsigned long long, false>(inSurf, outSurf, p, b, grid, BS,
        fieldBits, endBit, shiftRun, shiftLine, lfa, scanForKeys, stream, outError);
}

// Stage 1: the pixel word is settled by the format's byte width. The ordering field needs
// either 2 or 4 bytes of storage, which is the last thing the kernels are templated on.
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
    const int px = p.fmt.bytes;   // surface element size; also the payload width when <= 8

    // Everything below is chosen by the pixel format, so refuse anything PixelIO does not
    // describe rather than reading a texture with the wrong element size.
    if (px != 1 && px != 2 && px != 4 && px != 8 && px != 16)
    {
        if (outError) *outError = "Unsupported pixel format on the input.";
        return cudaErrorInvalidValue;
    }

    // No input: clear and bail (still a valid, defined output).
    // Bypass: pass the input through untouched, like a native TOP's Bypass flag.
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
        // (raw bit moves: the element size is all these need)
        PS_CUDA_CHECK_LAUNCH(outError);
        return cudaSuccess;
    }

    // The ordering field is as wide as this format and channel can actually distinguish, which
    // is what decides both the storage width and how many radix passes the sort will run.
    const int fieldBits = fieldBitsFor(p.fmt, p.sortKey, p.mode);
    const int skeyBytes = (fieldBits <= 16) ? 2 : 4;
    const int valBytes  = (px <= 8) ? px : (int)sizeof(uint32_t);   // wide pixels carry an index

    PS_CUDA_RETURN(ensureCapacity(W, H, skeyBytes, valBytes, outError), outError);

    const int BS = 256;
    // Cap grid to a sane size; grid-stride loops in the kernels cover the rest.
    const int grid = std::min(divUp(N, BS), 65535 * 4);

    const Bufs b = { mySortKey, myFlags, myScan, myLineFirst,
                     myKeys, myKeysAlt, myVals, myValsAlt,
                     myCubTemp, myCubTempBytes };

    // Instantiate for exactly this format, so every shift, mask and channel count inside the
    // kernels is a compile-time constant rather than a value carried in a register.
    #define PS_SORT_RUN(PREC, SEM, WORD)                                                 \
        return runWord<PREC, SEM, WORD>(inSurf, outSurf, p, b, grid, BS, fieldBits,       \
                                        stream, outError);
    PIXIO_DISPATCH_FORMAT(p.fmt, PS_SORT_RUN)
    #undef PS_SORT_RUN

    if (outError) *outError = "Unsupported pixel format on the input.";
    return cudaErrorInvalidValue;
}

} // namespace pixelsort
