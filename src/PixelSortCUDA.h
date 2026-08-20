// Pixel Sort — CUDA algorithm interface (plain C++17, no kernel syntax)
// pipeline: ingest -> run-start scan -> key build -> CUB radix sort -> gather+mix
#ifndef PIXELSORT_CUDA_H
#define PIXELSORT_CUDA_H

#include "cuda_runtime.h"
#include "AuxInput.h"
#include "PixelIO.h"
#include <cstdint>

namespace pixelsort {

// There is no fixed dimension limit. The composite key sizes every field to the frame and the
// pixel format in front of it: the sort field takes only as many bits as the format can actually
// distinguish (8 for an 8-bit channel, 16 for 16-bit, 32 for float), and the line and run fields
// take bitsFor(). Worst case is 32 + 15 + 15 = 62 bits, inside a uint64, and the common cases
// collapse to a uint32 key — which is worth a whole radix pass. What actually bounds the node is
// the total pixel count, because CUB's sort takes an int item count:
//
//   W * H <= kMaxPixels        (fits a signed 32-bit item count)
//   maxFieldBits + bitsFor(W) + bitsFor(H) <= 64   (the key must fit a uint64)
//
// Both are checked at runtime by supportedResolution(). Note that memory is the real
// practical ceiling long before either: the node needs ~31 bytes per pixel plus sort
// scratch, so ensureCapacity() pre-flights the allocation against free VRAM and reports a
// readable error rather than letting the driver thrash.
static constexpr int64_t kMaxPixels = 2147483391ll;   // INT_MAX - 256, CUB's num_items limit

// True when this resolution can be sorted. On false, *why gets a message for the node.
bool supportedResolution(int width, int height, const char** why);

// per-pixel scalar for sort key / mask; values MUST match setupParameters() menu order
enum class Channel : int32_t
{
    Luminance = 0,
    Hue       = 1,
    Saturation= 2,
    Value     = 3,
    Red       = 4,
    Green     = 5,
    Blue      = 6,
    Alpha     = 7,
};

enum class Axis : int32_t
{
    Horizontal = 0,   // line = row, length = width
    Vertical   = 1,   // line = column, length = height
};

enum class Order : int32_t
{
    Ascending  = 0,
    Descending = 1,
};

// how Amount slider [0,1] shapes result; 0 => identity, 1 => full sort
// values MUST match setupParameters() Sort Mode menu order
//   Full        : whole line is one interval (Amount ignored)
//   RevealDark  : reveal by key, darkest first (Amount = coverage)
//   RevealBright: reveal by key, brightest first
//   Random      : random-length intervals, whole line at Amount=1
//   Edges       : intervals bounded by key gradients; Amount = sensitivity
//   Melt        : blend within-run order between position and key
enum class Mode : int32_t
{
    Full         = 0,
    RevealDark   = 1,
    RevealBright = 2,
    Random       = 3,
    Edges        = 4,
    Melt         = 5,
};

// how the depth input (input 2) gates the effect; values MUST match the menu order
enum class DepthCompare : int32_t
{
    Off      = 0,
    Less     = 1,   // depth <  value
    Greater  = 2,   // depth >  value
    Equal    = 3,   // |depth - value| <= tolerance
    Range    = 4,   // rangeMin <= depth <= rangeMax
};

// per-frame params, gathered host-side before CUDA work
struct Params
{
    int32_t  width  = 0;
    int32_t  height = 0;

    Axis     axis            = Axis::Horizontal;
    Order    order           = Order::Ascending;
    Channel  sortKey         = Channel::Luminance;
    Mode     mode            = Mode::Full;

    // drives selected Mode; 0 => identity, 1 => full sort
    float    amount          = 1.0f;

    // Random mode seed; animate for evolving randomness
    float    seed            = 0.0f;

    // --- region gating: depth (input 2) and mask (input 3) ---
    // Both optional, and they are NOT interchangeable. A pixel takes part in the effect only
    // where both gates are open, but they differ in what happens outside: the depth gate
    // always confines, while the mask gate answers to 'confine' below. Unconnected inputs
    // pass everything, so the node is unchanged from v1 when nothing is wired in.
    DepthCompare depthCompare = DepthCompare::Off;
    Channel      depthChannel = Channel::Red;   // depth maps usually carry depth in R
    float        depthValue   = 0.5f;           // Less / Greater / Equal
    float        depthTol     = 0.05f;          // Equal
    float        depthMin     = 0.25f;          // Range
    float        depthMax     = 0.75f;          // Range
    float        maskThreshold = 0.5f;

    // Governs the MASK gate only; the depth gate always confines.
    // true (default): the effect is clipped to the mask; pixels never leave their span and
    //   everything outside is untouched.
    // false: the effect escapes the mask — each line sorts from its first in-mask pixel to
    //   the end of the line, so masked content bleeds outward.
    bool         confine      = true;

    auxtex::AuxTex depthTex;   // surf == 0 => not connected
    auxtex::AuxTex maskTex;

    // The input's pixel format. It decides how a channel decodes, how many bits an EXACT sort
    // key needs, and how many bytes the sort has to move -- the pixel itself rides along as the
    // sort payload, so a 1-byte Mono8 frame moves a quarter of what an RGBA8 frame does. Set
    // from OP_TextureDesc::pixelFormat by the caller; the output uses the same format.
    pixio::Format fmt;

    // copy input to output; our own bypass since the API hides the native flag
    bool     bypass          = false;
};

// owns device buffers + CUB temp; one per node, realloc only when pixel count grows
class PixelSorter
{
public:
    PixelSorter() = default;
    ~PixelSorter();

    PixelSorter(const PixelSorter&) = delete;
    PixelSorter& operator=(const PixelSorter&) = delete;

    // runs pipeline on 'stream'; inSurf==0 clears to transparent black
    // *outError set on failure, valid until next process()
    // call between begin/endCUDAOperations(); does NOT sync the stream
    cudaError_t process(cudaSurfaceObject_t inSurf,
                        cudaSurfaceObject_t outSurf,
                        const Params& p,
                        cudaStream_t stream,
                        const char** outError);

    // Device memory currently held by this node's buffers, for the Info CHOP.
    int64_t     allocatedBytes() const { return myAllocatedBytes; }

private:
    cudaError_t ensureCapacity(int width, int height, int skeyBytes, int valBytes,
                               const char** outError);
    void        freeAllPerPixel();   // buffers sized by pixel count
    void        freeAll();           // those plus the per-line buffer

    // allocated capacity in pixels; 0 => nothing allocated
    int64_t                 myCapacity = 0;
    // total device bytes held by the buffers below (reported on the Info CHOP)
    int64_t                 myAllocatedBytes = 0;

    // Per-pixel line-order scratch. The payload is the pixel itself whenever it fits in 8
    // bytes, so the gather is a coalesced copy; a 16-byte pixel (RGBA32Float) carries a 4-byte
    // index instead and the gather fetches the colour, which moves far less through the sort.
    // Both of these are sized in BYTES because their element width depends on the format:
    // mySortKey is 2 bytes for an 8-bit input and 4 for a float one.
    void*                   mySortKey    = nullptr;   // [N] ordering field
    int32_t                 mySkeyBytes  = 0;
    uint8_t*                myFlags      = nullptr;   // [N] bit0 eligible, bit1 depth, bit2 mask
    uint32_t*               myScan       = nullptr;   // [N] packed (pos|reset)
    // [lines] first in-mask position per line (bleeding mask); one entry per line, so it is
    // sized to max(W,H) rather than to a fixed ceiling — 4 bytes a line, trivial either way.
    uint32_t*               myLineFirst  = nullptr;
    int64_t                 myLineCapacity = 0;

    unsigned long long*     myKeys       = nullptr;   // [N] composite keys (in)
    unsigned long long*     myKeysAlt    = nullptr;   // [N] (out)
    void*                   myVals       = nullptr;   // [N] payload: the pixel, or an index
    void*                   myValsAlt    = nullptr;   // [N] (out)
    int32_t                 myValBytes   = 0;         // payload width for the allocated buffers

    void*                   myCubTemp    = nullptr;   // shared scan/sort temp
    size_t                  myCubTempBytes = 0;
};

} // namespace pixelsort

#endif // PIXELSORT_CUDA_H
