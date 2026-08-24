#ifndef PIXELSORT_CUDA_H
#define PIXELSORT_CUDA_H

#include "cuda_runtime.h"
#include "AuxInput.h"
#include "PixelIO.h"
#include "Composite.h"
#include <cstdint>

namespace pixelsort {

static constexpr int64_t kMaxPixels = 2147483391ll;

bool supportedResolution(int width, int height, const char** why);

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
    Horizontal = 0,
    Vertical   = 1,
};

enum class Order : int32_t
{
    Ascending  = 0,
    Descending = 1,
};

enum class Mode : int32_t
{
    Full         = 0,
    RevealDark   = 1,
    RevealBright = 2,
    Random       = 3,
    Edges        = 4,
    Melt         = 5,
};

enum class DepthCompare : int32_t
{
    Off      = 0,
    Less     = 1,
    Greater  = 2,
    Equal    = 3,
    Range    = 4,
};

struct Params
{
    int32_t  width  = 0;
    int32_t  height = 0;

    Axis     axis            = Axis::Horizontal;
    Order    order           = Order::Ascending;
    Channel  sortKey         = Channel::Luminance;
    Mode     mode            = Mode::Full;

    float    amount          = 1.0f;

    float    seed            = 0.0f;

    DepthCompare depthCompare = DepthCompare::Off;
    Channel      depthChannel = Channel::Red;
    float        depthValue   = 0.5f;
    float        depthTol     = 0.05f;
    float        depthMin     = 0.25f;
    float        depthMax     = 0.75f;
    float        maskThreshold = 0.5f;

    bool         confine      = true;

    auxtex::AuxTex depthTex;
    auxtex::AuxTex maskTex;

    pixio::Format fmt;

    bool     bypass          = false;

    comp::Op compositeOp    = comp::Op::Off;
    float    compositeMix   = 1.0f;
};

class PixelSorter
{
public:
    PixelSorter() = default;
    ~PixelSorter();

    PixelSorter(const PixelSorter&) = delete;
    PixelSorter& operator=(const PixelSorter&) = delete;

    cudaError_t process(cudaSurfaceObject_t inSurf,
                        cudaSurfaceObject_t outSurf,
                        const Params& p,
                        cudaStream_t stream,
                        const char** outError);

    int64_t     allocatedBytes() const { return myAllocatedBytes; }

private:
    cudaError_t ensureCapacity(int width, int height, int skeyBytes, int valBytes,
                               const char** outError);
    void        freeAllPerPixel();
    void        freeAll();

    int64_t                 myCapacity = 0;

    int64_t                 myAllocatedBytes = 0;

    void*                   mySortKey    = nullptr;
    int32_t                 mySkeyBytes  = 0;
    uint8_t*                myFlags      = nullptr;
    uint32_t*               myScan       = nullptr;

    uint32_t*               myLineFirst  = nullptr;
    int64_t                 myLineCapacity = 0;

    unsigned long long*     myKeys       = nullptr;
    unsigned long long*     myKeysAlt    = nullptr;
    void*                   myVals       = nullptr;
    void*                   myValsAlt    = nullptr;
    int32_t                 myValBytes   = 0;

    void*                   myCubTemp    = nullptr;
    size_t                  myCubTempBytes = 0;
};

}

#endif
