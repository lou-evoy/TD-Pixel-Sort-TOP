#include "PixelSortTOP.h"

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cmath>

static const char* kVersion = "2.0.0";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;

    info->customOPInfo.opType->setString("Pixelsort");
    info->customOPInfo.opLabel->setString("Pixel Sort");
    info->customOPInfo.opIcon->setString("PXS");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    // One wired input; the aux textures are TOP-reference parameters (see AuxSource.h).

    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;

    info->customOPInfo.majorVersion = 2;
    info->customOPInfo.minorVersion = 0;
}

DLLEXPORT TOP_CPlusPlusBase*
CreateTOPInstance(const OP_NodeInfo* info, TOP_Context* context)
{
    return new PixelSortTOP(info, context);
}

DLLEXPORT void
DestroyTOPInstance(TOP_CPlusPlusBase* instance, TOP_Context* context)
{
    delete (PixelSortTOP*)instance;
}

}

static void
setupCudaSurface(cudaSurfaceObject_t* surface, cudaArray_t array)
{
    if (*surface)
    {
        cudaDestroySurfaceObject(*surface);
        *surface = 0;
    }
    cudaResourceDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    cudaCreateSurfaceObject(surface, &desc);
}

PixelSortTOP::PixelSortTOP(const OP_NodeInfo* info, TOP_Context* context) :
    myNodeInfo(info), myContext(context), myStream(0),
    myInputSurface(0), myOutputSurface(0), myError(nullptr)
{
    cudaStreamCreate(&myStream);
}

PixelSortTOP::~PixelSortTOP()
{
    if (myInputSurface)  cudaDestroySurfaceObject(myInputSurface);
    if (myOutputSurface) cudaDestroySurfaceObject(myOutputSurface);
    if (myStream)        cudaStreamDestroy(myStream);

}

void
PixelSortTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs*, void*)
{

    ginfo->cookEveryFrame = false;
    ginfo->cookEveryFrameIfAsked = false;
    // Never call enablePar(): it deadlocks TouchDesigner when a full parameter reset is undone.

}

void
PixelSortTOP::getInfoPopupString(OP_String* info, void*)
{
    char buf[192];
    snprintf(buf, sizeof(buf),
             "Pixel Sort v%s\n"
             "Input 1: image. Depth and mask are set by the Depth TOP / Mask TOP parameters.",
             kVersion);
    info->setString(buf);
}

void
PixelSortTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void*)
{
    myError = nullptr;

    if (inputs->getNumInputs() < 1)
    {
        myError = "Connect a TOP to the input.";
        return;
    }

    const OP_TOPInput* topInput = inputs->getInputTOP(0);
    if (!topInput)
    {
        myError = "Input TOP is invalid.";
        return;
    }

    const OP_TextureDesc& inDesc = topInput->textureDesc;

    if (inDesc.texDim != OP_TexDim::e2D)
    {
        myError = "Only 2D textures are supported (no 3D / cube / 2D-array).";
        return;
    }
    pixio::Format inFmt;
    if (!pixio::describe(inDesc.pixelFormat, inFmt))
    {
        myError = pixio::unsupportedReason(inDesc.pixelFormat);
        return;
    }

    {
        const char* why = nullptr;
        if (!pixelsort::supportedResolution((int)inDesc.width, (int)inDesc.height, &why))
        {
            myError = why;
            return;
        }
    }

    TOP_CUDAOutputInfo info;
    info.textureDesc = inDesc;
    info.stream      = myStream;

    OP_CUDAAcquireInfo acquireInfo;
    acquireInfo.stream = myStream;
    const OP_CUDAArrayInfo* inputArrayInfo = topInput->getCUDAArray(acquireInfo, nullptr);

    const pixelsort::DepthCompare depthCmp =
        (pixelsort::DepthCompare)std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool depthWanted = (depthCmp != pixelsort::DepthCompare::Off);

    if (depthWanted) myDepthSrc.requestPar(inputs, "Depthtop", myStream);
    else             myDepthSrc.forget();
    myMaskSrc.requestPar(inputs, "Masktop", myStream);
    myDriverSrc.requestPar(inputs, "Drivertop", myStream);

    const OP_CUDAArrayInfo* outputArrayInfo = output->createCUDAArray(info, nullptr);
    if (!outputArrayInfo)
    {
        myError = "Failed to create output CUDA array.";
        return;
    }

    pixelsort::Params p;
    p.width  = (int)inDesc.width;
    p.height = (int)inDesc.height;
    p.fmt    = inFmt;

    p.axis    = (pixelsort::Axis)   std::clamp(inputs->getParInt("Axis"),     0, 1);
    p.order   = (pixelsort::Order)  std::clamp(inputs->getParInt("Order"),    0, 1);
    p.sortKey = (pixelsort::Channel)std::clamp(inputs->getParInt("Sortkey"),  0, 7);
    p.mode    = (pixelsort::Mode)   std::clamp(inputs->getParInt("Sortmode"), 0, 5);
    p.amount  = (float)std::clamp(inputs->getParDouble("Amount"), 0.0, 1.0);
    p.seed    = (float)inputs->getParDouble("Seed");
    p.bypass  = inputs->getParInt("Bypass") != 0;

    p.depthCompare = depthCmp;
    p.depthChannel = (pixelsort::Channel)     std::clamp(inputs->getParInt("Depthchannel"), 0, 7);
    // Not clamped to 0..1: a float depth map may carry metres or disparity.

    p.depthValue = (float)inputs->getParDouble("Depthvalue");
    p.depthTol   = fabsf((float)inputs->getParDouble("Depthtolerance"));
    {
        const float lo = (float)inputs->getParDouble("Depthrange", 0);
        const float hi = (float)inputs->getParDouble("Depthrange", 1);
        p.depthMin = std::min(lo, hi);
        p.depthMax = std::max(lo, hi);
    }
    p.maskThreshold = (float)std::clamp(inputs->getParDouble("Maskthreshold"), 0.0, 1.0);
    p.driverMix     = (float)std::clamp(inputs->getParDouble("Drivermix"), 0.0, 1.0);
    p.confine       = inputs->getParInt("Confine") != 0;

    if (!myContext->beginCUDAOperations(nullptr))
    {
        myError = "beginCUDAOperations() failed.";
        return;
    }

    setupCudaSurface(&myOutputSurface, outputArrayInfo->cudaArray);
    if (inputArrayInfo && inputArrayInfo->cudaArray)
    {
        setupCudaSurface(&myInputSurface, inputArrayInfo->cudaArray);
    }
    else if (myInputSurface)
    {
        cudaDestroySurfaceObject(myInputSurface);
        myInputSurface = 0;
    }

    const auxsrc::AuxStatus depthSt = myDepthSrc.resolve(p.depthTex);
    const auxsrc::AuxStatus maskSt  = myMaskSrc.resolve(p.maskTex);
    const auxsrc::AuxStatus drvSt   = myDriverSrc.resolve(p.driverTex);
    if      (depthSt == auxsrc::AuxStatus::BadFormat)
        myError = "Depth TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (depthSt == auxsrc::AuxStatus::NotMapped)
        myError = "Depth TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";
    else if (maskSt == auxsrc::AuxStatus::BadFormat)
        myError = "Mask TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (maskSt == auxsrc::AuxStatus::NotMapped)
        myError = "Mask TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";
    else if (drvSt == auxsrc::AuxStatus::BadFormat)
        myError = "Driver TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (drvSt == auxsrc::AuxStatus::NotMapped)
        myError = "Driver TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";

    cudaGetLastError();

    const char* algoError = nullptr;
    mySorter.process(myInputSurface, myOutputSurface, p, myStream, &algoError);

    if (algoError && !myError)
        myError = algoError;

    myContext->endCUDAOperations(nullptr);
}

void
PixelSortTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError);
}

void
PixelSortTOP::inputConnectorLabel(int index, OP_InputLabel* inputLabel, void*)
{

    if (!inputLabel || !inputLabel->label)
        return;

    if (index == 0)
        inputLabel->label->setString("Image");
}

int32_t
PixelSortTOP::getNumInfoCHOPChans(void*)
{
    return 3;
}

void
PixelSortTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    if (index == 0)
    {
        chan->name->setString("depth_top_path");
        chan->value = (float)(int32_t)myDepthSrc.path();
    }
    else if (index == 1)
    {
        chan->name->setString("mask_top_path");
        chan->value = (float)(int32_t)myMaskSrc.path();
    }
    else
    {
        chan->name->setString("driver_top_path");
        chan->value = (float)(int32_t)myDriverSrc.path();
    }
}

// Never put an append inside assert(): NDEBUG removes it and the parameter is never created.

static void
appended(OP_ParAppendResult res)
{
    assert(res == OP_ParAppendResult::Success);
    (void)res;   // NDEBUG removes the assert, and with it the only use of res
}

void
PixelSortTOP::setupParameters(OP_ParameterManager* manager, void*)
{
    const char* sortPage  = "Sort";
    const char* depthPage = "Depth";
    const char* maskPage  = "Mask";

    const char* chanNames[]  = { "Luminance", "Hue", "Saturation", "Value",
                                 "Red", "Green", "Blue", "Alpha" };
    const char* chanLabels[] = { "Luminance", "Hue", "Saturation", "Value",
                                 "Red", "Green", "Blue", "Alpha" };

    {
        OP_NumericParameter np("Bypass");
        np.label = "Bypass";
        np.page  = sortPage;
        np.defaultValues[0] = 0.0;
        appended(manager->appendToggle(np));
    }
    {
        OP_StringParameter sp("Axis");
        sp.label = "Sort Axis";
        sp.page  = sortPage;
        sp.defaultValue = "Horizontal";
        const char* names[]  = { "Horizontal", "Vertical" };
        const char* labels[] = { "Horizontal", "Vertical" };
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_StringParameter sp("Order");
        sp.label = "Sort Order";
        sp.page  = sortPage;
        sp.defaultValue = "Ascending";
        const char* names[]  = { "Ascending", "Descending" };
        const char* labels[] = { "Ascending", "Descending" };
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_StringParameter sp("Sortkey");
        sp.label = "Sort Key";
        sp.page  = sortPage;
        sp.defaultValue = "Luminance";
        appended(manager->appendMenu(sp, 8, chanNames, chanLabels));
    }

    {
        OP_StringParameter sp("Sortmode");
        sp.label = "Sort Mode";
        sp.page  = sortPage;
        sp.defaultValue = "Revealdark";
        const char* names[]  = { "Full", "Revealdark", "Revealbright",
                                 "Random", "Edges", "Melt" };
        const char* labels[] = { "Full", "Reveal Dark", "Reveal Bright",
                                 "Random Intervals", "Edges", "Melt" };
        appended(manager->appendMenu(sp, 6, names, labels));
    }
    {
        OP_NumericParameter np("Amount");
        np.label = "Sort Amount";
        np.page  = sortPage;
        np.defaultValues[0] = 0.5;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }

    {
        OP_NumericParameter np("Seed");
        np.label = "Seed";
        np.page  = sortPage;
        np.defaultValues[0] = 0.0;
        np.maxValues[0] = 100.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 100.0;
        np.clampMins[0] = true;
        appended(manager->appendFloat(np));
    }

    {
        OP_StringParameter sp("Depthtop");
        sp.label = "Depth TOP";
        sp.page  = depthPage;
        appended(manager->appendTOP(sp));
    }
    {
        OP_StringParameter sp("Depthcompare");
        sp.label = "Depth Compare";
        sp.page  = depthPage;
        sp.defaultValue = "Less";
        const char* names[]  = { "Off", "Less", "Greater", "Equal", "Range" };
        const char* labels[] = { "Off", "Less Than", "Greater Than", "Equal To", "In Range" };
        appended(manager->appendMenu(sp, 5, names, labels));
    }
    {
        OP_StringParameter sp("Depthchannel");
        sp.label = "Depth Channel";
        sp.page  = depthPage;
        sp.defaultValue = "Red";
        appended(manager->appendMenu(sp, 8, chanNames, chanLabels));
    }

    {
        OP_NumericParameter np("Depthvalue");
        np.label = "Depth Value";
        np.page  = depthPage;
        np.defaultValues[0] = 0.5;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = false; np.clampMaxes[0] = false;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Depthtolerance");
        np.label = "Depth Tolerance";
        np.page  = depthPage;
        np.defaultValues[0] = 0.05;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 0.5;
        np.clampMins[0] = false; np.clampMaxes[0] = false;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Depthrange");
        np.label = "Depth Range";
        np.page  = depthPage;
        np.defaultValues[0] = 0.25;  np.defaultValues[1] = 0.75;
        for (int i = 0; i < 2; ++i)
        {
            np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0;
            np.clampMins[i] = false; np.clampMaxes[i] = false;
        }
        appended(manager->appendFloat(np, 2));
    }

    {
        OP_StringParameter sp("Masktop");
        sp.label = "Mask TOP";
        sp.page  = maskPage;
        appended(manager->appendTOP(sp));
    }
    {
        OP_NumericParameter np("Maskthreshold");
        np.label = "Mask Threshold";
        np.page  = maskPage;
        np.defaultValues[0] = 0.5;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }

    {
        OP_NumericParameter np("Confine");
        np.label = "Confine To Region";
        np.page  = maskPage;
        np.defaultValues[0] = 1.0;
        appended(manager->appendToggle(np));
    }

    {
    const char* driverPage = "Driver";
    {
        OP_StringParameter sp("Drivertop");
        sp.label = "Driver TOP";
        sp.page  = driverPage;
        appended(manager->appendTOP(sp));
    }
    {
        OP_NumericParameter np("Drivermix");
        np.label = "Driver Mix";
        np.page  = driverPage;
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }

        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        appended(manager->appendString(sp));
    }
}
