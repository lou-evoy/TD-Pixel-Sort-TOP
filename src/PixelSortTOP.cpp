/* Pixel Sort TOP — TouchDesigner SDK glue.
 * Mirrors the CudaTOP sample (Samples/CPlusPlus/CudaTOP).
 *
 * ONE image input. The optional depth map and mask are taken from the "Depth TOP" and
 * "Mask TOP" parameters, not from input connectors — see the note above requestPar() in
 * AuxSource.h for why that is not a stylistic choice.
 */
#include "PixelSortTOP.h"

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cmath>

// keep in sync with customOPInfo.major/minorVersion below
static const char* kVersion = "3.1.1";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;

    // opType: A-Z then lowercase/digits, unique across installed TOPs
    info->customOPInfo.opType->setString("Pixelsort");
    info->customOPInfo.opLabel->setString("Pixel Sort");
    info->customOPInfo.opIcon->setString("PXS");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    // Exactly one input, on purpose. Depth and mask arrive through parameters because asking
    // TouchDesigner for a second input hangs it (AuxSource.h). Capping this at 1 makes that
    // hang unreachable instead of leaving two connectors that would trigger it.
    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;

    info->customOPInfo.majorVersion = 3;
    info->customOPInfo.minorVersion = 1;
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

} // extern "C"

// Recreate every cook, never cache: bypass/reactivate frees the cudaArray, which leaves a
// cached handle stale (sticky cudaErrorInvalidResourceHandle).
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

// Which format the frame is in decides how a channel decodes, how wide an exact sort key has
// to be, and how many bytes the sort moves. PixelIO describes every format TouchDesigner can
// hand over except the two packed ones.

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
    // mySorter frees its own buffers
}

void
PixelSortTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs*, void*)
{
    // cook on input/parameter change only
    ginfo->cookEveryFrame = false;
    ginfo->cookEveryFrameIfAsked = false;
    // Do NOT call enablePar() (or anything else that mutates parameter state) from here.
    //
    // getGeneralInfo() runs while TouchDesigner is deciding what to cook. Undoing a full
    // "Reset Parameters" rewrites the whole parameter set at that moment, and an enablePar()
    // call landing in the middle of it deadlocks the application -- a hard freeze that has to
    // be killed from Task Manager. Traced to the exact call: over 344 rounds the log shows
    // "BEFORE enablePar" 344 times and "AFTER enablePar" 343, and the 344th never returns.
    // A single parameter change undoes fine; only the full reset does it.
    //
    // Nothing is lost by leaving it out: execute() disables Version before any of its early
    // returns, so the read-only state is applied on every cook including the no-input one.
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
    myWarning = nullptr;
    inputs->enablePar("Version", false);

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
    // No fixed dimension limit: the composite key sizes its fields to the frame. What is
    // bounded is the pixel count, against the sort's item-count limit.
    {
        const char* why = nullptr;
        if (!pixelsort::supportedResolution((int)inDesc.width, (int)inDesc.height, &why))
        {
            myError = why;
            return;
        }
    }

    // Output matches the input.
    TOP_CUDAOutputInfo info;
    info.textureDesc = inDesc;
    info.stream      = myStream;

    // Every inputs->* and TOP acquisition happens BEFORE beginCUDAOperations().
    OP_CUDAAcquireInfo acquireInfo;
    acquireInfo.stream = myStream;
    const OP_CUDAArrayInfo* inputArrayInfo = topInput->getCUDAArray(acquireInfo, nullptr);

    // Read the comparison first: it decides whether the depth map is wanted at all.
    const pixelsort::DepthCompare depthCmp =
        (pixelsort::DepthCompare)std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool depthWanted = (depthCmp != pixelsort::DepthCompare::Off);

    // Referenced TOPs, acquired zero-copy exactly like the image -- but only the ones this
    // frame will actually sample. Asking TouchDesigner for a referenced TOP makes it resolve
    // the path and hand over its texture, so doing it for a depth map the comparison is going
    // to ignore is pure cost, and Depth Compare is Off by default. getParString() just reads
    // the path text, which resolves nothing.
    const char* depthPath = inputs->getParString("Depthtop");
    const bool  depthRefd = (depthPath != nullptr && depthPath[0] != '\0');
    if (depthWanted) myDepthSrc.requestPar(inputs, "Depthtop", myStream);
    else             myDepthSrc.forget();
    myMaskSrc.requestPar(inputs, "Masktop", myStream);

    const OP_CUDAArrayInfo* outputArrayInfo = output->createCUDAArray(info, nullptr);
    if (!outputArrayInfo)
    {
        myError = "Failed to create output CUDA array.";
        return;
    }

    // ---- gather and clamp parameters --------------------------------------------------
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
    // Deliberately NOT clamped to 0..1: a 32-bit float depth map can carry metres, disparity,
    // or any other unbounded scale, and clamping would collapse every comparison into 0..1.
    p.depthValue = (float)inputs->getParDouble("Depthvalue");
    p.depthTol   = fabsf((float)inputs->getParDouble("Depthtolerance"));
    {
        const float lo = (float)inputs->getParDouble("Depthrange", 0);
        const float hi = (float)inputs->getParDouble("Depthrange", 1);
        p.depthMin = std::min(lo, hi);   // tolerate an inverted range
        p.depthMax = std::max(lo, hi);
    }
    p.maskThreshold = (float)std::clamp(inputs->getParDouble("Maskthreshold"), 0.0, 1.0);
    p.confine       = inputs->getParInt("Confine") != 0;

    // Grey out the depth controls the selected comparison does not use.
    {
        const bool onDepth = p.depthCompare != pixelsort::DepthCompare::Off;
        const bool isRange = p.depthCompare == pixelsort::DepthCompare::Range;
        inputs->enablePar("Depthchannel",   onDepth);
        inputs->enablePar("Depthvalue",     onDepth && !isRange);
        inputs->enablePar("Depthtolerance", p.depthCompare == pixelsort::DepthCompare::Equal);
        inputs->enablePar("Depthrange",     isRange);
    }

    // A referenced depth TOP that the comparison will ignore is almost certainly a mistake.
    // This reads the parameter text rather than the acquired source, because when the
    // comparison is Off the source is deliberately never acquired.
    if (!depthWanted && depthRefd)
        myWarning = "A Depth TOP is referenced but Depth Compare is Off, so it is ignored.";

    // ---- CUDA: cudaArray pointers become valid here -----------------------------------
    // Everything from here to endCUDAOperations() must be CUDA work only, and must never
    // block the host: begin/end wrap TouchDesigner's Vulkan-CUDA semaphore handshake, and a
    // host-side wait inside that window deadlocks the application.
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

    // Resolving the aux textures needs the CUDA context: it builds the texture views.
    const auxsrc::AuxStatus depthSt = myDepthSrc.resolve(p.depthTex);
    const auxsrc::AuxStatus maskSt  = myMaskSrc.resolve(p.maskTex);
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

    // Swallow any benign sticky error from surface re-creation, so process() reports only
    // what happened on this cook.
    cudaGetLastError();

    const char* algoError = nullptr;
    mySorter.process(myInputSurface, myOutputSurface, p, myStream, &algoError);
    // Do not overwrite an aux diagnostic set above: "put a Null TOP between it and this
    // node" tells the user what to fix, and a generic kernel error does not.
    if (algoError && !myError)
        myError = algoError;

    // Work is left queued on the stream on purpose. TouchDesigner orders it through the
    // semaphores it signals here; waiting for it on the host would deadlock.
    myContext->endCUDAOperations(nullptr);
}

void
PixelSortTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError);
}

void
PixelSortTOP::getWarningString(OP_String* warning, void*)
{
    warning->setString(myWarning);
}

// Name shown when hovering the input connector (TD 2025.33070+ API).
void
PixelSortTOP::inputConnectorLabel(int index, OP_InputLabel* inputLabel, void*)
{
    // OP_InputLabel::label has no initialiser in the SDK header ("OP_String* label;", with
    // only reserved[] zeroed), so nothing in the type guarantees it is set -- TouchDesigner
    // fills it in before the callback, and in practice always does. The check below is cheap
    // insurance against a null, and that is all it is: it cannot catch a non-null garbage
    // pointer, so do not read it as proof this callback is safe against a broken host.
    if (!inputLabel || !inputLabel->label)
        return;

    if (index == 0)
        inputLabel->label->setString("Image");
}

// Info CHOP: how each referenced aux TOP was read this cook.
//   0 = not referenced, 1 = zero-copy CUDA array, 2 = TouchDesigner did not map it
int32_t
PixelSortTOP::getNumInfoCHOPChans(void*)
{
    return 2;
}

void
PixelSortTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    if (index == 0)
    {
        chan->name->setString("depth_top_path");
        chan->value = (float)(int32_t)myDepthSrc.path();
    }
    else
    {
        chan->name->setString("mask_top_path");
        chan->value = (float)(int32_t)myMaskSrc.path();
    }
}

// A parameter append must never sit inside an assert. Release builds define NDEBUG, assert()
// then expands to nothing, and whatever was inside it is never evaluated -- the parameter is
// silently never created, and the node comes up with only its built-in Common page. Passing the
// result in as an argument keeps the call unconditional in every build, while still tripping in
// a debug build if TouchDesigner rejects the parameter.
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

    // Channel menus; order matches pixelsort::Channel
    const char* chanNames[]  = { "Luminance", "Hue", "Saturation", "Value",
                                 "Red", "Green", "Blue", "Alpha" };
    const char* chanLabels[] = { "Luminance", "Hue", "Saturation", "Value",
                                 "Red", "Green", "Blue", "Alpha" };

    // ------------------------------- Sort --------------------------------------------
    // Bypass: the API does not report the native Bypass flag to plugins, so expose our own.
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
    // Sort Mode: interval / reveal style, driven by Sort Amount.
    {
        OP_StringParameter sp("Sortmode");
        sp.label = "Sort Mode";
        sp.page  = sortPage;
        sp.defaultValue = "Revealdark";   // a mode where Amount is immediately live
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
    // Seed: shifts the Random Intervals pattern; animate for evolving randomness.
    {
        OP_NumericParameter np("Seed");
        np.label = "Seed";
        np.page  = sortPage;
        np.defaultValues[0] = 0.0;
        np.maxValues[0] = 100.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 100.0;
        np.clampMins[0] = true;   // clamp the low end only
        appended(manager->appendFloat(np));
    }

    // ------------------------------- Depth -------------------------------------------
    // The referenced TOP comes first: it is what makes the rest of the page do anything.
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
        sp.defaultValue = "Red";   // depth maps carry depth in R, and in mono R == value
        appended(manager->appendMenu(sp, 8, chanNames, chanLabels));
    }
    // The depth values below are intentionally unclamped: sliders cover the usual normalised
    // 0..1 map, but a 32-bit float depth TOP can carry any scale and typing outside the
    // slider range must keep working.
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

    // ------------------------------- Mask --------------------------------------------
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
    // Confine governs the MASK gate only; the depth gate always confines. On, the sort is
    // clipped to the mask. Off, it opens at the mask and runs to the end of each line.
    {
        OP_NumericParameter np("Confine");
        np.label = "Confine To Region";
        np.page  = maskPage;
        np.defaultValues[0] = 1.0;
        appended(manager->appendToggle(np));
    }

    // ------------------------------- Version -----------------------------------------
    {
        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        appended(manager->appendString(sp));
    }
}
