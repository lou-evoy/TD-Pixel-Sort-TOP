# Pixel Sort TOP — real-time GPU pixel sorting for TouchDesigner (CUDA)

A real pixel sorting algorithm TOP that reorders the pixels along each scanline — row or column — by a per-pixel key, entirely on the GPU. 
The sort style is chosen from a drop-down menu and shaped by a single Amount slider.

**Input:** one image. Depth and mask are optional and come from the **Depth TOP** and
**Mask TOP** parameters rather than from input connectors — on TouchDesigner 2025.33070,
asking a CUDA TOP for a second input hangs the application, and a referenced TOP is
acquired the same zero-copy way with none of that risk.
Depth and mask restrict *where* the sort happens, and they behave differently. The depth
comparison (Less / Greater / Equal / Range) **always confines** — pixels outside the selected
slice are never touched and no run crosses its edge. **Confine To Region** (on by default)
governs the *mask* only: on, the sort is clipped to the mask; off, it opens at the mask and
runs on to the end of each line. Depth values are not clamped to 0–1, so a 32-bit float depth
map in metres or disparity works as-is.

**Pixel formats.** Every format TouchDesigner can hand over is accepted: 8-bit and 16-bit fixed,
16-bit float and 32-bit float, in Mono, Mono+Alpha, Alpha, RG, RGBA and BGRA. The output keeps the
input's format. Float inputs are treated as float -- values below 0 and above 1 order correctly
instead of being flattened by a clamp -- and the work is sized to the format, so a 1-byte Mono8
frame moves a quarter of the bytes an RGBA8 frame does. The kernels are compiled per format, so
nothing about it is decided at runtime.

The two packed formats, RGB10A2Fixed and RGB11Float, are refused with a message: their channels sit
at bit offsets no CUDA channel descriptor can address, so reading them through a surface would
scramble the colour rather than convert it.


## Demo

https://github.com/user-attachments/assets/e16e8717-a8f1-4a37-8321-80c77a578f76

## Why this one

- **Single-pass.** The whole frame is sorted with one device-wide radix sort over a composite
  key rather than per-row passes, which is where the speed comes from versus typical CPU or
  per-line GPU implementations.
- **Wide hardware support.** Fat binary covering NVIDIA Turing through Blackwell (RTX 20–50).
- **Allocate-once, zero-copy.** Buffers are reused across frames and the texture is read and
  written in place — no per-frame allocations, no host/device transfers.

**Resolution:** no dimension or aspect-ratio limit — the sort scales to whatever the GPU can hold. The only bound is the total pixel count (just under 2.15 billion) and available VRAM, which the node checks up front and reports rather than stalling on.

## Getting the node

The compiled plugin isn't distributed here — precompiled builds are available on **[Gumroad](https://louevoy.gumroad.com)**. To build it yourself, read on.

## Build it yourself

**Requirements:** TouchDesigner 2025.33070 or newer (requires `OP_CommonAPIVersion` 2 — will not load in 2025.32xxx), CUDA Toolkit 12.8+, Visual Studio 2022/2026 (Desktop development with C++), CMake 3.24+, and an NVIDIA GPU (Turing / RTX 20 or newer).

The TD C++ SDK headers (`TOP_CPlusPlusBase.h`, `CPlusPlus_Common.h`) aren't in this repo — they ship with TouchDesigner at `<TD install>/Samples/CPlusPlus/CudaTOP`. Point `-DTD_SDK_DIR` there if your install isn't the default below.

Run from the **x64 Native Tools Command Prompt for VS** (a normal shell won't have `cl`/`nvcc` on `PATH`):

```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release ^
      -DTD_SDK_DIR="C:/Program Files/Derivative/TouchDesigner.2025.33070/Samples/CPlusPlus/CudaTOP"
cmake --build build
```

Copy the built `.dll` from `build\` to `%USERPROFILE%\Documents\Derivative\Plugins\` (or run `cmake --build build --target install_to_td`), restart TouchDesigner, and add the node via **OP Create → Custom → "Pixel Sort"**.
