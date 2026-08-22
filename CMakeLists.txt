cmake_minimum_required(VERSION 3.24)

project(PixelSortTOP LANGUAGES CXX CUDA)

set(TD_SDK_DIR
    "C:/Program Files/Derivative/TouchDesigner.2025.33070/Samples/CPlusPlus/CudaTOP"
    CACHE PATH "Folder containing TOP_CPlusPlusBase.h and CPlusPlus_Common.h")

option(PS_ALLOW_UNSUPPORTED_COMPILER "Pass -allow-unsupported-compiler to nvcc" ON)

if(NOT EXISTS "${TD_SDK_DIR}/TOP_CPlusPlusBase.h")
    message(FATAL_ERROR
        "TOP_CPlusPlusBase.h not found in TD_SDK_DIR='${TD_SDK_DIR}'.\n"
        "Point -DTD_SDK_DIR=... at a TD CPlusPlus sample folder (e.g. .../Samples/CPlusPlus/CudaTOP).")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(PS_CUDA_ARCHITECTURES "75-real;86-real;89-real;120-real;120-virtual"
    CACHE STRING "GPU architectures to embed (CMake CUDA_ARCHITECTURES syntax)")

add_library(PixelSortTOP SHARED
    src/PixelSortTOP.cpp
    src/PixelSortCUDA.cu
)

find_package(CUDAToolkit REQUIRED)

target_include_directories(PixelSortTOP PRIVATE
    "${TD_SDK_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${CUDAToolkit_INCLUDE_DIRS}
)

if(EXISTS "${CUDAToolkit_TARGET_DIR}/include/cccl")
    target_include_directories(PixelSortTOP PRIVATE "${CUDAToolkit_TARGET_DIR}/include/cccl")
endif()

target_link_libraries(PixelSortTOP PRIVATE CUDA::cudart_static)

set_target_properties(PixelSortTOP PROPERTIES
    PREFIX ""                       # no "lib" prefix
    OUTPUT_NAME "PixelSortTOP"
    CUDA_ARCHITECTURES "${PS_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Static
)

set_property(TARGET PixelSortTOP PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

target_compile_definitions(PixelSortTOP PRIVATE
    $<$<CONFIG:Debug>:_DEBUG>
    WIN32_LEAN_AND_MEAN
)

target_compile_options(PixelSortTOP PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
)
if(PS_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(PixelSortTOP PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

add_executable(ps_param_test EXCLUDE_FROM_ALL
    test/test_setupparameters.cpp
    src/PixelSortTOP.cpp
    src/PixelSortCUDA.cu
)
target_include_directories(ps_param_test PRIVATE
    "${TD_SDK_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${CUDAToolkit_INCLUDE_DIRS}
)
if(EXISTS "${CUDAToolkit_TARGET_DIR}/include/cccl")
    target_include_directories(ps_param_test PRIVATE "${CUDAToolkit_TARGET_DIR}/include/cccl")
endif()
target_link_libraries(ps_param_test PRIVATE CUDA::cudart_static)
set_target_properties(ps_param_test PROPERTIES
    CUDA_ARCHITECTURES "75-real"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Static)
set_property(TARGET ps_param_test PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
target_compile_definitions(ps_param_test PRIVATE NDEBUG WIN32_LEAN_AND_MEAN)
target_compile_options(ps_param_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
)
if(PS_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(ps_param_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

add_custom_target(check
    COMMAND "$<TARGET_FILE:ps_param_test>"
    DEPENDS ps_param_test
    COMMENT "Checking that setupParameters() really appends its parameters")

if(DEFINED ENV{USERPROFILE})
    set(TD_PLUGIN_DIR "$ENV{USERPROFILE}/Documents/Derivative/Plugins")
    add_custom_target(install_to_td
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TD_PLUGIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:PixelSortTOP>" "${TD_PLUGIN_DIR}/"
        DEPENDS PixelSortTOP
        COMMENT "Copying PixelSortTOP.dll to ${TD_PLUGIN_DIR}")
    option(PS_VERIFY_PARAMETERS "Run the parameter test before installing" ON)
    if(PS_VERIFY_PARAMETERS)
        add_dependencies(install_to_td check)
    endif()
endif()
