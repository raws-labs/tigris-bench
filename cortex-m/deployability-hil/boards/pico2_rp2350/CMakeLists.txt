# Pico 2 (RP2350, Cortex-M33) build of the TiGrIS benchmark and its TFLM baseline.
#
# Unlike the STM32 boards (driven by the top-level clean-CMake + CMSIS BSPs), the
# RP2350 needs the pico-sdk for its boot/XIP/USB-CDC, so it is a SEPARATE pico-sdk
# project that links the same TiGrIS runtime + CMSIS-NN and reuses the harness.
#
# Build (needs PICO_SDK_PATH + a built picotool):
#   PICO_SDK_PATH=~/pico/pico-sdk cmake -S boards/pico2_rp2350 -B build/pico_ts_cmsis \
#     -Dpicotool_DIR=~/pico/picotool/install/lib/cmake/picotool \
#     -DBENCH_KERNEL=cmsis_nn -DTIGRIS_PLAN=<abs path to .tgrs>
#   cmake --build build/pico_ts_cmsis -j      # -> tigris_pico_bench.uf2
# TFLM baseline: -DBENCH_FRAMEWORK=tflm -DTFLM_MODEL=<name> instead of the plan
# (-> tflm_pico_bench.uf2); it links the cortex-m33 microlite lib (BUILD.md).

cmake_minimum_required(VERSION 3.13)
set(PICO_BOARD pico2)   # RP2350; pico2_w would pull the cyw43 submodule (no wifi used)
# Pin the optimization level to match the STM32 clean-CMake path and TFLM (-O2). The
# pico-sdk defaults CMAKE_BUILD_TYPE=Release (-O3); override its Release flags BEFORE
# pico_sdk_init so the whole build (incl. the TiGrIS runtime + CMSIS-NN) is -O2.
set(BENCH_OPT_LEVEL "-O2" CACHE STRING "optimization level for all benchmark code")
set(CMAKE_C_FLAGS_RELEASE   "${BENCH_OPT_LEVEL} -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "${BENCH_OPT_LEVEL} -DNDEBUG" CACHE STRING "" FORCE)
include($ENV{PICO_SDK_PATH}/pico_sdk_init.cmake)
project(tigris_pico_bench C CXX ASM)
pico_sdk_init()

set(BENCH_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)
set(TIGRIS_RUNTIME_ROOT "${BENCH_ROOT}/../../tigris-runtime"
    CACHE PATH "pinned TiGrIS runtime checkout")
set(TIGRIS_CORTEX_M_ROOT "${BENCH_ROOT}/../../../tigris-cortex-m"
    CACHE PATH "pinned tigris-cortex-m target-support checkout")
set(RT_DIR     ${TIGRIS_RUNTIME_ROOT})
set(NN_DIR     ${BENCH_ROOT}/third_party/CMSIS-NN)

set(BENCH_FRAMEWORK "tigris" CACHE STRING "framework under test: tigris | tflm")
set(BENCH_KERNEL "cmsis_nn" CACHE STRING "TiGrIS backend: cmsis_nn | s8_ref")
set(TIGRIS_PLAN  "" CACHE FILEPATH "the .tgrs plan embedded in flash")
set(BENCH_MODEL  "" CACHE STRING "benchmark model name the cell reports")
set(TIGRIS_FAST_ARENA_BYTES "65536" CACHE STRING "fast arena (RP2350 has 520 KB SRAM)")
set(TIGRIS_SLOW_ARENA_BYTES "131072" CACHE STRING "slow arena")
set(TIGRIS_CODEGEN "${BENCH_ROOT}/../../tigris/.venv/bin/tigris"
    CACHE FILEPATH "TiGrIS codegen executable")
set(WARMUP_RUNS "3" CACHE STRING "warmup runs (reduce for slow tiled models)")
set(BENCH_RUNS "30" CACHE STRING "timed runs (reduce for slow tiled models)")

if(BENCH_FRAMEWORK STREQUAL "tflm")
    # ===================== TFLite Micro baseline ========================
    # Links the prebuilt cortex-m33 microlite lib, built with the pico-sdk's
    # -mfloat-abi=softfp (TFLM's cortex-m33 default is hard, which does not
    # link here). Same harness and op resolver as the STM32 TFLM cells.
    set(TFLM_MODEL "" CACHE STRING "TFLM model; expects <name>_tflite_i8.h in TFLM_MODEL_DIR")
    set(TFLM_MODEL_DIR "${BENCH_ROOT}/../../models/output"
        CACHE PATH "directory holding <TFLM_MODEL>_tflite_i8.h")
    set(TFLM_ARENA_BYTES "131072" CACHE STRING "TFLM tensor arena size")
    set(TFLM_BUILD_TYPE "release_with_logs" CACHE STRING "TFLM microlite build type (matches gen/ path)")
    if(NOT TFLM_MODEL)
        message(FATAL_ERROR "set -DTFLM_MODEL=<name>")
    endif()
    set(TFLM_DIR ${BENCH_ROOT}/third_party/tflite-micro)
    set(TFLM_LIB ${TFLM_DIR}/gen/cortex_m_generic_cortex-m33_${TFLM_BUILD_TYPE}_cmsis_nn_gcc/lib/libtensorflow-microlite.a)
    set(TFLM_DL  ${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads)
    if(NOT EXISTS ${TFLM_LIB})
        message(FATAL_ERROR "TFLM lib not found: ${TFLM_LIB}\nBuild it (see BUILD.md): "
                "make ... TARGET_ARCH=cortex-m33 FLOAT=softfp BUILD_TYPE=${TFLM_BUILD_TYPE} ... microlite")
    endif()
    add_executable(tflm_pico_bench
        ${BENCH_ROOT}/tflm/main.cc
        ${TIGRIS_CORTEX_M_ROOT}/src/hal/platform/pico2/tigris_hal_pico2.c)
    set_target_properties(tflm_pico_bench PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_compile_options(tflm_pico_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti -fno-exceptions -fno-threadsafe-statics>)
    target_compile_definitions(tflm_pico_bench PRIVATE
        TF_LITE_STATIC_MEMORY TFLM_ARENA_BYTES=${TFLM_ARENA_BYTES}
        TFLM_MODEL_HEADER="${TFLM_MODEL}_tflite_i8.h"
        TFLM_MODEL_SYM=${TFLM_MODEL}_tflite_i8
        TFLM_MODEL_NAME="${TFLM_MODEL}"
        WARMUP_RUNS=${WARMUP_RUNS}
        BENCH_RUNS=${BENCH_RUNS})
    target_include_directories(tflm_pico_bench SYSTEM PRIVATE
        ${TFLM_DIR}
        ${TFLM_DL}/flatbuffers/include
        ${TFLM_DL}/gemmlowp
        ${TFLM_DL}/ruy)
    target_include_directories(tflm_pico_bench PRIVATE
        ${BENCH_ROOT}/tflm
        ${BENCH_ROOT}/harness
        ${TFLM_MODEL_DIR}
        ${TIGRIS_CORTEX_M_ROOT}/include)
    target_link_libraries(tflm_pico_bench ${TFLM_LIB} pico_stdlib)
    # run_all.sh records the linked library's hash and compilers per capture.
    file(WRITE ${CMAKE_BINARY_DIR}/tflm_lib.path "${TFLM_LIB}")
    pico_enable_stdio_usb(tflm_pico_bench 1)
    pico_enable_stdio_uart(tflm_pico_bench 0)
    pico_add_extra_outputs(tflm_pico_bench)
    return()
elseif(NOT BENCH_FRAMEWORK STREQUAL "tigris")
    message(FATAL_ERROR "BENCH_FRAMEWORK must be tigris or tflm")
endif()

if(NOT TIGRIS_PLAN OR NOT BENCH_MODEL)
    message(FATAL_ERROR "set -DTIGRIS_PLAN=<abs path to a .tgrs> and -DBENCH_MODEL=<name>")
endif()

# TiGrIS runtime + vendored CMSIS-NN (v7 is standalone: no CMSIS-Core/DSP dep).
# Compiled with the pico-sdk's M33 flags; CMSIS-NN auto-selects the DSP path from
# __ARM_FEATURE_DSP (cortex-m33 has it; no Helium/MVE on RP2350).
file(GLOB        RT_SRC ${RT_DIR}/src/*.c)
file(GLOB_RECURSE NN_SRC ${NN_DIR}/Source/*.c)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(PLAN_BLOB ${CMAKE_BINARY_DIR}/model_blob.c)
set(CODEGEN_CORE ${CMAKE_BINARY_DIR}/tigris_codegen_core.c)
set(CODEGEN_HEADER ${CMAKE_BINARY_DIR}/tigris_codegen_core.h)
set(CODEGEN_KERNELS ${CMAKE_BINARY_DIR}/tigris_codegen_core_kernels.h)
add_custom_command(
    OUTPUT ${PLAN_BLOB}
    COMMAND ${Python3_EXECUTABLE} ${BENCH_ROOT}/tools/bin2c.py
            ${TIGRIS_PLAN} ${PLAN_BLOB} --symbol g_tigris_plan
    DEPENDS ${TIGRIS_PLAN} ${BENCH_ROOT}/tools/bin2c.py)
if(BENCH_KERNEL STREQUAL "cmsis_nn")
    set(CODEGEN_BACKEND cmsis-nn)
elseif(BENCH_KERNEL STREQUAL "s8_ref")
    set(CODEGEN_BACKEND reference)
else()
    message(FATAL_ERROR "BENCH_KERNEL must be cmsis_nn or s8_ref")
endif()
add_custom_command(
    OUTPUT ${CODEGEN_CORE} ${CODEGEN_HEADER} ${CODEGEN_KERNELS}
    COMMAND ${TIGRIS_CODEGEN} codegen ${TIGRIS_PLAN}
            --backend ${CODEGEN_BACKEND} --format core
            --output ${CODEGEN_CORE} --header ${CODEGEN_HEADER}
    DEPENDS ${TIGRIS_PLAN} ${TIGRIS_CODEGEN}
    COMMENT "Generating TiGrIS ${CODEGEN_BACKEND} deployment core")

add_executable(tigris_pico_bench
    ${BENCH_ROOT}/harness/main.c
    ${TIGRIS_CORTEX_M_ROOT}/src/hal/platform/pico2/tigris_hal_pico2.c
    ${PLAN_BLOB} ${CODEGEN_CORE} ${CODEGEN_KERNELS}
    ${RT_SRC} ${NN_SRC})

target_include_directories(tigris_pico_bench PRIVATE
    ${BENCH_ROOT}/harness
    ${TIGRIS_CORTEX_M_ROOT}/include
    ${CMAKE_BINARY_DIR}
    ${RT_DIR}/include
    ${NN_DIR}/Include)

if(BENCH_KERNEL STREQUAL "cmsis_nn")
    target_compile_definitions(tigris_pico_bench PRIVATE BENCH_KERNEL_CMSIS_NN TIGRIS_HAS_CMSIS_NN)
elseif(BENCH_KERNEL STREQUAL "s8_ref")
    target_compile_definitions(tigris_pico_bench PRIVATE BENCH_KERNEL_S8)
else()
    message(FATAL_ERROR "BENCH_KERNEL must be cmsis_nn or s8_ref")
endif()
# Link only the kernels the plan uses, from codegen's kernel selection.
target_compile_definitions(tigris_pico_bench PRIVATE
    TIGRIS_OP_CONFIG="${CODEGEN_KERNELS}"
    BENCH_MODEL="${BENCH_MODEL}"
    TIGRIS_FAST_ARENA_BYTES=${TIGRIS_FAST_ARENA_BYTES}
    TIGRIS_SLOW_ARENA_BYTES=${TIGRIS_SLOW_ARENA_BYTES}
    WARMUP_RUNS=${WARMUP_RUNS}
    BENCH_RUNS=${BENCH_RUNS})
# vendor code (CMSIS-NN): silence its warnings, don't fail our build on them
set_source_files_properties(${NN_SRC} PROPERTIES COMPILE_OPTIONS "-w")
# The runtime's own CMake build compiles it with -ffp-contract=off; this build
# compiles its sources directly, so it needs the same flag.
set_source_files_properties(${RT_SRC} PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_link_libraries(tigris_pico_bench pico_stdlib)
pico_enable_stdio_usb(tigris_pico_bench 1)
pico_enable_stdio_uart(tigris_pico_bench 0)
pico_add_extra_outputs(tigris_pico_bench)
