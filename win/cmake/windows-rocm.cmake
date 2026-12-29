# windows-rocm.cmake -- Native Windows 11 x64 AMD ROCm/HIP toolchain helper for radiance-omni.
#
# Configures AMD TheRock ROCm Windows (10.2.0+ or 7.2+) `clang.exe` / `clang++.exe` GNU driver
# for C, C++, and HIP uniformly alongside PR 1's `.def` + `/DELAYLOAD` plugin infrastructure.
#
# Usage (from an x64 MSVC developer shell with VS LLVM OpenMP installed):
#   cmake -S . -B build -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=win/cmake/windows-rocm.cmake \
#     -DROCM_PATH="C:/rocm" \
#     -DRAD_GPU_TARGETS="gfx1201;gfx1151" \
#     -DRAD_WITH_HIP=ON -DRAD_WITH_CUDA=OFF -DRAD_WITH_FFMPEG=OFF
#
# Adapted from Apache-2.0 patterns in `adamczhang/Brilliance` and `matthewhale/radiance-2.10.1-windows`.

if(NOT WIN32)
  return()
endif()

include_guard(GLOBAL)

# Resolve ROCM_PATH from cache variable, environment variable, or HIP_PATH.
if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(ROCM_PATH "$ENV{ROCM_PATH}")
  elseif(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
    set(ROCM_PATH "$ENV{HIP_PATH}")
  endif()
endif()

if(NOT ROCM_PATH)
  message(FATAL_ERROR
    "windows-rocm.cmake: ROCM_PATH is not set.\n"
    "Pass -DROCM_PATH=<path-to-_rocm_sdk_core> or set ROCM_PATH in the environment.")
endif()

file(TO_CMAKE_PATH "${ROCM_PATH}" ROCM_PATH)
set(ROCM_PATH "${ROCM_PATH}" CACHE PATH "Root directory of AMD TheRock ROCm Windows SDK" FORCE)

# Locate ROCm's Clang GNU driver (supports both TheRock `_rocm_sdk_core/lib/llvm/bin` and
# standalone ROCm `bin` layouts).
set(_rad_rocm_llvm_bin "")
foreach(_cand "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/bin")
  if(EXISTS "${_cand}/clang++.exe")
    set(_rad_rocm_llvm_bin "${_cand}")
    break()
  endif()
endforeach()

if(NOT _rad_rocm_llvm_bin)
  message(FATAL_ERROR
    "windows-rocm.cmake: could not find clang++.exe under ROCM_PATH='${ROCM_PATH}' "
    "(checked lib/llvm/bin, llvm/bin, bin).")
endif()

set(CMAKE_C_COMPILER   "${_rad_rocm_llvm_bin}/clang.exe"   CACHE FILEPATH "" FORCE)
set(CMAKE_CXX_COMPILER "${_rad_rocm_llvm_bin}/clang++.exe" CACHE FILEPATH "" FORCE)
set(CMAKE_HIP_COMPILER "${_rad_rocm_llvm_bin}/clang++.exe" CACHE FILEPATH "" FORCE)

if(EXISTS "${_rad_rocm_llvm_bin}/lld-link.exe")
  set(CMAKE_LINKER "${_rad_rocm_llvm_bin}/lld-link.exe" CACHE FILEPATH "" FORCE)
endif()

set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform" FORCE)
set(CMAKE_HIP_ROCM_ROOT "${ROCM_PATH}" CACHE PATH "ROCm root for CMake HIP language" FORCE)
set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_PATH}" CACHE PATH "ROCm root for CMake HIP compiler" FORCE)
set(RAD_ROCM_ROOT "${ROCM_PATH}" CACHE PATH "ROCm root for radiance runtime DLL staging" FORCE)
set(ENV{ROCM_PATH} "${ROCM_PATH}")
set(ENV{HIP_PATH}  "${ROCM_PATH}")

# TheRock's standalone `rocm_sdk_core` Windows wheel ships the full Clang HIP compiler, headers,
# amdhip64.lib, runtime DLLs, and AMDGPU device bitcode, but moves `lib/cmake/hip-lang/` into the
# separate `rocm_sdk_devel` tarball. When `hip-lang-config.cmake` is absent under ROCM_PATH,
# synthesize a clean minimal hip-lang package inside the build tree (never mutating ROCM_PATH)
# so CMake's `enable_language(HIP)` works out of the box with either wheel layout.
if(NOT EXISTS "${ROCM_PATH}/lib/cmake/hip-lang/hip-lang-config.cmake" AND
   NOT EXISTS "${ROCM_PATH}/lib64/cmake/hip-lang/hip-lang-config.cmake" AND
   EXISTS "${ROCM_PATH}/lib/amdhip64.lib" AND
   EXISTS "${ROCM_PATH}/include/hip/hip_runtime.h")
  set(_rad_synth_rocm_lib "${CMAKE_BINARY_DIR}/win_rocm_lib")
  set(_rad_synth_hip_cfg  "${_rad_synth_rocm_lib}/cmake/hip-lang/hip-lang-config.cmake")
  set(_rad_hip_dll "${ROCM_PATH}/bin/amdhip64_7.dll")
  if(NOT EXISTS "${_rad_hip_dll}")
    set(_rad_hip_dll "${ROCM_PATH}/bin/amdhip64.dll")
  endif()
  file(MAKE_DIRECTORY "${_rad_synth_rocm_lib}/cmake/hip-lang")
  file(WRITE "${_rad_synth_hip_cfg}"
"# Synthesized by win/cmake/windows-rocm.cmake for standalone TheRock rocm_sdk_core wheels.
set(HIP_COMPILER \"clang\")
set(HIP_RUNTIME \"rocclr\")
if(NOT TARGET hip-lang::amdhip64)
  add_library(hip-lang::amdhip64 SHARED IMPORTED)
  set_target_properties(hip-lang::amdhip64 PROPERTIES
    IMPORTED_IMPLIB \"${ROCM_PATH}/lib/amdhip64.lib\"
    IMPORTED_LOCATION \"${_rad_hip_dll}\"
    INTERFACE_COMPILE_DEFINITIONS \"\$<\$<COMPILE_LANGUAGE:HIP>:__HIP_ROCclr__=1>\"
    INTERFACE_INCLUDE_DIRECTORIES \"\$<\$<COMPILE_LANGUAGE:HIP>:${ROCM_PATH}/include>\"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES \"\$<\$<COMPILE_LANGUAGE:HIP>:${ROCM_PATH}/include>\")
endif()
if(NOT TARGET hip-lang::host)
  add_library(hip-lang::host INTERFACE IMPORTED)
  set_target_properties(hip-lang::host PROPERTIES
    INTERFACE_LINK_LIBRARIES \"hip-lang::amdhip64\")
endif()
if(NOT TARGET hip-lang::device)
  add_library(hip-lang::device INTERFACE IMPORTED)
  set_target_properties(hip-lang::device PROPERTIES
    INTERFACE_LINK_LIBRARIES \"hip-lang::host\"
    INTERFACE_COMPILE_DEFINITIONS \"\$<\$<COMPILE_LANGUAGE:HIP>:__HIP_ROCclr__=1>\"
    INTERFACE_INCLUDE_DIRECTORIES \"\$<\$<COMPILE_LANGUAGE:HIP>:${ROCM_PATH}/include>\"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES \"\$<\$<COMPILE_LANGUAGE:HIP>:${ROCM_PATH}/include>\"
    INTERFACE_LINK_OPTIONS \"\$<\$<LINK_LANGUAGE:HIP>:--hip-link>\")
endif()
")
  set(CMAKE_HIP_COMPILER_ROCM_LIB "${_rad_synth_rocm_lib}" CACHE PATH
      "Synthesized hip-lang CMake package root for standalone rocm_sdk_core" FORCE)
  set(hip-lang_DIR "${_rad_synth_rocm_lib}/cmake/hip-lang" CACHE PATH
      "Synthesized hip-lang CMake config directory" FORCE)
endif()

# Default target architectures: RDNA4 (R9700 / RX 9070) + Strix Halo (RDNA 3.5).
if(NOT DEFINED RAD_GPU_TARGETS OR "${RAD_GPU_TARGETS}" STREQUAL "")
  set(RAD_GPU_TARGETS "gfx1201;gfx1151" CACHE STRING
      "AMD GPU offload targets for Windows ROCm build")
endif()
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES "${RAD_GPU_TARGETS}" CACHE STRING
      "CMake HIP architectures")
endif()

# Enable parallel per-TU offload compilation across multiple targets (e.g. gfx1201;gfx1151).
set(RAD_HIP_OFFLOAD_JOBS "2" CACHE STRING
    "Value for clang --offload-jobs when compiling multi-target HIP translation units (0 disables)")

set(_rad_hip_init "\"--rocm-path=${ROCM_PATH}\"")
if(EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
  string(APPEND _rad_hip_init " \"--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode\"")
elseif(EXISTS "${ROCM_PATH}/amdgcn/bitcode")
  string(APPEND _rad_hip_init " \"--rocm-device-lib-path=${ROCM_PATH}/amdgcn/bitcode\"")
endif()
if(RAD_HIP_OFFLOAD_JOBS AND NOT "${RAD_HIP_OFFLOAD_JOBS}" STREQUAL "0")
  string(APPEND _rad_hip_init " --offload-jobs=${RAD_HIP_OFFLOAD_JOBS}")
endif()

# Shared UCRT (/MD) across C, CXX, and HIP translation units.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING "" FORCE)
set(CMAKE_HIP_FLAGS_INIT "${_rad_hip_init}" CACHE STRING "Initial HIP compiler flags")

# Help CMake's find_program / find_library find ROCm tools and amdhip64.lib reliably.
list(PREPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
