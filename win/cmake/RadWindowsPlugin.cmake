# RadWindowsPlugin.cmake -- Windows x64 plugin & toolchain helpers shared by in-tree and
# out-of-tree (`find_package(radiance)`) builds.
#
# Adapted from the Apache-2.0 Clang GNU-driver + /DELAYLOAD pattern in `adamczhang/Brilliance`,
# relaxed to support VS LLVM Clang (CPU CI), Clang + NVCC (CUDA), and TheRock ROCm Clang (HIP).

if(NOT WIN32)
  return()
endif()

include_guard(GLOBAL)

# Record this module's install/source directory at include time (inside functions,
# CMAKE_CURRENT_LIST_DIR evaluates to the caller's CMakeLists.txt directory!).
set(_RAD_WIN_PLUGIN_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Verify Clang GNU driver (clang.exe / clang++.exe targeting x86_64-pc-windows-msvc).
# MSVC cl.exe rejects C99 compound literals in C++ across arch/* and lacks OpenMP 4+ collapse/simd.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR
   (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC" AND
    CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
  message(FATAL_ERROR
    "radiance-omni on Windows requires Clang's GNU driver (clang.exe / clang++.exe targeting "
    "x86_64-pc-windows-msvc), not cl.exe or clang-cl.\n"
    "Pass -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ with VS LLVM or ROCm LLVM on PATH.")
endif()

# Locate VS LLVM OpenMP (libomp.lib / libomp.dll) when standard find_package(OpenMP) missed it.
# IMPORTANT: Never add MSVC's VC/Tools/MSVC/.../include dir to OpenMP::OpenMP_CXX — MSVC's omp.h
# is OpenMP 2.0 only and shadows LLVM's OpenMP 5.x omp.h (missing omp_sched_t / omp_set_schedule).
function(rad_win_find_openmp)
  get_filename_component(_cc_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(_cc_root "${_cc_dir}" DIRECTORY)
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
    OUTPUT_VARIABLE _res_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_res_dir)
    file(TO_CMAKE_PATH "${_res_dir}" _res_dir)
  endif()

  find_path(_rad_omp_inc omp.h
    HINTS "${_res_dir}/include" "${_cc_root}/include"
          "$ENV{llvmX64}/../include"
          "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/18/Enterprise/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/18/Professional/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/18/BuildTools/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/include"
          "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/Llvm/x64/include"
          "C:/Program Files/LLVM/include"
    NO_DEFAULT_PATH)
  if(NOT _rad_omp_inc)
    file(GLOB _rad_vs_omp_headers
      "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/lib/clang/*/include/omp.h"
      "C:/Program Files/Microsoft Visual Studio/*/Enterprise/VC/Tools/Llvm/x64/lib/clang/*/include/omp.h"
      "C:/Program Files/Microsoft Visual Studio/*/Professional/VC/Tools/Llvm/x64/lib/clang/*/include/omp.h"
      "C:/Program Files/Microsoft Visual Studio/*/Community/VC/Tools/Llvm/x64/lib/clang/*/include/omp.h"
      "C:/Program Files/Microsoft Visual Studio/*/BuildTools/VC/Tools/Llvm/x64/lib/clang/*/include/omp.h"
      "C:/Program Files/LLVM/lib/clang/*/include/omp.h")
    if(_rad_vs_omp_headers)
      list(GET _rad_vs_omp_headers 0 _rad_omp_hdr)
      get_filename_component(_rad_omp_inc "${_rad_omp_hdr}" DIRECTORY)
    endif()
  endif()

  # Stage ONLY omp.h (and omp-tools.h if present) into a clean build-local directory.
  # Never expose another Clang toolchain's `lib/clang/<N>/include` resource directory directly
  # as `-isystem` (e.g., VS/system LLVM Clang 20 headers would shadow ROCm Clang 24's built-in
  # stdarg.h/stdint.h/vadefs.h and break UCRT/vcruntime.h!).
  set(_rad_omp_inc_safe "")
  if(_rad_omp_inc AND EXISTS "${_rad_omp_inc}/omp.h")
    set(_rad_omp_stage "${CMAKE_BINARY_DIR}/rad_win_omp_include")
    file(MAKE_DIRECTORY "${_rad_omp_stage}")
    file(COPY_FILE "${_rad_omp_inc}/omp.h" "${_rad_omp_stage}/omp.h" ONLY_IF_DIFFERENT)
    if(EXISTS "${_rad_omp_inc}/omp-tools.h")
      file(COPY_FILE "${_rad_omp_inc}/omp-tools.h" "${_rad_omp_stage}/omp-tools.h" ONLY_IF_DIFFERENT)
    endif()
    set(_rad_omp_inc_safe "${_rad_omp_stage}")
  endif()

  if(TARGET OpenMP::OpenMP_CXX)
    # Strip any MSVC OpenMP 2.0 include dir that FindOpenMP may have attached, and use staged LLVM omp.h.
    # Language-gate to C/CXX/HIP so nvcc (-ccbin cl.exe) never sees LLVM's omp.h dir either.
    if(_rad_omp_inc_safe)
      set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "$<$<COMPILE_LANGUAGE:C,CXX,HIP>:${_rad_omp_inc_safe}>")
    endif()
    set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
      INTERFACE_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-fopenmp=libomp>")
    # Try to find libomp.dll beside the found libomp.lib for runtime staging.
    if(NOT RAD_WIN_LIBOMP_DLL)
      find_file(_rad_omp_dll NAMES libomp.dll
        HINTS "${_cc_dir}" "${_cc_root}/bin"
              "$ENV{llvmX64}"
              "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/18/Enterprise/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/18/Professional/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/18/BuildTools/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/Llvm/x64/bin"
              "C:/Program Files/LLVM/bin")
      if(_rad_omp_dll)
        set(RAD_WIN_LIBOMP_DLL "${_rad_omp_dll}" CACHE FILEPATH "Path to libomp.dll for staging" FORCE)
      endif()
    endif()
    return()
  endif()

  find_library(_rad_omp_lib NAMES libomp omp
    HINTS "${_cc_root}/lib" "${_cc_dir}/../lib"
          "$ENV{llvmX64}/../lib"
          "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/18/Enterprise/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/18/Professional/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/18/BuildTools/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/Llvm/x64/lib"
          "C:/Program Files/LLVM/lib")
  find_file(_rad_omp_dll NAMES libomp.dll
    HINTS "${_cc_dir}" "${_cc_root}/bin"
          "$ENV{llvmX64}"
          "$ENV{VSINSTALLDIR}/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/18/Enterprise/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/18/Professional/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/18/BuildTools/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/Llvm/x64/bin"
          "C:/Program Files/LLVM/bin")
  if(_rad_omp_lib)
    add_library(OpenMP::OpenMP_CXX UNKNOWN IMPORTED GLOBAL)
    set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
      IMPORTED_LOCATION "${_rad_omp_lib}"
      INTERFACE_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-fopenmp=libomp>")
    # Language-gate to C/CXX/HIP so nvcc (-ccbin cl.exe) never sees LLVM's omp.h dir either.
    if(_rad_omp_inc_safe)
      set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "$<$<COMPILE_LANGUAGE:C,CXX,HIP>:${_rad_omp_inc_safe}>")
    endif()
    set(OpenMP_CXX_FOUND TRUE CACHE BOOL "Found VS LLVM OpenMP" FORCE)
    if(_rad_omp_dll)
      set(RAD_WIN_LIBOMP_DLL "${_rad_omp_dll}" CACHE FILEPATH "Path to libomp.dll for staging" FORCE)
    endif()
    message(STATUS "radiance(win): using OpenMP library ${_rad_omp_lib}")
  endif()
endfunction()

# Locate clang_rt.builtins-x86_64.lib for 128-bit integer helpers (__udivti3, __muloti4, etc.).
function(rad_win_find_builtins)
  if(RAD_WIN_BUILTINS_LIB)
    return()
  endif()
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
    OUTPUT_VARIABLE _res_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_res_dir)
    file(TO_CMAKE_PATH "${_res_dir}" _res_dir)
    find_library(_builtins NAMES clang_rt.builtins-x86_64 clang_rt.builtins
      HINTS "${_res_dir}/lib/windows" "${_res_dir}/lib" NO_DEFAULT_PATH)
    if(_builtins)
      set(RAD_WIN_BUILTINS_LIB "${_builtins}" CACHE FILEPATH "Clang compiler-rt builtins library" FORCE)
      message(STATUS "radiance(win): linking builtins ${_builtins}")
    endif()
  endif()
endfunction()

rad_win_find_openmp()
rad_win_find_builtins()

# Enable CUDA (nvcc -ccbin cl.exe) without letting CMake's Platform/Windows-MSVC.cmake
# clobber Clang GNU driver link variables (CMAKE_LINK_LIBRARY_FLAG, CMAKE_LINK_LIBRARY_SUFFIX,
# CMAKE_LIBRARY_PATH_FLAG, CMAKE_LINK_DEF_FILE_FLAG).
macro(rad_win_enable_cuda)
  if(WIN32)
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER OR NOT CMAKE_CUDA_HOST_COMPILER)
      find_program(_rad_win_msvc_cl cl)
      if(_rad_win_msvc_cl)
        set(CMAKE_CUDA_HOST_COMPILER "${_rad_win_msvc_cl}" CACHE FILEPATH
            "CUDA host compiler (MSVC cl.exe)" FORCE)
        message(STATUS "radiance(win): using CUDA host compiler ${CMAKE_CUDA_HOST_COMPILER}")
      endif()
    endif()
    foreach(_rad_var IN ITEMS
        CMAKE_LIBRARY_PATH_FLAG
        CMAKE_LINK_LIBRARY_FLAG
        CMAKE_LINK_LIBRARY_SUFFIX
        CMAKE_LINK_DEF_FILE_FLAG)
      if(DEFINED ${_rad_var})
        set(_rad_had_${_rad_var} TRUE)
        set(_rad_saved_${_rad_var} "${${_rad_var}}")
      else()
        set(_rad_had_${_rad_var} FALSE)
      endif()
    endforeach()
  endif()
  enable_language(CUDA)
  if(WIN32)
    foreach(_rad_var IN ITEMS
        CMAKE_LIBRARY_PATH_FLAG
        CMAKE_LINK_LIBRARY_FLAG
        CMAKE_LINK_LIBRARY_SUFFIX
        CMAKE_LINK_DEF_FILE_FLAG)
      if(_rad_had_${_rad_var})
        set(${_rad_var} "${_rad_saved_${_rad_var}}")
      else()
        unset(${_rad_var})
      endif()
    endforeach()
  endif()
endmacro()

# Apply Windows plugin DLL configuration:
#   - Export all plugin entry points cleanly without modifying abi/ headers.
#   - Delay-load virtual `radiance_host.dll` redirected to the host `.exe` by rad_delayload_hook.cpp.
#   - Link `radiance::win_compat` for POSIX shims used by host plugins (libavx, libref, etc.).
function(rad_win_plugin tgt kind)
  if(NOT WIN32)
    return()
  endif()
  set(_hook "${RAD_WIN_DELAYLOAD_HOOK}")
  if(NOT _hook AND EXISTS "${_RAD_WIN_PLUGIN_MODULE_DIR}/rad_delayload_hook.cpp")
    set(_hook "${_RAD_WIN_PLUGIN_MODULE_DIR}/rad_delayload_hook.cpp")
  endif()
  if(NOT EXISTS "${_hook}")
    message(FATAL_ERROR "rad_win_plugin(${tgt}): missing rad_delayload_hook.cpp at '${_hook}'")
  endif()

  target_sources(${tgt} PRIVATE "${_hook}")
  set_target_properties(${tgt} PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "${RAD_PLUGIN_OUT}/${kind}"
    LIBRARY_OUTPUT_DIRECTORY "${RAD_PLUGIN_OUT}/${kind}"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugin_implibs/${kind}")

  if(TARGET radiance::host_imports)
    target_link_libraries(${tgt} PRIVATE radiance::host_imports delayimp)
    target_link_options(${tgt} PRIVATE "-Wl,/DELAYLOAD:radiance_host.dll")
  endif()
  if(TARGET radiance::win_compat)
    target_link_libraries(${tgt} PRIVATE radiance::win_compat)
  endif()
  if(RAD_WIN_BUILTINS_LIB)
    target_link_libraries(${tgt} PRIVATE "${RAD_WIN_BUILTINS_LIB}")
  endif()
  # Keep /FORCE:UNRESOLVED off: every host symbol MUST resolve through radiance_host.lib
  # so missing ABI exports are caught at link time, not at runtime.
endfunction()
