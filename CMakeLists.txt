cmake_minimum_required(VERSION 3.16)
project(nanoRAG CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# NANORAG_NATIVE bakes in this machine's exact instruction set. Great for local
# work, wrong for CI: a -march=native binary can fault with an illegal
# instruction on a different CPU. CI turns it off and leans on the runtime
# dispatch instead.
option(NANORAG_NATIVE "Build for the host CPU (-march=native)" ON)

add_library(nanorag_flags INTERFACE)

if(MSVC)
  target_compile_options(nanorag_flags INTERFACE /O2 /arch:AVX2 /W4 /permissive-)
else()
  target_compile_options(nanorag_flags INTERFACE -O3 -funroll-loops -Wall -Wextra)
  if(NANORAG_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
    if(HAS_MARCH_NATIVE)
      target_compile_options(nanorag_flags INTERFACE -march=native)
    endif()
  else()
    # Portable baseline. The AVX2 kernels get their own per-file flags so the
    # rest of the binary stays runnable on pre-AVX2 hardware.
    target_compile_options(nanorag_flags INTERFACE -mno-avx)
  endif()
endif()

add_library(nanorag_core INTERFACE)
target_include_directories(nanorag_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nanorag_core INTERFACE nanorag_flags)

add_executable(nanorag_gen src/gen_data.cpp)
target_link_libraries(nanorag_gen PRIVATE nanorag_core)

add_executable(nanorag_info src/info.cpp)
target_link_libraries(nanorag_info PRIVATE nanorag_core)
