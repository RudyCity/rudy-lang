cmake_minimum_required(VERSION 3.10)
project(rudy C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# H-2: Allow CI to enable -Werror via -DRUDY_WERROR=ON without breaking local builds.
option(RUDY_WERROR "Treat all compiler warnings as errors (used by CI)" OFF)

if(MSVC)
    add_compile_options(/W4 /D_CRT_SECURE_NO_WARNINGS)
    if(RUDY_WERROR)
        add_compile_options(/WX)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -pedantic)
    if(RUDY_WERROR)
        add_compile_options(-Werror)
    endif()
endif()

include_directories(include)

# Core interpreter source files. Used by every executable that needs the VM.
set(RUDY_CORE_SOURCES
    src/chunk.c
    src/memory.c
    src/value.c
    src/table.c
    src/object.c
    src/lexer.c
    src/compiler.c
    src/vm.c
    src/jit.c
    src/gpu.c
    src/builtin.c
    src/format.c
    src/repl.c
)

# Main CLI executable.
add_executable(rudy ${RUDY_CORE_SOURCES} src/main.c)

# Core unit test runner (covers lexer/compiler/VM/GC/JIT/builtins).
add_executable(rudy_test ${RUDY_CORE_SOURCES} tests/test_runner.c)

if(WIN32)
    target_link_libraries(rudy ws2_32)
    target_link_libraries(rudy_test ws2_32)
endif()

# H-1: Cross-platform test binaries.
# Each test links only against the platform layer it needs, NOT the full interpreter,
# so they remain focused regression tests for the OS abstraction boundary.
if(WIN32)
    add_executable(rudy_test_socket_win tests/platform/test_socket_windows.c)
    target_link_libraries(rudy_test_socket_win ws2_32)
    target_compile_definitions(rudy_test_socket_win PRIVATE _WIN32_WINNT=0x0601)
else()
    add_executable(rudy_test_socket_posix tests/platform/test_socket_posix.c)
endif()

add_executable(rudy_test_threads tests/platform/test_threads.c)
if(WIN32)
    target_compile_definitions(rudy_test_threads PRIVATE _WIN32_WINNT=0x0601)
else()
    target_link_libraries(rudy_test_threads pthread)
endif()

# H-3: Optional benchmark binaries.
option(RUDY_BUILD_BENCH "Build benchmark programs" OFF)
if(RUDY_BUILD_BENCH)
    add_executable(rudy_bench_runner ${RUDY_CORE_SOURCES} benchmarks/bench_runner.c)
    if(WIN32)
        target_link_libraries(rudy_bench_runner ws2_32)
    endif()
endif()
