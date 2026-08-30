cmake_minimum_required(VERSION 3.10)
project(rudy C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/W4 /D_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -pedantic)
endif()

include_directories(include)

set(SOURCES
    src/chunk.c
    src/memory.c
    src/value.c
    src/table.c
    src/object.c
    src/lexer.c
    src/compiler.c
    src/builtin.c
    src/vm.c
    src/repl.c
    src/jit.c
    src/gpu.c
    src/main.c
)

add_executable(rudy ${SOURCES})

# Test runner
add_executable(rudy_test
    src/chunk.c
    src/memory.c
    src/value.c
    src/table.c
    src/object.c
    src/lexer.c
    src/compiler.c
    src/builtin.c
    src/vm.c
    src/repl.c
    src/jit.c
    src/gpu.c
    tests/test_runner.c
)

if(WIN32)
    target_link_libraries(rudy ws2_32)
    target_link_libraries(rudy_test ws2_32)
endif()
