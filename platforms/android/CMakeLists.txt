cmake_minimum_required(VERSION 3.10)
project(rudy_android C)

set(CMAKE_C_STANDARD 11)

include_directories(../../include)

file(GLOB RUDY_SOURCES
    ../../src/*.c
)

add_library(rudy_native SHARED
    
    rudy_jni.c
)

target_link_libraries(rudy_native
    android
    log
    m
)