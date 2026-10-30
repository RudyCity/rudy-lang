cmake_minimum_required(VERSION 3.10)
project(rudy_tier_tests C)
set(CMAKE_C_STANDARD 11)

add_executable(rudy_tier_budget_test
    test_tier_budget.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tier_budget_test PRIVATE ../../include)

add_executable(rudy_tensor_residency_test
    test_tensor_residency.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_residency_test PRIVATE ../../include)

enable_testing()
add_test(NAME tier_budget COMMAND rudy_tier_budget_test)
add_test(NAME tensor_residency COMMAND rudy_tensor_residency_test)
