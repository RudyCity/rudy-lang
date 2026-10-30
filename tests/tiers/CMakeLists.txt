cmake_minimum_required(VERSION 3.10)
project(rudy_tier_tests C)
set(CMAKE_C_STANDARD 11)

if(NOT WIN32)
    find_package(Threads REQUIRED)
endif()

add_executable(rudy_tier_budget_test
    test_tier_budget.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tier_budget_test PRIVATE ../../include)

add_executable(rudy_tensor_residency_test
    test_tensor_residency.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_residency_test PRIVATE ../../include)

add_executable(rudy_tensor_transfer_test
    test_tensor_transfer.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_transfer_test PRIVATE ../../include)

add_executable(rudy_tensor_file_adapter_test
    test_tensor_file_adapter.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_file_adapter_test PRIVATE ../../include)

add_executable(rudy_tensor_mmap_adapter_test
    test_tensor_mmap_adapter.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_tensor_mmap_adapter.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_mmap_adapter_test PRIVATE ../../include)

add_executable(rudy_tensor_worker_pool_test
    test_tensor_worker_pool.c
    ../../src/ai/rudy_tensor_worker_pool.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_worker_pool_test PRIVATE ../../include)

add_executable(rudy_tensor_cuda_adapter_test
    test_tensor_cuda_adapter.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_tensor_cuda_adapter.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_tensor_cuda_adapter_test PRIVATE ../../include)

add_executable(rudy_llama_scheduler_bridge_test
    test_llama_scheduler_bridge.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_llama_scheduler_bridge_test PRIVATE ../../include)

add_executable(rudy_gguf_tensor_inventory_test
    test_gguf_tensor_inventory.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_gguf_tensor_inventory_test PRIVATE ../../include)

add_executable(rudy_llama_prefetch_planner_test
    test_llama_prefetch_planner.c
    ../../src/ai/rudy_llama_prefetch_planner.c
    ../../src/ai/rudy_tensor_mmap_adapter.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_llama_prefetch_planner_test PRIVATE ../../include)

add_executable(rudy_llama_layer_cache_test
    test_llama_layer_cache.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_llama_layer_cache.c
    ../../src/ai/rudy_llama_prefetch_planner.c
    ../../src/ai/rudy_tensor_mmap_adapter.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_worker_pool.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_llama_layer_cache_test PRIVATE ../../include)

add_executable(rudy_llama_layer_scheduler_test
    test_llama_layer_scheduler.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_llama_layer_scheduler.c
    ../../src/ai/rudy_llama_layer_cache.c
    ../../src/ai/rudy_llama_prefetch_planner.c
    ../../src/ai/rudy_tensor_mmap_adapter.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_worker_pool.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_llama_layer_scheduler_test PRIVATE ../../include)

add_executable(rudy_layer_cache_probe
    ../../tools/dev/rudy_layer_cache_probe.c
    ../../src/core/sha256.c
    ../../src/ai/rudy_llama_layer_cache.c
    ../../src/ai/rudy_llama_prefetch_planner.c
    ../../src/ai/rudy_tensor_mmap_adapter.c
    ../../src/ai/rudy_tensor_file_adapter.c
    ../../src/ai/rudy_tensor_worker_pool.c
    ../../src/ai/rudy_tensor_transfer.c
    ../../src/ai/rudy_llama_scheduler_bridge.c
    ../../src/ai/rudy_gguf_tensor_inventory.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_layer_cache_probe PRIVATE ../../include)

add_executable(rudy_residency_concurrency_test
    test_residency_concurrency.c
    ../../src/ai/rudy_tensor_residency.c
    ../../src/ai/rudy_tier_budget.c)
target_include_directories(rudy_residency_concurrency_test PRIVATE ../../include)

if(NOT WIN32)
    target_link_libraries(rudy_tensor_residency_test Threads::Threads)
    target_link_libraries(rudy_tensor_transfer_test Threads::Threads)
    target_link_libraries(rudy_tensor_file_adapter_test Threads::Threads)
    target_link_libraries(rudy_tensor_mmap_adapter_test Threads::Threads)
    target_link_libraries(rudy_tensor_worker_pool_test Threads::Threads)
    target_link_libraries(rudy_tensor_cuda_adapter_test Threads::Threads)
    target_link_libraries(rudy_llama_scheduler_bridge_test Threads::Threads)
    target_link_libraries(rudy_gguf_tensor_inventory_test Threads::Threads)
    target_link_libraries(rudy_llama_prefetch_planner_test Threads::Threads)
    target_link_libraries(rudy_llama_layer_cache_test Threads::Threads)
    target_link_libraries(rudy_llama_layer_scheduler_test Threads::Threads)
    target_link_libraries(rudy_layer_cache_probe Threads::Threads)
    target_link_libraries(rudy_residency_concurrency_test Threads::Threads)
endif()

enable_testing()
add_test(NAME tier_budget COMMAND rudy_tier_budget_test)
add_test(NAME tensor_residency COMMAND rudy_tensor_residency_test)
add_test(NAME tensor_transfer COMMAND rudy_tensor_transfer_test)
add_test(NAME tensor_file_adapter COMMAND rudy_tensor_file_adapter_test)
add_test(NAME tensor_mmap_adapter COMMAND rudy_tensor_mmap_adapter_test)
add_test(NAME tensor_worker_pool COMMAND rudy_tensor_worker_pool_test)
add_test(NAME tensor_cuda_adapter COMMAND rudy_tensor_cuda_adapter_test)
add_test(NAME llama_scheduler_bridge COMMAND rudy_llama_scheduler_bridge_test)
add_test(NAME gguf_tensor_inventory COMMAND rudy_gguf_tensor_inventory_test)
add_test(NAME llama_prefetch_planner COMMAND rudy_llama_prefetch_planner_test)
add_test(NAME llama_layer_cache COMMAND rudy_llama_layer_cache_test)
add_test(NAME llama_layer_scheduler COMMAND rudy_llama_layer_scheduler_test)
add_test(NAME residency_concurrency COMMAND rudy_residency_concurrency_test)
