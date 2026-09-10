// tests/test_suite_ai_e2e_semantic.c
// Test Suite #199: Rudy AI Semantic Codebase AST Embedding & Autonomous In-Memory E2E Test Runner
#include "test_suites.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define CHECK_OK(expr, msg) do { \
    InterpretResult r = (expr); \
    if (r != INTERPRET_OK) { \
        printf("FAIL: %s (at %s:%d)\n", msg, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testAiE2eSemanticSuite(void) {
    printf("Running AI Semantic AST Embedding & Autonomous E2E Runner Suite (Suite #199)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: Module version verification
    // -------------------------------------------------------------------------
    const char* versionScript =
        "import ast_embed\n"
        "import e2e\n"
        "v_embed = ast_embed.version()\n"
        "assert 'Semantic AST Embedding Engine' in v_embed, 'ast_embed version string mismatch'\n"
        "assert '64D' in v_embed, '64D dimension missing from version'\n"
        "v_e2e = e2e.version()\n"
        "assert 'Autonomous In-Memory AI E2E Runner' in v_e2e, 'e2e version string mismatch'\n"
        "assert 'Node-Free' in v_e2e, 'Node-free tag missing from e2e version'\n";

    CHECK_OK(interpret(versionScript), "Module version verification failed!");

    // -------------------------------------------------------------------------
    // Test 2: AST Scanning and 64D Vector Indexing
    // -------------------------------------------------------------------------
    const char* scanScript =
        "import ast_embed\n"
        "scan_res = ast_embed.scan('examples')\n"
        "assert scan_res['scanned_dir'] == 'examples', 'Scanned directory mismatch'\n"
        "assert scan_res['dimension'] == 64, 'Vector embedding dimension should be 64'\n"
        "assert scan_res['entities_indexed'] >= 0, 'Entities count should be non-negative'\n";

    CHECK_OK(interpret(scanScript), "AST scanning and vector indexing failed!");

    // -------------------------------------------------------------------------
    // Test 3: Semantic Vector Search
    // -------------------------------------------------------------------------
    const char* searchScript =
        "import ast_embed\n"
        "ast_embed.scan('examples')\n"
        "matches = ast_embed.search('route handler endpoint', 3)\n"
        "assert type(matches) == 'list', 'Search results should be a list'\n";

    CHECK_OK(interpret(searchScript), "Semantic vector search failed!");

    // -------------------------------------------------------------------------
    // Test 4: Frontend-Backend Correlation Triangulation
    // -------------------------------------------------------------------------
    const char* correlateScript =
        "import ast_embed\n"
        "corr = ast_embed.correlate()\n"
        "assert 'connected_pairs' in corr, 'Missing connected_pairs'\n"
        "assert 'missing_routes' in corr, 'Missing missing_routes'\n"
        "assert 'method_mismatches' in corr, 'Missing method_mismatches'\n"
        "assert 'total_entities' in corr, 'Missing total_entities'\n";

    CHECK_OK(interpret(correlateScript), "Correlation triangulation failed!");

    // -------------------------------------------------------------------------
    // Test 5: Autonomous Journey Discovery
    // -------------------------------------------------------------------------
    const char* discoverScript =
        "import e2e\n"
        "journeys = e2e.discover('examples')\n"
        "assert type(journeys) == 'list', 'Discovered journeys should be a list'\n"
        "assert len(journeys) >= 1, 'At least 1 journey should be discovered'\n"
        "first = journeys[0]\n"
        "assert 'id' in first, 'Missing journey id'\n"
        "assert 'title' in first, 'Missing journey title'\n"
        "assert 'steps' in first, 'Missing journey steps'\n";

    CHECK_OK(interpret(discoverScript), "Autonomous journey discovery failed!");

    // -------------------------------------------------------------------------
    // Test 6: In-Memory Headless E2E Execution
    // -------------------------------------------------------------------------
    const char* runScript =
        "import e2e\n"
        "res = e2e.run({'dir': 'examples', 'verbose': False})\n"
        "assert res['total_journeys'] >= 1, 'Total journeys should be >= 1'\n"
        "assert res['total_steps'] >= 1, 'Total steps should be >= 1'\n"
        "assert res['avg_latency_ms'] >= 0.0, 'Latency should be non-negative'\n"
        "assert res['success_rate'] >= 0.0, 'Success rate should be non-negative'\n";

    CHECK_OK(interpret(runScript), "In-memory headless E2E execution failed!");

    // -------------------------------------------------------------------------
    // Test 7: Cached Report Access
    // -------------------------------------------------------------------------
    const char* reportScript =
        "import e2e\n"
        "rep = e2e.report()\n"
        "assert 'total_journeys' in rep, 'Missing total_journeys in report'\n"
        "assert 'passed_journeys' in rep, 'Missing passed_journeys in report'\n"
        "assert 'success_rate' in rep, 'Missing success_rate in report'\n";

    CHECK_OK(interpret(reportScript), "Cached report access failed!");

    printf("AI Semantic AST & Autonomous E2E Suite #199: ALL ASSERTIONS PASSED!\n");
    freeVM();
}
