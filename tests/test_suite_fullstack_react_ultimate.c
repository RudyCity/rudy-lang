// tests/test_suite_fullstack_react_ultimate.c
// Test Suite #197: Rudy Ultimate Full-Stack React Reconciler, Differential Patching & Autonomous Self-Healing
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

void testFullstackReactUltimateSuite(void) {
    printf("Running Production-Grade Ultimate Full-Stack React Suite (Suite #197)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: Virtual DOM Diffing Engine (react.diff)
    // -------------------------------------------------------------------------
    const char* diffScript =
        "import react\n"
        "old_node = <button class=\"btn-default\" id=\"submit-btn\">{\"Kirim\"}</button>\n"
        "new_node = <button class=\"btn-primary\" id=\"submit-btn\">{\"Kirim Data\"}</button>\n"
        "patches = react.diff(old_node, new_node)\n"
        "assert len(patches) > 0, 'Patches list must not be empty'\n"
        "patch_types = [p['type'] for p in patches]\n"
        "assert 'UPDATE_PROPS' in patch_types or 'UPDATE_TEXT' in patch_types, 'Expected prop or text patch'\n"
        "serialized = react.serialize_patches(patches)\n"
        "assert len(serialized) > 0, 'Serialized patches empty'\n";

    CHECK_OK(interpret(diffScript), "VDOM Diffing test failed!");

    // -------------------------------------------------------------------------
    // Test 2: Virtual DOM Patching Engine (react.patch)
    // -------------------------------------------------------------------------
    const char* patchScript =
        "import react\n"
        "vnode = <div class=\"container\">{\"Awal\"}</div>\n"
        "manual_patches = [\n"
        "    {'type': 'UPDATE_PROPS', 'path': 'root', 'set_props': {'class': 'container active'}, 'remove_props': []}\n"
        "]\n"
        "patched_node = react.patch(vnode, manual_patches)\n"
        "assert patched_node['props']['class'] == 'container active', 'Patched class prop mismatch'\n";

    CHECK_OK(interpret(patchScript), "VDOM Patching test failed!");

    // -------------------------------------------------------------------------
    // Test 3: Autonomous Self-Healing Patch Synthesis (react.self_heal)
    // -------------------------------------------------------------------------
    const char* healScript =
        "import react\n"
        "backend_routes = [\n"
        "    {'path': '/api/users', 'method': 'GET'},\n"
        "    {'path': '/api/billing/charge', 'method': 'POST'}\n"
        "]\n"
        "frontend_components = [\n"
        "    {'component': 'UserList', 'action': '/api/users', 'method': 'GET'},\n"
        "    {'component': 'CheckoutForm', 'action': '/api/billing/charge', 'method': 'GET'},\n"
        "    {'component': 'OrderModal', 'action': '/api/orders/create', 'method': 'POST'}\n"
        "]\n"
        "heal_result = react.self_heal(backend_routes, frontend_components)\n"
        "assert heal_result['healed'] == True, 'Self healing must detect and generate patches'\n"
        "assert heal_result['total_issues'] >= 2, 'Must detect 405 method mismatch and 404 missing route'\n"
        "patch_actions = [p['action'] for p in heal_result['patches']]\n"
        "assert 'SYNTHESIZE_ROUTE' in patch_actions, 'Missing SYNTHESIZE_ROUTE patch'\n"
        "assert 'ADD_METHOD_HANDLER' in patch_actions, 'Missing ADD_METHOD_HANDLER patch'\n";

    CHECK_OK(interpret(healScript), "Autonomous Self-Healing test failed!");

    // -------------------------------------------------------------------------
    // Test 4: Multi-Round Convergence Loop (react.run_self_healing_cycle)
    // -------------------------------------------------------------------------
    const char* cycleScript =
        "import react\n"
        "routes = [{'path': '/api/health', 'method': 'GET'}]\n"
        "components = [\n"
        "    {'component': 'HealthBadge', 'action': '/api/health', 'method': 'GET'},\n"
        "    {'component': 'AnalyticsWidget', 'action': '/api/analytics/realtime', 'method': 'GET'}\n"
        "]\n"
        "report = react.run_self_healing_cycle(routes, components, 5)\n"
        "assert report['status'] == 'CONVERGED', 'Healing cycle did not converge'\n"
        "assert report['initial_health_score'] == 50.0, 'Initial health score mismatch'\n"
        "assert report['final_health_score'] == 100.0, 'Final health score must reach 100%'\n"
        "assert report['remaining_issues_count'] == 0, 'Remaining issues must be zero'\n";

    CHECK_OK(interpret(cycleScript), "Convergence Loop test failed!");

    // -------------------------------------------------------------------------
    // Test 5: In-Memory Full-Stack HTTP Test Client (react.test_request)
    // -------------------------------------------------------------------------
    const char* testClientScript =
        "import react\n"
        "routes = [\n"
        "    {'path': '/api/users/:id', 'method': 'GET'},\n"
        "    {'path': '/api/checkout', 'method': 'POST'}\n"
        "]\n"
        "# 1. Test 200 OK with param pattern matching\n"
        "res_ok = react.test_request(routes, 'GET', '/api/users/9901')\n"
        "assert res_ok['status'] == 200, 'Expected 200 OK'\n"
        "assert res_ok['ok'] == True, 'Expected ok == True'\n"
        "\n"
        "# 2. Test 405 Method Not Allowed\n"
        "res_405 = react.test_request(routes, 'POST', '/api/users/9901')\n"
        "assert res_405['status'] == 405, 'Expected 405 Method Not Allowed'\n"
        "assert res_405['ok'] == False, 'Expected ok == False'\n"
        "\n"
        "# 3. Test 404 Not Found\n"
        "res_404 = react.test_request(routes, 'GET', '/api/non_existent')\n"
        "assert res_404['status'] == 404, 'Expected 404 Not Found'\n"
        "assert res_404['ok'] == False, 'Expected ok == False'\n";

    CHECK_OK(interpret(testClientScript), "In-Memory Test Client failed!");

    printf("Ultimate Full-Stack React Suite #197: ALL ASSERTIONS PASSED!\n");
    freeVM();
}
