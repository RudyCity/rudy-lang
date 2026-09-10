// =============================================================================
// test_suite_fullstack_react_extreme.c — Extreme Full-Stack React Suite #196
// =============================================================================
// Validates:
// 1. React 19 Direct RPC Server Actions ('use server') & dispatch_action.
// 2. Suspense streaming SSR with out-of-order fallback swap scripts.
// 3. Document Head & OpenGraph metadata hoisting into SSR HTML shells.
// 4. Vector semantic route search using cosine similarity ranking.
// 5. Full-stack architecture C4 knowledge graph export.
// =============================================================================

#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/web/react_engine.h"
#include "rudy/web/react_hydration.h"
#include "rudy/web/react_server_actions.h"
#include "rudy/ai/ai_fullstack_trainer.h"
#include "rudy/tooling/audit_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_OK(expr, msg) do { \
    InterpretResult r = (expr); \
    if (r != INTERPRET_OK) { \
        printf("FAIL: %s (at %s:%d)\n", msg, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testFullstackReactExtremeSuite(void) {
    printf("Running Production-Grade Extreme Full-Stack React Suite (Suite #196)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: React 19 Server Actions & Direct RPC Dispatch
    // -------------------------------------------------------------------------
    const char* actionScript =
        "import react\n"
        "def submit_order(payload):\n"
        "    return {'order_id': 9901, 'status': 'PAID', 'buyer': payload['user']}\n"
        "\n"
        "server_fn = react.server_action(submit_order, 'submit_order')\n"
        "assert server_fn['$$typeof'] == 'react.server_action', 'Server action type mismatch'\n"
        "assert '$ACTION_submit_order' in server_fn['action_id'], 'Action ID missing prefix'\n"
        "\n"
        "res = react.dispatch_action(server_fn['action_id'], {'user': 'Alice'})\n"
        "assert res['status'] == 'success', 'Action dispatch did not succeed'\n"
        "assert res['data']['order_id'] == 9901, 'Action data payload mismatch'\n"
        "assert res['data']['buyer'] == 'Alice', 'Action buyer mismatch'\n";

    CHECK_OK(interpret(actionScript), "React Server Actions test failed!");

    // -------------------------------------------------------------------------
    // Test 2: Suspense Streaming SSR & Fallback Swap Template
    // -------------------------------------------------------------------------
    const char* suspenseScript =
        "import react\n"
        "suspense_node = react.suspense({\n"
        "    'fallback': <div class=\"skeleton\">{\"Memuat Data...\"}</div>,\n"
        "    'children': <div class=\"content\">{\"Konten Async Selesai Dimuat\"}</div>\n"
        "})\n"
        "chunks = react.render_to_stream(suspense_node)\n"
        "assert len(chunks) > 0, 'Streaming chunks empty'\n"
        "full_stream = ''.join(chunks)\n"
        "assert 'data-suspense=\"pending\"' in full_stream, 'Pending suspense attribute missing'\n"
        "assert 'Memuat Data...' in full_stream, 'Fallback HTML missing in stream'\n"
        "assert '<template id=' in full_stream, 'Template element missing in stream'\n"
        "assert 'Konten Async Selesai Dimuat' in full_stream, 'Resolved children missing'\n"
        "assert '$RUDY_RESOLVE_SUSPENSE' in full_stream, 'Swap script missing in stream'\n";

    CHECK_OK(interpret(suspenseScript), "Suspense Streaming SSR test failed!");

    // -------------------------------------------------------------------------
    // Test 3: Document Head & OpenGraph Hoisting
    // -------------------------------------------------------------------------
    const char* headScript =
        "import react\n"
        "head_html = react.create_head({\n"
        "    'title': 'Rudy Extreme Dashboard',\n"
        "    'meta': [\n"
        "        {'name': 'viewport', 'content': 'width=device-width, initial-scale=1.0'},\n"
        "        {'property': 'og:title', 'content': 'Rudy Extreme Dashboard'}\n"
        "    ]\n"
        "})\n"
        "assert '<title>Rudy Extreme Dashboard</title>' in head_html, 'Head title missing'\n"
        "assert 'name=\"viewport\"' in head_html, 'Viewport meta missing'\n"
        "assert 'property=\"og:title\"' in head_html, 'OpenGraph meta missing'\n"
        "assert react.get_head_tags() == head_html, 'get_head_tags mismatch'\n";

    CHECK_OK(interpret(headScript), "Document Head Hoisting test failed!");

    // -------------------------------------------------------------------------
    // Test 4: Vector Semantic Route Search via Cosine Similarity
    // -------------------------------------------------------------------------
    const char* searchScript =
        "import react\n"
        "routes = [\n"
        "    {'path': '/api/users/profile', 'method': 'GET'},\n"
        "    {'path': '/api/billing/checkout', 'method': 'POST'},\n"
        "    {'path': '/api/billing/refund', 'method': 'POST'},\n"
        "    {'path': '/api/products/search', 'method': 'GET'}\n"
        "]\n"
        "matches = react.semantic_route_search('checkout payment billing', routes, 2)\n"
        "assert len(matches) == 2, 'Top-K search results count mismatch'\n"
        "assert matches[0]['path'] == '/api/billing/checkout', 'Top match path mismatch'\n"
        "assert matches[0]['similarity'] > 0.3, 'Similarity score too low'\n"
        "assert matches[0]['rank'] == 1, 'Top match rank mismatch'\n";

    CHECK_OK(interpret(searchScript), "Semantic Route Search test failed!");

    // -------------------------------------------------------------------------
    // Test 5: Full-Stack Architecture C4 Knowledge Graph
    // -------------------------------------------------------------------------
    const char* graphScript =
        "import react\n"
        "routes = [{'path': '/api/orders', 'method': 'POST'}]\n"
        "components = [{'name': 'OrderButton', 'action': '/api/orders', 'method': 'POST'}]\n"
        "graph = react.export_fullstack_graph(routes, components)\n"
        "assert graph['schema'] == 'rudy.c4.graph.v1', 'Graph schema mismatch'\n"
        "assert len(graph['nodes']) == 2, 'Graph nodes count mismatch'\n"
        "assert len(graph['edges']) == 1, 'Graph edges count mismatch'\n"
        "assert graph['edges'][0]['source'] == 'comp:OrderButton', 'Graph edge source mismatch'\n"
        "assert graph['edges'][0]['target'] == 'route:POST:/api/orders', 'Graph edge target mismatch'\n"
        "assert graph['edges'][0]['relation'] == 'invokes', 'Graph edge relation mismatch'\n";

    CHECK_OK(interpret(graphScript), "Full-Stack C4 Graph test failed!");

    printf("Extreme Full-Stack React Suite #196: ALL ASSERTIONS PASSED!\n");
    freeVM();
}
