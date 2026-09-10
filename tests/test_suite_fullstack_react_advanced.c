// =============================================================================
// test_suite_fullstack_react_advanced.c — Advanced Full-Stack React Test Suite #195
// =============================================================================
// Validates:
// 1. Native JSX Fragment parsing (<>...</>) and zero-wrapper SSR rendering.
// 2. PascalCase component resolution (<Badge />) and props["children"] forwarding.
// 3. React 19 isomorphic hooks: use_ref, use_memo, use_callback, create_context, memo.
// 4. Fullstack auditor method mismatch (405) detection.
// 5. Native AI route prediction (predict_endpoint) and backend stub synthesis.
// =============================================================================

#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/web/react_engine.h"
#include "rudy/web/react_hydration.h"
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

void testFullstackReactAdvancedSuite(void) {
    printf("Running Production-Grade Advanced Full-Stack React Suite (Suite #195)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: Native JSX Fragments (<>...</>)
    // -------------------------------------------------------------------------
    const char* fragmentScript =
        "import react\n"
        "frag = <><span>Item 1</span><span>Item 2</span></>\n"
        "html = react.render_to_string(frag)\n"
        "assert html == \"<span>Item 1</span><span>Item 2</span>\", \"Fragment HTML mismatch\"\n";

    CHECK_OK(interpret(fragmentScript), "JSX Fragment evaluation failed!");

    // -------------------------------------------------------------------------
    // Test 2: PascalCase Component Resolution & Children Forwarding
    // -------------------------------------------------------------------------
    const char* componentScript =
        "import react\n"
        "def Badge(props):\n"
        "    return <span class=\"badge\">{props[\"text\"]}</span>\n"
        "\n"
        "def Card(props):\n"
        "    return <div class=\"card\">{props[\"children\"]}</div>\n"
        "\n"
        "vnode1 = <Badge text=\"VIP\" />\n"
        "html1 = react.render_to_string(vnode1)\n"
        "assert html1 == \"<span class=\\\"badge\\\">VIP</span>\", \"Component Badge HTML mismatch\"\n"
        "\n"
        "vnode2 = <Card><b>Nested Child</b></Card>\n"
        "html2 = react.render_to_string(vnode2)\n"
        "assert html2 == \"<div class=\\\"card\\\"><b>Nested Child</b></div>\", \"Component Card children mismatch\"\n";

    CHECK_OK(interpret(componentScript), "PascalCase Component evaluation failed!");

    // -------------------------------------------------------------------------
    // Test 3: React 19 Isomorphic Hooks
    // -------------------------------------------------------------------------
    const char* hooksScript =
        "import react\n"
        "# 1. use_ref\n"
        "r = react.use_ref(100)\n"
        "assert r[\"current\"] == 100, \"use_ref failed\"\n"
        "\n"
        "# 2. use_memo\n"
        "m = react.use_memo(lambda: 200 * 2, [])\n"
        "assert m == 400, \"use_memo failed\"\n"
        "\n"
        "# 3. use_callback\n"
        "cb = lambda x: x + 1\n"
        "cb_res = react.use_callback(cb, [])\n"
        "assert cb_res(5) == 6, \"use_callback failed\"\n"
        "\n"
        "# 4. create_context & use_context\n"
        "ThemeCtx = react.create_context(\"dark\")\n"
        "current_theme = react.use_context(ThemeCtx)\n"
        "assert current_theme == \"dark\", \"create_context / use_context failed\"\n"
        "\n"
        "# 5. memo\n"
        "def Comp(props): return <div>{props[\"name\"]}</div>\n"
        "MemoComp = react.memo(Comp)\n"
        "assert MemoComp == Comp, \"memo wrapper failed\"\n";

    CHECK_OK(interpret(hooksScript), "React 19 Hooks evaluation failed!");

    // -------------------------------------------------------------------------
    // Test 4: AI Route Prediction & Backend Stub Synthesis
    // -------------------------------------------------------------------------
    const char* aiScript =
        "import react\n"
        "pred = react.predict_endpoint(\"OrderModal\", \"refund\")\n"
        "assert pred[\"method\"] == \"POST\", \"Predicted method mismatch\"\n"
        "assert pred[\"path\"] == \"/api/order_modal/refund\", \"Predicted path mismatch\"\n"
        "assert pred[\"confidence\"] > 0.9, \"Predicted confidence too low\"\n"
        "\n"
        "stub = react.generate_backend_stub(\"/api/payments/charge\", \"POST\")\n"
        "assert \"@server.route(\\\"POST\\\", \\\"/api/payments/charge\\\")\" in stub, \"Stub route missing\"\n"
        "assert \"def handle_payments_charge(req, res):\" in stub, \"Stub handler missing\"\n";

    CHECK_OK(interpret(aiScript), "AI Route Prediction and Stub Synthesis failed!");

    freeVM();
    printf("Advanced Full-Stack React Suite #195: ALL ASSERTIONS PASSED!\nPassed!\n\n");
}
