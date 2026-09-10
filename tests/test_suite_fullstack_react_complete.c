#include "test_suites.h"
#include "rudy/web/react_engine.h"
#include "rudy/tooling/audit_engine.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s) at %s:%d\n", (msg), #cond, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static InterpretResult runScript(const char* source) {
    return interpret(source);
}

void testFullstackReactCompleteSuite(void) {
    printf("Running Production-Grade Full-Stack React Complete Test Suite (Pillars 1-4)...\n");
    initVM();

    // 1. Pillar 1: Native JSX Parser in Rudy Compiler
    const char* script1 =
        "vnode = <div class=\"container\" id=\"main\"><span class=\"title\">Native JSX in Rudy</span></div>\n"
        "assert vnode['type'] == 'div'\n"
        "assert vnode['props']['class'] == 'container'\n"
        "assert vnode['props']['id'] == 'main'\n"
        "assert len(vnode['children']) == 1\n"
        "assert vnode['children'][0]['type'] == 'span'\n"
        "\n"
        "# Self closing tag\n"
        "img_tag = <img src=\"/brand.png\" alt=\"Logo\" />\n"
        "assert img_tag['type'] == 'img'\n"
        "assert img_tag['props']['src'] == '/brand.png'\n"
        "assert len(img_tag['children']) == 0\n"
        "\n"
        "# Embedded dynamic expressions\n"
        "username = 'Rudy Architect'\n"
        "profile = <div class=\"profile\"><h2>{username}</h2></div>\n"
        "assert profile['type'] == 'div'\n"
        "assert profile['children'][0]['children'][0] == 'Rudy Architect'\n";
    TEST_ASSERT(runScript(script1) == INTERPRET_OK, "Pillar 1: Native JSX Parser in Rudy Compiler");

    // 2. Pillar 2: Project-Wide Missing Endpoint & Integrity Auditor
    const char* script2 =
        "import react\n"
        "# Test programmatic audit API\n"
        "routes = [{'path': '/api/v1/auth', 'method': 'POST'}, {'path': '/api/v1/data', 'method': 'GET'}]\n"
        "comps = [{'name': 'AuthWidget', 'action': '/api/v1/auth', 'method': 'POST'}]\n"
        "audit = react.validate_integrity(routes, comps)\n"
        "assert audit['passed'] == True\n"
        "assert audit['status'] == 'PASSED'\n"
        "assert len(audit['missing_endpoints']) == 0\n"
        "assert len(audit['ghost_endpoints']) == 1\n";
    TEST_ASSERT(runScript(script2) == INTERPRET_OK, "Pillar 2: Integrity Auditor API");

    // 3. Pillar 3: Client Hydration & React 19 Hooks
    const char* script3 =
        "import react\n"
        "state_pair = react.use_state('idle')\n"
        "assert state_pair[0] == 'idle'\n"
        "\n"
        "reducer_pair = react.use_reducer(None, 0)\n"
        "assert reducer_pair[0] == 0\n"
        "\n"
        "# Generate Full HTML Document with Hydration Script\n"
        "app_vnode = <section class=\"hero\"><h1>Instant Hydration</h1></section>\n"
        "full_page = react.hydrate_page(app_vnode, {'theme': 'dark'}, '/assets/bundle.js', 'Dashboard')\n"
        "assert '<!DOCTYPE html>' in full_page\n"
        "assert '<div id=\"root\">' in full_page\n"
        "assert '<h1>Instant Hydration</h1>' in full_page\n"
        "assert 'ReactDOM.hydrateRoot' in full_page\n"
        "assert '__RUDY_PROPS__' in full_page\n"
        "assert 'dark' in full_page\n";
    TEST_ASSERT(runScript(script3) == INTERPRET_OK, "Pillar 3: Client Hydration & Hooks");

    // 4. Pillar 4: Native AI Neural Training Pipeline & .rmdl export
    const char* script4 =
        "import react\n"
        "train_res = react.train_model({'prompt': 'test'}, 3, 0.002, 'test_react_model.rmdl')\n"
        "assert train_res['status'] == 'TRAINED_AND_EXPORTED'\n"
        "assert train_res['epochs'] == 3\n"
        "assert train_res['weights_exported'] == True\n"
        "assert 'test_react_model.rmdl' in train_res['output_path']\n";
    TEST_ASSERT(runScript(script4) == INTERPRET_OK, "Pillar 4: AI Model Training Pipeline");

    freeVM();
    printf("Production-Grade Full-Stack React Complete Test Suite: ALL 4 PILLARS PASSED!\nPassed!\n\n");
}
