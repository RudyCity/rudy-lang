#include "test_suites.h"
#include "rudy/web/react_engine.h"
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

void testReactEngineAndAiExportSuite(void) {
    printf("Running Rudy Native React Engine & Unified AI Export Test Suite...\n");
    initVM();

    // 1. Virtual DOM creation & render_to_string SSR
    const char* script1 =
        "import react\n"
        "el = react.create_element('div', {'className': 'card', 'id': 'root'}, [\n"
        "    react.create_element('h1', None, 'Halo Dunia'),\n"
        "    react.create_element('p', {'class': 'desc'}, 'Rendered via Rudy React SSR'),\n"
        "    react.create_element('img', {'src': '/logo.png', 'alt': 'Logo'})\n"
        "])\n"
        "html = react.render_to_string(el)\n"
        "assert '<div' in html\n"
        "assert 'class=\"card\"' in html\n"
        "assert 'id=\"root\"' in html\n"
        "assert '<h1>Halo Dunia</h1>' in html\n"
        "assert '<p class=\"desc\">Rendered via Rudy React SSR</p>' in html\n"
        "assert '<img' in html and '/>' in html\n";
    TEST_ASSERT(runScript(script1) == INTERPRET_OK, "react.create_element and render_to_string SSR");

    // 2. Functional components in Rudy
    const char* script2 =
        "import react\n"
        "def Badge(props):\n"
        "    return react.create_element('span', {'className': 'badge'}, props['label'])\n"
        "def Header(props):\n"
        "    return react.create_element('header', {'className': 'topbar'}, [\n"
        "        react.create_element('h2', None, props['title']),\n"
        "        Badge({'label': props['status']})\n"
        "    ])\n"
        "rendered = react.render_to_string(Header({'title': 'Dashboard', 'status': 'Online'}))\n"
        "assert '<header class=\"topbar\">' in rendered\n"
        "assert '<h2>Dashboard</h2>' in rendered\n"
        "assert '<span class=\"badge\">Online</span>' in rendered\n";
    TEST_ASSERT(runScript(script2) == INTERPRET_OK, "Functional React components in Rudy");

    // 3. QuickJS React Component Execution without Node.js (render_js_component)
    const char* script3 =
        "import react\n"
        "js_code = '''\n"
        "function ProductView(props) {\n"
        "    return React.createElement('div', { className: 'product-item' },\n"
        "        React.createElement('h3', null, props.name),\n"
        "        React.createElement('p', null, 'Price: ' + props.price)\n"
        "    );\n"
        "}\n"
        "'''\n"
        "html = react.render_js_component(js_code, {'name': 'Rudy Compiler', 'price': '$0'}, 'ProductView')\n"
        "assert '<div class=\"product-item\">' in html\n"
        "assert '<h3>Rudy Compiler</h3>' in html\n"
        "assert '<p>Price: $0</p>' in html\n";
    TEST_ASSERT(runScript(script3) == INTERPRET_OK, "QuickJS React Component Runner without Node.js");

    // 4. End-to-End Route Integrity & Missing Endpoint Auditor (404 detection)
    const char* script4 =
        "import react\n"
        "routes = [\n"
        "    {'path': '/api/products', 'method': 'GET'},\n"
        "    {'path': '/api/checkout', 'method': 'POST'}\n"
        "]\n"
        "# Case A: Fully connected\n"
        "comps_ok = [\n"
        "    {'name': 'ProductList', 'action': '/api/products', 'method': 'GET'},\n"
        "    {'name': 'CheckoutBtn', 'action': '/api/checkout', 'method': 'POST'}\n"
        "]\n"
        "audit_ok = react.validate_integrity(routes, comps_ok)\n"
        "assert audit_ok['passed'] == True\n"
        "assert audit_ok['status'] == 'PASSED'\n"
        "assert len(audit_ok['missing_endpoints']) == 0\n"
        "\n"
        "# Case B: Disconnected 404 endpoint detection\n"
        "comps_broken = [\n"
        "    {'name': 'OrderForm', 'action': '/api/orders/pay', 'method': 'POST'}\n"
        "]\n"
        "audit_fail = react.validate_integrity(routes, comps_broken)\n"
        "assert audit_fail['passed'] == False\n"
        "assert audit_fail['status'] == 'ANOMALIES_FOUND'\n"
        "assert len(audit_fail['missing_endpoints']) == 1\n"
        "assert audit_fail['missing_endpoints'][0]['endpoint'] == '/api/orders/pay'\n"
        "assert audit_fail['missing_endpoints'][0]['status'] == 'DISCONNECTED_404'\n";
    TEST_ASSERT(runScript(script4) == INTERPRET_OK, "react.validate_integrity missing endpoint detection");

    // 5. Unified Fullstack AI Training Dataset Exporter
    const char* script5 =
        "import react\n"
        "routes = [{'path': '/api/chat', 'method': 'POST'}]\n"
        "components = [{'name': 'ChatBox', 'action': '/api/chat', 'method': 'POST'}]\n"
        "meta = {'author': 'Rudy Developer', 'framework': 'Fullstack Rudy React'}\n"
        "dataset_json = react.export_for_ai(routes, components, meta)\n"
        "assert 'rudy.unified.fullstack.ai.v1' in dataset_json\n"
        "assert 'ai_training_pairs' in dataset_json\n"
        "assert 'ChatBox' in dataset_json\n"
        "assert '19.0.0' in react.version()\n";
    TEST_ASSERT(runScript(script5) == INTERPRET_OK, "react.export_for_ai dataset generation");

    // 6. js.eval_jsx expression props / children (T3 regression).
    // Attribute expressions are JavaScript and must be evaluated in expression
    // position (object literals, function expressions), a raising expression
    // must propagate as a catchable Rudy exception, and the parser must stay in
    // a sane state afterwards. Before the fix an expression prop that raised
    // left the value stack unwound and segfaulted the process.
    const char* script6 =
        "import js\n"
        "js.eval('function onTap() { return 1; }')\n"
        "v = js.eval_jsx('<button class=\"primary\" style={{color: \"red\"}} onClick={onTap}>Go</button>')\n"
        "assert v['tag'] == 'button'\n"
        "assert v['props']['class'] == 'primary'\n"
        "assert v['props']['style']['color'] == 'red'\n"
        "assert v['children'][0] == 'Go'\n"
        "try:\n"
        "    js.eval_jsx('<b onClick={missing_handler}>X</b>')\n"
        "except Exception:\n"
        "    caught = True\n"
        "assert caught\n"
        "after = js.eval_jsx('<i>{1 + 1}</i>')\n"
        "assert after['tag'] == 'i'\n"
        "assert after['children'][0] == 2\n";
    TEST_ASSERT(runScript(script6) == INTERPRET_OK, "js.eval_jsx expression props and error recovery");

    freeVM();
    printf("React Engine & Unified AI Export Test Suite: ALL CHECKS PASSED!\nPassed!\n\n");
}
