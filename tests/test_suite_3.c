#include "rudy/common.h"
#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/tooling/format.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/runtime/jit.h"
#include "rudy/core/object.h"
#include "rudy/tooling/repl.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/web/http_server.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
#include <io.h>
#endif

void testStandaloneBundler(void) {
    printf("Running Standalone Bundler (rudy build) test...\n");

#ifdef _WIN32
    const char* binaryName = "rudy.exe";
    const char* outputName = "rudy_test_bundle.exe";
#else
    const char* binaryName = "rudy";
    const char* outputName = "rudy_test_bundle.out";
#endif

    /* Step 1: Check that rudy.exe is accessible. */
    FILE* probe = fopen(binaryName, "rb");
    if (probe == NULL) {
        printf("  [SKIP] rudy binary not found next to test runner; skipping bundler test.\n");
        printf("Passed!\n\n");
        return;
    }
    fclose(probe);

    /* Step 2: Write a minimal source file. The output line is a
     * fixed string that is unlikely to change with future versions. */
    const char* sourcePath = "rudy_test_bundle_input.rdy";
    const char* sourceBody =
        "print('RUDY-BUNDLE-MARKER-7.4.0')\n";
    FILE* src = fopen(sourcePath, "wb");
    if (src == NULL) {
        printf("  [SKIP] cannot write source file; skipping.\n");
        printf("Passed!\n\n");
        return;
    }
    fputs(sourceBody, src);
    fclose(src);

    /* Step 3: Invoke `rudy build`. */
    char buildCmd[1024];
#ifdef _WIN32
    snprintf(buildCmd, sizeof(buildCmd), "%s build %s -o %s", binaryName, sourcePath, outputName);
#else
    snprintf(buildCmd, sizeof(buildCmd), "./%s build %s -o %s", binaryName, sourcePath, outputName);
#endif
    int buildRc = system(buildCmd);
    if (buildRc != 0) {
        printf("  [FAIL] `rudy build` returned non-zero exit code %d\n", buildRc);
        remove(sourcePath);
        remove(outputName);
        exit(1);
    }

    /* Step 4: Run the bundled binary and capture its output. */
    char runCmd[1024];
#ifdef _WIN32
    snprintf(runCmd, sizeof(runCmd), "%s > rudy_test_bundle_stdout.txt", outputName);
#else
    snprintf(runCmd, sizeof(runCmd), "./%s > rudy_test_bundle_stdout.txt", outputName);
#endif
    int runRc = system(runCmd);
    if (runRc != 0) {
        printf("  [FAIL] bundled binary returned non-zero exit code %d\n", runRc);
        remove(sourcePath);
        remove(outputName);
        remove("rudy_test_bundle_stdout.txt");
        exit(1);
    }

    /* Step 5: Verify the marker is in the output. */
    FILE* out = fopen("rudy_test_bundle_stdout.txt", "r");
    if (out == NULL) {
        printf("  [FAIL] cannot read bundle stdout file\n");
        exit(1);
    }
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, out);
    buf[n] = '\0';
    fclose(out);

    if (strstr(buf, "RUDY-BUNDLE-MARKER-7.4.0") == NULL) {
        printf("  [FAIL] bundled binary did not emit expected marker\n");
        printf("  output was: %s\n", buf);
        remove(sourcePath);
        remove(outputName);
        remove("rudy_test_bundle_stdout.txt");
        exit(1);
    }

    /* Step 6: Verify the RDYCTAIL trailer is in the bundled binary.
     * The bundler writes 8 bytes of size (uint64_t) followed by 8 bytes
     * of the literal ASCII marker "RDYCTAIL". */
    FILE* bundle = fopen(outputName, "rb");
    if (bundle == NULL) {
        printf("  [FAIL] cannot reopen bundled binary\n");
        exit(1);
    }
    fseek(bundle, 0, SEEK_END);
    long bundleSize = ftell(bundle);
    fseek(bundle, -8, SEEK_END);
    char trailer[9] = {0};
    size_t got = fread(trailer, 1, 8, bundle);
    fclose(bundle);
    if (got != 8 || memcmp(trailer, "RDYCTAIL", 8) != 0) {
        printf("  [FAIL] bundled binary is missing RDYCTAIL trailer (size=%ld, got=%zu)\n",
               bundleSize, got);
        printf("  trailer bytes: ");
        for (int i = 0; i < 8; i++) printf("%02x ", (unsigned char)trailer[i]);
        printf("\n");
        remove(sourcePath);
        remove(outputName);
        remove("rudy_test_bundle_stdout.txt");
        exit(1);
    }

    /* Cleanup. */
    remove(sourcePath);
    remove(outputName);
    remove("rudy_test_bundle_stdout.txt");

    printf("  [ok]   rudy build produced a runnable bundled executable\n");
    printf("  [ok]   embedded bytecode executed correctly\n");
    printf("  [ok]   RDYCTAIL trailer is present\n");
    printf("Passed!\n\n");
}


void testAsyncIoAndActorModel(void) {
    printf("Running AsyncIO & Actor Model test...\n");
    const char* code =
        "import asyncio\n"
        "import actor\n"
        "\n"
        "def async_worker(val):\n"
        "    return val * 10\n"
        "\n"
        "task = asyncio.create_task(async_worker, [5])\n"
        "res = asyncio.run(task)\n"
        "print('AsyncIO run task result:', res)\n"
        "\n"
        "def ping_actor():\n"
        "    pass\n"
        "\n"
        "worker = actor.spawn(ping_actor)\n"
        "actor.send(worker, 'hello_actor')\n"
        "msg = actor.recv(worker)\n"
        "print('Actor received message:', msg)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("AsyncIO/Actor test failed with error %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testFormat(void) {
    printf("Running auto-formatter test...\n");

    /* Helper: format `in` and assert the result equals `expected`. */
    #define ASSERT_FORMATS_TO(in, expected) do {                              \
        char* _out = rudyFormat(in);                                          \
        if (_out == NULL) {                                                   \
            printf("FAIL: rudyFormat returned NULL for: %s\n", in);           \
            exit(1);                                                          \
        }                                                                     \
        if (strcmp(_out, expected) != 0) {                                    \
            printf("FAIL: rudyFormat\n  in:       <<<%s>>>\n  expected: <<<%s>>>\n  got:      <<<%s>>>\n", \
                   in, expected, _out);                                       \
            free(_out);                                                       \
            exit(1);                                                          \
        }                                                                     \
        free(_out);                                                           \
    } while (0)

    /* 1. Whitespace normalization around binary operators. */
    ASSERT_FORMATS_TO("x=1+2",   "x = 1 + 2\n");
    ASSERT_FORMATS_TO("x = 1+2", "x = 1 + 2\n");
    ASSERT_FORMATS_TO("x=1 +2",  "x = 1 + 2\n");

    /* 2. Comma spacing. */
    ASSERT_FORMATS_TO("f(a,b,c)", "f(a, b, c)\n");
    ASSERT_FORMATS_TO("f(a, b,c)", "f(a, b, c)\n");

    /* 3. Function definition with awkward whitespace. */
    ASSERT_FORMATS_TO(
        "def  foo(x,y):\n    return x+y\n",
        "def foo(x, y):\n    return x + y\n");

    /* 4. Method calls. */
    ASSERT_FORMATS_TO("a .b.c ()", "a.b.c()\n");

    /* 5. Class definition. */
    ASSERT_FORMATS_TO(
        "class  Animal:\n    def __init__(self,name):\n        self.name=name\n",
        "class Animal:\n    def __init__(self, name):\n        self.name = name\n");

    /* 6. Idempotency: format twice == format once. */
    {
        const char* input =
            "def   foo(x,y):\n"
            "    return  x+y\n"
            "greeting='hi'\n"
            "print(greeting)\n";
        char* once = rudyFormat(input);
        if (once == NULL) { printf("FAIL: rudyFormat returned NULL\n"); exit(1); }
        char* twice = rudyFormat(once);
        if (twice == NULL) { printf("FAIL: rudyFormat returned NULL\n"); exit(1); }
        if (strcmp(once, twice) != 0) {
            printf("FAIL: idempotency violated\n  once:  <<<%s>>>\n  twice: <<<%s>>>\n",
                   once, twice);
            exit(1);
        }
        free(once);
        free(twice);
    }

    /* 7. Empty input. */
    {
        char* out = rudyFormat("");
        if (out == NULL) { printf("FAIL: empty input returned NULL\n"); exit(1); }
        free(out);
    }

    /* 8. Already-formatted input is unchanged. */
    {
        const char* input = "x = 1 + 2\ny = 3\n";
        char* out = rudyFormat(input);
        if (out == NULL) { printf("FAIL\n"); exit(1); }
        if (strcmp(out, input) != 0) {
            printf("FAIL: already-formatted input changed\n  in:  <<<%s>>>\n  out: <<<%s>>>\n",
                   input, out);
            exit(1);
        }
        free(out);
    }

    /* 9. Indentation is normalized to 4 spaces. */
    ASSERT_FORMATS_TO(
        "def f():\n        return 1\n",
        "def f():\n    return 1\n");

    /* 10. Comparisons get spaces. */
    ASSERT_FORMATS_TO("if x>0:", "if x > 0:\n");
    ASSERT_FORMATS_TO("if x<0 and y>0:", "if x < 0 and y > 0:\n");

    /* === v7.7.0: comment preservation === */
    /* 11. Top-level line comment is preserved verbatim. */
    ASSERT_FORMATS_TO(
        "# hello\nx = 1\n",
        "# hello\nx = 1\n");

    /* 12. Inline trailing comment keeps the source gap (PEP8: >= 2 spaces). */
    ASSERT_FORMATS_TO(
        "x=1  # foo\ny=2\n",
        "x = 1  # foo\ny = 2\n");

    /* 13. Comment inside a function body is indented at the
     *     same level as the surrounding code. */
    ASSERT_FORMATS_TO(
        "def f():\n    # impl\n    return 1\n",
        "def f():\n    # impl\n    return 1\n");

    /* 14. Inline comment after a def header is preserved. */
    ASSERT_FORMATS_TO(
        "def g(x):  # docstring-ish\n    return x\n",
        "def g(x):  # docstring-ish\n    return x\n");

    /* 15. Multiple consecutive comment lines are preserved
     *     without being merged. Idempotence check: formatting
     *     a comment-only file twice should yield the same
     *     result as formatting it once. */
    ASSERT_FORMATS_TO(
        "# a\n# b\n# c\nx=1\n",
        "# a\n# b\n# c\nx = 1\n");
    {
        const char* input = "# a\n# b\n# c\nx = 1\n";
        char* out1 = rudyFormat(input);
        char* out2 = rudyFormat(out1);
        if (out1 == NULL || out2 == NULL) {
            printf("FAIL: rudyFormat returned NULL during idempotence check\n");
            exit(1);
        }
        if (strcmp(out1, out2) != 0) {
            printf("FAIL: comment format is not idempotent\n  pass 1: <<<%s>>>\n  pass 2: <<<%s>>>\n",
                   out1, out2);
            exit(1);
        }
        free(out1);
        free(out2);
    }

    /* === 2026-12-07: fidelity fixes (blank lines, literals, continuations) === */
    /* 16. Blank lines are preserved (capped at two). */
    ASSERT_FORMATS_TO("x=1\n\n\ny=2\n", "x = 1\n\n\ny = 2\n");
    ASSERT_FORMATS_TO("x=1\n\n\n\ny=2\n", "x = 1\n\n\ny = 2\n");

    /* 17. A list literal after `=` keeps its space. */
    ASSERT_FORMATS_TO("x =[1,2]\n", "x = [1, 2]\n");
    ASSERT_FORMATS_TO("return [1]\n", "return [1]\n");

    /* 18. Dict/annotation colons get a space; slice colons do not. */
    ASSERT_FORMATS_TO("d={\"a\":1}\n", "d = {\"a\": 1}\n");
    ASSERT_FORMATS_TO("def f(x:int):\n    return x\n", "def f(x: int):\n    return x\n");
    ASSERT_FORMATS_TO("t=x[1:2]\n", "t = x[1:2]\n");
    ASSERT_FORMATS_TO("t=x[1:]\n", "t = x[1:]\n");

    /* 19. Unary operators hug their operand; binary ones keep spaces. */
    ASSERT_FORMATS_TO("x=-1.0\n", "x = -1.0\n");
    ASSERT_FORMATS_TO("y=a-1\n", "y = a - 1\n");
    ASSERT_FORMATS_TO("f(*args,**kw)\n", "f(*args, **kw)\n");
    ASSERT_FORMATS_TO("f(text=True)\n", "f(text=True)\n");

    /* 20. Line breaks inside brackets/braces are preserved with the original
     *     continuation column instead of being joined into one long line. */
    ASSERT_FORMATS_TO(
        "x = [1,\n     2]\n",
        "x = [1,\n     2]\n");
    ASSERT_FORMATS_TO(
        "call(a,\n     b,\n     c)\n",
        "call(a,\n     b,\n     c)\n");

    /* 21. UTF-8 BOM is preserved. */
    ASSERT_FORMATS_TO("\xEF\xBB\xBFx=1\n", "\xEF\xBB\xBFx = 1\n");

    #undef ASSERT_FORMATS_TO
    printf("Passed!\n\n");
}


void testActorPoolAndChannel(void) {
    printf("Running actor Pool and Channel test...\n");
    const char* code =
        "import actor\n"
        "chan = actor.Channel(5)\n"
        "chan.send('msg1')\n"
        "chan.send('msg2')\n"
        "c1 = chan.recv()\n"
        "c2 = chan.recv()\n"
        "c3 = chan.recv()\n"
        "print('Chan recv:', c1, c2, c3)\n"
        "def sq(x):\n"
        "    return x * 2\n"
        "pool = actor.Pool(2, sq)\n"
        "res = pool.map([10, 20, 30])\n"
        "sub = pool.submit(50)\n"
        "print('Pool map:', res, 'submit:', sub)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testCompactRecords(void) {
    printf("Running compact record types test...\n");
    const char* code =
        "record Point(x, y, z)\n"
        "p = Point(1, 2, 3)\n"
        "print('Point record:', p, 'x:', p.x, 'y:', p.y, 'z:', p.z)\n"
        "p.x = 99\n"
        "print('Mutated Point:', p, 'x:', p.x)\n"
        "record User(id, name)\n"
        "u = User(42, 'Rudy')\n"
        "print('User record:', u)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTypeAnnotations(void) {
    printf("Running gradual type annotations test...\n");
    const char* code =
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "def greet(name: str) -> str:\n"
        "    return 'Hello ' + name\n"
        "def parse_items(items: list[int]) -> dict[str, int]:\n"
        "    return {'count': len(items)}\n"
        "print('add(15, 25):', add(15, 25))\n"
        "print('greet:', greet('World'))\n"
        "print('parse_items:', parse_items([1, 2, 3]))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSafeNavigationAndCoalescing(void) {
    printf("Running safe navigation and null-coalescing test...\n");
    const char* code =
        "record Person(name, age)\n"
        "p = Person('Bob', 30)\n"
        "n = None\n"
        "r1 = p?.name\n"
        "r2 = n?.name\n"
        "c1 = r1 ?? 'Default'\n"
        "c2 = r2 ?? 'Default'\n"
        "print('Safe nav:', r1, r2, 'Coalesce:', c1, c2)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPipelineOperator(void) {
    printf("Running pipeline operator (|>) test...\n");
    const char* code =
        "def inc(x):\n"
        "    return x + 5\n"
        "def mul(x):\n"
        "    return x * 3\n"
        "res = 10 |> inc |> mul\n"
        "print('Pipeline 10 |> inc |> mul =', res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testNativeEnums(void) {
    printf("Running native enums test...\n");
    const char* code =
        "enum Color:\n"
        "    RED\n"
        "    GREEN\n"
        "    BLUE\n"
        "print('Color.RED =', Color.RED, 'Color.GREEN =', Color.GREEN, 'Color.BLUE =', Color.BLUE)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSupervisorAndRingBuffer(void) {
    printf("Running actor Supervisor and RingBuffer test...\n");
    const char* code =
        "import actor\n"
        "sup = actor.Supervisor('one_for_one')\n"
        "rb = actor.RingBuffer(3)\n"
        "rb.push(100)\n"
        "rb.push(200)\n"
        "p1 = rb.pop()\n"
        "p2 = rb.pop()\n"
        "p3 = rb.pop()\n"
        "print('RingBuffer popped:', p1, p2, p3)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testDataFrameModule(void) {
    printf("Running DataFrame module test...\n");
    const char* code =
        "import dataframe\n"
        "df = dataframe.DataFrame({'a': [1, 2, 3], 'b': [10.0, 20.0, 30.0]})\n"
        "print('DataFrame count:', df.count(), 'cols:', df.columns())\n"
        "sub = df.filter('a', '>', 1)\n"
        "print('Filtered rows:', sub.count(), 'dict:', sub.to_dict())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testJsEngineAndJsx(void) {
    printf("Running JavaScript & React JSX Engine test...\n");
    const char* code =
        "import js\n"
        "val = js.eval('10 + 20 * 2')\n"
        "vdom = js.eval_jsx('<div className=\"card\"><p>Hello React</p></div>')\n"
        "print('JS math:', val, 'tag:', vdom['tag'], 'props:', vdom['props'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testFlutterBridge(void) {
    printf("Running Flutter Embedder Bridge & Dart Integration test...\n");
    const char* code =
        "import flutter\n"
        "avail = flutter.is_available()\n"
        "v = flutter.version()\n"
        "dv = flutter.dart_version()\n"
        "embedder_loaded = flutter.is_embedder_loaded()\n"
        "print('Flutter Available:', avail, '| Version:', v, '| Dart:', dv, '| Embedder:', embedder_loaded)\n"
        "eng = flutter.Engine('./my_app')\n"
        "eng.send_message('channel_x', {'key': 'val'})\n"
        "msg = eng.recv_message('channel_x')\n"
        "print('Flutter engine dir:', eng.dir(), 'running:', eng.is_running(), 'msg:', msg)\n"
        "eng.stop()\n"
        "print('Flutter engine stopped:', not eng.is_running())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testReactNativeBridge(void) {
    printf("Running React Native Components & Bridge test...\n");
    const char* code =
        "import rn\n"
        "import react_native\n"
        "import js\n"
        "avail = rn.is_available()\n"
        "v = rn.version()\n"
        "platform = rn.Platform()\n"
        "dims = rn.Dimensions()\n"
        "styles = rn.StyleSheet({'box': {'width': 100}})\n"
        "txt = rn.Text({'style': styles['styles']['box']}, 'Hello RN')\n"
        "btn = rn.Button({'title': 'Click Me'})\n"
        "view = rn.View({'style': styles['styles']['box']}, [txt, btn])\n"
        "print('RN Available:', avail, '| Version:', v, '| OS:', platform['OS'])\n"
        "print('RN Tree:', view['tag'], 'children:', len(view['children']))\n"
        "rn.Alert('Test', 'Alert message')\n"
        "js_rn = js.require('react-native')\n"
        "print('JS require(react-native) ver:', js_rn['version'], 'Platform:', js_rn['Platform']['OS'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


#ifdef _WIN32
typedef struct {
    int port;
    int id;
    bool success;
} ClientThreadArg;

static unsigned __stdcall clientTestThread(void* param) {
    ClientThreadArg* c = (ClientThreadArg*)param;
    c->success = false;

    struct sockaddr_in saddr;
    memset(&saddr, 0, sizeof(saddr));
    saddr.sin_family = AF_INET;
    saddr.sin_port = htons((uint16_t)c->port);
    inet_pton(AF_INET, "127.0.0.1", &saddr.sin_addr);

    SOCKET s = INVALID_SOCKET;
    bool connected = false;
    for (int attempt = 0; attempt < 50; attempt++) {
        s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) {
            Sleep(10);
            continue;
        }
        if (connect(s, (struct sockaddr*)&saddr, sizeof(saddr)) == 0) {
            connected = true;
            break;
        }
        closesocket(s);
        s = INVALID_SOCKET;
        Sleep(15);
    }

    if (connected && s != INVALID_SOCKET) {
        const char* req = "GET /api/concurrent HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        send(s, req, (int)strlen(req), 0);

        char resp[1024];
        int total = 0;
        while (total < (int)sizeof(resp) - 1) {
            int n = recv(s, resp + total, (int)sizeof(resp) - 1 - total, 0);
            if (n <= 0) break;
            total += n;
            resp[total] = '\0';
            if (strstr(resp, "concurrent_ok") != NULL) break;
        }
        if (total > 0 && strstr(resp, "200 OK") != NULL && strstr(resp, "concurrent_ok") != NULL) {
            c->success = true;
        }
        closesocket(s);
    } else {
        printf("  [DEBUG client #%d] Failed to connect, WSAGetLastError=%d\n", c->id, WSAGetLastError());
    }
    return 0;
}

#endif

void testHttpServerSubsystem(void) {
    printf("Running Ultra-Fast C-Native HTTP Server test...\n");
    const char* code =
        "import http_server\n"
        "srv = http_server.create()\n"
        "routes = srv['routes']\n"
        "routes['GET /'] = 'Home'\n"
        "routes['GET /health'] = 'Health'\n"
        "routes['GET /api/concurrent'] = '{\"status\":\"concurrent_ok\"}'\n"
        "print('HTTP Server Port:', srv['port'], 'Routes:', len(routes))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }

#ifdef _WIN32
    printf("  [CONCURRENCY] Spawning HTTP server and 50 concurrent clients...\n");
    Value srvVal = NONE_VAL;
    tableGet(&vm.globals, copyString("srv", 3), &srvVal);

    bool started = startHttpServerBackground(18089, srvVal);
    if (!started) {
        printf("  [FAIL] startHttpServerBackground failed to start\n");
        exit(1);
    }
    Sleep(30); /* Allow server listener to settle */

    #define TEST_CONCURRENT_CLIENTS 50
    HANDLE cTh[TEST_CONCURRENT_CLIENTS];
    ClientThreadArg cArgs[TEST_CONCURRENT_CLIENTS];
    for (int i = 0; i < TEST_CONCURRENT_CLIENTS; i++) {
        cArgs[i].port = 18089;
        cArgs[i].id = i;
        cArgs[i].success = false;
        cTh[i] = (HANDLE)_beginthreadex(NULL, 0, clientTestThread, &cArgs[i], 0, NULL);
    }

    WaitForMultipleObjects(TEST_CONCURRENT_CLIENTS, cTh, TRUE, 8000);
    for (int i = 0; i < TEST_CONCURRENT_CLIENTS; i++) {
        if (!cArgs[i].success) {
            printf("  [FAIL] Concurrent client #%d failed to receive 200 OK\n", i);
            exit(1);
        }
        CloseHandle(cTh[i]);
    }
    #undef TEST_CONCURRENT_CLIENTS

    stopHttpServer();
    printf("  [CONCURRENCY] All 50 concurrent requests handled successfully (200 OK)!\n");
#endif

    freeVM();
    printf("Passed!\n\n");
}


void testProtobufAndGrpcSubsystem(void) {
    printf("Running Protocol Buffers & gRPC test...\n");
    const char* code =
        "import protobuf\n"
        "import grpc\n"
        "payload = {1: 100, 2: 'test', 3: 45.5}\n"
        "enc = protobuf.encode(payload)\n"
        "dec = protobuf.decode(enc)\n"
        "framed = grpc.frame(enc)\n"
        "unframed = grpc.unframe(framed)\n"
        "chan = grpc.Channel('127.0.0.1', 50051)\n"
        "print('Protobuf Encoded:', len(enc), 'Decoded ID:', dec['1'], 'gRPC Framed:', len(framed))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testVectorDbSubsystem(void) {
    printf("Running Embedded Vector Database test...\n");
    const char* code =
        "import vectordb\n"
        "col = vectordb.Collection('docs', 3, 'cosine')\n"
        "vectordb.insert(col, 'd1', [1.0, 0.0, 0.0], {'name': 'doc1'})\n"
        "vectordb.insert(col, 'd2', [0.0, 1.0, 0.0], {'name': 'doc2'})\n"
        "hits = vectordb.search(col, [1.0, 0.1, 0.0], 2)\n"
        "sim = vectordb.cosine_similarity([1.0, 0.0], [1.0, 0.0])\n"
        "print('VectorDB Collection:', col['name'], 'Hits:', len(hits), 'Cosine:', sim)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testOnnxEngineSubsystem(void) {
    printf("Running real ONNX Runtime graph execution test...\n");
    const char* code =
        "import onnx\n"
        "avail = onnx.is_available()\n"
        "ver = onnx.version()\n"
        "if avail:\n"
        "    sess = onnx.Session('tests/fixtures/onnx_add_f32.onnx')\n"
        "    assert sess['is_loaded'] == True\n"
        "    res = onnx.run(sess, {'x': [[1.0, 2.0]]})\n"
        "    assert abs(res['y'][0] - 11.0) < 0.0001\n"
        "    assert abs(res['y'][1] - 22.0) < 0.0001\n"
        "    assert res['y_shape'] == [1, 2]\n"
        "    print('Real ONNX Add graph PASSED:', res['y'])\n"
        "else:\n"
        "    print('SKIP real ONNX graph test: native ONNX Runtime not installed:', ver)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testHermesAndHotReloadSubsystem(void) {
    printf("Running Hermes Bytecode & Hot Reload test...\n");
    const char* code =
        "import hermes\n"
        "import hot_reload\n"
        "avail = hermes.is_available()\n"
        "hbc = hermes.compile('10 + 20')\n"
        "res = hermes.eval(hbc)\n"
        "print('Hermes Available:', avail, 'HBC len:', len(hbc), 'Eval:', res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testPolyglotExecution(void) {
    printf("Running Polyglot JS module require test...\n");
    const char* code =
        "import js\n"
        "react = js.require('react')\n"
        "print('React version:', react['version'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testJsSsrAndRenderToString(void) {
    printf("Running React JSX Server-Side Rendering (SSR) test...\n");
    const char* code =
        "import js\n"
        "html = js.ssr('<div className=\"hero\"><h1>SSR Title</h1></div>')\n"
        "print('Generated SSR HTML:', html)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

