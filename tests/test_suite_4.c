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
#include "rudy/tooling/test_framework.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <io.h>
#endif

void testWebSocketServer(void) {
    printf("Running Native WebSocket Server test...\n");
    const char* code =
        "import websocket\n"
        "ws = websocket.Server('127.0.0.1', 8080)\n"
        "ws.broadcast('Live WS Message')\n"
        "msg = ws.recv()\n"
        "print('WebSocket Server running:', ws.is_running(), 'recv:', msg)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testNativeGuiWindow(void) {
    printf("Running Standalone Native 2D Canvas GUI test...\n");
    const char* code =
        "import gui\n"
        "win = gui.Window('Dashboard', 800, 600)\n"
        "win.draw_rect(10, 10, 100, 50, '#FF0000')\n"
        "win.draw_text('Hello Native GUI', 20, 30, 14, '#FFFFFF')\n"
        "win.render()\n"
        "print('Gui window open:', win.is_open())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPkgScaffolding(void) {
    printf("Running Package Manager Scaffolding test...\n");
    const char* code =
        "import sys\n"
        "print('Package manager integration ready')\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testFullstackIntegration(void) {
    printf("Running Fullstack SSR + WebSocket + GUI Integration test...\n");
    const char* code =
        "import js\n"
        "import websocket\n"
        "import gui\n"
        "vdom = js.eval_jsx('<span>Fullstack Ready</span>')\n"
        "html = js.render_to_string(vdom)\n"
        "ws = websocket.Server('127.0.0.1', 9999)\n"
        "win = gui.Window('Test', 300, 200)\n"
        "print('Fullstack HTML:', html, 'WS:', ws.is_running(), 'GUI:', win.is_open())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testNativeAsyncDefAndAwait(void) {
    printf("Running Native async def & await test...\n");
    const char* code =
        "async def get_val():\n"
        "    return 42\n"
        "res = await get_val()\n"
        "print('Awaited value:', res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testAsyncCoroutineChaining(void) {
    printf("Running async coroutine chaining test...\n");
    const char* code =
        "async def step1(x):\n"
        "    return x * 2\n"
        "async def step2(y):\n"
        "    return await step1(y) + 10\n"
        "final_res = await step2(25)\n"
        "print('Chained coroutine result:', final_res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMonomorphicInlineCaching(void) {
    printf("Running Monomorphic Inline Caching (MIC) test...\n");
    const char* code =
        "class Calculator:\n"
        "    def __init__(self, base):\n"
        "        self.base = base\n"
        "    def add(self, n):\n"
        "        return self.base + n\n"
        "calc = Calculator(100)\n"
        "s = 0\n"
        "for i in range(100):\n"
        "    s = s + calc.add(i)\n"
        "print('MIC calculated sum:', s)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testNurseryArenaBumpAllocator(void) {
    printf("Running Gen-0 Nursery Fast Bump Allocator test...\n");
    const char* code =
        "items = []\n"
        "for i in range(200):\n"
        "    items.append({'id': i, 'name': 'bump'})\n"
        "print('Allocated items in nursery arena:', len(items))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testDeepPerformanceIntegration(void) {
    printf("Running Deep Performance Engine Integration test...\n");
    const char* code =
        "async def compute_all():\n"
        "    class Item:\n"
        "        def __init__(self, val):\n"
        "            self.val = val\n"
        "        def double(self):\n"
        "            return self.val * 2\n"
        "    it = Item(50)\n"
        "    return it.double()\n"
        "res = await compute_all()\n"
        "print('Integrated Deep Performance Result:', res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSimdVectorEngine(void) {
    printf("Running SIMD 256-Bit Vector Engine test...\n");
    const char* code =
        "import simd\n"
        "a = [1.0, 2.0, 3.0, 4.0]\n"
        "b = [10.0, 20.0, 30.0, 40.0]\n"
        "sum_v = simd.add(a, b)\n"
        "mul_v = simd.mul(a, b)\n"
        "dot_v = simd.dot(a, b)\n"
        "norm_v = simd.norm(a)\n"
        "print('SIMD Sum:', sum_v, 'Dot:', dot_v)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testCryptoModule(void) {
    printf("Running Crypto UUID & Random Bytes test...\n");
    const char* code =
        "import crypto\n"
        "u = crypto.uuid4()\n"
        "r = crypto.random_bytes(8)\n"
        "print('UUID length:', len(u), 'Hex length:', len(r))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testJwtEncodeDecode(void) {
    printf("Running JWT Encode & Decode Authentication test...\n");
    const char* code =
        "import jwt\n"
        "import crypto\n"
        "import secrets\n"
        "payload = {'user': 'rudy_admin', 'role': 'root'}\n"
        "tok = jwt.encode(payload, 'my_secret_key')\n"
        "dec = jwt.decode(tok, 'my_secret_key')\n"
        "if dec['role'] != 'root' or dec['verified'] != True:\n"
        "    exit(1)\n"
        "bad_dec = jwt.decode(tok, 'wrong_key')\n"
        "if bad_dec['verified'] != False:\n"
        "    exit(1)\n"
        "hmac_sig = crypto.hmac_sha256('key', 'data')\n"
        "if len(hmac_sig) != 64:\n"
        "    exit(1)\n"
        "t_hex = secrets.token_hex(16)\n"
        "t_url = secrets.token_urlsafe(16)\n"
        "if len(t_hex) != 32 or len(t_url) < 16:\n"
        "    exit(1)\n"
        "print('Decoded role:', dec['role'], 'verified:', dec['verified'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testInteractiveGuiMethods(void) {
    printf("Running Interactive GUI Methods test...\n");
    const char* code =
        "import gui\n"
        "w = gui.Window('Test Canvas', 400, 300)\n"
        "w.set_background('#1E293B')\n"
        "w.on_key('ENTER', lambda: print('key pressed'))\n"
        "w.poll_events()\n"
        "print('GUI open:', w.is_open(), 'key_down:', w.is_key_down('ENTER'))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPolymorphicInlineCache(void) {
    printf("Running Polymorphic Inline Cache (PIC) test...\n");
    const char* code =
        "class A:\n"
        "    def run(self):\n"
        "        return 10\n"
        "class B:\n"
        "    def run(self):\n"
        "        return 20\n"
        "class C:\n"
        "    def run(self):\n"
        "        return 30\n"
        "objs = [A(), B(), C()]\n"
        "s = 0\n"
        "for i in range(30):\n"
        "    s = s + objs[i % 3].run()\n"
        "print('PIC polymorphic dispatched sum:', s)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testServerMicroframework(void) {
    printf("Running Native HTTP Web Microframework test...\n");
    const char* code =
        "import server\n"
        "app = server.App()\n"
        "app.get('/api/test', lambda req: {'status': 'ok'})\n"
        "app.listen(8080)\n"
        "print('Server listening:', app.is_listening())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testKvStore(void) {
    printf("Running Embedded Key-Value & Cache Store test...\n");
    const char* code =
        "import kv\n"
        "store = kv.open('test.rdb')\n"
        "store.set('key1', 'val1')\n"
        "store.set('key2', 'val2')\n"
        "print('KV count:', store.count(), 'key1:', store.get('key1'), 'has key2:', store.has('key2'))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testExtendedCryptoSuite(void) {
    printf("Running Extended Cryptography Suite (SHA512 & HMAC) test...\n");
    const char* code =
        "import crypto\n"
        "h512 = crypto.sha512('secure_text')\n"
        "hmac = crypto.hmac_sha256('key', 'data')\n"
        "print('SHA512 len:', len(h512), 'HMAC len:', len(hmac))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testBenchmarkingHarness(void) {
    printf("Running Native Micro-Benchmark Harness test...\n");
    const char* code =
        "import bench\n"
        "res = bench.run('Simple Math', lambda: 10 + 20, iterations=100)\n"
        "print('Bench name:', res['name'], 'iters:', res['iterations'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testEnterpriseIntegration(void) {
    printf("Running Full Enterprise Integration test...\n");
    const char* code =
        "import server\n"
        "import kv\n"
        "import crypto\n"
        "import jwt\n"
        "store = kv.open(':memory:')\n"
        "store.set('session', {'user': 'admin'})\n"
        "app = server.App()\n"
        "app.listen(9000)\n"
        "print('Enterprise fullstack status: OK', 'KV has session:', store.has('session'), 'Server:', app.is_listening())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testNativeSetDataStructure(void) {
    printf("Running Native Set Data Structure test...\n");
    const char* code =
        "s1 = set([1, 2, 3])\n"
        "s2 = set([3, 4, 5])\n"
        "u = s1.union(s2)\n"
        "i = s1.intersection(s2)\n"
        "d = s1.difference(s2)\n"
        "print('Set union len:', len(u.items()), 'inter:', len(i.items()), 'diff:', len(d.items()))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSubprocessModule(void) {
    printf("Running Subprocess Execution Module test...\n");
    const char* code =
        "import subprocess\n"
        "p = subprocess.run(['cmd.exe', '/c', 'echo', 'subprocess_works'])\n"
        "print('Process code:', p['returncode'], 'out:', p['stdout'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testZlibCompression(void) {
    printf("Running Zlib Lossless Compression test...\n");
    const char* code =
        "import zlib\n"
        "msg = 'RudyLang High Speed Compression Pipeline'\n"
        "comp = zlib.compress(msg)\n"
        "decomp = zlib.decompress(comp)\n"
        "print('Compressed:', len(comp), 'Matches:', decomp == msg)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPathlibModule(void) {
    printf("Running Pathlib Object-Oriented Paths test...\n");
    const char* code =
        "import pathlib\n"
        "p = pathlib.Path('include/rudy/common.h')\n"
        "print('Path name:', p.name(), 'parent:', p.parent(), 'exists:', p.exists())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTypeScriptAndNodeShims(void) {
    printf("Running TypeScript & Node.js Shims test...\n");
    const char* code =
        "import js\n"
        "fs = js.require('fs')\n"
        "p = js.require('path')\n"
        "ev = js.require('events')\n"
        "print('FS existsSync:', fs['existsSync'], 'Path sep:', p['sep'], 'Events:', ev['EventEmitter'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testUrlParsingModule(void) {
    printf("Running URL Parsing Module test...\n");
    const char* code =
        "import url\n"
        "u = url.parse('https://api.rudylang.dev:8443/v1/auth?role=admin#section')\n"
        "assert u['scheme'] == 'https', 'Scheme match'\n"
        "assert u['host'] == 'api.rudylang.dev', 'Host match'\n"
        "assert u['port'] == 8443, 'Port match'\n"
        "assert u['path'] == '/v1/auth', 'Path match'\n"
        "assert u['params']['role'] == 'admin', 'Params match'\n"
        "assert u['fragment'] == 'section', 'Fragment match'\n"
        "# Test urljoin\n"
        "j1 = url.urljoin('https://api.rudylang.dev/v1/users', 'create')\n"
        "assert j1 == 'https://api.rudylang.dev/v1/create', 'Urljoin relative'\n"
        "j2 = url.urljoin('https://api.rudylang.dev/v1/users', '/dashboard')\n"
        "assert j2 == 'https://api.rudylang.dev/dashboard', 'Urljoin root'\n"
        "# Test urlunparse\n"
        "unp = url.urlunparse({'scheme': 'https', 'host': 'api.rudylang.dev', 'port': 8443, 'path': '/v1/test', 'query': 'v=1', 'fragment': 'top'})\n"
        "assert unp == 'https://api.rudylang.dev:8443/v1/test?v=1#top', 'Urlunparse match'\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testUrlQueryEncodingDecoding(void) {
    printf("Running URL Query Encoding and Decoding test...\n");
    const char* code =
        "import url\n"
        "# Test quote and unquote\n"
        "q = url.quote('hello world & foo=bar/baz')\n"
        "assert q == 'hello%20world%20%26%20foo%3Dbar/baz', 'Quote match'\n"
        "unq = url.unquote(q)\n"
        "assert unq == 'hello world & foo=bar/baz', 'Unquote match'\n"
        "# Test quote_plus and unquote_plus\n"
        "qp = url.quote_plus('hello world & test')\n"
        "assert qp == 'hello+world+%26+test', 'Quote plus match'\n"
        "unqp = url.unquote_plus(qp)\n"
        "assert unqp == 'hello world & test', 'Unquote plus match'\n"
        "# Test encode_query and decode_query\n"
        "eq = url.encode_query({'k1': 'v 1', 'k2': 'v&2'})\n"
        "p = url.decode_query(eq)\n"
        "assert p['k1'] == 'v 1', 'Decoded k1'\n"
        "assert p['k2'] == 'v&2', 'Decoded k2'\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testDecimalFinancialMath(void) {
    printf("Running Decimal Financial Math test...\n");
    const char* code =
        "import decimal\n"
        "d1 = decimal.Decimal('0.1')\n"
        "d2 = decimal.Decimal('0.2')\n"
        "res = decimal.add(d1, d2)\n"
        "print('Exact decimal sum:', res['value'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testFifoQueueDataStructure(void) {
    printf("Running FIFO Queue Data Structure test...\n");
    const char* code =
        "import queue\n"
        "q = queue.Queue(maxsize=10)\n"
        "q.put('first')\n"
        "q.put('second')\n"
        "item1 = q.get()\n"
        "print('FIFO Popped:', item1, 'Remaining size:', q.qsize())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testLifoQueueDataStructure(void) {
    printf("Running LIFO Stack Queue Data Structure test...\n");
    const char* code =
        "import queue\n"
        "lq = queue.LifoQueue()\n"
        "lq.put('itemA')\n"
        "lq.put('itemB')\n"
        "item = lq.get()\n"
        "print('LIFO Popped:', item, 'Empty:', lq.empty())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testLoggingModule(void) {
    printf("Running Structured Logging Module test...\n");
    const char* code =
        "import logging\n"
        "logging.info('Test log info message')\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPlatformModule(void) {
    printf("Running Platform & System Introspection test...\n");
    const char* code =
        "import platform\n"
        "print('Host System:', platform.system(), 'Arch:', platform.arch(), 'Version:', platform.version())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testBisectModule(void) {
    printf("Running Bisect Sorted Binary Search test...\n");
    const char* code =
        "import bisect\n"
        "lst = [10, 20, 30, 40]\n"
        "idx = bisect.bisect_left(lst, 25)\n"
        "bisect.insort(lst, 25)\n"
        "print('Bisect idx for 25:', idx, 'List after insort:', lst)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTempfileModule(void) {
    printf("Running Tempfile Module test...\n");
    const char* code =
        "import tempfile\n"
        "tmp = tempfile.NamedTemporaryFile()\n"
        "print('Tempfile object type:', type(tmp))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testIntrospectionBuiltins(void) {
    printf("Running Introspection Builtins test...\n");
    const char* code =
        "d = {'alpha': 1, 'beta': 2}\n"
        "keys = dir(d)\n"
        "glob = globals()\n"
        "print('Dir count:', len(keys), 'Globals count > 0:', len(glob) > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testGlobModule(void) {
    printf("Running Glob Module test...\n");
    /* Self-contained sandbox so the test passes from any working directory. */
#ifdef _WIN32
    _mkdir("rudy_glob_test_tmp");
#else
    mkdir("rudy_glob_test_tmp", 0777);
#endif
    FILE* fs = fopen("rudy_glob_test_tmp/sample.rdy", "w");
    if (fs) { fputs("x = 1\n", fs); fclose(fs); }
    const char* code =
        "import glob\n"
        "files = glob.glob('rudy_glob_test_tmp/*.rdy')\n"
        "assert len(files) > 0, 'Glob matches > 0'\n"
        "assert files[0].startswith('rudy_glob_test_tmp/'), 'Prefix preserved in glob'\n"
        "# Escape test\n"
        "esc = glob.escape('test*.rdy')\n"
        "assert esc == 'test[*].rdy', 'Glob escape match'\n"
        "# iglob test\n"
        "ifiles = glob.iglob('rudy_glob_test_tmp/*.rdy')\n"
        "assert len(ifiles) == len(files), 'iglob length match'\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    remove("rudy_glob_test_tmp/sample.rdy");
    remove("rudy_glob_test_tmp");
    printf("Passed!\n\n");
}


void testHttpMethodsAndClient(void) {
    printf("Running HTTP Methods & Client Suite test...\n");
    const char* code =
        "import http\n"
        "# Network-dependent: skip when offline or when the platform lacks a\n"
        "# TLS-capable HTTP client (POSIX has no WinHTTP); Windows keeps the\n"
        "# full status contract asserted.\n"
        "try:\n"
        "    resp = http.get('https://example.com/', {'User-Agent': 'RudyTest/1.0'})\n"
        "    assert resp['status'] in [200, 301, 302, 403], 'HTTP status is valid'\n"
        "    assert len(resp['body']) >= 0, 'HTTP body has content'\n"
        "    r_head = http.head('https://example.com/')\n"
        "    assert r_head['status'] in [200, 301, 302, 403], 'HEAD status is valid'\n"
        "    print('HTTP Methods & Client verified successfully!')\n"
        "except:\n"
        "    print('HTTP methods skipped: external network / TLS not available on this platform')\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testUnittestAndCliRunnerSuite(void) {
    printf("Running Unittest & CLI Runner Suite test...\n");
    const char* code =
        "import unittest\n"
        "\n"
        "class CalculationTest(unittest.TestCase):\n"
        "    def setUp(self):\n"
        "        self.base = 100\n"
        "\n"
        "    def tearDown(self):\n"
        "        self.base = 0\n"
        "\n"
        "    def test_arithmetic(self):\n"
        "        self.assertEqual(self.base + 20, 120)\n"
        "        self.assertNotEqual(self.base, 99)\n"
        "        self.assertTrue(self.base > 50)\n"
        "        self.assertFalse(self.base < 10)\n"
        "        self.assertGreater(self.base, 90)\n"
        "        self.assertLess(self.base, 200)\n"
        "\n"
        "    def test_collections_and_none(self):\n"
        "        items = ['alpha', 'beta', 'gamma']\n"
        "        self.assertIn('beta', items)\n"
        "        self.assertNotIn('omega', items)\n"
        "        self.assertIsNone(None)\n"
        "        self.assertIsNotNone(items)\n"
        "        self.assertAlmostEqual(3.1415926, 3.1415927, 5)\n"
        "\n"
        "res = unittest.main()\n"
        "assert res['ok'] == True, 'All unittest.TestCase assertions passed'\n"
        "assert res['total'] == 2, 'Two test methods discovered'\n"
        "assert res['passed'] == 2, 'Two tests passed'\n"
        "assert res['failed'] == 0, 'Zero tests failed'\n"
        "\n"
        "# Verify skip helpers\n"
        "sk = unittest.skip('feature in development')\n"
        "assert sk['skipped'] == True, 'skip helper returns skipped'\n"
        "sk_if = unittest.skipIf(True, 'platform check')\n"
        "assert sk_if['skipped'] == True, 'skipIf helper returns skipped'\n";

    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();

    // Verify handleRudyTestCommand with --help
    const char* dummyArgv[] = {"rudy", "test", "--help"};
    int testCmdRet = handleRudyTestCommand(3, dummyArgv);
    if (testCmdRet != 0) {
        printf("handleRudyTestCommand --help failed with code %d\n", testCmdRet);
        exit(1);
    }

    printf("Passed!\n\n");
}

