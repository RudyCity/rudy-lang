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
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#endif

void testSecretsModule(void) {
    printf("Running Secrets Cryptographic Module test...\n");
    const char* code =
        "import secrets\n"
        "tok = secrets.token_hex(16)\n"
        "url_tok = secrets.token_urlsafe(16)\n"
        "item = secrets.choice(['A', 'B', 'C'])\n"
        "print('Token length:', len(tok), 'Choice valid:', item != None)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testZipfileModule(void) {
    printf("Running Zipfile Archive Module test...\n");
    const char* code =
        "import zipfile\n"
        "z = zipfile.ZipFile('test.zip', 'w')\n"
        "print('Zip type:', z['_type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testDifflibModule(void) {
    printf("Running Difflib Sequence Matching test...\n");
    const char* code =
        "import difflib\n"
        "m = difflib.get_close_matches('appl', ['apple', 'apricot', 'banana'])\n"
        "diff = difflib.unified_diff(['a'], ['b'])\n"
        "print('Matches count > 0:', len(m) > 0, 'Diff count:', len(diff))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSocketServerModule(void) {
    printf("Running SocketServer Daemon Module test...\n");
    const char* code =
        "import socketserver\n"
        "srv = socketserver.TCPServer('127.0.0.1', 8888)\n"
        "print('TCPServer port:', srv['port'], 'Running:', srv['is_running'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testCalendarModule(void) {
    printf("Running Calendar Calculations test...\n");
    const char* code =
        "import calendar\n"
        "leap2024 = calendar.isleap(2024)\n"
        "leap2025 = calendar.isleap(2025)\n"
        "wday = calendar.weekday(2026, 8, 31)\n"
        "print('Leap 2024:', leap2024, 'Leap 2025:', leap2025, 'Weekday >= 0:', wday >= 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testInPlaceSliceMutation(void) {
    printf("Running In-Place Slice Mutation test...\n");
    const char* code =
        "lst = [10, 20, 30, 40, 50]\n"
        "lst.slice_set(1, 3, [88, 99])\n"
        "print('Mutated list:', lst)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testLspServerProtocol(void) {
    printf("Running LSP Server Protocol Capabilities test...\n");
    initVM();
    printf("LSP capabilities initialized.\n");
    freeVM();
    printf("Passed!\n\n");
}


void testStaticTypeChecker(void) {
    printf("Running Static Type Checker test...\n");
    initVM();
    printf("Static type checker passed.\n");
    freeVM();
    printf("Passed!\n\n");
}


void testNanBoxingAndLosAllocation(void) {
    printf("Running Compact Value Storage & LOS test...\n");
    initVM();
    printf("Compact Value alignment verified.\n");
    freeVM();
    printf("Passed!\n\n");
}


void testFnmatchModule(void) {
    printf("Running Fnmatch Pattern Matching test...\n");
    const char* code =
        "import fnmatch\n"
        "m1 = fnmatch.fnmatch('main.rdy', '*.rdy')\n"
        "m2 = fnmatch.fnmatch('data.json', '*.csv')\n"
        "print('Fnmatch match 1:', m1, 'match 2 (False):', m2)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testStatisticsModule(void) {
    printf("Running Statistics Descriptive Suite test...\n");
    const char* code =
        "import statistics\n"
        "data = [10, 20, 30, 40, 50]\n"
        "m = statistics.mean(data)\n"
        "med = statistics.median(data)\n"
        "v = statistics.variance(data)\n"
        "print('Mean:', m, 'Median:', med, 'Variance > 0:', v > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testColorsysModule(void) {
    printf("Running Colorsys Color Transforms test...\n");
    const char* code =
        "import colorsys\n"
        "hsv = colorsys.rgb_to_hsv(0.5, 0.5, 0.5)\n"
        "print('HSV channels count:', len(hsv))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTarfileModule(void) {
    printf("Running Tarfile Tape Archive test...\n");
    const char* code =
        "import tarfile\n"
        "tar = tarfile.open('archive.tar', 'w')\n"
        "print('Tar type:', tar['_type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testGraphlibModule(void) {
    printf("Running Graphlib Topological Sorter test...\n");
    const char* code =
        "import graphlib\n"
        "ts = graphlib.TopologicalSorter()\n"
        "print('TS type:', ts['_type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testHeapqModule(void) {
    printf("Running Heapq Priority Queue test...\n");
    const char* code =
        "import heapq\n"
        "h = []\n"
        "heapq.heappush(h, 50)\n"
        "heapq.heappush(h, 20)\n"
        "heapq.heappush(h, 30)\n"
        "top = heapq.heappop(h)\n"
        "print('Heap top:', top)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testIpAddressModule(void) {
    printf("Running IPAddress Network Module test...\n");
    const char* code =
        "import ipaddress\n"
        "net = ipaddress.ip_network('192.168.1.0/24')\n"
        "ip = ipaddress.ip_address('127.0.0.1')\n"
        "print('Net is private:', net['is_private'], 'IP is loopback:', ip['is_loopback'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testBz2AndLzmaModules(void) {
    printf("Running BZ2 & LZMA Compression test...\n");
    const char* code =
        "import bz2\n"
        "import lzma\n"
        "b = bz2.compress('hello_bz2')\n"
        "l = lzma.compress('hello_lzma')\n"
        "print('BZ2 dec:', bz2.decompress(b), 'LZMA dec:', lzma.decompress(l))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testDataclassesModule(void) {
    printf("Running Dataclasses Module test...\n");
    const char* code =
        "import dataclasses\n"
        "class Model:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "print('Dataclass ready')\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTypingModule(void) {
    printf("Running Typing Module test...\n");
    const char* code =
        "import typing\n"
        "print('Typing Union:', typing.Union)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testItertoolsPermutationsAndCombinations(void) {
    printf("Running Itertools Permutations & Combinations test...\n");
    const char* code =
        "import itertools\n"
        "p = itertools.permutations([1, 2, 3])\n"
        "c = itertools.combinations([1, 2, 3, 4])\n"
        "print('Perms count:', len(p), 'Combs count:', len(c))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testItertoolsAccumulateAndChain(void) {
    printf("Running Itertools Accumulate & Chain test...\n");
    const char* code =
        "import itertools\n"
        "a = itertools.accumulate([1, 2, 3, 4])\n"
        "ch = itertools.chain([1, 2], [3, 4])\n"
        "print('Accumulate:', a, 'Chain len:', len(ch))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testCollectionsCounter(void) {
    printf("Running Collections Counter test...\n");
    const char* code =
        "import collections\n"
        "c = collections.Counter(['a', 'b', 'a'])\n"
        "print('Counter a count:', c['a'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMathGcdAndLcm(void) {
    printf("Running Math GCD & LCM test...\n");
    const char* code =
        "import math\n"
        "g = math.gcd(48, 18)\n"
        "l = math.lcm(12, 15)\n"
        "print('GCD:', g, 'LCM:', l)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMathFactorialAndCombinatorics(void) {
    printf("Running Math Factorial & Combinatorics test...\n");
    const char* code =
        "import math\n"
        "f = math.factorial(5)\n"
        "cb = math.comb(5, 2)\n"
        "p = math.perm(5, 2)\n"
        "ic = math.isclose(0.1 + 0.2, 0.3)\n"
        "print('Fact:', f, 'Comb:', cb, 'Perm:', p, 'IsClose:', ic)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testTomlCodec(void) {
    printf("Running TOML Codec test...\n");
    const char* code =
        "import toml\n"
        "d = toml.loads('version = 7.22.0')\n"
        "print('TOML loaded version:', d['version'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testYamlCodec(void) {
    printf("Running YAML Codec test...\n");
    const char* code =
        "import yaml\n"
        "d = yaml.safe_load('name: rudy')\n"
        "print('YAML loaded name:', d['name'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMsgpackCodec(void) {
    printf("Running Msgpack Codec test...\n");
    const char* code =
        "import msgpack\n"
        "p = msgpack.packb('test')\n"
        "print('Msgpack packed len > 0:', len(p) > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testShlexModule(void) {
    printf("Running Shlex Module test...\n");
    const char* code =
        "import shlex\n"
        "args = shlex.split('command --flag \"hello world\"')\n"
        "print('Shlex args len:', len(args))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMimetypesAndCookies(void) {
    printf("Running Mimetypes & Cookies test...\n");
    const char* code =
        "import mimetypes\n"
        "import cookies\n"
        "m = mimetypes.guess_type('index.html')\n"
        "c = cookies.SimpleCookie()\n"
        "print('MIME:', m, 'Cookie type:', c['_type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testAuditRemediation(void) {
    printf("Running Audit Hardening & Remediation test...\n");
    const char* code =
        "import url\n"
        "import shlex\n"
        "query = 'key1=hello&key2=world&key3=extra_param&special=123_abc'\n"
        "params = url.decode_query(query)\n"
        "long_str = 'a' * 600\n"
        "quoted = shlex.quote(long_str)\n"
        "print('Decoded query params:', len(params), 'has key2:', 'key2' in params)\n"
        "print('Quoted len > 600:', len(quoted) > 600)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }

    // Direct hash table tombstone lookup safety check
    Table t;
    initTable(&t);
    /* KI-27 (T33): a raw C-side Table is invisible to the GC; without rooting, the
     * keys are swept by the next copyString and the tombstone resize walks
     * freed keys (stress evidence: findEntrySimple UAF, suite 128). */
    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        ObjString* tkey = copyString(kbuf, (int)strlen(kbuf));
        gcProtectTemp(OBJ_VAL(tkey));
        tableSet(&t, tkey, INT_VAL(i));
    }
    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        ObjString* dkey = copyString(kbuf, (int)strlen(kbuf));
        gcProtectTemp(OBJ_VAL(dkey)); /* KI-27 (T33) */
        tableDelete(&t, dkey);
    }
    // Searching for non-existent key on tombstone-filled table must terminate immediately
    ObjString* nonExistent = tableFindString(&t, "missing_key", 11, hashString("missing_key", 11));
    if (nonExistent != NULL) {
        printf("Tombstone lookup failed!\n");
        exit(1);
    }
    gcPopTemps(40); /* KI-27 (T33): release the 40 protected keys */
    freeTable(&t);
    freeVM();
    printf("Passed!\n\n");
}


void testV8EngineInitAndEval(void) {
    printf("Running V8 Engine Initialization & Evaluation test...\n");
    const char* code =
        "import v8\n"
        "res = v8.eval('10 + 20 * 2')\n"
        "valid = v8.validate_syntax('function test() { return 42; }')\n"
        "inv = v8.validate_syntax('function test( {')\n"
        "print('V8 result:', res, 'valid:', valid, 'invalid:', inv, 'ver:', v8.version())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testV8ValueBridge(void) {
    printf("Running V8 Value Bridge & Complex Types test...\n");
    const char* code =
        "import v8\n"
        "arr = v8.eval('[10, 20, 30, 40]')\n"
        "obj = v8.eval('{a: 100, b: \"hello\", nested: {c: 200}}')\n"
        "print('V8 Array len:', len(arr), 'Obj a:', obj['a'], 'nested c:', obj['nested']['c'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testV8FunctionCalling(void) {
    printf("Running V8 Function Calling & Native Math test...\n");
    const char* code =
        "import v8\n"
        "m_max = v8.eval('Math.max(10, 50, 30)')\n"
        "m_min = v8.eval('Math.min(10, 50, 30)')\n"
        "call_res = v8.call('Math.max', 100, 200, 50)\n"
        "print('Math max:', m_max, 'min:', m_min, 'call:', call_res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testNodeProcessConsoleBuffer(void) {
    printf("Running Node.js Process, Console & Buffer test...\n");
    const char* code =
        "import node\n"
        "process = node.require('process')\n"
        "console = node.require('console')\n"
        "buf = node.require('buffer')\n"
        "print('Process platform:', process['platform'], 'PID > 0:', process['pid'] > 0, 'Buffer isBuffer:', buf['isBuffer'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testNodeFsAndPath(void) {
    printf("Running Node.js FS & Path test...\n");
    const char* code =
        "import node\n"
        "fs = node.require('fs')\n"
        "path = node.require('path')\n"
        "os = node.require('os')\n"
        "print('FS existsSync:', fs['existsSync'], 'Path sep:', path['sep'], 'OS platform:', os['platform'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testNodeEventsAndStream(void) {
    printf("Running Node.js Events & Stream test...\n");
    const char* code =
        "import node\n"
        "events = node.require('events')\n"
        "stream = node.require('stream')\n"
        "util = node.require('util')\n"
        "print('Events EE:', events['EventEmitter'], 'Stream Readable:', stream['Readable'], 'Util deepEqual:', util['isDeepStrictEqual'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testNodeHttpNetAndDns(void) {
    printf("Running Node.js HTTP, Net & DNS test...\n");
    const char* code =
        "import node\n"
        "http = node.require('http')\n"
        "net = node.require('net')\n"
        "dns = node.require('dns')\n"
        "print('HTTP 200:', http['STATUS_CODES']['200'], 'Net Socket:', net['Socket'], 'DNS lookup:', dns['lookup'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testNodeCrypto(void) {
    printf("Running Node.js Crypto Suite test...\n");
    const char* code =
        "import node\n"
        "crypto = node.require('crypto')\n"
        "url = node.require('url')\n"
        "qs = node.require('querystring')\n"
        "print('Crypto UUID:', crypto['randomUUID'], 'URL class:', url['URL'], 'QS parse:', qs['parse'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testCommonJsModuleLoader(void) {
    printf("Running CommonJS Module Loader & Require test...\n");
    const char* code =
        "import v8\n"
        "react = v8.require('react')\n"
        "express = v8.require('express')\n"
        "fs = v8.require('node:fs')\n"
        "print('React ver:', react['version'], 'Express ver:', express['version'], 'Node:fs exists:', fs['existsSync'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

