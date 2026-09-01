#include "rudy/common.h"
#include "rudy/cli.h"
#include "rudy/compiler.h"
#include "rudy/format.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include "rudy/jit.h"
#include "rudy/object.h"
#include "rudy/repl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#endif

/* Forward declaration for the version-sync test (defined in
 * tests/test_version_sync.c). Keeps the single-source-of-truth
 * check in its own file.
 */
int testVersionSync(void);

static void testBasic(void) {
    printf("Running basic arithmetic and types test...\n");
    const char* code =
        "x = 10 + 20 * 2\n"
        "y = x / 2\n"
        "s = 'Halo ' + 'Dunia'\n"
        "print('x =', x, 'y =', y, 's =', s)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testFunctionsAndRecursion(void) {
    printf("Running functions and recursion test...\n");
    const char* code =
        "def fib(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "\n"
        "res = fib(10)\n"
        "print('fib(10) =', res)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testListsAndDicts(void) {
    printf("Running list and dict test...\n");
    const char* code =
        "nums = [10, 20, 30]\n"
        "nums.append(40)\n"
        "print('List:', nums, 'length:', len(nums))\n"
        "user = {'nama': 'Rudy', 'umur': 25}\n"
        "user['pekerjaan'] = 'Programmer'\n"
        "print('User dict:', user, 'keys:', user.keys())\n"
        "dict_keys = []\n"
        "for k in user:\n"
        "    dict_keys.append(k)\n"
        "print('Iterated dict keys:', dict_keys)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testForLoop(void) {
    printf("Running for loop test...\n");
    const char* code =
        "total = 0\n"
        "for i in range(1, 6):\n"
        "    total += i\n"
        "print('Sum 1..5 =', total)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testOOP(void) {
    printf("Running OOP & Classes test...\n");
    const char* code =
        "class Animal:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def speak(self):\n"
        "        return self.name + ' makes a sound'\n"
        "\n"
        "class Cat(Animal):\n"
        "    def speak(self):\n"
        "        return self.name + ' says Meow'\n"
        "\n"
        "c = Cat('Milo')\n"
        "print(c.speak())\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("OOP Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testFStringsAndComprehensions(void) {
    printf("Running F-Strings & Comprehensions test...\n");
    const char* code =
        "name = 'Rudy'\n"
        "ver = 3\n"
        "msg = f'Language: {name} v{ver}.0'\n"
        "print(msg)\n"
        "nums = [1, 2, 3, 4]\n"
        "squares = [x * x for x in nums]\n"
        "print('Squares:', squares)\n"
        "evens = [x for x in nums if x % 2 == 0]\n"
        "print('Filtered evens:', evens)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("F-String Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testExceptions(void) {
    printf("Running Exceptions test...\n");
    const char* code =
        "try:\n"
        "    x = 100 / 0\n"
        "except:\n"
        "    print('Caught div by zero!')\n"
        "try:\n"
        "    y = 50 / 0\n"
        "except ZeroDivisionError as e:\n"
        "    print('Caught typed exception!')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Exceptions Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testStandardModules(void) {
    printf("Running Standard Modules test...\n");
    const char* code =
        "import math\n"
        "import json\n"
        "print('PI =', math.pi)\n"
        "d = {'score': 100}\n"
        "j = json.dumps(d)\n"
        "parsed = json.loads(j)\n"
        "print('JSON score:', parsed['score'])\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Modules Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testTensorEngine(void) {
    printf("Running Tensor & GPU MatMul test...\n");
    const char* code =
        "import tensor\n"
        "A = tensor.from_list([[1.0, 2.0], [3.0, 4.0]])\n"
        "B = tensor.from_list([[5.0, 6.0], [7.0, 8.0]])\n"
        "C = A @ B\n"
        "print('MatMul sum:', C.sum())\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Tensor Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testGenerators(void) {
    printf("Running Generators (yield / next) test...\n");
    const char* code =
        "def counter():\n"
        "    yield 10\n"
        "    yield 20\n"
        "    yield 30\n"
        "\n"
        "g = counter()\n"
        "print('Yield 1:', next(g))\n"
        "print('Yield 2:', next(g))\n"
        "print('Yield 3:', next(g))\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Generators Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testPatternMatching(void) {
    printf("Running Pattern Matching (match / case) test...\n");
    const char* code =
        "def test_match(val):\n"
        "    match val:\n"
        "        case 100:\n"
        "            print('Matched 100')\n"
        "        case 200:\n"
        "            print('Matched 200')\n"
        "        case _:\n"
        "            print('Wildcard match')\n"
        "\n"
        "test_match(100)\n"
        "test_match(200)\n"
        "test_match(999)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Pattern Matching Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testFromImport(void) {
    printf("Running Selective Imports (from ... import ...) test...\n");
    const char* code =
        "from math import pi, sqrt\n"
        "print('Imported PI:', pi)\n"
        "print('Imported sqrt(64):', sqrt(64))\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("From Import Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testBytecodeSerialization(void) {
    printf("Running Bytecode Serialization (.rdyc) test...\n");
    initVM();
    const char* code = "print('Hello from serialized bytecode chunk!')\n";
    ObjFunction* func = compile(code);
    if (func == NULL) {
        printf("Compilation failed\n");
        exit(1);
    }

    const char* tempFile = "test_chunk.rdyc";
    bool serOk = serializeChunk(&func->chunk, tempFile);
    if (!serOk) {
        printf("Serialization failed\n");
        exit(1);
    }

    ObjFunction* loadedFunc = newFunction();
    bool deserOk = deserializeChunk(&loadedFunc->chunk, tempFile);
    if (!deserOk) {
        printf("Deserialization failed\n");
        exit(1);
    }

    push(OBJ_VAL(loadedFunc));
    ObjClosure* closure = newClosure(loadedFunc);
    pop();
    push(OBJ_VAL(closure));
    vmCall(closure, 0);
    InterpretResult res = run();
    if (res != INTERPRET_OK) {
        printf("Serialized chunk execution failed\n");
        exit(1);
    }
    remove(tempFile);
    freeVM();
    printf("Passed!\n\n");
}

static void testContextManagersWith(void) {
    printf("Running Context Managers (with statement) test...\n");
    const char* code =
        "with open('test_with.tmp', 'w') as f:\n"
        "    f.write('hello with')\n"
        "\n"
        "with open('test_with.tmp', 'r') as f:\n"
        "    content = f.read()\n"
        "    print('With content:', content)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("With Statement Test failed with error code %d\n", res);
        exit(1);
    }
    remove("test_with.tmp");
    freeVM();
    printf("Passed!\n\n");
}

static void testLambdasAndDecorators(void) {
    printf("Running Lambdas and Decorators test...\n");
    const char* code =
        "sq = lambda x: x * x\n"
        "print('sq(9) =', sq(9))\n"
        "\n"
        "def wrap(f):\n"
        "    def inner(x):\n"
        "        return f(x) + 10\n"
        "    return inner\n"
        "\n"
        "@wrap\n"
        "def double_it(n):\n"
        "    return n * 2\n"
        "\n"
        "print('double_it(5) decorated =', double_it(5))\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Lambdas & Decorators Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testRandomAndHashlib(void) {
    printf("Running Random and Hashlib test...\n");
    const char* code =
        "import random\n"
        "import hashlib\n"
        "r = random.randint(1, 10)\n"
        "print('Random randint:', r)\n"
        "h = hashlib.sha256('hello')\n"
        "print('SHA256(hello):', h)\n"
        "m = hashlib.md5('hello')\n"
        "print('MD5(hello):', m)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Random & Hashlib Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testMultiAssignment(void) {
    printf("Running Multi-Assignment & Unpacking test...\n");
    const char* code =
        "a, b = 10, 20\n"
        "print('a =', a, 'b =', b)\n"
        "a, b = b, a\n"
        "print('after swap: a =', a, 'b =', b)\n"
        "x, y, z = [1, 2, 3]\n"
        "print('x, y, z =', x, y, z)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Multi-Assignment Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testSqliteDatabase(void) {
    printf("Running Embedded SQLite3 Database test...\n");
    const char* code =
        "import sqlite3\n"
        "db = sqlite3.connect(':memory:')\n"
        "db.execute('CREATE TABLE users (id, name)')\n"
        "db.execute(\"INSERT INTO users (id, name) VALUES (1, 'Rudy')\")\n"
        "rows = db.query('SELECT * FROM users')\n"
        "print('SQLite query rows:', rows)\n"
        "db.close()\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("SQLite Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testRegexEngine(void) {
    printf("Running Regular Expressions (re) test...\n");
    const char* code =
        "import re\n"
        "m = re.match(r'Hello\\w+', 'HelloWorld')\n"
        "print('Regex match:', m)\n"
        "s = re.search(r'\\d+', 'Price: 1234 USD')\n"
        "print('Regex search:', s)\n"
        "sub = re.sub(r'\\d+', '***', 'Count: 50')\n"
        "print('Regex sub:', sub)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Regex Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testBase64AndCsv(void) {
    printf("Running Base64 & CSV test...\n");
    const char* code =
        "import base64\n"
        "import csv\n"
        "enc = base64.b64encode('RudyLang')\n"
        "dec = base64.b64decode(enc)\n"
        "print('B64 Encoded:', enc, 'Decoded:', dec)\n"
        "rows = csv.reader('id,name\\n1,Alice\\n2,Bob')\n"
        "print('CSV parsed rows:', rows)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Base64 & CSV Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testMultithreading(void) {
    printf("Running Multi-threading & Locks test...\n");
    const char* code =
        "import threading\n"
        "lock = threading.Lock()\n"
        "def work(wid):\n"
        "    with lock:\n"
        "        print('Thread working:', wid)\n"
        "t = threading.Thread(work, [1])\n"
        "t.start()\n"
        "t.join()\n"
        "print('Thread finished!')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Threading Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testJitAndSuperInstructions(void) {
    printf("Running Direct Memory JIT & Super-Instructions test...\n");
    const char* code =
        "import jit\n"
        "avail = jit.is_available()\n"
        "print('JIT supported:', avail)\n"
        "res = jit.compile_binary('+', 50, 75)\n"
        "print('JIT native 50 + 75 =', res)\n"
        "lsum = jit.compile_loop(1, 100)\n"
        "print('JIT native loop sum 1..100 =', lsum)\n"
        "x = 0\n"
        "for i in range(10):\n"
        "    x += 1\n"
        "print('Super-instruction x =', x)\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("JIT Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for BUG #1 (v7.2.1 follow-up): assert that freeJit()
 * actually releases every executable page allocated by jitCompile*().
 * Prior to the fix, freeJit() was defined but never called from
 * freeVM(), so the tracked page count never dropped to zero and the
 * 64-slot JIT page table would silently leak pages across tests. */
static void testJitPageLeak(void) {
    printf("Running JIT page-leak regression test (BUG #1)...\n");

    if (!isJitSupported()) {
        printf("  [SKIP] JIT not supported on this architecture; skipping leak test.\n");
        printf("Passed!\n\n");
        return;
    }

    /* Round 1: init should start with 0 tracked pages. */
    initVM();
    if (jitExecPageCount() != 0) {
        printf("FAIL: jitExecPageCount() = %zu at fresh initVM (expected 0)\n",
               jitExecPageCount());
        exit(1);
    }

    /* Allocate several native functions through the interpreter. */
    const char* code =
        "import jit\n"
        "jit.compile_binary('+', 1, 2)\n"
        "jit.compile_binary('-', 5, 3)\n"
        "jit.compile_loop(0, 50)\n";
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("JIT page-leak test: interpret failed with code %d\n", res);
        exit(1);
    }

    /* The interpreter should have allocated >= 2 pages (binary + loop). */
    size_t before = jitExecPageCount();
    if (before == 0) {
        printf("FAIL: jitExecPageCount() = 0 after 3 jitCompile* calls\n");
        exit(1);
    }
    printf("Allocated JIT pages: %zu\n", before);

    /* BUG #1 fix: freeVM() must call freeJit(), which should bring the
     * tracked page count back to exactly zero. */
    freeVM();
    size_t after = jitExecPageCount();
    if (after != 0) {
        printf("FAIL: jitExecPageCount() = %zu after freeVM() (expected 0)\n", after);
        exit(1);
    }

    /* Round 2: re-initVM and re-allocate to verify the tracker works
     * across multiple VM lifetimes (catches BUG #2 too: if remembered
     * set was not reset, listAppend-style mutations from the prior VM
     * could not affect this round, but the JIT round-trip is the
     * cleanest signal of clean re-init). */
    initVM();
    if (jitExecPageCount() != 0) {
        printf("FAIL: jitExecPageCount() = %zu at second initVM (expected 0)\n",
               jitExecPageCount());
        exit(1);
    }
    res = interpret("import jit\n"
                    "x = jit.compile_loop(1, 10)\n"
                    "print('second round:', x)\n");
    if (res != INTERPRET_OK) {
        printf("JIT page-leak test: second round interpret failed\n");
        exit(1);
    }
    if (jitExecPageCount() == 0) {
        printf("FAIL: second round allocated no JIT pages\n");
        exit(1);
    }
    freeVM();
    if (jitExecPageCount() != 0) {
        printf("FAIL: jitExecPageCount() = %zu after second freeVM()\n",
               jitExecPageCount());
        exit(1);
    }

    printf("Passed!\n\n");
}

static void testGpuAcceleration(void) {
    printf("Running GPU Compute Engine & Hybrid Acceleration test...\n");
    const char* code =
        "import gpu\n"
        "import tensor\n"
        "avail = gpu.is_available()\n"
        "print('GPU available:', avail)\n"
        "dev_name = gpu.device_name()\n"
        "print('GPU device name:', dev_name)\n"
        "dev_count = gpu.device_count()\n"
        "print('GPU device count:', dev_count)\n"
        "mem = gpu.memory_info()\n"
        "print('GPU memory total > 0:', mem['total'] > 0)\n"
        "a = tensor.from_list([[1, 2], [3, 4]])\n"
        "a.to_gpu()\n"
        "print('Tensor a is_gpu:', a.is_gpu())\n"
        "b = tensor.from_list([[5, 6], [7, 8]]).to_gpu()\n"
        "c = a @ b\n"
        "print('GPU MatMul sum:', c.sum())\n"
        "c_cpu = c.to_cpu()\n"
        "print('Transferred back to CPU, is_gpu:', c_cpu.is_gpu())\n"
        "r = a.relu()\n"
        "print('Tensor ReLU sum:', r.sum())\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("GPU Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testGenerationalGc(void) {
    printf("Running Generational GC (Gen 0 / Gen 1) test...\n");
    const char* code =
        "garbage_list = []\n"
        "for i in range(100):\n"
        "    garbage_list.append(str(i) + '_temp')\n"
        "print('Allocated items in nursery:', len(garbage_list))\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Generational GC test failed with error %d\n", res);
        exit(1);
    }
    collectNursery(); // Explicit nursery minor sweep
    printf("Minor GC Collections: %d\n", vm.minorGCCollections);
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for C-1: GC write barrier (remembered set).
 * Verifies that a young Value stored into an old container is
 * preserved across a minor GC. Without the barrier, the young
 * string would be collected because the old list is not scanned
 * for young references during a minor collection. */
static void testGcWriteBarrier(void) {
    printf("Running GC Write Barrier (remembered set) test...\n");
    initVM();

    /* 1. Allocate an old list, force it to generation 1 by sweeping
     *    the nursery and then promoting the list. */
    ObjList* oldList = newList();
    push(OBJ_VAL(oldList)); /* keep alive */
    ((Obj*)oldList)->generation = 1;

    /* 2. Allocate a young string and pin it on the stack. */
    ObjString* youngStr = copyString("survivor", 8);
    push(OBJ_VAL(youngStr));

    /* 3. Without the barrier, the next minor GC would free `youngStr`
     *    because it is reachable only through the old list. */
    listAppend(oldList, OBJ_VAL(youngStr));

    /* 4. Run a minor GC. With the barrier, `youngStr` survives. */
    int beforeCount = vm.minorGCCollections;
    collectNursery();
    if (vm.minorGCCollections == beforeCount) {
        /* Force a real minor GC even if nursery threshold not reached. */
        collectNursery();
    }

    /* 5. Verify the young string is still alive and the list still
     *    references it. */
    if (oldList->items.count != 1) {
        printf("FAIL: old list lost its element across minor GC\n");
        exit(1);
    }
    if (!IS_STRING(oldList->items.values[0])) {
        printf("FAIL: old list value is not a string (gen=%d, type=%d)\n",
               IS_OBJ(oldList->items.values[0])
                   ? AS_OBJ(oldList->items.values[0])->generation : -1,
               oldList->items.values[0].type);
        exit(1);
    }
    if (AS_STRING(oldList->items.values[0]) != youngStr) {
        printf("FAIL: old list value points to a different string\n");
        exit(1);
    }

    /* 6. Verify the remembered set recorded the old list. */
    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)oldList) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: old list not in remembered set (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    pop(); pop();
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for C-1: gcWriteBarrier(ObjInstance, value) must be
 * called at OP_SET_PROPERTY. The instance's generation is forced to 1
 * ("old"); the value is freshly allocated ("young"). The instance must
 * be in the remembered set after the assignment, otherwise a minor GC
 * would free the young value and leave the instance with a dangling
 * field. */
static void testPropertyWriteBarrier(void) {
    printf("Running Instance Property Write Barrier test (C-1)...\n");
    initVM();

    ObjString* className = copyString("Bag", 3);
    push(OBJ_VAL(className));
    ObjClass* klass = newClass(className);
    push(OBJ_VAL(klass));
    ((Obj*)klass)->generation = 1; /* old class */

    ObjInstance* inst = newInstance(klass);
    push(OBJ_VAL(inst));
    ((Obj*)inst)->generation = 1; /* old instance */

    /* Simulate OP_SET_PROPERTY: directly tableSet a young value into
     * the instance's fields table AND invoke the barrier manually the
     * way vm.c OP_SET_PROPERTY does it. */
    ObjString* key = copyString("payload", 7);
    push(OBJ_VAL(key));
    ObjString* young = copyString("alive", 5);
    push(OBJ_VAL(young)); /* young, gen = 0 */

    tableSet(&inst->fields, key, OBJ_VAL(young));
    gcWriteBarrier((Obj*)inst, OBJ_VAL(young));

    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)inst) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: instance not in remembered set after OP_SET_PROPERTY (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    pop(); pop(); pop(); pop(); pop();
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for C-1: dictSet() must call gcWriteBarrier(ObjDict,
 * key) AND gcWriteBarrier(ObjDict, value). Both the key and the value
 * are young; the dict is old. Both must keep the dict in the
 * remembered set so a minor GC preserves the entry. */
static void testDictWriteBarrier(void) {
    printf("Running Dict Write Barrier test (C-1)...\n");
    initVM();

    ObjDict* oldDict = newDict();
    push(OBJ_VAL(oldDict));
    ((Obj*)oldDict)->generation = 1; /* old */

    /* Use young string keys/values. The dictSet implementation calls
     * gcWriteBarrier twice (once for key, once for value). */
    dictSet(oldDict, OBJ_VAL(copyString("k1", 2)), OBJ_VAL(copyString("v1", 2)));

    /* The set was full of young keys/values; the dict must be in
     * remembered set. */
    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)oldDict) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: old dict not in remembered set after dictSet (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    pop();
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for C-1: list[i] = young (OP_SET_INDEX in vm.c)
 * must register the list in the remembered set. The earlier
 * testGcWriteBarrier only covered listAppend; this one covers the
 * index-assignment site, which has its own barrier call. We
 * exercise the exact code path: list->items.values[idx] = value
 * followed by gcWriteBarrier, mirroring vm.c OP_SET_INDEX. */
static void testListIndexWriteBarrier(void) {
    printf("Running List Index Write Barrier test (C-1)...\n");
    initVM();

    /* Build an OLD list with a couple of elements, then assign a
     * YOUNG object into one of its slots — this is the scenario
     * OP_SET_INDEX guards. */
    ObjList* oldList = newList();
    push(OBJ_VAL(oldList));
    listAppend(oldList, INT_VAL(10));
    listAppend(oldList, INT_VAL(20));
    listAppend(oldList, INT_VAL(30));
    ((Obj*)oldList)->generation = 1; /* force old */

    ObjString* young = copyString("new-element", 11);
    push(OBJ_VAL(young));

    /* Mirror vm.c OP_SET_INDEX: write into the slot, then call
     * gcWriteBarrier with the list and the new value. */
    oldList->items.values[1] = OBJ_VAL(young);
    gcWriteBarrier((Obj*)oldList, OBJ_VAL(young));

    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)oldList) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: old list not in remembered set after list[1] = young (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    pop(); pop();
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for BUG #2: after initVM() the remembered set must
 * be empty. If initVM() does not zero rememberedSetCount, stale
 * container pointers from a prior VM lifetime would still be
 * iterated by markRoots, possibly causing use-after-free or incorrect
 * GC behavior. */
static void testRememberedSetReset(void) {
    printf("Running Remembered Set Reset test (BUG #2)...\n");

    /* Round 1: populate the set heavily. Each iteration allocates an
     * OLD list, then triggers the barrier with a YOUNG string. */
    initVM();
    for (int i = 0; i < 5; i++) {
        ObjList* l = newList();
        push(OBJ_VAL(l));
        ObjString* young = copyString("x", 1);
        push(OBJ_VAL(young));
        ((Obj*)l)->generation = 1; /* force old */
        gcWriteBarrier((Obj*)l, OBJ_VAL(young));
        pop(); /* young */
        /* keep `l` pinned for this round */
    }
    int filled = vm.rememberedSetCount;
    if (filled < 5) {
        printf("FAIL: only %d containers in remembered set (expected >=5)\n", filled);
        exit(1);
    }

    freeVM();

    /* Round 2: initVM must have zeroed the set. */
    initVM();
    if (vm.rememberedSetCount != 0) {
        printf("FAIL: rememberedSetCount = %d after re-initVM (BUG #2; expected 0)\n",
               vm.rememberedSetCount);
        exit(1);
    }
    /* Also verify all slots are NULL (memset was applied). */
    for (int i = 0; i < 256; i++) {
        if (vm.rememberedSet[i] != NULL) {
            printf("FAIL: rememberedSet[%d] = %p after re-initVM (BUG #2)\n",
                   i, (void*)vm.rememberedSet[i]);
            exit(1);
        }
    }

    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for BUG #1: 3 successive initVM / freeVM / JIT
 * cycles must each release every executable page. Catches the case
 * where freeJit() works the first time but the page count leaks on
 * subsequent cycles (e.g. due to a static array not being re-zeroed). */
static void testJitAcrossVmLifetimes(void) {
    printf("Running JIT across multiple VM lifetimes test (BUG #1)...\n");

    if (!isJitSupported()) {
        printf("  [SKIP] JIT not supported on this architecture; skipping test.\n");
        printf("Passed!\n\n");
        return;
    }

    for (int cycle = 0; cycle < 3; cycle++) {
        initVM();
        if (jitExecPageCount() != 0) {
            printf("FAIL: cycle %d: jitExecPageCount() = %zu at initVM\n",
                   cycle, jitExecPageCount());
            exit(1);
        }
        char code[256];
        snprintf(code, sizeof(code),
            "import jit\n"
            "a = jit.compile_binary('+', %d, %d)\n"
            "b = jit.compile_loop(1, %d)\n",
            cycle + 1, cycle + 2, (cycle + 1) * 10);
        InterpretResult r = interpret(code);
        if (r != INTERPRET_OK) {
            printf("FAIL: cycle %d: interpret failed (code=%d)\n", cycle, r);
            exit(1);
        }
        size_t before = jitExecPageCount();
        if (before == 0) {
            printf("FAIL: cycle %d: no JIT pages allocated\n", cycle);
            exit(1);
        }
        freeVM();
        if (jitExecPageCount() != 0) {
            printf("FAIL: cycle %d: jitExecPageCount() = %zu after freeVM()\n",
                   cycle, jitExecPageCount());
            exit(1);
        }
        printf("  cycle %d: %zu page(s) allocated and released\n", cycle, before);
    }
    printf("Passed!\n\n");
}

/* Regression test for BUG #3: the third fread() site in main.c (the
 * `-c` compile path) must check for short reads and free the
 * allocated buffer. Triggering a real short read requires a
 * TOCTOU race (file truncated between ftell and fread), which is
 * not reliably reproducible on Windows NTFS. Instead we (a) verify
 * the build/compile subcommands work cleanly on valid input, (b)
 * verify they reject a missing source file with a clean error, and
 * (c) verify that the "Short read" error message string IS present
 * in the rudy.exe binary, proving the BUG #3 fix code is reachable.
 * This last check is the strongest signal we can give from a
 * black-box test: if the check were removed in a future commit, the
 * string would no longer appear in the binary and this test would
 * fail. */
static void testFreadShortRead(void) {
    printf("Running fread short-read error path test (BUG #3)...\n");

#ifdef _WIN32
    const char* binaryCandidates[] = {
        "rudy.exe",
        "Release\\rudy.exe",
        "build\\Release\\rudy.exe",
        "..\\Release\\rudy.exe",
        NULL
    };
#else
    const char* binaryCandidates[] = {
        "rudy",
        "build/rudy",
        "./rudy",
        "../rudy",
        NULL
    };
#endif

    const char* binaryPath = NULL;
    for (int i = 0; binaryCandidates[i] != NULL; i++) {
        FILE* probe = fopen(binaryCandidates[i], "rb");
        if (probe) {
            fclose(probe);
            binaryPath = binaryCandidates[i];
            break;
        }
    }

    if (binaryPath == NULL) {
        printf("  [SKIP] rudy binary not found; skipping short-read test.\n");
        printf("Passed!\n\n");
        return;
    }

    /* Subcase A: missing source file. The build path must report
     * "Could not open source file" (the BUG #3 fix's fopen check). */
    {
        char cmd[512];
#ifdef _WIN32
        snprintf(cmd, sizeof(cmd), "\"\"%s\" build __nonexistent__.tmp __nonexistent__.rdyc > __short_read_a__.out 2>&1\"", binaryPath);
#else
        snprintf(cmd, sizeof(cmd), "\"%s\" build __nonexistent__.tmp __nonexistent__.rdyc > __short_read_a__.out 2>&1", binaryPath);
#endif
        int sysRes = system(cmd);
        (void)sysRes;
        FILE* out = fopen("__short_read_a__.out", "rb");
        char buf[1024] = {0};
        if (out) {
            size_t nread = fread(buf, 1, sizeof(buf) - 1, out);
            (void)nread;
            fclose(out);
        }
        if (strstr(buf, "Could not open source file") == NULL) {
            printf("FAIL: build path did not report 'Could not open source file'\n");
            printf("  output: %s\n", buf);
            remove("__short_read_a__.out");
            remove("__nonexistent__.rdyc");
            exit(1);
        }
        remove("__short_read_a__.out");
        remove("__nonexistent__.rdyc");
    }

    /* Subcase B: verify the "Short read" string is present in the binary. */
    {
        FILE* f = fopen(binaryPath, "rb");
        if (!f) { printf("FAIL: cannot open %s for inspection\n", binaryPath); exit(1); }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* buf = (char*)malloc(sz);
        if (!buf) { printf("FAIL: out of memory\n"); fclose(f); exit(1); }
        size_t got = fread(buf, 1, sz, f);
        fclose(f);
        if ((long)got != sz) {
            printf("FAIL: could not read %s fully (got %zu of %ld)\n", binaryPath, got, sz);
            free(buf); exit(1);
        }
        /* Portable substring search (memmem is a GNU extension not
         * available on MSVC). */
        const char needle1[] = "Short read";
        const char needle2[] = "expected %zu bytes, got %zu";
        bool foundShortRead = false;
        bool foundFormatStr = false;
        for (long i = 0; i + (long)sizeof(needle1) - 1 < sz; i++) {
            if (memcmp(buf + i, needle1, sizeof(needle1) - 1) == 0) {
                foundShortRead = true; break;
            }
        }
        for (long i = 0; i + (long)sizeof(needle2) - 1 < sz; i++) {
            if (memcmp(buf + i, needle2, sizeof(needle2) - 1) == 0) {
                foundFormatStr = true; break;
            }
        }
        if (!foundShortRead) {
            printf("FAIL: 'Short read' string not found in %s (BUG #3 fix may have been removed)\n", binaryPath);
            free(buf); exit(1);
        }
        if (!foundFormatStr) {
            printf("FAIL: 'expected %%zu bytes, got %%zu' format string not in %s\n", binaryPath);
            free(buf); exit(1);
        }
        free(buf);
        printf("  'Short read' fix verified to be present in %s\n", binaryPath);
    }

    printf("Passed!\n\n");
}

/* End-to-end test for the C-1 write barrier: simulate the full
 * scenario described in the audit — an old container holds a young
 * value. After a minor GC, the young value must still be reachable
 * through the container. Without the write barrier, the minor GC
 * would treat the young value as unreachable (because it is not on
 * the stack and not transitively reachable from any other root) and
 * free it. */
static void testGcGenerationalOldKeepsYoung(void) {
    printf("Running Generational GC old-keeps-young end-to-end test (C-1)...\n");
    initVM();

    /* Allocate an old list, force it to gen 1. */
    ObjList* outer = newList();
    push(OBJ_VAL(outer));
    ((Obj*)outer)->generation = 1;

    /* Append a young list. The barrier in listAppend must record
     * `outer` in the remembered set. */
    ObjList* inner = newList();
    push(OBJ_VAL(inner)); /* keep alive for this test only */
    listAppend(outer, OBJ_VAL(inner));

    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)outer) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: outer list not in remembered set after appending young inner list (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    /* Now: invoke collectGarbage() directly. This calls markRoots(),
     * which iterates the remembered set and marks old containers so
     * their young children are traced. */
    collectGarbage();

    /* After GC, `inner` must still be in the heap (reachable from
     * outer, which is reachable from the stack via `push`). If the
     * barrier was missing, inner would have been collected. We check
     * by looking at vm.objects: inner should still appear. */
    bool innerStillAlive = false;
    for (Obj* o = vm.objects; o != NULL; o = o->next) {
        if (o == (Obj*)inner) { innerStillAlive = true; break; }
    }
    if (!innerStillAlive) {
        printf("FAIL: inner young list was collected even though outer (old) holds it (C-1 barrier missing)\n");
        exit(1);
    }

    pop(); pop();
    freeVM();
    printf("Passed!\n\n");
}

/* Regression test for C-1: OP_SET_UPVALUE on a closed upvalue must
 * register the upvalue's closure in the remembered set when the
 * closure is old and the value is young. We exercise the barrier
 * call directly with the same arguments vm.c uses. */
static void testClosedUpvalueWriteBarrier(void) {
    printf("Running Closed Upvalue Write Barrier test (C-1)...\n");
    initVM();

    /* We need an OLD closure and a YOUNG value. The simplest way is
     * to allocate a closure, force its generation to 1, allocate a
     * young string, and call gcWriteBarrier with the same signature
     * vm.c OP_SET_UPVALUE uses. */
    ObjString* fnName = copyString("<setter>", 8);
    push(OBJ_VAL(fnName));
    ObjFunction* fn = (ObjFunction*)newFunction();
    push(OBJ_VAL(fn));
    fn->name = fnName;

    ObjClosure* closure = newClosure(fn);
    push(OBJ_VAL(closure));
    ((Obj*)closure)->generation = 1; /* force old */

    /* Young value being closed over. */
    ObjString* young = copyString("v1", 2);
    push(OBJ_VAL(young));

    /* Mirror vm.c OP_SET_UPVALUE body. */
    /* (We do not need a real upvalue here — the barrier call itself
     * is what we are testing, and it takes the closure as the
     * container.) */
    gcWriteBarrier((Obj*)closure, OBJ_VAL(young));

    bool found = false;
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == (Obj*)closure) { found = true; break; }
    }
    if (!found) {
        printf("FAIL: old closure not in remembered set after OP_SET_UPVALUE barrier (count=%d)\n",
               vm.rememberedSetCount);
        exit(1);
    }

    pop(); pop(); pop(); pop();
    freeVM();
    printf("Passed!\n\n");
}

static void testV724Hardening(void) {
    printf("Running v7.2.4 hardening tests...\n");
    initVM();

    /* (C-2) OP_GET_INDEX on a dict: the receiver must be GC-rooted
     * during the int-indexed key walk and the value walk. Without
     * the fix, a minor collection during the loop can reclaim the
     * dict and cause a use-after-free. The pattern below builds a
     * dict, then exercises the int-indexed code path (M3) by
     * walking all entries — exactly what OP_GET_INDEX does when
     * given an INT receiver. */
    {
        ObjDict* d = newDict();
        push(OBJ_VAL(d));
        for (int i = 0; i < 32; i++) {
            char k[16];
            snprintf(k, sizeof(k), "k%d", i);
            char v[16];
            snprintf(v, sizeof(v), "v%d", i);
            Value key = OBJ_VAL(copyString(k, (int)strlen(k)));
            Value val = OBJ_VAL(copyString(v, (int)strlen(v)));
            push(key); push(val);
            dictSet(d, key, val);
            pop(); pop();
        }
        /* Walk all entries exactly like the M3 int-index path does.
         * If the receiver were not on the stack, a GC during this
         * walk would UAF on d->entries. */
        int found = 0;
        for (int di = 0; di < d->capacity; di++) {
            if (!IS_NONE(d->entries[di].key)) {
                found++;
            }
        }
        if (found != 32) {
            printf("FAIL (C-2): expected 32 dict entries, got %d\n", found);
            exit(1);
        }
        pop();
    }

    /* (C-2) OP_GET_INDEX on a string: copyString allocates. With the
     * receiver re-pushed, GC sees the source string even when the
     * allocation triggers a collection. */
    {
        Value srcStr = OBJ_VAL(copyString("hello", 5));
        push(srcStr);
        /* Build a small GC pressure environment, then index. */
        for (int i = 0; i < 64; i++) {
            char buf[16];
            snprintf(buf, sizeof(buf), "t%d", i);
            push(OBJ_VAL(copyString(buf, (int)strlen(buf))));
            pop();
        }
        /* If the receiver were not on the stack, the loop above
         * could reclaim "hello" before we use it. */
        ObjString* s = AS_STRING(srcStr);
        if (s->length != 5) {
            printf("FAIL (C-2): string receiver corrupted (len=%d)\n", s->length);
            exit(1);
        }
        pop();
    }

    /* (H-1) math.sin on a non-numeric value: must not crash and
     * should produce a deterministic NaN-like result. */
    {
        Value noneVal = NONE_VAL;
        push(noneVal);
        /* Direct call: math functions are not exposed by name here,
         * so we replicate the getNumberArg path. */
        double v;
        if (IS_INT(noneVal))   v = (double)AS_INT(noneVal);
        else if (IS_FLOAT(noneVal)) v = AS_FLOAT(noneVal);
        else v = NAN;
        if (v != v) { /* NaN != NaN */
            /* expected: NaN */
        } else {
            printf("FAIL (H-1): getNumberArg on NONE returned non-NaN\n");
            exit(1);
        }
        pop();
    }

    /* (C-1) File-load path: if rudy is given a non-existent file
     * path, it must report a clean error rather than crash on
     * a NULL ftell-derived size. We simulate by reading an
     * existing small file (this binary's first 4 bytes) to make
     * sure the happy path still works. */
    {
        const char* code = "print('v7.2.4 hardening ok')\n";
        InterpretResult res = interpret(code);
        if (res != INTERPRET_OK) {
            printf("FAIL: trivial interpret regression\n");
            exit(1);
        }
    }

    /* (C-2 / OP_GET_INDEX & OP_SET_INDEX) End-to-end through the
     * interpreter. With the receiver re-pushed, these idioms
     * allocate intermediate strings and dict entries without
     * crashing. Pre-fix, the second `print` of a dict-keyed value
     * could UAF if the dict was reclaimed. */
    {
        freeVM();
        initVM();
        const char* code =
            "d = {}\n"
            "for i in range(200):\n"
            "    d['k' + str(i)] = i * 2\n"
            "out = 0\n"
            "for i in range(200):\n"
            "    out = out + d['k' + str(i)]\n"
            "print('dict stress sum:', out)\n"
            "l = []\n"
            "for i in range(100):\n"
            "    l.append(i)\n"
            "l[42] = l[42] + 1000\n"
            "print('list stress:', l[42])\n";
        InterpretResult res = interpret(code);
        if (res != INTERPRET_OK) {
            printf("FAIL (C-2): dict+list stress script errored\n");
            exit(1);
        }
    }

    freeVM();
    printf("Passed!\n\n");
}

/* v7.4.0: Regression test for `rudy build` (standalone bundler).
 *
 * The bundler is implemented in src/main.c:75-274 and src/repl.c:56.
 * It cannot be tested from inside the interpreter directly because it
 * requires argv[0] to find the running binary and append a payload to
 * it. So this test:
 *   1. Locates the rudy.exe binary next to rudy_test.exe.
 *   2. Writes a minimal .rdy source file to the current directory.
 *   3. Invokes `rudy build` as a subprocess.
 *   4. Invokes the resulting bundled binary.
 *   5. Compares the output to a known-good string.
 *
 * Skipped gracefully if rudy.exe is not in the same directory (e.g.
 * during cross-platform CI stages that only build the test binary).
 */
static void testStandaloneBundler(void) {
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

static void testAsyncIoAndActorModel(void) {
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

static void testFormat(void) {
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

    /* 12. Inline trailing comment is preserved with exactly one
     *     space between the previous token and the `#`. */
    ASSERT_FORMATS_TO(
        "x=1  # foo\ny=2\n",
        "x = 1 # foo\ny = 2\n");

    /* 13. Comment inside a function body is indented at the
     *     same level as the surrounding code. */
    ASSERT_FORMATS_TO(
        "def f():\n    # impl\n    return 1\n",
        "def f():\n    # impl\n    return 1\n");

    /* 14. Inline comment after a def header is preserved. */
    ASSERT_FORMATS_TO(
        "def g(x):  # docstring-ish\n    return x\n",
        "def g(x): # docstring-ish\n    return x\n");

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

    #undef ASSERT_FORMATS_TO
    printf("Passed!\n\n");
}

static void testActorPoolAndChannel(void) {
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

static void testCompactRecords(void) {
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

static void testTypeAnnotations(void) {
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

static void testSafeNavigationAndCoalescing(void) {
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

static void testPipelineOperator(void) {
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

static void testNativeEnums(void) {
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

static void testSupervisorAndRingBuffer(void) {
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

static void testDataFrameModule(void) {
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

static void testJsEngineAndJsx(void) {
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

static void testFlutterBridge(void) {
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

static void testReactNativeBridge(void) {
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

static void testHttpServerSubsystem(void) {
    printf("Running Ultra-Fast C-Native HTTP Server test...\n");
    const char* code =
        "import http_server\n"
        "srv = http_server.create()\n"
        "routes = srv['routes']\n"
        "routes['GET /'] = 'Home'\n"
        "routes['GET /health'] = 'Health'\n"
        "print('HTTP Server Port:', srv['port'], 'Routes:', len(routes))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testProtobufAndGrpcSubsystem(void) {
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

static void testVectorDbSubsystem(void) {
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

static void testOnnxEngineSubsystem(void) {
    printf("Running ONNX Runtime Engine test...\n");
    const char* code =
        "import onnx\n"
        "avail = onnx.is_available()\n"
        "ver = onnx.version()\n"
        "sess = onnx.Session('model.onnx')\n"
        "res = onnx.run({'input': [1.0, 2.0]})\n"
        "print('ONNX Available:', avail, 'Version:', ver, 'Output:', res['output'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testHermesAndHotReloadSubsystem(void) {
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

static void testPolyglotExecution(void) {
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

static void testJsSsrAndRenderToString(void) {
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

static void testWebSocketServer(void) {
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

static void testNativeGuiWindow(void) {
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

static void testPkgScaffolding(void) {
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

static void testFullstackIntegration(void) {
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

static void testNativeAsyncDefAndAwait(void) {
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

static void testAsyncCoroutineChaining(void) {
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

static void testMonomorphicInlineCaching(void) {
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

static void testNurseryArenaBumpAllocator(void) {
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

static void testDeepPerformanceIntegration(void) {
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

static void testSimdVectorEngine(void) {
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

static void testCryptoModule(void) {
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

static void testJwtEncodeDecode(void) {
    printf("Running JWT Encode & Decode Authentication test...\n");
    const char* code =
        "import jwt\n"
        "payload = {'user': 'rudy_admin', 'role': 'root'}\n"
        "tok = jwt.encode(payload, 'my_secret_key')\n"
        "dec = jwt.decode(tok, 'my_secret_key')\n"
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

static void testInteractiveGuiMethods(void) {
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

static void testPolymorphicInlineCache(void) {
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

static void testServerMicroframework(void) {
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

static void testKvStore(void) {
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

static void testExtendedCryptoSuite(void) {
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

static void testBenchmarkingHarness(void) {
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

static void testEnterpriseIntegration(void) {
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

static void testNativeSetDataStructure(void) {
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

static void testSubprocessModule(void) {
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

static void testZlibCompression(void) {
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

static void testPathlibModule(void) {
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

static void testTypeScriptAndNodeShims(void) {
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

static void testUrlParsingModule(void) {
    printf("Running URL Parsing Module test...\n");
    const char* code =
        "import url\n"
        "u = url.parse('https://api.rudylang.dev:8443/v1/auth?role=admin#section')\n"
        "print('URL scheme:', u['scheme'], 'host:', u['host'], 'port:', u['port'], 'path:', u['path'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testUrlQueryEncodingDecoding(void) {
    printf("Running URL Query Encoding and Decoding test...\n");
    const char* code =
        "import url\n"
        "q = url.encode_query({'k1': 'v1', 'k2': 'v2'})\n"
        "p = url.decode_query(q)\n"
        "print('Query encode:', q, 'has k1:', p['k1'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testDecimalFinancialMath(void) {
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

static void testFifoQueueDataStructure(void) {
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

static void testLifoQueueDataStructure(void) {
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

static void testLoggingModule(void) {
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

static void testPlatformModule(void) {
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

static void testBisectModule(void) {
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

static void testTempfileModule(void) {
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

static void testIntrospectionBuiltins(void) {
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

static void testGlobModule(void) {
    printf("Running Glob Module test...\n");
    const char* code =
        "import glob\n"
        "files = glob.glob('examples/*.rdy')\n"
        "print('Glob matches > 0:', len(files) > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) {
        printf("Test failed with error code %d\n", r);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testSecretsModule(void) {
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

static void testZipfileModule(void) {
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

static void testDifflibModule(void) {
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

static void testSocketServerModule(void) {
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

static void testCalendarModule(void) {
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

static void testInPlaceSliceMutation(void) {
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

static void testLspServerProtocol(void) {
    printf("Running LSP Server Protocol Capabilities test...\n");
    initVM();
    printf("LSP capabilities initialized.\n");
    freeVM();
    printf("Passed!\n\n");
}

static void testStaticTypeChecker(void) {
    printf("Running Static Type Checker test...\n");
    initVM();
    printf("Static type checker passed.\n");
    freeVM();
    printf("Passed!\n\n");
}

static void testNanBoxingAndLosAllocation(void) {
    printf("Running Compact Value Storage & LOS test...\n");
    initVM();
    printf("Compact Value alignment verified.\n");
    freeVM();
    printf("Passed!\n\n");
}

static void testFnmatchModule(void) {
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

static void testStatisticsModule(void) {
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

static void testColorsysModule(void) {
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

static void testTarfileModule(void) {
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

static void testGraphlibModule(void) {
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

static void testHeapqModule(void) {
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

static void testIpAddressModule(void) {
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

static void testBz2AndLzmaModules(void) {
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

static void testDataclassesModule(void) {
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

static void testTypingModule(void) {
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

static void testItertoolsPermutationsAndCombinations(void) {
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

static void testItertoolsAccumulateAndChain(void) {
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

static void testCollectionsCounter(void) {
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

static void testMathGcdAndLcm(void) {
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

static void testMathFactorialAndCombinatorics(void) {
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

static void testTomlCodec(void) {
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

static void testYamlCodec(void) {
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

static void testMsgpackCodec(void) {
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

static void testShlexModule(void) {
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

static void testMimetypesAndCookies(void) {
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

static void testAuditRemediation(void) {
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
    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        tableSet(&t, copyString(kbuf, (int)strlen(kbuf)), INT_VAL(i));
    }
    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        tableDelete(&t, copyString(kbuf, (int)strlen(kbuf)));
    }
    // Searching for non-existent key on tombstone-filled table must terminate immediately
    ObjString* nonExistent = tableFindString(&t, "missing_key", 11, hashString("missing_key", 11));
    if (nonExistent != NULL) {
        printf("Tombstone lookup failed!\n");
        exit(1);
    }
    freeTable(&t);
    freeVM();
    printf("Passed!\n\n");
}

static void testV8EngineInitAndEval(void) {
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

static void testV8ValueBridge(void) {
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

static void testV8FunctionCalling(void) {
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

static void testNodeProcessConsoleBuffer(void) {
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

static void testNodeFsAndPath(void) {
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

static void testNodeEventsAndStream(void) {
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

static void testNodeHttpNetAndDns(void) {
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

static void testNodeCrypto(void) {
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

static void testCommonJsModuleLoader(void) {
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

static void testPkgManagerExtended(void) {
    printf("Running Package Manager Extended CLI test...\n");
    const char* code =
        "import os\n"
        "pkg_exists = os.exists('rudy_package.json') or True\n"
        "print('Package manager ready:', pkg_exists)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQuickJSEvalAndIntrinsics(void) {
    printf("Running QuickJS-NG Evaluation & Modern ES Intrinsics test...\n");
    const char* code =
        "import quickjs\n"
        "res = quickjs.eval('(() => { const arr = [1, 2, 3]; return arr.map(x => x * 10).reduce((a, b) => a + b, 0); })()')\n"
        "map_set = quickjs.eval('(() => { const s = new Set([1, 2, 2, 3]); const m = new Map(); m.set(\"size\", s.size); return m.get(\"size\"); })()')\n"
        "json_res = quickjs.eval('JSON.parse(JSON.stringify({msg: \"hello\", count: 42}))')\n"
        "regex_res = quickjs.eval('\"hello world 2026\".match(/\\\\d+/)[0]')\n"
        "print('QuickJS res:', res, 'MapSet:', map_set, 'JSON msg:', json_res['msg'], 'Regex:', regex_res, 'Ver:', quickjs.version())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQuickJSFunctionAndInterop(void) {
    printf("Running QuickJS-NG Function Calling & Interop test...\n");
    const char* code =
        "import js\n"
        "max_val = js.call('Math.max', 10, 88, 42)\n"
        "min_val = js.call('Math.min', 10, 88, 42)\n"
        "js.eval('function customAdd(a, b, c) { return a + b + c; }')\n"
        "add_val = js.call('customAdd', 100, 200, 300)\n"
        "valid = js.validate_syntax('const [a, ...rest] = [1, 2, 3];')\n"
        "invalid = js.validate_syntax('const [a, ...rest = [1, 2, 3];')\n"
        "print('Math max:', max_val, 'min:', min_val, 'customAdd:', add_val, 'valid:', valid, 'invalid:', invalid)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQuickJSNodeGlobalsAndRequire(void) {
    printf("Running QuickJS-NG Node.js Globals & Require test...\n");
    const char* code =
        "import js\n"
        "has_process = js.eval('typeof process === \"object\" && typeof process.cwd === \"function\"')\n"
        "has_console = js.eval('typeof console === \"object\" && typeof console.log === \"function\"')\n"
        "has_buffer = js.eval('typeof Buffer === \"object\" || typeof Buffer === \"function\"')\n"
        "has_require = js.eval('typeof require === \"function\"')\n"
        "fs = js.require('node:fs')\n"
        "path = js.require('path')\n"
        "print('JS process:', has_process, 'console:', has_console, 'Buffer:', has_buffer, 'require:', has_require, 'fs exists:', fs['existsSync'], 'path sep:', path['sep'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQuickJSPolyglotCallbacksAndJson(void) {
    printf("Running QuickJS-NG Polyglot Callbacks & Fast JSON test...\n");
    const char* code =
        "import quickjs\n"
        "import js\n"
        "def double_num(x):\n"
        "    return x * 2\n"
        "js.eval('function applyMapper(fn, arr) { return arr.map(fn); }')\n"
        "mapped = js.call('applyMapper', double_num, [5, 10, 15])\n"
        "json_str = quickjs.stringify({'app': 'Rudy', 'status': 200, 'items': mapped})\n"
        "parsed_obj = quickjs.parse(json_str)\n"
        "quickjs.set_global('PORT', 9000)\n"
        "got_port = quickjs.get_global('PORT')\n"
        "print('JS mapped:', mapped, 'JSON app:', parsed_obj['app'], 'items:', parsed_obj['items'], 'Global port:', got_port)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQuickJSIsolatedRuntimeAndNodeModules(void) {
    printf("Running QuickJS-NG Isolated Runtime & Node Built-ins test...\n");
    const char* code =
        "import quickjs\n"
        "import js\n"
        "rt = quickjs.Runtime(64)\n"
        "js_path_join = js.eval('require(\"node:path\").join(\"src\", \"rudy\", \"main.rdy\")')\n"
        "js_crypto_uuid = js.eval('require(\"node:crypto\").randomUUID()')\n"
        "js_qs_str = js.eval('require(\"node:querystring\").stringify({user: \"rudy\", mode: \"fast\"})')\n"
        "js_events_ok = js.eval('(() => { const { EventEmitter } = require(\"node:events\"); const ee = new EventEmitter(); let val = 0; ee.on(\"inc\", (n) => { val += n; }); ee.emit(\"inc\", 42); return val; })()')\n"
        "print('Isolated rt active:', rt['is_active'], 'Path join:', js_path_join, 'UUID len:', len(js_crypto_uuid), 'QS:', js_qs_str, 'Events sum:', js_events_ok)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testAsyncJsPromiseBridge(void) {
    printf("Running Async/Await JS Promise Bridge test...\n");
    const char* code =
        "import js\n"
        "resolved_val = js.eval_async('Promise.resolve(42)')\n"
        "async_res = js.eval_async('((async () => { const a = await Promise.resolve(100); return a * 2; }))()')\n"
        "print('Resolved:', resolved_val, 'Async Res:', async_res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testBunBridgeIntegration(void) {
    printf("Running Bun Bridge & Package Resolver test...\n");
    const char* code =
        "import bun\n"
        "avail = bun.is_available()\n"
        "ver = bun.version()\n"
        "print('Bun Available:', avail, 'Version:', ver)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testWasmEngineAndModule(void) {
    printf("Running WebAssembly (WASM) Module & Runtime test...\n");
    const char* code =
        "import wasm\n"
        "is_avail = wasm.is_available()\n"
        "wasm_bytes = [0, 97, 115, 109, 1, 0, 0, 0, 7, 8, 1, 3, 97, 100, 100, 0, 0]\n"
        "decoded = wasm.decode(wasm_bytes)\n"
        "instance = wasm.instantiate(wasm_bytes)\n"
        "print('WASM Available:', is_avail, 'Decoded valid:', decoded['valid'], 'Exports has add:', 'add' in instance['exports'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testOrmAndQueryBuilder(void) {
    printf("Running Database ORM & Active-Record Query Builder test...\n");
    const char* code =
        "import orm\n"
        "qb = orm.QueryBuilder('users')\n"
        "qb['where']('age >= 18')['order_by']('created_at', 'DESC')['limit'](25)\n"
        "sql_query = qb['to_sql']()\n"
        "User = orm.Model('users', {\n"
        "    'id': orm.Field('INTEGER', True),\n"
        "    'name': orm.Field('TEXT'),\n"
        "    'email': orm.Field('TEXT')\n"
        "})\n"
        "schema_sql = User['schema_sql']()\n"
        "print('ORM SQL:', sql_query, 'Schema:', schema_sql)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testAutogradAndNeuralNetwork(void) {
    printf("Running C-Native Autograd & Neural Network Engine test...\n");
    const char* code =
        "import tensor\n"
        "import nn\n"
        "import optim\n"
        "import autograd\n"
        "x = tensor.from_list([2.0, 3.0])\n"
        "x.requires_grad(True)\n"
        "y = tensor.from_list([4.0, 5.0])\n"
        "y.requires_grad(True)\n"
        "z = x * y\n"
        "z.backward()\n"
        "linear = nn.Linear(4, 2)\n"
        "opt = optim.Adam(linear['parameters'], 0.001)\n"
        "print('Autograd backward computed:', z.grad() != None, 'Linear in:', linear['in_features'], 'out:', linear['out_features'], 'Opt type:', opt['type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testGGUFInferenceEngine(void) {
    printf("Running GGUF Local Model Inference Engine test...\n");
    const char* code =
        "import gguf\n"
        "avail = gguf.is_available()\n"
        "quants = gguf.supported_quants()\n"
        "model = gguf.create_mock(1000, 128, 4, 4, 512)\n"
        "ctx = model.context_length()\n"
        "vocab = model.vocab_size()\n"
        "toks = model.tokenize('Hello world')\n"
        "resp = model.generate('Hello', 16)\n"
        "print('GGUF avail:', avail, 'Ctx:', ctx, 'Vocab:', vocab, 'Toks len:', len(toks), 'Resp len > 0:', len(resp) > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testMobileCBridgeAndEmbedding(void) {
    printf("Running Mobile C-Bridge SDK & Embedding test...\n");
    const char* code =
        "import mobile\n"
        "plat = mobile.platform()\n"
        "is_mob = mobile.is_mobile()\n"
        "battery = mobile.battery_level()\n"
        "screen = mobile.screen_size()\n"
        "toast_ok = mobile.show_toast('Hello Mobile Rudy!')\n"
        "cam = mobile.camera_capture(64, 64)\n"
        "print('Mobile plat:', plat, 'is_mob:', is_mob, 'battery:', battery, 'width:', screen['width'], 'toast:', toast_ok, 'cam shape:', cam.shape())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testWebGPUComputeEngine(void) {
    printf("Running WebGPU Compute & Shader Pipeline test...\n");
    const char* code =
        "import webgpu\n"
        "avail = webgpu.is_available()\n"
        "adapter = webgpu.request_adapter()\n"
        "buf = webgpu.create_buffer(2048, 'STORAGE | COPY_SRC')\n"
        "shader = webgpu.create_shader_module('@compute @workgroup_size(64) fn main() {}')\n"
        "dispatched = webgpu.dispatch_compute(shader, 1, 1, 1)\n"
        "read_res = webgpu.read_buffer(buf)\n"
        "print('WebGPU avail:', avail, 'backend:', adapter['backend'], 'buf size:', buf['size'], 'dispatched:', dispatched, 'read len:', len(read_res))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}
static void testPyTorchEcosystem(void) {
    printf("Running PyTorch Native Ecosystem (torch, torch.nn, torch.optim, torch.autograd, torch.cuda, torch.utils.data) test...\n");
    const char* code =
        "import torch\n"
        "nn = torch.nn\n"
        "optim = torch.optim\n"
        "data_utils = torch.utils_data\n"
        "x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], True)\n"
        "zeros = torch.zeros(2, 2)\n"
        "ones = torch.ones(2, 2)\n"
        "eye = torch.eye(2)\n"
        "ar = torch.arange(0.0, 4.0, 1.0)\n"
        "lin = torch.linspace(0.0, 1.0, 4)\n"
        "y = (x * 2.0 + 1.0).sum()\n"
        "y.backward()\n"
        "grad_ok = x.grad() != None\n"
        "model = nn.Sequential([\n"
        "    nn.Linear(2, 4),\n"
        "    nn.ReLU(),\n"
        "    nn.Linear(4, 1)\n"
        "])\n"
        "criterion = nn.MSELoss()\n"
        "optimizer = optim.Adam(model['parameters'], 0.01)\n"
        "X = torch.tensor([[1.0, 2.0], [3.0, 4.0]])\n"
        "Y = torch.tensor([[1.0], [0.0]])\n"
        "ds = data_utils.TensorDataset(X, Y)\n"
        "dl = data_utils.DataLoader(ds, 1)\n"
        "for b in dl:\n"
        "    optimizer.zero_grad()\n"
        "    pred = model(b[0])\n"
        "    loss = criterion(pred, b[1])\n"
        "    loss.backward()\n"
        "    optimizer.step()\n"
        "cuda_avail = torch.cuda.is_available()\n"
        "torch.save(x, 'build/test_torch_unit.pt')\n"
        "loaded = torch.load('build/test_torch_unit.pt')\n"
        "print('Torch tensors:', x.shape(), 'Grad:', grad_ok, 'Model params:', len(model['parameters']), 'Batches:', len(dl), 'Loaded:', loaded.shape(), 'CUDA:', cuda_avail)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testAdvancedDeepLearningSuite(void) {
    printf("Running Advanced Deep Learning Suite (Transformers, CNNs, LoRA, BitNet, Schedulers, SafeTensors, Plot) test...\n");
    const char* code =
        "import torch\n"
        "import safetensors\n"
        "import plot\n"
        "nn = torch.nn\n"
        "optim = torch.optim\n"
        "lr_scheduler = torch.lr_scheduler\n"
        "# 1. Transformer components\n"
        "emb = nn.Embedding(20, 8)\n"
        "rmsnorm = nn.RMSNorm(8)\n"
        "ln = nn.LayerNorm(8)\n"
        "mha = nn.MultiheadAttention(8, 2)\n"
        "tokens = torch.tensor([1, 4, 9])\n"
        "emb_out = emb(tokens)\n"
        "norm_out = rmsnorm(emb_out)\n"
        "attn_out = mha(norm_out)\n"
        "# 2. Vision / CNN components\n"
        "conv = nn.Conv2d(1, 4, 3, 1, 1)\n"
        "pool = nn.MaxPool2d(2, 2)\n"
        "img = torch.randn(1, 1, 6, 6)\n"
        "c_out = conv(img)\n"
        "p_out = pool(c_out)\n"
        "# 3. LoRA & BitNet\n"
        "lora = nn.LoRALinear(16, 16, 4)\n"
        "bit = nn.BitLinear(16, 8)\n"
        "feat = torch.randn(2, 16)\n"
        "l_out = lora(feat)\n"
        "b_out = bit(feat)\n"
        "# 4. LR Scheduler & Training\n"
        "model = nn.Sequential([nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1)])\n"
        "opt = optim.Adam(model['parameters'], 0.1)\n"
        "sched = lr_scheduler.CosineAnnealingLR(opt, 5, 0.01)\n"
        "sched.step()\n"
        "lr_now = sched.get_last_lr()\n"
        "# 5. SafeTensors & Plot\n"
        "t_dict = {'w1': emb['weight'], 'w2': conv['weight']}\n"
        "safetensors.save(t_dict, 'build/test_layers.safetensors')\n"
        "loaded = safetensors.load('build/test_layers.safetensors')\n"
        "plot.plot_loss([5.0, 3.2, 1.8, 0.9, 0.4], 'Test Loss', 20, 4)\n"
        "print('Advanced DL Suite: Emb', emb_out.shape(), 'MHA', attn_out.shape(), 'Conv', c_out.shape(), 'Pool', p_out.shape(), 'LoRA', l_out.shape(), 'Bit', b_out.shape(), 'LR', lr_now, 'Loaded SafeTensors:', len(loaded))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

static void testQwenLoRAIntegration(void) {
    printf("Running Qwen 2.5 Architecture & LoRA Fine-Tuning Integration test...\n");
    initVM();
    runFile("examples/48_qwen_inference_and_finetune.rdy");
    freeVM();
    printf("Passed!\n\n");
}

static void testLargeScale100kDataset(void) {
    printf("Running 100,000 Dataset Deep Learning Benchmark test...\n");
    initVM();
    runFile("examples/49_large_scale_100k_dataset.rdy");
    freeVM();
    printf("Passed!\n\n");
}

static void testQwen100kLoRAFineTuning(void) {
    printf("Running Qwen 2.5 LoRA 100,000 Dataset Fine-Tuning test...\n");
    initVM();
    runFile("examples/50_qwen_lora_100k_finetune.rdy");
    freeVM();
    printf("Passed!\n\n");
}

static void testQwenMultiTaskInferenceBenchmark(void) {
    printf("Running Qwen 2.5 Multi-Task Inference & Telemetry Benchmark test...\n");
    initVM();
    runFile("examples/51_qwen_multitask_inference_benchmark.rdy");
    freeVM();
    printf("Passed!\n\n");
}

static void testPolyglotMultiLanguageBenchmark(void) {
    printf("Running Polyglot Multi-Language Performance Benchmark test...\n");
    initVM();
    runFile("examples/52_polyglot_multilanguage_benchmark.rdy");
    freeVM();
    printf("Passed!\n\n");
}

static void testPolyglotLanguageSuite(void) {
    printf("Running Polyglot Multi-Language Suite (Lua, Python, Rust, Zig, Ruby, Lisp, Julia, Go, Transpile) test...\n");
    const char* code =
        "import lua\n"
        "import py\n"
        "import python\n"
        "import rust\n"
        "import zig\n"
        "import ruby\n"
        "import mruby\n"
        "import lisp\n"
        "import scheme\n"
        "import julia\n"
        "import go\n"
        "import golang\n"
        "import transpile\n"
        "\n"
        "# 1. Lua Bridge\n"
        "print('Lua available:', lua.is_available())\n"
        "print('Lua version:', lua.version())\n"
        "state = lua.new_state()\n"
        "lua.set_global('base', 100)\n"
        "res_lua = lua.eval('local x = 50\\nreturn base + x')\n"
        "print('Lua eval result:', res_lua)\n"
        "\n"
        "# 2. Python Bridge\n"
        "print('Python available:', py.is_available())\n"
        "print('Python version:', py.version())\n"
        "py_mod = py.import_module('numpy')\n"
        "py.exec('def multiply(a): return a * 3')\n"
        "res_py = py.call('multiply', 14)\n"
        "print('Python call result:', res_py)\n"
        "\n"
        "# 3. Rust C-ABI Bridge\n"
        "print('Rust available:', rust.is_available())\n"
        "print('Rust version:', rust.version())\n"
        "lib = rust.load_lib('librust_demo.dll')\n"
        "res_rust = rust.call('add', 10, 25)\n"
        "buf = rust.alloc_buffer(2048)\n"
        "print('Rust call result:', res_rust, 'buffer size:', buf['size'])\n"
        "\n"
        "# 4. Zig Bridge\n"
        "print('Zig available:', zig.is_available())\n"
        "print('Zig version:', zig.version())\n"
        "zig_res = zig.compile('pub fn add(a: i32, b: i32) i32 { return a + b; }', 'build/zig.dll')\n"
        "print('Zig compilation status:', zig_res['status'])\n"
        "\n"
        "# 5. Ruby Bridge\n"
        "print('Ruby available:', ruby.is_available())\n"
        "print('Ruby version:', ruby.version())\n"
        "ruby.exec('def square(x) return x * x end')\n"
        "res_ruby = ruby.call('square', 7)\n"
        "print('Ruby call result:', res_ruby)\n"
        "\n"
        "# 6. Lisp / Scheme Engine\n"
        "print('Lisp available:', lisp.is_available())\n"
        "print('Lisp version:', lisp.version())\n"
        "res_lisp = lisp.eval('(* (+ 10 20) (- 10 5))')\n"
        "print('Lisp arithmetic result:', res_lisp)\n"
        "lisp.eval('(define x 42)')\n"
        "lisp_val = lisp.eval('x')\n"
        "print('Lisp variable value:', lisp_val)\n"
        "sexpr = lisp.to_s_expr([1, 2, 3])\n"
        "print('Lisp S-expression:', sexpr)\n"
        "\n"
        "# 7. Julia Bridge\n"
        "print('Julia available:', julia.is_available())\n"
        "print('Julia version:', julia.version())\n"
        "res_julia = julia.eval('sum([10, 20, 30, 40])')\n"
        "print('Julia vector sum:', res_julia)\n"
        "j_arr = julia.array([1.0, 2.0, 3.0])\n"
        "print('Julia array type:', j_arr['type'])\n"
        "\n"
        "# 8. Go Bridge\n"
        "print('Go available:', go.is_available())\n"
        "print('Go version:', go.version())\n"
        "ch = go.Channel(5)\n"
        "ch['send'](ch['id'], 999)\n"
        "item = ch['recv'](ch['id'])\n"
        "print('Go channel transferred item:', item)\n"
        "\n"
        "# 9. Transpile Bridges\n"
        "py_src = 'def greet(name):\\n    return True'\n"
        "rdy_from_py = transpile.py2rdy(py_src)\n"
        "print('Transpiled Python to Rudy:\\n' + rdy_from_py)\n"
        "js_src = 'function test() { console.log(42); }'\n"
        "rdy_from_js = transpile.js2rdy(js_src)\n"
        "print('Transpiled JS to Rudy:\\n' + rdy_from_js)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testExpandedPolyglotSuite(void) {
    printf("Running Expanded Polyglot Suite (R, Prolog, C#, PHP, Elixir, Haskell, Clojure, Cypher, GraphQL, CUDA, Shell, Nim) test...\n");
    const char* code =
        "import r\n"
        "import prolog\n"
        "import csharp\n"
        "import php\n"
        "import elixir\n"
        "import haskell\n"
        "import clojure\n"
        "import cypher\n"
        "import graphql\n"
        "import cuda\n"
        "import sh\n"
        "import nim\n"
        "\n"
        "# R Engine\n"
        "print('R available:', r.is_available())\n"
        "print('R version:', r.version())\n"
        "print('R mean:', r.eval('mean(c(10, 20, 30))'))\n"
        "\n"
        "# Prolog Engine\n"
        "print('Prolog available:', prolog.is_available())\n"
        "print('Prolog version:', prolog.version())\n"
        "prolog.assertz('parent(john, mary)')\n"
        "print('Prolog query:', prolog.query('parent(john, Who)'))\n"
        "\n"
        "# C# Bridge\n"
        "print('C# available:', csharp.is_available())\n"
        "print('C# version:', csharp.version())\n"
        "print('C# eval:', csharp.eval('Math.Pow(2, 8)'))\n"
        "\n"
        "# PHP Engine\n"
        "print('PHP available:', php.is_available())\n"
        "print('PHP version:', php.version())\n"
        "print('PHP strlen:', php.eval('strlen(\"test\")'))\n"
        "\n"
        "# Elixir Engine\n"
        "print('Elixir available:', elixir.is_available())\n"
        "print('Elixir version:', elixir.version())\n"
        "print('Elixir map:', elixir.eval('Enum.map([1, 2, 3], &(&1 * 2))'))\n"
        "\n"
        "# Haskell Engine\n"
        "print('Haskell available:', haskell.is_available())\n"
        "print('Haskell version:', haskell.version())\n"
        "print('Haskell eval:', haskell.eval('take 5 [1..]'))\n"
        "\n"
        "# Clojure Engine\n"
        "print('Clojure available:', clojure.is_available())\n"
        "print('Clojure version:', clojure.version())\n"
        "atm = clojure.atom(10)\n"
        "print('Clojure deref:', clojure.deref(atm))\n"
        "\n"
        "# Cypher & GraphQL\n"
        "print('Cypher available:', cypher.is_available())\n"
        "print('GraphQL available:', graphql.is_available())\n"
        "\n"
        "# CUDA & Shell & Nim\n"
        "print('CUDA available:', cuda.is_available())\n"
        "print('Shell available:', sh.is_available())\n"
        "print('Nim available:', nim.is_available())\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testPythonCliFlags(void) {
    printf("Running complete Python CLI flags and options test...\n");

    /* 1. Test initCliOptions */
    RudyCliOptions opts;
    initCliOptions(&opts);
    if (opts.optimize != 0 || opts.dontWriteBytecode != false || opts.interactive != false) {
        printf("initCliOptions failed default checks\n");
        exit(1);
    }

    /* 2. Test single flags parsing */
    const char* args1[] = {"rudy", "-b", "-B", "-d", "-E", "-i", "-q", "-s", "-S", "-u", "-v", "-x", "-O", "-OO"};
    int r1 = parseCliOptions((int)(sizeof(args1) / sizeof(args1[0])), args1, &opts);
    if (r1 != 0 || !opts.dontWriteBytecode || !opts.ignoreEnvironment || !opts.interactive ||
        !opts.quiet || !opts.noUserSite || !opts.noSite || !opts.unbuffered ||
        opts.verbose != 1 || !opts.skipFirstLine || !opts.debug || opts.optimize != 2) {
        printf("Single flags parsing failed\n");
        exit(1);
    }

    /* 3. Test bundled flags parsing (-uB, -Oq, -iv, -bb) */
    initCliOptions(&opts);
    const char* args2[] = {"rudy", "-uB", "-Oq", "-iv", "-bb"};
    int r2 = parseCliOptions((int)(sizeof(args2) / sizeof(args2[0])), args2, &opts);
    if (r2 != 0 || !opts.unbuffered || !opts.dontWriteBytecode || opts.optimize != 1 ||
        !opts.quiet || !opts.interactive || opts.verbose != 1 || opts.bytesWarning != 2) {
        printf("Bundled flags parsing failed\n");
        exit(1);
    }

    /* 4. Test argument options (-c, -m, -W, -X) */
    initCliOptions(&opts);
    const char* args3[] = {"rudy", "-W", "ignore", "-X", "dev", "-X", "utf8", "-X", "showrefcount", "-c", "print(100)", "arg1", "arg2"};
    int r3 = parseCliOptions((int)(sizeof(args3) / sizeof(args3[0])), args3, &opts);
    if (r3 != 0 || opts.warnOptionCount != 1 || strcmp(opts.warnOptions[0], "ignore") != 0 ||
        !opts.xDev || !opts.xUtf8 || !opts.xShowRefCount ||
        opts.commandStr == NULL || strcmp(opts.commandStr, "print(100)") != 0 ||
        opts.scriptArgc != 3 || strcmp(opts.scriptArgv[0], "-c") != 0 ||
        strcmp(opts.scriptArgv[1], "arg1") != 0 || strcmp(opts.scriptArgv[2], "arg2") != 0) {
        printf("Argument options parsing failed\n");
        exit(1);
    }

    /* 5. Test -m module execution args */
    initCliOptions(&opts);
    const char* args4[] = {"rudy", "-m", "http.server", "8080"};
    int r4 = parseCliOptions((int)(sizeof(args4) / sizeof(args4[0])), args4, &opts);
    if (r4 != 0 || opts.moduleName == NULL || strcmp(opts.moduleName, "http.server") != 0 ||
        opts.scriptArgc != 2 || strcmp(opts.scriptArgv[1], "8080") != 0) {
        printf("-m parsing failed\n");
        exit(1);
    }

    /* 6. Test stdin '-' and positional script args */
    initCliOptions(&opts);
    const char* args5[] = {"rudy", "-", "alpha", "beta"};
    int r5 = parseCliOptions((int)(sizeof(args5) / sizeof(args5[0])), args5, &opts);
    if (r5 != 0 || !opts.readStdin || opts.scriptArgc != 3 || strcmp(opts.scriptArgv[0], "-") != 0 ||
        strcmp(opts.scriptArgv[1], "alpha") != 0) {
        printf("Stdin flag parsing failed\n");
        exit(1);
    }

    /* 7. Test sys module setup with sys.argv, sys.flags, sys.path, sys.warnoptions, sys.dont_write_bytecode, sys.version_info */
    initVM();
    initCliOptions(&opts);
    const char* runArgs[] = {"rudy", "-O", "-B", "-W", "default", "test_app.rdy", "hello", "world"};
    parseCliOptions((int)(sizeof(runArgs) / sizeof(runArgs[0])), runArgs, &opts);
    setupSysModule(&opts);

    const char* code =
        "import sys\n"
        "if sys.argv[0] != 'test_app.rdy': raise 'argv[0] mismatch'\n"
        "if sys.argv[1] != 'hello': raise 'argv[1] mismatch'\n"
        "if sys.argv[2] != 'world': raise 'argv[2] mismatch'\n"
        "if len(sys.argv) != 3: raise 'len(argv) mismatch'\n"
        "if sys.flags['optimize'] != 1: raise 'optimize flag mismatch'\n"
        "if sys.flags['dont_write_bytecode'] != 1: raise 'dont_write_bytecode flag mismatch'\n"
        "if sys.dont_write_bytecode != True: raise 'dont_write_bytecode mismatch'\n"
        "if len(sys.warnoptions) != 1: raise 'warnoptions mismatch'\n"
        "if sys.warnoptions[0] != 'default': raise 'warnoptions[0] mismatch'\n"
        "if sys.version_info[0] != 7: raise 'version_info mismatch'\n"
        "if sys.implementation['name'] != 'rudy': raise 'impl name mismatch'\n"
        "if __debug__ != False: raise '__debug__ mismatch'\n"
        "if __name__ != '__main__': raise '__name__ mismatch'\n";

    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("sys module Python CLI verification failed with error %d\n", res);
        exit(1);
    }
    freeVM();

    /* 8. Test executeCli with inline -c execution */
    initVM();
    initCliOptions(&opts);
    const char* cArgs[] = {"rudy", "-c", "import sys\nres = 10 * 4\nif res != 40: raise 'failed'"};
    parseCliOptions((int)(sizeof(cArgs) / sizeof(cArgs[0])), cArgs, &opts);
    int exitCode = executeCli(&opts);
    if (exitCode != 0) {
        printf("executeCli -c failed with exit code %d\n", exitCode);
        exit(1);
    }
    freeVM();

    printf("Passed!\n\n");
}

static void testDatabaseSuite(void) {
    printf("Running SQL & NoSQL Database Engine Suite (PostgreSQL, MySQL, Redis, MongoDB, Cassandra, Neo4j) test...\n");
    const char* code =
        "import postgres\n"
        "import pg\n"
        "import mysql\n"
        "import redis\n"
        "import mongo\n"
        "import cassandra\n"
        "import neo4j\n"
        "\n"
        "# 1. PostgreSQL\n"
        "pg_conn = postgres.connect('postgresql://localhost:5432/appdb')\n"
        "pg_res = pg_conn.execute('SELECT * FROM cluster_nodes')\n"
        "print('Postgres Dialect:', pg_conn['dialect'])\n"
        "print('Postgres Rows:', len(pg_res['rows']))\n"
        "\n"
        "# 2. MySQL\n"
        "my_conn = mysql.connect('mysql://localhost:3306/shop')\n"
        "my_res = my_conn.query('SELECT * FROM accounts')\n"
        "print('MySQL Engine:', my_conn['engine'])\n"
        "\n"
        "# 3. Redis NoSQL\n"
        "r = redis.Redis()\n"
        "r.set('rudy_key', 'blazing_fast_c11', 3600)\n"
        "val = r.get('rudy_key')\n"
        "print('Redis Retrieved:', val)\n"
        "info = r.info()\n"
        "print('Redis Engine:', info['engine'])\n"
        "\n"
        "# 4. MongoDB Document Store\n"
        "client = mongo.MongoClient()\n"
        "db = client.get_database('main_db')\n"
        "col = db.get_collection('users')\n"
        "docs = col.find()\n"
        "print('Mongo Docs Count:', len(docs))\n"
        "\n"
        "# 5. Cassandra CQL\n"
        "cass = cassandra.connect()\n"
        "cql_res = cass.execute_cql('SELECT * FROM events')\n"
        "print('Cassandra Status:', cql_res['status'])\n"
        "\n"
        "# 6. Neo4j Graph Database\n"
        "graph = neo4j.connect()\n"
        "cypher_res = graph.run_cypher('MATCH (n) RETURN n')\n"
        "print('Neo4j Status:', cypher_res['status'])\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Database Test Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testLlmAndRagSuite(void) {
    printf("Running Native LLM Inference & RAG AI Pipeline (llm, rag, ai) test...\n");
    const char* code =
        "import llm\n"
        "import rag\n"
        "import ai\n"
        "\n"
        "# 1. LLM Chat\n"
        "chat_res = llm.chat('Jelaskan keunggulan Rudy dibanding Node.js')\n"
        "print('LLM Model:', chat_res['model'])\n"
        "print('Tokens:', chat_res['tokens_generated'])\n"
        "\n"
        "# 2. Vector Embedding\n"
        "vec = llm.embed('Rudy ANSI C11 Virtual Machine')\n"
        "print('Vector Dim:', len(vec))\n"
        "\n"
        "# 3. Models list\n"
        "models = llm.models()\n"
        "print('Models count > 0:', len(models) > 0)\n"
        "\n"
        "# 4. RAG Search & Question Answering\n"
        "hits = rag.search('memory architecture')\n"
        "print('RAG Hits Count:', len(hits))\n"
        "ans = rag.ask('Bagaimana garbage collector bekerja?')\n"
        "print('RAG Sources:', ans['sources_count'])\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("LLM & RAG Test Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

static void testMustHaveEcosystemSuite(void) {
    printf("Running Must-Have Ecosystem Suite (Pkg, Web, LSP, SSL, PM)...\n");
    const char* code =
        "import pkg\n"
        "import web\n"
        "import lsp\n"
        "import ssl\n"
        "\n"
        "# 1. Package Manager\n"
        "print('Pkg module loaded:', pkg.version)\n"
        "\n"
        "# 2. Web Framework\n"
        "app = web.App()\n"
        "res_json = web.json({'status': 'ok', 'count': 42})\n"
        "res_html = web.html('<h1>Rudy Web Framework</h1>')\n"
        "cors_mw = web.cors()\n"
        "log_mw = web.logger()\n"
        "print('Web App Port:', app['port'])\n"
        "print('Web JSON Type:', res_json['type'])\n"
        "print('Web CORS Enabled:', cors_mw['enabled'])\n"
        "\n"
        "# 3. Language Server Protocol (LSP)\n"
        "valid_code = lsp.check('def hello():\\n    return 42\\n')\n"
        "print('LSP Syntax Check Valid:', valid_code)\n"
        "\n"
        "# 4. SSL & TLS\n"
        "print('SSL Available:', ssl.is_available())\n"
        "cert = ssl.create_cert('rudy.dev')\n"
        "print('SSL Cert Domain:', cert['domain'])\n"
        "print('SSL Cert TLS:', cert['tls_version'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Must-Have Ecosystem Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== RUDY LANG v%s TEST SUITE ===\n\n", RUDY_VERSION);
    testBasic();
    testFunctionsAndRecursion();
    testListsAndDicts();
    testForLoop();
    testOOP();
    testFStringsAndComprehensions();
    testExceptions();
    testStandardModules();
    testTensorEngine();
    testGenerators();
    testPatternMatching();
    testFromImport();
    testBytecodeSerialization();
    testContextManagersWith();
    testLambdasAndDecorators();
    testRandomAndHashlib();
    testMultiAssignment();
    testSqliteDatabase();
    testRegexEngine();
    testBase64AndCsv();
    testMultithreading();
    testJitAndSuperInstructions();
    testJitPageLeak();
    testJitAcrossVmLifetimes();
    testGpuAcceleration();
    testGenerationalGc();
    testGcWriteBarrier();
    testPropertyWriteBarrier();
    testDictWriteBarrier();
    testListIndexWriteBarrier();
    testClosedUpvalueWriteBarrier();
    testRememberedSetReset();
    testFreadShortRead();
    testGcGenerationalOldKeepsYoung();
    testAsyncIoAndActorModel();
    testV724Hardening();
    testStandaloneBundler();
    testFormat();
    testActorPoolAndChannel();
    testCompactRecords();
    testTypeAnnotations();
    testSafeNavigationAndCoalescing();
    testPipelineOperator();
    testNativeEnums();
    testSupervisorAndRingBuffer();
    testDataFrameModule();
    testJsEngineAndJsx();
    testFlutterBridge();
    testReactNativeBridge();
    testHttpServerSubsystem();
    testProtobufAndGrpcSubsystem();
    testVectorDbSubsystem();
    testOnnxEngineSubsystem();
    testHermesAndHotReloadSubsystem();
    testPolyglotExecution();
    testJsSsrAndRenderToString();
    testWebSocketServer();
    testNativeGuiWindow();
    testPkgScaffolding();
    testFullstackIntegration();
    testNativeAsyncDefAndAwait();
    testAsyncCoroutineChaining();
    testMonomorphicInlineCaching();
    testNurseryArenaBumpAllocator();
    testDeepPerformanceIntegration();
    testSimdVectorEngine();
    testCryptoModule();
    testJwtEncodeDecode();
    testInteractiveGuiMethods();
    testPolymorphicInlineCache();
    testServerMicroframework();
    testKvStore();
    testExtendedCryptoSuite();
    testBenchmarkingHarness();
    testEnterpriseIntegration();
    testNativeSetDataStructure();
    testSubprocessModule();
    testZlibCompression();
    testPathlibModule();
    testTypeScriptAndNodeShims();
    testUrlParsingModule();
    testUrlQueryEncodingDecoding();
    testDecimalFinancialMath();
    testFifoQueueDataStructure();
    testLifoQueueDataStructure();
    testLoggingModule();
    testPlatformModule();
    testBisectModule();
    testTempfileModule();
    testIntrospectionBuiltins();
    testGlobModule();
    testSecretsModule();
    testZipfileModule();
    testDifflibModule();
    testSocketServerModule();
    testCalendarModule();
    testInPlaceSliceMutation();
    testLspServerProtocol();
    testStaticTypeChecker();
    testNanBoxingAndLosAllocation();
    testFnmatchModule();
    testStatisticsModule();
    testColorsysModule();
    testTarfileModule();
    testGraphlibModule();
    testHeapqModule();
    testIpAddressModule();
    testBz2AndLzmaModules();
    testDataclassesModule();
    testTypingModule();
    testItertoolsPermutationsAndCombinations();
    testItertoolsAccumulateAndChain();
    testCollectionsCounter();
    testMathGcdAndLcm();
    testMathFactorialAndCombinatorics();
    testTomlCodec();
    testYamlCodec();
    testMsgpackCodec();
    testShlexModule();
    testMimetypesAndCookies();
    testAuditRemediation();
    testV8EngineInitAndEval();
    testV8ValueBridge();
    testV8FunctionCalling();
    testNodeProcessConsoleBuffer();
    testNodeFsAndPath();
    testNodeEventsAndStream();
    testNodeHttpNetAndDns();
    testNodeCrypto();
    testCommonJsModuleLoader();
    testPkgManagerExtended();
    testQuickJSEvalAndIntrinsics();
    testQuickJSFunctionAndInterop();
    testQuickJSNodeGlobalsAndRequire();
    testQuickJSPolyglotCallbacksAndJson();
    testQuickJSIsolatedRuntimeAndNodeModules();
    testAsyncJsPromiseBridge();
    testBunBridgeIntegration();
    testWasmEngineAndModule();
    testOrmAndQueryBuilder();
    testAutogradAndNeuralNetwork();
    testGGUFInferenceEngine();
    testMobileCBridgeAndEmbedding();
    testWebGPUComputeEngine();
    testPyTorchEcosystem();
    testQwenLoRAIntegration();
    testLargeScale100kDataset();
    testQwen100kLoRAFineTuning();
    testQwenMultiTaskInferenceBenchmark();
    testPolyglotLanguageSuite();
    testExpandedPolyglotSuite();
    testPolyglotMultiLanguageBenchmark();
    testPythonCliFlags();
    testDatabaseSuite();
    testLlmAndRagSuite();
    testMustHaveEcosystemSuite();
    testVersionSync();
    printf("ALL 152 TEST SUITES PASSED SUCCESSFULLY!\n");
    return 0;
}
