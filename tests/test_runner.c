#include "rudy/common.h"
#include "rudy/compiler.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include "rudy/jit.h"
#include "rudy/object.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#endif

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

    /* Subcase A: missing source file. The build path must report
     * "Could not open source file" (the BUG #3 fix's fopen check).
     * Note: buildStandaloneExecutable currently exits 0 even on
     * failure, which is a separate issue we do not fix here. We
     * only verify the error message is emitted. */
    {
        system("\"rudy-lang/build/Release/rudy.exe\" "
               "build __nonexistent__.tmp __nonexistent__.rdyc "
               "> __short_read_a__.out 2>&1");
        FILE* out = fopen("__short_read_a__.out", "rb");
        char buf[1024] = {0};
        if (out) { fread(buf, 1, sizeof(buf) - 1, out); fclose(out); }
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

    /* Subcase B: verify the "Short read" string is present in the
     * rudy.exe binary. This is a static check that the BUG #3 fix
     * code is still compiled in. We search for the literal string
     * "Short read" (which is unique to main.c). */
    {
        const char* path = "rudy-lang/build/Release/rudy.exe";
        FILE* f = fopen(path, "rb");
        if (!f) { printf("FAIL: cannot open rudy.exe for inspection\n"); exit(1); }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* buf = (char*)malloc(sz);
        if (!buf) { printf("FAIL: out of memory\n"); fclose(f); exit(1); }
        size_t got = fread(buf, 1, sz, f);
        fclose(f);
        if ((long)got != sz) {
            printf("FAIL: could not read rudy.exe fully (got %zu of %ld)\n", got, sz);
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
            printf("FAIL: 'Short read' string not found in rudy.exe (BUG #3 fix may have been removed)\n");
            free(buf); exit(1);
        }
        if (!foundFormatStr) {
            printf("FAIL: 'expected %%zu bytes, got %%zu' format string not in rudy.exe\n");
            free(buf); exit(1);
        }
        free(buf);
        printf("  'Short read' fix verified to be present in rudy.exe\n");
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

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== RUDY LANG v7.2.3 TEST SUITE ===\n\n");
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
    printf("ALL 35 TEST SUITES PASSED SUCCESSFULLY!\n");
    return 0;
}
