#include "rudy/common.h"
#include "rudy/compiler.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include "rudy/jit.h"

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
    printf("=== RUDY LANG v7.2.2 TEST SUITE ===\n\n");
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
    testGpuAcceleration();
    testGenerationalGc();
    testGcWriteBarrier();
    testAsyncIoAndActorModel();
    printf("ALL 27 TEST SUITES PASSED SUCCESSFULLY!\n");
    return 0;
}
