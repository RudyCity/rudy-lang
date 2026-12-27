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

void testBasic(void) {
    printf("Running basic arithmetic and types test...\n");
    const char* code =
        "x = 10 + 20 * 2\n"
        "y = x / 2\n"
        "s = 'Halo ' + 'Dunia'\n"
        "print('x =', x, 'y =', y, 's =', s)\n"
        "def scalar_total(value, multiplier, extra):\n"
        "    value = value * multiplier + extra % multiplier\n"
        "    return value\n"
        "def concat_total(value, first, second):\n"
        "    value = value + first + second\n"
        "    return value\n"
        "assert scalar_total(24, 64, 37) == 1573\n"
        "assert scalar_total(2.5, 4, 1) == 11.0\n"
        "assert concat_total('A', 'B', 'C') == 'ABC'\n"
        "txt = 'Aé中😊Zé'\n"
        "assert txt.find('中') == 2\n"
        "assert txt.find('😊') == 3\n"
        "assert txt.find('é', 2) == 5\n"
        "assert txt.find('é', -2) == 5\n"
        "assert txt.find('中', 0, 2) == -1\n"
        "assert txt.find('中', 0, -2) == 2\n"
        "assert txt.find('', 6) == 6\n"
        "assert txt.find('', 7) == -1\n"
        "assert 'banana'.find('ana', 2, 6) == 3\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testFunctionsAndRecursion(void) {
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


void testListsAndDicts(void) {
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


void testForLoop(void) {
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


void testOOP(void) {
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


void testFStringsAndComprehensions(void) {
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


void testExceptions(void) {
    printf("Running Exceptions test...\n");
    const char* code =
        "try:\n"
        "    x = 100 / 0\n"
        "except:\n"
        "    print('Caught div by zero!')\n"
        "try:\n"
        "    y = 50 / 0\n"
        "except ZeroDivisionError as e:\n"
        "    print('Caught typed exception!')\n"
        "def helper_try_return():\n"
        "    try:\n"
        "        return 42\n"
        "    except:\n"
        "        return 0\n"
        "for i in range(128):\n"
        "    res = helper_try_return()\n"
        "    assert res == 42, 'helper_try_return returned wrong value'\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Exceptions Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testStandardModules(void) {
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


void testTensorEngine(void) {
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


void testGenerators(void) {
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
        "print('Yield 3:', next(g))\n"
        "assert next(g, 'done') == 'done'\n"
        "assert any(x == 102 for x in [101, 102, 103])\n"
        "assert not any(x > 5 for x in [1, 2])\n"
        "assert all(x > 0 for x in [1, 2, 3])\n"
        "assert not all(x < 3 for x in [1, 2, 3])\n"
        "assert sum(x*x for x in [1, 2, 3]) == 14\n"
        "assert list((x*2 for x in [1, 2, 3] if x > 1)) == [4, 6]\n"
        "assert list(a+b for a, b in [[1,2],[3,4]]) == [3, 7]\n"
        "seen = []\n"
        "def touch(x):\n"
        "    seen.append(x)\n"
        "    return x\n"
        "g2 = (touch(x) for x in [1,2,3])\n"
        "assert seen == []\n"
        "assert next(g2) == 1 and seen == [1]\n"
        "assert any(touch(x) == 2 for x in [1,2,3])\n"
        "assert seen == [1,1,2]\n"
        "def make_gen(mult):\n"
        "    return (mult*x for x in [1,2])\n"
        "assert list(make_gen(5)) == [5, 10]\n"
        "assert [(x,y) for x in [1,2] for y in [3,4]] == [(1,3),(1,4),(2,3),(2,4)]\n"
        "assert list((x,y) for x in [1,2] for y in range(x)) == [(1,0),(2,0),(2,1)]\n"
        "assert [x for x in range(8) if x > 2 if x % 2 == 0] == [4,6]\n"
        "assert sum(x*y for x in [1,2] for y in [3,4]) == 21\n"
        "assert {x+y for x in [1,2] for y in [3,4]} == {4,5,6}\n"
        "assert {x: x*2 for x in [1,2]}[2] == 4\n"
        "assert {x*10+y: x+y for x in [1,2] for y in [3,4]}[24] == 6\n"
        "assert len({(x,y): x+y for x in [1,2] for y in [3,4]}) == 4\n"
        "assert [(x,y) for x in [1,2] if x > 1 for y in [1,2] if y != x] == [(2,1)]\n"
        "assert [x for x in (y for y in [1,2,3])] == [1,2,3]\n"
        "assert sum((x for x in [1,2,3]), 10) == 16\n"
        "assert min(x for x in [4,2,3]) == 2\n"
        "assert max(x for x in [4,2,3]) == 4\n"
        "assert enumerate((x for x in [3,4]), 5) == [[5,3],[6,4]]\n"
        "assert zip((x for x in [1,2]), (y for y in [3,4])) == [[1,3],[2,4]]\n"
        "nullish = None\n"
        "nullish ?\?= 7\n"
        "nullish ?\?= 8\n"
        "assert nullish == 7\n"
        "def piped_add(x, n):\n"
        "    return x+n\n"
        "assert (3 |> piped_add(4)) == 7\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Generators Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testPatternMatching(void) {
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


void testFromImport(void) {
    printf("Running Selective & Modular Imports (import ... as ..., from ... import ...) test...\n");
    const char* code =
        "from math import pi, sqrt\n"
        "from math import sqrt as root\n"
        "import math as m\n"
        "if root(64) != 8: raise 'FAIL: root alias'\n"
        "if m.pi != pi: raise 'FAIL: math alias'\n"
        "from math import *\n"
        "if floor(3.7) != 3: raise 'FAIL: wildcard import'\n"
        "print('Imported PI:', pi, 'root:', root(64))\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("From Import Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();

    FILE* f = fopen("test_dummy_mod.rdy", "w");
    if (f != NULL) {
        fputs("mod_var = 42\n"
              "def add(a, b):\n"
              "    return a + b\n"
              "def get_var():\n"
              "    return mod_var\n", f);
        fclose(f);

        initVM();
        const char* modCode =
            "import test_dummy_mod as tdm\n"
            "from test_dummy_mod import add, get_var as gv\n"
            "if tdm.mod_var != 42: raise 'FAIL: tdm.mod_var'\n"
            "if add(10, 20) != 30: raise 'FAIL: add()'\n"
            "if gv() != 42: raise 'FAIL: gv()'\n"
            "mod_var = 999\n"
            "if gv() != 42: raise 'FAIL: isolation'\n";
        InterpretResult mres = interpret(modCode);
        remove("test_dummy_mod.rdy");
        if (mres != INTERPRET_OK) {
            printf("Modular file import test failed with error code %d\n", mres);
            exit(1);
        }
        freeVM();
    }
    printf("Passed!\n\n");
}


void testBytecodeSerialization(void) {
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


void testContextManagersWith(void) {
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


void testLambdasAndDecorators(void) {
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


void testRandomAndHashlib(void) {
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


void testMultiAssignment(void) {
    printf("Running Multi-Assignment & Unpacking test...\n");
    const char* code =
        "a, b = 10, 20\n"
        "assert a == 10 and b == 20\n"
        "a, b = b, a\n"
        "assert a == 20 and b == 10\n"
        "x, y, z = [1, 2, 3]\n"
        "assert x == 1 and y == 2 and z == 3\n"
        "(t1, t2) = (100, 200)\n"
        "assert t1 == 100 and t2 == 200\n"
        "[l1, l2] = [300, 400]\n"
        "assert l1 == 300 and l2 == 400\n"
        "(m1, m2) = [500, 600]\n"
        "[m3, m4] = (700, 800)\n"
        "assert m1 == 500 and m2 == 600 and m3 == 700 and m4 == 800\n"
        "u1, = [42]\n"
        "(u2,) = (43,)\n"
        "[u3] = [44]\n"
        "assert u1 == 42 and u2 == 43 and u3 == 44\n"
        "def fn_return_pair(): return 11, 22\n"
        "(r1, r2) = fn_return_pair()\n"
        "assert r1 == 11 and r2 == 22\n"
        "def fn_locals():\n"
        "    lx, ly = 5, 10\n"
        "    (lp, lq) = (15, 20)\n"
        "    [lm, ln] = [25, 30]\n"
        "    assert lx == 5 and ly == 10\n"
        "    assert lp == 15 and lq == 20\n"
        "    assert lm == 25 and ln == 30\n"
        "    return lx + lp + lm\n"
        "assert fn_locals() == 45\n"
        "n1, (n2, n3) = [1, [2, 3]]\n"
        "assert n1 == 1 and n2 == 2 and n3 == 3\n"
        "((o1, o2), (o3, o4)) = [[1, 2], [3, 4]]\n"
        "assert o1 == 1 and o2 == 2 and o3 == 3 and o4 == 4\n"
        "pairs = [[1, 2], [3, 4]]\n"
        "assert [p + q for p, q in pairs] == [3, 7]\n"
        "assert [p * q for (p, q) in pairs] == [2, 12]\n"
        "assert [q - p for [p, q] in pairs] == [1, 1]\n"
        "assert {k: v for (k, v) in pairs}[1] == 2\n"
        "sum_b = 0\n"
        "for [bu, bv] in pairs:\n"
        "    sum_b = sum_b + bu + bv\n"
        "assert sum_b == 10\n"
        "s1, s2, s3 = 'xyz'\n"
        "assert s1 == 'x' and s2 == 'y' and s3 == 'z'\n"
        "pk = 10, 20\n"
        "assert pk == [10, 20]\n"
        "first, *rest = [1, 2, 3, 4]\n"
        "assert first == 1 and rest == [2, 3, 4]\n"
        "*head, tail = [10, 20, 30]\n"
        "assert head == [10, 20] and tail == 30\n"
        "start, *mid, finish = [100, 200, 300, 400]\n"
        "assert start == 100 and mid == [200, 300] and finish == 400\n"
        "one, *empty_rest = [99]\n"
        "assert one == 99 and empty_rest == []\n"
        "[b1, *b_rest] = [1, 2, 3]\n"
        "assert b1 == 1 and b_rest == [2, 3]\n"
        "(p1, *p_rest) = (5, 6, 7)\n"
        "assert p1 == 5 and p_rest == [6, 7]\n"
        "c_first, *c_rest = 'hello'\n"
        "assert c_first == 'h' and c_rest == ['e', 'l', 'l', 'o']\n"
        "comp_star = [t for h, *t in [[1, 2, 3], [4, 5, 6]]]\n"
        "assert comp_star == [[2, 3], [5, 6]]\n"
        "for_star_sum = 0\n"
        "for lead, *trail in [[1, 2, 3], [4, 5, 6]]:\n"
        "    for_star_sum = for_star_sum + lead + len(trail)\n"
        "assert for_star_sum == 9\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Multi-Assignment Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testSqliteDatabase(void) {
    printf("Running Embedded SQLite3 Database test...\n");
    const char* code =
        "import sqlite3\n"
        "db = sqlite3.connect(':memory:')\n"
        "db.execute('CREATE TABLE users (id, name)')\n"
        "db.execute(\"INSERT INTO users (id, name) VALUES (1, 'Rudy')\")\n"
        "rows = db.query('SELECT * FROM users')\n"
        "print('SQLite query rows:', rows)\n"
        "db.close()\n"
        /* Native-engine coverage: bound parameters, UPDATE and typed columns.
         * Skipped when the host has no loadable SQLite library, in which case
         * the in-memory subset (literal SQL only) is the active engine. */
        "assert sqlite3.engine() in ('native', 'simulation')\n"
        "db2 = sqlite3.connect(':memory:')\n"
        "db2.execute('CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, score REAL)')\n"
        "if sqlite3.engine() == 'native':\n"
        "    db2.execute('INSERT INTO t (name, score) VALUES (?, ?)', ['alice', 9.5])\n"
        "    db2.execute('INSERT INTO t (name, score) VALUES (?, ?)', ['bob', 7.25])\n"
        "    assert len(db2.query('SELECT * FROM t')) == 2\n"
        "    db2.execute('UPDATE t SET name = ? WHERE id = ?', ['carol', 1])\n"
        "    row = db2.query('SELECT name, score FROM t WHERE id = ?', [1])[0]\n"
        "    assert row['name'] == 'carol'\n"
        "    assert row['score'] == 9.5\n"
        "    assert db2.execute('DELETE FROM t WHERE name = ?', ['bob']) == 1\n"
        "    assert len(db2.query('SELECT * FROM t')) == 1\n"
        "db2.close()\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("SQLite Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testRegexEngine(void) {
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


void testBase64AndCsv(void) {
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


void testMultithreading(void) {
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


void testJitAndSuperInstructions(void) {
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

void testJitPageLeak(void) {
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


void testGpuAcceleration(void) {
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


void testGenerationalGc(void) {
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

void testIsNotAndNotIn(void) {
    printf("Running 'is not' and 'not in' operators test...\n");
    const char* code =
        "ssm = 'SSM'\n"
        "typ = '?'\n"
        "if ssm is not None:\n"
        "    typ = 'SSM'\n"
        "if typ != 'SSM': raise 'FAIL: ssm is not None did not evaluate to true'\n"
        "\n"
        "ssm2 = None\n"
        "typ2 = '?'\n"
        "if ssm2 is not None:\n"
        "    typ2 = 'NOT_NONE'\n"
        "else:\n"
        "    typ2 = 'IS_NONE'\n"
        "if typ2 != 'IS_NONE': raise 'FAIL: None is not None evaluated to true'\n"
        "\n"
        "if not (10 is not 20): raise 'FAIL: 10 is not 20'\n"
        "if 10 is not 10: raise 'FAIL: 10 is not 10'\n"
        "if not (None is None): raise 'FAIL: None is None'\n"
        "if None is not None: raise 'FAIL: None is not None'\n"
        "if not ('abc' is 'abc'): raise 'FAIL: abc is abc'\n"
        "if not ('abc' is not 'xyz'): raise 'FAIL: abc is not xyz'\n"
        "\n"
        "items = [1, 2, 3]\n"
        "if not (4 not in items): raise 'FAIL: 4 not in items'\n"
        "if 2 not in items: raise 'FAIL: 2 not in items'\n"
        "if not (2 in items): raise 'FAIL: 2 in items'\n"
        "if 5 in items: raise 'FAIL: 5 in items'\n"
        "\n"
        "found = True\n"
        "if 99 not in items:\n"
        "    found = False\n"
        "if found != False: raise 'FAIL: 99 not in items branch'\n"
        "\n"
        "if not (5 not in items): raise 'FAIL: not (5 not in items)'\n"
        "if not (not 1 == 2): raise 'FAIL: not 1 == 2'\n"
        "print('is not and not in operators verified successfully!')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("testIsNotAndNotIn failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testPythonPortingBugFixes(void) {
    printf("Running Python Porting Bug Fixes test (f-string {{ }}, os.makedirs exist_ok, open encoding)...\n");
    const char* code =
        "import os\n"
        "# 1. f-string {{ }} escaping\n"
        "s1 = f'{{ hello }}'\n"
        "if s1 != '{ hello }': raise 'FAIL: fstring {{ }}'\n"
        "s2 = f'val = {{ {10 + 20} }}'\n"
        "if s2 != 'val = { 30 }': raise 'FAIL: fstring mixed {{ }} and expr'\n"
        "s3 = f'{{{{ double }}}}'\n"
        "if s3 != '{{ double }}': raise 'FAIL: fstring {{{{ }}}}'\n"
        "\n"
        "# 2. os.makedirs exist_ok=True\n"
        "p = 'build/test_porting_dirs/nested/sub'\n"
        "os.makedirs(p, exist_ok=True)\n"
        "os.makedirs(p, exist_ok=True)\n"
        "if not os.exists(p): raise 'FAIL: makedirs path does not exist'\n"
        "\n"
        "# 3. open with mode and encoding kwargs\n"
        "fpath = 'build/test_porting_file.txt'\n"
        "with open(fpath, 'w', encoding='utf-8') as f:\n"
        "    f.write('porting test utf-8\\n')\n"
        "with open(fpath, encoding='utf-8') as f:\n"
        "    content = f.read().strip()\n"
        "if content != 'porting test utf-8': raise 'FAIL: open read content mismatch'\n"
        "print('Python porting bug fixes verified successfully!')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("testPythonPortingBugFixes failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testChainedComparisons(void) {
    printf("Running Chained Comparisons test (0 <= tok < len, a < b < c, short-circuit)...\n");
    const char* code =
        "# 1. Basic 3-operand chained comparisons\n"
        "out = [1, 2, 3, 4, 5]\n"
        "tok = 2\n"
        "if not (0 <= tok < len(out)): raise 'FAIL: 0 <= 2 < 5'\n"
        "tok = 0\n"
        "if not (0 <= tok < len(out)): raise 'FAIL: 0 <= 0 < 5'\n"
        "tok = 4\n"
        "if not (0 <= tok < len(out)): raise 'FAIL: 0 <= 4 < 5'\n"
        "tok = 5\n"
        "if (0 <= tok < len(out)): raise 'FAIL: 0 <= 5 < 5'\n"
        "tok = -1\n"
        "if (0 <= tok < len(out)): raise 'FAIL: 0 <= -1 < 5'\n"
        "\n"
        "# 2. Equality chaining\n"
        "x = 100\n"
        "y = 100\n"
        "z = 100\n"
        "if not (x == y == z): raise 'FAIL: x == y == z'\n"
        "if (x == y == 99): raise 'FAIL: x == y == 99'\n"
        "\n"
        "# 3. Multi-chain (4 and 5 operands)\n"
        "if not (1 < 2 < 3 < 4 < 5): raise 'FAIL: 1 < 2 < 3 < 4 < 5'\n"
        "if (1 < 2 < 10 < 4 < 5): raise 'FAIL: 1 < 2 < 10 < 4 < 5'\n"
        "\n"
        "# 4. Short-circuiting evaluation\n"
        "side_effect_count = 0\n"
        "def side_effect():\n"
        "    global side_effect_count\n"
        "    side_effect_count = side_effect_count + 1\n"
        "    return 10\n"
        "res_sc = (5 < 2 < side_effect())\n"
        "if res_sc != False: raise 'FAIL: short circuit boolean result'\n"
        "if side_effect_count != 0: raise 'FAIL: short circuit RHS side effect ran'\n"
        "\n"
        "# 5. Single evaluation of middle expression\n"
        "mid_eval_count = 0\n"
        "def get_mid():\n"
        "    global mid_eval_count\n"
        "    mid_eval_count = mid_eval_count + 1\n"
        "    return 5\n"
        "res_mid = (1 < get_mid() < 10)\n"
        "if res_mid != True: raise 'FAIL: middle eval result'\n"
        "if mid_eval_count != 1: raise 'FAIL: middle evaluated multiple times'\n"
        "\n"
        "# 6. Membership and identity chaining\n"
        "if not (1 < 2 in [2, 3]): raise 'FAIL: 1 < 2 in [2, 3]'\n"
        "if (1 < 2 in [3, 4]): raise 'FAIL: 1 < 2 in [3, 4]'\n"
        "\n"
        "# 7. Scope isolation (kwargs and nested functions do not shadow module globals)\n"
        "global_mod_cfg = {'env': 'prod'}\n"
        "global_mod_log = 'MAIN_LOG'\n"
        "def helper_kw(global_mod_cfg=None):\n"
        "    return global_mod_cfg\n"
        "def test_scope_isolation():\n"
        "    def inner_nested():\n"
        "        global_mod_log = 'INNER'\n"
        "        return global_mod_log\n"
        "    res_kw = helper_kw(global_mod_cfg=global_mod_cfg)\n"
        "    if global_mod_cfg is None or global_mod_cfg.get('env') != 'prod': raise 'FAIL: kwarg shadowed global cfg'\n"
        "    if global_mod_log != 'MAIN_LOG': raise 'FAIL: nested def shadowed global log'\n"
        "test_scope_isolation()\n"
        "print('Chained comparisons and scope isolation verified successfully!')\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("testChainedComparisons failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}
