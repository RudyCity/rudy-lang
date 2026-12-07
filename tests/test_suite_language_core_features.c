#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testLanguageCoreFeaturesSuite(void) {
    printf("Running Language Core Features (Dunders, Constant Folding, collections.deque) Suite...\n");

    const char* testScript =
        "# Pilar 1: Dunder Operator Overloading Protocols\n"
        "class Vector2D:\n"
        "    def __init__(self, x, y):\n"
        "        self.x = x\n"
        "        self.y = y\n"
        "    def __add__(self, other):\n"
        "        return Vector2D(self.x + other.x, self.y + other.y)\n"
        "    def __sub__(self, other):\n"
        "        return Vector2D(self.x - other.x, self.y - other.y)\n"
        "    def __mul__(self, scalar):\n"
        "        return Vector2D(self.x * scalar, self.y * scalar)\n"
        "    def __truediv__(self, scalar):\n"
        "        return Vector2D(self.x / scalar, self.y / scalar)\n"
        "    def __eq__(self, other):\n"
        "        return self.x == other.x and self.y == other.y\n"
        "    def __lt__(self, other):\n"
        "        return (self.x * self.x + self.y * self.y) < (other.x * other.x + other.y * other.y)\n"
        "    def __len__(self):\n"
        "        return 2\n"
        "    def __getitem__(self, idx):\n"
        "        if idx == 0:\n"
        "            return self.x\n"
        "        return self.y\n"
        "    def __setitem__(self, idx, val):\n"
        "        if idx == 0:\n"
        "            self.x = val\n"
        "        else:\n"
        "            self.y = val\n"
        "    def __str__(self):\n"
        "        return 'Vector2D(' + str(self.x) + ', ' + str(self.y) + ')'\n"
        "\n"
        "v1 = Vector2D(3, 4)\n"
        "v2 = Vector2D(10, 20)\n"
        "v3 = v1 + v2\n"
        "assert v3.x == 13 and v3.y == 24\n"
        "v4 = v2 - v1\n"
        "assert v4.x == 7 and v4.y == 16\n"
        "v5 = v1 * 3\n"
        "assert v5.x == 9 and v5.y == 12\n"
        "v6 = v2 / 2\n"
        "assert v6.x == 5 and v6.y == 10\n"
        "assert v1 == Vector2D(3, 4)\n"
        "assert v1 != v2\n"
        "assert v1 < v2\n"
        "assert len(v1) == 2\n"
        "assert v1[0] == 3 and v1[1] == 4\n"
        "v1[0] = 99\n"
        "assert v1[0] == 99\n"
        "assert str(v1) == 'Vector2D(99, 4)'\n"
        "\n"
        "# Pilar 2: Compile-Time Constant Folding Optimizer\n"
        "cf_arith = 100 * 20 + 5\n"
        "assert cf_arith == 2005\n"
        "cf_neg = -(-50)\n"
        "assert cf_neg == 50\n"
        "cf_not = not False\n"
        "assert cf_not == True\n"
        "cf_str = 'hello ' + 'world'\n"
        "assert cf_str == 'hello world'\n"
        "cf_cmp = 10 < 20\n"
        "assert cf_cmp == True\n"
        "\n"
        "# Pilar 3: collections.deque Module\n"
        "from collections import deque\n"
        "dq = deque([10, 20, 30])\n"
        "assert len(dq) == 3\n"
        "assert dq[0] == 10 and dq[-1] == 30\n"
        "dq.append(40)\n"
        "dq.appendleft(0)\n"
        "assert len(dq) == 5\n"
        "assert dq[0] == 0 and dq[4] == 40\n"
        "pop_r = dq.pop()\n"
        "pop_l = dq.popleft()\n"
        "assert pop_r == 40 and pop_l == 0\n"
        "assert len(dq) == 3\n"
        "\n"
        "# Bounded deque with maxlen eviction\n"
        "bq = deque(maxlen=3)\n"
        "bq.append(1)\n"
        "bq.append(2)\n"
        "bq.append(3)\n"
        "assert len(bq) == 3\n"
        "bq.append(4)\n"
        "assert len(bq) == 3 and bq[0] == 2 and bq[2] == 4\n"
        "bq.appendleft(9)\n"
        "assert len(bq) == 3 and bq[0] == 9 and bq[2] == 3\n"
        "\n"
        "# Deque rotation, reversal, counting, index, membership\n"
        "rq = deque([1, 2, 3, 4, 5])\n"
        "rq.rotate(2)\n"
        "assert rq[0] == 4 and rq[1] == 5 and rq[2] == 1\n"
        "rq.rotate(-2)\n"
        "assert rq[0] == 1 and rq[4] == 5\n"
        "rq.reverse()\n"
        "assert rq[0] == 5 and rq[4] == 1\n"
        "assert rq.count(3) == 1\n"
        "assert rq.index(3) == 2\n"
        "assert 5 in rq\n"
        "assert 99 not in rq\n"
        "\n"
        "# Deque iteration\n"
        "collected = []\n"
        "for item in deque([100, 200, 300]):\n"
        "    collected.append(item)\n"
        "assert len(collected) == 3 and collected[1] == 200\n"
        "\n"
        "# Deque extend and clear\n"
        "eq = deque([1, 2])\n"
        "eq.extend([3, 4])\n"
        "assert len(eq) == 4 and eq[3] == 4\n"
        "eq.clear()\n"
        "assert len(eq) == 0\n";

    initVM();
    InterpretResult res = interpret(testScript);
    if (res != INTERPRET_OK) {
        printf("FAIL: Language Core Features Suite failed with code %d\n", res);
        exit(1);
    }
    freeVM();

    printf("Language Core Features Suite passed successfully!\n\n");
}

/* CPython-style iterable builtins (sorted/reversed over dict/set/tuple/str/
 * bytes/generator) and the sys.stdin/stdout/stderr stream objects. */
void testIterableBuiltinsSuite(void) {
    printf("Running Iterable Builtins (sorted/reversed/sys streams) Test Suite...\n");

    const char* code =
        "import sys\n"
        "assert sorted({\"b\": 2, \"a\": 1}) == [\"a\", \"b\"]\n"
        "assert sorted({3, 1, 2}) == [1, 2, 3]\n"
        "assert sorted((3, 1, 2)) == [1, 2, 3]\n"
        "assert sorted(b\"cba\") == [97, 98, 99]\n"
        "assert sorted(\"bca\") == [\"a\", \"b\", \"c\"]\n"
        "assert sorted([3, 1, 2], reverse=True) == [3, 2, 1]\n"
        "assert sorted([\"bb\", \"a\"], key=len) == [\"a\", \"bb\"]\n"
        "assert reversed([1, 2, 3]) == [3, 2, 1]\n"
        "assert reversed((1, 2)) == [2, 1]\n"
        "assert reversed(\"ab\") == [\"b\", \"a\"]\n"
        "assert reversed(b\"ab\") == [98, 97]\n"
        "assert reversed({\"a\": 1, \"b\": 2}) == [\"b\", \"a\"]\n"
        "def gen():\n"
        "    yield 3\n"
        "    yield 1\n"
        "    yield 2\n"
        "assert sorted(gen()) == [1, 2, 3]\n"
        "assert sum(b\"AB\") == 131\n"
        "assert max(b\"AB\") == 66 and min(b\"AB\") == 65\n"
        "accent = \"h\" + chr(233) + \"llo\"\n"
        "assert accent.len() == 5 and accent.bytes_len() == 6\n"
        "seen = 0\n"
        "second = None\n"
        "for ch in accent:\n"
        "    if seen == 1:\n"
        "        second = ch\n"
        "    seen += 1\n"
        "assert seen == 5 and ord(second) == 233\n"
        "assert sys.stdout.name == \"stdout\"\n"
        "assert sys.stderr.name == \"stderr\"\n"
        "assert sys.stdin.name == \"stdin\"\n"
        "assert sys.stdout.write(\"\") == 0\n"
        "assert sys.stdout.buffer.write(b\"\") == 0\n"
        "assert sys.stderr.write(\"\") == 0\n"
        "assert sys.stderr.buffer.write(b\"\") == 0\n"
        "sys.stdout.flush()\n"
        "sys.stderr.buffer.flush()\n"
        "print(\"  [PASS] Iterable builtins & sys streams verified\")\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("FAIL: Iterable Builtins Suite failed with code %d\n", res);
        exit(1);
    }
    freeVM();

    printf("Iterable Builtins Suite passed successfully!\n\n");
}
