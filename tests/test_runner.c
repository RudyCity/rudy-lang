#include "rudy/common.h"
#include "rudy/vm.h"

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
        "print('User dict:', user, 'keys:', user.keys())\n";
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
        "ver = 2\n"
        "msg = f'Language: {name} v{ver}.0'\n"
        "print(msg)\n"
        "nums = [1, 2, 3, 4]\n"
        "squares = [x * x for x in nums]\n"
        "print('Squares:', squares)\n";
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
        "    print('Caught div by zero!')\n";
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

int main(void) {
    printf("=== RUDY LANG TEST SUITE ===\n\n");
    testBasic();
    testFunctionsAndRecursion();
    testListsAndDicts();
    testForLoop();
    testOOP();
    testFStringsAndComprehensions();
    testExceptions();
    testStandardModules();
    testTensorEngine();
    printf("ALL TESTS PASSED SUCCESSFULLY!\n");
    return 0;
}
