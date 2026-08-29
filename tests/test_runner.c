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

int main(void) {
    printf("=== RUDY LANG TEST SUITE ===\n\n");
    testBasic();
    testFunctionsAndRecursion();
    testListsAndDicts();
    testForLoop();
    printf("ALL TESTS PASSED SUCCESSFULLY!\n");
    return 0;
}
