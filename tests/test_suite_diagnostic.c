#include "test_suites.h"
#include "rudy/core/diagnostic.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s) at %s:%d\n", (msg), #cond, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testAiErrorDiagnosticsSuite(void) {
    printf("Running AI-Enriched Error Messages & Diagnostics Test Suite...\n");
    initVM();

    /* 1. Levenshtein Distance & Fuzzy Matcher */
    int d0 = diagnosticLevenshtein("hello", "hello");
    TEST_ASSERT(d0 == 0, "identical strings have distance 0");

    int d1 = diagnosticLevenshtein("kitten", "sitting");
    TEST_ASSERT(d1 == 3, "kitten vs sitting has distance 3");

    int d2 = diagnosticLevenshtein("count", "coutn");
    TEST_ASSERT(d2 <= 2, "count vs coutn distance <= 2");

    int d3 = diagnosticLevenshtein("multiplier", "multipeir");
    TEST_ASSERT(d3 <= 2, "multiplier vs multipeir distance <= 2");

    int d4 = diagnosticLevenshtein("", "");
    TEST_ASSERT(d4 == 0, "empty vs empty has distance 0");

    int d5 = diagnosticLevenshtein("a", "");
    TEST_ASSERT(d5 == 1, "a vs empty has distance 1");

    int d6 = diagnosticLevenshtein("", "abc");
    TEST_ASSERT(d6 == 3, "empty vs abc has distance 3");

    /* 2. Candidate Best Matcher */
    const char* candidates[] = {"append", "extend", "insert", "remove", "pop", "clear"};
    const char* match1 = diagnosticFindBestMatch("apend", candidates, 6, 2);
    TEST_ASSERT(match1 != NULL && strcmp(match1, "append") == 0, "apend matches append");

    const char* match2 = diagnosticFindBestMatch("remov", candidates, 6, 2);
    TEST_ASSERT(match2 != NULL && strcmp(match2, "remove") == 0, "remov matches remove");

    const char* noMatch = diagnosticFindBestMatch("completely_different", candidates, 6, 2);
    TEST_ASSERT(noMatch == NULL, "completely_different yields no candidate");

    /* 3. Error Classification & Taxonomy */
    TEST_ASSERT(diagnosticClassify("Expected ':' after if condition") == DIAG_CAT_SYNTAX, "syntax classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_SYNTAX), "E0001") == 0, "syntax code E0001");
    TEST_ASSERT(strcmp(diagnosticCategoryName(DIAG_CAT_SYNTAX), "SyntaxError") == 0, "syntax name SyntaxError");

    TEST_ASSERT(diagnosticClassify("Undefined variable 'foo'") == DIAG_CAT_NAME, "name classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_NAME), "E0101") == 0, "name code E0101");
    TEST_ASSERT(strcmp(diagnosticCategoryName(DIAG_CAT_NAME), "NameError") == 0, "name NameError");

    TEST_ASSERT(diagnosticClassify("Undefined property 'bar'") == DIAG_CAT_ATTRIBUTE, "attribute classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_ATTRIBUTE), "E0102") == 0, "attribute code E0102");
    TEST_ASSERT(strcmp(diagnosticCategoryName(DIAG_CAT_ATTRIBUTE), "AttributeError") == 0, "attribute AttributeError");

    TEST_ASSERT(diagnosticClassify("Unsupported operand type(s) for +") == DIAG_CAT_TYPE, "type classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_TYPE), "E0201") == 0, "type code E0201");

    TEST_ASSERT(diagnosticClassify("len() takes exactly 1 argument") == DIAG_CAT_ARGUMENT, "argument classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_ARGUMENT), "E0301") == 0, "argument code E0301");

    TEST_ASSERT(diagnosticClassify("List index out of range") == DIAG_CAT_INDEX, "index classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_INDEX), "E0401") == 0, "index code E0401");

    TEST_ASSERT(diagnosticClassify("KeyError: 'missing_key'") == DIAG_CAT_KEY, "key classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_KEY), "E0402") == 0, "key code E0402");

    TEST_ASSERT(diagnosticClassify("ZeroDivisionError: division by zero") == DIAG_CAT_ZERO_DIVISION, "zero division classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_ZERO_DIVISION), "E0501") == 0, "zero division code E0501");

    TEST_ASSERT(diagnosticClassify("Cannot convert object to int") == DIAG_CAT_VALUE, "value classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_VALUE), "E0601") == 0, "value code E0601");

    TEST_ASSERT(diagnosticClassify("Could not open module 'foo'") == DIAG_CAT_IMPORT, "import classification");
    TEST_ASSERT(strcmp(diagnosticCategoryCode(DIAG_CAT_IMPORT), "E0701") == 0, "import code E0701");

    /* 4. Format Setting */
    TEST_ASSERT(diagnosticSetFormatByName("rich") == true, "format rich ok");
    TEST_ASSERT(diagnosticGetFormat() == DIAG_FORMAT_RICH, "format rich matches");

    TEST_ASSERT(diagnosticSetFormatByName("ai") == true, "format ai ok");
    TEST_ASSERT(diagnosticGetFormat() == DIAG_FORMAT_AI, "format ai matches");

    TEST_ASSERT(diagnosticSetFormatByName("json") == true, "format json ok");
    TEST_ASSERT(diagnosticGetFormat() == DIAG_FORMAT_JSON, "format json matches");

    TEST_ASSERT(diagnosticSetFormatByName("plain") == true, "format plain ok");
    TEST_ASSERT(diagnosticGetFormat() == DIAG_FORMAT_PLAIN, "format plain matches");

    TEST_ASSERT(diagnosticSetFormatByName("invalid_mode") == false, "invalid format rejected");

    /* Reset to rich format */
    diagnosticSetFormat(DIAG_FORMAT_RICH);

    /* 5. Interpreter Execution with Diagnostics */
    diagnosticSetCurrentFile("<test_diagnostic>");
    InterpretResult resCompile = interpret("def unclosed_func(a, b\n    pass\n");
    TEST_ASSERT(resCompile == INTERPRET_COMPILE_ERROR, "compile error detected");

    InterpretResult resRuntime = interpret("valid_num = 42\nres = valid_num + 8\n");
    TEST_ASSERT(resRuntime == INTERPRET_OK, "valid code interprets OK");

    /* Malformed comprehensions with no element expression must report a
     * clean compile error, never a wrapped-around allocation (fuzzer find). */
    InterpretResult resBadListComp = interpret("x = [  for i in range(3)]\n");
    TEST_ASSERT(resBadListComp == INTERPRET_COMPILE_ERROR, "empty list comprehension element reports a compile error");
    InterpretResult resBadSetComp = interpret("x = {  for i in range(3)}\n");
    TEST_ASSERT(resBadSetComp == INTERPRET_COMPILE_ERROR, "empty set comprehension element reports a compile error");

    /* M0 P0 regression: top-level yield must produce compile error, not crash */
    InterpretResult resBadYield = interpret("yield 1\n");
    TEST_ASSERT(resBadYield == INTERPRET_COMPILE_ERROR, "top-level yield outside function reports compile error");

    /* M0 P0 regression: parameter ordering enforcement */
    InterpretResult resBadParamOrder = interpret("def f(a=1, b):\n    pass\n");
    TEST_ASSERT(resBadParamOrder == INTERPRET_COMPILE_ERROR, "non-default parameter following default parameter reports compile error");

    InterpretResult resBadParamOrderSlash = interpret("def f(a=1, /, b):\n    pass\n");
    TEST_ASSERT(resBadParamOrderSlash == INTERPRET_COMPILE_ERROR, "non-default parameter following default with pos-only reports compile error");

    InterpretResult resBadKwargsOrder = interpret("def f(**kwargs, a):\n    pass\n");
    TEST_ASSERT(resBadKwargsOrder == INTERPRET_COMPILE_ERROR, "parameters following var-keyword parameter report compile error");

    InterpretResult resGoodParamOrder = interpret("def f(a, b=1, *, c, d=2):\n    return a + b + c + d\n");
    TEST_ASSERT(resGoodParamOrder == INTERPRET_OK, "valid parameter ordering compiles and runs OK");

    /* Call-site argument ordering tests */
    InterpretResult resBadArgOrder = interpret("def f(a, b):\n    pass\nf(a=1, 2)\n");
    TEST_ASSERT(resBadArgOrder == INTERPRET_COMPILE_ERROR, "positional arg following kwarg reports compile error");

    InterpretResult resBadArgUnpack = interpret("def f(a, b):\n    pass\nf(**{'a': 1}, 2)\n");
    TEST_ASSERT(resBadArgUnpack == INTERPRET_COMPILE_ERROR, "positional arg following kwarg unpack reports compile error");

    InterpretResult resBadArgStarKwarg = interpret("def f(a, b, c):\n    pass\nf(a=1, *[2], 3)\n");
    TEST_ASSERT(resBadArgStarKwarg == INTERPRET_COMPILE_ERROR, "positional arg following kwarg and star reports compile error");

    InterpretResult resGoodCallKwarg = interpret("def f(a, b=2):\n    return a + b\nf(1, b=3)\n");
    TEST_ASSERT(resGoodCallKwarg == INTERPRET_OK, "valid call with kwargs compiles and runs OK");

    InterpretResult resGoodCallStarred = interpret("def f(a, b, c):\n    return a + b + c\nf(1, *[2, 3])\n");
    TEST_ASSERT(resGoodCallStarred == INTERPRET_OK, "valid call with starred unpack compiles and runs OK");

    /* Statement boundary loop control tests */
    InterpretResult resBadBreak = interpret("break\n");
    TEST_ASSERT(resBadBreak == INTERPRET_COMPILE_ERROR, "break outside loop reports compile error");

    InterpretResult resBadContinue = interpret("continue\n");
    TEST_ASSERT(resBadContinue == INTERPRET_COMPILE_ERROR, "continue outside loop reports compile error");

    InterpretResult resBadReturn = interpret("return 42\n");
    TEST_ASSERT(resBadReturn == INTERPRET_COMPILE_ERROR, "return outside function reports compile error");

    /* Strict Python dialect vs Rudy dialect tests */
    compilerSetStrictPython(true);
    TEST_ASSERT(interpret("print(None ?? 7)\n") == INTERPRET_COMPILE_ERROR, "?? rejected in strict Python mode");
    TEST_ASSERT(interpret("print(3 |> int)\n") == INTERPRET_COMPILE_ERROR, "|> rejected in strict Python mode");
    TEST_ASSERT(interpret("x = None\nx ?\?= 5\n") == INTERPRET_COMPILE_ERROR, "?\?= rejected in strict Python mode");
    TEST_ASSERT(interpret("x = None\nprint(x?.y)\n") == INTERPRET_COMPILE_ERROR, "?. rejected in strict Python mode");
    TEST_ASSERT(interpret("f = x => x * 2\n") == INTERPRET_COMPILE_ERROR, "=> rejected in strict Python mode");

    compilerSetStrictPython(false);
    TEST_ASSERT(interpret("print(None ?? 7)\n") == INTERPRET_OK, "?? allowed in Rudy mode");
    TEST_ASSERT(interpret("print(3 |> int)\n") == INTERPRET_OK, "|> allowed in Rudy mode");
    TEST_ASSERT(interpret("x = None\nx ?\?= 5\n") == INTERPRET_OK, "?\?= allowed in Rudy mode");
    TEST_ASSERT(interpret("x = None\nprint(x?.y)\n") == INTERPRET_OK, "?. allowed in Rudy mode");
    TEST_ASSERT(interpret("f = x => x * 2\n") == INTERPRET_OK, "=> allowed in Rudy mode");

    /* Inline code must attribute errors to <script>, not to whatever file ran
     * before it: runFile() leaves the diagnostic file set, and bare interpret()
     * calls (tests, REPL blocks, synthetic runners) previously inherited that
     * stale name in their error reports (misattribution found on CI macOS). */
    diagnosticSetCurrentFile("examples/stale_attribution.rdy");
    InterpretResult resInlineErr = interpret("undefined_stale_var\n");
    TEST_ASSERT(resInlineErr == INTERPRET_RUNTIME_ERROR, "inline runtime error detected");
    TEST_ASSERT(strcmp(diagnosticGetCurrentFile(), "<script>") == 0,
                "inline code attributes errors to <script>, not the stale file");

    /* File-backed code keeps its caller-staged attribution. */
    diagnosticSetCurrentFile("examples/real_file.rdy");
    diagnosticSetCurrentSource("print(1)\n");
    InterpretResult resFileOk = interpret("print(1)\n");
    TEST_ASSERT(resFileOk == INTERPRET_OK, "file-backed code interprets OK");
    TEST_ASSERT(strcmp(diagnosticGetCurrentFile(), "examples/real_file.rdy") == 0,
                "staged file attribution is preserved");
    diagnosticSetCurrentSource(NULL);

    /* Test JSON diagnostic generation mode */
    diagnosticSetFormat(DIAG_FORMAT_JSON);
    diagnosticReportCompileError("<test_json>", 5, 10, "dummy", 5, "Expected ':'");
    diagnosticSetFormat(DIAG_FORMAT_RICH);

    printf("All AI-Enriched Diagnostics assertions passed successfully!\n");
}
