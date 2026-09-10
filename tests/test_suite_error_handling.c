#include "test_suites.h"
#include "rudy/core/exceptions.h"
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

static InterpretResult runScript(const char* source) {
    return interpret(source);
}

void testModernErrorHandlingSuite(void) {
    printf("Running Modern Error Handling Test Suite...\n");
    initVM();

    // 1. Standard Exception Classes & Subclassing
    const char* script1 =
        "class AppError(Exception):\n"
        "    pass\n"
        "e = AppError('custom application error')\n"
        "assert isinstance(e, AppError)\n"
        "assert isinstance(e, Exception)\n"
        "assert isinstance(e, BaseException)\n"
        "assert e.message == 'custom application error'\n"
        "assert e.args == ['custom application error']\n";
    TEST_ASSERT(runScript(script1) == INTERPRET_OK, "Exception subclassing and instance fields");

    // 2. PEP 678 Exception Notes (add_note & __notes__)
    const char* script2 =
        "e = ValueError('invalid value')\n"
        "assert e.__notes__ == []\n"
        "e.add_note('note 1: checked configuration')\n"
        "e.add_note('note 2: port is out of range')\n"
        "assert len(e.__notes__) == 2\n"
        "assert e.__notes__[0] == 'note 1: checked configuration'\n";
    TEST_ASSERT(runScript(script2) == INTERPRET_OK, "PEP 678 add_note and __notes__");

    // 3. Multi-Clause try-except-else-finally
    const char* script3 =
        "def evaluate_flow(mode):\n"
        "    log = []\n"
        "    try:\n"
        "        if mode == 1:\n"
        "            raise ValueError('val_err')\n"
        "        elif mode == 2:\n"
        "            raise TypeError('type_err')\n"
        "        elif mode == 3:\n"
        "            raise KeyError('key_err')\n"
        "        else:\n"
        "            log.append('normal')\n"
        "    except ValueError as e:\n"
        "        log.append('caught_val:' + str(e))\n"
        "    except (TypeError, KeyError) as e:\n"
        "        log.append('caught_pair:' + str(e))\n"
        "    else:\n"
        "        log.append('in_else')\n"
        "    finally:\n"
        "        log.append('in_finally')\n"
        "    return log\n"
        "assert evaluate_flow(1) == ['caught_val:val_err', 'in_finally']\n"
        "assert evaluate_flow(2) == ['caught_pair:type_err', 'in_finally']\n"
        "assert evaluate_flow(3) == ['caught_pair:key_err', 'in_finally']\n"
        "assert evaluate_flow(4) == ['normal', 'in_else', 'in_finally']\n";
    TEST_ASSERT(runScript(script3) == INTERPRET_OK, "Multi-clause try-except-else-finally execution");

    // 4. Guaranteed Finally Execution on Unhandled Exception
    const char* script4 =
        "finally_hit = False\n"
        "caught_outer = False\n"
        "try:\n"
        "    try:\n"
        "        raise RuntimeError('deep error')\n"
        "    except ValueError:\n"
        "        pass\n"
        "    finally:\n"
        "        finally_hit = True\n"
        "except RuntimeError:\n"
        "    caught_outer = True\n"
        "assert finally_hit == True\n"
        "assert caught_outer == True\n";
    TEST_ASSERT(runScript(script4) == INTERPRET_OK, "Guaranteed finally on unhandled exception");

    // 5. Bare raise (Re-raising Active Exception)
    const char* script5 =
        "caught_reraise = None\n"
        "try:\n"
        "    try:\n"
        "        raise ValueError('reraise_me')\n"
        "    except ValueError:\n"
        "        raise\n"
        "except ValueError as e:\n"
        "    caught_reraise = str(e)\n"
        "assert caught_reraise == 'reraise_me'\n";
    TEST_ASSERT(runScript(script5) == INTERPRET_OK, "Bare raise reraises active exception");

    // 6. sys.exc_info()
    const char* script6 =
        "import sys\n"
        "assert sys.exc_info() == [None, None, None]\n"
        "exc_type_name = None\n"
        "try:\n"
        "    raise IndexError('out of bounds')\n"
        "except IndexError:\n"
        "    info = sys.exc_info()\n"
        "    exc_type_name = info[0].__name__\n"
        "    assert str(info[1]) == 'out of bounds'\n"
        "assert exc_type_name == 'IndexError'\n"
        "assert sys.exc_info() == [None, None, None]\n";
    TEST_ASSERT(runScript(script6) == INTERPRET_OK, "sys.exc_info() lifecycle");

    // 7. traceback Module (format_exc & format_stack)
    const char* script7 =
        "import traceback\n"
        "formatted = None\n"
        "try:\n"
        "    raise ValueError('traceback test')\n"
        "except ValueError:\n"
        "    formatted = traceback.format_exc()\n"
        "assert formatted != None\n"
        "assert 'Traceback (most recent call last):' in formatted\n"
        "assert 'traceback test' in formatted\n"
        "stack = traceback.format_stack()\n"
        "assert isinstance(stack, list)\n";
    TEST_ASSERT(runScript(script7) == INTERPRET_OK, "traceback module format_exc and format_stack");

    // 8. Catching Native VM Runtime Errors by Standard Exception Classes
    const char* script8 =
        "caught_div = False\n"
        "try:\n"
        "    x = 1 / 0\n"
        "except ZeroDivisionError:\n"
        "    caught_div = True\n"
        "assert caught_div == True\n"
        "caught_name = False\n"
        "try:\n"
        "    y = nonexistent_variable_12345\n"
        "except NameError:\n"
        "    caught_name = True\n"
        "assert caught_name == True\n"
        "caught_lookup = False\n"
        "try:\n"
        "    item = [1, 2][999]\n"
        "except LookupError:\n"
        "    caught_lookup = True\n"
        "assert caught_lookup == True\n";
    TEST_ASSERT(runScript(script8) == INTERPRET_OK, "Native runtime errors caught as standard exception classes");

    printf("Modern Error Handling Test Suite: ALL PASSED\n");
}
