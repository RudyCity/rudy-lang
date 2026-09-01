#include "rudy/builtin_internal.h"
// ==========================================
// 2. Standard Math Module
// ==========================================

/* v7.2.4 (H-1): The previous math functions blindly used AS_NUMBER
 * on args[i], which would re-interpret an ObjString* (or any other
 * payload) as a double via the union. On 64-bit this can produce
 * an arbitrary (often very large) number, crashing sin/cos/log with
 * an FP exception. The macro below validates the input first and
 * returns NaN for non-numeric arguments, mirroring Python's math
 * module behaviour. The result is never silently miscomputed. */
static double getNumberArg(Value v) {
    if (IS_INT(v))   return (double)AS_INT(v);
    if (IS_FLOAT(v)) return AS_FLOAT(v);
    return NAN;
}

static Value mathSin(int argc, Value* args) { (void)argc; return FLOAT_VAL(sin(getNumberArg(args[0]))); }
static Value mathCos(int argc, Value* args) { (void)argc; return FLOAT_VAL(cos(getNumberArg(args[0]))); }
static Value mathTan(int argc, Value* args) { (void)argc; return FLOAT_VAL(tan(getNumberArg(args[0]))); }
static Value mathSqrt(int argc, Value* args) { (void)argc; return FLOAT_VAL(sqrt(getNumberArg(args[0]))); }
static Value mathPow(int argc, Value* args) { (void)argc; return FLOAT_VAL(pow(getNumberArg(args[0]), getNumberArg(args[1]))); }
static Value mathExp(int argc, Value* args) { (void)argc; return FLOAT_VAL(exp(getNumberArg(args[0]))); }
static Value mathLog(int argc, Value* args) { (void)argc; return FLOAT_VAL(log(getNumberArg(args[0]))); }
static Value mathLog10(int argc, Value* args) { (void)argc; return FLOAT_VAL(log10(getNumberArg(args[0]))); }
static Value mathFloor(int argc, Value* args) { (void)argc; return INT_VAL((int64_t)floor(getNumberArg(args[0]))); }
static Value mathCeil(int argc, Value* args) { (void)argc; return INT_VAL((int64_t)ceil(getNumberArg(args[0]))); }
static Value mathRadians(int argc, Value* args) { (void)argc; return FLOAT_VAL(getNumberArg(args[0]) * 3.14159265358979323846 / 180.0); }
static Value mathDegrees(int argc, Value* args) { (void)argc; return FLOAT_VAL(getNumberArg(args[0]) * 180.0 / 3.14159265358979323846); }


// 59. math advanced functions
static Value mathGcd(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(1);
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = b;
        b = a % b;
        a = t;
    }
    return INT_VAL(a);
}

static Value mathLcm(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(0);
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (a == 0 || b == 0) return INT_VAL(0);
    int64_t gcdVal = AS_INT(mathGcd(argCount, args));
    return INT_VAL((a / gcdVal) * b);
}

static Value mathFactorial(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return INT_VAL(1);
    int64_t n = AS_INT(args[0]);
    if (n < 0) return INT_VAL(0);
    int64_t res = 1;
    for (int64_t i = 2; i <= n; i++) res *= i;
    return INT_VAL(res);
}

static Value mathComb(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(0);
    int64_t n = AS_INT(args[0]);
    int64_t k = AS_INT(args[1]);
    if (k < 0 || k > n) return INT_VAL(0);
    if (k == 0 || k == n) return INT_VAL(1);
    if (k > n / 2) k = n - k;
    int64_t res = 1;
    for (int64_t i = 1; i <= k; i++) {
        res = res * (n - i + 1) / i;
    }
    return INT_VAL(res);
}

static Value mathPerm(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return INT_VAL(0);
    int64_t n = AS_INT(args[0]);
    int64_t k = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : n;
    if (k < 0 || k > n) return INT_VAL(0);
    int64_t res = 1;
    for (int64_t i = 0; i < k; i++) res *= (n - i);
    return INT_VAL(res);
}

static Value mathIsclose(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) return BOOL_VAL(false);
    double a = AS_NUMBER(args[0]);
    double b = AS_NUMBER(args[1]);
    double diff = fabs(a - b);
    return BOOL_VAL(diff <= 1e-9);
}


void registerBuiltinMath(void) {
    ObjModule* mathMod = getOrCreateModule("math");
    defineNativeInTable(&mathMod->globals, "sin", mathSin, 1);
    defineNativeInTable(&mathMod->globals, "cos", mathCos, 1);
    defineNativeInTable(&mathMod->globals, "tan", mathTan, 1);
    defineNativeInTable(&mathMod->globals, "sqrt", mathSqrt, 1);
    defineNativeInTable(&mathMod->globals, "pow", mathPow, 2);
    defineNativeInTable(&mathMod->globals, "exp", mathExp, 1);
    defineNativeInTable(&mathMod->globals, "log", mathLog, 1);
    defineNativeInTable(&mathMod->globals, "log10", mathLog10, 1);
    defineNativeInTable(&mathMod->globals, "floor", mathFloor, 1);
    defineNativeInTable(&mathMod->globals, "ceil", mathCeil, 1);
    defineNativeInTable(&mathMod->globals, "radians", mathRadians, 1);
    defineNativeInTable(&mathMod->globals, "degrees", mathDegrees, 1);
    defineNativeInTable(&mathMod->globals, "gcd", mathGcd, 2);
    defineNativeInTable(&mathMod->globals, "lcm", mathLcm, 2);
    defineNativeInTable(&mathMod->globals, "factorial", mathFactorial, 1);
    defineNativeInTable(&mathMod->globals, "comb", mathComb, 2);
    defineNativeInTable(&mathMod->globals, "perm", mathPerm, -1);
    defineNativeInTable(&mathMod->globals, "isclose", mathIsclose, 2);
    tableSet(&mathMod->globals, copyString("pi", 2), FLOAT_VAL(3.14159265358979323846));
    tableSet(&mathMod->globals, copyString("e", 1), FLOAT_VAL(2.71828182845904523536));
    tableSet(&mathMod->globals, copyString("tau", 3), FLOAT_VAL(6.28318530717958647692));
}
