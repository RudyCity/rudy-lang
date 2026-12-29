#include "rudy/stdlib/builtin_internal.h"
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
    uint64_t ua = (a < 0) ? (0ULL - (uint64_t)a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (0ULL - (uint64_t)b) : (uint64_t)b;
    while (ub != 0) {
        uint64_t t = ub;
        ub = ua % ub;
        ua = t;
    }
    return INT_VAL((int64_t)ua);
}

static Value mathLcm(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(0);
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (a == 0 || b == 0) return INT_VAL(0);
    int64_t gcdVal = AS_INT(mathGcd(argCount, args));
    bool strict = vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
                  vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
    /* In strict Python the LCM is nonnegative. For opposite-sign native
     * integer pairs, use the existing gcd and unsigned magnitudes whenever
     * the mathematical result fits the native signed integer range.
     * Default Rudy retains its historical sign convention. */
    if (strict && ((a < 0) != (b < 0)) && gcdVal > 0) {
        uint64_t ua = a < 0 ? 0ULL - (uint64_t)a : (uint64_t)a;
        uint64_t ub = b < 0 ? 0ULL - (uint64_t)b : (uint64_t)b;
        uint64_t q = ua / (uint64_t)gcdVal;
        if (q <= (uint64_t)INT64_MAX / ub) {
            return INT_VAL((int64_t)(q * ub));
        }
    }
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

static Value mathClamp(int argc, Value* args) {
    if (argc < 3) return NONE_VAL;
    double x = getNumberArg(args[0]);
    double minV = getNumberArg(args[1]);
    double maxV = getNumberArg(args[2]);
    if (x < minV) return FLOAT_VAL(minV);
    if (x > maxV) return FLOAT_VAL(maxV);
    return FLOAT_VAL(x);
}

static Value mathTrunc(int argc, Value* args) { (void)argc; return INT_VAL((int64_t)trunc(getNumberArg(args[0]))); }
static Value mathHypot(int argc, Value* args) { (void)argc; return FLOAT_VAL(hypot(getNumberArg(args[0]), getNumberArg(args[1]))); }
static Value mathErf(int argc, Value* args) { (void)argc; return FLOAT_VAL(erf(getNumberArg(args[0]))); }
static Value mathAsin(int argc, Value* args) { (void)argc; return FLOAT_VAL(asin(getNumberArg(args[0]))); }
static Value mathAcos(int argc, Value* args) { (void)argc; return FLOAT_VAL(acos(getNumberArg(args[0]))); }
static Value mathAtan(int argc, Value* args) { (void)argc; return FLOAT_VAL(atan(getNumberArg(args[0]))); }
static Value mathAtan2(int argc, Value* args) { (void)argc; return FLOAT_VAL(atan2(getNumberArg(args[0]), getNumberArg(args[1]))); }
static Value mathSinh(int argc, Value* args) { (void)argc; return FLOAT_VAL(sinh(getNumberArg(args[0]))); }
static Value mathCosh(int argc, Value* args) { (void)argc; return FLOAT_VAL(cosh(getNumberArg(args[0]))); }
static Value mathTanh(int argc, Value* args) { (void)argc; return FLOAT_VAL(tanh(getNumberArg(args[0]))); }
static Value mathAsinh(int argc, Value* args) { (void)argc; return FLOAT_VAL(asinh(getNumberArg(args[0]))); }
static Value mathAcosh(int argc, Value* args) { (void)argc; return FLOAT_VAL(acosh(getNumberArg(args[0]))); }
static Value mathAtanh(int argc, Value* args) { (void)argc; return FLOAT_VAL(atanh(getNumberArg(args[0]))); }
static Value mathIsnan(int argc, Value* args) { (void)argc; return BOOL_VAL(isnan(getNumberArg(args[0]))); }
static Value mathIsinf(int argc, Value* args) { (void)argc; return BOOL_VAL(isinf(getNumberArg(args[0]))); }
static Value mathIsfinite(int argc, Value* args) { (void)argc; return BOOL_VAL(isfinite(getNumberArg(args[0]))); }

static Value mathIsclose(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) return BOOL_VAL(false);
    double a = AS_NUMBER(args[0]);
    double b = AS_NUMBER(args[1]);
    double diff = fabs(a - b);
    return BOOL_VAL(diff <= 1e-9);
}

static Value mathProd(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return INT_VAL(1);
    ObjList* list = AS_LIST(args[0]);
    double start = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    bool hasFloat = (argCount >= 2 && IS_FLOAT(args[1]));
    int64_t intProd = (int64_t)start;
    double floatProd = start;

    for (int i = 0; i < list->items.count; i++) {
        Value val = list->items.values[i];
        if (IS_INT(val)) {
            intProd *= AS_INT(val);
            floatProd *= (double)AS_INT(val);
        } else if (IS_FLOAT(val)) {
            hasFloat = true;
            floatProd *= AS_FLOAT(val);
        }
    }
    if (hasFloat) return FLOAT_VAL(floatProd);
    return INT_VAL(intProd);
}

static Value mathDist(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return FLOAT_VAL(0.0);
    ObjList* p = AS_LIST(args[0]);
    ObjList* q = AS_LIST(args[1]);
    int n = p->items.count < q->items.count ? p->items.count : q->items.count;
    double sumSq = 0.0;
    for (int i = 0; i < n; i++) {
        double pi = IS_NUMBER(p->items.values[i]) ? AS_NUMBER(p->items.values[i]) : 0.0;
        double qi = IS_NUMBER(q->items.values[i]) ? AS_NUMBER(q->items.values[i]) : 0.0;
        double diff = pi - qi;
        sumSq += diff * diff;
    }
    return FLOAT_VAL(sqrt(sumSq));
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
    defineNativeInTable(&mathMod->globals, "clamp", mathClamp, 3);
    defineNativeInTable(&mathMod->globals, "trunc", mathTrunc, 1);
    defineNativeInTable(&mathMod->globals, "hypot", mathHypot, 2);
    defineNativeInTable(&mathMod->globals, "erf", mathErf, 1);
    defineNativeInTable(&mathMod->globals, "asin", mathAsin, 1);
    defineNativeInTable(&mathMod->globals, "acos", mathAcos, 1);
    defineNativeInTable(&mathMod->globals, "atan", mathAtan, 1);
    defineNativeInTable(&mathMod->globals, "atan2", mathAtan2, 2);
    defineNativeInTable(&mathMod->globals, "sinh", mathSinh, 1);
    defineNativeInTable(&mathMod->globals, "cosh", mathCosh, 1);
    defineNativeInTable(&mathMod->globals, "tanh", mathTanh, 1);
    defineNativeInTable(&mathMod->globals, "asinh", mathAsinh, 1);
    defineNativeInTable(&mathMod->globals, "acosh", mathAcosh, 1);
    defineNativeInTable(&mathMod->globals, "atanh", mathAtanh, 1);
    defineNativeInTable(&mathMod->globals, "isnan", mathIsnan, 1);
    defineNativeInTable(&mathMod->globals, "isinf", mathIsinf, 1);
    defineNativeInTable(&mathMod->globals, "isfinite", mathIsfinite, 1);
    defineNativeInTable(&mathMod->globals, "prod", mathProd, -1);
    defineNativeInTable(&mathMod->globals, "dist", mathDist, 2);

    tableSet(&mathMod->globals, copyString("pi", 2), FLOAT_VAL(3.14159265358979323846));
    tableSet(&mathMod->globals, copyString("e", 1), FLOAT_VAL(2.71828182845904523536));
    tableSet(&mathMod->globals, copyString("tau", 3), FLOAT_VAL(6.28318530717958647692));
    tableSet(&mathMod->globals, copyString("inf", 3), FLOAT_VAL(INFINITY));
    tableSet(&mathMod->globals, copyString("nan", 3), FLOAT_VAL(NAN));
}
