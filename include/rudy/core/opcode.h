#ifndef RUDY_OPCODE_H
#define RUDY_OPCODE_H

typedef enum {
    OP_CONSTANT,
    OP_NONE,
    OP_TRUE,
    OP_FALSE,
    OP_POP,
    OP_DUP,
    OP_SWAP,
    OP_DUP_UNDER,
    OP_DUP2,

    // Variables
    OP_GET_LOCAL,
    OP_GET_LOCAL_0,
    OP_GET_LOCAL_1,
    OP_GET_LOCAL_2,
    OP_GET_LOCAL_3,
    OP_GET_LOCAL_4,
    OP_GET_LOCAL_5,
    OP_GET_LOCAL_6,
    OP_GET_LOCAL_7,
    OP_SET_LOCAL,
    OP_SET_LOCAL_0,
    OP_SET_LOCAL_1,
    OP_SET_LOCAL_2,
    OP_SET_LOCAL_3,
    OP_SET_LOCAL_4,
    OP_SET_LOCAL_5,
    OP_SET_LOCAL_6,
    OP_SET_LOCAL_7,
    OP_SET_LOCAL_POP,
    OP_SET_LOCAL_POP_0,
    OP_SET_LOCAL_POP_1,
    OP_SET_LOCAL_POP_2,
    OP_SET_LOCAL_POP_3,
    OP_SET_LOCAL_POP_4,
    OP_SET_LOCAL_POP_5,
    OP_SET_LOCAL_POP_6,
    OP_SET_LOCAL_POP_7,
    OP_INCR_LOCAL,
    OP_DECR_LOCAL,
    OP_GET_GLOBAL,
    OP_SET_GLOBAL,
    OP_GET_GLOBAL_SLOT,
    OP_SET_GLOBAL_SLOT,
    OP_DEFINE_GLOBAL,
    OP_GET_UPVALUE,
    OP_SET_UPVALUE,

    // Comparisons
    OP_EQUAL,
    OP_NOT_EQUAL,
    OP_GREATER,
    OP_GREATER_EQUAL,
    OP_LESS,
    OP_LESS_EQUAL,

    // Arithmetic & Bitwise
    OP_ADD,
    OP_SUBTRACT,
    OP_MULTIPLY,
    OP_DIVIDE,
    OP_FLOOR_DIVIDE,
    OP_MODULO,
    OP_POWER,
    OP_MATMUL, // @
    OP_BIT_AND,
    OP_BIT_OR,
    OP_BIT_XOR,
    OP_BIT_NOT,
    OP_SHIFT_LEFT,
    OP_SHIFT_RIGHT,

    // Logical & Unary
    OP_NOT,
    OP_NEGATE,

    // Control Flow
    OP_JUMP,
    OP_JUMP_IF_FALSE,
    OP_POP_JUMP_IF_FALSE,
    OP_JUMP_IF_NOT_GREATER,
    OP_JUMP_IF_NOT_LESS,
    OP_JUMP_IF_NOT_EQUAL,
    OP_JUMP_IF_NOT_GREATER_EQUAL,
    OP_JUMP_IF_NOT_LESS_EQUAL,
    OP_JUMP_IF_TRUE,
    OP_LOOP,
    OP_FOR_RANGE_NEXT,
    OP_INCR_LOOP,

    // Functions & Closures
    OP_CALL,
    OP_CALL_0,
    OP_CALL_1,
    OP_CALL_2,
    OP_CALL_3,
    OP_CALL_VARARGS,
    OP_CALL_KW,
    OP_CLOSURE,
    OP_CLOSE_UPVALUE,
    OP_RETURN,
    OP_YIELD,
    OP_AWAIT,

    // Universal In-Place Stack Super-Instructions
    OP_SUB_INT_1,
    OP_SUB_INT_2,
    OP_ADD_INT_1,
    OP_LESS_INT_2,
    OP_JUMP_IF_NOT_LESS_INT_2,

    // Collections & Indexing
    OP_BUILD_LIST,
    OP_BUILD_TUPLE,
    OP_BUILD_DICT,
    OP_BUILD_SET,
    OP_GET_INDEX,
    OP_SET_INDEX,
    OP_SET_INDEX_POP,
    OP_DELETE_INDEX,
    OP_SLICE,
    OP_UNPACK,
    OP_UNPACK_EX,

    // OOP & Classes
    OP_CLASS,
    OP_INHERIT,
    OP_METHOD,
    OP_GET_PROPERTY,
    OP_SET_PROPERTY,
    OP_DELETE_PROPERTY,
    OP_GET_SUPER,
    OP_INVOKE,
    OP_INVOKE_KW,
    OP_INVOKE_VARARGS,
    OP_SUPER_INVOKE,

    // Attributes and Methods
    OP_GET_ATTR,
    OP_CALL_METHOD,

    // Exceptions
    OP_TRY,
    OP_POP_TRY,
    OP_RAISE,
    OP_RAISE_FROM,
    OP_MATCH_EXCEPTION,
    OP_MATCH_EXCEPTION_STAR,
    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT_STAR,
    OP_BEGIN_EXCEPT,
    OP_RERAISE,
    OP_END_EXCEPT,

    // Operators & Statements
    OP_IN,
    OP_PRINT,
    OP_IMPORT,
    OP_IMPORT_FROM,
    OP_RECORD_DEF,
    OP_SAFE_GET_PROPERTY,
    OP_ENUM_DEF,
    OP_ITER,
    OP_NOP,
    OP_CONSTANT_16,
    OP_GET_GLOBAL_16,
    OP_SET_GLOBAL_16,
    OP_DEFINE_GLOBAL_16,
    OP_GET_PROPERTY_16,
    OP_SET_PROPERTY_16,
    OP_DELETE_PROPERTY_16,
    OP_CALL_METHOD_16,
    OP_INVOKE_16,
    OP_INVOKE_KW_16,
    OP_INVOKE_VARARGS_16,
    OP_IMPORT_16,
    OP_CLOSURE_16,
    OP_CLASS_16,
    OP_METHOD_16,

    /* P1-7: fused string-concat chain, operands (slot, count).
       Emitted only for flat `local = local + p1 + ...` / `local += ...`
       chains by the compiler peephole; falls back to exact OP_ADD
       semantics at runtime for anything but string concatenation. */
    OP_CONCAT_LOCAL,
    /* Python-only predeclared local initialized with distinct unbound sentinel. */
    OP_UNBOUND,
    /* Python identity comparisons, distinct from value equality. */
    OP_IS,
    OP_IS_NOT,
    OP_LAZY_IMPORT,
    OP_LAZY_IMPORT_16,
} OpCode;

#endif // RUDY_OPCODE_H
