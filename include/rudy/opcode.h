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

    // Collections & Indexing
    OP_BUILD_LIST,
    OP_BUILD_DICT,
    OP_BUILD_SET,
    OP_GET_INDEX,
    OP_SET_INDEX,
    OP_SET_INDEX_POP,
    OP_DELETE_INDEX,
    OP_SLICE,
    OP_UNPACK,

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

    // Operators & Statements
    OP_IN,
    OP_PRINT,
    OP_IMPORT,
    OP_IMPORT_FROM,
    OP_RECORD_DEF,
    OP_SAFE_GET_PROPERTY,
    OP_ENUM_DEF,
    OP_NOP,
    OP_CONSTANT_16,
} OpCode;

#endif // RUDY_OPCODE_H
