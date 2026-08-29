#ifndef RUDY_OPCODE_H
#define RUDY_OPCODE_H

typedef enum {
    OP_CONSTANT,
    OP_NONE,
    OP_TRUE,
    OP_FALSE,
    OP_POP,
    OP_DUP,

    // Variables
    OP_GET_LOCAL,
    OP_SET_LOCAL,
    OP_GET_GLOBAL,
    OP_SET_GLOBAL,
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

    // Arithmetic
    OP_ADD,
    OP_SUBTRACT,
    OP_MULTIPLY,
    OP_DIVIDE,
    OP_MODULO,
    OP_POWER,

    // Logical & Unary
    OP_NOT,
    OP_NEGATE,

    // Control Flow
    OP_JUMP,
    OP_JUMP_IF_FALSE,
    OP_JUMP_IF_TRUE,
    OP_LOOP,

    // Functions & Closures
    OP_CALL,
    OP_CLOSURE,
    OP_CLOSE_UPVALUE,
    OP_RETURN,

    // Collections & Indexing
    OP_BUILD_LIST,
    OP_BUILD_DICT,
    OP_GET_INDEX,
    OP_SET_INDEX,
    OP_SLICE,

    // Attributes and Methods
    OP_GET_ATTR,
    OP_CALL_METHOD,

    // Operators
    OP_IN,

    // Statements
    OP_PRINT,
    OP_IMPORT,
} OpCode;

#endif // RUDY_OPCODE_H
