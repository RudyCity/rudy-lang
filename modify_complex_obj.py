with open('include/rudy/core/object.h', 'r') as f:
    text = f.read()

text = text.replace('    OBJ_BYTEARRAY,', '    OBJ_BYTEARRAY,\n    OBJ_COMPLEX,')

structs = """typedef struct {
    Obj obj;
    double real;
    double imag;
} ObjComplex;
"""
text = text.replace('typedef struct {\n    Obj obj;\n    ValueArray items;\n} ObjTuple;', structs + '\ntypedef struct {\n    Obj obj;\n    ValueArray items;\n} ObjTuple;')

text = text.replace('#define IS_BYTEARRAY(value)      isObjType(value, OBJ_BYTEARRAY)', '#define IS_BYTEARRAY(value)      isObjType(value, OBJ_BYTEARRAY)\n#define IS_COMPLEX(value)        isObjType(value, OBJ_COMPLEX)')

text = text.replace('#define AS_CBYTEARRAY(value)     (((ObjByteArray*)AS_OBJ(value))->bytes)', '#define AS_CBYTEARRAY(value)     (((ObjByteArray*)AS_OBJ(value))->bytes)\n#define AS_COMPLEX(value)        ((ObjComplex*)AS_OBJ(value))')

text = text.replace('ObjByteArray* allocateByteArray(int capacity);', 'ObjByteArray* allocateByteArray(int capacity);\nObjComplex* allocateComplex(double real, double imag);')

with open('include/rudy/core/object.h', 'w') as f:
    f.write(text)
