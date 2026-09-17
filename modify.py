
with open('include/rudy/core/object.h', 'r') as f:
    text = f.read()

text = text.replace('OBJ_SET,', 'OBJ_SET,\n    OBJ_BYTES,\n    OBJ_BYTEARRAY,')

structs = '''typedef struct {
    Obj obj;
    ValueArray items;
} ObjTuple;

typedef struct {
    Obj obj;
    int length;
    uint8_t* bytes;
} ObjBytes;

typedef struct {
    Obj obj;
    int count;
    int capacity;
    uint8_t* bytes;
} ObjByteArray;
'''

text = text.replace('typedef struct {\n    Obj obj;\n    ValueArray items;\n} ObjTuple;', structs)

macros = '''#define IS_SET(value)            isObjType(value, OBJ_SET)
#define IS_BYTES(value)          isObjType(value, OBJ_BYTES)
#define IS_BYTEARRAY(value)      isObjType(value, OBJ_BYTEARRAY)'''

text = text.replace('#define IS_SET(value)            isObjType(value, OBJ_SET)', macros)


macros2 = '''#define AS_SET(value)            ((ObjSet*)AS_OBJ(value))
#define AS_BYTES(value)          ((ObjBytes*)AS_OBJ(value))
#define AS_BYTEARRAY(value)      ((ObjByteArray*)AS_OBJ(value))
#define AS_CBYTES(value)         (((ObjBytes*)AS_OBJ(value))->bytes)
#define AS_CBYTEARRAY(value)     (((ObjByteArray*)AS_OBJ(value))->bytes)'''

text = text.replace('#define AS_SET(value)            ((ObjSet*)AS_OBJ(value))', macros2)

protos = '''ObjBytes* allocateBytes(const uint8_t* bytes, int length);
ObjByteArray* allocateByteArray(int capacity);
ObjList* newList(void);'''

text = text.replace('ObjList* newList(void);', protos)

with open('include/rudy/core/object.h', 'w') as f:
    f.write(text)

