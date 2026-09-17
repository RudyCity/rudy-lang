with open('src/core/value.c', 'r') as f:
    text = f.read()

eq_code = """            if (objA->type == OBJ_BYTES) {
                ObjBytes* bA = (ObjBytes*)objA;
                ObjBytes* bB = (ObjBytes*)objB;
                if (bA->length != bB->length) return false;
                if (bA->length == 0) return true;
                return memcmp(bA->bytes, bB->bytes, bA->length) == 0;
            }
            if (objA->type == OBJ_BYTEARRAY) {
                ObjByteArray* bA = (ObjByteArray*)objA;
                ObjByteArray* bB = (ObjByteArray*)objB;
                if (bA->count != bB->count) return false;
                if (bA->count == 0) return true;
                return memcmp(bA->bytes, bB->bytes, bA->count) == 0;
            }
            if (objA->type == OBJ_LIST) {"""
text = text.replace('            if (objA->type == OBJ_LIST) {', eq_code, 1)

truthy_code = """            if (obj->type == OBJ_BYTES) {
                return ((ObjBytes*)obj)->length > 0;
            }
            if (obj->type == OBJ_BYTEARRAY) {
                return ((ObjByteArray*)obj)->count > 0;
            }
            if (obj->type == OBJ_LIST) {"""
text = text.replace('            if (obj->type == OBJ_LIST) {', truthy_code, 1)

with open('src/core/value.c', 'w') as f:
    f.write(text)
