
with open('src/core/object_core.c', 'r') as f:
    text = f.read()

alloc = '''ObjBytes* allocateBytes(const uint8_t* bytes, int length) {
    ObjBytes* obj = ALLOCATE_OBJ(ObjBytes, OBJ_BYTES);
    obj->length = length;
    if (length > 0 && bytes != NULL) {
        obj->bytes = ALLOCATE(uint8_t, length);
        memcpy(obj->bytes, bytes, length);
    } else if (length > 0) {
        obj->bytes = ALLOCATE(uint8_t, length);
        memset(obj->bytes, 0, length);
    } else {
        obj->bytes = NULL;
    }
    return obj;
}

ObjByteArray* allocateByteArray(int capacity) {
    ObjByteArray* obj = ALLOCATE_OBJ(ObjByteArray, OBJ_BYTEARRAY);
    obj->count = 0;
    obj->capacity = capacity;
    if (capacity > 0) {
        obj->bytes = ALLOCATE(uint8_t, capacity);
        memset(obj->bytes, 0, capacity);
    } else {
        obj->bytes = NULL;
    }
    return obj;
}

ObjList* newList(void) {'''

text = text.replace('ObjList* newList(void) {', alloc)

with open('src/core/object_core.c', 'w') as f:
    f.write(text)

