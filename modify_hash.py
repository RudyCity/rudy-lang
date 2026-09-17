with open('src/core/object_core.c', 'r') as f:
    text = f.read()

hash_code = """uint32_t hashObjectComplex(Obj* obj) {
    if (obj->type == OBJ_BYTES) {
        ObjBytes* bytesObj = (ObjBytes*)obj;
        uint32_t hash = 2166136261u;
        for (int i = 0; i < bytesObj->length; i++) {
            hash ^= bytesObj->bytes[i];
            hash *= 16777619u;
        }
        return hash;
    }
    if (obj->type == OBJ_BYTEARRAY) {
        // bytearray is unhashable in Python, but we'll return ptr hash or 0, or just hash it.
        // Actually, Rudy allows hashing lists. So let's hash bytearrays.
        ObjByteArray* ba = (ObjByteArray*)obj;
        uint32_t hash = 2166136261u;
        for (int i = 0; i < ba->count; i++) {
            hash ^= ba->bytes[i];
            hash *= 16777619u;
        }
        return hash;
    }"""
text = text.replace('uint32_t hashObjectComplex(Obj* obj) {', hash_code, 1)

with open('src/core/object_core.c', 'w') as f:
    f.write(text)
