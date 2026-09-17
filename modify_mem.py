
with open('src/core/memory.c', 'r') as f:
    text = f.read()

cases_blacken = '''        case OBJ_BYTES:
        case OBJ_BYTEARRAY:
        case OBJ_STRING:'''
text = text.replace('        case OBJ_STRING:', cases_blacken, 1)

cases_free = '''        case OBJ_BYTES: {
            ObjBytes* bytes = (ObjBytes*)object;
            if (bytes->bytes != NULL) {
                FREE_ARRAY(uint8_t, bytes->bytes, bytes->length);
            }
            FREE(ObjBytes, object);
            break;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* ba = (ObjByteArray*)object;
            if (ba->bytes != NULL) {
                FREE_ARRAY(uint8_t, ba->bytes, ba->capacity);
            }
            FREE(ObjByteArray, object);
            break;
        }
        case OBJ_STRING: {'''
text = text.replace('        case OBJ_STRING: {', cases_free, 1)

with open('src/core/memory.c', 'w') as f:
    f.write(text)

