with open('src/core/object_print.c', 'r') as f:
    text = f.read()

print_cases = """        case OBJ_BYTES: {
            ObjBytes* b = AS_BYTES(value);
            printf("b'");
            for (int i = 0; i < b->length; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\\'' && c != '\\\\') {
                    printf("%c", c);
                } else {
                    printf("\\x%02x", c);
                }
            }
            printf("'");
            break;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* b = AS_BYTEARRAY(value);
            printf("bytearray(b'");
            for (int i = 0; i < b->count; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\\'' && c != '\\\\') {
                    printf("%c", c);
                } else {
                    printf("\\x%02x", c);
                }
            }
            printf("')");
            break;
        }
        case OBJ_STRING:"""
text = text.replace('        case OBJ_STRING:', print_cases, 1)

to_str_cases = """        case OBJ_BYTES: {
            ObjBytes* b = AS_BYTES(value);
            int capacity = b->length * 4 + 4;
            char* str = (char*)malloc(capacity);
            int len = snprintf(str, capacity, "b'");
            for (int i = 0; i < b->length; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\\'' && c != '\\\\') {
                    len += snprintf(str + len, capacity - len, "%c", c);
                } else {
                    len += snprintf(str + len, capacity - len, "\\x%02x", c);
                }
            }
            snprintf(str + len, capacity - len, "'");
            return str;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* b = AS_BYTEARRAY(value);
            int capacity = b->count * 4 + 14;
            char* str = (char*)malloc(capacity);
            int len = snprintf(str, capacity, "bytearray(b'");
            for (int i = 0; i < b->count; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\\'' && c != '\\\\') {
                    len += snprintf(str + len, capacity - len, "%c", c);
                } else {
                    len += snprintf(str + len, capacity - len, "\\x%02x", c);
                }
            }
            snprintf(str + len, capacity - len, "')");
            return str;
        }
        case OBJ_STRING: {"""
text = text.replace('        case OBJ_STRING: {', to_str_cases, 1)

with open('src/core/object_print.c', 'w') as f:
    f.write(text)
