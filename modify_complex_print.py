with open('src/core/object_print.c', 'r') as f:
    text = f.read()

print_cases = """        case OBJ_COMPLEX: {
            ObjComplex* c = AS_COMPLEX(value);
            if (c->real == 0.0) {
                printf("%gj", c->imag);
            } else {
                printf("(%g+%gj)", c->real, c->imag);
            }
            break;
        }
        case OBJ_STRING:"""
text = text.replace('        case OBJ_STRING:', print_cases, 1)

to_str_cases = """        case OBJ_COMPLEX: {
            ObjComplex* c = AS_COMPLEX(value);
            char* str = (char*)malloc(64);
            if (c->real == 0.0) {
                snprintf(str, 64, "%gj", c->imag);
            } else {
                snprintf(str, 64, "(%g+%gj)", c->real, c->imag);
            }
            return str;
        }
        case OBJ_STRING: {"""
text = text.replace('        case OBJ_STRING: {', to_str_cases, 1)

with open('src/core/object_print.c', 'w') as f:
    f.write(text)
