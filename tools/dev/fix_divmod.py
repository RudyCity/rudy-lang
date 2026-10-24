import sys

with open('src/stdlib/builtin_core.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix the divmod function
content = content.replace('ObjList* tuple = newList();\n    push(OBJ_VAL(tuple));\n    listAppend(tuple, IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)q) : NUMBER_VAL(q));\n    listAppend(tuple, IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)r) : NUMBER_VAL(r));\n    tuple->isTuple = true;\n    pop();\n    return OBJ_VAL(tuple);', 
'''ObjTuple* tuple = newTuple(2);
    push(OBJ_VAL(tuple));
    tuple->items[0] = IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)q) : NUMBER_VAL(q);
    tuple->items[1] = IS_INT(args[0]) && IS_INT(args[1]) ? INT_VAL((int64_t)r) : NUMBER_VAL(r);
    pop();
    return OBJ_VAL(tuple);''')

with open('src/stdlib/builtin_core.c', 'w', encoding='utf-8') as f:
    f.write(content)
