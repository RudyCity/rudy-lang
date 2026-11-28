from pathlib import Path
p=Path("src/stdlib/builtin_core.c")
t=p.read_text(encoding="utf-8-sig")
anchor="static Value builtinEnumerate(int argCount, Value* args) {"
assert t.count(anchor)==1
helper="""/* Preserve the public Rudy .rdy API: historically enumerate/zip produce
 * lists of list rows. Strict Python (.py/--python) gets a stateful iterator. */
static bool builtinStrictPython(void) {
    return vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
           vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
}

static Value legacyPairIteratorToList(Value iteratorValue) {
    gcProtectTemp(iteratorValue);
    ObjList* result = newList();
    push(OBJ_VAL(result));
    Value element;
    while (nativeIteratorRead(AS_ITERATOR(iteratorValue), &element)) {
        gcProtectTemp(element);
        ObjTuple* tuple = AS_TUPLE(element);
        ObjList* row = newList();
        push(OBJ_VAL(row));
        for (int i = 0; i < tuple->items.count; ++i) {
            listAppend(row, tuple->items.values[i]);
        }
        listAppend(result, OBJ_VAL(row));
        pop();
        gcPopTemps(1);
    }
    pop();
    gcPopTemps(1);
    return vm.exceptionRaised ? NONE_VAL : OBJ_VAL(result);
}

"""
t=t.replace(anchor,helper+anchor,1)
a="""    gcPopTemps(1);
    return OBJ_VAL(result);
}

static Value builtinZip(int argCount, Value* args) {"""
b="""    gcPopTemps(1);
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static Value builtinZip(int argCount, Value* args) {"""
assert t.count(a)==1
t=t.replace(a,b,1)
a="""    pop();
    return OBJ_VAL(result);
}

static Value builtinAny(int argCount, Value* args) {"""
b="""    pop();
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static Value builtinAny(int argCount, Value* args) {"""
assert t.count(a)==1
t=t.replace(a,b,1)
a="""    gcPopTemps(1);
    return OBJ_VAL(iterator);
}

static Value builtinMap(int argCount, Value* args) {"""
b="""    gcPopTemps(1);
    Value value = OBJ_VAL(iterator);
    if (builtinStrictPython()) return value;
    gcProtectTemp(value);
    Value materialized = builtinList(1, &value);
    gcPopTemps(1);
    return materialized;
}

static Value builtinMap(int argCount, Value* args) {"""
assert t.count(a)==1
t=t.replace(a,b,1)
p.write_text(t,encoding="utf-8")
print("Separated strict Python and legacy Rudy builtin iteration results")
