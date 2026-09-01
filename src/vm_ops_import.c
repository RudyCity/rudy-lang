#include "rudy/vm_internal.h"


bool vmExecuteImport(ObjString* name) {
    Value modVal;
    if (!tableGet(&vm.modules, name, &modVal)) {
        ObjModule* newMod = newModule(name);
        push(OBJ_VAL(newMod));
        tableSet(&vm.modules, name, OBJ_VAL(newMod));
        pop();
        modVal = OBJ_VAL(newMod);
    }
    tableSet(&vm.globals, name, modVal);
    vm.globalsVersion++;
    return true;
}

bool vmExecuteImportFrom(ObjString* moduleName, ObjString* symName, ObjString* aliasName) {
    Value modVal;
    if (!tableGet(&vm.modules, moduleName, &modVal)) {
        ObjModule* newMod = newModule(moduleName);
        push(OBJ_VAL(newMod));
        tableSet(&vm.modules, moduleName, OBJ_VAL(newMod));
        pop();
        modVal = OBJ_VAL(newMod);
    }
    ObjModule* module = AS_MODULE(modVal);
    Value val;
    if (!tableGet(&module->globals, symName, &val)) {
        runtimeError("Cannot import name '%s' from '%s'.", symName->chars, moduleName->chars);
        return false;
    }
    ObjString* targetName = aliasName ? aliasName : symName;
    tableSet(&vm.globals, targetName, val);
    vm.globalsVersion++;
    return true;
}

void vmExecutePrint(uint8_t count) {
    for (int i = count; i > 0; i--) {
        printValue(vm.stackTop[-i]);
        if (i > 1) printf(" ");
    }
    printf("\n");
    vm.stackTop -= count;
}
