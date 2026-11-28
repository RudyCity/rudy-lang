from pathlib import Path
p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8")
old="""    for (int i = 0; i < children->items.count; ++i) {
        Value child = children->items.values[i];
        if (vmExceptionMatches(child, typePattern)) listAppend(matches, child);
        else listAppend(rest, child);
    }"""
new="""    for (int i = 0; i < children->items.count; ++i) {
        Value child = children->items.values[i];
        bool childIsGroup = false;
        if (IS_INSTANCE(child)) {
            ObjClass* childClass = AS_INSTANCE(child)->klass;
            for (int k = 0; k < childClass->mroCount; ++k) {
                if (childClass->mro[k]->name &&
                    strcmp(objStringChars(childClass->mro[k]->name), "ExceptionGroup") == 0) {
                    childIsGroup = true;
                    break;
                }
            }
        }
        if (childIsGroup) {
            /* Recursively preserve the original ExceptionGroup tree, including
               its subgroup message, and partition each nested child. */
            Value nestedMatch = NONE_VAL, nestedRest = NONE_VAL;
            if (!vmSplitExceptionStar(child, typePattern, &nestedMatch, &nestedRest)) {
                return false;
            }
            gcProtectTemp(nestedMatch);
            gcProtectTemp(nestedRest);
            if (!IS_NONE(nestedMatch)) listAppend(matches, nestedMatch);
            if (!IS_NONE(nestedRest)) listAppend(rest, nestedRest);
            gcPopTemps(2);
            continue;
        }
        if (vmExceptionMatches(child, typePattern)) listAppend(matches, child);
        else listAppend(rest, child);
    }"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")
print("M15 nested ExceptionGroup partition now recursively retains subgroup structure")
