"""Scoped, anchor-checked addition of opt-in F64 safetensors.save_f64.

Keep default save() untouched on disk for HF PEFT compatibility.
F64 is for exact optimizer state/restarters in Rudy's double-precision
internal tensor runtime. The existing load() already accepts F64.

Modify only three clean source/header files. Do NOT touch LFM3 or CMake.
"""
from pathlib import Path
p=Path("src/ai/nn_extra.c")
h=Path("include/rudy/ai/nn_extra.h")
t=Path("src/ai/torch.c")
for f in (p,h,t):
    if not f.is_file():raise FileNotFoundError(f)

def once(s,a,b):
    c=s.count(a)
    if c!=1:raise RuntimeError(f"RML05_F64_SOURCE_ANCHOR_{c}:{a[:80]}")
    return s.replace(a,b)

s=p.read_text(encoding="utf-8")
start=s.index("Value safetensorsSaveNative(int argCount, Value* args) {")
end=s.index("static const char* stSkipWs",start)
a=s[start:end]
a=once(a,
       "Value safetensorsSaveNative(int argCount, Value* args) {",
       "static Value safetensorsSaveWithPrecision(int argCount, Value* args, bool f64) {")
a=once(a,
       "uint64_t tBytes = (uint64_t)t->totalElements * sizeof(float);",
       "uint64_t tBytes = (uint64_t)t->totalElements * (f64 ? sizeof(double) : sizeof(float));")
a=once(a,
       '\\"%s\\":{\\"dtype\\":\\"F32\\",\\"shape\\":%s,\\"data_offsets\\":[%llu,%llu]}',
       '\\"%s\\":{\\"dtype\\":\\"%s\\",\\"shape\\":%s,\\"data_offsets\\":[%llu,%llu]}')
a=once(a,
       "name, shapeStr, (unsigned long long)offStart, (unsigned long long)offEnd);",
       'name, f64 ? "F64" : "F32", shapeStr, (unsigned long long)offStart, (unsigned long long)offEnd);')
before='''            float* fBuf = (float*)malloc(nElems * sizeof(float));
            if (fBuf) {
                for (size_t k = 0; k < nElems; k++) fBuf[k] = (float)t->data[k];
                fwrite(fBuf, sizeof(float), nElems, f);
                free(fBuf);
            }'''
after='''            /* The GPU-resident optimizer may have updated the device copy.
             * Refresh host mirror before persisting an exact F64 state. */
            if (f64 && t->onGpu && !cudaTensorSyncToHost(t)) {
                fclose(f);
                return BOOL_VAL(false);
            }
            if (f64) {
                if (fwrite(t->data, sizeof(double), nElems, f) != nElems) {
                    fclose(f);
                    return BOOL_VAL(false);
                }
            } else {
                float* fBuf = (float*)malloc(nElems * sizeof(float));
                if (!fBuf) { fclose(f); return BOOL_VAL(false); }
                for (size_t k = 0; k < nElems; k++) fBuf[k] = (float)t->data[k];
                fwrite(fBuf, sizeof(float), nElems, f);
                free(fBuf);
            }'''
a=once(a,before,after)
a=once(a,'// Write binary tensor buffers in standard IEEE 754 float32',
          '// Write F64 state without rounding or original F32 for PEFT output')
new=a+'''Value safetensorsSaveNative(int argCount, Value* args) {
    return safetensorsSaveWithPrecision(argCount, args, false);
}

Value safetensorsSaveF64Native(int argCount, Value* args) {
    return safetensorsSaveWithPrecision(argCount, args, true);
}

'''
s=s[:start]+new+s[end:]
sh=h.read_text(encoding="utf-8")
sh=once(sh,"Value safetensorsSaveNative(int argCount, Value* args);",
        "Value safetensorsSaveNative(int argCount, Value* args);\n"
        "Value safetensorsSaveF64Native(int argCount, Value* args);")
st=t.read_text(encoding="utf-8")
st=once(st,'defineNativeInTable(&safeMod->globals, "save", safetensorsSaveNative, 2);',
       'defineNativeInTable(&safeMod->globals, "save", safetensorsSaveNative, 2);\n'
       '    defineNativeInTable(&safeMod->globals, "save_f64", safetensorsSaveF64Native, 2);')
p.write_text(s,encoding="utf-8")
h.write_text(sh,encoding="utf-8")
t.write_text(st,encoding="utf-8")
print("RML05 safe F64 save enabled in 3 scoped clean sources, default F32 unchanged")
