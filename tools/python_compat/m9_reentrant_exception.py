from pathlib import Path
p=Path("src/runtime/vm.c")
s=p.read_text(encoding="utf-8-sig")
a='''    loop_start: ;
        if (UNLIKELY(vm.exceptionRaised)) {
            vm.exceptionRaised = false;
        }'''
b='''    loop_start: ;
        if (UNLIKELY(vm.exceptionRaised)) {
            /* A nested native->VM call can throw into a handler belonging
             * to its caller. Stop the *inner* run before executing the
             * outer handler, otherwise vmInvokeCallable pops an already
             * unwound stack and crashes. The caller's run will resume
             * precisely at the catch IP with exceptionRaised still set. */
            if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
            vm.exceptionRaised = false;
        }'''
assert s.count(a)==1
p.write_text(s.replace(a,b,1),encoding="utf-8")
p=Path("src/runtime/vm_ops_oop.c")
s=p.read_text(encoding="utf-8")
a='''                Value result = vmInvokeCallable(alias->resolver, 0, NULL);
                if (vm.exceptionRaised) return false;'''
b='''                Value result = vmInvokeCallable(alias->resolver, 0, NULL);
                if (vm.exceptionRaised) {
                    alias->evaluating = false;
                    return false;
                }'''
assert s.count(a)==1
p.write_text(s.replace(a,b,1),encoding="utf-8")
print("Fixed native reentrant run() exception crossing and alias retry")
