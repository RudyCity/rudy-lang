from pathlib import Path
def rep(path,a,b):
 p=Path(path);s=p.read_text(encoding="utf-8-sig")
 if s.count(a)!=1:raise RuntimeError(f"{path}: {s.count(a)} matches")
 p.write_text(s.replace(a,b,1),encoding="utf-8");print("updated",path)
rep("include/rudy/core/object.h",
"""    bool isGenerator;
    /* KI-19:""",
"""    bool isGenerator;
    /* Builtin dispatch must distinguish .py semantics from legacy .rdy. */
    bool isPythonDialect;
    /* KI-19:""")
rep("src/core/object_core.c",
"""    function->isGenerator = false;
    function->includesSelf = true;""",
"""    function->isGenerator = false;
    function->isPythonDialect = false;
    function->includesSelf = true;""")
rep("src/frontend/compiler_core.c",
"""    compiler->function = newFunction();
    current = compiler;""",
"""    compiler->function = newFunction();
    compiler->function->isPythonDialect = compiler->strictPython;
    current = compiler;""")
p=Path("src/frontend/compiler.c");s=p.read_text(encoding="utf-8")
a="    compiler.strictPython = s_strictPythonMode || isPythonFileContext();"
if s.count(a)!=2:raise RuntimeError(f"unexpected mode assignments {s.count(a)}")
s=s.replace(a,a+"\n    compiler.function->isPythonDialect = compiler.strictPython;")
p.write_text(s,encoding="utf-8");print(p)
