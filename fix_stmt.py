with open("src/frontend/compiler_stmt_control.c", "r") as f:
    text = f.read()

idx = text.rfind("void yieldStatement(void) {")
if idx != -1:
    text = text[:idx]

with open("src/frontend/compiler_stmt_control.c", "w") as f:
    f.write(text)
