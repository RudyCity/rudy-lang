with open("src/frontend/compiler_expr.c", "r") as f:
    text = f.read()

text = text.replace("emitByte(OP_YIELD);\n        emitByte(OP_POP); // pop the 'None' pushed after resume", "emitByte(OP_YIELD);")

with open("src/frontend/compiler_expr.c", "w") as f:
    f.write(text)
