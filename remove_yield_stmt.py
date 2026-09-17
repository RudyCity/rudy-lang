with open("src/frontend/compiler_stmt_control.c", "r") as f:
    text = f.read()

start = text.find("void yieldStatement(void) {")
end = text.find("void assertStatement(void) {", start)
if start != -1 and end != -1:
    text = text[:start] + text[end:]

with open("src/frontend/compiler_stmt_control.c", "w") as f:
    f.write(text)
