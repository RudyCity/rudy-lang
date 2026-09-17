with open('src/frontend/compiler_rules.c', 'r') as f:
    text = f.read()

text = text.replace('    [TOKEN_STRING]        = {string,   NULL,   PREC_NONE},', '    [TOKEN_STRING]        = {string,   NULL,   PREC_NONE},\n    [TOKEN_BYTES]         = {bytesLiteral, NULL, PREC_NONE},')
with open('src/frontend/compiler_rules.c', 'w') as f:
    f.write(text)
