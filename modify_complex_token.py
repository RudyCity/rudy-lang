with open('include/rudy/frontend/token.h', 'r') as f:
    text = f.read()

text = text.replace('TOKEN_FLOAT,', 'TOKEN_FLOAT, TOKEN_IMAGINARY,')

with open('include/rudy/frontend/token.h', 'w') as f:
    f.write(text)

with open('src/frontend/lexer.c', 'r') as f:
    text = f.read()

text = text.replace('case TOKEN_FLOAT: return "float";', 'case TOKEN_FLOAT: return "float";\n        case TOKEN_IMAGINARY: return "imaginary";')

number_lex = """            if (peek() == 'j' || peek() == 'J') {
                advance();
                return makeToken(TOKEN_IMAGINARY);
            }
            return makeToken(TOKEN_FLOAT);"""
text = text.replace('return makeToken(TOKEN_FLOAT);', number_lex, 1)

with open('src/frontend/lexer.c', 'w') as f:
    f.write(text)
