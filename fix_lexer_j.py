with open('src/frontend/lexer.c', 'r') as f:
    text = f.read()

repl = """    if (peek() == 'e' || peek() == 'E') {
        type = TOKEN_FLOAT;
        advance();
        if (peek() == '+' || peek() == '-') advance();
        while (isDigit(peek()) || peek() == '_') advance();
    }

    if (peek() == 'j' || peek() == 'J') {
        type = TOKEN_IMAGINARY;
        advance();
    }

    return makeToken(type);"""

text = text.replace("""    if (peek() == 'e' || peek() == 'E') {
        type = TOKEN_FLOAT;
        advance();
        if (peek() == '+' || peek() == '-') advance();
        while (isDigit(peek()) || peek() == '_') advance();
    }

    return makeToken(type);""", repl)

with open('src/frontend/lexer.c', 'w') as f:
    f.write(text)
