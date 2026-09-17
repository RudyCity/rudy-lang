with open('src/frontend/compiler_expr.c', 'r') as f:
    text = f.read()

bad = """                case 'n': buffer[outLen++] = '\n'; break;
                case 't': buffer[outLen++] = '\t'; break;
                case 'r': buffer[outLen++] = '\r'; break;
                case '\\': buffer[outLen++] = '\\'; break;
                case '\'': buffer[outLen++] = '\''; break;
                case '"': buffer[outLen++] = '"'; break;
                case '0': buffer[outLen++] = '\0'; break;
                case 'a': buffer[outLen++] = '\a'; break;
                case 'b': buffer[outLen++] = '\b'; break;
                case 'f': buffer[outLen++] = '\f'; break;
                case 'v': buffer[outLen++] = '\v'; break;"""

# Wait, in Python string literals, using raw string for replacement string:
import re
text = re.sub(r"case 'n': buffer\[outLen\+\+\] = '.*'; break;", r"case 'n': buffer[outLen++] = '\\n'; break;", text)
text = re.sub(r"case 't': buffer\[outLen\+\+\] = '.*'; break;", r"case 't': buffer[outLen++] = '\\t'; break;", text)
text = re.sub(r"case 'r': buffer\[outLen\+\+\] = '.*'; break;", r"case 'r': buffer[outLen++] = '\\r'; break;", text)
text = re.sub(r"case '\\\\': buffer\[outLen\+\+\] = '\\\\'; break;", r"case '\\\\': buffer[outLen++] = '\\\\'; break;", text)
text = re.sub(r"case '\\'': buffer\[outLen\+\+\] = '\\''; break;", r"case '\\'': buffer[outLen++] = '\\''; break;", text)
text = re.sub(r"case '0': buffer\[outLen\+\+\] = '.*'; break;", r"case '0': buffer[outLen++] = '\\0'; break;", text)
text = re.sub(r"case 'a': buffer\[outLen\+\+\] = '.*'; break;", r"case 'a': buffer[outLen++] = '\\a'; break;", text)
text = re.sub(r"case 'b': buffer\[outLen\+\+\] = '.*'; break;", r"case 'b': buffer[outLen++] = '\\b'; break;", text)
text = re.sub(r"case 'f': buffer\[outLen\+\+\] = '.*'; break;", r"case 'f': buffer[outLen++] = '\\f'; break;", text)
text = re.sub(r"case 'v': buffer\[outLen\+\+\] = '.*'; break;", r"case 'v': buffer[outLen++] = '\\v'; break;", text)

# There's also `if (!isRaw && content[i] == '\' && i + 1 < contentLen)` which should be `'\\'`
text = text.replace("if (!isRaw && content[i] == '\\' && i + 1 < contentLen)", "if (!isRaw && content[i] == '\\\\' && i + 1 < contentLen)")
text = text.replace("buffer[outLen++] = '\\';", "buffer[outLen++] = '\\\\';")
text = text.replace("case '\"': buffer[outLen++] = '\"'; break;", "case '\"': buffer[outLen++] = '\\\"'; break;")

with open('src/frontend/compiler_expr.c', 'w') as f:
    f.write(text)
