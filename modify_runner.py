with open('tests/test_runner.c', 'r') as f:
    text = f.read()

text = text.replace('    {"testEvalExecSuite", testEvalExecSuite},`n    {"testBasic", testBasic},', '    {"testEvalExecSuite", testEvalExecSuite},\n    {"testBytesByteArraySuite", testBytesByteArraySuite},\n    {"testBasic", testBasic},')

with open('tests/test_runner.c', 'w') as f:
    f.write(text)
