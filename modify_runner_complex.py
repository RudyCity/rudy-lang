with open('tests/test_runner.c', 'r') as f:
    text = f.read()

text = text.replace('    {"testBytesByteArraySuite", testBytesByteArraySuite},\n    {"testBasic", testBasic},', '    {"testBytesByteArraySuite", testBytesByteArraySuite},\n    {"testComplexSuite", testComplexSuite},\n    {"testBasic", testBasic},')

with open('tests/test_runner.c', 'w') as f:
    f.write(text)

with open('CMakeLists.txt', 'r') as f:
    text = f.read()

text = text.replace('tests/test_suite_bytes.c', 'tests/test_suite_bytes.c\n    tests/test_suite_complex.c')

with open('CMakeLists.txt', 'w') as f:
    f.write(text)
