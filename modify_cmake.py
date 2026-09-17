with open('CMakeLists.txt', 'r') as f:
    text = f.read()

text = text.replace('tests/test_suite_eval_exec.c', 'tests/test_suite_eval_exec.c\n    tests/test_suite_bytes.c')
with open('CMakeLists.txt', 'w') as f:
    f.write(text)
