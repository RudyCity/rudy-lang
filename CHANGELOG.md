# Changelog

All notable changes to the **Rudy (RudyLang)** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-08-30

### Added
- **Core Engine & Architecture**:
  - Implemented bytecode compiler and stack-based virtual machine in pure ANSI C (C11).
  - Implemented single-pass Pratt expression parser and recursive descent AST compiler with lexical scoping and first-class closures (upvalues).
  - Implemented Mark-and-Sweep Garbage Collector (GC) with gray-stack worklists and dynamic heap threshold adjustments.
  - Implemented open-addressing hash table with linear probing for interned strings and global symbols.
- **Python-like Syntax & Indentation**:
  - Significant whitespace indentation lexer generating synthetic `INDENT`, `DEDENT`, and `NEWLINE` tokens.
  - Colon (`:`) delimiter support for block headers (`def`, `if`, `elif`, `else`, `while`, `for`).
  - Single-line comments (`#`) and triple-quoted multi-line strings (`'''...'''`, `"""..."""`).
  - Literal support for 64-bit integers, floats, hex (`0x...`), binary (`0b...`), and booleans (`True`, `False`, `None`).
- **Control Flow**:
  - Branching: `if`, `elif`, `else`.
  - Loops: `while` and `for ... in ...` with proper `break` and `continue` jump patching.
  - Operators: `and`, `or`, `not`, `is`, `in`, arithmetic (`+`, `-`, `*`, `/`, `%`, `**`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), and compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`).
- **Data Structures & Collections**:
  - Dynamic `list` with indexing, negative indexing (`lst[-1]`), slicing (`lst[1:3]`), `.append()`, `.pop()`, `.insert()`, `.remove()`, `.clear()`, `.reverse()`, `.join()`.
  - Dynamic `dict` with key-value pairs, indexing, `.keys()`, `.values()`, `.get()`, `.has()`, `.remove()`.
- **Standard Library Built-ins**:
  - Functions: `print`, `input`, `len`, `range`, `type`, `str`, `int`, `float`, `bool`, `abs`, `min`, `max`, `sum`, `round`, `clock`, `time`, `open`, `readFile`, `writeFile`, `exit`.
  - String methods: `.upper()`, `.lower()`, `.strip()`, `.split()`, `.find()`, `.startswith()`, `.endswith()`.
  - File I/O: `open()`, `.read()`, `.readline()`, `.write()`, `.close()`, `readFile()`, `writeFile()`.
- **CLI & REPL**:
  - Interactive REPL shell (`>>> `).
  - File execution (`rudy script.rdy`).
  - Inline code execution (`rudy -e "code"`).
  - Version and usage flags (`--version`, `--help`).
- **Documentation & Workflow**:
  - Comprehensive `README.md` and `AGENTS.md` specifying architecture and development standards.
  - Suite of 6 comprehensive example scripts in `examples/`.
  - Automated C unit test suite `tests/test_runner.c`.
