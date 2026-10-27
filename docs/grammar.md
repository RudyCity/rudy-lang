# Rudy Grammar — Plain-English Walkthrough

The companion to [`grammar.ebnf`](grammar.ebnf). This file explains the
syntax rules in prose, with cross-references to the canonical EBNF, to
the example programs in `examples/`, and to the source files that
implement them.

> **Authority:** If the prose here disagrees with `grammar.ebnf`, the EBNF
> wins. If the EBNF disagrees with the compiler, the EBNF wins — open a
> `docs:` PR to fix the source.

## Reading the EBNF

| Symbol | Meaning | Example |
|--------|---------|---------|
| `=`    | "is defined as"        | `program = { statement } ;` |
| `,`    | concatenation (in order) | `"def" identifier` |
| `\|`   | alternation (one of)   | `additive = multiplicative { ( "+" \| "-" ) ... }` |
| `(` `)`| grouping               | `"(" [ expression ] ")"` |
| `[ ]`  | optional (0 or 1)      | `"raise" [ expression ]` |
| `{ }`  | zero or more           | `{ statement }` |
| `"..."`| literal terminal       | `"if"` |
| `ID`   | a token class — see lexer | `identifier = ID` |
| `(* *)`| comment                | — |

## Top-level structure

```ebnf
program = { statement | NEWLINE } ;
```

A Rudy program is a sequence of statements separated by newlines. A
top-level program is just a script; there is no `main()` function. See
[`examples/01_hello.rdy`](../examples/01_hello.rdy) for the smallest
valid program.

## Statements

Rudy has two flavors of statement:

* **Simple** statements occupy one logical line and end at `NEWLINE`.
* **Compound** statements span multiple lines and introduce a `block`
  (the body) using **indentation**.

### Simple statements

```ebnf
simple_statement = expression_statement
                 | assignment_statement
                 | import_statement
                 | return_statement
                 | ...
                 ;
```

* `expression_statement` — call a function or evaluate a value for its
  side effects. Example: `print("hi")` (`examples/01_hello.rdy:2`).
* `assignment_statement` — bind a name to a value. Rudy supports
  augmented assignment (`+=`, `-=`, `*=`, `/=`, `%=`) and tuple
  unpacking (`a, b = 1, 2` — see `examples/20_multi_assignment.rdy`).
* `import_statement` — load a module. `import ffi` is shown in
  `examples/14_c_ffi.rdy`. `from foo import bar` is also supported.
* `return_statement` — `return expr` or bare `return`. Only valid
  inside a function body.
* `pass` / `break` / `continue` / `del` / `global` / `nonlocal` /
  `raise` / `yield` — all defined in the EBNF.

### Compound statements

The header of a compound statement ends with `:`; the body is an
indented block. See `examples/02_control_flow.rdy` for `if`/`elif`/
`else`, `examples/06_algorithms.rdy` for `while` and `for`.

```ebnf
if_statement    = "if" expression ":" block
                   { "elif" expression ":" block }
                   [ "else" ":" block ] ;
```

Functions (`def`) and classes (`class`) are also compound statements.
`def` may be preceded by decorators (`@` expression); see
`examples/18_lambdas_and_decorators.rdy`.

### Pattern matching

```ebnf
match_statement = "match" expression ":" NEWLINE
                   INDENT case_clause { case_clause } DEDENT ;
```

`match`/`case` is exhaustive and supports literal, capture, sequence,
mapping, class, and `or` patterns, plus an `if` guard. See
`examples/13_pattern_matching.rdy`.

## Expressions

Expressions are the heart of the language. The Pratt parser
(`src/compiler.c`) uses **precedence climbing** — the precedence
table at the bottom of `grammar.ebnf` is the source of truth.

The rule of thumb:

1. **Atoms** bind tightest: literals, identifiers, parenthesized
   expressions, list/dict/set displays, f-strings.
2. **Trailers** come next: function calls `f(x)`, indexing `a[i]`,
   slicing `a[1:3]`, attribute access `obj.field`.
3. **Operators** layer on top in increasing order of **low** precedence
   (i.e. `+` binds tighter than `or`).

### Notable expression forms

| Form | EBNF rule | Example |
|------|-----------|---------|
| f-string        | `fstring`                | `f"hello, {name}!"` |
| List comp       | `comprehension` (in `[ ]`)| `[x*x for x in range(10)]` |
| Dict comp       | `comprehension` (in `{}`)| `{x: x*x for x in range(10)}` |
| Conditional     | `ternary_expression`      | `x if cond else y` |
| Lambda          | `lambda_expression`       | `lambda x: x + 1` |
| Arrow fn        | `arrow_expression`        | `x => x * 2` |
| Slicing         | `subscript`               | `a[1:3:2]` |
| Multi-assign    | `target_list = expression`| `a, b = 1, 2` |

All of these are demonstrated in
[`examples/08_fstrings_comprehensions.rdy`](../examples/08_fstrings_comprehensions.rdy)
and
[`examples/20_multi_assignment.rdy`](../examples/20_multi_assignment.rdy).

## Identifiers and names

An identifier matches the rule:

```text
identifier = letter | "_" , { letter | digit | "_" }
```

It cannot be a reserved keyword. The full list is given in
`grammar.ebnf` and matches the `TokenType` enum in
`include/rudy/token.h`.

## Lexical structure

The lexer (`src/frontend/lexer.c`) is responsible for:

* Skipping whitespace and comments: line comments (`#` to end of
  line) and C-style block comments (`/* ... */`), which may span
  lines, appear anywhere whitespace is allowed, and nest
  (Rust-style depth counting).
* Emitting `NEWLINE` at the end of each logical line.
* Emitting `INDENT` and `DEDENT` tokens to make indentation
  significant.
* Recognizing `INT` / `FLOAT` / `STRING` / `FSTRING` / `IDENTIFIER`
  / `KEYWORD` tokens.

### Indentation rules

Rudy uses **Python-style significant whitespace**:

* A block opens with `INDENT` when a line's leading whitespace is
  strictly greater than the previous line.
* A block closes with `DEDENT` when a line's leading whitespace is
  strictly less.
* Tabs expand to the next multiple of 8 columns.
* Mixing tabs and spaces in a way that produces ambiguous indentation
  is a syntax error.

```python
def f(x):
    if x > 0:
        return x
    return 0
```

### Operators and delimiters

| Token | Spelling |
|-------|----------|
| `(` `)` `[` `]` `{` `}` | grouping |
| `,` `:` `;` `.` | separators |
| `+` `-` `*` `/` `//` `%` `**` `@` | arithmetic |
| `==` `!=` `<` `>` `<=` `>=` | comparison |
| `=` `+=` `-=` `*=` `/=` `%=` | assignment |
| `&` `\|` `^` `~` `<<` `>>` | bitwise (limited use) |

## Discrepancies and limitations

The grammar in `grammar.ebnf` is a **descriptive** spec, not a
**generative** one. It describes every program the compiler accepts
but may also include forms the compiler does not yet implement. If you
find a rule that does not match real behavior:

1. Open a `docs:` issue first, referencing the rule.
2. If the EBNF is wrong, the EBNF is fixed.
3. If the source is wrong, the source is fixed and the EBNF is
   re-checked.

## Cross-reference index

| Source file | Grammar rules |
|-------------|----------------|
| `src/lexer.c`         | all lexical rules (INDENT/DEDENT, NEWLINE, tokens) |
| `src/compiler.c`      | `program`, `statement`, `expression` (Pratt parser) |
| `include/rudy/token.h`| terminal token names |
| `examples/01_*.rdy`   | program, expression_statement, function call |
| `examples/02_*.rdy`   | if_statement, while_statement, for_statement |
| `examples/03_*.rdy`   | def_statement, return_statement, parameters |
| `examples/07_*.rdy`   | class_statement, decorators, attribute access |
| `examples/08_*.rdy`   | fstring, list/dict comprehension, lambda |
| `examples/09_*.rdy`   | try_statement, except_clause, raise_statement |
| `examples/10_*.rdy`   | import_statement |
| `examples/12_*.rdy`   | generator expressions, yield_statement |
| `examples/13_*.rdy`   | match_statement, patterns |
| `examples/17_*.rdy`   | with_statement, with_item |
| `examples/18_*.rdy`   | decorator, lambda_expression |
| `examples/20_*.rdy`   | multi-assignment (target_list) |
| `examples/27_*.rdy`   | asyncio.create_task() — note: Rudy does not use `async`/`await` keywords; the `await` token is reserved for future use |
