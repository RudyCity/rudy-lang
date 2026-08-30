# `rudy format` — Auto-Formatter

`rudy format` is a built-in auto-formatter for Rudy source files. It
takes a `.rdy` file and re-emits the same code in a canonical,
opinionated style. It has no configuration flags and no `.toml` config
file — the output is whatever `rudy format` produces, period.

## Why?

* **Readability.** Every Rudy file in your project will look the same.
  No more bikeshedding over indentation or brace style.
* **Code review.** Diffs in pull requests show only the changes you
  actually care about, not whitespace noise.
* **Tooling.** Editors, CI, and pre-commit hooks can all rely on
  `rudy format --check` to enforce style without configuring anything.

## Usage

```
$ rudy format examples/01_hello.rdy          # print to stdout
$ rudy format -i examples/01_hello.rdy       # overwrite in place
$ rudy format examples/01_hello.rdy -o out.rdy
$ cat foo.rdy | rudy format -                # stdin -> stdout
$ rudy format --check examples/01_hello.rdy  # exit 0 if formatted, 1 if not
$ rudy format --help
```

## Flags

| Flag | Behavior |
|------|----------|
| `-i`, `--in-place` | Overwrite the input file with the formatted output. |
| `-o FILE`, `--output FILE` | Write to `FILE` instead of stdout. |
| `-`, `--stdin` | Read source from stdin, write to stdout. |
| `--check` | Don't write. Exit 0 if already formatted, 1 if not. Useful in CI. |
| `-h`, `--help` | Show usage and exit. |

`--check` is non-destructive: it never modifies any file. Combine it
with shell logic to fail a CI build when source files are not
formatted:

```bash
if ! rudy format --check src/main.rdy; then
    echo "src/main.rdy is not formatted. Run: rudy format -i src/main.rdy"
    exit 1
fi
```

## Style

The formatter enforces the following style:

* **4 spaces per indentation level.** Tabs are converted to spaces.
* **One space around binary operators.** `a+b` becomes `a + b`. Same
  for `=`, `==`, `<`, `>`, `<=`, `>=`, `!=`, `and`, `or`, `+`, `-`,
  `*`, `/`, `%`, `**`, `+=`, `-=`, `*=`, `/=`, `%=`, `@`.
* **One space after commas.** `f(a,b,c)` becomes `f(a, b, c)`.
* **No trailing whitespace.**
* **Tight punctuation.** `print(x)`, `a.b`, `a[0]`, `def f():`,
  `[1, 2, 3]`, `{"key": "value"}` — the punctuation hugs the
  surrounding tokens, with no extra spaces.
* **No blank line at end of file.** The output ends with a single
  `\n`.
* **100-character soft cap.** Lines longer than 100 characters are
  left as-is. Future versions may add line-wrapping.

## Idempotency

The formatter is **idempotent**: `rudyFormat(rudyFormat(x))` is
byte-identical to `rudyFormat(x)`. If you run `rudy format -i` on a
file that's already formatted, nothing changes. The test suite
enforces this — if a future change breaks idempotency, the tests
fail.

## Limitations

* **Comments are not preserved.** The current lexer silently skips
  comments, so the formatter cannot re-emit them. A future version
  of the lexer will emit `TOKEN_COMMENT`, and the formatter will be
  updated to preserve comments. See `CHANGELOG.md` for the
  tracking entry.
* **No line wrapping.** Long lines stay long. The 100-character cap
  is informational only.
* **No reflow.** The formatter preserves the user's line breaks.
  It will not move `else` to the same line as the closing `}` of
  the preceding `if` block.
* **No configuration.** There is no `.rudy_format.toml`. The style
  is hard-coded. This is intentional — the formatter is a tool for
  the language, not a configurable plugin.

## Editor integration

`rudy format` is a CLI tool that can be invoked as a format-on-save
hook in any editor that supports external commands. Examples:

**VS Code (`settings.json`):**
```json
{
    "editor.formatOnSave": true,
    "[rudy]": {
        "editor.defaultFormatter": "rudy-lang.rudy"
    }
}
```

**Vim (`.vimrc`):**
```vim
autocmd BufWritePost *.rdy !rudy format -i %
```

**Sublime Text (Tools → Build System → New):**
```json
{
    "cmd": ["rudy", "format", "-i", "$file"],
    "selector": "source.rudy"
}
```

## Programmatic use

`rudyFormat` is exported in `rudy/format.h` and can be called from
other C code. The signature is:

```c
char* rudyFormat(const char* source);
```

It returns a newly-allocated string (free with `free()`) on
success, or `NULL` on lex failure / OOM. The input string is not
modified.

## API stability

The `rudy format` CLI is stable. The `rudyFormat()` C function is
**not** part of the public ABI — it may change between minor
versions. Pin to a specific version of `rudy/format.h` if you
embed Rudy in your application.
