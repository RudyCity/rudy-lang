# Python-compatibility backlog — bytes, iterables, tooling

Living list for the "kembangkan RudyLang" work. Updated 2026-12-07.

Verification: `rudy_test --filter=Bytes`, `--filter=Iterable`, full `rudy_test`
(241 suites), plus `docs/types.md` for the documented semantics.

## Landed (2026-12-07)

- **Byte-exact file I/O**: `open(..., "rb").read_bytes([n])`,
  `readline_bytes()`, `open(..., "wb").write_bytes(data)`; `write()` accepts
  bytes/bytearray/list-of-ints. `struct.pack` returns bytes; `struct.unpack`,
  `json.loads`, `hashlib.sha256/sha1/md5/sha512/hmac_sha256` accept bytes.
- **bytes/bytearray methods**: split/rsplit, strip/lstrip/rstrip,
  find/rfind/index/rindex, startswith/endswith (incl. tuple + start/end),
  count, replace (incl. empty old), join, partition/rpartition, upper/lower,
  isalpha/isdigit/isspace/islower/isupper, hex, `bytes.fromhex`,
  `int.from_bytes`/`int.to_bytes`, `decode` codecs utf-8 / ascii / latin-1,
  `str.encode` with the same codecs. Bytearray slice returns bytearray;
  bytes/bytearray compare by content across types.
- **Iterables**: `sorted()`, `reversed()`, `sum()`, `min()`, `max()`, `any()`,
  `all()` accept dict/set keys, strings (code points), bytes (ints),
  generators and iterators. Fixed `for ch in s` for non-ASCII strings
  (`s.len()` is now a codepoint count, matching `len(s)`; `bytes_len()` is
  the byte size).
- **sys streams**: `sys.stdout` / `sys.stderr` / `sys.stdin` expose
  `.write`/`.flush` and a raw `.buffer` (`.read`/`.readline` on stdin).
- **Ordering/containment**: bytes/bytearray support `< <= > >=` and
  `b"x" in b"abc"` (int/str needles raise TypeError).

- **Formatter fidelity**: `rudy format` now preserves blank lines (max two),
  keeps in-bracket line breaks at their original column, keeps a UTF-8 BOM,
  separates unary from binary operators (`-1.0`, `*args`, `f(a, -1)`),
  keeps keyword/default args tight (`f(x=1)`), spaces dict/annotation colons
  but not slice colons, and preserves the gap before trailing comments.
  `format --check` accepts 39/46 sampled canonical files (was 1/46); the
  remaining sources really are unformatted. Tests: `testFormat`.

- **Error modes**: `bytes.decode(codec[, errors])` / `str.encode(codec[, errors])`
  support `strict`, `ignore`, `replace` (U+FFFD when decoding, `?` when
  encoding ASCII/Latin-1).
- **BigInt `int.from_bytes`**: buffers of any length (signed/unsigned,
  little/big endian) go through the BigInt path instead of erroring above
  8 bytes.
- **`memoryview`**: real `ObjMemoryView` with native-endian scalar formats
  (`B b ? c H h I i L l Q q f d`), itemsize-aware indexing/assignment,
  contiguous and stride slicing (slices including `mv[::2]`/`mv[::-1]` are
  views), `.format`, `.itemsize`, `.nbytes`, `.readonly`, `.contiguous`,
  `.tobytes()`, `.tolist()`, `.hex()`, `.cast(...)`, `.toreadonly()`,
  `.release()`, and writable views over bytearray. GC marks the source and
  uses a write barrier; the stale enum bounds that reported every view as a
  corrupt object at shutdown are fixed.
- **BigInt `int.to_bytes`**: arbitrary-length values (signed/unsigned,
  little/big endian, overflow-checked) in addition to `int.from_bytes`.
- **`struct` `s`**: unpacks to bytes (CPython parity).
- **Text streams**: `sys.stdin.read/readline` decode UTF-8 with U+FFFD
  substitution; `sys.stdout/stderr.write` require text while `.buffer.write`
  remains raw.
- **Codepoint constructors**: `list()/tuple()/set()` iterate string code
  points, matching `len()`/indexing/`for`.
- **String methods & formatting**: `title`, `isascii`, `splitlines`,
  `expandtabs`, corrected `center`, tuple-returning `partition`/`rpartition`;
  `format(value, spec)`, f-string specs/`!r`/`!s`/debug `=`, and `%`
  formatting with flags/width/precision.
- **Dict/set parity**: `items()` tuples, PEP 584 `|` value merge,
  `fromkeys`, `popitem`, `setdefault`, `defaultdict` factories; set
  `issubset`/`issuperset`/`symmetric_difference`/`copy`.
- **Builtins/stdlib**: `min`/`max` `key=`/`default=`, `int.bit_count`,
  `float.is_integer`/`as_integer_ratio`, zero-arg `int()/float()/bool()/
  str()`, `math.dist` sequences, `functools.reduce` closures,
  tuple-returning `itertools.product/permutations/combinations`,
  `Counter` from strings/bytes/sets/dicts, eager `zip(strict=True)`
  mismatch detection for fixed-size inputs.

- **Formatting completeness**: `str.format`/`format_map` specs and `!r`;
  `format()` `,` grouping; `%` mapping keys and `%a`; `ascii()` builtin.

## Next candidates (not implemented yet)

- `format()` does not implement `=` sign-aware padding for custom fills,
  `n` locale formatting, or nested replacement fields in specs
  (`"{:{width}}"`).
- `%` formatting does not implement `%b`/`%o` alternate forms or `*` width.
- `rudy format` still does not wrap over-long single-line expressions (by
  design: no reflow); it also normalizes whitespace-only blank lines to truly
  empty ones (intentional trailing-whitespace removal).
- Text streams do not translate `\n` to the platform newline and do not accept
  an explicit encoding/errors argument yet (fixed UTF-8 + U+FFFD today).
- `memoryview` is 1-D only (no `shape`/`tobytes(order=...)`/multi-dimensional
  indexing) and `cast()` does not accept a shape argument yet.
- Default Rudy dialect keeps `enumerate()`/`zip()` as lists of lists; strict
  `--python` mode returns tuples/iterators (documented compatibility choice).
