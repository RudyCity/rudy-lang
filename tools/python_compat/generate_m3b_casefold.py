"""Generate a compact, sorted Unicode full-casefold table from the pinned
CPython 3.15.2 oracle's Unicode database. No code or binary data is copied
from Python: each mapping is a public Unicode case-folding property."""
import sys
from pathlib import Path
import unicodedata

root=Path(__file__).resolve().parents[2]
items=[]
maxlen=0
for cp in range(0x110000):
    if 0xd800 <= cp <= 0xdfff:
        continue
    result=chr(cp).casefold()
    codes=[ord(ch) for ch in result]
    if codes != [cp]:
        items.append((cp,codes))
        maxlen=max(maxlen,len(codes))
if maxlen>4: raise RuntimeError(f"casefold expansion exceeds 4: {maxlen}")
lines=["#ifndef RUDY_UNICODE_CASEFOLD_DATA_H", "#define RUDY_UNICODE_CASEFOLD_DATA_H",
       "#include <stdint.h>",
       "/* Generated from CPython Unicode full casefold; UCD version "+unicodedata.unidata_version+".",
       " * Unicode character data use governed by https://www.unicode.org/license.txt */",
       "typedef struct { uint32_t source; uint32_t count; uint32_t mapped[4]; } RudyCasefoldEntry;",
       "static const RudyCasefoldEntry rudyCasefoldEntries[] = {"]
for cp,codes in items:
    fields=", ".join(f"0x{v:x}u" for v in codes)
    lines.append(f"    {{0x{cp:x}u, {len(codes)}u, {{{fields}}}}},")
lines += ["};", "#define RUDY_CASEFOLD_COUNT ((int)(sizeof(rudyCasefoldEntries) / sizeof(rudyCasefoldEntries[0])))", "#endif"]
file=root/"include/rudy/core/unicode_casefold_data.h"
file.write_text("\n".join(lines)+"\n",encoding="utf-8")
print("Generated",len(items),"mappings, UCD",unicodedata.unidata_version,"max expansion",maxlen,"bytes",file.stat().st_size)
