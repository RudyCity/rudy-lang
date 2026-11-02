"""Generate XID_Start/XID_Continue ranges from the pinned CPython
oracle's identifier implementation (Unicode 17.0 in CPython 3.15.2)."""
from pathlib import Path
root=Path(__file__).resolve().parents[2]

def ranges(cps):
    result=[]
    start=last=None
    for cp in cps:
        if last is None or cp!=last+1:
            if last is not None: result.append((start,last))
            start=cp
        last=cp
    if last is not None: result.append((start,last))
    return result

starts=[]
continues=[]
for cp in range(0x110000):
    if 0xd800<=cp<=0xdfff: continue
    s=chr(cp)
    if s.isidentifier(): starts.append(cp)
    if ("A"+s).isidentifier(): continues.append(cp)
rs=ranges(starts);rc=ranges(continues)
lines=[
 "#ifndef RUDY_UNICODE_XID_DATA_H", "#define RUDY_UNICODE_XID_DATA_H",
 "#include <stdint.h>",
 "/* Unicode XID ranges generated using pinned CPython 3.15.2 Unicode 17.0.",
 " * Unicode character data use: https://www.unicode.org/license.txt */",
 "typedef struct { uint32_t first; uint32_t last; } RudyXidRange;",
 "static const RudyXidRange rudyXidStart[] = {"
]
for x,y in rs:lines.append(f"    {{0x{x:x}u, 0x{y:x}u}},")
lines.extend(["};","static const RudyXidRange rudyXidContinue[] = {"])
for x,y in rc:lines.append(f"    {{0x{x:x}u, 0x{y:x}u}},")
lines.extend(["};","#define RUDY_XID_START_COUNT ((int)(sizeof(rudyXidStart)/sizeof(rudyXidStart[0])))",
 "#define RUDY_XID_CONTINUE_COUNT ((int)(sizeof(rudyXidContinue)/sizeof(rudyXidContinue[0])))","#endif"])
p=root/"include/rudy/frontend/unicode_xid_data.h"
p.write_text("\n".join(lines)+"\n",encoding="utf-8")
print("XID ranges",len(rs),len(rc),"bytes",p.stat().st_size)
