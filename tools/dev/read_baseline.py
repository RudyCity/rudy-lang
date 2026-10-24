import json

b = json.load(open(r"benchmarks/results/baseline.json", encoding="utf-8"))
print("machine:", b.get("machine"))
print("commit:", b.get("commit"))
print("rudy_version:", b.get("rudy_version"))
for r in b["results"]:
    ru = round(r["rudy"]["median_ms"], 1)
    py = r.get("py") or {}
    p = round(py["median_ms"], 1) if "median_ms" in py else None
    sp = round(py["median_ms"] / r["rudy"]["median_ms"], 2) if p and r["rudy"]["median_ms"] else None
    print("%-18s rudy=%-7s py=%-7s speedup=%s" % (r["id"], ru, p, sp))
